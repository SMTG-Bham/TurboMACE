"""Energy changes of swaps from stored message sums on the CPU (#1059).

A swap changes what two sites send. A convolution is linear in what its senders send, so every other receiver needs
only the messages along the edges out of the changed sites, added to a sum that is kept for it. :class:`Stages` cuts
a model's program at its convolutions into one engine per layer. :class:`StoredSums` keeps one walker's sums and
features and evaluates a swap layer by layer on the edges it changes, so the work does not grow with the cell.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from ..lowering import lower
from ..program import Op, Program

EDGE_OPS = frozenset(("conv", "edge_sum", "zbl"))
# Updates per site, on average, after which the sums are evaluated afresh. Rounding errors collect in a site's sums
# until it swaps itself: in fp32 its features drift by about 2e-8 per update. The energy changes were still as accurate
# as full fp32 evaluations after 6,000 updates per site, and starting again this often takes under 1% of the time.
REBUILD = 1000


def ranges(starts, stops):
    """The concatenated ranges [starts[k], stops[k])."""
    lengths = stops - starts
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(lengths)
    return np.repeat(starts - ends + lengths, lengths) + np.arange(total)


class SiteGraph:
    """One walker's structure as fixed sites with a full neighbour list, for the energy changes of its swaps.

    A swap exchanges the positions of two atoms, which is the same as exchanging the species of their sites. The edges
    are sorted by sender: those out of site x are ``edge_ptr[x]:edge_ptr[x + 1]``. The edges into it are their
    reverses, with the ends exchanged and the shift negated.
    """

    def __init__(self, model, atoms):
        from ..neighbors import build_graph

        g, _, _ = build_graph([atoms], model.r_max, model.species_of)
        n = len(g.positions)
        sender, receiver = np.asarray(g.sender, dtype=np.int64), np.asarray(g.receiver, dtype=np.int64)
        if np.any(sender[1:] < sender[:-1]):
            order = np.argsort(sender, kind="stable")
            g = type(g)(g.positions, g.species, g.system, g.sender[order], g.receiver[order], g.shifts[order], 1)
            sender, receiver = sender[order], receiver[order]
        if not np.array_equal(np.bincount(sender, minlength=n), np.bincount(receiver, minlength=n)):
            raise ValueError("local swap energies need a full (symmetric) neighbour list")
        self.graph, self.n, self.receiver, self.shifts = g, n, receiver, np.asarray(g.shifts)
        self.edge_ptr = np.searchsorted(sender, np.arange(n + 1))
        self.species = np.array(g.species, dtype=np.int32)
        self.site_of = np.arange(n)  # the site each atom occupies
        self.dist = np.full(n, -1, dtype=np.int64)
        self.inside = np.zeros(n, dtype=bool)
        self.local = np.empty(n, dtype=np.int64)

    def hops(self, seeds, depth):
        """Every site's distance from the nearest seed in graph hops, -1 beyond ``depth``."""
        dist = self.dist
        dist.fill(-1)
        dist[seeds] = 0
        front = np.asarray(seeds)
        for d in range(1, depth + 1):
            reached = self.receiver[ranges(self.edge_ptr[front], self.edge_ptr[front + 1])]
            reached = reached[dist[reached] < 0]
            if not len(reached):
                break
            dist[reached] = d
            front = np.flatnonzero(dist == d)
        return dist

    def exchange(self, i, j):
        """Atoms i and j exchange their sites."""
        a, b = self.site_of[i], self.site_of[j]
        self.species[[a, b]] = self.species[[b, a]]
        self.site_of[[i, j]] = b, a


@dataclass
class _Layer:
    """One stage's engine, the stored values it reads as (input id, name, kind) and those it returns as (id, name)."""

    engine: object
    reads: list
    keeps: list

    def run(self, positions, species, receivers, sender, receiver, shifts, weights, inputs, threads):
        """The site energies of the first ``receivers`` nodes; the other nodes only send."""
        engine, n = self.engine, len(positions)
        engine.num_threads = threads
        for (id_, _, _), (values, rows) in zip(self.reads, inputs):
            engine.set_input_rows(id_, values, rows)
        engine.set_alchemical_weights(np.ones(n if len(weights) else 0), weights)
        engine.set_owned_rows(receivers if receivers < n else -1)
        total, energies = np.zeros(1), np.zeros(n)
        engine.compute(positions, species, np.zeros(n, dtype=np.int32), sender.astype(np.int32),
                       receiver.astype(np.int32), shifts, 1, -1, False, False, total, None, None, energies)
        for id_, _, _ in self.reads:  # the engine keeps the arrays alive while it may read them
            engine.set_input_rows(id_, None, None)
        return energies[:receivers]


class Stages:
    """One engine per layer of a CPU model whose energy is a sum of local site energies.

    Stage 0 is what depends on a site's element alone: a table over the elements. Stage k has the k-th convolution
    and the per-site ops up to the next one; the edge sums that read no features (densities, ZBL) belong to stage 1.
    An engine reads stored values and returns the ones to store: each edge op's sum, taken after the linear maps that
    are its only readers (they are linear too, and narrower), and whatever a later stage reads. The engines read the
    radial functions of the model's own engine, so they hold no tables.
    """

    def __init__(self, model):
        self.model = model
        self.real = np.float32 if model.precision == "fp32" else np.float64
        self.program = model.program
        if model._cpu_pruned:
            from .._zero_projection import prune_zero_projection

            self.program = prune_zero_projection(self.program, double=model.precision == "fp64")
        ops = self.program.ops
        self._energy = next(op for op in ops if op.op == "energy")
        readers, self.stage, irreps = {}, {}, {}
        for op in ops:
            for name in op.inputs:
                readers.setdefault(name, []).append(op)
        for op in ops:
            if op.op == "radial":
                continue
            features = [name for name in op.inputs if name in self.stage]
            if op.op == "conv":
                self.stage[op.output] = self.stage[features[0]] + 1
            else:
                self.stage[op.output] = max([self.stage[name] for name in features], default=int(op.op in EDGE_OPS))
            irreps[op.output] = op.attrs.get("irreps_out") or (irreps[features[0]] if features else [[1, 0, 1]])
        self.sums = set()
        for op in ops:
            if op.op in EDGE_OPS:
                name = op.output
                while len(readers.get(name, ())) == 1 and readers[name][0].op == "linear" \
                        and not readers[name][0].attrs.get("bias_blocks"):
                    name = readers[name][0].output
                self.sums.add(name)
        #: values that a later stage reads, and of those the ones a convolution sends
        self.later = {name for name, k in self.stage.items()
                      if any(self.stage[op.output] > k for op in readers.get(name, ()))}
        self.sent = {op.inputs[0] for op in ops if op.op == "conv"}
        self.irreps, self.depth = irreps, max(self.stage.values())
        self.pending = None  # the walker whose change the engines hold

    @cached_property
    def layers(self):
        """The engines of the stages from 1, built when a walker first needs them."""
        return [self._layer(k) for k in range(1, self.depth + 1)]

    def _lower(self, ops, keeps):
        model = self.model
        if not any(op.op == "energy" for op in ops):  # every engine needs one
            ops = ops + [Op("energy", [], "E", {"scale": 1.0, "shift": 0.0, "n_scaled": 0}, self._energy.params)]
        program = Program(self.program.meta, ops, self.program.tensors)
        if model._cpu_flushed:
            from .._zero_projection import flush_tiny_weights

            # Only copy weights that this layer reads, and release them once its engine owns them.
            program = flush_tiny_weights(program, enabled=True)
        engine, ids = lower(program, engine_cls=type(model.engine),
                            spline=model.radial == "spline", spline_tol=model.spline_tol,
                            spline_mem_budget=model.spline_mem_budget)
        for op in ops:
            if op.op == "radial":
                engine.share_radial(ids[op.output], model.engine, model.value_ids[op.output])
        for name in keeps:
            engine.add_output(ids[name])
        return engine, ids

    @cached_property
    def table(self):
        """The stage 0 values that a later stage reads, one row per element."""
        ops = [op for op in self.program.ops if self.stage.get(op.output) == 0]
        keeps = [name for name in self.stage if self.stage[name] == 0 and name in self.later]
        engine, ids = self._lower(ops, keeps)
        n = len(self.program.meta["atomic_numbers"])
        nothing = np.zeros(0)
        _Layer(engine, [], []).run(np.zeros((n, 3)), np.arange(n, dtype=np.int32), n, nothing, nothing,
                                   np.zeros((0, 3)), nothing, [], 0)
        table = {}
        for name in keeps:
            table[name] = np.empty((n, engine.value_width(ids[name])), dtype=self.real)
            engine.node_output_rows(ids[name], table[name], np.arange(n))
        return table

    def _layer(self, k):
        radial = {op.output: op for op in self.program.ops if op.op == "radial"}
        used, senders, convs, rest, reads = {}, [], [], [], []

        def read(ops, name, kind):
            value = f"{name}@{kind}"
            if (value, name, kind) not in reads:
                reads.append((value, name, kind))
                ops.append(Op("node_input", [], value, {"irreps_out": self.irreps[name], "slot": value}, {}))
            return value

        for op in self.program.ops:
            if self.stage.get(op.output) != k:
                continue
            inputs = []
            for name in op.inputs:
                if name in radial:
                    used[name] = radial[name]
                elif name in self.stage and op.op == "conv":
                    name = read(senders, name, "sent")
                elif self.stage.get(name, k) < k:
                    name = read(rest, name, "site")
                inputs.append(name)
            # the convolutions first: the ops after them skip the nodes that only send (Engine::set_owned_rows)
            ops = convs if op.op == "conv" else rest
            if op.output in self.sums:
                change = op.output + "@change"
                ops.append(replace(op, inputs=inputs, output=change))
                rest.append(Op("add", [change, read(rest, op.output, "sum")], op.output, {}, {}))
            else:
                ops.append(replace(op, inputs=inputs))
        keeps = [name for name in self.stage if self.stage[name] == k and (name in self.sums or name in self.later)]
        engine, ids = self._lower([*used.values(), *senders, *convs, *rest], keeps)
        return _Layer(engine, [(ids[value], name, kind) for value, name, kind in reads],
                      [(ids[name], name) for name in keeps])


class StoredSums(SiteGraph):
    """A walker with the message sums and features of every layer stored for each site.

    With A(0) the two sites of a swap and A(k) the sites of A(k - 1) and their neighbours, layer k changes the sites
    of A(k) alone. A swapped site starts again from zero and takes all its edges, because the radial functions depend
    on the receiver's element too. Every other site of A(k) takes the edges out of A(k - 1): with new minus old
    features, or, out of a swapped site, once as it is and once, with weight -1, as it was. An array of ``values`` has
    one row per site and, behind them, room for the rows of the change being evaluated. A walker whose swaps change
    more than ``largest`` of its site features (``useful`` is false) keeps the full path.
    """

    lazy = True  # a change is evaluated when it is needed: the engines keep only the last one for accept()

    def __init__(self, stages, atoms, largest=1.0):
        super().__init__(stages.model, atoms)
        self.stages, layers = stages, stages.depth
        self.positions, self.shifts = (np.asarray(x, dtype=np.float64) for x in (self.graph.positions, self.shifts))
        rng, changed = np.random.default_rng(0), 0
        for _ in range(8):
            dist = self.hops(rng.choice(self.n, 2, replace=False), layers)
            changed += int((layers + 1 - np.maximum(dist[dist >= 0], 1)).sum())
        self.useful = changed <= 8 * largest * layers * self.n
        # per stage, the row that holds each site's current values: its own, or one behind them during a change
        self.where = [np.arange(self.n) for _ in range(layers)]
        self.values = {}
        if self.useful:
            self.rebuild()

    def rebuild(self):
        """Evaluate every layer on the whole structure from zero sums."""
        stages, n, sites = self.stages, self.n, np.arange(self.n)
        sender, zeros = np.repeat(sites, np.diff(self.edge_ptr)), np.full(n, -1)
        self.updated = 0
        for layer in stages.layers:
            inputs = []
            for id_, name, kind in layer.reads:
                if kind == "sum":
                    inputs.append((self._store(name, layer.engine.value_width(id_)), zeros))
                elif stages.stage[name] == 0:
                    inputs.append((stages.table[name], self.species.astype(np.int64)))
                else:
                    inputs.append((self.values[name], sites))
            self.site_energy = layer.run(self.positions, self.species, n, sender, self.receiver, self.shifts,
                                         np.zeros(0), inputs, stages.model.num_threads)
            for id_, name in layer.keeps:
                layer.engine.node_output_rows(id_, self._store(name, layer.engine.value_width(id_)), sites)
            layer.engine.release_workspace()

    def _store(self, name, width=None, extra=0):
        """The array of a value, with room for ``extra`` rows behind the sites' own."""
        store = self.values.get(name)
        if store is None:
            store = self.values[name] = np.empty((self.n, width), dtype=self.stages.real)
        elif len(store) < self.n + extra:
            grown = np.empty((self.n + 2 * extra, store.shape[1]), dtype=store.dtype)
            grown[:self.n] = store[:self.n]
            store = self.values[name] = grown
        return store

    def change(self, i, j):
        """The energy change in eV of swapping atoms i and j; :meth:`accept` commits it, before any other call."""
        pair = np.sort(self.site_of[[i, j]])
        done, change = self._stage(pair, self.species[pair[::-1]])
        self.stages.pending = (self, (i, j), done, change)
        return float((change - self.site_energy[done[-1][0]]).sum())

    def propose_sites(self, sites, species):
        """Evaluate simultaneous occupation changes. Return affected rows and their trial energies.

        ``sites`` are distinct, in ascending order. Use only with fixed site indices,
        without mixing in the atom-tracking change/accept interface.
        """
        done, energies = self._stage(sites, species)
        self.stages.pending = (self, None, done, energies, sites, species)
        return done[-1][0], energies

    def _stage(self, sites, species):
        self.stages.pending = None
        before = self.species[sites]
        self.species[sites] = species
        done = []
        try:
            energies = self._change(sites, before, done)
        finally:
            self.species[sites] = before
            for where, (changed, _) in zip(self.where, done):
                where[changed] = changed
        return done, energies

    def _change(self, seeds, before, done):
        n, ptr, species, stages = self.n, self.edge_ptr, self.species, self.stages
        first, last = ptr[seeds], ptr[seeds + 1]
        back = ranges(first, last)  # all incoming edges of changed elements, including between them
        back_site, back_shift = np.repeat(np.arange(len(seeds)), last - first), -self.shifts[back]
        others, back_from = np.unique(self.receiver[back], return_inverse=True)
        changed = seeds
        for k, layer in enumerate(stages.layers, 1):
            first, last = ptr[changed], ptr[changed + 1]
            edges = ranges(first, last)
            source, target = np.repeat(np.arange(len(changed)), last - first), self.receiver[edges]
            self.inside.fill(False)
            self.inside[changed] = True
            self.inside[target] = True
            sites = np.flatnonzero(self.inside)
            self.local[sites] = np.arange(len(sites))
            # Recompute the seeds' sums from scratch. Other receivers get a
            # difference for each changed sender, subtracting its original element's
            # message explicitly when that sender itself changed element.
            self.inside.fill(False)
            self.inside[seeds] = True
            other = ~self.inside[target]
            source, target, shifts = source[other], self.local[target[other]], self.shifts[edges[other]]
            at = np.searchsorted(changed, seeds)
            old_index = np.full(len(changed), -1, dtype=np.int64)
            old_index[at] = np.arange(len(seeds))
            old = np.flatnonzero(old_index[source] >= 0)
            # nodes: receivers | changed sites | seeds as they were | senders to seeds
            nodes = np.concatenate([sites, changed, seeds, others])
            m, c = len(sites), len(changed)
            end = m + c + len(seeds)
            kinds = species[nodes]
            kinds[m + c:end] = before
            weights = np.ones(len(source) + len(old) + len(back))
            weights[len(source):len(source) + len(old)] = -1
            inputs = []
            for _, name, kind in layer.reads:
                q = stages.stage[name]
                rows = np.full(len(nodes), -1)
                if kind == "sum":
                    rows[:m] = sites
                    rows[self.local[seeds]] = -1
                elif q == 0:
                    rows[:] = kinds
                elif kind == "site":
                    rows[:m] = self.where[q - 1][sites]
                else:
                    rows[m:m + c] = n + c + np.arange(c)  # new minus stored features
                    rows[m + at] = n + at
                    rows[m + c:end] = seeds
                    rows[end:] = self.where[q - 1][others]
                inputs.append((stages.table[name] if q == 0 else self.values[name], rows))
            energies = layer.run(self.positions[nodes], kinds, m,
                                 np.concatenate([m + source, m + c + old_index[source[old]], end + back_from]),
                                 np.concatenate([target, target[old], self.local[seeds][back_site]]),
                                 np.concatenate([shifts, shifts[old], back_shift]), weights, inputs,
                                 stages.model.num_threads)
            rows = np.full(len(nodes), -1)
            for id_, name in layer.keeps:
                if name not in stages.later:
                    continue
                rows[:m] = n + np.arange(m)
                store = self._store(name, extra=2 * m if name in stages.sent else m)
                layer.engine.node_output_rows(id_, store, rows)
                if name in stages.sent:
                    np.subtract(store[n:n + m], store[sites], out=store[n + m:n + 2 * m])
            rows[:m] = sites
            done.append((sites, rows))
            self.where[k - 1][sites] = n + np.arange(m)
            changed = sites
        return energies

    def accept(self, i, j):
        """Commit the swap that :meth:`change` evaluated last."""
        pending, self.stages.pending = self.stages.pending, None
        if pending is None or pending[0] is not self or pending[1] != (i, j):
            raise RuntimeError("the engines do not hold the change of this swap")
        _, _, done, energies = pending
        self.exchange(i, j)
        self._commit(done, energies)

    def accept_sites(self, mask):
        """Install a union of independent proposals, including all their affected rows.

        The mask must take or drop each changed site's entire influence set. Proposals with
        intersecting sets must share a decision. Dropped rows retain the sums at every layer.
        """
        pending, self.stages.pending = self.stages.pending, None
        if pending is None or pending[0] is not self or pending[1] is not None:
            raise RuntimeError("the engines do not hold a change of site occupations")
        _, _, done, energies, seeds, species = pending
        accept = mask[seeds]
        if accept.any():
            self.species[seeds[accept]] = species[accept]
            self._commit(done, energies, mask)

    def _commit(self, done, energies, mask=None):
        for layer, (changed, rows) in zip(self.stages.layers, done):
            if mask is not None:
                rows[:len(changed)] = np.where(mask[changed], changed, -1)
            for id_, name in layer.keeps:
                layer.engine.node_output_rows(id_, self.values[name], rows)
        sites = done[-1][0]
        if mask is not None:
            keep = mask[sites]
            sites, energies = sites[keep], energies[keep]
        self.site_energy[sites] = energies
        self.updated += len(sites)
        if self.updated >= REBUILD * self.n:
            self.rebuild()
