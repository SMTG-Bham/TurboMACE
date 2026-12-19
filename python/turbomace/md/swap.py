"""Canonical fixed-composition swap Monte Carlo, optionally alternating with NVT dynamics."""

from dataclasses import dataclass
import math
import operator
import time
import warnings

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator

from .._batching import _structure_list, _validate_batch_limits
from ..units import kB
from .driver import MD
from .ensembles import NVT
from .thermostats import Langevin


@dataclass
class SwapResult:
    """Final configuration, potential energy in eV, and Metropolis counts for one walker."""

    atoms: object
    energy: float
    attempts: int
    accepted: int


class _AutoPrefetch:
    """Chooses k for prefetch="auto": the most expected consumed attempts per second.

    With acceptance p a walker consumes (1 - (1 - p)^k) / p attempts from k candidates on average, and a round
    on n candidates (proposals, the model call and the decisions) is modelled as a + b n seconds, fitted to a
    running mean time for each n. The first round at each n is not used: it can include one-off device work for
    a new batch shape. Until two sizes have usable times it probes k = 1 and k = 4; p starts from a uniform
    prior. The choice is refreshed every few rounds, which keeps its own cost out of the round.
    """

    def __init__(self, largest=16, refresh=8, weight=0.25):
        self.largest, self.refresh, self.weight = largest, refresh, weight
        self.accepted = self.consumed = 0
        self.times, self.seen = {}, set()
        self.k, self.age = None, 0

    def record(self, candidates, seconds, accepted, consumed):
        self.accepted += accepted
        self.consumed += consumed
        if candidates not in self.seen:
            self.seen.add(candidates)
            return
        old = self.times.get(candidates)
        self.times[candidates] = seconds if old is None else old + self.weight * (seconds - old)

    def choose(self, walkers):
        if len(self.times) < 2:
            return 4 if walkers in self.times else 1
        self.age += 1
        if self.k is not None and self.age < self.refresh:
            return self.k
        self.age = 0
        m = len(self.times)
        sn, st = sum(self.times), sum(self.times.values())
        snn = sum(n * n for n in self.times)
        snt = sum(n * t for n, t in self.times.items())
        b = max((m * snt - sn * st) / (m * snn - sn * sn), 1e-12)
        a = max((st - b * sn) / m, 0.0)
        p = (self.accepted + 1) / (self.consumed + 2)
        best, self.k = 0.0, 1
        for k in range(1, self.largest + 1):
            rate = (1 - (1 - p) ** k) / p / (a + b * walkers * k)
            if rate > best:
                best, self.k = rate, k
        return self.k


# Ops whose outputs at a site read only the site and its graph neighbours (conv) or the site itself; the energy is
# the sum of the site energies. Anything else (dispersion, charges, fields, gates, attention) keeps the full path.
_LOCAL_OPS = frozenset("embed radial zbl linear elem_linear conv edge_sum node_div symcon add act energy".split())


def _local_layers(model):
    """The number of message-passing steps of a model whose energy is a sum of local site energies, else None."""
    from ..model import TurboMACE

    if (type(model) is not TurboMACE or "compute_graph" in vars(model) or model.is_hip or model.is_metal
            or model.dispersion is not None or model.takes_system_inputs or model._hx_id is not None
            or model._head_id is not None or getattr(model.engine, "alchemical", False)):
        return None
    ops = [op.op for op in model.program.ops]
    if not set(ops) <= _LOCAL_OPS or ops.count("energy") != 1:
        return None
    return ops.count("conv") or None


def _ranges(starts, stops):
    """The concatenated ranges [starts[k], stops[k])."""
    lengths = stops - starts
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(lengths)
    return np.repeat(starts - ends + lengths, lengths) + np.arange(total)


class _Sites:
    """One walker's structure as fixed sites, for the energy change of a swap from a patch of the graph (#774).

    A swap exchanges the positions of two atoms; on the sites of the structure at the last cache build it exchanges
    the species of two sites. With L message-passing steps a site energy reads species and positions within L graph
    hops, so only the energies of target sites within L hops of either swapped site change. Those need the receiver
    rows within 2L - 1 hops, whose senders lie within 2L. The patch is that subgraph. The neighbour list is full, so
    the edges into a row are the reverses of the edges out of it (ends exchanged, shift negated), and those are
    contiguous in the sender-sorted list. A patch with more than ``largest`` of the nodes is the whole graph; a
    walker whose patches are (``useful`` is false) keeps the full path.
    """

    def __init__(self, model, atoms, layers, largest=0.5):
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
        self.graph, self.receiver, self.shifts = g, receiver, np.asarray(g.shifts)
        self.species = np.array(g.species, dtype=np.int32)
        self.n, self.layers, self.largest = n, layers, largest * n
        self.edge_ptr = np.searchsorted(sender, np.arange(n + 1))  # the edges out of site x: edge_ptr[x]:edge_ptr[x+1]
        self.site_of = np.arange(n)  # the site each atom occupies
        self.dist = np.full(n, -1, dtype=np.int64)
        self.inside = np.zeros(n, dtype=bool)
        self.local = np.empty(n, dtype=np.int64)
        # worth it when the patch of two distant sites (balls apart, as for most pairs in a large cell) is small
        dist = self._hops([0], 4 * layers)
        far = np.flatnonzero(dist < 0)
        self.useful = len(self.patch(0, int(far[0]) if len(far) else int(dist.argmax()))[0]) <= self.largest
        if self.useful:
            out = model.compute_graph(g, forces=False, virial=False, node_energy=True)
            self.site_energy = np.array(out["node_energy"], dtype=np.float64)

    def _hops(self, seeds, depth):
        dist = self.dist
        dist.fill(-1)
        dist[seeds] = 0
        front = np.asarray(seeds)
        for d in range(1, depth + 1):
            reached = self.receiver[_ranges(self.edge_ptr[front], self.edge_ptr[front + 1])]
            reached = reached[dist[reached] < 0]
            if not len(reached):
                break
            dist[reached] = d
            front = np.flatnonzero(dist == d)
        return dist

    def patch(self, i, j):
        """The subgraph for swapping atoms i and j: (nodes, sender, receiver, shifts, species, target rows, targets),
        with local edge indices and the two species exchanged."""
        a, b = int(self.site_of[i]), int(self.site_of[j])
        dist = self._hops([a, b], 2 * self.layers - 1)
        rows = np.flatnonzero(dist >= 0)
        first, last = self.edge_ptr[rows], self.edge_ptr[rows + 1]
        edges = _ranges(first, last)
        sender = self.receiver[edges]  # the reverse of each edge out of a row is an edge into it
        inside = self.inside
        inside.fill(False)
        inside[rows] = True
        inside[sender] = True
        nodes = np.flatnonzero(inside)
        if len(nodes) > self.largest:
            g, everything = self.graph, np.arange(self.n)
            species = self.species.copy()
            species[[a, b]] = species[[b, a]]
            return everything, g.sender, g.receiver, g.shifts, species, everything, everything
        local = self.local
        local[nodes] = np.arange(len(nodes))
        targets = rows[dist[rows] <= self.layers]
        species = self.species[nodes]
        species[[local[a], local[b]]] = species[[local[b], local[a]]]
        return (nodes, local[sender], np.repeat(local[rows], last - first), -self.shifts[edges], species,
                local[targets], targets)

    def accept(self, i, j, targets, energies):
        a, b = self.site_of[i], self.site_of[j]
        self.species[[a, b]] = self.species[[b, a]]
        self.site_of[[i, j]] = b, a
        self.site_energy[targets] = energies


class SwapMonteCarlo:
    """Swap positions of unlike atoms at fixed composition with a symmetric Metropolis proposal.

    Two different element types are chosen uniformly, then one atom of each type.
    Masses, charges and all other per-atom properties stay with their atoms.
    md_steps > 0 alternates each sweep with fixed-cell Langevin dynamics. Each block
    draws fresh Maxwell momenta; this samples configurations, not a continuous trajectory.

    prefetch=k > 1 speculates that a walker's next k proposals are all rejected and evaluates
    them in one model call. The results are consumed in order up to the first acceptance;
    later candidates are discarded and each walker's random stream is rewound to where the
    serial sampler would be. Proposals, decisions and streams are those of prefetch=1 for
    the same energies, but candidate energies come from differently shaped batches, so a
    decision within rounding of the threshold can differ (most likely in fp32). It pays
    when most proposals are rejected; at high acceptance the discarded candidates cost more
    than the calls saved.

    local=True evaluates each proposal's energy change from the part of the graph it can
    change: the site energies within L message-passing hops of either swapped site, from the
    receiver rows within 2L - 1 hops (a cache of the walker's graph and site energies, rebuilt
    after each MD block). It needs a model whose energy is a sum of local site energies
    (TurboMACE without dispersion, charges, fields or heads) and pays for large cells, where a
    patch is a small part of the structure; a walker whose patches would be most of its cell
    keeps the full path. A decision within ``recheck`` eV of its threshold is made again from
    two full evaluations, so in fp64 decisions are those of the full path (in fp32 one within
    rounding of the threshold can differ), and the returned energies are full evaluations of
    the final structures.
    """

    def __init__(self, model, *, seed=0, max_atoms=None, device=None, precision=None, radial=None, spline_tol=None,
                 dispersion=None, elements=None, spline_mem_budget=None, num_threads=None, head=None):
        from ..model import resolve_potential

        # a path takes the options of turbomace.load; a loaded model must match them
        self.model = resolve_potential(model, "SwapMonteCarlo", needs=("compute",), device=device, precision=precision,
                                       radial=radial, spline_tol=spline_tol, dispersion=dispersion, elements=elements,
                                       spline_mem_budget=spline_mem_budget, num_threads=num_threads, head=head)
        self.seed = operator.index(seed)
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        _validate_batch_limits(max_atoms=max_atoms)
        self.max_atoms = max_atoms

    def _energies(self, structures, *, check=True):
        result = self.model.compute(structures, forces=False, stress=False, max_atoms=self.max_atoms)
        energies = np.asarray(result["energy"], dtype=np.float64)
        if energies.shape != (len(structures),) or (check and not np.isfinite(energies).all()):
            raise ValueError("swap MC requires one finite potential energy per structure")
        return energies

    def _propose(self, groups, streams, temps, counts):
        """Draw counts[s] speculative proposals per walker as (walker, i, j), recording the stream state after each
        draw."""
        moves, plans = [], []
        for s, k in enumerate(counts):
            plan = []
            by_type, rng = groups[s], streams[s]
            for _ in range(k):
                a, b = rng.choice(len(by_type), 2, replace=False)
                i, j = rng.choice(by_type[a]), rng.choice(by_type[b])
                if k == 1:  # nothing to speculate on: the variate is drawn when it is needed, as in serial
                    plan.append((len(moves), None, None, None))
                else:
                    before = rng.bit_generator.state
                    # the serial rule draws this variate only for an uphill move at positive temperature
                    variate = rng.exponential() if temps[s] > 0 else None
                    after = rng.bit_generator.state if variate is not None else before
                    plan.append((len(moves), before, after, variate))
                moves.append((s, int(i), int(j)))
            plans.append(plan)
        return moves, plans

    @staticmethod
    def _swapped(at, i, j):
        trial = at.copy()
        trial.positions[[i, j]] = trial.positions[[j, i]]
        return trial

    def _changes(self, walkers, energies, sites, moves):
        """Each move's energy change and what accepting it needs: (trial structure, its energy) on the full path, or
        (target sites, their new energies) on a patch."""
        if sites is None:  # plain lists: with one proposal per call, numpy's overhead on tiny arrays shows
            trials = []
            for s, i, j in moves:
                trial = walkers[s].copy()
                trial.positions[[i, j]] = trial.positions[[j, i]]
                trials.append(trial)
            candidates = self._energies(trials, check=False).tolist()
            return ([e - energies[s] for e, (s, _, _) in zip(candidates, moves)], list(zip(trials, candidates)))
        from ..model import Graph

        full = [k for k, (s, _, _) in enumerate(moves) if sites[s] is None]

        changes, updates = [None] * len(moves), [None] * len(moves)
        if full:
            trials = [self._swapped(walkers[moves[k][0]], *moves[k][1:]) for k in full]
            candidates = self._energies(trials, check=False)
            for k, trial, energy in zip(full, trials, candidates.tolist()):
                changes[k], updates[k] = energy - energies[moves[k][0]], (trial, energy)
        rest = [k for k in range(len(moves)) if updates[k] is None]
        patches = [sites[moves[k][0]].patch(*moves[k][1:]) for k in rest]
        moves = [moves[k] for k in rest]
        limit = self.max_atoms or math.inf
        start = 0
        while start < len(patches):  # batches of whole patches, at most max_atoms nodes unless one patch is larger
            stop, size = start + 1, len(patches[start][0])
            while stop < len(patches) and size + len(patches[stop][0]) <= limit:
                size += len(patches[stop][0])
                stop += 1
            batch = patches[start:stop]
            offsets = np.cumsum([0] + [len(p[0]) for p in batch])
            g = Graph(np.concatenate([sites[moves[start + k][0]].graph.positions[p[0]] for k, p in enumerate(batch)]),
                      np.concatenate([p[4] for p in batch]),
                      np.repeat(np.arange(len(batch), dtype=np.int32), np.diff(offsets)),
                      np.concatenate([p[1] + o for p, o in zip(batch, offsets)]).astype(np.int32),
                      np.concatenate([p[2] + o for p, o in zip(batch, offsets)]).astype(np.int32),
                      np.concatenate([p[3] for p in batch]), len(batch))
            site_energy = self.model.compute_graph(g, forces=False, virial=False, node_energy=True)["node_energy"]
            for k, (p, o) in enumerate(zip(batch, offsets)):
                new = np.asarray(site_energy[o + p[5]], dtype=np.float64)
                changes[rest[start + k]] = float(new.sum() - sites[moves[start + k][0]].site_energy[p[6]].sum())
                updates[rest[start + k]] = (p[6], new)
            start = stop
        return changes, updates

    def _recheck(self, at, move):
        _, i, j = move
        current, trial = self._energies([at, self._swapped(at, i, j)])
        return float(trial - current)

    def run(self, structures, *, temperature, cycles=1, swaps_per_cycle=1, md_steps=0, timestep=1.0,
            friction=0.01, structure_ids=None, prefetch=1, local=False, recheck=None):
        """Run independent walkers; temperature is in K, timestep in fs and friction in inverse fs.

        prefetch is the most proposals per walker evaluated in one model call (see the class docstring), or
        "auto" to choose it from the run's acceptance and measured call times (up to 16, and 1 when that wins).
        local=True evaluates energy changes on patches of the graph (see the class docstring); with a model it does
        not support it warns and uses full evaluations. recheck is the margin in eV from a decision's threshold
        within which a local change is replaced by the difference of two full evaluations (default 1e-6 for an fp64
        model, 1e-4 otherwise: about three times the error of an fp32 energy change in a 20,000-atom cell).
        """
        structures, single = _structure_list(structures)
        cycles, swaps_per_cycle, md_steps = map(operator.index, (cycles, swaps_per_cycle, md_steps))
        if cycles < 0 or swaps_per_cycle < 1 or md_steps < 0:
            raise ValueError("cycles and md_steps must be nonnegative and swaps_per_cycle positive")
        auto = None
        if isinstance(prefetch, str) and prefetch == "auto":
            auto, prefetch = _AutoPrefetch(), 1
        elif isinstance(prefetch, (bool, str)) or operator.index(prefetch) < 1:
            raise ValueError('prefetch must be a positive integer or "auto"')
        prefetch = operator.index(prefetch)
        count = len(structures)
        temps = np.broadcast_to(np.asarray(temperature, dtype=float), (count,))
        if not np.isfinite(temps).all() or np.any(temps < 0):
            raise ValueError("temperatures must be finite and nonnegative")
        ids = list(range(count)) if structure_ids is None else [operator.index(i) for i in structure_ids]
        if len(ids) != count or len(set(ids)) != count or any(i < 0 for i in ids):
            raise ValueError("structure_ids needs one distinct nonnegative ID per walker")
        walkers = [at.copy() for at in structures]
        if not walkers:
            return []
        groups = []
        for at in walkers:
            if at.constraints:
                raise NotImplementedError("swap MC requires unconstrained structures")
            types = np.unique(at.numbers)
            if len(types) < 2:
                raise ValueError("swap MC requires at least two elements in each structure")
            groups.append([np.flatnonzero(at.numbers == z) for z in types])
        layers = None
        if local:
            layers = _local_layers(self.model)
            if layers is None:
                warnings.warn("local=True needs a TurboMACE model whose energy is a sum of local site energies; "
                              "using full evaluations", RuntimeWarning, stacklevel=2)
        if recheck is None:
            recheck = 1e-6 if getattr(self.model, "precision", None) == "fp64" else 1e-4
        elif not recheck >= 0:
            raise ValueError("recheck must be nonnegative")
        sites = None
        streams = [np.random.default_rng([self.seed, i, 0]) for i in ids]
        accepted = np.zeros(count, dtype=int)
        energies = self._energies(walkers)
        for cycle in range(cycles):
            if layers is not None and sites is None:
                try:
                    # a B200 evaluates a full cell so fast that a patch pays only from about a third of it
                    largest = 0.35 if self.model.is_cuda else 0.6
                    sites = [_Sites(self.model, at, layers, largest) for at in walkers]
                except ValueError as err:
                    warnings.warn(f"{err}; using full evaluations", RuntimeWarning, stacklevel=2)
                    layers = None
                else:
                    sites = [site if site.useful else None for site in sites]
            left = [swaps_per_cycle] * count
            while any(left):
                if auto is not None:
                    prefetch = min(auto.choose(count - left.count(0)), auto.largest)
                counts = [min(n, prefetch) for n in left]
                start = [rng.bit_generator.state for rng in streams] if prefetch > 1 else None
                t0 = time.perf_counter()  # the whole round, so that host work per candidate counts too
                moves, plans = self._propose(groups, streams, temps, counts)
                try:
                    changes, updates = self._changes(walkers, energies, sites, moves)
                except Exception as err:
                    if prefetch == 1:
                        raise
                    # memory pressure or a failure in a candidate that may never be used: rewind, shrink, retry
                    for rng, state in zip(streams, start):
                        rng.bit_generator.state = state
                    prefetch = max(1, prefetch // 2)
                    if auto is not None:
                        auto.largest = prefetch
                    warnings.warn(f"swap MC prefetch batch failed ({type(err).__name__}: {err}); retrying with "
                                  f"prefetch={prefetch}", RuntimeWarning, stacklevel=2)
                    continue
                consumed = taken = 0
                for s, plan in enumerate(plans):
                    used = 0
                    for row, before, after, variate in plan:
                        used += 1
                        delta = changes[row]
                        if not math.isfinite(delta):
                            raise ValueError("swap MC requires one finite potential energy per structure")
                        exact = sites is None or sites[s] is None
                        if not exact and abs(delta) <= recheck:
                            delta, exact = self._recheck(walkers[s], moves[row]), True
                        downhill = delta <= 0
                        if not downhill and before is None and temps[s] > 0:  # a lone proposal draws it now
                            variate = streams[s].exponential()
                        if (not downhill and not exact and variate is not None
                                and abs(variate * kB * temps[s] - delta) <= recheck):
                            delta = self._recheck(walkers[s], moves[row])
                            downhill = delta <= 0
                        ok = downhill or (variate is not None and variate * kB * temps[s] >= delta)
                        if ok:
                            _, i, j = moves[row]
                            if sites is None or sites[s] is None:  # the full path
                                walkers[s], energies[s] = updates[row]
                            else:
                                walkers[s].positions[[i, j]] = walkers[s].positions[[j, i]]
                                sites[s].accept(i, j, *updates[row])
                                energies[s] += delta
                            accepted[s] += 1
                            taken += 1
                            if before is not None:
                                # rewind to the serial stream: a downhill move draws no variate, an uphill one
                                # stops just after its variate, and later speculative draws are discarded
                                streams[s].bit_generator.state = before if downhill else after
                            break
                    left[s] -= used
                    consumed += used
                if auto is not None:
                    auto.record(len(moves), time.perf_counter() - t0, taken, consumed)
            if md_steps:
                for at in walkers:
                    at.set_momenta(None)
                # The MD normal generator multiplies its stream number into a signed int64.
                block_rng = np.random.default_rng([self.seed, cycle, 1])
                md_seed = int(block_rng.integers(1 << 28))
                md = MD(self.model, ensemble=NVT(Langevin(friction=friction)), seed=md_seed, timestep=timestep,
                        noise="hash", fix_com=False, max_atoms=self.max_atoms)
                results = md.run(walkers, steps=md_steps, temperature=temps.tolist(), structure_ids=ids)
                if any(r.failed for r in results):
                    raise RuntimeError(f"hybrid swap MC dynamics failed during cycle {cycle + 1}")
                walkers = [r.atoms for r in results]
                energies = np.array([r.energy for r in results])
                sites = None  # the sites moved
        if sites is not None:  # the full energies of the final structures, not sums of local changes
            used = [s for s, site in enumerate(sites) if site is not None]
            if used:
                energies[used] = self._energies([walkers[s] for s in used])
        results = []
        for at, energy, moves in zip(walkers, energies, accepted):
            at.calc = SinglePointCalculator(at, energy=float(energy))
            results.append(SwapResult(at, float(energy), cycles * swaps_per_cycle, int(moves)))
        return results[0] if single else results
