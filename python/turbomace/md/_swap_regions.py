"""Independent and grouped regional acceptances at fixed sites (#1099)."""

import time

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator

from .._validation import count, number
from ._swap_sums import SiteGraph, Stages, StoredSums, ranges
from .surrogate_swap import ShellSurrogate, SurrogateSwapResult, _cheap_acceptance, _correction_acceptance
from .swap import _local_layers


class _Regions:
    """Pick regions using only geometry. A specified gap allows the model reaches to overlap."""

    def __init__(self, atoms, graph, layers, shell, radius, gap=None):
        from ase.neighborlist import neighbor_list

        self.graph, self.layers, self.shell = graph, layers, shell
        self.spacing = None if gap is None else 2 * radius + gap
        if gap is not None:
            # The same sites are sampled in a different order in every block.
            # Keep the three coordinate rows contiguous for the repeated gathers.
            self.coords = np.ascontiguousarray(atoms.get_positions().T)
            self.cell, self.pbc = atoms.get_cell(), atoms.get_pbc()
            self.box = self.cell.diagonal()[:, None] if self.cell.orthorhombic and self.pbc.all() else None
        self.all = np.arange(len(atoms))
        src, dst = neighbor_list("ij", atoms, radius, self_interaction=True)
        ptr = np.searchsorted(src, np.arange(len(atoms) + 1))
        self.spheres = [np.unique(dst[a:b]) for a, b in zip(ptr[:-1], ptr[1:])]
        self.centers = np.flatnonzero([len(sites) > 1 for sites in self.spheres])
        if not len(self.centers):
            raise ValueError("region_radius must include at least two distinct sites in a region")

    def _spaced(self, center, candidates):
        """Keep only sufficiently distant centres, without building a pair list at the longer spacing."""
        if not len(candidates):
            return candidates
        offsets = np.take(self.coords, candidates, axis=1)
        offsets -= self.coords[:, center, None]
        if self.box is not None:
            offsets -= self.box * np.rint(offsets / self.box)
        elif self.pbc.any():
            from ase.geometry import find_mic

            _, d = find_mic(offsets.T, self.cell, self.pbc)
            return candidates[d >= self.spacing]
        return candidates[np.linalg.norm(offsets, axis=0) >= self.spacing]

    def choose(self, rng):
        """Yield sites and, for the separated schedule, the energies that can depend on them."""
        forbidden = np.zeros(self.graph.n, dtype=bool)
        shell = self.shell
        remaining = rng.permutation(self.centers)
        while len(remaining):
            center, remaining = remaining[0], remaining[1:]
            sites = self.spheres[center]
            if forbidden[sites].any():
                continue
            if self.spacing is None:
                # The next region must have no site within 2L model edges of any of these sites.
                distance = self.graph.hops(sites, 2 * self.layers)
                forbidden |= distance >= 0
                targets = np.flatnonzero((distance >= 0) & (distance <= self.layers))
            else:
                forbidden[sites] = True
                targets = None  # find the reach of just the changed sites after the cheap moves
            # Even a long shell absent from the model graph cannot span regions.
            edges = ranges(shell.ptr[sites], shell.ptr[sites + 1])
            forbidden[shell.dst[edges]] = True
            # Keep the shuffled order and skip whole sets of blocked centres at a time.
            remaining = remaining[~forbidden[remaining]]
            if self.spacing is not None:
                remaining = self._spaced(center, remaining)
            yield sites, targets


def _partition(labels, reaches):
    """Label each affected site by component, returning the component of each nontrivial proposal.

    Two regions reaching the same site must share a decision, even via a chain of overlaps. Only
    the sets of changed sites enter this rule. Exchanging the endpoints of accepted regions and
    leaving rejected ones alone therefore gives the same partition on the reverse path.
    """
    parent = list(range(len(reaches)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, sites in enumerate(reaches):
        old = labels[sites]
        for j in np.unique(old[old >= 0]):
            left, right = root(i), root(int(j))
            parent[max(left, right)] = min(left, right)
        labels[sites] = i
    _, groups = np.unique([root(i) for i in range(len(reaches))], return_inverse=True)
    touched = labels >= 0
    labels[touched] = groups[labels[touched]]
    return groups


def _propose(numbers, sites, steps, surrogate, beta, rng):
    """A fixed power of a symmetric-site Metropolis kernel. Like pairs count as self-transitions."""
    accepted, change = 0, 0.
    for i, j in rng.choice(sites, size=(steps, 2)):
        if numbers[i] == numbers[j]:
            continue
        delta = surrogate.delta(numbers, i, j)
        if not np.isfinite(delta):
            raise ValueError("non-finite regional surrogate change")
        if delta <= 0 or rng.random() < _cheap_acceptance(delta, beta):
            numbers[i], numbers[j] = numbers[j], numbers[i]
            change += delta
            accepted += 1
    return accepted, change


def _node_energies(driver, atoms):
    result = driver.model.compute([atoms], node_energy=True, forces=False, stress=False, max_atoms=driver.max_atoms)
    nodes = np.asarray(result["node_energy"], dtype=np.float64)
    if nodes.shape != (len(atoms),) or not np.isfinite(nodes).all():
        raise ValueError("regional swap MC needs one finite model energy per site")
    return nodes.copy()


def run_regions(driver, structure, beta, blocks, steps, surrogate, observe, radius, global_interval, local, gap):
    """One joint endpoint evaluation, then one decision per disjoint set of affected rows."""
    start = time.perf_counter()
    radius = number("region_radius", radius)
    if gap is not None:
        gap = number("region_gap", gap, positive=False, minimum=0)
    if global_interval is not None:
        global_interval = count("global_interval", global_interval)
    if not isinstance(local, bool):
        raise ValueError("local must be True or False for regional swaps")
    if type(surrogate) is not ShellSurrogate:
        raise TypeError("regional swaps require a frozen ShellSurrogate with known pair edges")
    model = driver.model
    layers = _local_layers(model)
    if layers is None or "compute" in vars(model):
        raise ValueError("regional swaps need a TurboMACE model with local site energies")
    if local and model.is_cuda:
        raise ValueError("regional swaps with local=True need a CPU model")
    graph = StoredSums(Stages(model), structure) if local else SiteGraph(model, structure)
    layout = _Regions(structure, graph, layers, surrogate, radius, gap)
    nodes = graph.site_energy if local else _node_energies(driver, structure)
    trial = structure.copy()
    numbers = structure.numbers.copy()
    geometry = np.random.default_rng([driver.seed, 0, 3])
    rng = np.random.default_rng([driver.seed, 0, 4])
    trace, observations = np.empty(blocks), []
    calls = 1
    accepted = returns = cheap = 0
    attempts = proposed = kept = changed = 0
    corrections = largest = 0
    for b in range(blocks):
        whole = global_interval is not None and (b + 1) % global_interval == 0
        groups = [(layout.all, layout.all)] if whole else layout.choose(geometry)
        trial.numbers[:] = numbers
        labels = np.full(len(numbers), -1, dtype=np.int64)
        changes, reaches = [], []
        for sites, targets in groups:
            attempts += 1
            moved, change = _propose(trial.numbers, sites, steps, surrogate, beta, rng)
            cheap += moved
            different = trial.numbers[sites] != numbers[sites]
            if different.any():
                if targets is None:
                    reaches.append(np.flatnonzero(graph.hops(sites[different], layers) >= 0))
                else:
                    labels[targets] = len(changes)
                changes.append(change)
        if not changes:
            returns += 1
        else:
            proposed += len(changes)
            sizes = None
            if reaches:
                components = _partition(labels, reaches)
                sizes = np.bincount(components)
                changes = np.bincount(components, weights=changes)
            corrections += len(changes)
            largest = max(largest, int(sizes.max()) if sizes is not None else 1)
            calls += 1
            if local:
                seeds = np.flatnonzero(trial.numbers != numbers)
                rows, new = graph.propose_sites(seeds, model.species_of(trial.numbers[seeds]))
                if not np.isfinite(new).all():
                    raise ValueError("regional swap MC needs finite trial energies")
            else:
                rows = np.flatnonzero(labels >= 0)
                new = _node_energies(driver, trial)[rows]
            delta = np.bincount(labels[rows], weights=new - nodes[rows], minlength=len(changes))
            decisions = np.array([rng.random() < _correction_acceptance(de, dh, beta)
                                  for de, dh in zip(delta, changes)])
            take = labels >= 0
            take[take] = decisions[labels[take]]
            if local:
                graph.accept_sites(take)
                nodes = graph.site_energy  # a periodic rebuild can replace the array
            else:
                keep = take[rows]
                nodes[rows[keep]] = new[keep]
            changed += int(np.count_nonzero(take & (trial.numbers != numbers)))
            numbers[take] = trial.numbers[take]
            accepted += int(decisions.any())
            kept += int(decisions.sum() if sizes is None else sizes[decisions].sum())
        trace[b] = nodes.sum(dtype=np.float64)
        if observe is not None:
            observations.append(observe(numbers.copy()))
    final = structure.copy()
    final.numbers = numbers
    energy = float(nodes.sum(dtype=np.float64))
    final.calc = SinglePointCalculator(final, energy=energy)
    return SurrogateSwapResult(final, energy, blocks, steps, calls, accepted, returns, cheap, trace,
                               observations, time.perf_counter() - start, attempts, proposed, kept, changed,
                               corrections, largest)
