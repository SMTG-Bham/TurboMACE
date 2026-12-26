"""Independent regional acceptances at fixed sites (#1099)."""

import time

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator

from .._validation import count, number
from ._swap_sums import SiteGraph, Stages, StoredSums, ranges
from .surrogate_swap import ShellSurrogate, SurrogateSwapResult, _cheap_acceptance, _correction_acceptance
from .swap import _local_layers


class _Regions:
    """Pick disjoint influence sets using positions and edges only, before looking at the occupation."""

    def __init__(self, atoms, graph, layers, shell, radius):
        from ase.neighborlist import neighbor_list

        self.graph, self.layers, self.shell = graph, layers, shell
        self.all = np.arange(len(atoms))
        src, dst = neighbor_list("ij", atoms, radius, self_interaction=True)
        ptr = np.searchsorted(src, np.arange(len(atoms) + 1))
        self.spheres = [np.unique(dst[a:b]) for a, b in zip(ptr[:-1], ptr[1:])]
        self.centers = np.flatnonzero([len(sites) > 1 for sites in self.spheres])
        if not len(self.centers):
            raise ValueError("region_radius must include at least two distinct sites in a region")

    def choose(self, rng):
        """Yield sites and every model energy that can depend on them."""
        forbidden = np.zeros(self.graph.n, dtype=bool)
        shell = self.shell
        for center in rng.permutation(self.centers):
            if forbidden[center]:
                continue
            sites = self.spheres[center]
            if forbidden[sites].any():
                continue
            # A site energy reaches L edges. The next region must have no site
            # within 2L edges, including across faces of a periodically repeated cell.
            distance = self.graph.hops(sites, 2 * self.layers)
            forbidden |= distance >= 0
            # Even a long shell absent from the model graph cannot span regions.
            edges = ranges(shell.ptr[sites], shell.ptr[sites + 1])
            forbidden[shell.dst[edges]] = True
            yield sites, np.flatnonzero((distance >= 0) & (distance <= self.layers))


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


def run_regions(driver, structure, beta, blocks, steps, surrogate, observe, radius, global_interval, local):
    """One joint endpoint evaluation, then independent decisions over its affected site rows."""
    start = time.perf_counter()
    radius = number("region_radius", radius)
    if global_interval is not None:
        global_interval = count("global_interval", global_interval)
    if not isinstance(local, bool):
        raise ValueError("local must be True or False for regional swaps")
    if type(surrogate) is not ShellSurrogate:
        raise TypeError("regional swaps require a frozen ShellSurrogate with known pair edges")
    if surrogate.n != len(structure) or not np.array_equal(surrogate.species, np.unique(structure.numbers)):
        raise ValueError("the surrogate must have the same site count and elements as the structure")
    if not np.array_equal(surrogate.J, surrogate.J.transpose(0, 2, 1)) or not np.isfinite(surrogate.J).all():
        raise ValueError("the surrogate needs finite symmetric pair energies")
    model = driver.model
    layers = _local_layers(model)
    if layers is None or "compute" in vars(model):
        raise ValueError("regional swaps need a TurboMACE model with local site energies")
    if local and model.is_cuda:
        raise ValueError("regional swaps with local=True need a CPU model")
    graph = StoredSums(Stages(model), structure) if local else SiteGraph(model, structure)
    layout = _Regions(structure, graph, layers, surrogate, radius)
    nodes = graph.site_energy if local else _node_energies(driver, structure)
    trial = structure.copy()
    numbers = structure.numbers.copy()
    geometry = np.random.default_rng([driver.seed, 0, 3])
    rng = np.random.default_rng([driver.seed, 0, 4])
    trace, observations = np.empty(blocks), []
    calls = 1
    accepted = returns = cheap = 0
    attempts = proposed = kept = changed = 0
    for b in range(blocks):
        whole = global_interval is not None and (b + 1) % global_interval == 0
        groups = [(layout.all, layout.all)] if whole else layout.choose(geometry)
        trial.numbers[:] = numbers
        labels = np.full(len(numbers), -1, dtype=np.int64)
        changes = []
        for sites, targets in groups:
            attempts += 1
            moved, change = _propose(trial.numbers, sites, steps, surrogate, beta, rng)
            cheap += moved
            if np.any(trial.numbers[sites] != numbers[sites]):
                labels[targets] = len(changes)
                changes.append(change)
        if not changes:
            returns += 1
        else:
            proposed += len(changes)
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
            kept += int(decisions.sum())
        trace[b] = nodes.sum(dtype=np.float64)
        if observe is not None:
            observations.append(observe(numbers.copy()))
    final = structure.copy()
    final.numbers = numbers
    energy = float(nodes.sum(dtype=np.float64))
    final.calc = SinglePointCalculator(final, energy=energy)
    return SurrogateSwapResult(final, energy, blocks, steps, calls, accepted, returns, cheap, trace,
                               observations, time.perf_counter() - start, attempts, proposed, kept, changed)
