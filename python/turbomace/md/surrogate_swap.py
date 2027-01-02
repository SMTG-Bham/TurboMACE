"""Fixed-site swap Monte Carlo in blocks of cheap surrogate swaps with one corrected model energy (#794).

From the current occupation x a block makes a fixed number k of ordinary Metropolis swaps on a frozen, cheap energy H
of the site occupation (rejections included) and reaches y. If y is x, the block keeps x without a model call.
Otherwise the model energy E(y) is evaluated once and y is accepted with probability

    min(1, exp(-beta [(E(y) - E(x)) - (H(y) - H(x))])).

The k-step surrogate chain is reversible with respect to exp(-beta H), which supplies the proposal ratio, so the blocks
sample exp(-beta E) exactly whatever H is; a poor H only lowers the acceptance. For k = 1 this is delayed acceptance.
One observation is counted per block. H must not change during sampling (fit it on a pilot set that is then discarded).
"""

import math
import operator
import time
from dataclasses import dataclass, field

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator

from ..units import kB


class ShellSurrogate:
    """Pair energies by neighbour shell: ``H = c + sum_s sum_{a<=b} J[s, a, b] N_s(a, b)``.

    ``N_s(a, b)`` counts the site pairs of shell ``s`` occupied by species ``a`` and ``b`` (periodic images included).
    Shells are the clusters of site-pair distances separated by gaps wider than ``gap`` (Angstrom), nearest first.
    """

    def __init__(self, atoms, shells=2, gap=0.25, cutoff=None):
        from ase.neighborlist import neighbor_list

        self.shells = operator.index(shells)
        if self.shells < 1:
            raise ValueError("shells must be positive")
        n = len(atoms)
        if cutoff is None:
            cutoff = 3.0
            while True:  # widen until the requested shells and the gap after the last one are inside
                i, j, d = neighbor_list("ijd", atoms, cutoff)
                edges = _shell_edges(d, gap)
                if len(d) and len(edges) >= self.shells:
                    break
                if cutoff > 30.0:
                    raise ValueError("could not find the requested neighbour shells within 30 A")
                cutoff *= 1.3
        else:
            i, j, d = neighbor_list("ijd", atoms, cutoff)
            edges = _shell_edges(d, gap)
        shell = np.searchsorted(edges, d, side="right")  # 0 for the first cluster, ...
        keep = shell < self.shells
        i, j, shell = i[keep], j[keep], shell[keep]
        order = np.lexsort((j, i))
        self.src, self.dst, self.shell = i[order], j[order], shell[order]
        self.ptr = np.searchsorted(self.src, np.arange(n + 1))
        self.radii = [float(d[(np.searchsorted(edges, d, side="right") == s)].mean()) for s in range(self.shells)]
        self.species = np.unique(atoms.numbers)
        self.lut = np.full(int(self.species.max()) + 1, -1, dtype=np.int64)
        self.lut[self.species] = np.arange(len(self.species))
        self.n = n
        m = len(self.species)
        self.pairs = [(a, b) for a in range(m) for b in range(a, m)]
        self.J = np.zeros((self.shells, m, m))
        self.offset = 0.0

    def features(self, numbers):
        """Pair counts ``N_s(a, b)`` for ``a <= b``, shell by shell."""
        code = self.lut[np.asarray(numbers)]
        m = len(self.species)
        directed = np.bincount((self.shell * m + code[self.src]) * m + code[self.dst],
                               minlength=self.shells * m * m).reshape(self.shells, m, m)
        out = [directed[s, a, b] / (2.0 if a == b else 1.0) for s in range(self.shells) for a, b in self.pairs]
        return np.array(out)

    def fit(self, occupations, energies):
        """Least squares (minimum norm: at fixed composition some counts are linearly dependent) with a constant.
        Returns the root-mean-square residual in eV."""
        X = np.array([self.features(x) for x in occupations])
        X = np.hstack([X, np.ones((len(X), 1))])
        y = np.asarray(energies, dtype=np.float64)
        w, *_ = np.linalg.lstsq(X, y, rcond=None)
        k = 0
        for s in range(self.shells):
            for a, b in self.pairs:
                self.J[s, a, b] = self.J[s, b, a] = w[k]
                k += 1
        self.offset = float(w[-1])
        return float(np.sqrt(np.mean((X @ w - y) ** 2)))

    def energy(self, numbers):
        f = self.features(numbers)
        return self.offset + float(sum(self.J[s, a, b] * f[s * len(self.pairs) + k]
                                       for s in range(self.shells) for k, (a, b) in enumerate(self.pairs)))

    def delta(self, numbers, i, j):
        """``H`` after exchanging the occupants of sites ``i`` and ``j`` minus ``H`` before."""
        if i == j:
            return 0.0
        lut, ptr = self.lut, self.ptr
        # Join the two outgoing rows in proposal order. Their lengths can
        # differ, and a row can reach the same site in several images.
        ni, nj = ptr[i + 1] - ptr[i], ptr[j + 1] - ptr[j]
        idx = np.arange(ptr[i], ptr[i] + ni + nj)
        idx[ni:] += ptr[j] - ptr[i + 1]
        dst, sh = self.dst[idx], self.shell[idx]
        zi, zj = lut[numbers[i]], lut[numbers[j]]
        b = lut[numbers[dst]]
        a = np.empty_like(b)
        a[:ni], a[ni:] = zi, zj
        before = self.J[sh, a, b]
        a[:ni], a[ni:] = zj, zi
        on_i, on_j = dst == i, dst == j
        b[on_i], b[on_j] = zj, zi
        # H = 1/2 sum over directed edges; the edges into i and j are the reverses of those out of them
        weight = np.where(on_i | on_j, 0.5, 1.0)
        return float((weight * (self.J[sh, a, b] - before)).sum())


def _shell_edges(d, gap):
    """Distance thresholds between clusters of ``d`` separated by more than ``gap``."""
    u = np.unique(np.round(d, 6))
    if len(u) < 2:
        return np.zeros(0)
    jumps = np.flatnonzero(np.diff(u) > gap)
    return (u[jumps] + u[jumps + 1]) / 2


class _Callable:
    """A user surrogate: any callable of the site occupation (atomic numbers by site) returning eV."""

    def __init__(self, fn):
        self.fn = fn

    def energy(self, numbers):
        return float(self.fn(numbers))

    def delta(self, numbers, i, j):
        y = numbers.copy()
        y[i], y[j] = numbers[j], numbers[i]
        return float(self.fn(y)) - float(self.fn(numbers))


def _as_surrogate(surrogate):
    if surrogate is None:
        raise ValueError("a surrogate is required: SurrogateSwapMonteCarlo.fit or a callable of the occupation")
    if hasattr(surrogate, "delta") and hasattr(surrogate, "energy"):
        return surrogate
    if callable(surrogate):
        return _Callable(surrogate)
    raise TypeError("surrogate must be a ShellSurrogate, an object with energy() and delta(), or a callable")


def _cheap_acceptance(delta, beta):
    """Metropolis acceptance of one surrogate swap."""
    return 1.0 if delta <= 0 else math.exp(-beta * delta)


def _correction_acceptance(model_change, surrogate_change, beta):
    """Acceptance of a block's endpoint: the model change less the surrogate change the block already accounted for."""
    excess = model_change - surrogate_change
    return 1.0 if excess <= 0 else math.exp(-beta * excess)


def _proposals(numbers):
    """Every swap the proposal can make from ``numbers`` with its probability: two different species uniformly, then
    one site of each uniformly. Symmetric at fixed composition. For tests; ``run`` draws from the same rule."""
    types = np.unique(numbers)
    sites = [np.flatnonzero(numbers == z) for z in types]
    t = len(types)
    out = []
    for a in range(t):
        for b in range(t):
            if a == b:
                continue
            p = 1.0 / (t * (t - 1) * len(sites[a]) * len(sites[b]))
            out.extend((int(i), int(j), p) for i in sites[a] for j in sites[b])
    return out


@dataclass
class SurrogateSwapResult:
    """Final configuration, energy (eV), counts and one energy and observation per block.

    With regions, ``accepted`` counts blocks that change the occupation and ``returns`` those
    with no proposed changes. ``region_attempts`` counts regions including null moves and
    whole-cell regions, ``region_proposals`` their nontrivial endpoints, ``region_accepted``
    their accepted changes and ``changed_sites`` the total accepted site changes between
    endpoints. ``correction_groups`` counts independent decisions and ``max_group_size`` the
    largest number of nontrivial regions sharing one. ``model_calls`` counts the initial
    evaluation and joint endpoint evaluations.
    """

    atoms: object
    energy: float
    blocks: int
    steps: int
    model_calls: int
    accepted: int
    returns: int
    cheap_accepted: int
    energies: np.ndarray
    observations: list = field(default_factory=list)
    seconds: float = 0.0
    region_attempts: int = 0
    region_proposals: int = 0
    region_accepted: int = 0
    changed_sites: int = 0
    correction_groups: int = 0
    max_group_size: int = 0


@dataclass
class SurrogateFit:
    """A fitted surrogate and its pilot: sample count, residual (eV) and the seconds spent (model energies and fit)."""

    surrogate: ShellSurrogate
    samples: int
    rmse: float
    seconds: float


def _frozen(surrogate, structure):
    if isinstance(surrogate, SurrogateFit):
        surrogate = surrogate.surrogate
    h = _as_surrogate(surrogate)
    if isinstance(h, ShellSurrogate):
        if h.n != len(structure) or not np.array_equal(h.species, np.unique(structure.numbers)):
            raise ValueError("the surrogate must have the same site count and elements as the structure")
        if not np.array_equal(h.J, h.J.transpose(0, 2, 1)) or not np.isfinite(h.J).all():
            raise ValueError("the surrogate needs finite symmetric pair energies")
    return h


def _schedule(blocks, steps, temperature, count):
    blocks, steps = operator.index(blocks), operator.index(steps)
    if blocks < 0 or steps < 1:
        raise ValueError("blocks must be nonnegative and steps positive")
    temps = np.broadcast_to(np.asarray(temperature, dtype=float), (count,))
    if not (np.isfinite(temps) & (temps > 0)).all():
        raise ValueError("surrogate swap MC needs a positive temperature")
    return blocks, steps, 1. / (kB * temps)


class _Chain:
    """Random stream and occupation index of one walker. A model evaluation can be shared with other walkers."""

    def __init__(self, structure, energy, surrogate, beta, seed, blocks):
        self.atoms = structure.copy()
        self.numbers = self.atoms.numbers
        self.rng = np.random.default_rng([seed, 0, 0])
        self.surrogate, self.beta = surrogate, float(beta)
        self.energy = float(energy)
        self.trace, self.observations = np.empty(blocks), []
        self.accepted = self.returns = self.cheap = 0
        self.members = [np.flatnonzero(self.numbers == z) for z in np.unique(self.numbers)]
        self.slot = np.empty(len(self.numbers), dtype=np.int64)
        self.kind = np.empty(len(self.numbers), dtype=np.int64)
        for t, m in enumerate(self.members):
            self.slot[m], self.kind[m] = np.arange(len(m)), t

    def exchange(self, i, j):
        a, b = self.kind[i], self.kind[j]
        self.members[a][self.slot[i]], self.members[b][self.slot[j]] = j, i
        self.slot[i], self.slot[j] = self.slot[j], self.slot[i]
        self.kind[i], self.kind[j] = b, a
        self.numbers[i], self.numbers[j] = self.numbers[j], self.numbers[i]

    def propose(self, steps):
        before = {}
        self.done, self.change = [], 0.
        rng = self.rng
        for _ in range(steps):
            a, b = rng.choice(len(self.members), 2, replace=False)
            i, j = int(rng.choice(self.members[a])), int(rng.choice(self.members[b]))
            d = self.surrogate.delta(self.numbers, i, j)
            if not math.isfinite(d):
                raise ValueError("non-finite surrogate energy change")
            if d <= 0 or rng.random() < _cheap_acceptance(d, self.beta):
                before.setdefault(i, self.numbers[i])
                before.setdefault(j, self.numbers[j])
                self.exchange(i, j)
                self.done.append((i, j))
                self.change += d
                self.cheap += 1
        if all(self.numbers[i] == z for i, z in before.items()):
            self.returns += 1
            return False
        return True

    def correct(self, new):
        if self.rng.random() < _correction_acceptance(new - self.energy, self.change, self.beta):
            self.energy = new
            self.accepted += 1
        else:
            for i, j in reversed(self.done):
                self.exchange(i, j)

    def result(self, steps, seconds):
        self.atoms.calc = SinglePointCalculator(self.atoms, energy=self.energy)
        blocks = len(self.trace)
        return SurrogateSwapResult(self.atoms, self.energy, blocks, steps, 1 + blocks - self.returns,
                                   self.accepted, self.returns, self.cheap, self.trace, self.observations, seconds)


class SurrogateSwapMonteCarlo:
    """Swap Monte Carlo at fixed sites in blocks of ``steps`` surrogate swaps with one corrected model energy.

    Sites keep their positions; a swap exchanges the atomic numbers of two sites, so the structure must carry no
    other per-atom data (masses, momenta, charges, tags, magnetic moments) and no constraints. The model's energy must
    depend on the occupation only (fixed positions and cell). Temperatures must be positive. See the module docstring.
    """

    def __init__(self, model, *, seed=0, max_atoms=None, device=None, precision=None):
        from ..model import resolve_potential

        self.model = resolve_potential(model, "SurrogateSwapMonteCarlo", needs=("compute",), device=device,
                                       precision=precision)
        self.seed = operator.index(seed)
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        self.max_atoms = max_atoms

    def _energies(self, structures):
        out = self.model.compute(structures, forces=False, stress=False, max_atoms=self.max_atoms)
        energies = np.asarray(out["energy"], dtype=np.float64).reshape(-1)
        if energies.shape != (len(structures),) or not np.isfinite(energies).all():
            raise ValueError("surrogate swap MC requires one finite potential energy per structure")
        return energies

    @staticmethod
    def _check(structure):
        from ase import Atoms

        if not isinstance(structure, Atoms):
            raise TypeError("surrogate swap MC runs one ase.Atoms structure")
        if structure.constraints:
            raise NotImplementedError("surrogate swap MC requires unconstrained structures")
        extra = set(structure.arrays) - {"numbers", "positions"}
        if extra:
            raise ValueError("surrogate swap MC exchanges atomic numbers at fixed sites, so the structure must carry "
                             f"no other per-atom data (found {sorted(extra)})")
        if len(np.unique(structure.numbers)) < 2:
            raise ValueError("surrogate swap MC requires at least two elements")

    def fit(self, structure, *, samples=64, shells=2, gap=0.25, batch=8):
        """Fit a :class:`ShellSurrogate` on a pilot set: ``samples`` occupations at the structure's composition, half
        random and half a random number of random swaps away from the structure, with their model energies. The pilot
        is discarded; the returned surrogate is frozen."""
        self._check(structure)
        t0 = time.perf_counter()
        rng = np.random.default_rng([self.seed, 0, 2])
        x = structure.numbers.copy()
        n = len(x)
        occupations = [x.copy()]
        while len(occupations) < samples:
            y = x.copy()
            if len(occupations) % 2:
                rng.shuffle(y)
            else:
                for _ in range(int(rng.integers(1, max(2, n // 4)))):
                    i, j = rng.integers(n, size=2)
                    y[i], y[j] = y[j], y[i]
            occupations.append(y)
        energies = []
        for k in range(0, len(occupations), batch):
            trials = []
            for y in occupations[k:k + batch]:
                trial = structure.copy()
                trial.numbers = y
                trials.append(trial)
            energies.extend(self._energies(trials).tolist())
        surrogate = ShellSurrogate(structure, shells=shells, gap=gap)
        rmse = surrogate.fit(occupations, energies)
        return SurrogateFit(surrogate, len(occupations), rmse, time.perf_counter() - t0)

    def run(self, structure, *, temperature, blocks, steps=4, surrogate, observe=None, region_radius=None,
            global_interval=10, local=False, region_gap=None):
        """Run ``blocks`` blocks of ``steps`` surrogate swaps each, with ``temperature`` in K.
        ``observe(numbers)`` is called after every block with the occupation (atomic numbers by site).

        Give ``region_radius`` in Å to propose ``steps`` random site pairs in each of several
        separated spheres. Rejections and like pairs count. All proposals share a single
        model evaluation. By default their model reaches are disjoint. With a nonnegative
        ``region_gap`` in Å between sphere surfaces, reaches may overlap. All regions whose
        changes can affect a common site energy share one joint correction, transitively.
        No surrogate edge may join two spheres in either schedule. Requires a local TurboMACE
        potential and a frozen :class:`ShellSurrogate`. With ``local=True``, the CPU updates
        stored message sums for the affected sites. Every ``global_interval`` blocks, use
        the entire cell as one region to mix distant sites. Passing None disables global
        blocks and can prevent exchange between disconnected regions.
        """
        self._check(structure)
        surrogate = _frozen(surrogate, structure)
        blocks, steps, beta = _schedule(blocks, steps, temperature, 1)
        if region_radius is not None:
            from ._swap_regions import run_regions

            return run_regions(self, structure, float(beta[0]), blocks, steps, surrogate, observe, region_radius,
                               global_interval, local, region_gap)
        if local or global_interval != 10 or region_gap is not None:
            raise ValueError("local, global_interval and region_gap require region_radius")
        return self._run_batch([structure], beta, blocks, steps, [surrogate], observe, [self.seed])[0]

    def run_many(self, structures, *, temperature, blocks, steps=4, surrogate, observe=None, seeds=None):
        """Evaluate the changed endpoints of independent fixed-site chains together.

        Pass a sequence of structures. Temperature in K and the frozen surrogate may
        each be shared or supplied per walker. Use a list or tuple for per-walker
        surrogates. A shared shell fit must have the same site indexing on every
        structure. Use one distinct nonnegative seed per walker (default the sampler
        seed plus the walker index). Each stream follows a separate :meth:`run`
        with its own seed, up to model rounding in different batches.

        Returns
        -------
        list of SurrogateSwapResult
            One result per input in order. Each result counts the evaluations
            that included that walker. All report the elapsed time of the batch.
            As in :meth:`run`, the observer receives a copy of the occupation
            after every block, including rejections and returns.
        """
        structures = list(structures)
        n = len(structures)
        blocks, steps, beta = _schedule(blocks, steps, temperature, n)
        seeds = list(range(self.seed, self.seed + n)) if seeds is None else [operator.index(s) for s in seeds]
        if len(seeds) != n or len(set(seeds)) != n or any(s < 0 for s in seeds):
            raise ValueError("seeds must give one distinct nonnegative seed per walker")
        models = surrogate if isinstance(surrogate, (list, tuple)) else [surrogate] * n
        if len(models) != n:
            raise ValueError("provide one surrogate per walker or a shared surrogate")
        for structure in structures:
            self._check(structure)
        models = [_frozen(h, at) for h, at in zip(models, structures)]
        return self._run_batch(structures, beta, blocks, steps, models, observe, seeds)

    def _run_batch(self, structures, beta, blocks, steps, models, observe, seeds):
        if not structures:
            return []
        start = time.perf_counter()
        energies = self._energies(structures)
        walkers = [_Chain(*args, blocks) for args in zip(structures, energies, models, beta, seeds)]
        for block in range(blocks):
            active = [w for w in walkers if w.propose(steps)]
            if active:
                for w, energy in zip(active, self._energies([w.atoms for w in active])):
                    w.correct(float(energy))
            for w in walkers:
                w.trace[block] = w.energy
                if observe is not None:
                    w.observations.append(observe(w.numbers.copy()))
        seconds = time.perf_counter() - start
        return [w.result(steps, seconds) for w in walkers]
