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

    def _propose(self, walkers, groups, streams, temps, counts):
        """Draw counts[s] speculative proposals per walker, recording the stream state after each draw."""
        trials, plans = [], []
        for s, k in enumerate(counts):
            plan = []
            at, by_type, rng = walkers[s], groups[s], streams[s]
            for _ in range(k):
                a, b = rng.choice(len(by_type), 2, replace=False)
                i, j = rng.choice(by_type[a]), rng.choice(by_type[b])
                trial = at.copy()
                trial.positions[[i, j]] = trial.positions[[j, i]]
                if k == 1:  # nothing to speculate on: the variate is drawn when it is needed, as in serial
                    plan.append((len(trials), None, None, None))
                else:
                    before = rng.bit_generator.state
                    # the serial rule draws this variate only for an uphill move at positive temperature
                    variate = rng.exponential() if temps[s] > 0 else None
                    after = rng.bit_generator.state if variate is not None else before
                    plan.append((len(trials), before, after, variate))
                trials.append(trial)
            plans.append(plan)
        return trials, plans

    def run(self, structures, *, temperature, cycles=1, swaps_per_cycle=1, md_steps=0, timestep=1.0,
            friction=0.01, structure_ids=None, prefetch=1):
        """Run independent walkers; temperature is in K, timestep in fs and friction in inverse fs.

        prefetch is the most proposals per walker evaluated in one model call (see the class docstring), or
        "auto" to choose it from the run's acceptance and measured call times (up to 16, and 1 when that wins).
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
        streams = [np.random.default_rng([self.seed, i, 0]) for i in ids]
        accepted = np.zeros(count, dtype=int)
        energies = self._energies(walkers)
        for cycle in range(cycles):
            left = [swaps_per_cycle] * count
            while any(left):
                if auto is not None:
                    prefetch = min(auto.choose(count - left.count(0)), auto.largest)
                counts = [min(n, prefetch) for n in left]
                start = [rng.bit_generator.state for rng in streams] if prefetch > 1 else None
                t0 = time.perf_counter()  # the whole round, so that host work per candidate counts too
                trials, plans = self._propose(walkers, groups, streams, temps, counts)
                try:
                    candidates = self._energies(trials, check=False)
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
                        energy = float(candidates[row])
                        if not math.isfinite(energy):
                            raise ValueError("swap MC requires one finite potential energy per structure")
                        delta = energy - energies[s]
                        downhill = delta <= 0
                        if before is None:  # a lone proposal
                            ok = downhill or (temps[s] > 0 and streams[s].exponential() * kB * temps[s] >= delta)
                        else:
                            ok = downhill or (variate is not None and variate * kB * temps[s] >= delta)
                        if ok:
                            walkers[s], energies[s] = trials[row], energy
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
                    auto.record(len(trials), time.perf_counter() - t0, taken, consumed)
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
        results = []
        for at, energy, moves in zip(walkers, energies, accepted):
            at.calc = SinglePointCalculator(at, energy=float(energy))
            results.append(SwapResult(at, float(energy), cycles * swaps_per_cycle, int(moves)))
        return results[0] if single else results
