"""Canonical fixed-composition swap Monte Carlo, optionally alternating with NVT dynamics."""

from dataclasses import dataclass
import operator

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


class SwapMonteCarlo:
    """Swap positions of unlike atoms at fixed composition with a symmetric Metropolis proposal.

    Two different element types are chosen uniformly, then one atom of each type.
    Masses, charges and all other per-atom properties stay with their atoms.
    md_steps > 0 alternates each sweep with fixed-cell Langevin dynamics. Each block
    draws fresh Maxwell momenta; this samples configurations, not a continuous trajectory.
    """

    def __init__(self, model, *, seed=0, max_atoms=None, device=None, precision=None, radial=None, spline_tol=None,
                 dispersion=None, elements=None, spline_mem_budget=None, num_threads=None, head=None):
        from ..model import resolve_potential

        # a path takes the options of turbomace.load (#474); a loaded model must match them
        self.model = resolve_potential(model, "SwapMonteCarlo", needs=("compute",), device=device, precision=precision,
                                       radial=radial, spline_tol=spline_tol, dispersion=dispersion, elements=elements,
                                       spline_mem_budget=spline_mem_budget, num_threads=num_threads, head=head)
        self.seed = operator.index(seed)
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        _validate_batch_limits(max_atoms=max_atoms)
        self.max_atoms = max_atoms

    def _energies(self, structures):
        result = self.model.compute(structures, forces=False, stress=False, max_atoms=self.max_atoms)
        energies = np.asarray(result["energy"], dtype=np.float64)
        if energies.shape != (len(structures),) or not np.isfinite(energies).all():
            raise ValueError("swap MC requires one finite potential energy per structure")
        return energies

    def run(self, structures, *, temperature, cycles=1, swaps_per_cycle=1, md_steps=0, timestep=1.0,
            friction=0.01, structure_ids=None):
        """Run independent walkers; temperature is in K, timestep in fs and friction in inverse fs."""
        structures, single = _structure_list(structures)
        cycles, swaps_per_cycle, md_steps = map(operator.index, (cycles, swaps_per_cycle, md_steps))
        if cycles < 0 or swaps_per_cycle < 1 or md_steps < 0:
            raise ValueError("cycles and md_steps must be nonnegative and swaps_per_cycle positive")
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
            for _ in range(swaps_per_cycle):
                trials = []
                for at, by_type, rng in zip(walkers, groups, streams):
                    a, b = rng.choice(len(by_type), 2, replace=False)
                    i, j = rng.choice(by_type[a]), rng.choice(by_type[b])
                    trial = at.copy()
                    trial.positions[[i, j]] = trial.positions[[j, i]]
                    trials.append(trial)
                candidates = self._energies(trials)
                for s, (rng, trial) in enumerate(zip(streams, trials)):
                    delta = candidates[s] - energies[s]
                    if delta <= 0 or (temps[s] > 0 and rng.exponential() * kB * temps[s] >= delta):
                        walkers[s], energies[s] = trial, candidates[s]
                        accepted[s] += 1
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
