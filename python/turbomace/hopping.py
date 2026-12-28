"""Global optimisation by independent, batched searches over relaxed structures."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from ase import Atoms, units
from ase.constraints import FixAtoms, FixCartesian

from ._batching import _structure_list
from ._validation import count, number
from .model import resolve_potential


@dataclass(frozen=True)
class Hop:
    """One proposal, including rejected and failed trials.

    Energies are in eV. The temperature (K) and displacement (Angstrom)
    describe the proposal before adaptation. ``energy`` is None when
    there was no converged quench. ``current_energy`` and ``best_energy``
    describe the walk after the decision.
    """

    step: int
    energy: float | None
    current_energy: float
    best_energy: float
    accepted: bool
    outcome: str
    relax_steps: int
    temperature: float
    displacement: float


@dataclass
class HoppingResult:
    """State of one walker, sufficient to resume a search.

    ``atoms`` and ``energy`` hold the lowest converged minimum and its
    energy in eV. ``current`` and ``current_energy`` hold the last accepted
    state. Each structure has a single-point calculator. ``initial_steps``
    counts the initial relaxation. ``history`` records every attempted
    transition. ``temperature`` (K) and ``displacement`` (Angstrom) apply
    to the next proposal. ``structure_id`` selects the random stream.
    """

    atoms: Atoms
    energy: float
    current: Atoms
    current_energy: float
    initial_steps: int
    history: list[Hop]
    temperature: float
    displacement: float
    structure_id: int
    seed: int

    @property
    def accepted(self):
        """Number of accepted proposals, excluding the initial minimum."""
        return sum(h.accepted for h in self.history)


def _nat(name, value):
    return number(name, value, integer=True, positive=False, minimum=0)


def _identifier(value):
    return number("structure_id", value, integer=True, positive=False, minimum=0, maximum=2**32 - 1)


def _geometry(atoms):
    a = atoms.copy()
    a.arrays.pop("momenta", None)
    return a


def _check(atoms):
    if not isinstance(atoms, Atoms) or not len(atoms) or not np.isfinite(atoms.positions).all():
        raise ValueError("a walker needs a nonempty ASE structure with finite positions")
    free = np.ones_like(atoms.positions)
    for c in atoms.constraints:
        if type(c) not in (FixAtoms, FixCartesian):
            raise ValueError("hopping supports only FixAtoms and FixCartesian constraints")
        c.adjust_forces(atoms, free)
    if not free.any():
        raise ValueError("a walker needs at least one free coordinate")


def _valid(result):
    return result.converged and not result.failed and math.isfinite(result.energy)


def _rng(walker):
    # The stream depends only on the walker and proposal, even after a restart.
    return np.random.default_rng(np.random.SeedSequence(
        walker.seed, spawn_key=(walker.structure_id, len(walker.history))))


def _options(steps, fmax, relax_steps, callback, target):
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable")
    return (_nat("steps", steps), number("fmax", fmax), count("relax_steps", relax_steps), callback,
            -math.inf if target is None else number("target_energy", target, positive=False))


class _Hopping:
    def __init__(self, model, *, temperature, seed, optimizer, max_atoms, max_systems, skin, **load_options):
        from .relax import LBFGS, NoCell, Relaxation

        self.seed = _nat("seed", seed)
        self.temperature = number("temperature", temperature, positive=False, minimum=0.)
        self.model = resolve_potential(model, type(self).__name__, needs=("compute_torch", "_batched_evaluator"),
                                       **load_options)
        self.relax = Relaxation(self.model, optimizer=LBFGS() if optimizer is None else optimizer, cell=NoCell(),
                                max_atoms=max_atoms, max_systems=max_systems, skin=skin)

    def _start(self, result, index):
        return HoppingResult(deepcopy(result.atoms), result.energy, result.atoms, result.energy,
                             result.steps, [], self.temperature, self.displacement, index, self.seed)

    def run(self, structures, *, steps=20, fmax=0.01, relax_steps=300, structure_ids=None, callback=None,
            target_energy=None):
        """Quench each start, then run up to ``steps`` proposals per walker.

        Parameters
        ----------
        structures : ase.Atoms or iterable of ase.Atoms
            Starting geometries, left untouched. FixAtoms and FixCartesian
            constraints are respected. Input momenta are discarded.
        steps : int
            Maximum number of attempts after the initial quench.
        fmax : float
            Quench force tolerance in eV/Angstrom.
        relax_steps : int
            Maximum local optimiser steps per quench.
        structure_ids : sequence of int, optional
            Unique unsigned 32-bit keys. The default is the input order
            starting at zero. Reuse these keys when splitting a batch.
        callback : callable, optional
            Called after each attempt with a detached :class:`HoppingResult`.
            Return False to retire just that walker.
        target_energy : float, optional
            Stop each walker once its best energy is at or below this
            total energy in eV. Use comparable compositions.

        Returns
        -------
        HoppingResult or list of HoppingResult
            One result per input in the original order.

        Raises
        ------
        RuntimeError
            If an initial quench fails to converge. Later failures are
            recorded and leave the last accepted state intact.
        """
        starts, single = _structure_list(structures)
        ids = list(range(len(starts))) if structure_ids is None else [_identifier(i) for i in structure_ids]
        if not starts or len(ids) != len(starts) or len(set(ids)) != len(ids):
            raise ValueError("provide at least one structure and one distinct structure_id per walker")
        for a in starts:
            _check(a)
        params = _options(steps, fmax, relax_steps, callback, target_energy)
        initial = self.relax.run([_geometry(a) for a in starts], fmax=params[1], steps=params[2])
        failed = [i for i, r in zip(ids, initial) if not _valid(r)]
        if failed:
            raise RuntimeError(f"initial quench did not converge for structure_ids {failed}")
        walkers = [self._start(r, i) for r, i in zip(initial, ids)]
        return self._run(walkers, single, *params)

    def resume(self, results, *, steps=20, fmax=0.01, relax_steps=300, callback=None, target_energy=None):
        """Continue previous results with no repeated initial quench.

        Parameters
        ----------
        results : HoppingResult or iterable of HoppingResult
            Unmodified results of this driver. Use the same model, search
            settings and tolerances. Results are copied before continuing.
        steps : int
            Additional attempts per walker.
        fmax, relax_steps, callback, target_energy
            As for :meth:`run`.

        Returns
        -------
        HoppingResult or list of HoppingResult
            Extended histories in the supplied order.
        """
        single = isinstance(results, HoppingResult)
        items = [results] if single else list(results)
        if (not items or any(not isinstance(r, HoppingResult) or r.seed != self.seed for r in items)
                or len({r.structure_id for r in items}) != len(items)):
            raise ValueError("resume needs distinct walkers with the same seed as this search")
        for r in items:
            if r.current.get_potential_energy() != r.current_energy or r.atoms.get_potential_energy() != r.energy:
                raise ValueError("resume needs unmodified walker states")
        return self._run(deepcopy(items), single, *_options(steps, fmax, relax_steps, callback, target_energy))

    def _run(self, walkers, single, steps, fmax, relax_steps, callback, target):
        active = [w for w in walkers if w.energy > target]
        for _ in range(steps):
            if not active:
                break
            trials = self._propose(active)
            quenches = self.relax.run([t.atoms for t in trials], fmax=fmax, steps=relax_steps)
            remaining = []
            for w, t, q in zip(active, trials, quenches):
                temp, distance = w.temperature, w.displacement
                valid = _valid(q)
                accepted, outcome = self._decide(w, t, q) if valid else (False, "quench_failed")
                if valid and q.energy < w.energy:
                    w.atoms, w.energy = deepcopy(q.atoms), q.energy
                if accepted:
                    w.current, w.current_energy = q.atoms, q.energy
                w.history.append(Hop(len(w.history) + 1, q.energy if valid else None, w.current_energy,
                                     w.energy, accepted, outcome, q.steps, temp, distance))
                self._adapt(w)
                if callback is not None and callback(deepcopy(w)) is False:
                    continue
                if w.energy > target:
                    remaining.append(w)
            active = remaining
        return walkers[0] if single else walkers


@dataclass
class _Trial:
    atoms: Atoms
    draw: float


class BasinHopping(_Hopping):
    """Independent basin-hopping walks with batched fixed-cell quenches.

    Parameters
    ----------
    model : TurboMACE, program, path-like or potential
        A potential supported by :class:`turbomace.relax.Relaxation`.
    temperature : float
        Metropolis temperature in K. Zero accepts only non-increasing energy.
    displacement : float
        Half width in Angstrom of the uniform box per Cartesian component.
    seed : int
        Nonnegative entropy for each walker's stream.
    adapt_interval : int
        At a positive interval adjust the displacement to target a 50
        percent acceptance rate. Zero leaves the distance fixed.
    proposal : callable, optional
        ``proposal(atoms, rng, displacement)`` returns a finite array of
        Cartesian moves of shape (atoms, 3) in Angstrom. The input is a copy.
    optimizer : optional
        Local optimiser from :mod:`turbomace.relax`. Default L-BFGS.
    max_atoms, max_systems, skin
        Batch and neighbour settings of :class:`turbomace.relax.Relaxation`.
    **load_options
        Options for loading the model.
    """

    def __init__(self, model, *, temperature=300., displacement=.5, seed=0, adapt_interval=0, proposal=None,
                 optimizer=None, max_atoms=None, max_systems=None, skin="auto", **load_options):
        self.displacement = number("displacement", displacement)
        self.adapt_interval = _nat("adapt_interval", adapt_interval)
        if proposal is not None and not callable(proposal):
            raise TypeError("proposal must be callable")
        self.proposal = proposal
        super().__init__(model, temperature=temperature, seed=seed, optimizer=optimizer, max_atoms=max_atoms,
                         max_systems=max_systems, skin=skin, **load_options)

    def _propose(self, walkers):
        out = []
        for w in walkers:
            rng = _rng(w)
            a = _geometry(w.current)
            d = w.displacement
            if self.proposal is None:
                move = rng.uniform(-d, d, size=a.positions.shape)
            else:
                move = np.asarray(self.proposal(a.copy(), rng, d), dtype=float)
                if move.shape != a.positions.shape or not np.isfinite(move).all():
                    raise ValueError("proposal must return finite Cartesian moves of shape (atoms, 3)")
            a.set_positions(a.positions + move)
            out.append(_Trial(a, rng.random()))
        return out

    def _decide(self, w, trial, q):
        delta = q.energy - w.current_energy
        u = trial.draw
        take = delta <= 0 or (w.temperature > 0 and (u == 0 or delta < -units.kB * w.temperature * math.log(u)))
        return take, "accepted" if take else "rejected"

    def _adapt(self, w):
        n = self.adapt_interval
        if n and len(w.history) % n == 0:
            accepts = sum(h.accepted for h in w.history[-n:])
            if 2 * accepts != n:
                factor = 1.1 if 2 * accepts > n else 1 / 1.1
                w.displacement = min(10., max(.001, w.displacement * factor))
