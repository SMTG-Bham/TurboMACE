"""Global optimisation by independent, batched searches over relaxed structures."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import asdict, dataclass, field

import numpy as np
from ase import Atoms, units
from ase.constraints import FixAtoms, FixCartesian

from ._batching import _structure_list
from ._validation import count, number, random_seed
from .model import TurboMACE, resolve_potential


@dataclass(frozen=True)
class Hop:
    """One proposal, including rejected and failed trials.

    Energies are in eV. The temperature (K) and displacement (Angstrom)
    describe the proposal before adaptation. ``energy`` is None when
    there was no converged quench. ``current_energy`` and ``best_energy``
    describe the walk after the decision.
    For minima hopping, ``window`` is the acceptance threshold (eV),
    ``md_steps`` counts work including the unused end of a chunk and
    ``turn_step`` identifies the selected geometry, if any.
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
    window: float | None
    md_steps: int
    turn_step: int | None


@dataclass
class HoppingResult:
    """State of one walker, sufficient to resume a search.

    ``atoms`` and ``energy`` hold the lowest converged minimum and its
    energy in eV. ``current`` and ``current_energy`` hold the last accepted
    state. Each structure has a single-point calculator. ``initial_steps``
    counts the initial relaxation. ``history`` records every attempted
    transition. ``temperature`` (K) and ``displacement`` (Angstrom) apply
    to the next proposal. ``structure_id`` selects the random stream.
    ``window`` is the next acceptance threshold in eV for minima hopping.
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
    window: float | None = None
    _minima: list = field(default_factory=list, repr=False)

    @property
    def accepted(self):
        """Number of accepted proposals, excluding the initial minimum."""
        return sum(h.accepted for h in self.history)

    @property
    def minima_count(self):
        """Number of distinct accepted minima tracked by minima hopping."""
        return len(self._minima)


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


def _evaluate(action, frames):
    """Keep a coincident trial from aborting all the other walks."""
    try:
        return list(action(frames))
    except RuntimeError as exc:
        if "coincident atoms" not in str(exc):
            raise
        if len(frames) == 1:
            return [None]
        mid = len(frames) // 2
        return _evaluate(action, frames[:mid]) + _evaluate(action, frames[mid:])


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
    window = None

    def __init__(self, model, *, temperature, seed, optimizer, max_atoms, max_systems, skin, **load_options):
        from .relax import LBFGS, NoCell, Relaxation

        self.seed = random_seed(seed)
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
        items, single = self._resume_items(results)
        return self._run(deepcopy(items), single, *_options(steps, fmax, relax_steps, callback, target_energy))

    def _resume_items(self, results):
        single = isinstance(results, HoppingResult)
        items = [results] if single else list(results)
        if (not items or any(not isinstance(r, HoppingResult) or r.seed != self.seed for r in items)
                or len({r.structure_id for r in items}) != len(items)):
            raise ValueError("resume needs distinct walkers with the same seed as this search")
        for r in items:
            if (r.window is None) != (self.window is None):
                raise ValueError("resume needs results from the same type of search")
            if r.current.get_potential_energy() != r.current_energy or r.atoms.get_potential_energy() != r.energy:
                raise ValueError("resume needs unmodified walker states")
        return items, single

    def _checkpoint_settings(self):
        from ._displacement_store import model_identity

        settings = {"search": type(self).__name__, "seed": self.seed, "temperature": self.temperature,
                    "optimizer": self.relax.optimizer.to_dict(), "skin": self.relax.skin,
                    "max_atoms": self.relax.max_atoms, "max_systems": self.relax.max_systems}
        if self.window is None:
            settings.update(displacement=self.displacement, adapt_interval=self.adapt_interval,
                            proposal=None if self.proposal is None else model_identity(self.proposal))
        else:
            settings.update(window=self.window, mdmin=self.mdmin, max_md_steps=self.max_md_steps,
                            chunk_size=self.chunk_size, temperature_factor=self.temperature_factor,
                            window_factor=self.window_factor, max_temperature=self.max_temperature,
                            energy_tolerance=self.energy_tolerance, distance_tolerance=self.distance_tolerance,
                            timestep=self.md.timestep, escape_backend=self.escape_backend)
        return settings

    def save_checkpoint(self, path, results):
        """Atomically save one walker or a batch of this search's completed states.

        Parameters
        ----------
        path : path-like
            File in an existing directory. The format is gzip-compressed ASE JSON.
        results : HoppingResult or iterable of HoppingResult
            Unmodified results from this driver. Custom potentials and proposal
            functions must expose ``checkpoint_fingerprint()``. The model and
            settings must remain unchanged from the start of the simulation.
        """
        from ._search_checkpoint import snapshot, write

        items, single = self._resume_items(results)
        records = [{**vars(r), "atoms": snapshot(r.atoms), "current": snapshot(r.current),
                    "history": [asdict(h) for h in r.history]} for r in items]
        write(path, self.model, self._checkpoint_settings(), {"single": single, "walkers": records})

    def load_checkpoint(self, path):
        """Load a trusted checkpoint from :meth:`save_checkpoint`, ready for :meth:`resume`.

        The model identity and driver settings must match. Use the same
        run-time quench tolerance and step budget when resuming a search.
        Returns one HoppingResult or a list, matching the original input.
        """
        from ._search_checkpoint import read, restore

        state = read(path, self.model, self._checkpoint_settings())
        items = []
        for entry in state["walkers"]:
            data = {**entry, "atoms": restore(entry["atoms"]), "current": restore(entry["current"]),
                    "history": [Hop(**h) for h in entry["history"]],
                    "_minima": [(float(e), np.asarray(x, dtype=float)) for e, x in entry["_minima"]]}
            w = HoppingResult(**data)
            if any(x.shape != w.atoms.positions.shape or not np.isfinite(x).all() or not math.isfinite(e)
                   for e, x in w._minima):
                raise ValueError("invalid minimum in checkpoint")
            items.append(w)
        self._resume_items(items)
        return items[0] if state["single"] else items

    def _run(self, walkers, single, steps, fmax, relax_steps, callback, target):
        def quench(frames):
            return self.relax.run(frames, fmax=fmax, steps=relax_steps)

        active = [w for w in walkers if w.energy > target]
        for _ in range(steps):
            if not active:
                break
            trials = self._propose(active)
            candidates = [t.atoms for t in trials if t.atoms is not None]
            quenches = iter(_evaluate(quench, candidates) if candidates else ())
            remaining = []
            for w, t in zip(active, trials):
                q = next(quenches) if t.atoms is not None else None
                valid = q is not None and _valid(q)
                accepted, outcome = self._decide(w, t, q) if valid else (False, t.failure or "quench_failed")
                if valid and q.energy < w.energy:
                    w.atoms, w.energy = deepcopy(q.atoms), q.energy
                if accepted:
                    w.current, w.current_energy = q.atoms, q.energy
                w.history.append(Hop(len(w.history) + 1, q.energy if valid else None, w.current_energy,
                                     w.energy, accepted, outcome, q.steps if q else 0, w.temperature,
                                     w.displacement, w.window, t.md_steps, t.turn_step))
                self._adapt(w)
                if callback is not None and callback(deepcopy(w)) is False:
                    continue
                if w.energy > target:
                    remaining.append(w)
            active = remaining
        return walkers[0] if single else walkers


@dataclass
class _Trial:
    atoms: Atoms | None
    draw: float = 0.
    md_steps: int = 0
    turn_step: int | None = None
    past: tuple[float, float] | None = None
    dips: int = 0
    failure: str | None = None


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
                # Atoms.copy() preserves references to nested info fields.
                # A proposal must not be able to change the accepted state.
                trial = a.copy()
                trial.info = deepcopy(a.info)
                move = np.asarray(self.proposal(trial, rng, d), dtype=float)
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


def _observe(t, result, mdmin):
    """Resolve strict dips up to and including the join with the previous chunk."""
    start = t.md_steps
    t.md_steps += result.steps
    if result.failed:
        t.failure, t.atoms = "md_failed", None
        return
    # Log and frames are sampled at every step. The log also includes
    # step zero. Do not count the starting minimum as a new escape.
    e = result.log["energy"]
    prev = t.past if t.past is not None else (-math.inf, e[0])
    energies = np.concatenate((prev, e[1:]))
    mid = energies[1:-1]
    dips = np.flatnonzero((mid < energies[:-2]) & (mid < energies[2:]))
    if t.dips + len(dips) >= mdmin:
        i = int(dips[mdmin - t.dips - 1])
        a = _geometry(t.atoms)
        if i:
            a.positions[:] = result.trajectory[i - 1]
        t.turn_step, t.atoms = start + i, a
    else:
        t.dips += len(dips)
        t.past = tuple(energies[-2:])
        t.atoms = result.atoms


def _periodic_distances(x, y, cell, pbc, out):
    """Fill one species pair in tiles. Distances on the diagonal occur only once."""
    from ase.geometry import find_mic

    vectors = np.abs(cell.array[pbc])
    lengths = vectors.max(axis=0)
    axes = np.flatnonzero(lengths)
    cartesian = len(axes) == len(vectors) and (np.count_nonzero(vectors, axis=1) == 1).all()
    # A general skew-cell MIC can consider many images per displacement.
    width = 256 if cartesian else 64
    offset = 0
    for i in range(0, len(x), width):
        a = x[i:i + width]
        for j in range(i if x is y else 0, len(y), width):
            if x is y and i == j:
                r, s = np.triu_indices(len(a), 1)
                delta = a[r] - a[s]
                if not len(delta):
                    continue
            else:
                delta = (a[:, None] - y[None, j:j + width]).reshape(-1, 3)
            target = out[offset:offset + len(delta)]
            if cartesian:
                for k in axes:
                    d = delta[:, k]
                    d -= lengths[k] * np.rint(d / lengths[k])
                np.sqrt(np.einsum("ij,ij->i", delta, delta), out=target)
            else:
                target[:] = find_mic(delta, cell, pbc)[1]
            offset += len(delta)


def _signature(atoms, positions):
    """Sort pair distances in place, one contiguous block per species pair."""
    periodic = atoms.pbc.any()
    if periodic:
        # A tilted vacuum vector cannot affect the nearest image. Keep
        # open directions out of the basis for fractional wrapping.
        cell = atoms.cell.uncomplete(atoms.pbc)
    else:
        from scipy.spatial.distance import cdist, pdist

    groups = [positions[atoms.numbers == z] for z in np.unique(atoms.numbers)]
    out = np.empty(len(atoms) * (len(atoms) - 1) // 2)
    offset = 0
    for i, x in enumerate(groups):
        for y in groups[i:]:
            n = len(x) * (len(x) - 1) // 2 if x is y else len(x) * len(y)
            if not n:
                continue
            block = out[offset:offset + n]
            if periodic:
                _periodic_distances(x, y, cell, atoms.pbc, block)
            elif x is y:
                pdist(x, out=block)
            else:
                cdist(x, y, out=block.reshape(len(x), len(y)))
            block.sort()
            offset += n
    return out


def _stream(trials, walkers, cfg):
    """Velocity Verlet in half-step form for fixed Cartesian constraints.

    Reuse the initial force from the quench. Only one previous geometry
    is needed to roll back the sample confirming a turn.
    """
    from .neb import _Images
    from .neighbors import resolve_skin

    md = cfg.md
    dt = md.timestep * units.fs
    largest = max(len(t.atoms) for t in trials)
    size = min(int(md.max_systems or len(trials)), max(1, int(md.max_atoms or 4096) // largest))
    engine = _Images([], cfg.model, size, resolve_skin(md.skin, largest * size, False))
    factors, moves, previous = [], [], []
    for t, w in zip(trials, walkers):
        a = t.atoms
        free = np.ones_like(a.positions)
        for c in a.constraints:
            c.adjust_forces(a, free)
        factor = dt**2 * free / a.get_masses()[:, None]
        factors.append(factor)
        moves.append(dt * a.get_velocities() + .5 * factor * w.current.get_forces(apply_constraint=False))
        a.arrays.pop("momenta", None)
        previous.append(np.empty_like(a.positions))
        t.past = -math.inf, w.current_energy

    active = list(range(len(trials)))
    for step in range(1, cfg.max_md_steps + 1):
        ready = []
        for i in active:
            t, dx = trials[i], moves[i]
            x = t.atoms.positions
            previous[i][:] = x
            x += dx
            if not np.isfinite(x).all() or np.max(np.abs(x)) > 1.e7 or np.max(np.sum(dx * dx, axis=1)) > 100.:
                t.failure, t.atoms = "md_failed", None
            else:
                ready.append(i)
        if not ready:
            break
        predictions = _evaluate(engine.compute, [trials[i].atoms for i in ready])
        active = []
        for i, prediction in zip(ready, predictions):
            t = trials[i]
            if prediction is None or not math.isfinite(prediction[0]) or not np.isfinite(prediction[1]).all():
                t.failure, t.atoms = "md_failed", None
                continue
            energy, force = prediction
            t.md_steps = step
            before, last = t.past
            if last < before and last < energy:
                t.dips += 1
                if t.dips == cfg.mdmin:
                    t.turn_step = step - 1
                    t.atoms.positions[:] = previous[i]
                    continue
            if step == cfg.max_md_steps:
                t.failure, t.atoms = "md_limit", None
                continue
            t.past = last, energy
            moves[i] += factors[i] * force
            active.append(i)


class MinimaHopping(_Hopping):
    """Explore distinct minima by batched microcanonical escapes and quenches.

    Parameters
    ----------
    model : TurboMACE, program, path-like or potential
        A model suitable for both relaxation and molecular dynamics.
    temperature : float
        Initial Maxwell-Boltzmann temperature in K.
    window : float
        Initial upper bound on the acceptable energy increase in eV.
    mdmin : int
        Quench the geometry at this strict local minimum of the MD
        potential energy, excluding the initial point.
    timestep : float
        Velocity Verlet step in femtoseconds.
    max_md_steps : int
        Limit per escape, including the sample after the minimum.
    chunk_size : int
        Number of steps to integrate at once before retiring walkers
        that have found their selected minimum in the MD driver.
    escape_backend : {"auto", "stream", "md"}
        On CPU TurboMACE, auto uses a streaming Verlet loop with
        immediate retirement and no trajectory. Other models use the
        batched MD driver. Select "md" to force the latter on CPU.
    energy_tolerance : float
        Maximum energy difference in eV for equivalent minima.
    distance_tolerance : float or None
        Maximum mismatch in sorted, species-resolved pair distances in
        Angstrom. None checks only energy. See the guide for limitations.
    temperature_factor : float
        Multiply the launch temperature on a revisit or an unresolved
        escape, divide it for a distinct candidate. Must exceed one.
    window_factor : float
        Divide the energy threshold after acceptance and multiply it
        after rejecting a new minimum. Must exceed one.
    max_temperature : float
        Upper limit on the launch temperature in K.
    seed : int
        Nonnegative entropy for the independent launch streams.
    optimizer : optional
        Local optimiser from :mod:`turbomace.relax`. Default L-BFGS.
    max_atoms, max_systems, skin
        Batch and neighbour settings for both native drivers.
    **load_options
        Options for loading the model.
    """

    displacement = 0.

    def __init__(self, model, *, temperature=1000., window=.5, mdmin=2, timestep=1., max_md_steps=320,
                 chunk_size=32, escape_backend="auto", energy_tolerance=.005, distance_tolerance=.05,
                 temperature_factor=1.1,
                 window_factor=1.02, max_temperature=10000., seed=0, optimizer=None, max_atoms=None,
                 max_systems=None, skin="auto", **load_options):
        from .md import MD, NVE

        self.window = number("window", window)
        self.mdmin = count("mdmin", mdmin)
        self.chunk_size = count("chunk_size", chunk_size)
        self.max_md_steps = count("max_md_steps", max_md_steps)
        if self.max_md_steps < 2 * self.mdmin:
            raise ValueError("max_md_steps must allow at least two steps per requested minimum")
        self.energy_tolerance = number("energy_tolerance", energy_tolerance, positive=False, minimum=0.)
        self.distance_tolerance = (None if distance_tolerance is None else
                                   number("distance_tolerance", distance_tolerance, positive=False, minimum=0.))
        self.temperature_factor = number("temperature_factor", temperature_factor)
        self.window_factor = number("window_factor", window_factor)
        if min(self.temperature_factor, self.window_factor) <= 1:
            raise ValueError("temperature_factor and window_factor must exceed one")
        self.max_temperature = number("max_temperature", max_temperature)
        temperature = number("temperature", temperature, maximum=self.max_temperature)
        super().__init__(model, temperature=temperature, seed=seed, optimizer=optimizer, max_atoms=max_atoms,
                         max_systems=max_systems, skin=skin, **load_options)
        cpu = isinstance(self.model, TurboMACE) and self.model.device == "cpu"
        if escape_backend == "auto":
            escape_backend = "stream" if cpu else "md"
        if escape_backend not in ("stream", "md") or (escape_backend == "stream" and not cpu):
            raise ValueError("escape_backend must be 'auto', 'md' or 'stream' (CPU TurboMACE only)")
        self.escape_backend = escape_backend
        self.md = MD(self.model, ensemble=NVE(), timestep=number("timestep", timestep), fix_com=False,
                     log_interval=1, trajectory_interval=1, max_atoms=max_atoms, max_systems=max_systems, skin=skin)

    def _start(self, result, index):
        w = super()._start(result, index)
        w.window = self.window
        w._minima.append((result.energy, result.atoms.positions.copy()))
        return w

    def _propose(self, walkers):
        from .md.integrators import maxwell_boltzmann

        trials = []
        for w in walkers:
            a = _geometry(w.current)
            masses = a.get_masses()
            if not np.isfinite(masses).all() or np.any(masses <= 0):
                raise ValueError("minima hopping requires positive finite masses")
            vel = maxwell_boltzmann(masses, units.kB * w.temperature, _rng(w),
                                    fix_com=len(a) > 1 and not a.constraints)
            a.set_velocities(vel)
            trials.append(_Trial(a))
        if self.escape_backend == "stream":
            _stream(trials, walkers, self)
            return trials
        pending = trials
        for start in range(0, self.max_md_steps, self.chunk_size):
            n = min(self.chunk_size, self.max_md_steps - start)
            segments = self.md.run([t.atoms for t in pending], steps=n)
            for t, segment in zip(pending, segments):
                _observe(t, segment, self.mdmin)
            pending = [t for t in pending if t.atoms is not None and t.turn_step is None]
            if not pending:
                break
        for t in pending:
            t.failure, t.atoms = "md_limit", None
        return trials

    def _decide(self, w, trial, q):
        # The latest accepted minimum is always the current one. Compare
        # energies first so distinct energies require no pair-distance work.
        key = None
        for i, (e, positions) in enumerate(reversed(w._minima)):
            if abs(q.energy - e) > self.energy_tolerance:
                continue
            if self.distance_tolerance is not None:
                # Pair lengths change by at most twice the largest
                # displacement after subtracting a common translation.
                shift = q.atoms.positions - positions
                if 2 * np.linalg.norm(shift - shift.mean(axis=0), axis=1).max() > self.distance_tolerance:
                    if key is None:
                        key = _signature(q.atoms, q.atoms.positions)
                    other = _signature(q.atoms, positions)
                    np.subtract(key, other, out=other)
                    if np.max(np.abs(other, out=other), initial=0.) > self.distance_tolerance:
                        continue
            return False, "same" if i == 0 else "revisit"
        if q.energy - w.current_energy >= w.window:
            return False, "rejected"
        w._minima.append((q.energy, q.atoms.positions.copy()))
        return True, "accepted"

    def _adapt(self, w):
        outcome = w.history[-1].outcome
        if outcome in ("same", "revisit", "md_limit"):
            w.temperature = min(self.max_temperature, w.temperature * self.temperature_factor)
        else:
            # A failed trajectory or failed quench is not evidence that
            # the basin was too deep. Retry at a lower temperature.
            w.temperature = max(np.finfo(float).tiny, w.temperature / self.temperature_factor)
        if outcome == "accepted":
            w.window = max(np.finfo(float).tiny, w.window / self.window_factor)
        elif outcome == "rejected":
            w.window = min(np.finfo(float).max, w.window * self.window_factor)
