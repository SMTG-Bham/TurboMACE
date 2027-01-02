"""Evaluate the moving images of an ASE elastic band in batches."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import asdict, dataclass
from numbers import Real
from os import PathLike
from threading import RLock
from weakref import proxy, ref

import numpy as np
from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.mep import NEB as ASENEB
from ase.mep import DyNEB as _ASEDyNEB
from ase.optimize.optimize import Optimizer as _Optimizer
from ase.optimize.precon import PreconImages

from . import _core
from ._graph_version import next_graph_version
from ._threads import omp_threads
from ._validation import count, number
from .ase import TurboMACECalculator
from .embedding import features_from_atoms
from .model import TurboMACE, resolve_potential
from .neighbors import build_graph

_BAND_PROPERTIES = frozenset(("energy", "free_energy", "forces"))


def _within_skin(displacement, width, nsystems):
    """Bound distinct-atom relative motion separately in each fixed cell."""
    move = displacement.reshape(nsystems, -1, 3)
    sq = np.einsum("ijk,ijk->ij", move, move)
    largest = sq.max()
    if 4 * largest < width * width:
        return True
    # A periodic self-edge cannot change length. For any other edge, the
    # two endpoint motions sum to at most the two largest in its system.
    if sq.shape[1] == 1:
        return np.isfinite(largest)
    if largest >= width * width:
        return False
    pair = np.partition(sq, -2, axis=1)[:, -2:]
    return np.sqrt(pair).sum(axis=1).max() < width


def _within_box(displacement, width, nsystems, roundoff):
    """Bound relative motion by the diagonal of each image's displacement box."""
    move = displacement.reshape(nsystems, -1, 3)
    lo, hi = move.min(axis=1), move.max(axis=1)
    # A large common translation can cancel in the span. Allow for the
    # extra rounding error in the displacements before taking differences.
    limit = width - roundoff * np.maximum(-lo.min(), hi.max())
    if not limit > 0:
        return False
    span = hi - lo
    return np.einsum("ij,ij->i", span, span).max() < limit * limit


class _BandList:
    """A CPU Verlet list for one batch. Keep the search centre across reuses."""

    def __init__(self, images, signature, model, skin):
        self.signature = signature
        with omp_threads(model):
            g, cells, pbcs = build_graph(images, model.r_max + skin, model.species_of, images=True)
        g.version = next_graph_version()
        self.graph = g
        self.centre = g.positions.copy()
        # Some search backends return views of Atoms. Later batches may have
        # different members with the same species, cell and periodicity.
        self.cells = np.array(cells)
        self.pbcs = np.array(pbcs)
        # Ragged batches can use one conservative bound across all systems.
        self.nsystems = len(images) if all(len(a) == len(images[0]) for a in images) else 1
        # Leave room for roundoff as in SkinGraphBuilder's fixed-cell check.
        condition = 1.
        try:
            for cell, pbc in zip(self.cells, self.pbcs):
                if pbc.any():
                    condition = max(condition, np.linalg.cond(cell[pbc]))
        except np.linalg.LinAlgError:
            condition = np.inf
        scale = np.abs(self.centre).max() + model.r_max + 2 * skin
        self.roundoff = 64 * np.finfo(float).eps * condition
        self.limit = skin - self.roundoff * scale

    def update(self, images, signature):
        if self.signature != signature or not self.limit > 0:
            return False
        pos = np.concatenate([a.positions for a in images], dtype=float)
        # The common half-skin case needs no array of displacements.
        if not (pos.flags.c_contiguous and _core._skin_fixed_motion(pos, self.centre, self.limit)):
            motion = pos - self.centre
            if (not _within_skin(motion, self.limit, self.nsystems)
                    and not _within_box(motion, self.limit, self.nsystems, self.roundoff)):
                return False
        self.graph.positions = pos
        return True


class _Images:
    """One inference engine. Each image keeps its own ASE snapshot and physical results."""

    def __init__(self, images, model, batch_size, skin):
        self.images = [ref(image) for image in images]
        self.model = model
        self.batch_size = batch_size
        self.skin = skin
        self.lists = {}
        self.calls = self.evaluations = 0
        self.lock = RLock()

    def evaluate(self, requester):
        pending = []
        for image_ref in self.images:
            image = image_ref()
            if image is None:
                continue
            calc = image.calc
            if (not isinstance(calc, _ImageCalculator) or calc._images is not self
                    or calc._image is not image_ref or calc.model is not self.model):
                continue  # replaced, copied or temporarily detached during interpolation
            if calc is requester or not _BAND_PROPERTIES.issubset(calc.results) or calc.check_state(image):
                pending.append((image, calc))
        self._fill(pending)

    def ordered_energy(self, image):
        """Only this image can be dirty after one move in a private DyNEB sweep."""
        with self.lock:
            calc = image.calc
            if not _BAND_PROPERTIES.issubset(calc.results) or calc.check_state(image):
                self._fill([(image, calc)])
            return calc.results["energy"]

    def _fill(self, pending):
        # Invalidate first. Even a failed call must not leave a new snapshot with an old force.
        for _, calc in pending:
            calc.results = {}
        outputs = self.compute([image for image, _ in pending])
        for (image, calc), (energy, forces) in zip(pending, outputs):
            calc.store(image, energy, forces)

    def compute(self, images):
        for start in range(0, len(images), self.batch_size):
            group = images[start:start + self.batch_size]
            if self.skin:
                # Bound the cache size by the number of chunks even if the
                # active subset or the order of trial images changes each step.
                signature = tuple((len(a), a.numbers.tobytes(), a.cell.array.tobytes(), a.pbc.tobytes())
                                  for a in group)
                record = self.lists.get(start)
                if record is None or not record.update(group, signature):
                    record = self.lists[start] = _BandList(group, signature, self.model, self.skin)
                data = self.model._compute_built(group, record.graph, record.cells, record.pbcs,
                                                 forces=True, stress=False, node_energy=False, single=False)
            else:
                data = self.model.compute(group, forces=True, stress=False)
            self.calls += 1
            self.evaluations += len(group)
            offset = 0
            for i, image in enumerate(group):
                energy = float(data["energy"][i])
                forces = data["forces"][offset:offset + len(image)].copy()
                offset += len(image)
                yield energy, forces


class _ImageCalculator(TurboMACECalculator):
    _images = None
    _image = None

    def store(self, image, energy, forces):
        self.results = {}
        self._snapshot(image)
        self._remember_inputs(features_from_atoms(self.model.program, [image]))
        self.results = {"energy": energy, "free_energy": energy, "forces": forces}

    def __copy__(self):
        # A detached calculator must not submit or overwrite another band's images.
        new = super().__copy__()
        new._images = new._image = None
        return new

    def get_property(self, name, atoms=None, allow_calculation=True):
        if self._images is None:
            return super().get_property(name, atoms, allow_calculation)
        # ASE may request different images on different threads. Guard cache invalidation as
        # well as inference. For one shared engine, serial ASE scheduling avoids the threads.
        with self._images.lock:
            return super().get_property(name, atoms, allow_calculation)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if (self._images is None or atoms is None or self._image() is not atoms or atoms.calc is not self
                or self.model is not self._images.model or not _BAND_PROPERTIES.issuperset(properties)):
            return super().calculate(atoms, properties, system_changes)
        with self._images.lock:
            self._images.evaluate(self)


def _batch_size(images, model, samples=1):
    # Packing amortises thread start-up on CPU and launches on accelerators.
    # On a single CPU thread, keep larger image workspaces local to the cache.
    if model.device == "cpu" and max(map(len, images)) >= 24:
        from . import _core

        if (model.num_threads or _core.num_threads()) == 1:
            return 1
    return len(images) * samples


def attach_calculators(images, model, *, batch_size=None, skin=0., **load_options):
    """Attach independent ASE calculators that batch changed images of a nudged elastic band.

    Call this once on a sequence of distinct ASE Atoms objects before using ASE's NEB or
    DyNEB. Replaces their calculators. All images share a loaded TurboMACE model. A path or
    Program is loaded once with the given loading options. Leave ASE's parallel option off.

    The first request for energy or forces evaluates all uncached images, including the
    endpoints. Subsequent requests submit only changed images, in groups of at most
    ``batch_size`` images. The default groups all images except on a single CPU thread
    with 24 or more atoms per image, where it uses one image at a time.
    Forces in the cache are unconstrained. ASE applies
    constraints and recomputes the coupled NEB forces. A stress or other property request
    uses the ordinary single-image calculator. Attach again if adding or replacing images.

    On CPU, a positive ``skin`` (Å) reuses the batched neighbour list across small
    relative moves in fixed cells, including images with a common translation
    of their atoms. This trades extra neighbours for fewer searches. The default is zero.
    """
    images = list(images)
    if not images or any(not len(image) for image in images):
        raise ValueError("attach_calculators needs nonempty images")
    if len(set(map(id, images))) != len(images):
        raise ValueError("use a distinct Atoms object for each image")
    if batch_size is not None and (
            isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0):
        raise ValueError("batch_size must be a positive number of images")
    if isinstance(skin, bool) or not isinstance(skin, Real) or not np.isfinite(skin) or skin < 0:
        raise ValueError("skin must be a finite nonnegative number")
    model = resolve_potential(model, "attach_calculators", **load_options)
    if batch_size is None:
        batch_size = _batch_size(images, model)
    if skin and model.device != "cpu":
        raise ValueError("a positive band skin requires a CPU model")
    group = _Images(images, model, int(batch_size), float(skin))
    prototype = _ImageCalculator(model)
    for image, image_ref in zip(images, group.images):
        calc = copy.copy(prototype)
        calc._image, calc._images = image_ref, group
        image.calc = calc


def _image_window(cell, pbc):
    """Radius and reciprocal vectors for short displacements, including in a skew slab.

    For a nonzero translation z @ a choose the largest absolute integer z[j]. Its
    recovered value (z @ a) @ g[:, j] is off by at most abs(z[j]) * error[j].
    Thus every such translation has length at least (1-error[j]) / norm(g[:, j]).
    Include slack for the three-term products. Fall back on uncertain cells.
    """
    a = cell[pbc]
    if not len(a):
        return np.inf, None
    try:
        g = np.linalg.pinv(a)
    except np.linalg.LinAlgError:
        return 0., None
    error = np.abs(a @ g - np.eye(len(a))).sum(axis=0)
    error += 64 * np.finfo(float).eps * (1 + (np.abs(a) @ np.abs(g)).sum(axis=0))
    lengths = np.linalg.norm(g, axis=0)
    if not ((error < 1).all() and (lengths > 0).all()):
        return 0., None
    return 0.5 * float(np.min((1 - error) / lengths)), g


def _project(segments, energies, forces, k, climb):
    """Share each segment, tension and energy rise between its two neighbours."""
    rises = np.diff(energies)
    lengths = np.linalg.norm(segments, axis=(1, 2))
    result, tangent = _local_forces(segments[:-1], segments[1:], rises[:-1], rises[1:],
                                    forces, np.diff(k * lengths), climb)
    return result, (lengths, tangent)


def _local_forces(before, after, a, b, forces, spring, climb):
    """Improved tangent of Henkelman and Jónsson, JCP 113, 9978 (2000).

    Each displacement points towards the final image. Share it and its length
    between both neighbours. At a turn the positive energy rise multiplies the
    forward segment, the negative rise in magnitude multiplies the backward one.
    """
    hi = np.maximum(a, b)
    lo = np.minimum(a, b)
    forward = np.where(lo > 0, 1., np.maximum(hi, 0.))
    backward = np.where(hi < 0, 1., np.maximum(-lo, 0.))
    tangent = forward[:, None, None] * after + backward[:, None, None] * before
    length = np.linalg.norm(tangent, axis=(1, 2), keepdims=True)
    # A flat triple or exactly opposite weighted segments can give a zero tangent.
    np.divide(tangent, length, out=tangent, where=length != 0.)
    along = np.einsum("ijk,ijk->i", forces, tangent)
    correction = spring - along
    if climb is not None:
        correction[climb] = -2 * along[climb]
    return forces + correction[:, None, None] * tangent, tangent


@dataclass(frozen=True)
class BandResult:
    """ASE's convergence decision, number of steps and final maximum band force in eV/Å."""

    converged: bool
    steps: int
    fmax: float


@dataclass(frozen=True)
class FIREResult(BandResult):
    """Band result for :meth:`NEB.run_fire`."""


@dataclass(frozen=True)
class _BandRead:
    # Keep the projection before DyNEB masks it. A stationary image can
    # move after a neighbour changes or another image becomes the peak.
    projected: np.ndarray
    sweep: tuple | None


class NEB(ASENEB):
    """An ASE elastic band with batched TurboMACE forces and vectorised improved tangents.

    Pass distinct ASE images, including the two endpoints, and a model or a path to
    one. This replaces the image calculators. Use ASE's interpolation and optimisers
    as usual. The cell and periodicity are fixed across a band. The spring constant
    ``k`` is in eV/Å² and may be given separately for each segment. Set ``climb=True``
    to reverse the highest internal image's parallel force and remove its spring.
    The improved tangent is the default. Other methods use ASE's band forces.

    ``batch_size`` limits the number of images in each model call. On CPU a positive
    ``skin`` (Å) enables neighbour list reuse across small moves. Extra keyword
    arguments configure a model loaded from a path, as in :func:`attach_calculators`.
    """

    def __init__(self, images, model, *, k=0.1, climb=False, method="improvedtangent",
                 batch_size=None, skin=0., **load_options):
        images = list(images)
        if len(images) < 3:
            raise ValueError("NEB needs two endpoints and at least one internal image")
        super().__init__(images, k=k, climb=climb, method=method)
        self.neb_method.neb = proxy(self)  # (ASE's reference would hold the images and the model until a collection)
        if np.shape(self.k) != (len(images) - 1,):
            raise ValueError("give one spring constant or one per segment")
        attach_calculators(images, model, batch_size=batch_size, skin=skin, **load_options)
        self._window = None
        self._projection = None
        self._managed = False
        self._saved_read = None
        self._identity_precon = None

    def run_fire(self, *, fmax=None, steps=200, dt=0.1, maxstep=0.2):
        """Run ASE FIRE with no observers, trajectory or log, returning a :class:`FIREResult`.

        For improved tangents on standard images with at most FixAtoms constraints,
        repeated reads share the entire projection until the next position write.
        Keep the band and model private to the run. Use ASE's FIRE directly to
        install callbacks or inspect intermediate images. The default target
        is 0.05 eV/Å for NEB or the band's own target for DyNEB.
        """
        from ase.optimize import FIRE

        with FIRE(self, logfile=None, dt=number("dt", dt), maxstep=number("maxstep", maxstep)) as solver:
            return self._run_solver(solver, fmax, steps, FIREResult)

    def run_anderson(self, *, fmax=None, steps=200, scale=0.05, maxstep=0.15, memory=8, spring_step=0.):
        """Run :class:`Anderson` without observers and return a :class:`BandResult`.

        Keep the band and model private during the call. The same projection
        reuse rules and force targets apply as for :meth:`run_fire`. For
        trajectories, logging or observers use :class:`Anderson` directly.
        """
        with Anderson(self, scale=scale, maxstep=maxstep, memory=memory, spring_step=spring_step) as solver:
            return self._run_solver(solver, fmax, steps, BandResult)

    def _run_solver(self, solver, fmax, steps, result_type):
        if self._managed:
            raise RuntimeError("an optimiser is already running on this band")
        if fmax is None:
            fmax = self.fmax if isinstance(self, DyNEB) else .05
        target = number("fmax", fmax)
        limit = number("steps", steps, integer=True, positive=False, minimum=0)
        group = self._private_group()
        self._managed = group is not None
        try:
            done = self._run_fused(solver, group, target, limit)
            if done is not None:
                residual = float(np.linalg.norm(self.get_forces(), axis=1).max())
                return result_type(done < limit or residual < target, done, residual)
            converged = solver.run(fmax=target, steps=limit)
            residual = float(np.linalg.norm(self.get_forces(), axis=1).max())
            return result_type(bool(converged), solver.nsteps, residual)
        finally:
            self._managed = False
            self._saved_read = None

    def _private_group(self):
        """The group of the calculators if nothing but the band's own projection reads the images in a run, or ``None``."""
        if (type(self) in (NEB, DyNEB) and self._can_project()
                and (self.precon is None or self.precon is self._identity_precon)):
            group = self._plain_group()
            if group is not None and type(group.model) is TurboMACE:
                return group
        return None

    def _run_fused(self, solver, group, target, steps):
        """The run of a new ``solver`` without steps on the host (:mod:`._band`), or ``None`` to leave it to the solver."""
        from ase.optimize import FIRE

        from . import _band

        if (group is None or not steps or type(self) is not NEB or not _band.enabled(group.model)
                or not (type(solver) is FIRE or type(solver) is Anderson and not solver.spring_step)):
            return None
        # the first forces, which a run on the host would start from as well
        if float(np.linalg.norm(self.get_forces(), axis=1).max()) < target:
            return None
        return _band.run(self, group, solver, target, steps)

    def set_positions(self, positions, *args, **kwargs):
        """Invalidate the entire projection before any attempted position change."""
        self._saved_read = None
        return super().set_positions(positions, *args, **kwargs)

    def iterimages(self):
        """Yield independent snapshots with unprojected energies and atomic forces."""
        if self._projection is None:
            yield from super().iterimages()
            return
        for image in self.images:
            snapshot = image.copy()
            snapshot.calc = SinglePointCalculator(
                snapshot, energy=image.calc.get_potential_energy(image),
                forces=image.get_forces(apply_constraint=False))
            yield snapshot

    @property
    def real_forces(self):
        """Unconstrained physical forces for ASE clients of the band."""
        if getattr(self, "_projection", None) is None:
            if not isinstance(getattr(ASENEB, "real_forces", None), property):
                return self._legacy_forces
            if self.method != "aseneb":
                return super().real_forces
        # ASE's aseneb method can omit the endpoint entries from its band
        # results. Their physical forces are available on the image calculators.
        return np.array([a.get_forces(apply_constraint=False) for a in self.images])

    @real_forces.setter
    def real_forces(self, value):
        # Older ASE releases assign this array both at construction and during evaluation.
        self._legacy_forces = value

    def _window_of(self, cell, pbc):
        key = cell.tobytes(), pbc.tobytes()
        if self._window is None or self._window[0] != key:
            self._window = key, *_image_window(cell, pbc)
        return self._window[1:]

    def _mic(self, segments, cell, pbc):
        if not pbc.any():
            return segments
        radius, reciprocal = self._window_of(cell, pbc)
        max_sq = np.einsum("ijk,ijk->ij", segments, segments).max(axis=1)
        for i in np.flatnonzero(max_sq >= radius ** 2):
            d = segments[i]
            if reciprocal is not None:
                # Rounding alone can be wrong in skew cells. Accept the trial
                # translation only if the remainder passes the same strict bound.
                a = cell[pbc]
                z = np.rint(d @ reciprocal)
                trial = d - z @ a
                scale = np.abs(d).max() + (np.abs(z) @ np.abs(a)).max() + radius
                limit = radius - 64 * np.finfo(float).eps * scale
                if limit > 0 and np.einsum("ij,ij->i", trial, trial).max() < limit ** 2:
                    segments[i] = trial
                    continue
            # Keep ASE's convention for half-cell ties and uncertain shifts.
            segments[i] = find_mic(d, np.where(pbc[:, None], cell, 0.), pbc)[0]
        return segments

    def _segments(self, cell, pbc):
        return self._mic(np.diff([a.positions for a in self.images], axis=0), cell, pbc)

    def _can_project(self):
        cell, pbc = self.images[0].cell.array, self.images[0].pbc
        return self.method == "improvedtangent" and all(
            isinstance(a.calc, _ImageCalculator) and a.calc._image is not None and a.calc._image() is a
            and np.array_equal(a.pbc, pbc) and np.array_equal(a.cell.array, cell)
            for a in self.images)

    def _plain_group(self):
        group = self.images[0].calc._images
        if group is not None and all(
                type(a) is Atoms and type(a.calc) is _ImageCalculator
                and a.calc._images is group and a.calc.model is group.model
                and all(type(c) is FixAtoms for c in a.constraints) for a in self.images):
            return group
        return None

    def _physical(self):
        """Check each calculator once for a joint energy and force request."""
        group = self._plain_group()
        if group is not None:
            with group.lock:
                group.evaluate(None)
                energies = np.array([a.calc.results["energy"] for a in self.images])
                inner = self.images[1:-1]
                forces = np.array([a.calc.results["forces"] for a in inner])
            # Only touch the fresh copy. The calculator always reports raw atomic forces.
            for a, force in zip(inner, forces):
                for constraint in a.constraints:
                    constraint.adjust_forces(a, force)
            return energies, forces
        # Preserve custom Atoms and constraint callbacks, including energy corrections.
        return (np.array([a.get_potential_energy() for a in self.images]),
                np.array([a.get_forces() for a in self.images[1:-1]]))

    def get_forces(self):
        """Return coupled forces in ASE's flattened internal image order."""
        if self._saved_read is not None:
            return self._saved_read.projected.reshape(-1, 3).copy()
        self._projection = None
        if not self._can_project():
            return super().get_forces()
        cell, pbc = self.images[0].cell.array, self.images[0].pbc
        energies, forces = self._physical()
        # Match ASE's choice among equal interior energies.
        top = int(energies[1:-1].argsort()[-1])
        climb = top if self.climb else None
        segments = self._segments(cell, pbc)
        projected, geometry = _project(segments, energies, forces, self.k, climb)
        self.energies, self.imax, self.emax = energies, top + 1, energies[top + 1]
        # The public identity preconditioner supplies the residual convention of the
        # installed ASE. Releases differ on component vs per-atom maxima.
        if self.precon is None:
            self.precon = self._identity_precon = PreconImages(None, self.images)
        self.residuals = [self.precon.get_residual(i + 1, f) for i, f in enumerate(projected)
                          if i != climb or len(projected) == 1]
        self._projection = geometry
        if self._managed:
            sweep = (energies.copy(), forces, segments) if type(self) is DyNEB else None
            self._saved_read = _BandRead(projected.copy(), sweep)
        return projected.reshape(-1, 3)


class DyNEB(NEB):
    """Dynamic NEB with batched trial evaluations and ordered image updates.

    The force tolerance ``fmax`` (eV/Å) must match the ASE optimiser's. With
    ``scale_fmax`` above zero, the allowed residual away from the peak increases
    with distance from it (Lindgren, Kastlunger and Peterson, JCTC 15, 5787, 2019).
    This changes the accuracy requested away from the peak.

    With ``prefetch=True``, evaluate likely moves together before deciding which to
    accept. A prediction can be wasted or a new image can become active. Each
    decision sees the latest accepted positions, energies and climbing index.
    Setting ``prefetch=False`` evaluates only accepted moves, one at a time.
    """

    def __init__(self, images, model, *, fmax=0.05, scale_fmax=0., prefetch=True, **kwargs):
        if not np.isfinite(fmax) or fmax <= 0 or not np.isfinite(scale_fmax) or scale_fmax < 0:
            raise ValueError("DyNEB needs a positive finite fmax and a nonnegative finite scale_fmax")
        super().__init__(images, model, **kwargs)
        self.fmax, self.scale_fmax, self.prefetch = float(fmax), float(scale_fmax), bool(prefetch)

    def _limits(self, x, peak):
        distance = np.linalg.norm(x - x[peak], axis=(1, 2)) if self.scale_fmax else 0.
        return self.fmax * (1 + self.scale_fmax * distance)

    def get_forces(self):
        """Mask converged images, retaining the full force at the highest image."""
        f = super().get_forces().reshape(len(self.images) - 2, -1, 3)
        top = self.imax - 1
        limits = self._limits(self.get_positions().reshape(f.shape), top) if self.scale_fmax else self.fmax
        frozen = np.linalg.norm(f, axis=2).max(axis=1) < limits
        frozen[top] = False
        f[frozen] = 0.
        return f.reshape(-1, 3)

    def _predict(self, x, proposed, residuals, top):
        # Only stage ordinary coordinates and FixAtoms. Arbitrary constraint
        # callbacks must be called on the real image and only on acceptance.
        group = self.images[0].calc._images
        if not self.prefetch or group.batch_size == 1 or any(
                a.calc._images is not group or a.calc.model is not group.model for a in self.images):
            return {}
        active = residuals >= self._limits(x, top)
        trials = {}
        for i in np.flatnonzero(active):
            trial = self.images[i + 1].copy()
            trial.set_positions(proposed[i])
            if not np.array_equal(trial.positions, x[i]) and np.isfinite(trial.positions).all():
                trials[i] = trial
        try:
            with group.lock:
                outputs = group.compute(list(trials.values()))
                return {i: (trial.positions, result) for (i, trial), result in zip(trials.items(), outputs)}
        except (ValueError, RuntimeError, FloatingPointError):
            # A predicted but unused geometry may be invalid. Retry accepted moves
            # through the ordinary calculator, which reports any actual error.
            return {}

    def _after_moves(self, x, segments, energies, forces, top, trials):
        """Prepare local residuals assuming the preceding trial was accepted.

        For image i only its incoming segment can have changed. The trial for
        image i-1 supplies that segment and the energy at its left end. Use
        the original climbing role here and recompute if the role changes.
        """
        left = [j for j in trials if j + 1 < len(x)]
        if len(left) < 2:
            return {}
        i = np.array(left) + 1
        pos = np.array([trials[j][0] for j in left])
        energy = np.array([trials[j][1][0] for j in left])
        a = self.images[0]
        before = self._mic(x[i] - pos, a.cell.array, a.pbc)
        after = segments[i + 1]
        k = np.asarray(self.k)
        spring = (k[i + 1] * np.linalg.norm(after, axis=(1, 2))
                  - k[i] * np.linalg.norm(before, axis=(1, 2)))
        f, _ = _local_forces(before, after, energies[i + 1] - energy, energies[i + 2] - energies[i + 1],
                             forces[i], spring, i == top if self.climb else None)
        return dict(zip(i, np.linalg.norm(f, axis=2).max(axis=1)))

    def set_positions(self, positions, adjust_positions=True):
        """Decide moves from left to right, as in ASE's dynamic relaxation."""
        saved, self._saved_read = self._saved_read, None
        inner = self.images[1:-1]
        proposed = np.asarray(positions).reshape(len(inner), len(inner[0]), 3)
        if not self._can_project() or any(
                type(a) is not Atoms or any(type(c) is not FixAtoms for c in a.constraints) for a in inner):
            for i, a in enumerate(inner):
                f = self.get_forces().reshape(proposed.shape)[i]
                if np.linalg.norm(f, axis=1).max() >= self.fmax:
                    a.set_positions(proposed[i])
            return

        # A previous move changes the incoming segment of the next image and
        # may change the peak anywhere. Its outgoing segment and physical force
        # are still those at the start of the sweep.
        cell, pbc = inner[0].cell.array, inner[0].pbc
        x = self.get_positions().reshape(proposed.shape)
        if saved is not None:
            # Consume only the start of this sweep. The loop below still
            # updates the incoming segment, energies and peak in move order.
            energies, forces, segments = saved.sweep
            projected = saved.projected
            initial = top = self.imax - 1
        else:
            energies, forces = self._physical()
            segments = self._segments(cell, pbc)
            initial = top = int(energies[1:-1].argsort()[-1])
            projected, _ = _project(segments, energies, forces, self.k, top if self.climb else None)
        residuals = np.linalg.norm(projected, axis=2).max(axis=1)
        predictions = self._predict(x, proposed, residuals, top)
        moved = self._after_moves(x, segments, energies, forces, top, predictions)
        remaining = residuals.tolist()
        for i, a in enumerate(inner):
            if np.array_equal(x[i], proposed[i]):
                continue
            strength = remaining[i]
            if strength is None or (self.climb and (i == top) != (i == initial)):
                # Missed activation or a new climbing role. Read the actual prefix.
                segments[i] = self._mic((x[i] - x[i - 1])[None], cell, pbc)[0]
                f, _ = _project(segments[i:i + 2], energies[i:i + 3], forces[i:i + 1], self.k[i:i + 2],
                                0 if self.climb and i == top else None)
                strength = np.linalg.norm(f[0], axis=1).max()
            distance = np.linalg.norm(x[i] - x[top]) if self.scale_fmax else 0.
            if strength < self.fmax * (1 + self.scale_fmax * distance):
                continue
            a.set_positions(proposed[i])
            x[i] = a.positions
            hit = i in predictions and np.array_equal(predictions[i][0], x[i])
            if hit:
                a.calc.store(a, *predictions[i][1])
            if i + 1 < len(inner):
                remaining[i + 1] = moved.get(i + 1) if hit else None
                if hit:
                    energies[i + 1] = predictions[i][1][0]
                elif saved is not None:
                    # The initial read covered every image. Each earlier
                    # accepted move already refreshed its own calculator.
                    energies[i + 1] = a.calc._images.ordered_energy(a)
                else:
                    energies[i + 1] = a.get_potential_energy()
                top = int(energies[1:-1].argsort()[-1])


def _spring_force(band, force, factor):
    """Replace the spring part of the mixing residual by a spacing correction.

    On a straight block with fixed ends, equal tension means segment lengths
    proportional to 1/k. The displacement of vertex i is the sum of the
    desired length changes to its left. This inverts the scalar spring
    operator in linear time. Use the actual unit tangents on a curved band.
    """
    if band._projection is None:
        raise ValueError("spring_step needs the TurboMACE improved tangent projection")
    lengths, tangent = band._projection
    f = force.reshape(tangent.shape)
    anchors = np.all(tangent == 0., axis=(1, 2))
    if band.climb:
        anchors[band.imax - 1] = True
    if isinstance(band, DyNEB):
        anchors |= np.all(f == 0., axis=(1, 2))

    # Divide by k relative to the softest spring to avoid huge reciprocals.
    k = np.asarray(band.k, dtype=float)
    along = np.einsum("ijk,ijk->i", f, tangent)
    change = np.zeros_like(along)
    left = 0
    for right in [*np.flatnonzero(anchors), len(anchors)]:
        if left < right:
            stiffness = k[left:right + 1]
            weight = stiffness.min() / stiffness
            actual = lengths[left:right + 1]
            target = (actual.sum() / weight.sum()) * weight
            shift = np.cumsum(target - actual)[:-1]
            change[left:right] = factor * shift - along[left:right]
        left = right + 1
    return (f + change[:, None, None] * tangent).reshape(force.shape)


def _mix(history, force, scale):
    """Regularised type-II Anderson mixing of the whole flattened band."""
    dx, df = zip(*history)
    s, y = np.stack(dx), np.stack(df)
    gram = y @ y.T
    # Penalise large extrapolation coefficients relative to the mean squared
    # force change. Repeated or dependent history rows then cause no singularity.
    gram.flat[::len(history) + 1] += 1.e-4 * np.trace(gram) / len(history)
    c = np.linalg.solve(gram, -(y @ force))
    return c @ s + scale * (force + c @ y)


class Anderson(_Optimizer):
    """Fit the coupled NEB forces towards zero using recent steps.

    An ASE optimiser for fixed-cell NEB and DyNEB. Use it like ASE's FIRE.
    A small least-squares problem estimates how to combine the recent steps
    and their changes in band force. The optimiser then takes a short step
    along the predicted remaining force. No energy line search is used.

    ``scale`` is the initial displacement per unit force in Å²/eV. The last
    observed inverse stiffness can adjust it to between 0.01 and 2.5 times
    this value. ``maxstep`` limits the proposed displacement of any one
    atom in Å. ``memory`` is the number of displacement and force differences
    to keep. Start a new optimiser after changing the band or its settings.

    For a TurboMACE band with improved tangents and positive springs,
    set ``spring_step`` to a fraction in (0, 1] to precondition the spring
    forces. Try 0.5 for an uneven path. This is the fraction of the spacing
    error to remove on a straight block at the initial scale, before mixing
    or clipping. The default 0 leaves the forces unchanged. The solver
    always tests convergence with the original band forces.

    The force need not be conservative. A small fitted residual cannot
    guarantee a small actual force, especially when the climbing image or
    active images change. Check convergence and the resulting path.

    See Anderson, JACM 12, 547 (1965) and Walker and Ni, SIAM J. Numer.
    Anal. 49, 1715 (2011).
    """

    def __init__(self, band, *, scale=0.05, maxstep=0.15, memory=8, spring_step=0.,
                 logfile=None, trajectory=None, append_trajectory=False):
        if not isinstance(band, (ASENEB, _ASEDyNEB)):
            raise TypeError("Anderson requires an NEB or DyNEB band")
        if isinstance(memory, bool) or not isinstance(memory, (int, np.integer)) or memory < 1:
            raise ValueError("memory must be a positive integer")
        for key, value in (("scale", scale), ("maxstep", maxstep)):
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be a positive finite number")
        if isinstance(spring_step, bool) or not isinstance(spring_step, Real) or not 0 <= spring_step <= 1:
            raise ValueError("spring_step must be a number between 0 and 1")
        if spring_step:
            if not isinstance(band, NEB) or band.method != "improvedtangent":
                raise ValueError("spring_step requires TurboMACE NEB or DyNEB with improved tangents")
            k = np.asarray(band.k, dtype=float)
            if not np.all(np.isfinite(k) & (k > 0)):
                raise ValueError("spring_step needs finite positive spring constants")
        self.spring_step = float(spring_step)
        self.scale, self.maxstep, self.memory = float(scale), float(maxstep), int(memory)
        self._history = deque(maxlen=int(memory))
        self._previous = None
        super().__init__(band, logfile=logfile, trajectory=trajectory, append_trajectory=append_trajectory)

    def step(self):
        """Take one capped step. Record actual displacements after constraints."""
        self._advance(self.atoms.get_forces())

    def _advance(self, force):
        # The adaptive driver has just evaluated this residual for its force
        # test. Reuse the projection as well as the physical image results.
        band = self.atoms
        f = np.asarray(force, dtype=float).flatten()
        if self.spring_step:
            f = _spring_force(band, f, self.spring_step / self.scale)
        x = band.get_positions().flatten()
        peak = band.imax if band.climb else None
        ff = f @ f
        if not np.isfinite(ff):
            raise FloatingPointError("Nonfinite NEB force norm")
        scale = self.scale
        if self._previous is not None:
            x0, f0, ff0, peak0 = self._previous
            s, y = x - x0, f - f0
            yy, sy = y @ y, s @ y
            if yy > 0 and sy < 0:
                # Best scalar fit to s + scale * y = 0 for this pair.
                scale = np.clip(-sy / yy, 0.01 * scale, 2.5 * scale)
            # Discard the fit across a new climbing role, a doubling of the
            # force norm or an unresolved change (<~ 1e-13 in eV/Å or Å).
            if peak != peak0 or ff > 4 * ff0 or yy <= 1.e-26 or s @ s <= 1.e-26:
                self._history.clear()
            else:
                self._history.append((s, y))
        if self._history:
            try:
                d = _mix(self._history, f, scale)
            except np.linalg.LinAlgError:
                self._history.clear()
            else:
                # Extrapolation may point against the current band force.
                power = d @ f
                if not np.isfinite(power) or power <= 0:
                    self._history.clear()
        if not self._history:
            d = scale * f
        longest = np.linalg.norm(d.reshape(-1, 3), axis=1).max()
        if not np.isfinite(longest):
            raise FloatingPointError("Nonfinite NEB step")
        if longest > self.maxstep:
            d *= self.maxstep / longest
        band.set_positions((x + d).reshape(-1, 3))
        self._previous = x, f, ff, peak


@dataclass(frozen=True)
class BandStage:
    """One adaptive solve. Indices refer to the band at this stage.

    ``first`` and ``last`` are inclusive moving indices. ``fmax`` is the
    largest coupled force norm in eV/Angstrom in that window at exit.
    Only the final stage tests the whole band with its final spring constants.
    ``springs`` records every segment's stiffness, for restarting between stages.
    """

    size: int
    first: int
    last: int
    steps: int
    fmax: float
    final: bool
    springs: tuple[float, ...]


@dataclass
class AutoNEBResult:
    """Adaptive path with physical energies in eV and single-point ASE snapshots.

    ``peak`` is the highest internal image index. ``converged`` tests the
    final full-band residual. ``evaluations`` counts structures submitted to
    the model, ``calls`` counts batches including the endpoints.
    """

    images: list
    energies: np.ndarray
    peak: int
    converged: bool
    stages: tuple[BandStage, ...]
    evaluations: int
    calls: int

    @property
    def barrier(self):
        """Energy of the highest internal image above the first endpoint in eV."""
        return float(self.energies[self.peak] - self.energies[0])

    @property
    def reverse_barrier(self):
        """Energy of the highest internal image above the last endpoint in eV."""
        return float(self.energies[self.peak] - self.energies[-1])


def _check_path(images, model):
    from ase.io.jsonio import encode

    first = images[0]
    if any(not isinstance(a, Atoms) or not len(a) for a in images):
        raise ValueError("each path image must be a nonempty ase.Atoms")
    # Compare the same effective physical inputs as the calculator, including
    # model-dependent metadata. Coordinates alone may vary along a band.
    calc = TurboMACECalculator(model)
    calc._snapshot(first)
    calc._remember_inputs(features_from_atoms(model.program, [first]))
    constraints = encode([c.todict() for c in first.constraints])
    for a in images:
        if (not np.array_equal(a.numbers, first.numbers) or not np.array_equal(a.pbc, first.pbc)
                or not np.array_equal(a.cell.array, first.cell.array) or not np.isfinite(a.positions).all()):
            raise ValueError("AutoNEB needs finite positions, common species order, cell and periodicity")
        if encode([c.todict() for c in a.constraints]) != constraints:
            raise ValueError("AutoNEB needs the same constraints at every image")
        trial = a.copy()
        trial.positions[:] = first.positions
        if calc.check_state(trial):
            raise ValueError("all non-geometric model inputs must agree along an adaptive path")
        trial.set_positions(a.positions.copy())
        if not np.allclose(trial.positions, a.positions, atol=1.e-10, rtol=0.):
            raise ValueError("images disagree on constrained positions")


def _lengths(images, window=None):
    lengths = np.diff([a.positions for a in images], axis=0)
    first = images[0]
    if first.pbc.any():
        # Only individual displacements outside the certified short
        # interval can require an image change. Exclude any vacuum vector
        # when wrapping a slab or wire, however it happens to be tilted.
        radius, _ = _image_window(first.cell.array, first.pbc) if window is None else window
        flat = lengths.reshape(-1, 3)
        long = np.einsum("ij,ij->i", flat, flat) >= radius**2
        if long.any():
            cell = first.cell.uncomplete(first.pbc)
            flat[long] = find_mic(flat[long], cell, first.pbc)[0]
    return np.linalg.norm(lengths.reshape(len(images) - 1, -1), axis=1)


def _gap(lengths, energies, space_energy_ratio):
    """Select a segment using geometric extent and a barrier-weighted energy change."""
    longest = int(lengths.argmax())
    if not lengths[longest] > 0:
        raise ValueError("cannot subdivide a path of zero length")
    span = np.ptp(energies)
    if span > 0:
        height = (energies - energies.min()) / span
        weight = abs(np.diff(height ** 2)) / 2
        weight[lengths == 0] = 0
        steepest = int(weight.argmax())
        if lengths[longest] / lengths.sum() < space_energy_ratio * weight[steepest]:
            return steepest
    return longest


def _copy_image(image):
    out = image.copy()
    out.info = copy.deepcopy(image.info)
    return out


def _snapshots(images):
    snapshots = []
    for a in images:
        b = _copy_image(a)
        b.calc = SinglePointCalculator(b, energy=a.get_potential_energy(apply_constraint=False),
                                       forces=a.get_forces(apply_constraint=False))
        snapshots.append(b)
    return snapshots


class AutoNEB:
    """Grow a fixed-cell path, relaxing local windows before a full-band solve.

    Inspired by Kolsbjerg, Groves and Hammer, JCP 145, 094107 (2016).
    The driver keeps the path in memory and shares unprojected forces across
    insertions. It uses a fresh optimiser for each window. The last solve always
    includes every internal image and uses uniform springs.

    Parameters
    ----------
    model : TurboMACE, program or path-like
        Model used throughout the path.
    n_max : int
        Target image count, including both endpoints. At least three.
    n_simul : int
        Maximum moving images in an insertion window. The final solve uses
        the entire band. Use ``batch_size`` to bound inference memory.
    k : float
        Positive final spring stiffness in eV/Angstrom².
    climb : bool
        Enable climbing for the final solve.
    space_energy_ratio : float
        Insert on the steepest energy-weighted interval when its normalised
        score times this value exceeds the largest normalised gap in space.
        Zero always splits the longest interval.
    interpolate : {"linear", "idpp"}
        Interpolation between existing images.
    mic : bool
        Use minimum-image interpolation (default true). Band springs
        always use minimum images in periodic directions. Linear
        interpolation keeps the supplied displacement on ties.
    optimizer : type
        Optimiser class, by default :class:`Anderson`. Accepts ASE FIRE.
    optimizer_kwargs : dict or None
        Extra constructor arguments for each fresh optimiser.
    batch_size, skin : optional
        As for :class:`NEB`. A positive neighbour skin requires a CPU model.
    **load_options
        Model loading options as in :func:`attach_calculators`.
    """

    def __init__(self, model, *, n_max=9, n_simul=3, k=0.1, climb=True, space_energy_ratio=0.5,
                 interpolate="linear", mic=True, optimizer=Anderson, optimizer_kwargs=None,
                 batch_size=None, skin=0., **load_options):
        self.n_max = count("n_max", n_max)
        self.n_simul = count("n_simul", n_simul)
        if self.n_max < 3:
            raise ValueError("n_max must include at least one internal image")
        self.k = number("k", k)
        self.ratio = number("space_energy_ratio", space_energy_ratio, positive=False, minimum=0)
        if interpolate not in ("linear", "idpp"):
            raise ValueError("interpolate must be 'linear' or 'idpp'")
        if not all(isinstance(flag, (bool, np.bool_)) for flag in (mic, climb)):
            raise TypeError("mic and climb must be booleans")
        self.interpolate, self.mic, self.climb = interpolate, mic, climb
        self.optimizer = optimizer
        self.kwargs = dict(optimizer_kwargs or {})
        self.kwargs.setdefault("logfile", None)
        self.batch_size = None if batch_size is None else count("batch_size", batch_size)
        self.skin = number("skin", skin, positive=False, minimum=0)
        self.model = resolve_potential(model, "AutoNEB", **load_options)

    def _insert(self, start, end, n, window=None):
        points = [_copy_image(start) for _ in range(n)]
        if self.interpolate == "linear":
            delta = end.positions - start.positions
            if self.mic and start.pbc.any():
                cell = start.cell.uncomplete(start.pbc)
                radius, _ = _image_window(cell.array, start.pbc) if window is None else window
                direct = np.linalg.norm(delta, axis=1)
                long = direct >= radius
                # A jump by half a cell admits two equally short paths. Keep
                # the supplied direction when the difference is just roundoff.
                if long.any():
                    nearest, lengths = find_mic(delta[long], cell, start.pbc)
                    tol = 64 * np.finfo(float).eps * np.maximum(direct[long], np.linalg.norm(cell))
                    shorter = lengths + tol < direct[long]
                    delta[np.flatnonzero(long)[shorter]] = nearest[shorter]
            for i, point in enumerate(points, start=1):
                point.set_positions(start.positions + (i / (n + 1)) * delta)
            return points
        # Interpolation may install temporary calculators. Keep it isolated
        # from all physical results on the two anchors.
        images = [_copy_image(start), *points, _copy_image(end)]
        if self.mic and not start.pbc.all():
            for a in images:
                a.cell = start.cell.uncomplete(start.pbc)
        segment = ASENEB(images, method="improvedtangent")
        segment.interpolate(method=self.interpolate, mic=self.mic, apply_constraint=True)
        for a in points:
            a.cell = start.cell
        return points

    def _window(self, images, springs, final):
        previous = [a.calc for a in images]
        band = NEB(images, self.model, k=springs, climb=self.climb and final,
                   batch_size=self.batch_size, skin=self.skin)
        for a, old in zip(images, previous):
            # Only internally owned calculators can provide reusable raw
            # outputs. Projection, springs and climbing role are never copied.
            if (isinstance(old, _ImageCalculator) and old.model is self.model
                    and _BAND_PROPERTIES.issubset(old.results) and not old.check_state(a)):
                a.calc.store(a, old.results["energy"], old.results["forces"])
        return band

    def _solve(self, band, target, steps):
        from ase.optimize import FIRE

        with self.optimizer(band, **self.kwargs) as solver:
            if (self.optimizer is FIRE and self.kwargs["logfile"] is None
                    and self.kwargs.keys() <= {"logfile", "dt", "maxstep"}):
                result = band._run_solver(solver, target, steps, FIREResult)
                return result.steps, result.fmax
            if type(solver) is Anderson and self.kwargs["logfile"] is None and not self.kwargs.get("trajectory"):
                done = band._run_fused(solver, band._private_group(), target, steps)
                if done is not None:
                    return done, float(np.linalg.norm(band.get_forces(), axis=1).max())
                for i in range(steps + 1):
                    f = band.get_forces()
                    residual = float(np.linalg.norm(f, axis=1).max())
                    if residual < target or i == steps:
                        return i, residual
                    solver._advance(f)
            solver.run(fmax=target, steps=steps)
            return solver.nsteps, float(np.linalg.norm(band.get_forces(), axis=1).max())

    def _checkpoint_settings(self):
        settings = {name: getattr(self, name) for name in ("n_max", "n_simul", "k", "climb", "ratio",
                                                           "interpolate", "mic", "batch_size", "skin")}
        settings["search"] = "AutoNEB"
        settings["optimizer"] = f"{self.optimizer.__module__}.{self.optimizer.__qualname__}"
        settings["options"] = {k: v for k, v in self.kwargs.items() if k not in ("logfile", "trajectory")}
        return settings

    def _restart_springs(self, resume, size):
        if (not isinstance(resume, BandStage) or resume.size != size
                or not min(self.n_max, self.n_simul + 2) <= size <= self.n_max
                or len(resume.springs) != size - 1 or resume.final != (size == self.n_max)):
            raise ValueError("resume needs a matching BandStage and path")
        return [number("restart spring", k) for k in resume.springs]

    def save_checkpoint(self, path, stage, images):
        """Atomically save a completed stage and its ordered images.

        Parameters
        ----------
        path : path-like
            Destination in an existing directory, in gzip-compressed ASE JSON.
        stage, images
            A matching pair from the callback to :meth:`run`. Use the same
            model and settings throughout, including on restart.
        """
        from ._search_checkpoint import snapshot, write

        self._restart_springs(stage, len(images))
        _check_path(images, self.model)
        state = {"stage": asdict(stage), "images": [snapshot(a) for a in images]}
        write(path, self.model, self._checkpoint_settings(), state)

    def load_checkpoint(self, path):
        """Load a trusted checkpoint as ``(stage, images)`` for ``run(images, resume=stage)``.

        Checks the model and driver settings. Use this method to inspect
        or modify images before a fresh evaluation. To reuse saved forces
        pass the path directly to ``run(resume=path)``.
        """
        from ._search_checkpoint import read, restore

        state = read(path, self.model, self._checkpoint_settings())
        record = state["stage"]
        stage = BandStage(**{**record, "springs": tuple(record["springs"])})
        images = [restore(record) for record in state["images"]]
        self._restart_springs(stage, len(images))
        _check_path(images, self.model)
        return stage, images

    def run(self, images=None, *, fmax=0.05, steps=200, insertion_fmax=None, callback=None, resume=None):
        """Run or resume from an ordered sequence of images, including both endpoints.

        Parameters
        ----------
        images : sequence of ase.Atoms, optional
            Two to ``n_max`` images with common cell, periodicity, atom ordering,
            constraints and model inputs. The caller's calculators and coordinates
            are left untouched. Omit when resuming directly from a file.
        fmax : float
            Final maximum per-atom band force in eV/Angstrom.
        steps : int
            Step limit per stage. Zero evaluates and inserts without relaxing.
        insertion_fmax : float or None
            Window tolerance in eV/Angstrom. Defaults to twice ``fmax``.
        callback : callable or None
            Called with the stage and independent single-point snapshots of
            the full path after each solve. Save these to resume an interrupted run.
        resume : BandStage, path-like or None
            With the corresponding images, restore the intermediate spring
            constants and proceed directly to the next insertion. Keep the
            model and search settings fixed. A final stage restarts the
            full-band solve with a fresh history. Supplying a path to a
            trusted checkpoint from :meth:`save_checkpoint` restores the
            physical energies and forces too. Explicitly supplied images
            always start with fresh model evaluations.

        Returns
        -------
        AutoNEBResult
            Final path, barriers, convergence flag and per-stage diagnostics.
        """
        from_file = isinstance(resume, (str, PathLike))
        if from_file:
            if images is not None:
                raise ValueError("omit images when resuming directly from a checkpoint")
            resume, images = self.load_checkpoint(resume)
        elif images is None:
            raise ValueError("provide images or a checkpoint path")
        images = list(images)
        if not 2 <= len(images) <= self.n_max:
            raise ValueError("provide between two and n_max images")
        target = number("fmax", fmax)
        coarse = 2 * target if insertion_fmax is None else number("insertion_fmax", insertion_fmax)
        steps = number("steps", steps, integer=True, positive=False, minimum=0)
        if not from_file:
            _check_path(images, self.model)
        path = [_copy_image(a) for a in images]
        window = _image_window(path[0].cell.array, path[0].pbc)
        initial = min(self.n_max, self.n_simul + 2)
        if resume is not None:
            springs = self._restart_springs(resume, len(path))
            if from_file:
                # Only snapshots read and validated here may seed the
                # cache. A caller's calculators can belong to another model.
                attach_calculators(path, self.model, batch_size=self.batch_size, skin=self.skin)
                for a, saved in zip(path, images, strict=True):
                    a.calc.store(a, saved.get_potential_energy(apply_constraint=False),
                                 saved.get_forces(apply_constraint=False))
        else:
            springs = [self.k] * (max(initial, len(path)) - 1)
        if len(path) == 2:
            path[1:1] = self._insert(path[0], path[1], initial - 2, window)
        while len(path) < initial:
            j = int(_lengths(path, window).argmax())
            path[j + 1:j + 1] = self._insert(path[j], path[j + 1], 1, window)
        if not _lengths(path, window).max() > 0:
            raise ValueError("path must have nonzero length")
        stages = []
        calls = evaluations = 0

        def solve(first, last, final=False):
            nonlocal calls, evaluations
            ks = self.k if final else springs[first - 1:last + 1]
            band = self._window(path[first - 1:last + 2], ks, final)
            n, force = self._solve(band, target if final else coarse, steps)
            if not np.isfinite(force) or not np.isfinite(band.energies).all():
                raise FloatingPointError("non-finite adaptive band energy or force")
            group = band.images[0].calc._images
            calls += group.calls
            evaluations += group.evaluations
            constants = (self.k,) * (len(path) - 1) if final else tuple(springs)
            stages.append(BandStage(len(path), first, last, n, force, final, constants))
            if callback is not None:
                callback(stages[-1], _snapshots(path))
            return band

        if len(path) < self.n_max:
            if len(path) == initial and resume is None:
                solve(1, len(path) - 2)
            elif not from_file:
                # A restart or a supplied path that already spans several windows.
                attach_calculators(path, self.model, batch_size=self.batch_size, skin=self.skin)
                group = path[0].calc._images
                group.evaluate(None)
                calls, evaluations = group.calls, group.evaluations
            while len(path) < self.n_max:
                energy = np.array([a.get_potential_energy() for a in path])
                if not np.isfinite(energy).all():
                    raise FloatingPointError("non-finite adaptive image energy")
                j = _gap(_lengths(path, window), energy, self.ratio)
                path[j + 1:j + 1] = self._insert(path[j], path[j + 1], 1, window)
                # The old tension is k*d. Each half segment now has stiffness
                # 2*k to preserve that tension on a straight interval.
                springs[j:j + 1] = [2 * springs[j]] * 2
                if len(path) < self.n_max:
                    first = max(1, min(j + 1 - self.n_simul // 2, len(path) - 1 - self.n_simul))
                    solve(first, first + self.n_simul - 1)
        final = solve(1, len(path) - 2, final=True)
        return AutoNEBResult(_snapshots(path), final.energies.copy(), int(final.imax),
                             stages[-1].fmax < target, tuple(stages), evaluations, calls)
