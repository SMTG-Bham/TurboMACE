"""Evaluate the moving images of an ASE elastic band in batches."""

from __future__ import annotations

import copy
from threading import RLock
from weakref import ref

import numpy as np
from ase.calculators.calculator import all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic
from ase.mep import NEB as ASENEB
from ase.optimize.precon import PreconImages

from .ase import TurboMACECalculator
from .embedding import features_from_atoms
from .model import as_model

_BAND_PROPERTIES = frozenset(("energy", "free_energy", "forces"))


class _Images:
    """One inference engine. Each image keeps its own ASE snapshot and physical results."""

    def __init__(self, images, model, batch_size):
        self.images = [ref(image) for image in images]
        self.model = model
        self.batch_size = batch_size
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

        # Invalidate first. Even a failed call must not leave a new snapshot with an old force.
        for _, calc in pending:
            calc.results = {}
        for start in range(0, len(pending), self.batch_size):
            group = pending[start:start + self.batch_size]
            data = self.model.compute([image for image, _ in group], forces=True, stress=False)
            offset = 0
            for i, (image, calc) in enumerate(group):
                energy = float(data["energy"][i])
                forces = data["forces"][offset:offset + len(image)].copy()
                offset += len(image)
                calc._snapshot(image)
                calc._remember_inputs(features_from_atoms(self.model.program, [image]))
                calc.results = {"energy": energy, "free_energy": energy, "forces": forces}


class _ImageCalculator(TurboMACECalculator):
    _images = None
    _image = None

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


def attach_calculators(images, model, *, batch_size=None, **load_options):
    """Attach independent ASE calculators that batch changed images of a nudged elastic band.

    Call this once on a sequence of distinct ASE Atoms objects before using ASE's NEB or
    DyNEB. Replaces their calculators. All images share a loaded TurboMACE model. A path or
    Program is loaded once with the given loading options. Leave ASE's parallel option off.

    The first request for energy or forces evaluates all uncached images, including the
    endpoints. Subsequent requests submit only changed images, in groups of at most
    ``batch_size`` images (default all). Forces in the cache are unconstrained. ASE applies
    constraints and recomputes the coupled NEB forces. A stress or other property request
    uses the ordinary single-image calculator. Attach again if adding or replacing images.
    """
    images = list(images)
    if not images or any(not len(image) for image in images):
        raise ValueError("attach_calculators needs nonempty images")
    if len(set(map(id, images))) != len(images):
        raise ValueError("use a distinct Atoms object for each image")
    if batch_size is None:
        batch_size = len(images)
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("batch_size must be a positive number of images")
    model = as_model(model, **load_options)
    group = _Images(images, model, int(batch_size))
    prototype = _ImageCalculator(model)
    for image, image_ref in zip(images, group.images):
        calc = copy.copy(prototype)
        calc._image, calc._images = image_ref, group
        image.calc = calc


def _direct_radius(cell, pbc):
    """Strictly inside half the minimum periodic height, including for a skew slab.

    For a nonzero translation z @ a choose the largest absolute integer z[j]. Its
    recovered value (z @ a) @ g[:, j] is off by at most abs(z[j]) * error[j].
    Thus every such translation has length at least (1-error[j]) / norm(g[:, j]).
    Include slack for the three-term products. Fall back on uncertain cells.
    """
    a = cell[pbc]
    if not len(a):
        return np.inf
    try:
        g = np.linalg.pinv(a)
    except np.linalg.LinAlgError:
        return 0.
    error = np.abs(a @ g - np.eye(len(a))).sum(axis=0)
    error += 64 * np.finfo(float).eps * (1 + (np.abs(a) @ np.abs(g)).sum(axis=0))
    lengths = np.linalg.norm(g, axis=0)
    if not ((error < 1).all() and (lengths > 0).all()):
        return 0.
    return 0.5 * float(np.min((1 - error) / lengths))


def _project(segments, energies, forces, k, climb):
    """Improved tangent of Henkelman and Jónsson, JCP 113, 9978 (2000).

    Each displacement points towards the final image. Share it and its length
    between both neighbours. At a turn the positive energy rise multiplies the
    forward segment, the negative rise in magnitude multiplies the backward one.
    """
    rises = np.diff(energies)
    hi = np.maximum(rises[:-1], rises[1:])
    lo = np.minimum(rises[:-1], rises[1:])
    forward = np.where(lo > 0, 1., np.maximum(hi, 0.))
    backward = np.where(hi < 0, 1., np.maximum(-lo, 0.))
    tangent = forward[:, None, None] * segments[1:] + backward[:, None, None] * segments[:-1]
    length = np.linalg.norm(tangent, axis=(1, 2), keepdims=True)
    # A flat triple or exactly opposite weighted segments can give a zero tangent.
    np.divide(tangent, length, out=tangent, where=length != 0.)
    along = np.einsum("ijk,ijk->i", forces, tangent)
    tension = k * np.linalg.norm(segments, axis=(1, 2))
    correction = np.diff(tension) - along
    if climb is not None:
        correction[climb] = -2 * along[climb]
    return forces + correction[:, None, None] * tangent


class NEB(ASENEB):
    """An ASE elastic band with batched TurboMACE forces and vectorised improved tangents.

    Pass distinct ASE images, including the two endpoints, and a model or a path to
    one. This replaces the image calculators. Use ASE's interpolation and optimisers
    as usual. The cell and periodicity are fixed across a band. The spring constant
    ``k`` is in eV/Å² and may be given separately for each segment. Set ``climb=True``
    to reverse the highest internal image's parallel force and remove its spring.
    The improved tangent is the default. Other methods use ASE's band forces.

    ``batch_size`` limits the number of images in each model call. Extra keyword
    arguments configure a model loaded from a path, as in :func:`attach_calculators`.
    """

    def __init__(self, images, model, *, k=0.1, climb=False, method="improvedtangent",
                 batch_size=None, **load_options):
        images = list(images)
        if len(images) < 3:
            raise ValueError("NEB needs two endpoints and at least one internal image")
        super().__init__(images, k=k, climb=climb, method=method)
        if np.shape(self.k) != (len(images) - 1,):
            raise ValueError("give one spring constant or one per segment")
        attach_calculators(images, model, batch_size=batch_size, **load_options)
        self._window = None
        self._projected = False

    def iterimages(self):
        """Yield independent snapshots with unprojected energies and atomic forces."""
        if not self._projected:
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
        """Unconstrained physical forces for ASE clients using the older band API."""
        if getattr(self, "_projected", False):
            return np.array([a.get_forces(apply_constraint=False) for a in self.images])
        if isinstance(getattr(ASENEB, "real_forces", None), property):
            return super().real_forces
        return self._legacy_forces

    @real_forces.setter
    def real_forces(self, value):
        # Older ASE releases assign this array both at construction and during evaluation.
        self._legacy_forces = value

    def _segments(self, cell, pbc):
        segments = np.diff([a.positions for a in self.images], axis=0)
        if not pbc.any():
            return segments
        key = cell.tobytes(), pbc.tobytes()
        if self._window is None or self._window[0] != key:
            self._window = key, _direct_radius(cell, pbc)
        max_sq = np.einsum("ijk,ijk->ij", segments, segments).max(axis=1)
        # Half-cell ties and longer displacements retain ASE's minimum-image convention.
        for i in np.flatnonzero(max_sq >= self._window[1] ** 2):
            segments[i] = find_mic(segments[i], cell, pbc)[0]
        return segments

    def get_forces(self):
        """Return coupled forces in ASE's flattened internal image order."""
        self._projected = False
        if self.method != "improvedtangent" or any(
                not isinstance(a.calc, _ImageCalculator) or a.calc._image is None or a.calc._image() is not a
                for a in self.images):
            return super().get_forces()
        cell, pbc = self.images[0].cell.array, self.images[0].pbc
        if any(not np.array_equal(a.pbc, pbc) or not np.array_equal(a.cell.array, cell)
               for a in self.images[1:]):
            return super().get_forces()
        energies = np.array([a.get_potential_energy() for a in self.images])
        forces = np.array([a.get_forces() for a in self.images[1:-1]])
        # Match ASE's choice among equal interior energies.
        top = int(energies[1:-1].argsort()[-1])
        climb = top if self.climb else None
        projected = _project(self._segments(cell, pbc), energies, forces, self.k, climb)
        self.energies, self.imax, self.emax = energies, top + 1, energies[top + 1]
        # The public identity preconditioner supplies the residual convention of the
        # installed ASE. Releases differ on component vs per-atom maxima.
        if self.precon is None:
            self.precon = PreconImages(None, self.images)
        self.residuals = [self.precon.get_residual(i + 1, f) for i, f in enumerate(projected)
                          if i != climb or len(projected) == 1]
        self._projected = True
        return projected.reshape(-1, 3)
