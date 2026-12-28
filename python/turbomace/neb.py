"""Evaluate the moving images of an ASE elastic band in batches."""

from __future__ import annotations

import copy
from threading import RLock
from weakref import ref

import numpy as np
from ase.calculators.calculator import all_changes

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
