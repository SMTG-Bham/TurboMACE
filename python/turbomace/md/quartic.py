"""Opt-in, fixed-cell multiple time stepping for diamond crystals."""

import hashlib
import json
import threading
from numbers import Integral

import numpy as np
import torch
from ase import units

from . import _quartic as fit
from .driver import LOG_DTYPE, MDResult


_MPA0 = "14b05bb2a00e67b1044d71516ef301e28a9201d154c17aea53f4703248c53b48"


def _fingerprint(program):
    # The file container can differ between exports. Identify the actual
    # operations and numerical weights independently of serialisation.
    h = hashlib.sha256()
    for op in program.ops:
        h.update(json.dumps(vars(op), sort_keys=True).encode())
    for name, array in sorted(program.tensors.items()):
        h.update(json.dumps((name, array.shape, array.dtype.str)).encode())
        h.update(np.ascontiguousarray(array))
    h.update(json.dumps(list(program.meta['atomic_numbers'])).encode())
    return h.hexdigest()


def _check_atoms(atoms, ideal):
    if (len(atoms) != len(ideal) or not atoms.pbc.all() or atoms.constraints
            or not np.array_equal(atoms.numbers, ideal.numbers)
            or not np.array_equal(atoms.get_masses(), ideal.get_masses())
            or not np.allclose(atoms.cell, ideal.cell, atol=1e-12, rtol=0)):
        raise ValueError("expected the original periodic cell, species and masses without constraints")
    fit.check_positions(atoms.positions, ideal.positions)


def _reference(atoms):
    from ase.build import bulk

    if len(atoms) != 4096 or atoms[0].symbol not in ("Si", "Ge"):
        raise ValueError("expected 4096 atoms of diamond Si or Ge")
    element = atoms[0].symbol
    unit = bulk(element, "diamond", a=fit.LATTICES[element], cubic=True)
    ideal = unit * 8
    _check_atoms(atoms, ideal)
    if not np.allclose(atoms.positions, ideal.positions, atol=1e-12, rtol=0):
        raise ValueError("reference must be the perfect, unwrapped ASE diamond lattice in repeat order")
    return unit, ideal


def _initial_velocity(atoms):
    if not atoms.has("momenta"):
        raise ValueError("initial velocities are required")
    v = atoms.get_velocities()
    if not np.isfinite(v).all() or np.max(np.abs(v.mean(axis=0))) > 1e-8:
        raise ValueError("expected finite velocities with zero centre-of-mass motion")
    if not 0 < atoms.get_kinetic_energy() * 2 / (3 * (len(atoms) - 1) * units.kB) <= 700:
        raise ValueError("initial kinetic temperature must be positive and at most 700 K")
    return v


class QuarticNVE:
    """Prepare an opt-in conservative split for a fixed periodic diamond crystal.

    Use a CUDA fp64 MPA-0 model with the default spline settings. The
    reference must be a perfect ASE cubic diamond cell repeated 8 times
    along each axis, with natural masses. Lattice constants are 5.43 Å
    for Si and 5.658 Å for Ge. Fit once and reuse sequentially with the
    same model. Do not modify the model or use it concurrently.

    Each outer interval of 8 fs contains eight 1 fs Verlet steps with
    a fitted inner potential and symmetric full-model residual kicks.
    The trajectory differs from full-force Verlet. See the MD guide
    for tested conditions and limitations.
    """

    def __init__(self, model, reference):
        unit, ideal = _reference(reference)
        if (not model.is_cuda or model.precision != "fp64" or model.r_max != 6.
                or model.dispersion is not None or model.radial != "spline"
                or model.spline_tol != 1e-7 or _fingerprint(model.program) != _MPA0):
            raise ValueError("QuarticNVE requires the qualified CUDA fp64 MPA-0 export with default splines")
        self._prepare(model, unit, ideal, 8)

    def _prepare(self, model, unit, ideal, repeat):
        self._ideal = ideal
        self._device = model.device
        self._lock = threading.Lock()
        self._mass = self._ideal.get_masses()[:, None]
        x = self._ideal.positions
        with torch.cuda.device(self._device), torch.no_grad():
            self._full = fit.force_evaluator(model, self._ideal)
            base = fit.harmonic(x, self._full, repeat)
            params = fit.fit_correction(model, unit)
            add = fit.correction(fit.Tetrahedra(model, self._ideal), fit.Radial(model, self._ideal), params)
            probe = x + np.random.default_rng(120).normal(0, .035, x.shape)
            fit.check_fit(add, (probe, None), x)
            self._advance = fit.capture_interval(lambda u: base(u) + add(u),
                                                 int(self.outer_fs / self.inner_fs), x, self._mass, self.inner_fs)

    @property
    def outer_fs(self):
        """Time between successive full model evaluations in femtoseconds."""
        return 8.

    @property
    def inner_fs(self):
        """Time between successive inner potential evaluations in femtoseconds."""
        return 1.

    def run(self, atoms, *, steps, observe=None):
        """Integrate an equilibrated ASE structure for an integer number of outer steps.

        Supply unwrapped positions and velocities with zero net momentum.
        An optional callable receives the outer step number and copies of
        positions and velocities in ASE units at step zero and each full
        endpoint. Observations are provisional until the run succeeds.

        Return an MDResult with the final single-point calculation and a
        log at every outer step. Pressure and target temperature are NaN.
        Invalid inputs or loss of neighbour coverage raise ValueError.
        Numerical or energy guard failures raise FloatingPointError.
        The input structure is never modified.
        """
        if not isinstance(steps, Integral) or isinstance(steps, bool) or steps <= 0:
            raise ValueError("steps must be a positive integer")
        if observe is not None and not callable(observe):
            raise TypeError("observe must be callable")
        if steps > np.iinfo(np.intp).max // LOG_DTYPE.itemsize - 1:
            raise ValueError("steps exceeds the log capacity")
        _check_atoms(atoms, self._ideal)
        v = _initial_velocity(atoms)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("cannot run the same QuarticNVE instance concurrently")
        try:
            with torch.cuda.device(self._device):
                return self._integrate(atoms.copy(), v, int(steps), observe)
        finally:
            self._lock.release()

    def _integrate(self, atoms, v, steps, observe):
        n = len(atoms)
        volume = atoms.get_volume()
        log = np.empty(steps + 1, dtype=LOG_DTYPE)
        x = atoms.positions.copy()
        half = self.outer_fs * units.fs / 2
        for i in range(steps + 1):
            state = self._full(x, virial=i == steps)
            f = state["forces"]
            if not np.isfinite(f).all():
                raise FloatingPointError(f"non-finite forces at step {i}")
            if i:
                v += half * f / self._mass
            kinetic = .5 * (self._mass * v**2).sum()
            temp = 2 * kinetic / ((3 * n - 3) * units.kB)
            potential = state["energy"].item()
            total = potential + kinetic
            log[i] = (i, potential, kinetic, temp, np.nan, volume, total, np.nan)
            if not abs(total - log["conserved"][0]) < 1e-4 * n:
                raise FloatingPointError(f"non-finite energy or excursion of at least 0.1 meV/atom at step {i}")
            if observe is not None:
                observe(i, x.copy(), v.copy())
            if i < steps:
                v += half * f / self._mass
                x, v = self._advance(x, v)

        if steps * self.outer_fs >= 3000:
            times = log["step"] * (self.outer_fs / 1000)
            drift = np.polyfit(times, log["conserved"] * (1000 / n), 1)[0]
            if not abs(drift) < .01:
                raise FloatingPointError("absolute drift reached 0.01 meV/atom/ps")
        from ase.calculators.singlepoint import SinglePointCalculator
        from ase.stress import full_3x3_to_voigt_6_stress

        stress = full_3x3_to_voigt_6_stress(state["dE_dstrain"][0] / volume)
        if not np.isfinite(stress).all():
            raise FloatingPointError("non-finite final stress")
        atoms.positions[:] = x
        atoms.set_velocities(v)
        atoms.calc = SinglePointCalculator(atoms, energy=potential, forces=f, stress=stress)
        return MDResult(atoms, potential, False, steps, log)
