"""Batched evaluation of independent structures, volume scans and static strain response."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.stress import full_3x3_to_voigt_6_stress

from ._validation import number
from .model import resolve_potential


def _count(name, value, minimum=1):
    try:
        n = -1 if isinstance(value, (bool, np.bool_)) else operator.index(value)
    except TypeError:
        n = -1
    if n < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return n


def _batches(model, frames, batch_size, max_atoms, snapshot):
    # Consume at most one extra frame to check the atom budget. A trajectory
    # iterator may yield the same mutable Atoms object at every step.
    if batch_size is not None:
        batch_size = _count("batch_size", batch_size)
    if max_atoms is not None:
        max_atoms = _count("max_atoms", max_atoms)
    elif batch_size is None:
        max_atoms = 4096
    single_thread = False
    if batch_size is None and getattr(model, "device", None) == "cpu":
        from . import _core
        single_thread = (getattr(model, "num_threads", 0) or _core.num_threads()) == 1
    batch, total = [], 0
    for atoms in frames:
        if not isinstance(atoms, Atoms) or not len(atoms):
            raise ValueError("each frame must be a nonempty ase.Atoms")
        limit = batch_size or (1 if single_thread and len(atoms) >= 24 else 32)
        if batch and (len(batch) >= limit or (max_atoms is not None and total + len(atoms) > max_atoms)):
            yield batch
            batch, total = [], 0
        batch.append(atoms.copy() if snapshot else atoms)
        total += len(atoms)
        if len(batch) >= limit or (max_atoms is not None and total >= max_atoms):
            yield batch
            batch, total = [], 0
    if batch:
        yield batch


@dataclass
class FrameResults:
    """Results in input order.

    ``energies`` has shape (frames,) in eV. If requested, ``forces`` is a
    tuple of (atoms, 3) arrays in eV/Angstrom and ``stresses`` is a
    (frames, 3, 3) array in eV/Angstrom³. ``calls`` counts model submissions.
    """

    energies: np.ndarray
    forces: tuple[np.ndarray, ...] | None
    stresses: np.ndarray | None
    calls: int


def _evaluate(model, frames, *, forces=False, stress=False, batch_size=None, max_atoms=None,
              apply_constraint=True, snapshot=False):
    energies, gradients, stresses = [], [], []
    calls = 0
    for group in _batches(model, frames, batch_size, max_atoms, snapshot):
        if stress:
            from ._stress import stress_volume

            if any(not stress_volume(a.cell.array, a.pbc, getattr(model, "is_polar", False)) > 0 for a in group):
                raise ValueError("stress requires a cell of positive volume and full periodicity for polar models")
        result = model.compute(group, forces=forces, stress=stress)
        calls += 1
        e = np.asarray(result["energy"], dtype=float).copy()
        if e.shape != (len(group),):
            raise ValueError("model must return one energy per frame")
        if stress:
            s = np.asarray(result["stress"], dtype=float).copy()
            if s.shape != (len(group), 3, 3):
                raise ValueError("model must return a 3 by 3 stress per frame")
            # Match ASE's conversion of the two off-diagonal entries to a single stress.
            s = (s + s.transpose(0, 2, 1)) * 0.5
        if forces:
            f = np.asarray(result["forces"], dtype=float).copy()
            if f.shape != (sum(map(len, group)), 3):
                raise ValueError("model must return a force vector per atom")
        offset = 0
        for i, a in enumerate(group):
            if forces:
                fi = f[offset:offset + len(a)]
                offset += len(a)
            if apply_constraint and a.constraints:
                from ase.calculators.singlepoint import SinglePointCalculator

                # Delegate constraint callbacks to ASE once, on a detached
                # snapshot. Never replace the user's calculator or its cache.
                at = a.copy()
                at.calc = SinglePointCalculator(at, energy=e[i], free_energy=e[i], forces=fi if forces else None,
                                                stress=full_3x3_to_voigt_6_stress(s[i]) if stress else None)
                e[i] = at.get_potential_energy()
                if forces:
                    fi = at.get_forces()
                if stress:
                    s[i] = at.get_stress(voigt=False)
            if forces:
                gradients.append(fi)
        energies.append(e)
        if stress:
            stresses.append(s)
    energy = np.concatenate(energies) if energies else np.empty(0)
    sigma = (np.concatenate(stresses) if stresses else np.empty((0, 3, 3))) if stress else None
    if not (np.isfinite(energy).all() and (sigma is None or np.isfinite(sigma).all())
            and all(np.isfinite(x).all() for x in gradients)):
        raise ValueError("non-finite model or constraint result")
    return FrameResults(energy, tuple(gradients) if forces else None, sigma, calls)


def evaluate_frames(model, frames, *, forces=False, stress=False, batch_size=None, max_atoms=None,
                    apply_constraint=True):
    """Re-evaluate independent frames in bounded batches, requesting only the outputs in use.

    Parameters
    ----------
    model : TurboMACE, path-like or potential
        Loaded model, program, model path or potential with a batched ``compute``.
    frames : ase.Atoms or iterable of ase.Atoms
        Structures in Angstrom. Iterators may reuse a mutable structure.
    forces, stress : bool
        Also return forces or stress. Both default to false.
    batch_size, max_atoms : int or None
        Upper bounds on structures and atoms per call. An oversized frame runs
        alone. With neither set the limits are 32 frames and 4096 atoms.
        A single CPU thread takes frames of at least 24 atoms one at a time
        unless ``batch_size`` is given.
    apply_constraint : bool
        Apply ASE postprocessing to the requested properties (default true).
        Constraints must be evaluable from those properties alone.

    Returns
    -------
    FrameResults
        Predictions for the supplied model. Existing calculators are ignored.
    """
    model = resolve_potential(model, "evaluate_frames", needs=("compute",))
    if isinstance(frames, Atoms):
        frames = [frames]
    return _evaluate(model, frames, forces=forces, stress=stress, batch_size=batch_size, max_atoms=max_atoms,
                     apply_constraint=apply_constraint, snapshot=not isinstance(frames, (list, tuple)))


@dataclass
class EquationOfState:
    """Fitted equation of state for one cell.

    ``volumes`` and ``energies`` are the input samples. ``v0``, ``e0`` and
    ``bulk_modulus`` use Angstrom³, eV and eV/Angstrom³. ``bulk_derivative``
    is the dimensionless pressure derivative at the minimum.
    """

    volumes: np.ndarray
    energies: np.ndarray
    v0: float
    e0: float
    bulk_modulus: float
    bulk_derivative: float
    eos: str
    _fit: np.polynomial.Polynomial = field(repr=False)
    _power: float = field(repr=False)

    def _coordinate(self, volume):
        v = np.asarray(volume, dtype=float)
        if not (np.isfinite(v).all() and (v > 0).all()):
            raise ValueError("volume must be positive and finite")
        return v, v ** (-self._power)

    def energy(self, volume):
        """Return the fitted energy in eV at one or many volumes in Angstrom³."""
        return self._fit(self._coordinate(volume)[1])

    def pressure(self, volume):
        """Return minus the fitted energy derivative in eV/Angstrom³ at volumes in Angstrom³."""
        v, x = self._coordinate(volume)
        return self._power * x * self._fit.deriv()(x) / v


def fit_eos(volumes, energies, *, eos="sj"):
    """Fit a cubic in inverse length or its square by linear least squares.

    Parameters
    ----------
    volumes, energies : array-like
        Volumes in Angstrom³ and corresponding cell energies in eV. At least
        four distinct volumes are required. Use the same composition throughout.
    eos : {"sj", "birchmurnaghan"}
        Stabilised jellium or third-order Birch–Murnaghan.

    Returns
    -------
    EquationOfState
        The stable minimum within the scan. A missing minimum raises ValueError.
    """
    if eos not in ("sj", "birchmurnaghan"):
        raise ValueError("eos must be 'sj' or 'birchmurnaghan'")
    v, e = np.array(volumes, dtype=float), np.array(energies, dtype=float)
    if (v.ndim != 1 or e.shape != v.shape or not np.isfinite(v).all() or not np.isfinite(e).all()
            or not (v > 0).all() or np.unique(v).size < 4):
        raise ValueError("need finite paired energies and at least four distinct positive volumes")
    power = (1 if eos == "sj" else 2) / 3
    x = v ** -power
    # Rescale the abscissae to [-1, 1] and remove the large atomic energy
    # offset. Differentiate in this basis to avoid subtracting large terms.
    ref = e.min()
    poly, diagnostic = np.polynomial.Polynomial.fit(x, e - ref, 3, full=True)
    if diagnostic[1] != 4:
        raise ValueError("rank-deficient volume scan")
    # In the scaled coordinate solve a z² + b z + c = 0 for the root
    # with *positive* curvature. The rationalised form also works when
    # the cubic coefficient vanishes. A companion matrix loses accuracy
    # here because the unwanted second root can be arbitrarily far away.
    c, b, a = poly.deriv().coef
    disc = b * b - 4 * a * c
    if disc > 0 and (b >= 0 or a != 0):
        root = np.sqrt(disc)
        z = -2 * c / (b + root) if b >= 0 else (root - b) / (2 * a)
        if abs(z) <= 1:
            lo, hi = poly.domain
            scale = (hi - lo) * 0.5
            u = (lo + hi) * 0.5 + z * scale
            volume = u ** (-1 / power)
            bulk = root * (power * u) ** 2 / (scale * volume)
            derivative = 2 + 3 * power + power * u * 2 * a / (scale * root)
            return EquationOfState(v, e, float(volume), float(poly(u) + ref), float(bulk),
                                   float(derivative), eos, poly + ref, power)
    raise ValueError("no stable minimum within the volume scan, widen or recenter the range")


def _cell(atoms):
    if not isinstance(atoms, Atoms) or not len(atoms) or atoms.cell.rank != 3:
        raise ValueError("need a nonempty structure with a full cell")
    cell = atoms.cell.array
    if not np.isfinite(cell).all() or not abs(np.linalg.det(cell)) > 0:
        raise ValueError("cell must have positive volume")
    if any(hasattr(c, "adjust_cell") for c in atoms.constraints):
        raise ValueError("cell-changing constraints are incompatible with an imposed deformation")
    return cell


def _deformed(atoms, cell):
    a = atoms.copy()
    a.set_cell(cell, scale_atoms=True)
    return a


def equation_of_state(model, atoms, *, npoints=11, eps=0.04, eos="sj", batch_size=None, max_atoms=None):
    """Scan a fixed composition at constant fractional coordinates and fit its equation of state.

    Parameters
    ----------
    model : TurboMACE, path-like or potential
        As in :func:`evaluate_frames`.
    atoms : ase.Atoms
        A nonempty reference cell. The input and its calculator are unchanged.
    npoints : int
        Number of uniformly spaced volumes including both endpoints, at least four.
    eps : float
        Relative half-width in volume, strictly between zero and one.
    eos : {"sj", "birchmurnaghan"}
        Fit used by :func:`fit_eos`.
    batch_size, max_atoms : int or None
        Per-call limits as in :func:`evaluate_frames`.

    Returns
    -------
    EquationOfState
        Measured samples, equilibrium values and fit.
    """
    npoints = _count("npoints", npoints, 4)
    eps = number("eps", eps, maximum=1, open_max=True)
    if eos not in ("sj", "birchmurnaghan"):
        raise ValueError("eos must be 'sj' or 'birchmurnaghan'")
    cell = _cell(atoms)
    model = resolve_potential(model, "equation_of_state", needs=("compute",))
    volumes = []

    def frames():
        for factor in np.linspace(1 - eps, 1 + eps, npoints):
            a = _deformed(atoms, cell * factor ** (1 / 3))
            volumes.append(a.get_volume())
            yield a

    samples = _evaluate(model, frames(), batch_size=batch_size, max_atoms=max_atoms)
    return fit_eos(volumes, samples.energies, eos=eos)


def elastic_tensor(model, atoms, *, h=0.001, symmetric=False, batch_size=None, max_atoms=None):
    """Differentiate the Cauchy stress at fixed fractional coordinates.

    Parameters
    ----------
    model : TurboMACE, path-like or potential
        As in :func:`evaluate_frames`.
    atoms : ase.Atoms
        Nonempty reference cell. No internal relaxation is performed.
    h : float
        Positive strain amplitude below one.
    symmetric : bool
        False gives ASE's 18 ordered deformations. True uses 12 probes,
        splitting each engineering shear between its two off-diagonal
        entries. This removes rotations and can change the result under prestress.
    batch_size, max_atoms : int or None
        Per-call limits as in :func:`evaluate_frames`.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3, 3, 3), in eV/Angstrom³. Entry [i,j,k,l] differentiates
        stress [k,l] with respect to entry [i,j] of the right multiplier of
        the row cell. No major symmetry is imposed.
    """
    h = number("h", h, maximum=1, open_max=True)
    cell = _cell(atoms)
    model = resolve_potential(model, "elastic_tensor", needs=("compute",))
    pairs = [(i, j) for i, j in np.ndindex(3, 3) if not symmetric or i <= j]

    def frames():
        for i, j in pairs:
            delta = np.zeros((3, 3))
            delta[i, j] = h
            if symmetric and i != j:
                delta[i, j] = delta[j, i] = 0.5 * h
            for sign in (1, -1):
                yield _deformed(atoms, cell @ (np.eye(3) + sign * delta))

    stress = _evaluate(model, frames(), stress=True, batch_size=batch_size, max_atoms=max_atoms).stresses
    out = np.empty((3, 3, 3, 3))
    for (i, j), derivative in zip(pairs, (stress[::2] - stress[1::2]) / (2 * h), strict=True):
        out[i, j] = derivative
        if symmetric:
            out[j, i] = derivative
    return out
