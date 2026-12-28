"""Batched evaluation of independent structures, volume scans and static strain response."""

from __future__ import annotations

import numbers
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise, permutations, product

import numpy as np
from ase import Atoms
from ase.stress import full_3x3_to_voigt_6_stress

from ._validation import count, number
from .model import resolve_potential


def _batches(model, frames, batch_size, max_atoms, snapshot):
    # Consume at most one extra frame to check the atom budget. A trajectory
    # iterator may yield the same mutable Atoms object at every step.
    if batch_size is not None:
        batch_size = count("batch_size", batch_size)
    if max_atoms is not None:
        max_atoms = count("max_atoms", max_atoms)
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
        total += len(atoms)
        full = len(batch) + 1 >= limit or (max_atoms is not None and total >= max_atoms)
        # The final frame of a full batch reaches the model before the
        # iterator advances. This also covers single-frame skin reuse.
        batch.append(atoms.copy() if snapshot and not full else atoms)
        if full:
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


def _iter_results(model, frames, *, forces=False, stress=False, batch_size=None, max_atoms=None,
                  apply_constraint=True, snapshot=False, skin=0.):
    options = {"forces": forces, "stress": stress}
    if number("skin", skin, positive=False, minimum=0):
        if batch_size is not None and count("batch_size", batch_size) != 1:
            raise ValueError("positive skin requires batch_size=1 or None")
        batch_size = 1
        options["skin"] = float(skin)
    for group in _batches(model, frames, batch_size, max_atoms, snapshot):
        if stress:
            from ._stress import stress_volume

            if any(not stress_volume(a.cell.array, a.pbc, getattr(model, "is_polar", False)) > 0 for a in group):
                raise ValueError("stress requires a cell of positive volume and full periodicity for polar models")
        result = model.compute(group, **options)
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
        gradients = []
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
        if not (np.isfinite(e).all() and (not stress or np.isfinite(s).all())
                and all(np.isfinite(x).all() for x in gradients)):
            raise ValueError("non-finite model or constraint result")
        yield FrameResults(e, tuple(gradients) if forces else None, s if stress else None, 1)


def _evaluate(model, frames, *, forces=False, stress=False, **options):
    chunks = list(_iter_results(model, frames, forces=forces, stress=stress, **options))
    if not chunks:
        return FrameResults(np.empty(0), () if forces else None, np.empty((0, 3, 3)) if stress else None, 0)
    if len(chunks) == 1:
        return chunks[0]
    energies = np.concatenate([c.energies for c in chunks])
    gradients = tuple(f for c in chunks for f in c.forces) if forces else None
    stresses = np.concatenate([c.stresses for c in chunks]) if stress else None
    return FrameResults(energies, gradients, stresses, len(chunks))


def iter_frame_batches(model, frames, *, forces=False, stress=False, batch_size=None, max_atoms=None,
                       apply_constraint=True, skin=0.):
    """Stream predictions in input order, retaining only the current batch.

    Arguments are those of :func:`evaluate_frames`. Consume each result
    before fetching the next to limit memory. A partially filled batch can
    require one frame of lookahead to check the atom budget. Each batch is
    checked before it is returned. An empty input produces no results.

    Yields
    ------
    FrameResults
        One independent result per model call.
    """
    model = resolve_potential(model, "iter_frame_batches", needs=("compute",))
    if isinstance(frames, Atoms):
        frames = [frames]
    yield from _iter_results(model, frames, forces=forces, stress=stress, batch_size=batch_size, max_atoms=max_atoms,
                             apply_constraint=apply_constraint, snapshot=not isinstance(frames, (list, tuple)),
                             skin=skin)


def evaluate_frames(model, frames, *, forces=False, stress=False, batch_size=None, max_atoms=None,
                    apply_constraint=True, skin=0.):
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
    skin : float
        Positive neighbour-list padding in Angstrom to reuse a CPU or CUDA
        list between successive frames. Selects single-frame calls. Default zero.

    Returns
    -------
    FrameResults
        Predictions for the supplied model. Existing calculators are ignored.
    """
    model = resolve_potential(model, "evaluate_frames", needs=("compute",))
    if isinstance(frames, Atoms):
        frames = [frames]
    return _evaluate(model, frames, forces=forces, stress=stress, batch_size=batch_size, max_atoms=max_atoms,
                     apply_constraint=apply_constraint, snapshot=not isinstance(frames, (list, tuple)), skin=skin)


@dataclass(frozen=True)
class IonicRelaxation:
    """Relax internal positions at each imposed cell or surface shift.

    Parameters
    ----------
    fmax : float
        Maximum free-atom force in eV/Angstrom. Defaults to 0.0001.
    steps : int
        Step limit per structure. Any failed or unconverged sample
        stops the scan before a fit or finite difference is returned.
    optimizer : optional
        A native relaxation optimiser, by default L-BFGS. A fresh
        optimiser history is used for each sample.

    Notes
    -----
    Requires a potential supported by :class:`turbomace.relax.Relaxation`.
    The fixed-cell solver batches independent samples and uses the scan's
    batch limits. Each branch starts at its imposed geometry. Internal
    relaxation always uses the full cell so it can break translation
    symmetry. Cell scans support FixAtoms and FixCartesian.
    """

    fmax: float = 1.e-4
    steps: int = 300
    optimizer: object = None

    def __post_init__(self):
        number("fmax", self.fmax)
        count("steps", self.steps)


def _relax(model, frames, settings, batch_size, max_atoms, *, normal=None, offset=0):
    from ase.constraints import FixAtoms, FixCartesian, FixedLine

    from .relax import LBFGS, NoCell, Relaxation

    if not isinstance(settings, IonicRelaxation):
        raise TypeError("relax must be an IonicRelaxation or None")
    optimizer = settings.optimizer if settings.optimizer is not None else LBFGS()
    driver = Relaxation(model, cell=NoCell(), optimizer=optimizer, max_systems=batch_size, max_atoms=max_atoms)
    samples = list(frames)
    for a in samples:
        if normal is not None:
            free = np.ones(len(a), dtype=bool)
            for c in a.constraints:
                if type(c) is not FixAtoms:
                    raise ValueError("normal relaxation supports only FixAtoms on stationary atoms")
                free[c.index] = False
            if not free.any():
                raise ValueError("normal relaxation needs at least one free atom")
            # The grid generator owns these copies. Preserve in-plane
            # coordinates even when the slab is tilted in Cartesian space.
            a.set_constraint([*a.constraints, FixedLine(np.flatnonzero(free), normal)])
        elif any(type(c) not in (FixAtoms, FixCartesian) for c in a.constraints):
            raise ValueError("relaxed cell scans support only FixAtoms or FixCartesian")
    results = driver.run(samples, fmax=settings.fmax, steps=settings.steps)
    for i, r in enumerate(results, start=offset):
        if r.failed or not r.converged or not np.isfinite(r.energy):
            raise RuntimeError(f"ionic relaxation did not converge at sample {i} after {r.steps} steps")
    return results


@dataclass
class EquationOfState:
    """Fitted equation of state for one cell.

    ``volumes`` and ``energies`` are the input samples. ``v0``, ``e0`` and
    ``bulk_modulus`` use Angstrom³, eV and eV/Angstrom³. ``bulk_derivative``
    is the dimensionless pressure derivative at the minimum. For a
    relaxed-ion scan, ``relaxed`` contains the converged ASE structures
    in sample order, ready for vibrational calculations.
    """

    volumes: np.ndarray
    energies: np.ndarray
    v0: float
    e0: float
    bulk_modulus: float
    bulk_derivative: float
    eos: str
    _coeff: np.ndarray = field(repr=False)
    _centre: float = field(repr=False)
    _scale: float = field(repr=False)
    _power: float = field(repr=False)
    relaxed: tuple[Atoms, ...] | None = field(default=None, repr=False)

    def _coordinate(self, volume):
        v = np.asarray(volume, dtype=float)
        if not (np.isfinite(v).all() and (v > 0).all()):
            raise ValueError("volume must be positive and finite")
        x = v ** (-self._power)
        return v, x, (x - self._centre) / self._scale

    def energy(self, volume):
        """Return the fitted energy in eV at one or many volumes in Angstrom³."""
        _, _, z = self._coordinate(volume)
        a, b, c, d = self._coeff
        return ((d * z + c) * z + b) * z + a

    def pressure(self, volume):
        """Return minus the fitted energy derivative in eV/Angstrom³ at volumes in Angstrom³."""
        v, x, z = self._coordinate(volume)
        _, b, c, d = self._coeff
        return self._power * x * ((3 * d * z + 2 * c) * z + b) / (self._scale * v)

    def modulus(self, volume):
        """Return the fitted isothermal bulk modulus in eV/Angstrom³ at volumes in Angstrom³."""
        v, x, z = self._coordinate(volume)
        _, b, c, d = self._coeff
        slope = (3 * d * z + 2 * c) * z + b
        factor = self._power * x / self._scale
        return factor * ((self._power + 1) * slope + factor * (6 * d * z + 2 * c)) / v

    def volume_at_pressure(self, pressure_gpa):
        """Return stable volumes in Angstrom³ at one or more external pressures in GPa.

        Positive pressure compresses the cell. The equilibrium must lie in
        the sampled interval. When two stable roots exist, select the one
        with lower energy plus pressure times volume.
        """
        from .units import GPa

        p = np.asarray(pressure_gpa, dtype=float)
        if not p.size or not np.isfinite(p).all():
            raise ValueError("pressure_gpa must contain finite pressures")
        _, _, v, _ = _pressure_minimum(self._coeff, self._centre, self._scale, self._power, p * GPa)
        return float(v) if v.ndim == 0 else v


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
    v, e = np.array(volumes, dtype=float), np.array(energies, dtype=float)
    if v.shape != e.shape:
        raise ValueError("need one energy per volume")
    coeff, centre, scale, power = _volume_fit(v, e, eos)
    z, u, v0, bulk, curvature = _volume_minimum(coeff, centre, scale, power)
    e0 = np.polynomial.polynomial.polyval(z, coeff)
    derivative = 2 + 3 * power + power * u * 6 * coeff[3] / (scale * curvature)
    return EquationOfState(v, e, float(v0), float(e0), float(bulk), float(derivative), eos,
                           coeff, centre, scale, power)


def _volume_fit(v, values, eos):
    """One scaled volume design matrix, shared by all trailing columns."""
    if eos not in ("sj", "birchmurnaghan"):
        raise ValueError("eos must be 'sj' or 'birchmurnaghan'")
    if (v.ndim != 1 or not np.isfinite(v).all() or not np.isfinite(values).all()
            or not (v > 0).all() or np.unique(v).size < 4):
        raise ValueError("need finite paired energies and at least four distinct positive volumes")
    power = (1 if eos == "sj" else 2) / 3
    x = v ** -power
    centre, scale = (x.max() + x.min()) * .5, np.ptp(x) * .5
    if not scale > 0:
        raise ValueError("rank-deficient volume scan")
    # Subtract a separate reference for each property to avoid fitting
    # a small variation on top of a large static energy.
    y = values.reshape(len(v), -1)
    ref = y.min(axis=0)
    coeff, diagnostic = np.polynomial.polynomial.polyfit((x - centre) / scale, y - ref, 3, full=True)
    if diagnostic[1] != 4:
        raise ValueError("rank-deficient volume scan")
    coeff[0] += ref
    return coeff.reshape((4, *values.shape[1:])), centre, scale, power


def _volume_minimum(coeff, centre, scale, power):
    """Stable stationary point of each column in the scaled coordinate."""
    c, b, a = coeff[1], 2 * coeff[2], 3 * coeff[3]
    disc = b * b - 4 * a * c
    # Solve for the root with positive curvature. Rationalising when b
    # is positive also handles a vanishing cubic coefficient.
    with np.errstate(divide="ignore", invalid="ignore"):
        curvature = np.sqrt(disc)
        z = np.where(b >= 0, -2 * c / (b + curvature), (curvature - b) / (2 * a))
    valid = (disc > 0) & (np.abs(z) <= 1 + _endpoint_tol(centre, scale))
    z = np.clip(z, -1., 1.)
    if not np.all(valid):
        first = int(np.flatnonzero(~valid)[0])
        raise ValueError(f"no stable minimum within the volume scan at flat index {first}, "
                         "widen or recenter the range")
    u = centre + z * scale
    volume = u ** (-1 / power)
    bulk = curvature * (power * u / scale) ** 2 / volume
    return z, u, volume, bulk, curvature


def _endpoint_tol(centre, scale):
    """Allow roundoff in the scaled coordinate at the measured endpoints."""
    return min(1.e-8, 8 * np.finfo(float).eps * (1 + centre / scale))


def _pressure_minimum(coeff, centre, scale, power, pressure):
    """Minimise a transformed cubic plus the exact PV term, in pressure units of eV/Angstrom³."""
    if not np.any(pressure):
        result = _volume_minimum(coeff, centre, scale, power)
        return np.broadcast_arrays(*result[:4], pressure)[:4]
    a, b, c, p = np.broadcast_arrays(3 * coeff[3], 2 * coeff[2], coeff[1], pressure)
    # z = (u - centre)/scale, u = V^(-power). The fitted internal
    # pressure is power/scale * u^(1+1/power) * (a z² + b z + c).
    k = 1 + 1 / power

    def curve(z):
        u = centre + scale * z
        factor = power * u**k / scale
        slope = (a * z + b) * z + c
        return factor * slope, factor * (2 * a * z + b + k * scale / u * slope)

    # The sign of dP/dz is a quadratic. Split at its real roots so
    # each rising interval brackets at most one stable equilibrium.
    A = (2 + k) * scale * a
    B = 2 * centre * a + (1 + k) * scale * b
    C = centre * b + k * scale * c
    with np.errstate(divide="ignore", invalid="ignore"):
        q = -.5 * (B + np.copysign(np.sqrt(B**2 - 4 * A * C), B))
        r, s = q / A, C / q
    r, s = (np.where(np.isfinite(x), np.clip(x, -1, 1), 1.) for x in (r, s))
    cuts = (-np.ones_like(p), np.minimum(r, s), np.maximum(r, s), np.ones_like(p))
    best = np.full_like(p, np.inf)
    optimum = np.zeros_like(p)
    for lo, hi in pairwise(cuts):
        if not np.any(lo < hi):
            continue
        lower, dl = curve(lo)
        upper, dh = curve(hi)
        # Computing the inverse power of a measured volume and scaling it
        # to ±1 can lose several ulps. Admit that much error at the outer
        # endpoints only, never extend an internal stability interval.
        tol = _endpoint_tol(centre, scale)
        lower_pad = np.where(lo == -1, tol * np.abs(dl) + 8 * np.spacing(abs(lower)), 0.)
        upper_pad = np.where(hi == 1, tol * np.abs(dh) + 8 * np.spacing(abs(upper)), 0.)
        active = (lower - lower_pad <= p) & (p <= upper + upper_pad) & (lower < upper)
        if not active.any():
            continue
        # Safeguarded Newton, with bisection if the step leaves the
        # stable branch. Keep all temperatures and pressures in one pass.
        target = np.clip(p, lower, upper)
        z = np.where(target == lower, lo, np.where(target == upper, hi, (lo + hi) * .5))
        for _ in range(64):
            value, derivative = curve(z)
            lo = np.where(value < target, z, lo)
            hi = np.where(value > target, z, hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                trial = z - (value - target) / derivative
            nxt = np.where((lo <= trial) & (trial <= hi), trial, .5 * (lo + hi))
            done = (~active) | (value == target) | (np.abs(nxt - z) < 8 * np.finfo(float).eps)
            z = np.where(done, z, nxt)
            if done.all():
                break
        u = centre + scale * z
        g = ((a / 3 * z + b / 2) * z + c) * z + p * u ** (-1 / power)
        update = active & (curve(z)[1] > 0) & (g < best)
        optimum = np.where(update, z, optimum)
        best = np.where(update, g, best)
    if not np.isfinite(best).all():
        first = int(np.flatnonzero(~np.isfinite(best))[0])
        raise ValueError(f"no stable minimum within the volume scan at flat index {first}, "
                         "widen or recenter the range")
    u = centre + scale * optimum
    bulk = power * u / scale * curve(optimum)[1]
    return optimum, u, u ** (-1 / power), bulk


def _check_scan_cell(atoms):
    if not isinstance(atoms, Atoms) or not len(atoms) or atoms.cell.rank != 3:
        raise ValueError("need a nonempty structure with a full cell")
    cell = atoms.cell.array
    if not np.isfinite(cell).all() or not abs(np.linalg.det(cell)) > 0:
        raise ValueError("cell must have positive volume")
    if any(hasattr(c, "adjust_cell") for c in atoms.constraints):
        raise ValueError("cell-changing constraints are incompatible with an imposed deformation")


def _deformed(atoms, cell):
    a = atoms.copy()
    a.set_cell(cell, scale_atoms=True)
    return a


def _scan_basis(model, atoms, reduce_repeats, *, surface=False, moving=None):
    """Verify once. Probes deform the lattice or translate equivalent copies together."""
    from ase.constraints import FixAtoms

    from ._crystal import _local_program, _motif
    from .model import TurboMACE

    if (not reduce_repeats or len(atoms) < 8 or not (atoms.pbc.any() if surface else atoms.pbc.all())
            or type(model) is not TurboMACE or model.device != "cpu" or model.precision != "fp64"
            or not _local_program(model)):
        return atoms, 1
    for c in atoms.constraints:
        if not surface or type(c) is not FixAtoms or (moving is not None and moving[c.index].any()):
            return atoms, 1
    matched = _motif(atoms, None, scan=True)
    if matched is None:
        return atoms, 1
    _, size, reference = matched
    if moving is not None and not np.all(moving.reshape(-1, size) == moving[:size]):
        return atoms, 1
    basis = atoms[:size]
    basis.set_cell(reference[4], scale_atoms=False)
    return basis, len(atoms) // size


def equation_of_state(model, atoms, *, npoints=11, eps=0.04, eos="sj", batch_size=None, max_atoms=None,
                      reduce_repeats=True, relax=None):
    """Scan a fixed composition at imposed volumes and fit its equation of state.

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
    reduce_repeats : bool
        For supported local FP64 CPU models, evaluate an exactly verified
        periodic repeat on its basis. Volumes and energies always describe
        the full input cell. False forces full-cell evaluation.
    relax : IonicRelaxation or None
        At each volume keep fractional positions fixed (default) or relax
        the internal coordinates with the cell held fixed. Reuse each
        converged energy directly for the fit.

    Returns
    -------
    EquationOfState
        Measured samples, equilibrium values and fit.
    """
    npoints = count("npoints", npoints)
    if npoints < 4:
        raise ValueError("npoints must be at least four")
    eps = number("eps", eps, maximum=1, open_max=True)
    if eos not in ("sj", "birchmurnaghan"):
        raise ValueError("eos must be 'sj' or 'birchmurnaghan'")
    _check_scan_cell(atoms)
    model = resolve_potential(model, "equation_of_state", needs=("compute",))
    atoms, copies = _scan_basis(model, atoms, reduce_repeats and relax is None)
    cell = atoms.cell.array
    volumes = []

    def frames():
        for factor in np.linspace(1 - eps, 1 + eps, npoints):
            a = _deformed(atoms, cell * factor ** (1 / 3))
            volumes.append(copies * a.get_volume())
            yield a

    if relax is not None:
        results = _relax(model, frames(), relax, batch_size, max_atoms)
        fit = fit_eos(volumes, [r.energy for r in results], eos=eos)
        fit.relaxed = tuple(r.atoms for r in results)
        return fit
    samples = _evaluate(model, frames(), batch_size=batch_size, max_atoms=max_atoms)
    return fit_eos(volumes, copies * samples.energies, eos=eos)


@lru_cache(maxsize=1)
def _signed_axes():
    signs = np.asarray(list(product((1., -1.), repeat=3)))
    axes = np.eye(3)[list(permutations(range(3)))]
    return (axes[:, None] * signs[None, :, :, None]).reshape(-1, 3, 3)


def _strain_rotations(model, atoms, symprec):
    from ._displacement_symmetry import _atom_classes, crystal_operations

    if len(atoms) > 24:
        ops = crystal_operations(atoms, model=model, symprec=symprec)
        return None if ops is None else np.unique(ops.rotations, axis=0)
    # A signed permutation takes Cartesian probes to Cartesian probes.
    # Test just the subgroup fixing one site (chosen as the origin).
    # Checking all 48 at once is cheaper than a full space-group search
    # for the small bases that dominate strain scans.
    classes = _atom_classes(atoms, model)
    if classes is None:
        return None
    q = _signed_axes()
    cell = atoms.cell.array
    inverse = np.linalg.inv(cell)
    rotated = cell @ q.transpose(0, 2, 1)
    integer = np.rint(rotated @ inverse)
    residual = rotated - integer @ cell
    lattice = ((np.abs(np.linalg.det(integer)).round() == 1)
               & (np.linalg.norm(residual, axis=2).max(axis=1) <= min(symprec, 1.e-10)))
    q = q[lattice]
    if len(atoms) == 1 or not len(q):
        return q
    x = atoms.positions - atoms.positions[0]
    delta = (x @ q.transpose(0, 2, 1))[:, :, None, :] - x
    delta -= np.rint(delta @ inverse) @ cell
    match = (np.einsum("...i,...i->...", delta, delta) <= symprec**2) & (classes[:, None] == classes)
    return q[(match.sum(axis=1) == 1).all(axis=1) & (match.sum(axis=2) == 1).all(axis=1)]


def _strain_orbits(model, atoms, probes, symprec):
    """Map each signed deformation to one representative and a stress rotation."""
    if atoms.constraints or not atoms.pbc.all():
        return None
    rotations = _strain_rotations(model, atoms, symprec)
    if rotations is None or len(rotations) <= 1:
        return None
    # A symmetry x -> Q x + t carries a row-cell deformation D to
    # Q D Q.T. Only use rotations actually carrying one requested probe
    # onto another. No interpolation between linearised strains.
    reps = []
    source = np.full(len(probes), -1)
    transfer = np.broadcast_to(np.eye(3), probes.shape).copy()
    for i, probe in enumerate(probes):
        if source[i] >= 0:
            continue
        source[i] = len(reps)
        reps.append(i)
        images = rotations @ probe @ rotations.transpose(0, 2, 1)
        error = np.max(np.abs(images[:, None] - probes), axis=(-2, -1))
        targets = np.flatnonzero((error.min(axis=0) < 1.e-10) & (source < 0))
        source[targets] = source[i]
        transfer[targets] = rotations[error[:, targets].argmin(axis=0)]
    return (reps, source, transfer) if len(reps) < len(probes) else None


def elastic_tensor(model, atoms, *, h=0.001, symmetric=False, batch_size=None, max_atoms=None, skin=0.,
                   reduce_repeats=True, symmetry=False, symprec=1.e-8, relax=None):
    """Differentiate the Cauchy stress with clamped or relaxed internal positions.

    Parameters
    ----------
    model : TurboMACE, path-like or potential
        As in :func:`evaluate_frames`.
    atoms : ase.Atoms
        Nonempty reference cell. For relaxed-ion response, start at a
        structure with equilibrated internal coordinates.
    h : float
        Positive strain amplitude below one.
    symmetric : bool
        False gives ASE's 18 ordered deformations. True uses 12 probes,
        splitting each engineering shear between its two off-diagonal
        entries. This removes rotations and can change the result under prestress.
    batch_size, max_atoms : int or None
        Per-call limits as in :func:`evaluate_frames`.
    skin : float
        As in :func:`evaluate_frames`. Positive padding trades batching for
        reuse across deformations.
    reduce_repeats : bool
        Use the same verified basis as :func:`equation_of_state`. Stress
        and its strain derivative are intensive.
    symmetry : bool
        For periodic, unconstrained crystals, rotate stresses between
        equivalent signed probes. Requires a potential with covariant
        stress under rotations, reflections and translations. Default false.
    symprec : float
        Distance tolerance in Angstrom for the crystal symmetry search.
    relax : IonicRelaxation or None
        At each strain keep fractional positions fixed (default) or relax
        the ions before evaluating stress. With relaxation every signed
        probe is solved independently, even when symmetry is requested.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3, 3, 3), in eV/Angstrom³. Entry [i,j,k,l] differentiates
        stress [k,l] with respect to entry [i,j] of the right multiplier of
        the row cell. No major symmetry is imposed.
    """
    h = number("h", h, maximum=1, open_max=True)
    symprec = number("symprec", symprec)
    _check_scan_cell(atoms)
    model = resolve_potential(model, "elastic_tensor", needs=("compute",))
    atoms, _ = _scan_basis(model, atoms, reduce_repeats and relax is None)
    cell = atoms.cell.array
    pairs = [(i, j) for i, j in np.ndindex(3, 3) if not symmetric or i <= j]
    positive = np.eye(9).reshape(9, 3, 3)[[3 * i + j for i, j in pairs]]
    if symmetric:
        positive = (positive + positive.transpose(0, 2, 1)) * .5
    probes = np.stack((positive, -positive), axis=1).reshape(-1, 3, 3)
    plan = _strain_orbits(model, atoms, probes, symprec) if symmetry and relax is None else None
    chosen = probes if plan is None else probes[plan[0]]
    frames = (_deformed(atoms, c) for c in cell @ (np.eye(3) + h * chosen))
    if relax is not None:
        results = _relax(model, frames, relax, batch_size, max_atoms)
        frames = [r.atoms for r in results]
    stress = _evaluate(model, frames, stress=True, batch_size=batch_size, max_atoms=max_atoms, skin=skin).stresses
    if plan is not None:
        _, source, q = plan
        stress = q @ stress[source] @ q.transpose(0, 2, 1)
    out = np.empty((3, 3, 3, 3))
    for (i, j), derivative in zip(pairs, (stress[::2] - stress[1::2]) / (2 * h), strict=True):
        out[i, j] = derivative
        if symmetric:
            out[j, i] = derivative
    return out


def _plane(atoms, axes):
    if (len(axes) != 2 or any(isinstance(k, bool) or not isinstance(k, numbers.Integral)
                              or k not in (0, 1, 2) for k in axes) or axes[0] == axes[1]):
        raise ValueError("axes must select two different cell rows in 0, 1, 2")
    plane = atoms.cell.array[list(axes)]
    normal = np.cross(*plane)
    area = np.linalg.norm(normal)
    if not np.isfinite(area) or area <= 0:
        raise ValueError("the selected cell rows must span a finite, positive surface area")
    return plane, normal / area, area, 3 - sum(axes)


@dataclass
class SurfaceEnergies:
    """Slab energies and bulk references in eV, single-face areas in Angstrom²
    and excess energies per exposed area in eV/Angstrom².
    """

    energies: np.ndarray
    references: np.ndarray
    areas: np.ndarray
    excess: np.ndarray
    relaxed: tuple[Atoms, ...] | None = field(default=None, repr=False)


def surface_energies(model, slabs, *, bulk=None, chemical_potentials=None, faces=2, axes=(0, 1),
                     batch_size=None, max_atoms=None, reduce_repeats=True, relax=None):
    """Measure surface energies of a slab series, sharing a single reference.

    Parameters
    ----------
    model : TurboMACE, path-like or potential
        As in :func:`evaluate_frames`.
    slabs : ase.Atoms or iterable of ase.Atoms
        One or more slabs with the same choice of in-plane axes.
    bulk : ase.Atoms, optional
        One bulk reference. Every slab must match its stoichiometry.
    reduce_repeats : bool
        Evaluate exact periodic repeats of each input on its verified
        basis on supported local FP64 CPU models. Areas and energies
        always refer to the original cells.
    chemical_potentials : mapping, optional
        Element symbols to energies in eV per atom, instead of a bulk structure.
    relax : IonicRelaxation or None
        Relax each slab and any bulk reference at its own fixed cell before
        comparison. The default keeps all atoms at their input positions.
    faces : int
        Number of exposed surfaces per cell. Two gives the mean for a pair
        of inequivalent faces.
    axes : pair of int
        In-plane cell row indices. The cross product sets the area.
    batch_size, max_atoms : int or None
        Per-call limits as in :func:`evaluate_frames`.

    Returns
    -------
    SurfaceEnergies
        One entry per slab, in input order. With relaxation, ``relaxed``
        contains the final slabs, excluding any bulk reference.
    """
    faces = count("faces", faces)
    if (bulk is None) == (chemical_potentials is None):
        raise ValueError("supply exactly one of bulk and chemical_potentials")
    slabs = [slabs] if isinstance(slabs, Atoms) else [a.copy() for a in slabs]
    if not slabs or not all(len(s) for s in slabs):
        raise ValueError("need at least one nonempty slab")
    areas = np.array([_plane(s, axes)[2] for s in slabs])

    def totals(cells):
        potential = resolve_potential(model, "surface_energies", needs=("compute",))
        if relax is not None:
            results = _relax(potential, cells, relax, batch_size, max_atoms)
            return np.array([r.energy for r in results]), tuple(r.atoms for r in results[-len(slabs):])
        samples, counts = zip(*(_scan_basis(potential, a, reduce_repeats, surface=True) for a in cells))
        return _evaluate(potential, samples, batch_size=batch_size, max_atoms=max_atoms).energies * counts, None

    if bulk is not None:
        if not isinstance(bulk, Atoms) or not len(bulk):
            raise ValueError("bulk must be a nonempty structure")
        counts = np.bincount(bulk.numbers, minlength=119)
        for s in slabs:
            if not np.array_equal(np.bincount(s.numbers, minlength=119) * len(bulk), counts * len(s)):
                raise ValueError("slab stoichiometry differs from bulk, supply chemical_potentials")
        samples, relaxed = totals([bulk, *slabs])
        energies = samples[1:]
        refs = np.array([len(s) / len(bulk) for s in slabs]) * samples[0]
    else:
        from math import fsum

        try:
            refs = np.array([fsum(chemical_potentials[z] for z in s.get_chemical_symbols()) for s in slabs])
        except KeyError as exc:
            raise ValueError(f"missing chemical potential for {exc.args[0]}") from None
        if not np.isfinite(refs).all():
            raise ValueError("chemical potentials must be finite")
        energies, relaxed = totals(slabs)
    return SurfaceEnergies(energies, refs, areas, (energies - refs) / (areas * faces), relaxed)


@dataclass
class EnergyGrid:
    """Total ``energies`` (eV), reference-subtracted ``values`` and Cartesian ``shifts`` (Angstrom).

    The first two dimensions are the grid axes. ``reference`` is the reference
    energy in eV. ``values`` are in eV for adsorption, eV/Angstrom² for faults.
    ``evaluations`` counts independent grid points, excluding internal
    relaxation steps. With normal relaxation ``relaxation_steps`` holds
    the step count per site and ``relaxed_minimum`` the converged structure
    at the first lowest-energy site, including the normal constraints.
    """

    energies: np.ndarray
    values: np.ndarray
    shifts: np.ndarray
    reference: float
    evaluations: int
    relaxed_minimum: Atoms | None = field(default=None, repr=False)
    relaxation_steps: np.ndarray | None = field(default=None, repr=False)

    @property
    def minimum(self):
        """Index pair of the first lowest-energy sample in row-major order."""
        return np.unravel_index(self.values.argmin(), self.values.shape)


def _rigid_grid(model, atoms, moving, shape, axes, vectors, batch_size, max_atoms, reference, faults,
                symmetry, symprec, reduce_repeats, relax_normal):
    if not isinstance(atoms, Atoms) or not len(atoms):
        raise ValueError("need a nonempty structure")
    ids = np.atleast_1d(np.asarray(moving))
    if ids.dtype == bool and ids.shape == (len(atoms),):
        ids = np.flatnonzero(ids)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < len(ids) < len(atoms)
            or (ids >= len(atoms)).any() or (ids < -len(atoms)).any()):
        raise ValueError("moving must select a nonempty proper subset of atom indices")
    ids = ids.astype(np.intp) % len(atoms)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("moving contains duplicate indices")
    shape = tuple(count("grid size", n) for n in shape)
    if len(shape) != 2:
        raise ValueError("shape must contain two grid sizes")
    plane, normal, area, other = _plane(atoms, axes)
    if vectors is not None:
        plane = np.asarray(vectors, dtype=float)
        if (plane.shape != (2, 3) or not np.isfinite(plane).all()
                or np.linalg.matrix_rank(plane) != 2 or np.max(abs(plane @ normal)) > 1.e-10):
            raise ValueError("vectors must be two independent in-plane Cartesian vectors")
    scale = 1.
    if faults is not None:
        multiplicity = (2 if atoms.pbc[other] else 1) if faults == "auto" else count("faults", faults)
        scale = area * multiplicity
    if reference is not None:
        reference = number("reference", reference, positive=False)
    x = np.arange(shape[0]) / shape[0]
    y = np.arange(shape[1]) / shape[1]
    shifts = x[:, None, None] * plane[0] + y[None, :, None] * plane[1]
    symprec = number("symprec", symprec)
    model = resolve_potential(model, "rigid scan", needs=("compute",))
    mask = np.zeros(len(atoms), dtype=bool)
    mask[ids] = True
    if relax_normal is not None:
        from ase.constraints import FixAtoms

        if any(type(c) is not FixAtoms or mask[c.index].any() for c in atoms.constraints):
            raise ValueError("normal relaxation supports only FixAtoms on stationary atoms")
    atoms, copies = _scan_basis(model, atoms, reduce_repeats and relax_normal is None, surface=True, moving=mask)
    if copies > 1:
        ids = np.flatnonzero(mask[:len(atoms)])
    selected = shifts.reshape(-1, 3)
    plan = None
    if symmetry and relax_normal is None:
        from ._grid_symmetry import representatives

        plan = representatives(model, atoms, ids, shape, axes, plane, normal, symprec)
        if plan is not None:
            selected = selected[plan[0]]

    def frames():
        for shift in selected:
            a = atoms.copy()
            if a.constraints:
                target = atoms.positions.copy()
                target[ids] += shift
                a.set_positions(target.copy())
                if not np.allclose(a.positions, target, atol=1.e-12, rtol=0):
                    raise ValueError("a constraint changes the requested rigid displacement")
            else:
                a.positions[ids] += shift
            yield a

    minimum = steps = None
    if relax_normal is None:
        samples = _evaluate(model, frames(), batch_size=batch_size, max_atoms=max_atoms)
        energies = copies * (samples.energies if plan is None else samples.energies[plan[1]]).reshape(shape)
    else:
        # Keep only the best structure. A dense grid should need space
        # for one batch of relaxed geometries, plus its scalar outputs.
        energies = np.empty(shape)
        steps = np.empty(shape, dtype=int)
        best = np.inf
        offset = 0
        cap = 32 if batch_size is None else batch_size
        budget = 4096 if max_atoms is None and batch_size is None else max_atoms
        for group in _batches(model, frames(), cap, budget, False):
            results = _relax(model, group, relax_normal, batch_size, max_atoms, normal=normal, offset=offset)
            for r in results:
                energies.flat[offset], steps.flat[offset] = r.energy, r.steps
                if r.energy < best:
                    best, minimum = r.energy, r.atoms
                offset += 1
    if reference is None:
        reference = float(energies[0, 0])
    return EnergyGrid(energies, (energies - reference) / scale, shifts, reference, len(selected), minimum, steps)


def adsorption_grid(model, atoms, moving, *, shape=(8, 8), vectors=None, axes=(0, 1),
                    reference=None, batch_size=None, max_atoms=None, symmetry=False, symprec=1.e-8,
                    reduce_repeats=True, relax_normal=None):
    """Translate an adsorbate over a surface at fixed or relaxed height.

    Parameters
    ----------
    model : TurboMACE, path-like or potential
        As in :func:`evaluate_frames`.
    atoms : ase.Atoms
        Host and adsorbate together at the starting site.
    moving : int or sequence
        Adsorbate indices (negative indices allowed) or a boolean atom mask.
    shape : pair of int
        Sample counts along each translation vector, excluding the far edge.
        One sample along an axis gives a line scan.
    vectors : array-like, optional
        Two in-plane Cartesian translations in Angstrom, by default the two cell rows.
    axes : pair of int
        Indices of the in-plane cell rows.
    reference : float, optional
        Combined clean host and isolated adsorbate energy in eV. If omitted
        the grid is relative to the first site, with no binding-energy claim.
    reduce_repeats : bool
        Use a verified basis as in :func:`surface_energies` when the
        moving selection repeats exactly. Displacements and energies
        still refer to the full input cell.
    relax_normal : IonicRelaxation or None
        Relax all unfixed atoms along the surface normal at each site.
        Only FixAtoms on stationary sites is supported. This disables
        symmetry and repeat shortcuts. Defaults to a rigid translation.
    batch_size, max_atoms : int or None
        Per-call limits as in :func:`evaluate_frames`.
    symmetry : bool
        Share energies across verified in-plane symmetries and translations
        of either block. Requires a potential invariant to those operations.
        Default false.
    symprec : float
        Site matching tolerance in Angstrom.

    Returns
    -------
    EnergyGrid
        Absolute and relative energies in eV.
    """
    return _rigid_grid(model, atoms, moving, shape, axes, vectors, batch_size, max_atoms, reference, None,
                       symmetry, symprec, reduce_repeats, relax_normal)


def stacking_fault_grid(model, atoms, moving, *, shape=(8, 8), vectors=None, axes=(0, 1),
                        faults="auto", batch_size=None, max_atoms=None, symmetry=False, symprec=1.e-8,
                        reduce_repeats=True, relax_normal=None):
    """Measure stacking-fault energy per fault area at fixed in-plane displacements.

    Parameters
    ----------
    model : TurboMACE, path-like or potential
        As in :func:`evaluate_frames`.
    atoms : ase.Atoms
        Unshifted cell. Its energy is evaluated once at the grid origin.
    moving : sequence
        Upper block of atoms as indices or a boolean mask.
    shape, vectors, axes : optional
        Grid sample counts, translation vectors and in-plane cell rows, as
        in :func:`adsorption_grid`. The full cell area sets the normalisation.
    faults : int or "auto"
        Faults created per cell. Auto assumes two with periodicity along the
        remaining cell axis, one otherwise. Specify one for a vacuum gap.
    batch_size, max_atoms : int or None
        Per-call limits as in :func:`evaluate_frames`.
    symmetry, symprec, reduce_repeats : optional
        As in :func:`adsorption_grid`. A translated block can have a
        shorter period than the full cell.
    relax_normal : IonicRelaxation or None
        As in :func:`adsorption_grid`. The zero-shift reference is relaxed
        under the same normal constraints as every other sample.

    Returns
    -------
    EnergyGrid
        Total energies in eV and excess per fault area in eV/Angstrom².
    """
    if faults is None:
        raise ValueError("faults must be a positive integer or 'auto'")
    return _rigid_grid(model, atoms, moving, shape, axes, vectors, batch_size, max_atoms, None, faults,
                       symmetry, symprec, reduce_repeats, relax_normal)
