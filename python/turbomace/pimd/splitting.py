"""Ground-state tunnelling splitting of two symmetry-equivalent wells from a fixed-ended instanton (#143)."""

from dataclasses import dataclass

import numpy as np

from .. import units
from .._validation import count, positive
from ..model import resolve_potential
from .instanton import _check_model_inputs, _evaluate, _translations, bead_hessians
from .rigid_partition import check_external, external_modes
from .state import resolve_masses


@dataclass
class InstantonSplitting:
    """Splitting in eV, log(splitting / eV), action in units of hbar and the optimized path including both ends.

    `tangent_eigenvalue` is the discarded imaginary-time shift mode's squared frequency in internal units.
    Check convergence with increasing imaginary time (lower temperature parameter) and number of beads.
    """

    splitting: float
    log_splitting: float
    action: float
    path: np.ndarray
    tangent_eigenvalue: float
    iterations: int


def _align(points, target, m):
    """Closest proper rotation and translation of a labelled molecule in the mass metric."""
    body = points - np.average(points, axis=0, weights=m)
    com = np.average(target, axis=0, weights=m)
    u, _, vt = np.linalg.svd(body.T @ (m[:, None] * (target - com)))
    u[:, -1] *= np.linalg.det(u @ vt)
    return body @ (u @ vt) + com


def _angular_basis(weighted):
    """Infinitesimal rotations of COM-centred mass-weighted coordinates, excluding a linear rotor's null axis."""
    generators = np.stack([np.cross(axis, weighted).ravel() for axis in np.eye(3)], axis=1)
    _, moments, axes = np.linalg.svd(generators, full_matrices=False)
    active = moments > 1e-8 * max(moments[0], 1e-12)
    return generators @ axes[active].T, axes[active].T, moments[active]


def _rotation_log_ratio(x, m, spring, eig, last_modes):
    """Angular Gaussian integrals of the J=0 propagators (Lawrence et al., JCP 159, 014111, Eq. 10).

    The crossing and reference paths have a fixed left end and an integrated right orientation.
    Eliminate the interior bead fluctuations with the Schur complement. For a constant reference
    path the angular stiffness is the inertia tensor times the stiffness of the springs in series.
    Normalize by the geometric mean of the two local well kernels.
    """
    body = (x - np.average(x, axis=1, weights=m)[:, None]) * np.sqrt(m)[None, :, None]
    gen, axes, right_moments = _angular_basis(body[-1])
    _, _, left_moments = _angular_basis(body[0])
    if len(left_moments) != len(right_moments):
        raise ValueError("the two wells have different rotational ranks")
    if len(left_moments) == 2:
        axis = body[0, np.argmax(np.linalg.norm(body[0], axis=1))]
        axis = axis / np.linalg.norm(axis)
        if np.linalg.norm(np.cross(body, axis)) > 1e-6 * np.linalg.norm(body):
            raise ValueError("a bent path between linear wells has an extra axial zero mode")
    cross = body[-1].T @ body[-2]
    angular = spring * axes.T @ (np.trace(cross)*np.eye(3) - 0.5*(cross + cross.T)) @ axes
    mixed = -spring * last_modes.T @ gen
    stiffness = angular - mixed.T @ (mixed / eig[:, None])
    curvatures = np.linalg.eigvalsh(stiffness)
    if np.any(curvatures <= 0):
        raise ValueError("unresolved endpoint orientation; check the initial path and imaginary time")
    ref = len(curvatures) * np.log(spring / (len(x)-1)) + np.log(left_moments * right_moments).sum()
    return 0.5 * (ref - np.log(curvatures).sum())


def instanton_splitting(left, right, model, beads, temperature, *, masses=None, initial_path=None, rigid_rotor=False,
                        step=1e-3, tol=1e-7, max_iter=500, max_atoms=None):
    """Return the two-well ground-state splitting from an open imaginary-time path.

    Linear interpolation initializes the path, or `initial_path` supplies a previous path or band including
    its endpoints, resampled to `beads`. Positions must be continuous through a periodic cell, with the
    same atom labelling at both ends. The finite imaginary time is hbar/(kB T); take its long-time limit while
    converging the bead spacing. Each bead contributes a dense Cartesian Hessian from force differences of
    size `step` (Å). The projected fluctuation determinant removes the kink's time-shift mode.

    The endpoint structures must be stationary, equally deep wells with the same harmonic spectrum,
    resolved masses and model inputs.
    For an isolated, freely rotating molecule, set `rigid_rotor=True` to integrate the right endpoint
    orientation in the ground rotational state (J=0). The returned path is aligned to the left well. This
    returns the splitting for a single path between two equivalent minima. For multiple equivalent paths
    or larger networks, combine the off-diagonal tunnelling matrix elements with their multiplicities.
    """
    from scipy.fft import dst
    from scipy.optimize import minimize

    nbeads = count("beads", beads)
    if nbeads < 5:
        raise ValueError("a splitting needs at least five beads including the endpoints")
    temperature, step, tol = positive("temperature", temperature), positive("step", step), positive("tol", tol)
    max_iter = count("max_iter", max_iter)
    if left.constraints or right.constraints:
        raise ValueError("instanton splittings need unconstrained Cartesian wells")
    if rigid_rotor and (left.pbc.any() or right.pbc.any()):
        raise ValueError("a freely rotating molecular splitting requires isolated wells")
    if rigid_rotor and any(np.any(at.info.get("external_field", 0.0)) for at in (left, right)):
        raise ValueError("a freely rotating molecular splitting requires zero external field")
    m = resolve_masses(left, masses)
    if not (np.array_equal(left.numbers, right.numbers) and np.array_equal(left.pbc, right.pbc)
            and np.array_equal(left.cell.array, right.cell.array) and np.array_equal(m, resolve_masses(right, masses))):
        raise ValueError("the wells must have the same atoms, masses, cell and periodicity")
    tm = resolve_potential(model, "instanton_splitting", needs=(("compute_torch", "engine"),))
    _check_model_inputs(tm, left, right, "the two wells")
    sqrt_m = np.repeat(np.sqrt(m), 3)
    wells = np.stack((left.positions, right.positions))
    if not np.isfinite(wells).all() or np.allclose(*wells):
        raise ValueError("the wells must have finite, distinct positions")
    H, E, F = bead_hessians(tm, left, wells, step=step, masses=m, max_atoms=max_atoms)
    if abs(E[0] - E[1]) > 1e-6 or np.abs(F).max() > max(1e-6, 10 * tol):
        raise ValueError("the endpoints must be stationary wells with the same energy")
    dyn = H / np.outer(sqrt_m, sqrt_m)
    w2, modes = np.linalg.eigh(dyn[0])
    w2_right = np.linalg.eigvalsh(dyn[1])
    scale = max(np.abs(w2).max(), np.abs(w2_right).max())
    zero_tol = 1e-6 * scale
    if not np.allclose(w2, w2_right, atol=zero_tol, rtol=1e-4) or w2[0] < -zero_tol:
        raise ValueError("degenerate minima must have matching stable harmonic spectra")
    free = _translations(H[0], sqrt_m**2, 1, 1e-6)
    zero = np.abs(w2) <= zero_tol
    if rigid_rotor:
        for positions, hess, force in zip(wells, H, F):
            rigid, _ = external_modes(positions[None], m, [np.arange(len(m))], 1.)
            check_external(hess, sqrt_m**2, rigid, force, "each freely rotating well")
            if rigid.shape[1] != zero.sum() or zero.all():
                raise ValueError("each well needs exactly one molecule's rigid zero modes and bound vibrations")
        wells[1] = _align(wells[1], wells[0], m)
        if np.allclose(*wells):
            raise ValueError("the two wells coincide after rigid-body alignment")
    elif zero.all() or zero.sum() != free.shape[1]:
        raise ValueError("extra zero modes: a freely rotating molecule needs rigid_rotor=True")
    elif np.any(np.abs(free.T @ ((wells[1]-wells[0]).ravel() * sqrt_m)) > 1e-6):
        raise ValueError("align the wells' centres of mass in their free translation directions")
    w2[zero] = 0.
    beta_slice = 1.0 / (units.kB * temperature * (nbeads - 1))
    spring = 1.0 / (beta_slice * units.hbar)**2
    s = np.linspace(0., 1., nbeads)
    start = (1-s[:, None, None]) * wells[0] + s[:, None, None] * wells[1]
    if initial_path is not None:
        band = np.asarray(initial_path, dtype=float)
        if band.ndim != 3 or band.shape[1:] != wells.shape[1:] or len(band) < 2 or not np.isfinite(band).all():
            raise ValueError("initial_path needs the fixed endpoints and finite Cartesian bead positions")
        end = _align(band[-1], wells[1], m) if rigid_rotor else band[-1]
        if not np.allclose([band[0], end], wells, atol=1e-8, rtol=0):
            raise ValueError("initial_path needs the fixed endpoints and finite Cartesian bead positions")
        old = np.linspace(0., 1., len(band))
        start = np.stack([np.interp(s, old, col) for col in band.reshape(len(band), -1).T], axis=1).reshape(start.shape)
    y0 = start.reshape(nbeads, -1) * sqrt_m
    shape = y0[1:-1].shape
    spring_modes = 4 * spring * np.sin(np.pi * np.arange(1, nbeads-1) / (2*(nbeads-1)))**2
    ref_eigenvalues = spring_modes[:, None] + w2
    inv_freq = 1.0 / np.sqrt(ref_eigenvalues)

    def precondition(z):
        normal = dst(z.reshape(shape), axis=0, type=1, norm="ortho") @ modes
        return dst((normal * inv_freq) @ modes.T, axis=0, type=1, norm="ortho")

    def positions(z):
        y = y0.copy()
        y[1:-1] += precondition(z)
        if rigid_rotor:
            # Minimize the final spring over SO(3). Keep the COM fixed at the left well.
            prev = (y[-2] / sqrt_m).reshape(-1, 3)
            target = prev - np.average(prev - wells[0], axis=0, weights=m)
            y[-1] = _align(wells[1], target, m).ravel() * sqrt_m
        return y, (y / sqrt_m).reshape(start.shape)

    def objective(z):
        y, x = positions(z)
        e, f = _evaluate(tm, left, x[1:-1], m, max_atoms)
        links = np.diff(y, axis=0)
        value = 0.5 * spring * np.sum(links**2) + np.sum(e - E[0])
        grad = spring * (links[:-1] - links[1:]) - f.reshape(shape)/sqrt_m
        return value, precondition(grad).ravel()

    opt = minimize(objective, np.zeros(np.prod(shape)), method="L-BFGS-B", jac=True,
                   options=dict(ftol=0.0, gtol=tol, maxiter=max_iter))
    if not opt.success or not np.isfinite(opt.fun):
        raise ValueError(f"open instanton search failed: {opt.message}")
    y, x = positions(opt.x)
    hb, _, _ = bead_hessians(tm, left, x[1:-1], step=step, masses=m, max_atoms=max_atoms)
    nr, dims = shape
    chain = 2*np.eye(nr) - np.diag(np.ones(nr-1), 1) - np.diag(np.ones(nr-1), -1)
    A = spring * np.kron(chain, np.eye(dims))
    blocks = A.reshape(nr, dims, nr, dims)
    blocks[np.arange(nr), :, np.arange(nr), :] += hb / np.outer(sqrt_m, sqrt_m)
    eigenvalues, vec = np.linalg.eigh(A)
    tangent = (y[2:] - y[:-2]).ravel()
    overlap = np.abs(vec.T @ tangent) / np.linalg.norm(tangent)
    shift = np.argmax(overlap)
    fluct = np.delete(eigenvalues, shift)
    if (fluct <= 0).any():
        raise ValueError("the optimized path has an unstable transverse fluctuation; supply another initial_path")
    if overlap[shift] < 0.9 or abs(eigenvalues[shift]) > 0.02 * w2[~zero].min():
        raise ValueError("the imaginary-time shift mode is not resolved; lower temperature and converge beads")
    action = beta_slice * opt.fun
    if action <= 0:
        raise ValueError("the open path has no positive tunnelling action")
    log_ratio = 0.5 * (np.log(ref_eigenvalues).sum() - np.log(fluct).sum())
    if rigid_rotor:
        log_ratio += _rotation_log_ratio(x, m, spring, fluct, np.delete(vec[-dims:], shift, axis=1))
    log_delta = float(np.log(2 * units.hbar) + log_ratio + 0.5*np.log(action / (2*np.pi)) - action)
    return InstantonSplitting(float(np.exp(log_delta)), log_delta, float(action), x, float(eigenvalues[shift]), opt.nit)
