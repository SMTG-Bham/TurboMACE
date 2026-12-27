"""Thermodynamic integration from an ordinary ring to a symmetry-twisted one (#1089).

The symmetry is an isometric involution. Its even coordinates keep their usual
cyclic springs. Only the odd coordinates need new normal modes. This includes
the closing spring in the free dynamics, even at intermediate coupling.
"""

import math
import operator
import warnings
from dataclasses import dataclass

import numpy as np

from .. import units
from .._validation import count, number
from .._warn import TurboMACEWarning
from . import normal_modes
from .state import RingPolymerState, resolve_masses, resolve_pbc
from .statistics import mean_and_error, pooled_mean


def _mixed_modes(beads, xi):
    """Columns of the odd normal modes and frequencies in units of omega_P."""
    eye = np.eye(beads)
    internal = np.diff(eye, axis=0)
    # Keep the internal link and the closing link separate even for two beads.
    closed, twisted = eye[-1] - eye[0], eye[-1] + eye[0]
    base = internal.T @ internal
    ordinary = np.outer(closed, closed)
    change = np.outer(twisted, twisted) - ordinary
    eigenvalues, modes = np.linalg.eigh(base + ordinary + np.asarray(xi)[..., None, None] * change)
    return modes, np.sqrt(np.maximum(eigenvalues, 0.))


class _Symmetry:
    """An orthogonal action about a fixed configuration, including cell translations."""

    def __init__(self, atoms, mass, permutation, rotation, origin, images):
        from ase.constraints import FixAtoms

        n = len(atoms)
        perm = np.arange(n) if permutation is None else np.asarray(permutation)
        if (perm.shape != (n,) or perm.dtype.kind not in "iu" or not np.array_equal(np.sort(perm), np.arange(n))
                or not np.array_equal(perm[perm], np.arange(n))):
            raise ValueError("permutation must map each atom back to itself when applied twice")
        if not np.array_equal(mass, mass[perm]) or not np.array_equal(atoms.numbers, atoms.numbers[perm]):
            raise ValueError("permutation must preserve elements and masses")
        rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
        if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1.e-12)
                or not np.allclose(rotation, rotation.T, rtol=0, atol=1.e-12)):
            raise ValueError("rotation must be orthogonal and square to the identity")
        origin = np.asarray(origin, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("origin must be a finite point of shape (3,)")
        images = np.zeros((n, 3), dtype=int) if images is None else np.asarray(images)
        if images.shape != (n, 3) or images.dtype.kind not in "iu":
            raise ValueError("images must contain one integer lattice vector per atom")
        if resolve_pbc(atoms):
            basis = atoms.cell.array @ rotation.T @ np.linalg.inv(atoms.cell.array)
            if not np.allclose(basis, np.rint(basis), rtol=0, atol=1.e-9):
                raise ValueError("rotation must preserve the periodic lattice")
        elif np.any(images):
            raise ValueError("images require a periodic cell")

        self.shifts = images @ atoms.cell.array

        def apply(x):
            return (x[perm] - origin) @ rotation.T + origin + self.shifts

        left = atoms.positions
        right = apply(left)
        if not np.isfinite(left).all() or not np.allclose(apply(right), left, rtol=0, atol=1.e-9):
            raise ValueError("the complete operation, including images, must square to the identity")
        fixed = np.zeros(n, dtype=bool)
        for constraint in atoms.constraints:
            if not isinstance(constraint, FixAtoms):
                raise NotImplementedError("pimd_splitting supports only ASE FixAtoms constraints")
            fixed[constraint.get_indices()] = True
        if not np.array_equal(fixed[perm], fixed) or not np.allclose(left[fixed], right[fixed], rtol=0, atol=1.e-9):
            raise ValueError("the symmetry must preserve the fixed atoms and their positions")
        if fixed.all() or (np.all(perm[~fixed] == np.flatnonzero(~fixed))
                           and np.allclose(rotation, np.eye(3), rtol=0, atol=1.e-12)):
            raise ValueError("the symmetry must act on at least one mobile coordinate")
        self.centre = .5 * (left + right)
        self.centre[fixed] = left[fixed]
        self.rotation = rotation
        self.perm = perm.astype(np.int64)
        self.mobile = ~fixed

    def check_inputs(self, inputs, model):
        """All walkers start with identical descriptors. Check one copy of each."""
        from ..embedding import per_atom_names

        for name in per_atom_names(getattr(model, "program", None)):
            if name in (inputs["features"] or {}):
                rows = np.asarray(inputs["features"][name])[:len(self.perm)]
                if not np.array_equal(rows, rows[self.perm]):
                    raise ValueError(f"permutation must preserve per-atom feature '{name}'")
        if inputs["fields"] is not None:
            field = np.asarray(inputs["fields"])[0]
            scale = np.max(np.abs(field))
            if not np.allclose(field @ self.rotation.T, field, rtol=0., atol=1.e-12 * scale):
                raise ValueError("rotation must preserve the external field")
            # A PolarMACE image shift along E changes the scalar potential at
            # the atom. MACEField only sees the uniform vector.
            if getattr(model, "is_polar", False) and np.any(np.abs(self.shifts @ field) > 1.e-9 * scale):
                raise ValueError("lattice images must preserve the potential in the external field")


class _Modes:
    """Even and odd mass-weighted mode coordinates, grouped by quadrature point."""

    def __init__(self, symmetry, mass, beads, xi, replicas, kT, dt, tau, scheme, device):
        import torch

        def tensor(a):
            return torch.as_tensor(a, dtype=torch.float64, device=device)

        self.beads, self.points, self.replicas = beads, len(xi), replicas
        self.n = len(mass)
        self.centre = tensor(symmetry.centre)
        self.sqrt_m = tensor(np.sqrt(mass))[:, None]
        self.mobile = tensor(symmetry.mobile)[:, None]
        self.perm = torch.as_tensor(symmetry.perm, device=device)
        self.rotation = tensor(symmetry.rotation.T.copy())
        self.kT = beads * kT
        self.spring = self.kT / units.hbar
        odd, freq = _mixed_modes(beads, xi)
        even = np.broadcast_to(normal_modes.transform(beads), odd.shape)
        self.C = tensor(np.stack((even, odd)))
        base = np.broadcast_to(normal_modes.frequencies(beads), freq.shape)
        omega = self.spring * tensor(np.stack((base, freq)))
        # One column per parity and quadrature point, with unit mode mass.
        flat = omega.reshape(-1, beads).T
        coeff = normal_modes.free_ring_coefficients(flat, tensor(np.ones(flat.shape[1])), dt, scheme, half=True)
        self.a, self.b, self.c = [x[..., 0].T.reshape(*omega.shape, 1) for x in coeff]
        # PILE friction in each sector, including a floor for soft modes near xi = 0.
        friction = torch.clamp_min(2 * omega[..., None], 1 / tau)
        self.damp = torch.exp(-dt * friction)
        self.sigma = torch.sqrt(-self.kT * torch.expm1(-2 * dt * friction))

    def project(self, x):
        """Project Cartesian rows onto the two eigenspaces. Shape (2, points, P, 3*R*N)."""
        import torch

        x = x.reshape(self.beads, self.points, self.replicas, self.n, 3) * self.mobile
        other = x.index_select(-2, self.perm) @ self.rotation
        components = .5 * torch.stack((x + other, x - other))
        return components.transpose(1, 2).reshape(2, self.points, self.beads, -1)

    def modes(self, x):
        return self.C.transpose(-1, -2) @ self.project(x)

    def positions(self, q, out):
        """Write physical bead positions and return d(U/P)/d xi in eV for each replica."""
        sectors = self.C @ q
        out.view(self.beads, -1, self.n, 3).copy_(
            sectors.sum(0).transpose(0, 1).reshape(self.beads, -1, self.n, 3) / self.sqrt_m + self.centre)
        odd = sectors[1]
        dot = (odd[:, 0] * odd[:, -1]).reshape(self.points, self.replicas, -1).sum(-1)
        return (2 * self.spring**2 / self.beads) * dot

    def step(self, q, p, noise):
        """Two square roots of the free step around the mode thermostat."""
        q, p = self.a * q + self.c * p, self.a * p + self.b * q
        p = self.damp * p + self.sigma * self.project(noise)
        return self.a * q + self.c * p, self.a * p + self.b * q


@dataclass
class PIMDSplitting:
    """Two-level splitting and its propagated standard error in eV.

    ``log_ratio`` is log(Z_twisted / Z) with standard error ``log_ratio_error``.
    The quadrature nodes ``xi`` and ``weights`` integrate ``integrand``, the mean
    derivative of the spring energy divided by the bead count (eV), with
    standard errors ``integrand_error``. The errors describe sampling at fixed
    bead count, quadrature and timestep. A nonnegative log ratio gives NaN for
    the unresolved splitting and its error. With rotational projection,
    ``acceptance`` gives the post-discard fraction of accepted integration
    steps for each (point, replica). Otherwise it is None.
    """

    splitting: float
    error: float
    log_ratio: float
    log_ratio_error: float
    xi: np.ndarray
    weights: np.ndarray
    integrand: np.ndarray
    integrand_error: np.ndarray
    acceptance: np.ndarray | None = None


def _estimate(values, xi, weights, kT):
    averages = []
    for x, walkers in zip(xi, values):
        stats = [mean_and_error(trace) for trace in walkers]
        averages.append(pooled_mean(stats, f"closing spring at xi={x:.4f}"))
    mean, error = np.asarray(averages).T
    log_r = float(-weights @ mean / kT)
    log_err = float(np.linalg.norm(weights * error) / kT)
    if log_r + log_err >= 0:
        warnings.warn("the twisted partition ratio is not resolved below one within its error. "
                      "Check equilibration, temperature and quadrature and increase the sample size",
                      TurboMACEWarning, stacklevel=3)
    splitting = uncertainty = math.nan
    if log_r < 0:
        # 2 kT atanh(exp(log_r)), also when exp(log_r) rounds to one.
        ratio = math.exp(log_r)
        log_complement = math.log(-math.expm1(log_r)) if ratio > .5 else math.log1p(-ratio)
        splitting = kT * (math.log1p(ratio) - log_complement)
        uncertainty = 2 * kT * ratio * log_err / -math.expm1(2 * log_r)
    return PIMDSplitting(splitting, uncertainty, log_r, log_err, xi, weights, mean, error)


def _sample(state, forces, modes, dt, steps, skip, seed, run=None):
    import torch

    generator = torch.Generator(device=state.device).manual_seed(seed)
    noise = torch.empty_like(state.q)
    n = modes.n
    q = modes.modes((state.q.view(-1, n, 3) - modes.centre) * modes.sqrt_m)
    trace = state.q.new_empty((steps - skip, modes.points, modes.replicas))

    def kick(rebuild):
        _, f, _ = forces(state, rebuild=rebuild)
        if run is not None:
            run.record_graph(rebuild)
        if not bool(torch.isfinite(f).all()):
            raise ValueError("non-finite force in pimd_splitting")
        return (.5 * dt) * modes.modes(f.view(-1, n, 3) / modes.sqrt_m)

    start = run.start if run is not None else 0
    if start:
        q, p, half = run.restore(generator, trace, q=q, p=q, half=q)
    else:
        p = math.sqrt(modes.kT) * modes.project(noise.normal_(generator=generator))
        half = kick(True)
    for i in range(start, steps):
        q, p = modes.step(q, p + half, noise.normal_(generator=generator))
        derivative = modes.positions(q, state.q)
        if not bool(torch.isfinite(state.q).all()):
            raise ValueError("non-finite positions in pimd_splitting")
        # A one-atom walker's self images do not change under translation.
        half = kick(n > 1 and float(forces.skin_bound(state)) >= forces.skin)
        p += half
        if i >= skip:
            trace[i - skip] = derivative
        if run is not None and run.due(i + 1):
            run.save(i + 1, generator, trace, q=q, p=p, half=half)
    return trace.permute(1, 2, 0).cpu().numpy()


def pimd_splitting(left, model, beads, temperature, *, steps, permutation=None, rotation=None,
                   origin=(0., 0., 0.), images=None, points=10, replicas=1, timestep=.25, discard=0.,
                   tau=10., free_ring="cayley", masses=None, seed=0, skin=1., max_atoms=None,
                   project_rotation=False, run_dir=None, checkpoint_interval=0):
    """Estimate a tunnelling splitting from ordinary and symmetry-twisted rings.

    Supply an involution exchanging two equivalent wells. For row coordinates
    ``x``, the image of site ``i`` is ``(x[permutation[i]] - origin) @ rotation.T
    + origin + images[i] @ cell``. The operation must preserve the Hamiltonian,
    including external fields. The assumed two-state relation requires higher
    levels to be thermally inaccessible. Use a bound coordinate or a fixed
    frame, or request rotational projection for an isolated molecule.

    Parameters
    ----------
    left : ase.Atoms
        One well, isolated or fully periodic. ASE FixAtoms may hold a host fixed.
    model : object or str
        Potential or file name as for :func:`pimd`.
    beads : int
        At least two beads per walker.
    temperature : float
        Physical temperature in K.
    steps : int
        Steps per walker including equilibration.
    permutation : array_like, optional
        Zero-based indices of exchanged atoms. Defaults to the identity.
    rotation : array_like, optional
        Orthogonal 3 by 3 matrix squaring to the identity. Mirrors, inversion
        and half turns are allowed. Defaults to the identity.
    origin : array_like, optional
        Fixed point of the Cartesian operation in Å.
    images : array_like, optional
        Integer lattice shifts of shape (atoms, 3) after the operation.
    points, replicas : int, optional
        Gauss–Legendre points and independent walkers per point, batched together.
    timestep, discard, tau : float, optional
        Timestep, equilibration time to discard and longest thermostat time in fs.
        The friction in each mode is the larger of twice its frequency and 1/tau.
    free_ring : {"cayley", "exact"}, optional
        Free propagation scheme. By default the mixed ring takes two half
        steps around the thermostat. For a free molecule with projection,
        this controls the open-chain steps within the spring proposal.
    masses : dict or array_like, optional
        Isotope masses in amu, preserving the permutation.
    seed : int, optional
        Nonnegative seed for a private random generator.
    skin : float, optional
        Neighbour list skin in Å.
    max_atoms : int, optional
        Atom limit per force microbatch.
    project_rotation : bool, optional
        For an isolated unconstrained molecule, project both partition
        functions onto J = 0. The potential and all extra inputs must respect
        free translations, rotations and the supplied symmetry. The closing
        spring averages over proper rotations and the sampler uses a
        Metropolis correction per walker. Defaults to False.

    run_dir : path-like, optional
        Keep a checkpoint and the integrand history. Reuse this directory
        with the same inputs to resume or increase the total number of steps.
    checkpoint_interval : int, optional
        Save every integer number of steps, including during equilibration.
        Zero (default) saves only at the end with ``run_dir``. A positive
        interval requires a directory.

    Returns
    -------
    PIMDSplitting
        Splitting, statistical uncertainty and integration data.
    """
    import torch

    from ..model import resolve_potential
    from .forces import _bead_device, BeadForces, bead_inputs

    beads, steps = count("beads", beads), count("steps", steps)
    if beads < 2:
        raise ValueError("pimd_splitting needs at least two beads")
    points, replicas = count("points", points), count("replicas", replicas)
    temperature, timestep = number("temperature", temperature), number("timestep", timestep)
    discard = number("discard", discard, positive=False, minimum=0.)
    skip = max(0, math.ceil(discard / timestep) - 1)
    if steps - skip < 2:
        raise ValueError("discard must leave at least two observations per walker")
    tau = number("tau", tau)
    seed = operator.index(seed)
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    if not isinstance(project_rotation, (bool, np.bool_)):
        raise ValueError("project_rotation must be a boolean")
    if (isinstance(checkpoint_interval, (bool, np.bool_))
            or not isinstance(checkpoint_interval, (int, np.integer)) or checkpoint_interval < 0):
        raise ValueError("checkpoint_interval must be a nonnegative integer")
    if checkpoint_interval and run_dir is None:
        raise ValueError("checkpoint_interval requires run_dir")
    mass = resolve_masses(left, masses)
    symmetry = _Symmetry(left, mass, permutation, rotation, origin, images)
    tm = resolve_potential(model, "pimd_splitting", needs=(("compute_torch", "engine"),))
    device = _bead_device(tm)
    nodes, weights = np.polynomial.legendre.leggauss(points)
    xi, weights = .5 * (nodes + 1), .5 * weights
    walkers = points * replicas
    state = RingPolymerState.build([left.positions] * walkers, [left.numbers] * walkers, [mass] * walkers,
                                   [left.cell.array] * walkers, [resolve_pbc(left)] * walkers, np.arange(walkers),
                                   np.full(walkers, temperature), beads, device)
    kT, dt = units.kB * temperature, units.fs * timestep
    inputs = bead_inputs(tm, [left] * walkers)
    if project_rotation:
        from ._eckart import _check_molecule, _OpenModes, _sample_projected

        _check_molecule(left, mass, symmetry, inputs, tm)
        modes = _OpenModes(left, mass, symmetry, beads, xi, replicas, kT, dt, units.fs * tau, free_ring, device)
    else:
        symmetry.check_inputs(inputs, tm)
        modes = _Modes(symmetry, mass, beads, xi, replicas, kT, dt, units.fs * tau, free_ring, device)
    forces = BeadForces(tm, state, skin=skin, max_atoms=max_atoms, **inputs)
    run = None
    if run_dir is not None:
        from ._splitting_checkpoint import SplittingRun

        run = SplittingRun(run_dir, int(checkpoint_interval), steps, skip, state, forces, modes, left, symmetry,
                           masses=mass, project_rotation=bool(project_rotation), timestep=timestep,
                           temperature=temperature, tau=tau, free_ring=free_ring, seed=seed, discard=discard,
                           max_atoms=max_atoms)
    with torch.no_grad():
        if project_rotation:
            values, acceptance = _sample_projected(state, forces, modes, dt, steps, skip, seed, run)
            if np.any(acceptance == 0):
                raise ValueError("a projected walker accepted no steps after discard. Reduce the timestep")
            if np.any(acceptance < .5):
                warnings.warn("low acceptance in projected pimd_splitting. Reduce the timestep and check mixing",
                              TurboMACEWarning, stacklevel=2)
        else:
            values = _sample(state, forces, modes, dt, steps, skip, seed, run)
            acceptance = None
    result = _estimate(values, xi, weights, kT)
    result.acceptance = acceptance
    return result
