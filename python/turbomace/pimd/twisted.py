"""Thermodynamic integration from an ordinary ring to a symmetry-twisted one (#1089).

The symmetry is an isometric involution. Its even coordinates keep their usual
cyclic springs. Only the odd coordinates need new normal modes. This includes
the closing spring in the free dynamics, even at intermediate coupling.
"""

import numpy as np

from .. import units
from . import normal_modes
from .state import resolve_pbc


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

        def apply(x):
            return (x[perm] - origin) @ rotation.T + origin + images @ atoms.cell.array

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
