"""Vibrations of structures with partial constraints (#431): FixCartesian, FixedPlane and FixedLine.

ASE's Vibrations moves whole atoms (``indices``; FixAtoms removes atoms) along x, y and z. An atom under a
partial constraint keeps only some directions: FixCartesian the unfixed axes, FixedPlane the plane normal to its
direction, FixedLine the line along it (several constraints on one atom intersect). Here each such atom is displaced
only along an orthonormal basis of its free directions (the free axes themselves for FixCartesian), and the
Hessian in those coordinates is assembled with ASE's formulas (central differences of ``nfree`` 2 or 4 points, the
Frederiksen correction of the displaced atom's force, symmetrised). Mass weighting is per atom, so the normal modes
are the eigenvectors of the mass-weighted reduced Hessian: one mode per free direction, none for a constrained one.
"""

from functools import cached_property
from math import sqrt

import numpy as np

SUPPORTED = ("FixAtoms", "FixCartesian", "FixedPlane", "FixedLine")


def _complement(rows):
    """An orthonormal basis ``(3, k)`` of the directions orthogonal to ``rows`` (``(r, 3)``)."""
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    if not len(rows):
        return np.eye(3)
    _, s, vt = np.linalg.svd(rows, full_matrices=True)
    rank = int((s > 1e-10 * s.max()).sum()) if s.max() > 0 else 0
    return np.ascontiguousarray(vt[rank:].T)


def free_bases(atoms):
    """Per atom, an orthonormal basis ``(3, k)`` of its free directions under ``atoms.constraints`` (``k`` = 3 for
    an unconstrained atom, 0 for a fixed one).

    Raises
    ------
    ValueError
        For a constraint other than FixAtoms, FixCartesian, FixedPlane and FixedLine.
    """
    from ase.constraints import FixAtoms, FixCartesian, FixedLine, FixedPlane

    fixed = [[] for _ in range(len(atoms))]
    axes_only = [True] * len(atoms)  # only FixAtoms / FixCartesian: the free directions are Cartesian axes
    for c in atoms.constraints:
        if isinstance(c, FixAtoms):
            rows, axes = np.eye(3), True
        elif isinstance(c, FixCartesian):
            rows, axes = np.eye(3)[np.asarray(c.mask, bool).reshape(3)], True
        elif isinstance(c, FixedPlane):
            rows, axes = np.asarray(c.dir, np.float64).reshape(1, 3), False
        elif isinstance(c, FixedLine):
            rows, axes = _complement(np.asarray(c.dir, np.float64).reshape(1, 3)).T, False
        else:
            raise ValueError(f"Vibrations supports {', '.join(SUPPORTED)} constraints; got {type(c).__name__}")
        for i in c.get_indices():
            fixed[int(i)].append(rows)
            axes_only[int(i)] = axes_only[int(i)] and axes
    bases = []
    for rows, axes in zip(fixed, axes_only):
        if not rows:
            bases.append(np.eye(3))
        elif axes:  # the free axes themselves: only free Cartesian directions are displaced
            held = np.concatenate(rows).astype(bool).any(axis=0)
            bases.append(np.ascontiguousarray(np.eye(3)[:, ~held]))
        else:
            bases.append(_complement(np.concatenate(rows)))
    return bases


def partial(bases, selected):
    """Whether any selected atom keeps some but not all of its directions."""
    return any(0 < bases[int(a)].shape[1] < 3 for a in selected)


class ConstrainedPlan:
    """The displacements of one structure along its selected atoms' free directions, and their Hessian."""

    def __init__(self, atoms, selected, bases, delta, nfree):
        self.atoms = atoms
        self.selected = np.asarray(selected, dtype=int)
        self.delta, self.nfree = float(delta), int(nfree)
        self.dofs = [(int(a), np.array(b)) for a in self.selected for b in bases[int(a)].T]
        self.steps = (-1, 1) if self.nfree == 2 else (-2, -1, 1, 2)

    @staticmethod
    def label(q, step):
        return f"q{q}{'+' if step > 0 else '-'}{abs(step)}"

    def geometries(self):
        """``(label, atoms)`` of the reference and of every displacement."""
        yield "eq", self.atoms
        for q, (a, b) in enumerate(self.dofs):
            for s in self.steps:
                image = self.atoms.copy()
                image.positions[a] += s * self.delta * b
                yield self.label(q, s), image

    def assemble(self, forces_of, method):
        """The data of the reduced Hessian from ``forces_of(label)``, as ASE's ``Vibrations.read``."""
        m = len(self.dofs)
        H = np.zeros((m, m))
        for r, (a, _) in enumerate(self.dofs):
            f = {}
            for s in self.steps:
                got = forces_of(self.label(r, s))
                if got is None:
                    raise RuntimeError(f"missing or mismatched displacement force record {self.label(r, s)}")
                f[s] = np.array(got, dtype=np.float64, copy=True)
                if method.lower() == "frederiksen":
                    f[s][a] -= f[s].sum(0)
            if self.nfree == 2:
                g = 0.5 * (f[-1] - f[1])
            else:
                g = (-f[-2] + 8 * f[-1] - 8 * f[1] + f[2]) / 12.0
            H[r] = [g[a2] @ b2 for a2, b2 in self.dofs]
            H[r] /= 2 * self.delta
        H += H.copy().T
        return ConstrainedVibrationsData(self.atoms, H, self.dofs, self.selected)


class ConstrainedVibrationsData:
    """Normal modes in the free directions: the methods of ASE's ``VibrationsData`` that ``VibrationResult`` uses.

    ``hessian`` is the symmetric reduced Hessian (eV/Angstrom^2) over ``dofs`` (atom, unit direction). One mode per
    free direction: energies in eV (imaginary ones stay complex), modes in Cartesian coordinates divided by the
    square root of the atom's mass, as ASE gives them.
    """

    def __init__(self, atoms, hessian, dofs, indices):
        self._atoms = atoms.copy()
        self._atoms.calc = None
        self.hessian = np.array(hessian, dtype=np.float64)
        self.dofs = [(int(a), np.array(b)) for a, b in dofs]
        self.indices = np.array(indices, dtype=int)

    @cached_property
    def _energies_and_modes(self):
        from ase import units

        masses = self._atoms.get_masses()
        if not np.all(masses[self.indices]):
            raise ValueError("Zero mass encountered in one or more of the vibrated atoms")
        w = np.array([masses[a] ** -0.5 for a, _ in self.dofs])
        omega2, vectors = np.linalg.eigh(w[:, None] * self.hessian * w[None, :])
        energies = units._hbar * units.m / sqrt(units._e * units._amu) * omega2.astype(complex) ** 0.5
        row = {int(a): k for k, a in enumerate(self.indices)}
        modes = np.zeros((len(self.dofs), len(self.indices), 3))
        for q, (a, b) in enumerate(self.dofs):
            modes[:, row[a], :] += vectors[q][:, None] * b[None, :] * masses[a] ** -0.5
        return energies, modes

    def get_energies_and_modes(self, all_atoms=False):
        energies, modes = self._energies_and_modes
        if all_atoms:
            full = np.zeros((len(self.dofs), len(self._atoms), 3))
            full[:, self.indices, :] = modes
            modes = full
        else:
            modes = modes.copy()
        return energies.copy(), modes

    def get_energies(self):
        return self.get_energies_and_modes()[0]

    def get_frequencies(self):
        from ase import units

        return self.get_energies() / units.invcm

    def get_hessian_2d(self):
        """The reduced Hessian (free directions, in ``dofs`` order)."""
        return self.hessian.copy()

    def to_ase(self):
        """ASE ``VibrationsData`` of the selected atoms with the Hessian in Cartesian coordinates, ``B H B^T``: it
        has the same modes plus one zero-energy mode per constrained direction of a selected atom."""
        from ase.vibrations import VibrationsData

        row = {int(a): k for k, a in enumerate(self.indices)}
        B = np.zeros((3 * len(self.indices), len(self.dofs)))
        for q, (a, b) in enumerate(self.dofs):
            B[3 * row[a]:3 * row[a] + 3, q] = b
        H = B @ self.hessian @ B.T
        n = len(self.indices)
        return VibrationsData(self._atoms.copy(), H.reshape(n, 3, n, 3), indices=self.indices.copy())
