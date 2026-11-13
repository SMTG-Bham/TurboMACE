"""Analytic force oracles with both native-batch and ASE calculator interfaces."""

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes


class BatchPotential:
    """Small duck model with the public ``TurboMACE.compute`` output convention."""

    is_cuda = False
    is_metal = False
    device = "cpu"
    precision = "fp64"
    r_max = 4.0
    dispersion = None

    def __init__(self):
        self.calls = []
        self.raise_error = False
        self.nan_element = None

    def compute_torch(self, *args, **kwargs):
        raise AssertionError("the displacement driver should use public native batches")

    def compute(self, atoms_list, *, forces=True, stress=True, max_atoms=None):
        assert forces and not stress
        single = isinstance(atoms_list, Atoms)
        atoms_list = [atoms_list] if single else list(atoms_list)
        self.calls.append([len(atoms) for atoms in atoms_list])
        if self.raise_error:
            raise RuntimeError("injected model failure")
        values = [self.evaluate(atoms) for atoms in atoms_list]
        energies = np.asarray([item[0] for item in values], dtype=float)
        if self.nan_element is not None:
            for i, atoms in enumerate(atoms_list):
                if self.nan_element in atoms.numbers:
                    energies[i] = np.nan
        return {"energy": float(energies[0]) if single else energies,
                "forces": np.concatenate([item[1] for item in values])}

    @property
    def evaluations(self):
        return sum(len(batch) for batch in self.calls)


class HarmonicModel(BatchPotential):
    """Anisotropic Cartesian springs, optionally with an analytic quartic term."""

    def __init__(self, stiffness=(2.0, 3.0, 5.0), quartic=0.0):
        super().__init__()
        self.stiffness = np.asarray(stiffness, dtype=float)
        self.quartic = float(quartic)

    def evaluate(self, atoms):
        x = atoms.positions
        energy = -1.25 * len(atoms) + np.sum(
            0.5 * self.stiffness * x**2 + 0.25 * self.quartic * x**4
        )
        forces = -self.stiffness * x - self.quartic * x**3
        return float(energy), forces

    def hessian(self, atoms, indices=None):
        if indices is None:
            indices = np.arange(len(atoms))
        diagonal = self.stiffness + 3.0 * self.quartic * atoms.positions[indices]**2
        return np.diag(diagonal.ravel())

    def checkpoint_fingerprint(self):
        return {"potential": "cartesian-springs-v1", "stiffness": self.stiffness.tolist(),
                "quartic": self.quartic}


class SpringLatticeModel(BatchPotential):
    """Vector springs on a periodic lattice, including distinct equal-length images.

    Each site is connected to both neighbours on all three lattice axes. The
    energy is quadratic in Cartesian displacements, with three degenerate
    branches ``omega² = 4 k sum(sin(pi*q)**2) / mass`` for a one-site cell.
    The lattice matrix can be skew; indices, not Cartesian distances, define
    the six bonds. A two-site input cell exercises basis ordering and masses.
    """

    def __init__(self, lattice=None, stiffness=2.0):
        super().__init__()
        self.lattice = np.eye(3) * 3.0 if lattice is None else np.asarray(lattice, dtype=float)
        self.stiffness = float(stiffness)

    def evaluate(self, atoms):
        inverse = np.linalg.inv(self.lattice)
        repeat_matrix = atoms.cell.array @ inverse
        repeats = np.rint(np.diag(repeat_matrix)).astype(int)
        np.testing.assert_allclose(repeat_matrix, np.diag(repeats), atol=1e-10)
        assert np.all(repeats > 0) and np.all(atoms.pbc)
        sites = np.rint(atoms.positions @ inverse).astype(int)
        displacement = atoms.positions - sites @ self.lattice
        lookup = {tuple(site % repeats): i for i, site in enumerate(sites)}
        assert len(lookup) == len(atoms)
        forces = np.zeros_like(displacement)
        energy = -1.25 * len(atoms)
        for i, site in enumerate(sites):
            for axis in range(3):
                for sign in (-1, 1):
                    other = site.copy()
                    other[axis] += sign
                    j = lookup[tuple(other % repeats)]
                    relative = displacement[i] - displacement[j]
                    forces[i] -= self.stiffness * relative
                    energy += 0.25 * self.stiffness * np.dot(relative, relative)
        return float(energy), forces

    def checkpoint_fingerprint(self):
        return {"potential": "vector-spring-lattice-v1", "lattice": self.lattice.tolist(),
                "stiffness": self.stiffness}


class PotentialCalculator(Calculator):
    """Independent ASE execution of the same analytic potential (no batch driver)."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, potential):
        super().__init__()
        self.potential = potential

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energy, forces = self.potential.evaluate(atoms)
        self.results = {"energy": energy, "forces": forces.copy()}


def molecule():
    atoms = Atoms("HHe", positions=[[0.2, -0.1, 0.3], [-0.15, 0.25, 0.1]])
    atoms.set_masses([2.0, 5.0])
    return atoms


def lattice_cell(model, *, basis=1):
    atoms = Atoms("Ar", positions=[[0.0, 0.0, 0.0]], cell=model.lattice, pbc=True)
    atoms.set_masses([8.0])
    if basis == 2:
        atoms = atoms.repeat((2, 1, 1))
        atoms.set_masses([8.0, 12.0])
    return atoms
