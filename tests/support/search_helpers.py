"""Lennard-Jones clusters in reduced units (epsilon = 1 eV, sigma = 1 Angstrom) for the global-search tests.

``UnitLJModel`` has the evaluation interface of :meth:`turbomace.model.TurboMACE.compute_torch` (as
``relax_helpers.LJModel``); the potential is the plain 12-6 Lennard-Jones potential truncated at ``RC`` = 4 sigma, so
the energies of compact clusters are the untruncated ones of the Cambridge Cluster Database (LJ7 -16.505384, LJ13
-44.326801). ``UnitLJCalculator`` is the same potential for ASE.
"""

from types import SimpleNamespace

import numpy as np
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from support.relax_helpers import pair_graph_outputs


RC = 4.0
GLOBAL_MINIMA = {7: -16.505384, 13: -44.326801}


def unit_lj_energy(r):
    """Plain 12-6 Lennard-Jones in reduced units, truncated (not shifted) at ``RC``."""
    s6 = r ** -6
    return torch.where(r < RC, 4 * (s6 * s6 - s6), torch.zeros_like(r))


class UnitLJModel:
    """Duck-typed stand-in for a TurboMACE model on the CPU (reduced Lennard-Jones units)."""

    is_cuda = False
    is_metal = False
    device = "cpu"
    precision = "fp64"
    r_max = RC

    def __init__(self):
        self.engine = SimpleNamespace(set_present_elements=lambda els: None)
        self.calls = 0

    def species_of(self, numbers):
        return np.asarray(numbers, dtype=np.int32)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems,
                      version=-1, forces=True, virial=True):
        self.calls += 1
        return pair_graph_outputs(unit_lj_energy, positions, system, sender, receiver, shifts, n_systems, forces,
                                  virial)


class UnitLJCalculator(Calculator):
    """The same potential for ASE (energy, forces), all pairs (non-periodic clusters only)."""

    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = np.array(atoms.positions, dtype=np.float64)
        d = x[:, None, :] - x[None, :, :]
        r2 = (d * d).sum(-1)
        np.fill_diagonal(r2, np.inf)
        inside = r2 < RC * RC
        s6 = np.where(inside, r2 ** -3, 0.0)
        self.results["energy"] = float(0.5 * (4 * (s6 * s6 - s6)).sum())
        g = np.where(inside, (48 * s6 * s6 - 24 * s6) / r2, 0.0)  # -dE/dr / r per pair
        self.results["forces"] = (g[:, :, None] * d).sum(1)


def random_cluster(n, seed, radius=None, dmin=0.9):
    """``n`` argon atoms at random in a sphere (no pair closer than ``dmin`` sigma), non-periodic."""
    rng = np.random.default_rng(seed)
    radius = radius or 0.75 * n ** (1 / 3)
    pts = []
    while len(pts) < n:
        p = rng.uniform(-radius, radius, 3)
        if np.linalg.norm(p) <= radius and all(np.linalg.norm(p - q) >= dmin for q in pts):
            pts.append(p)
    return Atoms(f"Ar{n}", positions=np.array(pts) + 15.0, cell=np.eye(3) * 30.0, pbc=False)
