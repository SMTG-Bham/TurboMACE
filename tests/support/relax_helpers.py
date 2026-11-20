"""A smooth Lennard-Jones potential with TurboMACE's evaluation interface, for relaxation tests.

``LJModel.compute_torch`` has the signature and output conventions of
:meth:`turbomace.model.TurboMACE.compute_torch` (energy per system, forces, ``dE_dstrain``), so the
relaxation driver runs on it unchanged; ``LJCalculator`` evaluates the same potential for ASE.
"""

from types import SimpleNamespace

import numpy as np
import torch
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from turbomace.neighbors import batched_neighbor_list

SIGMA, EPS, RC = 3.4, 0.0104, 7.0  # argon-like, Angstrom and eV


def thermal_argon(cells=(2, 2, 2), temperature=80.0, seed=0, a=5.26):
    """FCC argon with ASE's COM-free velocities, retaining its kinetic-energy rescaling policy."""
    at = bulk("Ar", "fcc", a=a, cubic=True) * cells
    MaxwellBoltzmannDistribution(at, temperature_K=temperature, rng=np.random.default_rng(seed))
    Stationary(at)
    return at


def strained_argon(n=4, seed=0):
    """Rattled, strained fcc argon cells of 4 and 8 atoms."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        a = bulk("Ar", "fcc", a=5.3 + 0.1 * rng.normal(), cubic=True) * (1, 1, 1 + i % 2)
        a.rattle(0.05, seed=seed + i)
        a.set_cell(a.cell @ (np.eye(3) + 0.02 * rng.normal(size=(3, 3))), scale_atoms=True)
        out.append(a)
    return out


def argon_cluster():
    """A rattled 13-atom argon icosahedron-ish cluster, non-periodic."""
    pos = bulk("Ar", "fcc", a=5.3, cubic=True).repeat((2, 2, 2)).positions
    pos = pos[np.argsort(np.linalg.norm(pos - pos.mean(0), axis=1))[:13]]
    a = Atoms("Ar13", positions=pos, cell=np.eye(3) * 30, pbc=False)
    a.rattle(0.05, seed=1)
    return a


def cluster13(seed=1, rattle=0.1):
    """A 13-atom cuboctahedral argon cluster, rattled (a compact minimum that both optimisers find quickly)."""
    h = 5.3 / 2
    shell = [p for p in np.array(np.meshgrid([-h, 0, h], [-h, 0, h], [-h, 0, h])).reshape(3, -1).T
             if np.count_nonzero(p) == 2]
    at = Atoms("Ar13", positions=[[0, 0, 0]] + shell, cell=[20.0] * 3, pbc=False)
    at.positions += 10.0
    at.positions += np.random.default_rng(seed).normal(0, rattle, at.positions.shape)
    return at


def expanded_cluster(scale=1.15):
    """The 13-atom cluster stretched into the concave tail of the pair potential, where plain L-BFGS oscillates."""
    c = argon_cluster()
    c.positions = (c.positions - c.positions.mean(0)) * scale + 15.0
    return c


def rosenbrock_rows(x):
    """A sum of 2-D Rosenbrock functions over the (x, y) of each row, per system; its gradient."""
    x = x.detach().requires_grad_(True)
    a, b = x[:, 0], x[:, 1]
    e_row = (1 - a) ** 2 + 10 * (b - a * a) ** 2 + 0.5 * x[:, 2] ** 2
    return e_row, torch.autograd.grad(e_row.sum(), x)[0]


def pair_graph_outputs(pair_energy, positions, system, sender, receiver, shifts, n_systems, forces, virial):
    """Autograd graph reduction for a supplied pair potential; the potential and analytic oracles stay separate."""
    snd, rcv = sender.long(), receiver.long()
    pos = positions.detach().clone().requires_grad_(True)
    vec = pos[rcv] - pos[snd] + shifts
    vec.retain_grad()
    e_edge = 0.5 * pair_energy(torch.linalg.vector_norm(vec, dim=-1))
    energy = positions.new_zeros(n_systems).index_add(0, system.long()[snd], e_edge)
    energy.sum().backward()
    out = {"energy": energy.detach()}
    if forces:
        out["forces"] = -pos.grad.detach()
    if virial:
        g = vec.grad.detach()
        w = positions.new_zeros((n_systems, 3, 3)).index_add(
            0, system.long()[snd], vec.detach()[:, :, None] * g[:, None, :])
        out["dE_dstrain"] = 0.5 * (w + w.transpose(1, 2))
    return out


def pair_energy(r):
    """Shifted-force LJ: value and slope vanish at RC (C1)."""
    def lj(x):
        s6 = (SIGMA / x) ** 6
        return 4 * EPS * (s6 * s6 - s6)

    def dlj(x):
        s6 = (SIGMA / x) ** 6
        return 4 * EPS * (-12 * s6 * s6 + 6 * s6) / x

    rc = torch.as_tensor(RC, dtype=r.dtype)
    e = lj(r) - lj(rc) - (r - rc) * dlj(rc)
    return torch.where(r < RC, e, torch.zeros_like(r))


class LJModel:
    """Duck-typed stand-in for a TurboMACE model on the CPU."""

    is_cuda = False
    is_metal = False
    device = "cpu"
    precision = "fp64"
    r_max = RC

    def __init__(self, nan_element=None):
        self.engine = SimpleNamespace(set_present_elements=lambda els: None)
        self.nan_element = nan_element  # systems containing this element get a NaN energy (guard tests)
        self.calls = 0

    def species_of(self, numbers):
        return np.asarray(numbers, dtype=np.int32)  # the potential ignores species

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems,
                      version=-1, forces=True, virial=True):
        self.calls += 1
        out = pair_graph_outputs(pair_energy, positions, system, sender, receiver, shifts, n_systems, forces, virial)
        if self.nan_element is not None:
            marked = torch.zeros(n_systems, dtype=torch.bool).index_fill_(
                0, system.long()[species == self.nan_element], True)
            out["energy"] = torch.where(marked, float("nan"), out["energy"])
        return out


class LJCalculator(Calculator):
    """The same potential as an ASE calculator (energy, forces, stress)."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self):
        super().__init__()
        self.model = LJModel()

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = torch.from_numpy(np.array(atoms.positions, dtype=np.float64))
        cell = torch.from_numpy(np.array(atoms.cell.array, dtype=np.float64))[None]
        pbc = torch.from_numpy(np.array(atoms.pbc, dtype=bool))[None]
        sysi = torch.zeros(len(atoms), dtype=torch.int64)
        snd, rcv, esys, sh = batched_neighbor_list(pos, cell, pbc, RC, sysi, 1)
        shifts = sh @ cell[0]
        res = self.model.compute_torch(pos, None, sysi.to(torch.int32), snd, rcv, shifts, 1)
        self.results["energy"] = self.results["free_energy"] = float(res["energy"][0])
        self.results["forces"] = res["forces"].numpy()
        if atoms.pbc.all():
            st = (res["dE_dstrain"][0] / abs(np.linalg.det(atoms.cell.array))).numpy()
            self.results["stress"] = np.array([st[0, 0], st[1, 1], st[2, 2], st[1, 2], st[0, 2], st[0, 1]])
