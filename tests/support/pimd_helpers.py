"""Path-integral stand-ins: a harmonic trap with no reference positions, and helpers to build states."""

import numpy as np
import torch

from support.stub_model import StubModel


class HarmonicTrap(StubModel):
    """Every atom in an isotropic trap ``k[species]/2 |r - centre|^2`` (eV/A^2) about a fixed point.

    The energy depends on each atom's own position only, so any batching, ordering or bead replication gives the
    same per-atom values (unlike ``md_helpers.HarmonicModel``, whose references follow the input order). For
    isolated structures only: a periodic wrap would move atoms relative to the centre."""

    r_max = 0.1  # no pairs

    def __init__(self, k, centre=(0.0, 0.0, 0.0)):
        super().__init__()
        self.k = {int(z): float(v) for z, v in k.items()} if isinstance(k, dict) else None
        self.k0 = None if isinstance(k, dict) else float(k)
        self.centre = torch.as_tensor(centre, dtype=torch.float64)
        self.calls = 0
        self.batch_atoms = []

    def _k(self, species):
        if self.k is None:
            return torch.full(species.shape, self.k0, dtype=torch.float64, device=species.device)
        table = torch.zeros(int(species.max()) + 1, dtype=torch.float64, device=species.device)
        for z, v in self.k.items():
            if z < len(table):
                table[z] = v
        return table[species.long()]

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        self.calls += 1
        self.batch_atoms.append(positions.shape[0])
        k = self._k(species)
        d = positions - self.centre.to(positions.device)
        e = 0.5 * k * (d * d).sum(1)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": -k[:, None] * d}
        if virial:
            w = (d[:, :, None] * (k[:, None] * d)[:, None, :])
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(0, system.long(), w)
        return out


class AnisotropicTrap(HarmonicTrap):
    """Every atom in the trap ``sum_a k_a/2 (r - centre)_a^2`` (eV/A^2) with principal axes along x, y and z, so each
    Cartesian component is a one-dimensional oscillator with its own frequency (isolated structures only)."""

    def __init__(self, k, centre=(0.0, 0.0, 0.0)):
        super().__init__(1.0, centre)
        self.k_axes = torch.as_tensor(k, dtype=torch.float64)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        self.calls += 1
        self.batch_atoms.append(positions.shape[0])
        k = self.k_axes.to(positions.device)
        d = positions - self.centre.to(positions.device)
        e = 0.5 * (k * d * d).sum(1)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": -k * d}
        if virial:
            w = d[:, :, None] * (k * d)[:, None, :]
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(0, system.long(), w)
        return out


class VolumeEinstein(HarmonicTrap):
    """A periodic Einstein crystal: every atom tethered to its lattice site ``R_i`` by
    ``k(V)/2 |r_i - R_i|^2`` with ``k(V) = k0 (V0/V)^gamma``, so the energy depends on the volume.

    The sites move affinely with a strain, so the strain derivative at fixed fractional coordinates is
    ``dE/de_ab = k sum_i d_ia d_ib - (gamma/2) k sum_i |d_i|^2 delta_ab`` with ``d_i = r_i - R_i`` (minimum image);
    the exact finite-P pressure is ``gamma U / V`` with ``U`` the mean potential energy. ``sites`` ``[n, 3]`` and
    ``cell`` ``[3, 3]`` are those of the (fixed-cell) structure; every system of a call is a copy of it."""

    def __init__(self, k0, gamma, sites, cell, v0=None):
        super().__init__(1.0)
        self.sites = torch.as_tensor(np.asarray(sites, dtype=np.float64))
        self.cell = torch.as_tensor(np.asarray(cell, dtype=np.float64))
        volume = abs(float(np.linalg.det(np.asarray(cell, dtype=np.float64))))
        self.gamma = float(gamma)
        self.k_v = float(k0) * ((volume if v0 is None else float(v0)) / volume) ** self.gamma

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        self.calls += 1
        self.batch_atoms.append(positions.shape[0])
        n = len(self.sites)
        dev = positions.device
        first = torch.zeros(n_systems, dtype=torch.long, device=dev).scatter_reduce(
            0, system.long(), torch.arange(len(system), device=dev), reduce="amin", include_self=False)
        idx = torch.arange(len(system), device=dev) - first[system.long()]
        cell = self.cell.to(dev)
        d = positions - self.sites.to(dev)[idx % n]
        frac = d @ torch.linalg.inv(cell)
        d = (frac - torch.round(frac)) @ cell
        k = self.k_v
        e = 0.5 * k * (d * d).sum(1)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": -k * d}
        if virial:
            w = k * d[:, :, None] * d[:, None, :] - 0.5 * self.gamma * k * (d * d).sum(1)[:, None, None] * \
                torch.eye(3, dtype=d.dtype, device=dev)
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(0, system.long(), w)
        return out


class CudaLikeOOM:
    """Wrap a CPU stand-in as if it were a CUDA model that runs out of memory above ``oom_above`` atoms."""

    is_cuda = True
    is_metal = False
    device = "cpu"
    precision = "fp64"

    def __init__(self, inner, oom_above):
        self.inner = inner
        self.oom_above = oom_above
        self.engine = inner.engine
        self.r_max = inner.r_max
        self.batch_atoms = []

    def species_of(self, numbers):
        return self.inner.species_of(numbers)

    def compute_torch(self, positions, *a, **k):
        self.batch_atoms.append(positions.shape[0])
        if positions.shape[0] > self.oom_above:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")
        return self.inner.compute_torch(positions, *a, **k)


def state_from(structures, P, temperature=300.0, masses=None, walker_ids=None, device="cpu"):
    """A collapsed ring-polymer state of ASE structures."""
    from turbomace.pimd.state import RingPolymerState, resolve_masses

    W = len(structures)
    return RingPolymerState.build(
        [a.positions for a in structures], [a.numbers for a in structures],
        [resolve_masses(a, masses) for a in structures],
        np.array([a.cell.array for a in structures]), [bool(a.pbc.all()) for a in structures],
        np.arange(W) if walker_ids is None else walker_ids, np.full(W, temperature) if np.isscalar(temperature)
        else temperature, P, torch.device(device))


def hydrogens(n_walkers, n_atoms, spacing=0.3):
    """``n_walkers`` copies of ``n_atoms`` hydrogens on the diagonal, ``spacing`` A apart per axis (the trap tests'
    start)."""
    from ase import Atoms

    return [Atoms("H" * n_atoms, positions=np.zeros((n_atoms, 3)) + spacing * np.arange(n_atoms)[:, None])
            for _ in range(n_walkers)]


def trap_calculator(k, centre=(0.0, 0.0, 0.0)):
    """An ASE calculator of :class:`HarmonicTrap` (one force constant for every atom)."""
    from ase.calculators.calculator import Calculator, all_changes

    class _Trap(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            d = self.atoms.positions - np.asarray(centre)
            self.results = {"energy": 0.5 * k * float((d * d).sum()), "forces": -k * d}

    return _Trap()


class NaNLater(HarmonicTrap):
    """Energies of systems holding helium become NaN after ``after`` calls (k = 1 eV/A^2 trap otherwise)."""

    def __init__(self, after, k=1.0):
        super().__init__(k)
        self.after = after

    def compute_torch(self, positions, species, system, *a, **kw):
        out = super().compute_torch(positions, species, system, *a, **kw)
        if self.calls > self.after:
            bad = torch.zeros(out["energy"].shape[0], dtype=torch.bool, device=positions.device).index_fill_(
                0, system.long()[species == 2], True)
            out["energy"] = torch.where(bad, float("nan"), out["energy"])
        return out


class NaNBeyond(HarmonicTrap):
    """Energies of systems holding helium become NaN once a helium bead is farther than ``radius`` from the trap
    centre: a failure set by the geometry, so it comes at the same step however the steps are scheduled."""

    def __init__(self, radius, k=1.0):
        super().__init__(k)
        self.radius = radius

    def compute_torch(self, positions, species, system, *a, **kw):
        out = super().compute_torch(positions, species, system, *a, **kw)
        far = (species == 2) & (positions.norm(dim=1) > self.radius)
        bad = torch.zeros(out["energy"].shape[0], dtype=torch.bool, device=positions.device).index_fill_(
            0, system.long()[far], True)
        out["energy"] = torch.where(bad, float("nan"), out["energy"])
        return out


class OOMOnce:
    """Wrap a CPU stand-in as a CUDA model that runs out of memory once, on call ``at_call`` (counting from 1), for
    batches above ``above`` atoms: a force-only retry in the middle of a run."""

    is_cuda = True
    is_metal = False
    device = "cpu"
    precision = "fp64"

    def __init__(self, inner, at_call, above):
        self.inner, self.at_call, self.above = inner, at_call, above
        self.engine = inner.engine
        self.r_max = inner.r_max
        self.calls = 0
        self.raised = False

    def species_of(self, numbers):
        return self.inner.species_of(numbers)

    def compute_torch(self, positions, *a, **k):
        self.calls += 1
        if not self.raised and self.calls >= self.at_call and positions.shape[0] > self.above:
            self.raised = True
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")
        return self.inner.compute_torch(positions, *a, **k)


class Crash(Exception):
    """A simulated crash (a job killed mid-run)."""


def crash_after(model, calls):
    """``model`` with its force calls raising :class:`Crash` after ``calls`` of them; its class, and so its identity
    in a checkpoint's configuration, is unchanged, so a fresh model resumes the run."""
    original = model.compute_torch
    count = [0]

    def compute_torch(*args, **kwargs):
        count[0] += 1
        if count[0] > calls:
            raise Crash(f"simulated crash at force call {count[0]}")
        return original(*args, **kwargs)

    model.compute_torch = compute_torch
    return model


class RunawayLater(HarmonicTrap):
    """Helium atoms feel a finite but unphysical force (1e6 eV/A) after ``after`` calls (k = 1 eV/A^2 trap
    otherwise): a walker running away without any non-finite value."""

    def __init__(self, after, k=1.0):
        super().__init__(k)
        self.after = after

    def compute_torch(self, positions, species, system, *a, **kw):
        out = super().compute_torch(positions, species, system, *a, **kw)
        if self.calls > self.after:
            he = (species == 2)[:, None]
            out["forces"] = torch.where(he, torch.full_like(out["forces"], 1e6), out["forces"])
        return out


class PairDoubleWell(HarmonicTrap):
    """``V0 ((r - r0)^2 / w^2 - 1)^2`` of the distance ``r`` between the first two atoms of every system: minima at
    ``r0 +- w``, a barrier ``V0`` at ``r0``."""

    def __init__(self, v0=0.15, r0=1.5, w=0.5):
        super().__init__(1.0)
        self.v0, self.r0, self.w = v0, r0, w

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        self.calls += 1
        n = len(system)
        first = torch.full((n_systems,), n, dtype=torch.long, device=positions.device).scatter_reduce(
            0, system.long(), torch.arange(n, device=positions.device), reduce="amin")
        d = positions[first + 1] - positions[first]
        r = torch.linalg.vector_norm(d, dim=1)
        x = (r - self.r0) ** 2 / self.w ** 2 - 1.0
        de = 4.0 * self.v0 * x * (r - self.r0) / self.w ** 2  # dV/dr
        f1 = -(de / r)[:, None] * d
        f = torch.zeros_like(positions)
        f.index_add_(0, first + 1, f1)
        f.index_add_(0, first, -f1)
        out = {"energy": self.v0 * x * x, "forces": f}
        if virial:
            out["dE_dstrain"] = d[:, :, None] * (-f1)[:, None, :]
        return out


# O, H and N (atoms 0, 1, 2) each in its own trap: the collective-variable cases of test_pimd_cv.py and test_pimd_kie.py
K3 = {8: 8.0, 1: 0.3, 7: 8.0}  # O and N stiff, 1.2 A apart; H soft and off their axis
C3 = {8: (-0.6, 0.0, 0.0), 1: (0.0, 0.4, 0.0), 7: (0.6, 0.0, 0.0)}


def xi3():
    """``r_OH - r_HN``: with the H trap off the O-N axis, ``Z = 1/m_O + 1/m_N + |u_OH + u_NH|^2 / m_H`` varies."""
    from turbomace.pimd import DistanceCV

    return DistanceCV([(0, 1), (1, 2)], [1, -1])


def ohn():
    """O, H and N at their trap centres ``C3``."""
    from ase import Atoms

    return Atoms("OHN", positions=[C3[8], C3[1], C3[7]])


def ohn_centroids(n, rng, kt):
    """``n`` samples ``[n, 3, 3]`` of the exact centroid density of O, H and N in ``SpeciesTraps(K3, C3)`` at
    ``kT = kt`` (eV): independent Gaussians about ``C3`` with variance ``kt / K3``, for any bead count."""
    sd = np.sqrt(kt / np.array([K3[8], K3[1], K3[7]]))
    c = np.array([C3[8], C3[1], C3[7]])
    return c + rng.normal(size=(n, 3, 3)) * sd[None, :, None]
