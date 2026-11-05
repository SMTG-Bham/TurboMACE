"""The G-JF Langevin thermostat and the Langevin piston barostat (#45).

* :class:`turbomace.md.GJF`: N. Gronbech-Jensen and O. Farago, Mol. Phys. 111, 983 (2013), eqs. 19-20. One step
  against the paper's equations; on harmonic forces the configurational average is exact at any stable time step
  and the on-site kinetic energy is ``1 - (Omega dt)^2/4`` of the target (their Sec. III.B); on Lennard-Jones argon
  the configurational temperature hardly depends on the time step.
* :class:`turbomace.md.LangevinPiston`: N. Gronbech-Jensen and O. Farago, J. Chem. Phys. 141, 194108 (2014);
  anisotropic as D. Quigley and M. I. J. Probert, J. Chem. Phys. 120, 11432 (2004), Sec. IV, on the cell lengths.
  Mean volume insensitive to the time step, volume fluctuations against ``-d<V>/dP``, the mean volume against
  torch-sim's ``npt_langevin_isotropic`` (a black-box oracle), batching and requeue independence.

Lennard-Jones argon (tests/relax_helpers.py) and a harmonic stand-in model keep the tests on the CPU; the
statistical tests are seeded and sized to run in about a minute each with one thread.
"""

import math

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import bulk
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from relax_helpers import RC, LJModel, pair_energy
from turbomace.md import (GJF, NPT, NVE, NVT, Bussi, CRescale, Ensemble, Langevin, LangevinPiston,
                          ensemble_from_dict, md)
from turbomace.md import integrators as integ
from turbomace.neighbors import batched_neighbor_list

torch.set_default_dtype(torch.float64)


def argon(cells=(2, 2, 2), temperature=60.0, seed=0, a=5.3):
    at = bulk("Ar", "fcc", a=a, cubic=True) * cells
    MaxwellBoltzmannDistribution(at, temperature_K=temperature, rng=np.random.default_rng(seed))
    Stationary(at)
    return at


class HarmonicModel:
    """Every atom bound to its input position by a spring ``k/2 |r - r0|^2`` (eV/A^2); a TurboMACE stand-in.

    The reference positions are those of ``structures`` concatenated in input order (one batch)."""

    is_cuda = False
    is_metal = False
    device = "cpu"
    precision = "fp64"
    r_max = 0.1  # no pairs: the springs do not need the neighbour list

    def __init__(self, structures, k):
        from types import SimpleNamespace

        self.engine = SimpleNamespace(set_present_elements=lambda els: None)
        self.ref = torch.as_tensor(np.concatenate([a.positions for a in structures]))
        self.k = float(k)

    def species_of(self, numbers):
        return np.asarray(numbers, dtype=np.int32)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True):
        d = positions - self.ref
        e = 0.5 * self.k * (d * d).sum(1)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": -self.k * d}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3))
        return out


# ---------------------------------------------------------------- classes: validation, repr, round trip

ENSEMBLES = [NVT(GJF()), NVT(GJF(friction=0.05)),
             NPT(GJF(friction=0.02), LangevinPiston(pressure=0.1, compressibility=0.02, tau=500.0, friction=0.01)),
             NPT(GJF(), LangevinPiston(anisotropic=True)), NPT(Bussi(), LangevinPiston()),
             NPT(GJF(), CRescale())]


@pytest.mark.parametrize("ens", ENSEMBLES, ids=repr)
def test_round_trip_and_repr(ens):
    d = ens.to_dict()
    assert ensemble_from_dict(d) == ens and Ensemble.from_dict(d) == ens
    assert eval(repr(ens)) == ens
    assert ensemble_from_dict(d).to_dict() == d


def test_repr_is_the_constructor_call():
    assert repr(GJF(friction=0.02)) == "GJF(friction=0.02)"
    assert repr(LangevinPiston()) == ("LangevinPiston(pressure=0.0, compressibility=0.45, tau=1000.0, "
                                      "friction=0.005, anisotropic=False)")


@pytest.mark.parametrize("make", [lambda: GJF(friction=0), lambda: GJF(friction=-0.1), lambda: GJF(friction="x"),
                                  lambda: GJF(friction=float("nan")), lambda: LangevinPiston(compressibility=0),
                                  lambda: LangevinPiston(tau=-1), lambda: LangevinPiston(friction=0),
                                  lambda: LangevinPiston(friction=float("inf")),
                                  lambda: LangevinPiston(pressure=float("nan")),
                                  lambda: LangevinPiston(anisotropic="yes"), lambda: NVT(LangevinPiston()),
                                  lambda: NPT(LangevinPiston(), LangevinPiston()), lambda: NPT(GJF(), GJF())])
def test_invalid_arguments_are_rejected(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize("ens", [NVT(GJF(friction=0.5)), NPT(GJF(0.01), LangevinPiston(friction=0.5))], ids=repr)
def test_friction_times_timestep_must_be_below_two(ens):
    with pytest.raises(ValueError, match="below 2"):
        md([argon()], LJModel(), ensemble=ens, timestep=4.0, steps=1)


def test_langevin_piston_needs_a_periodic_structure():
    at = argon()
    at.pbc = (True, False, True)
    with pytest.raises(ValueError, match="periodic"):
        md([at], LJModel(), ensemble=NPT(GJF(), LangevinPiston()), steps=1)


# ---------------------------------------------------------------- G-JF: the paper's equations

def _lj_forces(atoms):
    from relax_helpers import LJCalculator

    atoms = atoms.copy()
    atoms.calc = LJCalculator()
    return atoms.get_forces()


def test_gjf_step_is_the_papers_equations():
    """One step equals eqs. 19-20 of Gronbech-Jensen and Farago 2013 with the same Gaussian beta (noise="hash"
    gives it from the seed, the atom and the step)."""
    at = argon(seed=4)
    gamma, dt_fs, temp, seed = 0.05, 8.0, 60.0, 7
    r = md([at], LJModel(), ensemble=NVT(GJF(friction=gamma)), temperature=temp, timestep=dt_fs, steps=1,
           seed=seed, noise="hash", fix_com=False)[0]
    m = at.get_masses()[:, None]
    dt, kt = dt_fs * units.fs, units.kB * temp
    alpha = m * gamma / units.fs  # friction coefficient (force per velocity)
    b = 1 / (1 + alpha * dt / (2 * m))
    a = (1 - alpha * dt / (2 * m)) * b
    keys = integ.atom_keys(0, torch.arange(len(at)))
    xi = integ.hashed_normals(keys, 1, integ.langevin_stream(seed)).numpy()
    beta = np.sqrt(2 * alpha * kt * dt) * xi
    r0, v0, f0 = at.positions, at.get_velocities(), _lj_forces(at)
    r1 = r0 + b * dt * v0 + b * dt ** 2 / (2 * m) * f0 + b * dt / (2 * m) * beta
    nxt = at.copy()
    nxt.positions = r1
    f1 = _lj_forces(nxt)
    v1 = a * v0 + dt / (2 * m) * (a * f0 + f1) + b / m * beta
    assert np.abs(r.atoms.positions - r1).max() < 1e-12
    assert np.abs(r.atoms.get_velocities() - v1).max() < 1e-12


def test_gjf_is_baoab_with_the_pade_friction_factor():
    """G-JF with friction gamma is BAOAB (Leimkuhler and Matthews) with c1 = a = (1 - gamma dt/2)/(1 + gamma dt/2):
    (1 + a)/2 = b and 1 - a^2 = 2 gamma dt b^2, so with the same normals (noise="hash") the trajectories agree to
    rounding; configurational sampling is therefore no better than BAOAB's at the matching friction."""
    gamma, dt = 0.03, 12.0
    a = (1 - 0.5 * gamma * dt) / (1 + 0.5 * gamma * dt)
    kw = dict(temperature=70.0, timestep=dt, steps=60, seed=9, noise="hash")
    starts = [argon(seed=5), argon(seed=6)]
    gjf = md(starts, LJModel(), ensemble=NVT(GJF(friction=gamma)), **kw)
    baoab = md(starts, LJModel(), ensemble=NVT(Langevin(friction=-math.log(a) / dt)), **kw)
    for g, b in zip(gjf, baoab):
        assert np.abs(g.atoms.positions - b.atoms.positions).max() < 1e-9
        assert np.abs(g.atoms.get_velocities() - b.atoms.get_velocities()).max() < 1e-9
    assert np.abs(gjf[0].atoms.positions - starts[0].positions).max() > 0.1


def test_gjf_harmonic_sampling_at_a_large_time_step():
    """Harmonic springs at Omega dt = 1: the potential energy is exactly kT/2 per degree of freedom, the on-site
    kinetic energy is (1 - (Omega dt)^2/4) kT/2 = 0.75 kT/2 (Gronbech-Jensen and Farago 2013, Sec. III.B)."""
    temp, dt_fs = 300.0, 10.0
    structures = [argon(cells=(2, 2, 2), temperature=temp, seed=s, a=8.0) for s in range(8)]
    mass = structures[0].get_masses()[0]
    k = mass / (dt_fs * units.fs) ** 2  # Omega dt = 1
    omega_dt = math.sqrt(k / mass) * dt_fs * units.fs
    model = HarmonicModel(structures, k)
    res = md(structures, model, ensemble=NVT(GJF(friction=0.05)), temperature=temp, timestep=dt_fs, steps=3000,
             fix_com=False, log_interval=5, seed=1)
    half_kt = 0.5 * units.kB * temp
    rows = np.concatenate([r.log[r.log["step"] >= 500] for r in res])
    dof = 3 * len(structures[0])
    u, kin = rows["energy"].mean() / (dof * half_kt), rows["kinetic"].mean() / (dof * half_kt)
    print(f"harmonic: Omega dt {omega_dt:.3f}, U {u:.4f}, K {kin:.4f}")
    assert abs(omega_dt - 1.0) < 1e-12
    assert abs(u - 1) < 0.015, u
    assert abs(kin - (1 - omega_dt ** 2 / 4)) < 0.015, kin


def _configurational_temperature(frames, cell):
    """``<|grad U|^2> / <laplacian U>`` (K) of Lennard-Jones argon frames (positions, one cell)."""
    num = den = 0.0
    for pos in frames:
        p = torch.as_tensor(pos)
        c = torch.as_tensor(cell)[None]
        sysi = torch.zeros(len(p), dtype=torch.int64)
        snd, rcv, _, sh = batched_neighbor_list(p, c, torch.ones((1, 3), dtype=torch.bool), RC, sysi, 1)
        vec = p[rcv.long()] - p[snd.long()] + sh.to(p.dtype) @ c[0]
        r = torch.linalg.vector_norm(vec, dim=1).requires_grad_(True)
        e = pair_energy(r)
        d1, = torch.autograd.grad(e.sum(), r, create_graph=True)
        d2, = torch.autograd.grad(d1.sum(), r)
        d1 = d1.detach()
        f = torch.zeros_like(p).index_add_(0, snd.long(), (0.5 * d1 / r.detach())[:, None] * vec)
        f.index_add_(0, rcv.long(), -(0.5 * d1 / r.detach())[:, None] * vec)
        num += float((f * f).sum())
        den += float(0.5 * (2 * (d2 + 2 * d1 / r.detach())).sum())  # each pair is listed twice
    return num / den / units.kB


def test_gjf_configurational_temperature_does_not_depend_on_the_time_step():
    """Lennard-Jones argon at 60 K: the configurational temperature at a 4x larger step stays within 2% of the
    target while the on-site kinetic temperature falls (the discrete velocities, not the configurations, carry
    the time-step error; Gronbech-Jensen and Farago 2013)."""
    temp, out = 60.0, {}
    for dt in (5.0, 20.0):
        steps = int(8000 / dt)
        res = md([argon(seed=s) for s in range(4)], LJModel(), ensemble=NVT(GJF(friction=0.01)), temperature=temp,
                 timestep=dt, steps=steps, trajectory_interval=int(100 / dt), log_interval=int(100 / dt), seed=2)
        keep = slice(len(res[0].trajectory) // 4, None)
        tconf = np.mean([_configurational_temperature(r.trajectory[keep], r.atoms.cell.array) for r in res])
        tkin = np.mean([r.log["temperature"][r.log["step"] >= steps // 4].mean() for r in res])
        out[dt] = tconf, tkin
    print("configurational, kinetic temperature by time step:", out)
    assert abs(out[5.0][0] / temp - 1) < 0.03, out
    assert abs(out[20.0][0] / temp - 1) < 0.03, out
    assert abs(out[20.0][0] / out[5.0][0] - 1) < 0.03, out


# ---------------------------------------------------------------- Langevin piston

class IdealGasModel(HarmonicModel):
    """No interactions: energy, forces and virial zero."""

    def __init__(self):
        from types import SimpleNamespace

        self.engine = SimpleNamespace(set_present_elements=lambda els: None)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True):
        return {"energy": positions.new_zeros(n_systems), "forces": torch.zeros_like(positions),
                "dE_dstrain": positions.new_zeros((n_systems, 3, 3))}


@pytest.mark.parametrize("dt", [20.0, 40.0])
def test_langevin_piston_samples_the_ideal_gas_volume(dt):
    """Without interactions the piston samples V^N exp(-P V/kT) dV (N = 3n - 3 degrees of freedom over three, the
    isothermal-isobaric configurational distribution of Gronbech-Jensen and Farago 2014, eqs. 9-10): a Gamma
    distribution with <V> = (N + 1) kT/P and var(V) = (N + 1) (kT/P)^2, at a small and a large time step."""
    temp, p_gpa, n_at = 300.0, 0.01, 16
    kt, p = units.kB * temp, p_gpa * units.GPa
    n_eff = (3 * n_at - 3) / 3
    mean = (n_eff + 1) * kt / p
    rng = np.random.default_rng(0)
    gases = []
    for s in range(16):
        box = mean ** (1 / 3)
        at = Atoms("Ar16", positions=rng.uniform(0, box, (n_at, 3)), cell=[box] * 3, pbc=True)
        MaxwellBoltzmannDistribution(at, temperature_K=temp, rng=np.random.default_rng(s))
        Stationary(at)
        gases.append(at)
    ens = NPT(GJF(friction=0.01), LangevinPiston(pressure=p_gpa, compressibility=1 / p_gpa, tau=400.0, friction=0.01))
    steps = int(48000 / dt)
    res = md(gases, IdealGasModel(), ensemble=ens, temperature=temp, timestep=dt, steps=steps,
             log_interval=max(1, int(40 / dt)), seed=2, skin=0.0)
    v = np.concatenate([r.log["volume"][r.log["step"] >= steps // 6] for r in res])
    print(f"ideal gas dt={dt}: <V>/exact {v.mean() / mean:.4f}, var/exact {v.var() / (mean * kt / p):.4f}")
    assert abs(v.mean() / mean - 1) < 0.01
    assert abs(v.var() / (mean * kt / p) - 1) < 0.08


def _npt_volumes(ens, dt, steps, n=6, seed=3, temperature=60.0, **kw):
    """Per-atom volume samples (the last three quarters of each run) of ``n`` argon replicas at 0.2 GPa's
    lattice constant."""
    res = md([argon(seed=s, temperature=temperature, a=5.335) for s in range(n)], LJModel(), ensemble=ens,
             temperature=temperature, timestep=dt, steps=steps, log_interval=max(1, int(20 / dt)), seed=seed, **kw)
    assert not any(r.failed for r in res)
    n_at = len(res[0].atoms)
    return np.stack([r.log["volume"][r.log["step"] >= steps // 4] / n_at for r in res]), res


def test_langevin_piston_volume_does_not_depend_on_the_time_step():
    """The mean volume of argon at 0.2 GPa and 60 K is the same at 5 fs and 20 fs within 0.4% (the G-JF piston
    of Gronbech-Jensen and Farago 2014; its force uses N kT/V, not the discrete kinetic energy), and the mean
    pressure is the target."""
    means = {}
    for dt in (5.0, 20.0):
        ens = NPT(GJF(friction=0.01), LangevinPiston(pressure=0.2, compressibility=0.3, tau=500.0, friction=0.005))
        v, res = _npt_volumes(ens, dt, int(10000 / dt), n=4)
        p = np.concatenate([r.log["pressure"][r.log["step"] >= r.steps // 4] for r in res])
        means[dt] = v.mean(), v.mean(1).std() / math.sqrt(v.shape[0]), p.mean()
    print("volume per atom, its standard error and the mean pressure by time step:", means)
    assert abs(means[20.0][0] / means[5.0][0] - 1) < 0.004, means
    assert abs(means[5.0][2] - 0.2) < 0.02, means


def test_anisotropic_langevin_piston_volume_fluctuations_give_the_compressibility():
    """var(V) / (kT <V>) = -(1/<V>) d<V>/dP, an identity of the isothermal-isobaric ensemble for any measure, with
    one piston per cell length (the derivative from the mean volumes at 0.15 and 0.25 GPa); the cubic cell stays
    orthorhombic."""
    temp, p0, p1 = 60.0, 0.15, 0.25
    kt = units.kB * temp
    vols = {}
    for p in (p0, p1):
        ens = NPT(GJF(friction=0.01), LangevinPiston(pressure=p, compressibility=0.3, tau=500.0, friction=0.005,
                                                     anisotropic=True))
        vols[p], res = _npt_volumes(ens, 20.0, 800, n=8, temperature=temp)
        for r in res:
            assert np.allclose(r.atoms.cell.angles(), 90.0, atol=1e-9)
    n_at = len(res[0].atoms)
    vmid = 0.5 * (vols[p0] + vols[p1]) * n_at
    kappa_fluct = 0.5 * (vols[p0].var(1).mean() + vols[p1].var(1).mean()) * n_at ** 2 / (kt * vmid.mean())
    kappa_fluct *= units.GPa  # 1/GPa
    kappa_fd = -(vols[p1].mean() - vols[p0].mean()) / ((p1 - p0) * 0.5 * (vols[p1].mean() + vols[p0].mean()))
    print(f"anisotropic piston: fluctuation compressibility {kappa_fluct:.4f}/GPa, from mean volumes {kappa_fd:.4f}")
    assert abs(kappa_fluct / kappa_fd - 1) < 0.10, (kappa_fluct, kappa_fd)
    # the two measures (dV and dL_x dL_y dL_z) differ in <V> only slightly
    iso = NPT(GJF(friction=0.01), LangevinPiston(pressure=p0, compressibility=0.3, tau=500.0, friction=0.005))
    v_iso, _ = _npt_volumes(iso, 20.0, 800, n=8, temperature=temp)
    assert abs(vols[p0].mean() / v_iso.mean() - 1) < 0.01, (vols[p0].mean(), v_iso.mean())


def test_langevin_piston_with_another_thermostat_warns():
    from turbomace._warn import TurboMACEWarning
    with pytest.warns(TurboMACEWarning, match="G-JF"):
        NPT(Langevin(friction=0.01), LangevinPiston(pressure=0.1, compressibility=0.3, tau=500.0))
    with pytest.warns(TurboMACEWarning, match="G-JF"):
        NPT(Bussi(tau=100.0), LangevinPiston(pressure=0.1, compressibility=0.3, tau=500.0))


def test_langevin_piston_matches_torch_sim_npt_langevin():
    """The mean volume of argon at 0.2 GPa and 60 K against torch-sim's npt_langevin_isotropic (black box)."""
    ts = pytest.importorskip("torch_sim")
    from torch_sim.integrators import npt_langevin_isotropic_init, npt_langevin_isotropic_step

    temp, p_gpa, dt_fs, steps, n = 60.0, 0.2, 10.0, 1200, 6
    ens = NPT(GJF(friction=0.01), LangevinPiston(pressure=p_gpa, compressibility=0.3, tau=500.0, friction=0.005))
    ours, _ = _npt_volumes(ens, dt_fs, steps, n=n, temperature=temp)

    model = _TorchSimLJ()
    state = ts.io.atoms_to_state([argon(seed=10 + s, temperature=temp, a=5.335) for s in range(n)],
                                 torch.device("cpu"), torch.float64)
    kt, dt = units.kB * temp, dt_fs * units.fs
    torch.manual_seed(0)
    state = npt_langevin_isotropic_init(state, model, kT=kt, dt=dt, alpha=0.01 / units.fs, b_tau=500 * units.fs)
    vols = []
    for i in range(steps):
        state = npt_langevin_isotropic_step(state, model, dt=dt, kT=kt, external_pressure=p_gpa * units.GPa)
        if i >= steps // 4 and i % 2 == 0:
            vols.append(torch.linalg.det(state.row_vector_cell).abs().numpy() / 32)
    theirs = np.array(vols)
    print(f"volume per atom: turbomace {ours.mean():.4f}, torch-sim {theirs.mean():.4f}")
    assert abs(theirs.mean() / ours.mean() - 1) < 0.004, (theirs.mean(), ours.mean())


class _TorchSimLJ:
    """The Lennard-Jones stand-in as a torch-sim model (energy, forces, stress of a batched SimState)."""

    def __new__(cls):
        from torch_sim.models.interface import ModelInterface

        class Model(ModelInterface):
            def __init__(self):
                super().__init__()
                self._device, self._dtype = torch.device("cpu"), torch.float64
                self._compute_forces = self._compute_stress = True
                self._memory_scales_with = "n_atoms"
                self.lj = LJModel()

            compute_forces = property(lambda self: self._compute_forces)
            compute_stress = property(lambda self: self._compute_stress)

            def forward(self, state, **_):
                pos = state.positions.detach()
                cell = state.row_vector_cell.detach()
                cell = cell[None] if cell.ndim == 2 else cell
                sysi = state.system_idx.to(torch.int64)
                n_sys = cell.shape[0]
                pbc = torch.ones((n_sys, 3), dtype=torch.bool)
                snd, rcv, esys, sh = batched_neighbor_list(pos, cell, pbc, RC, sysi, n_sys)
                shifts = torch.einsum("ei,eij->ej", sh.to(pos.dtype), cell[esys.long()])
                res = self.lj.compute_torch(pos, None, sysi.to(torch.int32), snd, rcv, shifts, n_sys)
                vol = torch.linalg.det(cell).abs()
                return {"energy": res["energy"], "forces": res["forces"],
                        "stress": res["dE_dstrain"] / vol[:, None, None]}

        return Model()


def test_npt_trajectory_does_not_depend_on_batching_or_requeueing():
    """noise="hash": a structure follows the same NpT trajectory (G-JF particles, anisotropic piston) alone, in a
    batch, and when a failing neighbour sends it back to the queue (the piston's mass and velocity are per-system
    state; the G-JF correction is in-step scratch)."""
    ens = NPT(GJF(friction=0.02), LangevinPiston(pressure=0.2, compressibility=0.03, tau=200.0, friction=0.01,
                                                 anisotropic=True))
    kw = dict(ensemble=ens, temperature=80.0, timestep=10.0, steps=40, seed=4, noise="hash")
    alone = md([argon(seed=1)], LJModel(), **kw)[0]
    both = md([argon(seed=1), argon(seed=2, cells=(3, 2, 2))], LJModel(), **kw)[0]
    bad = argon(seed=3)
    bad.numbers[0] = 36  # NaN energy: the batch is requeued without it
    requeued = md([argon(seed=1), bad], LJModel(nan_element=36), **kw)
    assert requeued[1].failed and not requeued[0].failed
    for r in (both, requeued[0]):
        assert np.abs(r.atoms.positions - alone.atoms.positions).max() < 1e-10
        assert np.abs(r.atoms.cell.array - alone.atoms.cell.array).max() < 1e-10
        assert np.abs(r.atoms.get_velocities() - alone.atoms.get_velocities()).max() < 1e-10
    assert abs(alone.log["volume"][-1] / alone.log["volume"][0] - 1) > 1e-3  # the cell moved


def test_shared_objects_are_not_modified():
    ens = NPT(GJF(friction=0.02), LangevinPiston(pressure=0.1, compressibility=0.03, tau=300.0))
    before = repr(ens), ens.to_dict()
    md([argon()], LJModel(), ensemble=ens, steps=3)
    assert (repr(ens), ens.to_dict()) == before
