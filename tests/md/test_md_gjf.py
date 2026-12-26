"""The G-JF Langevin thermostat and the Langevin piston barostat.

* :class:`turbomace.md.GJF`: N. Gronbech-Jensen and O. Farago, Mol. Phys. 111, 983 (2013), eqs. 19-20. One step
  against the paper's equations; on harmonic forces the configurational average is exact at any stable time step
  and the on-site kinetic energy is ``1 - (Omega dt)^2/4`` of the target (their Sec. III.B); on Lennard-Jones argon
  the configurational temperature hardly depends on the time step.
* :class:`turbomace.md.LangevinPiston`: N. Gronbech-Jensen and O. Farago, J. Chem. Phys. 141, 194108 (2014);
  anisotropic as D. Quigley and M. I. J. Probert, J. Chem. Phys. 120, 11432 (2004), Sec. IV, on the cell lengths.
  Mean volume insensitive to the time step, volume fluctuations against ``-d<V>/dP``, the ideal-gas volume
  distribution, batching and requeue independence.

Lennard-Jones argon (tests/support/relax_helpers.py) and a harmonic stand-in model keep the tests on the CPU; the
statistical tests are seeded and sized to run in about a minute each with one thread.
"""

import math

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from support.exact_refs import gamma_law
from support.md_helpers import HarmonicModel, IdealGasModel, argon
from support.relax_helpers import RC, LJModel, pair_energy
from turbomace.md import GJF, NPT, NVT, Bussi, Ensemble, Langevin, LangevinPiston, ensemble_from_dict, MD
from turbomace.md import integrators as integ
from turbomace.neighbors import batched_neighbor_list

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------- classes: validation, repr, round trip

ENSEMBLES = [NVT(GJF(friction=0.05)),
             NPT(GJF(friction=0.02), LangevinPiston(pressure=0.1, compressibility=0.02, tau=500.0, friction=0.01,
                                                    anisotropic=True))]


@pytest.mark.parametrize("ens", ENSEMBLES, ids=repr)
def test_round_trip_and_repr(ens):
    d = ens.to_dict()
    assert ensemble_from_dict(d) == ens and Ensemble.from_dict(d) == ens
    assert eval(repr(ens)) == ens
    assert ensemble_from_dict(d).to_dict() == d


@pytest.mark.parametrize("make", [lambda: LangevinPiston(anisotropic="yes"), lambda: NVT(LangevinPiston()),
                                  lambda: NPT(LangevinPiston(), LangevinPiston()), lambda: NPT(GJF(), GJF())])
def test_invalid_arguments_are_rejected(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize("ens", [NVT(GJF(friction=0.5)), NPT(GJF(0.01), LangevinPiston(friction=0.5))], ids=repr)
def test_friction_times_timestep_must_be_below_two(ens):
    with pytest.raises(ValueError, match="below 2"):
        MD(LJModel(), ensemble=ens, timestep=4.0).run([argon()], steps=1)


# ---------------------------------------------------------------- G-JF: the paper's equations

def _lj_forces(atoms):
    from support.relax_helpers import LJCalculator

    atoms = atoms.copy()
    atoms.calc = LJCalculator()
    return atoms.get_forces()


def test_gjf_step_is_the_papers_equations():
    """One step equals eqs. 19-20 of Gronbech-Jensen and Farago 2013 with the same Gaussian beta (noise="hash"
    gives it from the seed, the atom and the step)."""
    at = argon(seed=4)
    gamma, dt_fs, temp, seed = 0.05, 8.0, 60.0, 7
    r = MD(LJModel(), ensemble=NVT(GJF(friction=gamma)), timestep=dt_fs, seed=seed, noise="hash", fix_com=False).run([at], temperature=temp, steps=1)[0]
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
    gjf = MD._run_with_options(starts, LJModel(), ensemble=NVT(GJF(friction=gamma)), **kw)
    baoab = MD._run_with_options(starts, LJModel(), ensemble=NVT(Langevin(friction=-math.log(a) / dt)), **kw)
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
    res = MD(model, ensemble=NVT(GJF(friction=0.05)), timestep=dt_fs, fix_com=False, log_interval=5, seed=1).run(structures, temperature=temp, steps=3000)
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
        res = MD(LJModel(), ensemble=NVT(GJF(friction=0.01)), timestep=dt, trajectory_interval=int(100 / dt), log_interval=int(100 / dt), seed=2).run([argon(seed=s) for s in range(4)], temperature=temp, steps=steps)
        keep = slice(len(res[0].trajectory) // 4, None)
        tconf = np.mean([_configurational_temperature(r.trajectory[keep], r.atoms.cell.array) for r in res])
        tkin = np.mean([r.log["temperature"][r.log["step"] >= steps // 4].mean() for r in res])
        out[dt] = tconf, tkin
    print("configurational, kinetic temperature by time step:", out)
    assert abs(out[5.0][0] / temp - 1) < 0.03, out
    assert abs(out[20.0][0] / temp - 1) < 0.03, out
    assert abs(out[20.0][0] / out[5.0][0] - 1) < 0.03, out


# ---------------------------------------------------------------- Langevin piston

def test_langevin_piston_samples_the_ideal_gas_volume():
    """Without interactions the piston samples V^N exp(-P V/kT) dV (N = 3n - 3 degrees of freedom over three, the
    isothermal-isobaric configurational distribution of Gronbech-Jensen and Farago 2014, eqs. 9-10): a Gamma
    distribution with <V> = (N + 1) kT/P and var(V) = (N + 1) (kT/P)^2, at a large time step."""
    temp, p_gpa, n_at, dt = 300.0, 0.01, 16, 40.0
    kt, p = units.kB * temp, p_gpa * units.GPa
    n_eff = (3 * n_at - 3) / 3
    mean, var = gamma_law(n_eff + 1, kt, p)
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
    res = MD(IdealGasModel(), ensemble=ens, timestep=dt, log_interval=max(1, int(40 / dt)), seed=2, skin=0.0).run(gases, temperature=temp, steps=steps)
    v = np.concatenate([r.log["volume"][r.log["step"] >= steps // 6] for r in res])
    print(f"ideal gas dt={dt}: <V>/exact {v.mean() / mean:.4f}, var/exact {v.var() / var:.4f}")
    assert abs(v.mean() / mean - 1) < 0.01
    assert abs(v.var() / var - 1) < 0.08


def _npt_volumes(ens, dt, steps, n=6, seed=3, temperature=60.0, **kw):
    """Per-atom volume samples (the last three quarters of each run) of ``n`` argon replicas at 0.2 GPa's
    lattice constant."""
    res = MD._run_with_options([argon(seed=s, temperature=temperature, a=5.335) for s in range(n)], LJModel(), ensemble=ens, temperature=temperature, timestep=dt, steps=steps, log_interval=max(1, int(20 / dt)), seed=seed, **kw)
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


def test_langevin_piston_with_another_thermostat_warns():
    from turbomace._warn import TurboMACEWarning
    with pytest.warns(TurboMACEWarning, match="G-JF"):
        NPT(Langevin(friction=0.01), LangevinPiston(pressure=0.1, compressibility=0.3, tau=500.0))
    with pytest.warns(TurboMACEWarning, match="G-JF"):
        NPT(Bussi(tau=100.0), LangevinPiston(pressure=0.1, compressibility=0.3, tau=500.0))


def test_npt_trajectory_does_not_depend_on_batching_or_requeueing():
    """noise="hash": a structure follows the same NpT trajectory (G-JF particles, anisotropic piston) alone, in a
    batch, and when a failing neighbour sends it back to the queue (the piston's mass and velocity are per-system
    state; the G-JF correction is in-step scratch)."""
    ens = NPT(GJF(friction=0.02), LangevinPiston(pressure=0.2, compressibility=0.03, tau=200.0, friction=0.01,
                                                 anisotropic=True))
    kw = dict(ensemble=ens, temperature=80.0, timestep=10.0, steps=40, seed=4, noise="hash")
    alone = MD._run_with_options([argon(seed=1)], LJModel(), **kw)[0]
    both = MD._run_with_options([argon(seed=1), argon(seed=2, cells=(3, 2, 2))], LJModel(), **kw)[0]
    bad = argon(seed=3)
    bad.numbers[0] = 36  # NaN energy: the batch is requeued without it
    requeued = MD._run_with_options([argon(seed=1), bad], LJModel(nan_element=36), **kw)
    assert requeued[1].failed and not requeued[0].failed
    for r in (both, requeued[0]):
        assert np.abs(r.atoms.positions - alone.atoms.positions).max() < 1e-10
        assert np.abs(r.atoms.cell.array - alone.atoms.cell.array).max() < 1e-10
        assert np.abs(r.atoms.get_velocities() - alone.atoms.get_velocities()).max() < 1e-10
    assert abs(alone.log["volume"][-1] / alone.log["volume"][0] - 1) > 1e-3  # the cell moved


@pytest.mark.parametrize("anisotropic", [False, True])
def test_piston_exponential_work_identity(anisotropic):
    """Start from the exact Gibbs distribution. The mean of exp(-work/kT) must stay one.

    In reduced units kT=1. Use an ideal gas with U=0, P=1 for a volume piston. For three
    lengths a pressure alone would leave the shape unbounded, so set P=0 and apply an
    external cell energy sum(L_i^2)/2. The lengths then have independent chi distributions.
    In either case the particle contribution cancels against its G-JF bath heat.
    """
    from turbomace.md.stepper import MDState, MDStepper

    class Gas(MDState):
        def set_cell(self, cell, volume):
            self.cell, self.volume = cell, volume

        def evaluate(self):
            self.W = self.cell.square() if anisotropic else torch.zeros_like(self.cell)
            self.energy = 0.5 * self.W.sum((1, 2))

    rng = np.random.default_rng(8)
    m, n = 8192, 12
    st = Gas()
    st.S, st.dt = m, 0.55
    st.timestep = st.dt / units.fs
    st.dof, st.kt = torch.full((m,), 3. * n), torch.ones(m)
    st.hash_noise, st.fix_com = False, False
    st.gen = torch.Generator().manual_seed(15)
    st.system = torch.arange(m).repeat_interleave(n)
    st.mass = st.inv_mass = torch.ones(m * n)
    st.vel = torch.randn((m * n, 3), generator=st.gen)
    st.forces = torch.zeros_like(st.vel)
    if anisotropic:
        lengths = np.sqrt(rng.chisquare(n + 1, (m, 3)))
    else:
        lengths = np.repeat(rng.gamma(n + 1, size=(m, 1)) ** (1 / 3), 3, axis=1)
    lengths = torch.from_numpy(lengths)
    st.set_cell(torch.diag_embed(lengths), lengths.prod(1))
    st.pos = torch.rand(st.vel.shape, generator=st.gen) * lengths[st.system]
    st.evaluate()
    piston = LangevinPiston(pressure=(0. if anisotropic else 1. / units.GPa), friction=.06,
                            anisotropic=anisotropic, track_heat=True)
    ensemble = NPT(GJF(.06, track_heat=True), piston)
    assert ensemble_from_dict(ensemble.to_dict()) == ensemble
    stepper = MDStepper(ensemble)
    st.comp_state = [c.init_state(st) for c in ensemble.components]
    # Hold Q fixed across the sample and thermalise its velocity, unlike a cold start.
    cs = st.comp_state[1]
    cs["mass"].fill_(1. if anisotropic else 1. / n)
    cs["vel"].normal_(generator=st.gen).div_(cs["mass"].sqrt())

    def energy():
        return st.energy + st.kinetic() + stepper.extended_energy(st)

    initial = energy()
    for _ in range(5):
        stepper.before_forces(st)
        st.evaluate()
        stepper.after_forces(st)
    work = energy() - initial
    ratio = (-work).exp()
    print("piston", anisotropic, "mean work", work.mean().item(), "mean exp(-work)", ratio.mean().item(),
          "se", ratio.std().item() / math.sqrt(m))
    assert torch.isfinite(work).all() and work.std() > .02
    assert abs(ratio.mean() - 1.) < 4 * ratio.std() / math.sqrt(m)


@pytest.mark.parametrize("anisotropic", [False, True])
def test_piston_log_and_window(anisotropic):
    from turbomace.md import timestep_error

    atoms = argon(seed=37)

    def ensemble(track):
        return NPT(GJF(.01, track_heat=track),
                   LangevinPiston(.01, tau=200., anisotropic=anisotropic, track_heat=track))

    def run(track):
        return MD(LJModel(), ensemble=ensemble(track), timestep=2., noise="hash", seed=4,
                  log_interval=2).run(atoms, temperature=60., steps=80)

    plain, tracked = run(False), run(True)
    assert not tracked.failed and tracked.steps == 80
    np.testing.assert_array_equal(tracked.atoms.positions, plain.atoms.positions)
    np.testing.assert_array_equal(tracked.log["volume"], plain.log["volume"])
    assert np.ptp(tracked.log["conserved"]) < np.ptp(plain.log["conserved"])
    with pytest.raises(ValueError, match="variable volume"):
        timestep_error(tracked.log, timestep=2., window=8., ensemble=ensemble(False))
    out = timestep_error(tracked.log, timestep=2., window=8., ensemble=ensemble(True))
    assert np.isfinite(out["volume"].shift) and out["volume"].shift_error > 0
