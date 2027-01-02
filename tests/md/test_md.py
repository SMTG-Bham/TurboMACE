"""Batched molecular dynamics (turbomace.md): integrators, batching, neighbour-list reuse, sampling.

The integrators are checked against ASE's MD classes used as black boxes (velocity Verlet must agree
step for step) and against the canonical distribution (Bussi). Most tests use the
Lennard-Jones stand-in of ``relax_helpers``; the last ones use real TurboMACE engines.
"""

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import bulk
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from support.relax_helpers import LJCalculator, LJModel, thermal_argon as argon
from support.devices import requires_cuda
from turbomace.md import LOG_DTYPE, MD, NPT, NVE, NVT, Bussi, CRescale, Langevin

torch.set_default_dtype(torch.float64)


def cluster(seed=0):
    """A non-periodic argon cluster (13 atoms) with thermal velocities."""
    rng = np.random.default_rng(seed)
    pos = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 2, 2)).positions[:13]
    at = Atoms("Ar13", positions=pos + rng.normal(scale=0.05, size=pos.shape))
    MaxwellBoltzmannDistribution(at, temperature_K=40, rng=rng)
    Stationary(at)
    return at


def ase_nve(at, dt, steps):
    ref = at.copy()
    ref.calc = LJCalculator()
    VelocityVerlet(ref, timestep=dt * units.fs).run(steps)
    return ref


# ---------------------------------------------------------------- velocity Verlet against ASE

@pytest.mark.parametrize("make", [argon, cluster])
def test_nve_matches_ase_velocity_verlet(make):
    """Step for step the same trajectory as ASE's VelocityVerlet (periodic and isolated)."""
    at = make()
    ref = ase_nve(at, 2.0, 200)
    r = MD(LJModel(), ensemble=NVE(), timestep=2.0).run([at], steps=200)[0]
    assert not r.failed and r.steps == 200
    assert np.abs(r.atoms.positions - ref.positions).max() < 1e-10
    assert np.abs(r.atoms.get_velocities() - ref.get_velocities()).max() < 1e-10
    assert abs(r.energy - ref.get_potential_energy()) < 1e-10
    assert np.allclose(r.atoms.get_forces(), ref.get_forces(), atol=1e-10)


@pytest.mark.parametrize("ensemble", [NVE(), NVT(Langevin(0.02)), NVT(Bussi(50.0)), NPT(Langevin(0.02), CRescale())],
                         ids=["nve", "langevin", "bussi", "npt"])
def test_native_cpu_step_gives_the_pytorch_trajectory(monkeypatch, ensemble):
    """The native loops of the CPU step (cpp/src/cpu/md_host.cpp) against the PyTorch operations they replace."""
    from turbomace.md import integrators

    systems = [argon((2, 2, 2), seed=1), argon((2, 2, 1), seed=2)]
    if not isinstance(ensemble, NPT):
        systems.append(cluster())
    kw = {} if isinstance(ensemble, NVE) else {"temperature": 60.0}

    def run():
        out, stats = MD(LJModel(), ensemble=ensemble, timestep=4.0, log_interval=5, seed=3).run(
            systems, steps=60, return_stats=True, **kw)
        assert not any(r.failed for r in out)
        return out, stats

    native, native_stats = run()
    calls = []
    monkeypatch.setattr(integrators, "on_host", lambda t: calls.append(t))
    plain, plain_stats = run()
    assert calls and native_stats.rebuilds == plain_stats.rebuilds
    for x, y in zip(native, plain):
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert np.array_equal(x.atoms.get_velocities(), y.atoms.get_velocities())
        assert x.log.tobytes() == y.log.tobytes()


def test_native_cpu_step_functions_match_pytorch():
    from turbomace import _core
    from turbomace.neighbors import skin_bound, skin_bound_host, skin_reference

    rng = torch.Generator().manual_seed(0)
    randn = lambda *n: torch.randn(n, generator=rng)  # noqa: E731
    for n in (0, 1, 7, 64):
        v, f, x, xi = (randn(n, 3) for _ in range(4))
        im, sigma, mass = randn(n).abs() + 0.1, randn(n, 1).abs(), randn(n).abs() + 0.5
        want = v + f * im[:, None] * 0.3
        _core._md_kick(v.numpy(), f.numpy(), im.numpy(), 0.3)
        assert torch.equal(v, want)
        want = x + v * 0.7
        _core._md_drift(x.numpy(), v.numpy(), 0.7)
        assert torch.equal(x, want)
        want = v * 0.9 + xi * sigma
        _core._md_ou(v.numpy(), 0.9, sigma.numpy(), xi.numpy())
        assert torch.equal(v, want)
        system = torch.sort(torch.randint(0, 3, (n,), generator=rng)).values
        total = torch.zeros(3).index_add_(0, system, mass).clamp_min(1.0)
        for mask in (None, torch.tensor([1.0, 0.0, 1.0])):
            p = torch.zeros(3, 3).index_add_(0, system, mass[:, None] * v)
            p = p if mask is None else p * mask[:, None]
            want = v - (p / total[:, None])[system]
            _core._md_remove_com(v.numpy(), mass.numpy(), system.numpy(), total.numpy(),
                                 None if mask is None else mask.numpy())
            assert torch.equal(v, want)
        top = torch.linalg.vector_norm(x - v, dim=1).amax().item() if n else 0.0
        assert _core._md_max_norm(x.numpy(), v.numpy()) == pytest.approx(top, rel=4e-16, abs=0)
        assert _core._md_all_finite(x.numpy())
    for bad in (float("nan"), float("inf"), -float("inf")):
        x = randn(9, 3)
        x[4, 1] = bad
        assert not _core._md_all_finite(x.numpy())
        assert np.isnan(_core._md_max_norm(x.numpy())) if np.isnan(bad) else _core._md_max_norm(x.numpy()) == np.inf
    with pytest.raises(TypeError):  # never a converted copy of an array written in place
        _core._md_drift(randn(6, 3)[::2].numpy(), randn(3, 3).numpy(), 1.0)
    with pytest.raises(ValueError):
        _core._md_drift(randn(6, 3).numpy(), randn(3, 3).numpy(), 1.0)
    with pytest.raises(IndexError):
        _core._md_remove_com(randn(2, 3).numpy(), np.ones(2), np.array([0, 5]), np.ones(1), None)

    for at, fixed in ((argon((2, 2, 2)), True), (argon((2, 2, 2)), False), (cluster(), True)):
        pos, cell = torch.as_tensor(at.positions), torch.as_tensor(np.array(at.cell))[None]
        pbc, system = torch.as_tensor(at.pbc)[None], torch.zeros(len(at), dtype=torch.int64)
        ref = skin_reference(pos, cell, pbc, system)
        for _ in range(3):
            pos = pos + 0.01 * randn(len(at), 3)
            assert skin_bound_host(pos, cell, ref, 6.0, fixed) == pytest.approx(
                float(skin_bound(pos, cell, ref, 6.0, fixed)), rel=1e-15, abs=0)


def test_nve_conserves_energy_and_error_scales_with_dt_squared():
    at = argon((3, 3, 3), temperature=60)
    fluct = {}
    for dt in (2.0, 4.0):
        r = MD(LJModel(), ensemble=NVE(), timestep=dt, log_interval=1).run([at], steps=int(2000 / dt))[0]
        total = (r.log["energy"] + r.log["kinetic"]) / len(at)
        assert abs(total[-1] - total[0]) < 2e-5
        fluct[dt] = total.std()
    assert 3.0 < fluct[4.0] / fluct[2.0] < 5.0  # second-order integrator


def test_pressure_and_stress_match_ase():
    """The logged pressure includes the kinetic term (ASE's include_ideal_gas); the returned stress
    is the potential stress."""
    at = argon((2, 2, 2))
    ref = ase_nve(at, 2.0, 50)
    r = MD(LJModel(), ensemble=NVE(), timestep=2.0, log_interval=50).run([at], steps=50)[0]
    p_ref = -np.trace(ref.get_stress(voigt=False, include_ideal_gas=True)) / 3 / units.GPa
    assert abs(r.log["pressure"][-1] - p_ref) < 1e-8
    assert np.allclose(r.atoms.get_stress(), ref.get_stress(), atol=1e-12)
    assert abs(r.log["temperature"][-1] - ref.get_temperature() * 3 * len(at) / (3 * len(at) - 3)) < 1e-8


# ---------------------------------------------------------------- batching and neighbour lists

def test_batched_equals_one_at_a_time_and_keeps_order():
    structures = [argon((2, 2, 2), seed=1), cluster(2), argon((3, 2, 2), seed=3), argon((2, 2, 2), seed=4)]
    for ens in (NVE(),):
        one = MD(LJModel(), ensemble=ens, timestep=2.0, max_systems=1).run(structures, steps=100)
        many, st = MD(LJModel(), ensemble=ens, timestep=2.0).run(structures, steps=100, return_stats=True)
        assert st.batches == 1 and st.batch_atoms == [sum(len(a) for a in structures)]
        for a, x, y in zip(structures, one, many):
            assert x.atoms.get_chemical_formula() == a.get_chemical_formula()
            assert np.abs(x.atoms.positions - y.atoms.positions).max() < 1e-12
            assert abs(x.energy - y.energy) < 1e-10


def test_atom_budget_splits_into_batches():
    structures = [argon((2, 2, 2), seed=s) for s in range(5)]  # 32 atoms each
    ref = MD(LJModel(), ensemble=NVE()).run(structures, steps=20)
    out, st = MD(LJModel(), ensemble=NVE(), max_atoms=70).run(structures, steps=20, return_stats=True)
    assert st.batch_atoms == [64, 64, 32]
    for x, y in zip(out, ref):
        assert np.abs(x.atoms.positions - y.atoms.positions).max() < 1e-12


def test_reused_neighbour_list_gives_the_rebuilt_trajectory():
    """Skin reuse never misses a pair: the same trajectory as rebuilding every step."""
    at = argon((2, 2, 2), temperature=150)
    a, sa = MD(LJModel(), ensemble=NVE(), timestep=4.0, skin=0.3).run([at], steps=300, return_stats=True)
    b, sb = MD(LJModel(), ensemble=NVE(), timestep=4.0, skin=0.0).run([at], steps=300, return_stats=True)
    assert sa.rebuilds < sb.rebuilds == 301
    assert np.abs(a[0].atoms.positions - b[0].atoms.positions).max() < 1e-9


def test_one_host_sync_per_step():
    _, st = MD(LJModel(), ensemble=NVT(Langevin()), log_interval=10).run([argon(), argon(seed=1)], steps=50, return_stats=True)
    assert st.steps == 50 and st.host_syncs == 50 + 1  # one per step, one to return the results


# ---------------------------------------------------------------- thermostats

def _kinetic_samples(ensemble):
    T, n_rep = 60.0, 16
    structures = [argon((2, 2, 2), temperature=T, seed=s) for s in range(n_rep)]
    res = MD(LJModel(), ensemble=ensemble, timestep=4.0, log_interval=10, seed=7).run(structures, temperature=T, steps=2000)
    k = np.concatenate([r.log["kinetic"][r.log["step"] >= 500] for r in res])
    return k, units.kB * T, 3 * len(structures[0]) - 3


def test_bussi_samples_the_canonical_kinetic_energy():
    """Kinetic energy is Gamma(dof/2, kT): mean dof kT/2, variance dof (kT)^2/2. (Langevin's O step: G-JF is BAOAB with
    the Pade friction factor, test_md_gjf.py, whose harmonic sampling is checked there.)"""
    k, kt, dof = _kinetic_samples(NVT(Bussi(tau=100.0)))
    assert abs(k.mean() / (0.5 * dof * kt) - 1) < 0.03
    assert abs(k.var() / (0.5 * dof * kt * kt) - 1) < 0.25


def test_per_structure_temperatures_and_seeded_initial_velocities():
    plain = bulk("Ar", "fcc", a=5.26, cubic=True) * (2, 2, 2)  # no velocities: Maxwell-Boltzmann
    res = MD(LJModel(), ensemble=NVT(Bussi(tau=50.0)), timestep=4.0, seed=3, log_interval=10).run([plain, plain.copy()], temperature=[30.0, 120.0], steps=600)
    t = [r.log["temperature"][r.log["step"] >= 200].mean() for r in res]
    assert 20 < t[0] < 40 and 90 < t[1] < 150
    again = MD(LJModel(), ensemble=NVE(), seed=3).run([plain], temperature=30.0, steps=0)[0]
    v = again.atoms.get_velocities()
    assert np.allclose(v, MD(LJModel(), ensemble=NVE(), seed=3).run([plain], temperature=30.0, steps=0)[0]
                       .atoms.get_velocities())
    assert np.abs((plain.get_masses()[:, None] * v).sum(0)).max() < 1e-12  # centre of mass at rest


# ---------------------------------------------------------------- outputs, guards, arguments

def test_logs_trajectory_and_callback():
    seen = []
    r = MD(LJModel(), ensemble=NVE(), log_interval=10, trajectory_interval=5).run([argon()], steps=25, callback=lambda f: seen.append((f.step, f.indices, f.temperature.copy())))[0]
    assert r.log.dtype == LOG_DTYPE and r.log["step"].tolist() == [0, 10, 20, 25]
    assert r.trajectory.shape == (5, 32, 3) and r.trajectory_steps.tolist() == [5, 10, 15, 20, 25]
    assert np.allclose(r.trajectory[-1], r.atoms.positions)
    assert [s for s, _, _ in seen] == [0, 10, 20, 25] and seen[0][1] == [0]
    assert np.allclose([t[0] for _, _, t in seen], r.log["temperature"])


def test_non_finite_structures_fail_alone():
    good = [argon(seed=1), argon(seed=2)]
    bad = argon(seed=3)
    bad.numbers[0] = 36  # the model returns NaN for systems containing Kr
    ref = MD(LJModel(), ensemble=NVE()).run(good, steps=30)
    out = MD(LJModel(nan_element=36), ensemble=NVE()).run([good[0], bad, good[1]], steps=30)
    assert out[1].failed and np.isnan(out[1].energy)
    assert np.allclose(out[1].atoms.positions, bad.positions)
    for x, y in zip([out[0], out[2]], ref):
        assert not x.failed and np.abs(x.atoms.positions - y.atoms.positions).max() < 1e-12


def test_single_structure_gives_a_single_result():
    """Like TurboMACE.compute, md accepts one ase.Atoms and returns one result, the same as in a list."""
    from turbomace.md import MDResult

    at = argon()
    one, st = MD(LJModel(), ensemble=NVE()).run(at, steps=10, return_stats=True)
    listed = MD(LJModel(), ensemble=NVE()).run([at], steps=10)
    assert isinstance(one, MDResult) and st.steps == 10
    assert np.array_equal(one.atoms.positions, listed[0].atoms.positions) and one.energy == listed[0].energy


def test_non_finite_input_is_rejected():
    at = argon()
    v = at.get_velocities()
    v[0, 0] = np.nan
    at.set_velocities(v)
    with pytest.raises(ValueError, match="structure 1: non-finite"):
        MD(LJModel(), ensemble=NVE()).run([argon(seed=1), at], steps=1)


@pytest.mark.parametrize("kw", [dict(ensemble="npt"), dict(ensemble=Langevin()), dict(timestep=0), dict(steps=-1),
                                dict(temperature=-5), dict(temperature=[300, 300, 300]), dict(skin=-0.1),
                                dict(log_interval=0), dict(trajectory_interval=float("nan"))])
def test_argument_checks(kw):
    with pytest.raises(ValueError):
        MD._run_with_options([argon(), argon(seed=1)], LJModel(), **kw)


# ---------------------------------------------------------------- real engines

@pytest.fixture(scope="module")
def synthetic():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


def test_engine_matches_ase_with_turbomace_calculator(synthetic):
    """With a MACE engine: the same trajectory as ASE's VelocityVerlet driving the ASE calculator."""
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    tm = load(synthetic, radial="exact")
    structures = sample_structures()
    for a in structures:
        MaxwellBoltzmannDistribution(a, temperature_K=300, rng=np.random.default_rng(0))
        Stationary(a)
    res = MD(tm, ensemble=NVE(), timestep=0.5).run(structures, steps=20)
    for a, r in zip(structures, res):
        ref = a.copy()
        ref.calc = TurboMACECalculator(tm)
        VelocityVerlet(ref, timestep=0.5 * units.fs).run(20)
        assert np.abs(r.atoms.positions - ref.positions).max() < 1e-9
        assert abs(r.energy - ref.get_potential_energy()) < 1e-8


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_partial_pbc_singular_cells_run(synthetic, precision):
    """Slabs and wires whose cell is singular along their open directions (ASE's ``[a, b, 0]``) run, in a batch
    with a crystal, with trajectories bit for bit those of the same structures with the search's frame written out;
    the pressure is NaN (not periodic in all three directions), as for any slab."""
    from support.helpers import open_cell_cases, sample_structures
    from turbomace import load

    tm = load(synthetic, radial="exact", precision=precision)
    cases = open_cell_cases()
    runs = []
    for which in (0, 1):
        structures = [sample_structures()[0]] + [c[which].copy() for c in cases.values()]
        md = MD(tm, ensemble=NVT(Langevin(0.02)), timestep=0.5, seed=3, noise="hash", log_interval=5)
        runs.append(md.run(structures, temperature=300.0, steps=10))
    for bad, frame in zip(*runs):
        assert not bad.failed and bad.steps == 10
        assert np.array_equal(bad.atoms.positions, frame.atoms.positions)
        assert np.array_equal(bad.atoms.get_velocities(), frame.atoms.get_velocities())
        assert bad.energy == frame.energy
    assert all(np.isnan(r.log["pressure"]).all() for r in runs[0][1:])


@pytest.mark.cuda
@requires_cuda
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA CUDA skin path")
def test_cuda_md_fixed_cell_rebuild_anchors(synthetic, monkeypatch):
    """Each rebuild must take a fresh Cartesian snapshot and reject a changed trial cell."""
    from support.helpers import sample_structures
    from turbomace import _driver_graph, load
    from turbomace.neighbors import skin_bound

    original = _driver_graph.skin_reference
    modes = []

    def check(pos, cell, *args, **kwargs):
        ref = original(pos, cell, *args, **kwargs)
        modes.append(ref["mode"])
        if ref["mode"] == "cell_must_match":
            assert ref["pos"].data_ptr() != pos.data_ptr()
            assert torch.equal(ref["pos"], pos)
            assert skin_bound(pos, cell, ref, 6.0).item() == 0
            assert torch.isinf(skin_bound(pos, cell * 1.01, ref, 6.0)).item()
        return ref

    monkeypatch.setattr(_driver_graph, "skin_reference", check)
    atoms = next(a for a in sample_structures() if a.pbc.all())
    model = load(synthetic, device="cuda")
    for enabled, mode in (("1", "cell_must_match"), ("0", "strain")):
        modes.clear()
        monkeypatch.setenv("TM_MD_REBUILD_CACHE", enabled)
        md = MD(model, ensemble=NVE(), timestep=1.0, skin=0.1, seed=2)
        result = md.run(atoms.copy(), steps=20, temperature=600)
        assert not result.failed
        assert len(modes) > 1 and set(modes) == {mode}


@pytest.mark.cuda
@requires_cuda
def test_cuda_matches_cpu_and_syncs_less_than_once_per_step(synthetic):
    from support.helpers import sample_structures
    from turbomace import load

    structures = [a for a in sample_structures() if a.pbc.all()]
    cpu = MD(load(synthetic), ensemble=NVE(), timestep=0.5).run(structures, steps=20, temperature=300)
    gpu, st = MD(load(synthetic, device="cuda"), ensemble=NVE(), timestep=0.5).run(structures, steps=20, temperature=300, return_stats=True)
    assert st.host_syncs < st.steps  # speculative chunks (TM_MD_SYNC, default 16 on CUDA)
    for x, y in zip(cpu, gpu):
        assert np.abs(x.atoms.positions - y.atoms.positions).max() < 1e-8
        assert abs(x.energy - y.energy) / len(x.atoms) < 1e-8


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_speculative_chunks_are_bit_identical(synthetic, monkeypatch, precision):
    """TM_MD_SYNC (W4): chunks with rebuilds inside them (a small skin), undone and replayed, give the trajectory of
    one sync per step bit for bit on the CUDA engine (graph replay included); the forces do not depend on whether the
    virial is requested (the driver asks for it on every step on CUDA)."""
    from support.helpers import sample_structures
    from turbomace import load

    structures = [a for a in sample_structures() if a.pbc.all()]
    import turbomace.md.driver as drv

    tm = load(synthetic, device="cuda", precision=precision)
    monkeypatch.setattr(drv, "_plan_chunk", lambda last, step, bound, vmax, cfg:  # every chunk as long as allowed
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    kw = dict(ensemble=NVT(Langevin(0.05)), timestep=1.0, steps=80, temperature=600, skin=0.3, log_interval=6,
              trajectory_interval=10, seed=4, return_stats=True)
    runs = {}
    for n in (1, 16):
        monkeypatch.setenv("TM_MD_SYNC", str(n))
        runs[n] = MD._run_with_options(structures, tm, **kw)
    (a, sa), (b, sb) = runs[1], runs[16]
    assert sb.replays > 0 and 1 < sa.rebuilds == sb.rebuilds
    for x, y in zip(a, b):
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert np.array_equal(x.atoms.get_velocities(), y.atoms.get_velocities())
        assert x.log.tobytes() == y.log.tobytes() and np.array_equal(x.trajectory, y.trajectory)
    at = structures[0]
    dev = torch.device("cuda")
    pos = torch.as_tensor(at.positions, dtype=torch.float64, device=dev)
    from turbomace.neighbors import batched_neighbor_list
    cell = torch.as_tensor(at.cell.array[None], dtype=torch.float64, device=dev)
    system = torch.zeros(len(at), dtype=torch.int64, device=dev)
    snd, rcv, _, sh = batched_neighbor_list(pos, cell, torch.ones((1, 3), dtype=torch.bool, device=dev), tm.r_max,
                                            system, 1, compact=True)
    species = torch.as_tensor(tm.species_of(at.numbers), device=dev)
    tm.prepare_graph(species, system.to(torch.int32), snd, rcv, sh.to(torch.int32).contiguous(), 1, 987654)
    out = [tm.compute_torch(pos, species, system.to(torch.int32), None, None, None, 1, 987654, virial=v, cells=cell)
           for v in (False, True, False, True, True, False)]  # direct calls, captures and replays
    for o in out[1:]:
        assert torch.equal(o["forces"], out[0]["forces"]) and torch.equal(o["energy"], out[0]["energy"])


@pytest.mark.cuda
@requires_cuda
def test_cuda_trajectories_repeat_bit_for_bit(synthetic):
    """Two identical batched NpT runs on CUDA give the same trajectory bit for bit: the per-system sums (kinetic
    energy, centre-of-mass momentum, thermostat and barostat terms) have a fixed order (turbomace._segsum; with
    index_add_'s atomics they changed in the last bits from run to run)."""
    from turbomace import load

    rng = np.random.default_rng(2)
    structures = []
    for k in range(12):
        a = bulk("C", "diamond", a=3.6, cubic=True) * [(1, 1, 1), (2, 1, 1), (2, 2, 1)][k % 3]
        a.set_atomic_numbers(rng.choice((1, 6, 8), size=len(a)))
        a.rattle(0.05, seed=k)
        structures.append(a)
    tm = load(synthetic, device="cuda")
    ens = NPT(Langevin(0.05), CRescale(tau=100))
    runs = [MD(tm, ensemble=ens, timestep=0.5, log_interval=5, seed=7).run([a.copy() for a in structures], steps=60, temperature=800) for _ in range(2)]
    for x, y in zip(*runs):
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert np.array_equal(x.atoms.get_velocities(), y.atoms.get_velocities())
        assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array)
        assert x.log.tobytes() == y.log.tobytes()


@pytest.mark.slow
def test_foundation_model_conserves_energy():
    """MACE-MP-0 medium (TM_QUAL_CHECKPOINT): NVE drift below 1e-4 eV/atom over 1 ps of hot silicon."""
    import os

    from turbomace import load
    from turbomace.export.mace_export import export_model

    path = os.environ.get("TM_QUAL_CHECKPOINT")
    if not path or not os.path.exists(path):
        pytest.skip("set TM_QUAL_CHECKPOINT to a mace-torch model file (for example MACE-MP-0 medium)")
    model = torch.load(path, map_location="cpu", weights_only=False).double().eval()
    tm = load(export_model(model), device="cuda" if torch.cuda.is_available() else "cpu")
    si = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    r = MD(tm, ensemble=NVE(), timestep=1.0, log_interval=10, seed=1).run([si], temperature=600, steps=1000)[0]
    total = (r.log["energy"] + r.log["kinetic"]) / len(si)
    assert not r.failed and abs(total[-1] - total[0]) < 1e-4 and total.std() < 1e-4


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("name,noise", [("langevin", "torch"), ("langevin", "hash"), ("bussi", "hash"), ("andersen", "torch"),
                                        ("andersen", "hash"), ("gjf", "torch"), ("vec", "torch"), ("vec", "hash"),
                                        ("gle", "torch"), ("melchionna", "hash")])
def test_cuda_step_graph_is_bit_identical(synthetic, monkeypatch, name, noise):
    """TM_MD_GRAPH (round 6): the integrator half of the steps of a speculative chunk replayed as CUDA graphs (static
    buffers, a device step counter, the batch's generator registered with the graphs) gives the eager chunk's
    trajectory bit for bit, with rebuilds, undone chunks, logs and frames inside the chunks. Langevin runs the
    fused kernels (and the torch kernels with TM_MD_FUSED=0). Bussi and Andersen act at the end of a step, so its first
    half is fused with them too, while the others change it and keep the torch kernels. The integrator state is float64
    whatever the engine's precision."""
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.md import GJF, GLE, Andersen, MelchionnaThermostat, VECLangevin

    structures = [a for a in sample_structures() if a.pbc.all()]
    import turbomace.md.driver as drv

    tm = load(synthetic, device="cuda", precision="fp64")
    monkeypatch.setattr(drv, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    ens = NVT({"langevin": lambda: Langevin(0.05), "bussi": lambda: Bussi(50.0), "andersen": lambda: Andersen(0.05),
               "gjf": lambda: GJF(0.05), "vec": lambda: VECLangevin(0.05), "melchionna": lambda: MelchionnaThermostat(50.0),
               "gle": lambda: GLE([[0.05, 0.1], [-0.1, 0.05]], np.eye(2) * 600.0, 600.0)}[name]())
    kw = dict(ensemble=ens, timestep=1.0, steps=80, temperature=600, skin=0.3, log_interval=6,
              trajectory_interval=10, seed=4, noise=noise, return_stats=True)
    from turbomace.md._stepgraph import StepGraph

    runs, fused, choose = {}, [], StepGraph._init_fused
    monkeypatch.setattr(StepGraph, "_init_fused", lambda graph, *a: choose(graph, *a) or fused.append(graph.fused_pre))
    monkeypatch.setenv("TM_MD_SYNC", "16")
    # eager chunks; the graphs; the graphs with eager single steps (TM_MD_GRAPH_SINGLE=0); without the rebuild caches
    # (TM_MD_REBUILD_CACHE=0); without the engine's static IO (TM_STATIC_IO=0); with the torch kernels instead of the fused
    # integrator kernels (TM_MD_FUSED=0); with every chunk checked before its last evaluation (TM_MD_OVERLAP=0)
    for name_, env in (("0", {"TM_MD_GRAPH": "0"}), ("1", {}), ("nosingle", {"TM_MD_GRAPH_SINGLE": "0"}),
                       ("nocache", {"TM_MD_REBUILD_CACHE": "0"}), ("nostatic", {"TM_STATIC_IO": "0"}), ("nofused", {"TM_MD_FUSED": "0"}),
                       ("nooverlap", {"TM_MD_OVERLAP": "0"})):
        for k_ in ("TM_MD_GRAPH", "TM_MD_GRAPH_SINGLE", "TM_MD_REBUILD_CACHE", "TM_STATIC_IO", "TM_MD_FUSED",
                   "TM_MD_OVERLAP"):
            monkeypatch.delenv(k_, raising=False)
        for k_, v_ in env.items():
            monkeypatch.setenv(k_, v_)
        runs[name_] = MD._run_with_options(structures, tm, **kw)
    (a, sa) = runs["0"]
    assert sa.graph_chunks == 0 and any(fused) == (name in ("langevin", "bussi", "andersen"))
    for key in ("1", "nosingle", "nocache", "nostatic", "nofused", "nooverlap"):
        b, sb = runs[key]
        assert sb.graph_chunks > 0 and sb.replays > 0 and 1 < sa.rebuilds == sb.rebuilds
        assert sa.replays == sb.replays and sa.steps == sb.steps
        for x, y in zip(a, b):
            assert np.array_equal(x.atoms.positions, y.atoms.positions)
            assert np.array_equal(x.atoms.get_velocities(), y.atoms.get_velocities())
            assert x.log.tobytes() == y.log.tobytes() and np.array_equal(x.trajectory, y.trajectory)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("reps", [(4, 4, 3), (6, 6, 5)])
def test_cuda_split_langevin_is_bit_identical(synthetic, monkeypatch, reps):
    """One system above the size at which the Langevin half step is split over blocks (384 and 1,440 atoms: SM100,
    every device): the captured, tensor and eager steps and the overlapped check give one trajectory, with rebuilds
    inside planned chunks."""
    from turbomace import load

    at = bulk("C", "diamond", a=3.6, cubic=True) * reps
    tm = load(synthetic, device="cuda", precision="fp64")
    kw = dict(ensemble=NVT(Langevin(0.05)), timestep=1.0, steps=60, temperature=900, skin=0.25, log_interval=7, seed=4,
              return_stats=True)
    monkeypatch.setenv("TM_MD_SYNC", "16")
    runs = {}
    for name, env in (("eager", {"TM_MD_GRAPH": "0"}), ("graph", {}), ("tensor", {"TM_MD_FUSED": "0"}),
                      ("checked", {"TM_MD_OVERLAP": "0"}), ("single", {"TM_MD_SYNC": "1"})):
        with monkeypatch.context() as m:
            for key, value in env.items():
                m.setenv(key, value)
            runs[name] = MD._run_with_options([at], tm, **kw)
    (a,), sa = runs["eager"]
    assert sa.rebuilds > 1 and runs["graph"][1].graph_chunks > 0
    for name in ("graph", "tensor", "checked", "single"):
        (b,), sb = runs[name]
        assert sb.steps == sa.steps and sb.rebuilds == sa.rebuilds, name
        assert np.array_equal(a.atoms.positions, b.atoms.positions), name
        assert np.array_equal(a.atoms.get_velocities(), b.atoms.get_velocities()), name
        assert a.log.tobytes() == b.log.tobytes(), name


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("name", ["crescale", "crescale_hash", "berendsen", "piston", "nhc", "nhc_crescale", "mc",
                                  "crescale_aniso", "berendsen_aniso", "piston_aniso", "mtk_iso", "mtk", "mtk_masked",
                                  "melchionna"])
def test_cuda_step_graph_npt_and_state_bit_identical(synthetic, monkeypatch, name):
    """Step graphs with the cell, volume and components' state as static buffers (snapshotted in the chunk's
    ring) give the eager trajectory bit for bit: NpT with CRescale (fused pre half, the batch generator's noise, and
    hash noise on the torch kernels), the Berendsen barostat, the Langevin piston (state, a pre-step cell move),
    Nose-Hoover chains (state at two stages), the barostats that change the cell's shape, the MTK barostats (state and
    cell moves at three stages), and Monte-Carlo volume moves, whose chunks end before every move step.
    TM_MD_GRAPH_NPT=0 / TM_MD_GRAPH_STATE=0 / TM_MD_MC_CHUNKS=0 keep the eager steps (the reference)."""
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.md import (MTK, BerendsenBarostat, IsotropicMTK, LangevinPiston, MaskedMTK, Melchionna,
                              MelchionnaThermostat, MonteCarloBarostat, NoseHooverChain)

    structures = [a for a in sample_structures() if a.pbc.all()]
    if name == "mtk_masked":  # its axis is orthogonal to the others
        for a in structures:
            a.set_cell(a.cell.lengths(), scale_atoms=True)
    import turbomace.md.driver as drv

    tm = load(synthetic, device="cuda", precision="fp64")
    monkeypatch.setattr(drv, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    ens = {"crescale": NPT(Langevin(0.05), CRescale(pressure=0.1, compressibility=0.3, tau=50)),
           "crescale_hash": NPT(Langevin(0.05), CRescale(pressure=0.1, compressibility=0.3, tau=50)),
           "berendsen": NPT(Bussi(50.0), BerendsenBarostat(pressure=0.1, compressibility=0.3, tau=50)),
           "piston": NPT(Langevin(0.05), LangevinPiston(pressure=0.1, compressibility=0.3, tau=100)),
           "nhc": NVT(NoseHooverChain(tau=30)),
           "nhc_crescale": NPT(NoseHooverChain(tau=30), CRescale(pressure=0.1, compressibility=0.3, tau=50)),
           "crescale_aniso": NPT(Langevin(0.05), CRescale(pressure=0.1, compressibility=0.3, tau=50, anisotropic=True)),
           "berendsen_aniso": NPT(Bussi(50.0), BerendsenBarostat(pressure=0.1, compressibility=0.3, tau=50,
                                                                mode="anisotropic")),
           "piston_aniso": NPT(Langevin(0.05), LangevinPiston(pressure=0.1, compressibility=0.3, tau=100,
                                                              anisotropic=True)),
           "mtk_iso": NPT(NoseHooverChain(tau=30), IsotropicMTK(pressure=0.1, tau=100)),
           "mtk": NPT(NoseHooverChain(tau=30), MTK(pressure=0.1, tau=100)),
           "mtk_masked": NPT(Langevin(0.05), MaskedMTK(pressure=0.1, tau=100)),
           "melchionna": NPT(MelchionnaThermostat(30.0), Melchionna(pressure=0.1, compressibility=0.1, tau=100)),
           "mc": NPT(Langevin(0.05), MonteCarloBarostat(pressure=0.1, interval=7))}[name]
    kw = dict(ensemble=ens, timestep=1.0, steps=60, temperature=600, skin=0.3, log_interval=6,
              trajectory_interval=10, seed=4, noise="hash" if name.endswith("hash") else "torch", return_stats=True)
    monkeypatch.setenv("TM_MD_SYNC", "16")
    off = {"TM_MD_GRAPH_NPT": "0", "TM_MD_GRAPH_STATE": "0", "TM_MD_MC_CHUNKS": "0"}
    runs = {}
    for key, env in (("off", off), ("on", {}), ("nofused", {"TM_MD_FUSED": "0"}),
                     ("nosingle", {"TM_MD_GRAPH_SINGLE": "0"}), ("nooverlap", {"TM_MD_OVERLAP": "0"})):
        for k_ in list(off) + ["TM_MD_FUSED", "TM_MD_GRAPH_SINGLE", "TM_MD_OVERLAP"]:
            monkeypatch.delenv(k_, raising=False)
        for k_, v_ in env.items():
            monkeypatch.setenv(k_, v_)
        runs[key] = MD._run_with_options(structures, tm, **kw)
    a, sa = runs["off"]
    assert sa.graph_chunks == 0
    for key in ("on", "nofused", "nosingle", "nooverlap"):
        b, sb = runs[key]
        assert sb.graph_chunks > 0, key
        if name == "mc":  # the moves were steps alone; the chunks between them speculated
            assert sb.host_syncs < sa.host_syncs
        assert sa.steps == sb.steps and sa.rebuilds == sb.rebuilds
        for x, y in zip(a, b):
            assert np.array_equal(x.atoms.positions, y.atoms.positions), key
            assert np.array_equal(x.atoms.get_velocities(), y.atoms.get_velocities()), key
            assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array), key
            assert x.log.tobytes() == y.log.tobytes() and np.array_equal(x.trajectory, y.trajectory), key


@pytest.mark.cuda
@requires_cuda
def test_cuda_md_counts_only_graph_matches_stored_edges(synthetic, monkeypatch):
    """MD rebuilds with a counts-only graph (``TM_MD_REGEN=1``, W1: no edge arrays, the engine regenerates each tile's
    edges from the search's cell list) follow the trajectory of the stored-edge list (``TM_MD_REGEN=0``) at a fixed
    tile size, rebuilds included, and the engine reports the counts-only graph. With ``TM_REGEN_ONCE=0`` (the edges
    regenerated in every pass) and with its default (materialised once per call)."""
    from support.helpers import regen_cases, regen_env, sample_structures
    from turbomace import load

    structures = [a for a in sample_structures() if a.pbc.all()][:1]
    structures = [structures[0] * (5, 5, 5)]
    runs = {}
    for mode, once in regen_cases():
        regen_env(monkeypatch, mode, once)
        tm = load(synthetic, device="cuda", precision="fp64")
        e = tm.engine
        e.tile_rows, e.keep_tiles, e.lazy_tile_lists, e.regen_edges, e.tile_geometry = 128, 0, 1, 1, 1
        runs[mode, once], st = MD(tm, ensemble=NVT(Langevin(0.05)), timestep=1.0, skin=0.2, log_interval=5, seed=2).run(structures, steps=40, temperature=600, return_stats=True)
        assert st.rebuilds > 1
        if once == "0":
            assert bool(e.memory_report()["graph_counts_only"]) == (mode == "1"), mode
    for case in regen_cases()[1:]:
        for x, y in zip(runs["0", "0"], runs[case]):
            assert np.array_equal(x.atoms.positions, y.atoms.positions)
            assert x.log.tobytes() == y.log.tobytes()


@pytest.mark.cuda
@requires_cuda
def test_cuda_npt_counts_only_graph_matches_stored_edges(synthetic, monkeypatch):
    """The same for NpT (the cell moves, so the rebuilds take a moving cell and the skin rule uses the strain;
    follow-up: only the fixed-cell NVT run was tested): ``TM_MD_REGEN=1`` follows ``TM_MD_REGEN=0`` bit for bit at a
    fixed tile size, with rebuilds."""
    from support.helpers import regen_cases, regen_env, sample_structures
    from turbomace import load
    from turbomace.md import NPT, CRescale

    structures = [a for a in sample_structures() if a.pbc.all()][:1]
    structures = [structures[0] * (5, 5, 5)]
    runs = {}
    for mode, once in regen_cases():
        regen_env(monkeypatch, mode, once)
        tm = load(synthetic, device="cuda", precision="fp64")
        e = tm.engine
        e.tile_rows, e.keep_tiles, e.lazy_tile_lists, e.regen_edges, e.tile_geometry = 128, 0, 1, 1, 1
        runs[mode, once], st = MD(tm, ensemble=NPT(Langevin(0.05), CRescale(pressure=0.05, compressibility=0.3,
                                                                                  tau=50.0)), timestep=1.0, skin=0.2, log_interval=5, seed=2).run(structures, steps=40, temperature=600, return_stats=True)
        assert st.rebuilds > 1
        if once == "0":
            assert bool(e.memory_report()["graph_counts_only"]) == (mode == "1"), mode
    for case in regen_cases()[1:]:
        for x, y in zip(runs["0", "0"], runs[case]):
            assert not x.failed and not y.failed
            assert np.array_equal(x.atoms.positions, y.atoms.positions)
            assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array)
            assert x.log.tobytes() == y.log.tobytes()


@pytest.mark.cuda
@requires_cuda
def test_cuda_md_in_tiles_takes_a_thin_skin(synthetic, monkeypatch):
    """Large batches in tiles with ``skin="auto"`` (``_TILE_SKIN``): more lists, the trajectory of a given width."""
    import turbomace.md.driver as drv
    from support.helpers import sample_structures
    from turbomace import load

    a = next(x for x in sample_structures() if x.pbc.all()) * (4, 4, 4)
    monkeypatch.delenv("TM_MD_SYNC", raising=False)
    monkeypatch.setattr(drv, "_CHECK_ATOMS", len(a))

    def run(skin):
        model = load(synthetic, device="cuda", precision="fp64")
        model.engine.tile_rows = len(a) // 2
        return MD(model, ensemble=NVE(), timestep=1.0, skin=skin, seed=3).run([a], steps=40, temperature=900,
                                                                             return_stats=True)

    (thin,), stats = run("auto")
    (given,), kept = run(0.5)
    assert stats.skin == drv._TILE_SKIN and kept.skin == 0.5
    assert stats.host_syncs >= 40 and kept.rebuilds < stats.rebuilds
    assert np.allclose(thin.atoms.positions, given.atoms.positions, rtol=0, atol=1e-8)


@pytest.mark.cuda
@requires_cuda
def test_cuda_md_chunks_follow_the_free_memory(synthetic, monkeypatch):
    """A speculative chunk keeps a copy of positions, velocities and forces per step (and the step graphs a ring of
    them): ``_snapshot_cap`` limits the chunk length to a quarter of the free memory (16.1M atoms had 1 GiB free and a
    3-step chunk ran out of memory, W1 close-out), and a chunk that still runs out of memory is retried shorter; the
    trajectory is the one of any chunk length."""
    import turbomace.md.driver as drv
    from support.helpers import sample_structures
    from turbomace import load

    structures = [a for a in sample_structures() if a.pbc.all()][:1]
    structures = [structures[0] * (3, 3, 3)]
    n = len(structures[0])
    kw = dict(ensemble=NVT(Langevin(0.05)), timestep=1.0, steps=40, temperature=300, skin=0.5, log_interval=10, seed=2,
              return_stats=True)

    def run():
        return MD._run_with_options(structures, load(synthetic, device="cuda", precision="fp64"), **kw)

    ref, st_ref = run()
    assert st_ref.graph_chunks > 0 and st_ref.host_syncs < st_ref.steps
    for cap in (1, 2):  # free memory for 1 and 2 steps of snapshots
        monkeypatch.setattr(drv, "_free_device_bytes", lambda device, cap=cap: int(72 * n * (4 * cap + 1)))
        got, st = run()
        if cap == 1:  # no speculation: a sync per step, no step graphs
            assert st.graph_chunks == 0 and st.host_syncs >= st.steps
        else:
            assert st.host_syncs < st.steps
        for x, y in zip(ref, got):
            assert np.array_equal(x.atoms.positions, y.atoms.positions)
            assert x.log.tobytes() == y.log.tobytes()
    monkeypatch.undo()
    monkeypatch.setenv("TM_MD_GRAPH", "0")  # the eager chunk (the step graphs' ring has its own size)
    # a chunk that runs out of memory after its third snapshot: shorter chunks, no requeue, the same trajectory
    calls = []
    real = drv.MDStepper.before_forces

    def before_forces(self, b):
        calls.append(1)
        if len(calls) == 6:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")
        return real(self, b)

    monkeypatch.setattr(drv.MDStepper, "before_forces", before_forces)
    got, st = run()
    assert len(calls) > 6 and st.oom_retries == 0
    for x, y in zip(ref, got):
        assert not y.failed
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert x.log.tobytes() == y.log.tobytes()


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("at_call", [1, 6])
def test_cuda_md_single_structure_retries_an_out_of_memory_call(synthetic, monkeypatch, at_call):
    """A batch of one structure that runs out of memory (at its first skin rebuild, with little free memory
    beside the engine's workspace) is not reported failed: the driver frees the workspace and takes the structure again
    from its last completed step, so NpT (thermostat noise and a moving cell) ends bit for bit with an uninterrupted
    run (every ensemble is checked on the CPU in test_md_oom.py). A second out-of-memory error at the same step still
    fails it."""
    from support.helpers import sample_structures
    from turbomace import load

    monkeypatch.setenv("TM_MD_SYNC", "1")  # one evaluation per step (an OOM inside a chunk only shortens the chunks)
    a = [s for s in sample_structures() if s.pbc.all()][0] * (3, 3, 3)
    tm = load(synthetic, device="cuda", precision="fp64")
    config = MD(tm, ensemble=NPT(Langevin(), CRescale()), timestep=1.0, skin=0.1, log_interval=3, seed=2)
    ref = config.run([a], steps=12, temperature=600)[0]
    orig = tm.compute_torch
    calls = {"n": 0, "failing": {at_call}}

    def flaky(*args, **kw):
        calls["n"] += 1
        if calls["n"] in calls["failing"]:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")
        return orig(*args, **kw)

    monkeypatch.setattr(tm, "compute_torch", flaky)
    got, st = config.run([a], steps=12, temperature=600, return_stats=True)
    got = got[0]
    assert st.oom_retries == 1 and not got.failed and got.steps == 12
    assert np.array_equal(got.atoms.positions, ref.atoms.positions)
    assert np.array_equal(got.atoms.get_velocities(), ref.atoms.get_velocities())
    assert np.array_equal(got.atoms.cell.array, ref.atoms.cell.array)
    assert got.log.tobytes() == ref.log.tobytes()
    calls["n"], calls["failing"] = 0, {at_call, at_call + 1}  # the retry of the same step runs out of memory too
    got = config.run([a], steps=12, temperature=600)[0]
    assert got.failed


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graph capture")
def test_native_graph_capture(synthetic, monkeypatch):
    from turbomace.cv import Distance
    from turbomace.md import MovingRestraint, NativeBias
    from support.helpers import sample_structures
    from turbomace import load

    at = next(a for a in sample_structures() if a.pbc.all())
    tm = load(synthetic, device="cuda", precision="fp64")
    md = MD(tm, ensemble=NVE(), skin=1.5, timestep=0.2, log_interval=4, trajectory_interval=4, seed=8)
    kwargs = dict(steps=40, temperature=150.0, return_stats=True)
    monkeypatch.setenv("TM_MD_SYNC", "8")
    monkeypatch.setenv("TM_MD_GRAPH", "1")
    _, plain = md.run(at, **kwargs)
    term = MovingRestraint(Distance(0, 1), [0, 20, 40], [1.0, 1.2, 1.1], [0.12, 0.1, 0.18])
    got, graphed = md.run(at, bias=NativeBias(term), **kwargs)
    assert graphed.graph_chunks == plain.graph_chunks > 0
    assert graphed.host_syncs == plain.host_syncs
    monkeypatch.setenv("TM_MD_GRAPH", "0")
    ref, eager = md.run(at, bias=NativeBias(term), **kwargs)
    assert eager.graph_chunks == 0
    np.testing.assert_array_equal(got.trajectory, ref.trajectory)
    for name in ("bias", "cv", "cv_work", "conserved"):
        np.testing.assert_array_equal(got.log[name], ref.log[name])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graph capture")
def test_umbrella_graph_replay_and_retry(synthetic, monkeypatch):
    import turbomace.md.driver as driver
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.cv import Distance
    from turbomace.md import NativeBias, Restraint

    at = next(a for a in sample_structures() if a.pbc.all() and len(a) >= 2)
    md = MD(load(synthetic, device="cuda", precision="fp64"), ensemble=NVT(Langevin(0.05)),
            timestep=1.0, log_interval=6, skin=0.3, seed=4, noise="hash")
    monkeypatch.setattr(driver, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 16))
    bias = NativeBias(Restraint(Distance(0, 1), [1.1, 1.3], [0.02, 0.05]))
    opts = dict(steps=80, temperature=600, return_stats=True, bias=bias)
    monkeypatch.setenv("TM_MD_GRAPH", "1")
    monkeypatch.setenv("TM_MD_SYNC", "16")
    got, stats = md.run([at, at], **opts)
    assert stats.graph_chunks > 0 and stats.replays > 0
    monkeypatch.setenv("TM_MD_SYNC", "1")
    ref, eager = md.run([at, at], **opts)
    assert stats.host_syncs < eager.host_syncs
    for a, b in zip(got, ref):
        np.testing.assert_array_equal(a.atoms.positions, b.atoms.positions)
        np.testing.assert_array_equal(a.log["bias"], b.log["bias"])


@pytest.mark.cuda
@requires_cuda
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA CUDA graphs")
@pytest.mark.parametrize("motion", ["drift", "rotation"])
def test_cuda_selective_list_reuse(synthetic, monkeypatch, motion):
    """Frequent rebuilds and rolled-back chunks can switch to a tighter list check."""
    from turbomace import load
    from turbomace.md import driver

    class Rotate(CRescale):
        def apply(self, st, stage):
            # A synthetic post-step rotation. No volume or strain change.
            c, s = np.cos(.03), np.sin(.03)
            mat = st.cached("rotation", lambda: torch.tensor(
                [[c, s, 0.], [-s, c, 0.], [0., 0., 1.]], device=st.pos.device, dtype=st.pos.dtype))
            st.pos.copy_(st.pos @ mat)
            st.vel.copy_(st.vel @ mat)
            st.set_cell(st.cell @ mat, st.volume)

    model = load(synthetic, device="cuda", precision="fp64")
    structures = [bulk("C", "diamond", a=3.6, cubic=True) * (n, 2, 2) for n in (2, 3)]
    for at, speed in zip(structures, (.055, -.04)):
        v = np.zeros((len(at), 3))
        if motion == "drift":
            v[:, 0] = speed / units.fs
        at.set_velocities(v)
    ensemble = NVE() if motion == "drift" else NPT(Langevin(0.01), Rotate())
    monkeypatch.setenv("TM_MD_SYNC", "16")
    monkeypatch.delenv("TM_MD_STRETCH", raising=False)
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    monkeypatch.setenv("TM_MD_GRAPH", "1")
    monkeypatch.setenv("TM_MD_GRAPH_NPT", "1")
    seen = []
    old = driver.StepGraph._try_stretch

    def attempt(self, b):
        old(self, b)
        seen.append(self._original_pre is not None)

    monkeypatch.setattr(driver.StepGraph, "_try_stretch", attempt)

    def run():
        return MD(model, ensemble=ensemble, timestep=1., fix_com=False, skin=.4, seed=960).run(
            structures, steps=40, temperature=10., return_stats=True)

    automatic, sa = run()
    assert any(seen)
    seen.clear()
    monkeypatch.setenv("TM_MD_STRETCH", "0")
    control, sb = run()
    assert not any(seen) and sa.rebuilds < sb.rebuilds
    if motion == "rotation":
        assert 2 <= sa.replays < sb.replays
    for a, b in zip(automatic, control):
        assert not a.failed and not b.failed
        np.testing.assert_allclose(a.atoms.positions, b.atoms.positions, atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(a.energy, b.energy, atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(a.atoms.get_forces(), b.atoms.get_forces(), atol=1.e-9, rtol=0.)

    if motion == "drift":
        monkeypatch.delenv("TM_MD_STRETCH")
        monkeypatch.setenv("TM_DETERMINISTIC", "1")
        run()
        assert not any(seen)
        monkeypatch.delenv("TM_DETERMINISTIC")
        structures[0].pbc = (True, False, True)
        run()
        assert not any(seen)
