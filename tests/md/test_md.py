"""Batched molecular dynamics (turbomace.md): integrators, batching, neighbour-list reuse, sampling.

The integrators are checked against ASE's MD classes used as black boxes (velocity Verlet must agree
step for step) and against the canonical distribution (Langevin, Bussi). Most tests use the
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
from turbomace.md import LOG_DTYPE, NPT, NVE, NVT, Bussi, CRescale, Langevin, md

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
    r = md([at], LJModel(), ensemble=NVE(), timestep=2.0, steps=200)[0]
    assert not r.failed and r.steps == 200
    assert np.abs(r.atoms.positions - ref.positions).max() < 1e-10
    assert np.abs(r.atoms.get_velocities() - ref.get_velocities()).max() < 1e-10
    assert abs(r.energy - ref.get_potential_energy()) < 1e-10
    assert np.allclose(r.atoms.get_forces(), ref.get_forces(), atol=1e-10)


def test_nve_conserves_energy_and_error_scales_with_dt_squared():
    at = argon((3, 3, 3), temperature=60)
    fluct = {}
    for dt in (2.0, 4.0):
        r = md([at], LJModel(), ensemble=NVE(), timestep=dt, steps=int(2000 / dt), log_interval=1)[0]
        total = (r.log["energy"] + r.log["kinetic"]) / len(at)
        assert abs(total[-1] - total[0]) < 2e-5
        fluct[dt] = total.std()
    assert 3.0 < fluct[4.0] / fluct[2.0] < 5.0  # second-order integrator


def test_pressure_and_stress_match_ase():
    """The logged pressure includes the kinetic term (ASE's include_ideal_gas); the returned stress
    is the potential stress."""
    at = argon((2, 2, 2))
    ref = ase_nve(at, 2.0, 50)
    r = md([at], LJModel(), ensemble=NVE(), timestep=2.0, steps=50, log_interval=50)[0]
    p_ref = -np.trace(ref.get_stress(voigt=False, include_ideal_gas=True)) / 3 / units.GPa
    assert abs(r.log["pressure"][-1] - p_ref) < 1e-8
    assert np.allclose(r.atoms.get_stress(), ref.get_stress(), atol=1e-12)
    assert abs(r.log["temperature"][-1] - ref.get_temperature() * 3 * len(at) / (3 * len(at) - 3)) < 1e-8


# ---------------------------------------------------------------- batching and neighbour lists

def test_batched_equals_one_at_a_time_and_keeps_order():
    structures = [argon((2, 2, 2), seed=1), cluster(2), argon((3, 2, 2), seed=3), argon((2, 2, 2), seed=4)]
    for ens in (NVE(),):
        one = md(structures, LJModel(), ensemble=ens, timestep=2.0, steps=100, max_systems=1)
        many, st = md(structures, LJModel(), ensemble=ens, timestep=2.0, steps=100, return_stats=True)
        assert st.batches == 1 and st.batch_atoms == [sum(len(a) for a in structures)]
        for a, x, y in zip(structures, one, many):
            assert x.atoms.get_chemical_formula() == a.get_chemical_formula()
            assert np.abs(x.atoms.positions - y.atoms.positions).max() < 1e-12
            assert abs(x.energy - y.energy) < 1e-10


def test_atom_budget_splits_into_batches():
    structures = [argon((2, 2, 2), seed=s) for s in range(5)]  # 32 atoms each
    ref = md(structures, LJModel(), ensemble=NVE(), steps=20)
    out, st = md(structures, LJModel(), ensemble=NVE(), steps=20, max_atoms=70, return_stats=True)
    assert st.batch_atoms == [64, 64, 32]
    for x, y in zip(out, ref):
        assert np.abs(x.atoms.positions - y.atoms.positions).max() < 1e-12


def test_reused_neighbour_list_gives_the_rebuilt_trajectory():
    """Skin reuse never misses a pair: the same trajectory as rebuilding every step."""
    at = argon((2, 2, 2), temperature=150)
    a, sa = md([at], LJModel(), ensemble=NVE(), timestep=4.0, steps=300, skin=0.3, return_stats=True)
    b, sb = md([at], LJModel(), ensemble=NVE(), timestep=4.0, steps=300, skin=0.0, return_stats=True)
    assert sa.rebuilds < sb.rebuilds == 301
    assert np.abs(a[0].atoms.positions - b[0].atoms.positions).max() < 1e-9


def test_one_host_sync_per_step():
    _, st = md([argon(), argon(seed=1)], LJModel(), ensemble=NVT(Langevin()), steps=50, log_interval=10,
               return_stats=True)
    assert st.steps == 50 and st.host_syncs == 50 + 1  # one per step, one to return the results


# ---------------------------------------------------------------- thermostats

def _kinetic_samples(ensemble):
    T, n_rep = 60.0, 16
    structures = [argon((2, 2, 2), temperature=T, seed=s) for s in range(n_rep)]
    res = md(structures, LJModel(), ensemble=ensemble, temperature=T, timestep=4.0, steps=2000,
             log_interval=10, seed=7)
    k = np.concatenate([r.log["kinetic"][r.log["step"] >= 500] for r in res])
    return k, units.kB * T, 3 * len(structures[0]) - 3


@pytest.mark.parametrize("thermostat", [Langevin(friction=0.02), Bussi(tau=100.0)])
def test_thermostats_sample_the_canonical_kinetic_energy(thermostat):
    """Kinetic energy is Gamma(dof/2, kT): mean dof kT/2, variance dof (kT)^2/2."""
    k, kt, dof = _kinetic_samples(NVT(thermostat))
    assert abs(k.mean() / (0.5 * dof * kt) - 1) < 0.03
    assert abs(k.var() / (0.5 * dof * kt * kt) - 1) < 0.25


def test_per_structure_temperatures_and_seeded_initial_velocities():
    plain = bulk("Ar", "fcc", a=5.26, cubic=True) * (2, 2, 2)  # no velocities: Maxwell-Boltzmann
    res = md([plain, plain.copy()], LJModel(), ensemble=NVT(Bussi(tau=50.0)), temperature=[30.0, 120.0],
             steps=600, timestep=4.0, seed=3, log_interval=10)
    t = [r.log["temperature"][r.log["step"] >= 200].mean() for r in res]
    assert 20 < t[0] < 40 and 90 < t[1] < 150
    again = md([plain], LJModel(), ensemble=NVE(), temperature=30.0, steps=0, seed=3)[0]
    v = again.atoms.get_velocities()
    assert np.allclose(v, md([plain], LJModel(), ensemble=NVE(), temperature=30.0, steps=0, seed=3)[0]
                       .atoms.get_velocities())
    assert np.abs((plain.get_masses()[:, None] * v).sum(0)).max() < 1e-12  # centre of mass at rest


# ---------------------------------------------------------------- outputs, guards, arguments

def test_logs_trajectory_and_callback():
    seen = []
    r = md([argon()], LJModel(), ensemble=NVE(), steps=25, log_interval=10, trajectory_interval=5,
           callback=lambda f: seen.append((f.step, f.indices, f.temperature.copy())))[0]
    assert r.log.dtype == LOG_DTYPE and r.log["step"].tolist() == [0, 10, 20, 25]
    assert r.trajectory.shape == (5, 32, 3) and r.trajectory_steps.tolist() == [5, 10, 15, 20, 25]
    assert np.allclose(r.trajectory[-1], r.atoms.positions)
    assert [s for s, _, _ in seen] == [0, 10, 20, 25] and seen[0][1] == [0]
    assert np.allclose([t[0] for _, _, t in seen], r.log["temperature"])


def test_non_finite_structures_fail_alone():
    good = [argon(seed=1), argon(seed=2)]
    bad = argon(seed=3)
    bad.numbers[0] = 36  # the model returns NaN for systems containing Kr
    ref = md(good, LJModel(), ensemble=NVE(), steps=30)
    out = md([good[0], bad, good[1]], LJModel(nan_element=36), ensemble=NVE(), steps=30)
    assert out[1].failed and np.isnan(out[1].energy)
    assert np.allclose(out[1].atoms.positions, bad.positions)
    for x, y in zip([out[0], out[2]], ref):
        assert not x.failed and np.abs(x.atoms.positions - y.atoms.positions).max() < 1e-12


def test_single_structure_gives_a_single_result():
    """Like TurboMACE.compute, md accepts one ase.Atoms and returns one result, the same as in a list."""
    from turbomace.md import MDResult

    at = argon()
    one, st = md(at, LJModel(), ensemble=NVE(), steps=10, return_stats=True)
    listed = md([at], LJModel(), ensemble=NVE(), steps=10)
    assert isinstance(one, MDResult) and st.steps == 10
    assert np.array_equal(one.atoms.positions, listed[0].atoms.positions) and one.energy == listed[0].energy


def test_non_finite_input_is_rejected():
    at = argon()
    v = at.get_velocities()
    v[0, 0] = np.nan
    at.set_velocities(v)
    with pytest.raises(ValueError, match="structure 1: non-finite"):
        md([argon(seed=1), at], LJModel(), ensemble=NVE(), steps=1)


@pytest.mark.parametrize("kw", [dict(ensemble="npt"), dict(ensemble="nvt_langevin"), dict(ensemble=Langevin()),
                                dict(timestep=0), dict(steps=-1), dict(temperature=-5),
                                dict(temperature=[300, 300, 300]), dict(skin=-0.1), dict(log_interval=0),
                                dict(trajectory_interval=-1)])
def test_argument_checks(kw):
    with pytest.raises(ValueError):
        md([argon(), argon(seed=1)], LJModel(), **kw)


@pytest.mark.parametrize("name", ["friction", "tau", "pressure", "compressibility", "tau_p", "barostat"])
def test_removed_keywords(name):
    """The thermostat and barostat keywords moved into their classes (#48)."""
    with pytest.raises(TypeError):
        md([argon()], LJModel(), steps=1, **{name: 1.0})


# ---------------------------------------------------------------- real engines

@pytest.fixture(scope="module")
def synthetic():
    from support.helpers import make_model
    from turbomace import load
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
    res = md(structures, tm, ensemble=NVE(), timestep=0.5, steps=20)
    for a, r in zip(structures, res):
        ref = a.copy()
        ref.calc = TurboMACECalculator(tm)
        VelocityVerlet(ref, timestep=0.5 * units.fs).run(20)
        assert np.abs(r.atoms.positions - ref.positions).max() < 1e-9
        assert abs(r.energy - ref.get_potential_energy()) < 1e-8


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_cpu_and_syncs_at_most_once_per_step(synthetic, monkeypatch):
    from support.helpers import sample_structures
    from turbomace import load

    structures = [a for a in sample_structures() if a.pbc.all()]
    cpu = md(structures, load(synthetic), ensemble=NVE(), timestep=0.5, steps=20, temperature=300)
    gpu, st = md(structures, load(synthetic, device="cuda"), ensemble=NVE(), timestep=0.5, steps=20,
                 temperature=300, return_stats=True)
    assert st.host_syncs < st.steps  # speculative chunks (TM_MD_SYNC, default 16 on CUDA)
    monkeypatch.setenv("TM_MD_SYNC", "1")
    gpu1, st1 = md(structures, load(synthetic, device="cuda"), ensemble=NVE(), timestep=0.5, steps=20,
                   temperature=300, return_stats=True)
    assert st1.host_syncs == st1.steps + 1
    for x, y, z in zip(cpu, gpu, gpu1):
        assert np.abs(x.atoms.positions - y.atoms.positions).max() < 1e-8
        assert abs(x.energy - y.energy) / len(x.atoms) < 1e-8
        assert np.array_equal(y.atoms.positions, z.atoms.positions) and y.log.tobytes() == z.log.tobytes()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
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
        runs[n] = md(structures, tm, **kw)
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
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_trajectories_repeat_bit_for_bit(synthetic):
    """Two identical batched MD runs on CUDA give the same trajectory bit for bit: the per-system sums (kinetic
    energy, centre-of-mass momentum, thermostat and barostat terms) have a fixed order (turbomace._segsum; with
    index_add_'s atomics they changed in the last bits from run to run)."""
    from turbomace import load
    from turbomace.md import NPT, CRescale, NoseHooverChain

    rng = np.random.default_rng(2)
    structures = []
    for k in range(12):
        a = bulk("C", "diamond", a=3.6, cubic=True) * [(1, 1, 1), (2, 1, 1), (2, 2, 1)][k % 3]
        a.set_atomic_numbers(rng.choice((1, 6, 8), size=len(a)))
        a.rattle(0.05, seed=k)
        structures.append(a)
    tm = load(synthetic, device="cuda")
    for ens in (NVT(Bussi(tau=20)), NVT(NoseHooverChain(tau=20)), NPT(Langevin(0.05), CRescale(tau=100))):
        runs = [md([a.copy() for a in structures], tm, ensemble=ens, timestep=0.5, steps=60, temperature=800,
                   log_interval=5, seed=7) for _ in range(2)]
        for x, y in zip(*runs):
            assert np.array_equal(x.atoms.positions, y.atoms.positions), repr(ens)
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
    r = md([si], tm, ensemble=NVE(), temperature=600, timestep=1.0, steps=1000, log_interval=10, seed=1)[0]
    total = (r.log["energy"] + r.log["kinetic"]) / len(si)
    assert not r.failed and abs(total[-1] - total[0]) < 1e-4 and total.std() < 1e-4


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name,noise", [("langevin", "torch"), ("langevin", "hash"), ("bussi", "torch"),
                                        ("bussi", "hash"), ("nve", "torch")])
def test_cuda_step_graph_is_bit_identical(synthetic, monkeypatch, precision, name, noise):
    """TM_MD_GRAPH (round 6): the integrator half of the steps of a speculative chunk replayed as CUDA graphs (static
    buffers, a device step counter, the batch's generator registered with the graphs) gives the eager chunk's
    trajectory bit for bit, with rebuilds, undone chunks, logs and frames inside the chunks."""
    from support.helpers import sample_structures
    from turbomace import load

    structures = [a for a in sample_structures() if a.pbc.all()]
    import turbomace.md.driver as drv

    tm = load(synthetic, device="cuda", precision=precision)
    monkeypatch.setattr(drv, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    ens = {"langevin": NVT(Langevin(0.05)), "bussi": NVT(Bussi(50.0)), "nve": NVE()}[name]
    kw = dict(ensemble=ens, timestep=1.0, steps=80, temperature=600, skin=0.3, log_interval=6,
              trajectory_interval=10, seed=4, noise=noise, return_stats=True)
    runs = {}
    monkeypatch.setenv("TM_MD_SYNC", "16")
    # eager chunks; the graphs; the graphs with eager single steps (TM_MD_GRAPH_SINGLE=0); without the rebuild caches
    # (TM_MD_REBUILD_CACHE=0); without the engine's static IO (TM_STATIC_IO=0); with the torch kernels instead of the fused
    # integrator kernels (TM_MD_FUSED=0)
    for name_, env in (("0", {"TM_MD_GRAPH": "0"}), ("1", {}), ("nosingle", {"TM_MD_GRAPH_SINGLE": "0"}),
                       ("nocache", {"TM_MD_REBUILD_CACHE": "0"}), ("nostatic", {"TM_STATIC_IO": "0"}), ("nofused", {"TM_MD_FUSED": "0"})):
        for k_ in ("TM_MD_GRAPH", "TM_MD_GRAPH_SINGLE", "TM_MD_REBUILD_CACHE", "TM_STATIC_IO", "TM_MD_FUSED"):
            monkeypatch.delenv(k_, raising=False)
        for k_, v_ in env.items():
            monkeypatch.setenv(k_, v_)
        runs[name_] = md(structures, tm, **kw)
    (a, sa) = runs["0"]
    assert sa.graph_chunks == 0
    for key in ("1", "nosingle", "nocache", "nostatic", "nofused"):
        b, sb = runs[key]
        assert sb.graph_chunks > 0 and sb.replays > 0 and 1 < sa.rebuilds == sb.rebuilds
        assert sa.replays == sb.replays and sa.steps == sb.steps
        for x, y in zip(a, b):
            assert np.array_equal(x.atoms.positions, y.atoms.positions)
            assert np.array_equal(x.atoms.get_velocities(), y.atoms.get_velocities())
            assert x.log.tobytes() == y.log.tobytes() and np.array_equal(x.trajectory, y.trajectory)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_md_counts_only_graph_matches_stored_edges(synthetic, monkeypatch, precision):
    """MD rebuilds with a counts-only graph (``TM_MD_REGEN=1``, W1: no edge arrays, the engine regenerates each tile's
    edges from the search's cell list) follow the trajectory of the stored-edge list (``TM_MD_REGEN=0``) at a fixed
    tile size, rebuilds included, and the engine reports the counts-only graph."""
    from support.helpers import sample_structures
    from turbomace import load

    structures = [a for a in sample_structures() if a.pbc.all()][:1]
    structures = [structures[0] * (5, 5, 5)]
    runs = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("TM_MD_REGEN", mode)
        tm = load(synthetic, device="cuda", precision=precision)
        e = tm.engine
        e.tile_rows, e.keep_tiles, e.lazy_tile_lists, e.regen_edges, e.tile_geometry = 128, 0, 1, 1, 1
        runs[mode], st = md(structures, tm, ensemble=NVT(Langevin(0.05)), timestep=1.0, steps=40, temperature=600,
                            skin=0.2, log_interval=5, seed=2, return_stats=True)
        assert st.rebuilds > 1
        assert bool(e.memory_report()["graph_counts_only"]) == (mode == "1"), mode
    for x, y in zip(runs["0"], runs["1"]):
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert x.log.tobytes() == y.log.tobytes()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_npt_counts_only_graph_matches_stored_edges(synthetic, monkeypatch, precision):
    """The same for NpT (the cell moves, so the rebuilds take a moving cell and the skin rule uses the strain; #88
    follow-up: only the fixed-cell NVT run was tested): ``TM_MD_REGEN=1`` follows ``TM_MD_REGEN=0`` bit for bit at a
    fixed tile size, with rebuilds."""
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.md import NPT, CRescale

    structures = [a for a in sample_structures() if a.pbc.all()][:1]
    structures = [structures[0] * (5, 5, 5)]
    runs = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("TM_MD_REGEN", mode)
        tm = load(synthetic, device="cuda", precision=precision)
        e = tm.engine
        e.tile_rows, e.keep_tiles, e.lazy_tile_lists, e.regen_edges, e.tile_geometry = 128, 0, 1, 1, 1
        runs[mode], st = md(structures, tm, ensemble=NPT(Langevin(0.05), CRescale(pressure=0.05, compressibility=0.3,
                                                                                  tau=50.0)),
                            timestep=1.0, steps=40, temperature=600, skin=0.2, log_interval=5, seed=2,
                            return_stats=True)
        assert st.rebuilds > 1
        assert bool(e.memory_report()["graph_counts_only"]) == (mode == "1"), mode
    for x, y in zip(runs["0"], runs["1"]):
        assert not x.failed and not y.failed
        assert np.array_equal(x.atoms.positions, y.atoms.positions)
        assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array)
        assert x.log.tobytes() == y.log.tobytes()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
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
        return md(structures, load(synthetic, device="cuda", precision="fp64"), **kw)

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
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("at_call", [1, 6])
@pytest.mark.parametrize("ensemble", [NVE(), NVT(Langevin()), NPT(Langevin(), CRescale())],
                         ids=["nve", "langevin", "npt"])
def test_cuda_md_single_structure_retries_an_out_of_memory_call(synthetic, monkeypatch, at_call, ensemble):
    """A batch of one structure that runs out of memory (#114: 15.9M atoms fp32 at its first skin rebuild, 3 GiB free
    beside the engine's workspace) is not reported failed: the driver frees the workspace and takes the structure again
    from its last completed step, so NVE, Langevin and NpT end bit for bit with an uninterrupted run. A
    second out-of-memory error at the same step still fails it."""
    from support.helpers import sample_structures
    from turbomace import load

    monkeypatch.setenv("TM_MD_SYNC", "1")  # one evaluation per step (an OOM inside a chunk only shortens the chunks)
    a = [s for s in sample_structures() if s.pbc.all()][0] * (3, 3, 3)
    tm = load(synthetic, device="cuda", precision="fp64")
    ref = md([a], tm, ensemble=ensemble, timestep=1.0, steps=12, temperature=600, skin=0.1, log_interval=3, seed=2)[0]
    orig = tm.compute_torch
    calls = {"n": 0, "failing": {at_call}}

    def flaky(*args, **kw):
        calls["n"] += 1
        if calls["n"] in calls["failing"]:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")
        return orig(*args, **kw)

    monkeypatch.setattr(tm, "compute_torch", flaky)
    got, st = md([a], tm, ensemble=ensemble, timestep=1.0, steps=12, temperature=600, skin=0.1, log_interval=3, seed=2,
                 return_stats=True)
    got = got[0]
    assert st.oom_retries == 1 and not got.failed and got.steps == 12
    assert np.array_equal(got.atoms.positions, ref.atoms.positions)
    assert np.array_equal(got.atoms.get_velocities(), ref.atoms.get_velocities())
    assert np.array_equal(got.atoms.cell.array, ref.atoms.cell.array)
    assert got.log.tobytes() == ref.log.tobytes()
    calls["n"], calls["failing"] = 0, {at_call, at_call + 1}  # the retry of the same step runs out of memory too
    got = md([a], tm, ensemble=ensemble, timestep=1.0, steps=12, temperature=600, skin=0.1, log_interval=3, seed=2)[0]
    assert got.failed
