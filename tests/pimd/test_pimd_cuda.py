"""Path-integral runs on CUDA: the same trajectories as the CPU engine, restarts and biases."""

import numpy as np
import pytest
import torch

from turbomace.pimd import PILE, DistanceRestraint, pimd
from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda
torch.set_default_dtype(torch.float64)


@pytest.fixture(scope="module")
def synthetic():
    pytest.importorskip("mace")

    skip_unless_cuda()
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


def _walkers():
    from ase.build import molecule

    from turbomace._testing import bulk_structures

    mol = molecule("CH3OH")
    return [bulk_structures(16, 1, (1, 6, 8), seed=2)[0], mol]


@pytest.mark.parametrize("mode_state", [False, True])
def test_cuda_follows_the_cpu_engine(synthetic, tmp_path, mode_state):
    """fp64 CUDA and CPU runs (periodic crystal and molecule, P = 4, with and without bias) agree step by step, and a
    CUDA restart continues the CUDA run."""
    from turbomace import load

    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=20, seed=1, log_interval=5, init="free",
              thermostat=PILE(tau=50.0), bias=DistanceRestraint(0, 1, 1.5, 2.0))
    if mode_state:
        kw.update(mode_state=True, bias=None)
    cpu = pimd(_walkers(), load(synthetic), **kw)
    gpu = pimd(_walkers(), load(synthetic, device="cuda"), **kw)
    for a, b in zip(cpu, gpu):
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-8)
        scale = max(1.0, float(np.abs(a.log["potential"]).max()))
        np.testing.assert_allclose(b.log["potential"], a.log["potential"], rtol=0, atol=1e-9 * scale)
        np.testing.assert_allclose(b.log["kinetic_cv"], a.log["kinetic_cv"], rtol=1e-7)
    model = load(synthetic, device="cuda")
    pimd(_walkers(), model, checkpoint_dir=tmp_path, **dict(kw, steps=10))
    again = pimd(_walkers(), model, checkpoint_dir=tmp_path, **kw)
    for a, b in zip(gpu, again):
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-10)


def test_cuda_fp32_runs_and_stays_close(synthetic):
    from turbomace import load

    kw = dict(beads=8, temperature=300.0, timestep=0.25, steps=20, seed=2, log_interval=10)
    f64 = pimd(_walkers(), load(synthetic, device="cuda"), **kw)
    f32 = pimd(_walkers(), load(synthetic, device="cuda", precision="fp32"), **kw)
    for a, b in zip(f64, f32):
        assert np.isfinite(b.beads).all()
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-4)


@pytest.mark.parametrize("beads,options", [
    (8, dict(bias=DistanceRestraint(0, 1, 1.5, 2.0))), (8, dict(splitting="bcocb")), (5, dict(thermostat=None)),
    (8, dict(mode_state=True)), (8, dict(mode_state=True, combine_thermostat=True)), (1, dict()), (96, dict()),
    (160, dict(splitting="bcocb", free_ring="cayley", mode_state=True)), (8, dict(constraint="atoms")),
    (8, dict(constraint="com")), (8, dict(constraint="com", splitting="bcocb"))],
    ids=["bias", "bcocb", "nve", "modes", "joined", "classical", "96", "160", "fixed", "com", "bcocb-com"])
def test_cuda_ring_kernel_follows_the_tensor_operations(synthetic, monkeypatch, beads, options):
    """The half steps as one kernel each (TM_PIMD_FUSED, the default) and as tensor operations: one trajectory to
    rounding, for blocks of several atoms and of one."""
    from ase.constraints import FixAtoms, FixCom

    from turbomace import load

    model, walkers, options = load(synthetic, device="cuda"), _walkers(), dict(options)
    if "constraint" in options:
        walkers[1].set_constraint(FixCom() if options.pop("constraint") == "com" else FixAtoms([0, 3]))
    kw = dict(beads=beads, temperature=[300.0, 200.0], timestep=0.1, steps=20, seed=4, log_interval=5, init="free",
              thermostat=PILE(tau=50.0))
    kw.update(options)
    out = {}
    for fused in ("0", "1"):
        monkeypatch.setenv("TM_PIMD_FUSED", fused)
        out[fused], stats = pimd(walkers, model, return_stats=True, **kw)
        assert (stats.step_graph_captures > 0) == (fused == "0")
    for a, b in zip(out["0"], out["1"]):
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-9)
        np.testing.assert_allclose(b.bead_momenta, a.bead_momenta, rtol=0, atol=1e-8)
        for name in a.log.dtype.names:
            np.testing.assert_allclose(b.log[name], a.log[name], rtol=1e-9, atol=1e-7, err_msg=name)


@pytest.mark.parametrize("fused", ["0", "1"])
@pytest.mark.parametrize("schedule", ["beads", "modes", "joined"])
def test_cuda_graphs_and_chunks_are_bit_identical(synthetic, monkeypatch, schedule, fused):
    """Speculative chunks (the default on CUDA), with kernels or CUDA-graph replay of the half steps, give the
    trajectory of single, directly launched steps bit for bit, with neighbour-list rebuilds and a device restraint."""
    from turbomace import load

    monkeypatch.setenv("TM_PIMD_FUSED", fused)
    model = load(synthetic, device="cuda")
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=60, seed=4, log_interval=5, trajectory_interval=10,
              init="free", skin=0.2, thermostat=PILE(tau=50.0), bias=DistanceRestraint(0, 1, 1.5, 2.0))
    monkeypatch.setenv("TM_PIMD_GRAPH", "0")
    monkeypatch.setenv("TM_PIMD_SYNC", "1")
    if schedule != "beads":
        kw.update(mode_state=True, combine_thermostat=schedule == "joined", bias=None)
    plain, s1 = pimd(_walkers(), model, return_stats=True, **kw)
    monkeypatch.delenv("TM_PIMD_GRAPH")
    monkeypatch.delenv("TM_PIMD_SYNC")
    fast, sk = pimd(_walkers(), model, return_stats=True, **kw)
    for a, b in zip(plain, fast):
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.bead_momenta, b.bead_momenta)
        np.testing.assert_array_equal(a.log, b.log)
        np.testing.assert_array_equal(a.trajectory, b.trajectory)
    assert sk.chunks > 0 and sk.host_syncs < s1.host_syncs and sk.rebuilds == s1.rebuilds > 2
    assert s1.step_graph_captures == s1.step_graph_replays == s1.step_graph_setup_s == 0
    if fused == "1":
        assert sk.step_graph_captures == sk.step_graph_replays == 0
        return
    assert sk.step_graph_captures >= 2 and sk.step_graph_replays > 0 and sk.step_graph_setup_s > 0
    assert sk.step_graph_captures + sk.step_graph_replays >= 2 * sk.steps


def test_cuda_plumed_matches_the_device_restraint(synthetic, tmp_path):
    """On CUDA a PLUMED restraint (one host transfer per step, the skin bound read with the centroids when the
    growth predicts no rebuild, the model evaluated again when it did need one) follows the same restraint on the
    device, through many rebuilds."""
    from pathlib import Path

    from turbomace import load
    from turbomace.pimd import PlumedBias
    from turbomace.pimd.plumed import plumed_kernel

    try:
        import plumed  # noqa: F401
    except ImportError:
        pytest.skip("needs PLUMED's binding")
    if not plumed_kernel() or not Path(plumed_kernel()).exists():
        pytest.skip("needs a PLUMED kernel (PLUMED_KERNEL)")
    inputs = []
    for w, at in enumerate((1.5, 1.4)):
        d = tmp_path / f"w{w}"
        d.mkdir()
        (d / "plumed.dat").write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
                                      f"RESTRAINT ARG=d AT={at} KAPPA=2.0\nPRINT ARG=d FILE={d}/COLVAR\n")
        inputs.append(d / "plumed.dat")
    model = load(synthetic, device="cuda")
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=60, seed=5, log_interval=5, init="free", skin=0.2)
    dev, s_dev = pimd(_walkers(), model, bias=DistanceRestraint(0, 1, [1.5, 1.4], 2.0), return_stats=True, **kw)
    plu, s_plu = pimd(_walkers(), model, bias=PlumedBias(inputs), return_stats=True, **kw)
    for a, b in zip(dev, plu):
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-10)
        np.testing.assert_allclose(b.log["bias"], a.log["bias"], rtol=1e-9, atol=1e-13)
    assert s_plu.rebuilds == s_dev.rebuilds > 2 and s_plu.host_syncs <= 2 * kw["steps"]
    # with rebuilds rarer than the growth estimate's horizon, one transfer per step is the rule
    for d in tmp_path.glob("w*/COLVAR*"):
        d.unlink()
    _, s_wide = pimd(_walkers(), model, bias=PlumedBias(inputs), return_stats=True, **dict(kw, skin=1.0))
    assert s_wide.host_syncs < 1.3 * kw["steps"]


def test_cuda_callback_and_disk_frames_under_chunks(synthetic, tmp_path):
    """With speculative chunks the callback still gets every log step once, in order, with the logged rows, and
    the on-disk frames of a checkpointed run match the in-memory frames."""
    from turbomace import load

    model = load(synthetic, device="cuda")
    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=37, seed=4, log_interval=4, init="free",
              trajectory_interval=3, thermostat=PILE(tau=50.0))
    frames = []
    mem = pimd(_walkers(), model, callback=frames.append, **kw)
    assert [f.step for f in frames] == list(range(0, 37, 4)) + [37]
    for w, r in enumerate(mem):
        np.testing.assert_array_equal(np.array([f.log[w] for f in frames]), r.log)
    disk = pimd(_walkers(), model, checkpoint_dir=tmp_path, checkpoint_interval=10, **kw)
    for a, b in zip(mem, disk):
        np.testing.assert_array_equal(b.trajectory_steps, a.trajectory_steps)
        np.testing.assert_allclose(b.trajectory, a.trajectory, rtol=0, atol=1e-12)


def test_cuda_centroid_constraint_in_graphs_and_restarts(synthetic, tmp_path):
    """``constrain_centroid`` inside the captured half steps and speculative chunks: a bond-distance difference
    of methanol's centroid stays on its surface, a resumed run (its first use of the variable after a restore)
    continues the uninterrupted one, and CUDA follows the CPU engine (a Cartesian coordinate is the frozen-coordinate
    mask, test_pimd_cv.py)."""
    from ase.build import molecule

    from turbomace import load
    from turbomace.pimd import DistanceCV

    mol = molecule("CH3OH")  # C, O, H (methyl), H (methyl), H (hydroxyl), H (methyl)
    cv = DistanceCV([(1, 4), (0, 1)], [1, -1])
    at = float(cv.value(mol.positions)) + 0.05
    kw = dict(beads=4, temperature=300.0, timestep=0.25, seed=2, trajectory_interval=1, constrain_centroid=(cv, at))
    tm = load(synthetic, device="cuda", precision="fp64")
    full = pimd(mol, tm, steps=60, **kw)
    assert np.abs(cv.value(full.trajectory) - at).max() < 1e-10
    pimd(mol, tm, steps=30, checkpoint_dir=tmp_path, checkpoint_interval=10, **kw)
    resumed = pimd(mol, tm, steps=60, checkpoint_dir=tmp_path, checkpoint_interval=10, **kw)
    np.testing.assert_allclose(resumed.trajectory[-1], full.trajectory[-1], atol=1e-10)
    cpu = pimd(mol, load(synthetic, device="cpu", precision="fp64"), steps=60, **kw)
    np.testing.assert_allclose(full.trajectory, cpu.trajectory, atol=1e-8)


def test_cuda_bcocb_follows_the_cpu_engine(synthetic):
    """``splitting="bcocb"`` with the Cayley step inside the captured half steps and speculative chunks:
    fp64 CUDA follows the CPU engine."""
    from ase.build import molecule

    from turbomace import load

    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=60, seed=2, trajectory_interval=5, init="classical",
              free_ring="cayley", splitting="bcocb")
    mol = molecule("CH3OH")
    gpu = pimd(mol, load(synthetic, device="cuda", precision="fp64"), **kw)
    cpu = pimd(mol, load(synthetic, device="cpu", precision="fp64"), **kw)
    np.testing.assert_allclose(gpu.trajectory, cpu.trajectory, atol=1e-8)
    np.testing.assert_allclose(gpu.log["kinetic_cv"], cpu.log["kinetic_cv"], rtol=1e-8)


@pytest.mark.parametrize("free_ring, splitting", [("exact", "obabo"), ("cayley", "bcocb")])
def test_cuda_eco_follows_the_cpu_engine(synthetic, free_ring, splitting):
    """Eco springs on CUDA, with its tables in the captured half steps and speculative chunks: fp64 CUDA
    follows the CPU engine step by step for a crystal and a molecule at two walker temperatures (one Eco table each),
    with both free ring-polymer steps and splittings."""
    from turbomace import load

    kw = dict(beads=8, temperature=[300.0, 250.0], timestep=0.25, steps=40, seed=4, log_interval=5, init="free",
              thermostat=PILE(tau=50.0), path_integral="eco", omega_max=4000.0, free_ring=free_ring,
              splitting=splitting)
    cpu = pimd(_walkers(), load(synthetic), **kw)
    gpu = pimd(_walkers(), load(synthetic, device="cuda"), **kw)
    for a, b in zip(cpu, gpu):
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-8)
        scale = max(1.0, float(np.abs(a.log["potential"]).max()))
        np.testing.assert_allclose(b.log["potential"], a.log["potential"], rtol=0, atol=1e-9 * scale)
        np.testing.assert_allclose(b.log["kinetic_cv"], a.log["kinetic_cv"], rtol=1e-7)
        np.testing.assert_allclose(b.log["kinetic_prim"], a.log["kinetic_prim"], rtol=1e-7)


def test_cuda_kinetic_cv_tensors_follow_the_cpu_engine(synthetic):
    """The per-atom kinetic-energy tensors of an fp64 CUDA run agree with the CPU run's, and their traces are
    the per-atom kinetic energies."""
    from turbomace import load

    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=10, seed=1, trajectory_interval=5, init="free",
              thermostat=PILE(tau=50.0), kinetic_cv_tensors=True)
    cpu = pimd(_walkers(), load(synthetic), **kw)
    gpu = pimd(_walkers(), load(synthetic, device="cuda"), **kw)
    for a, b in zip(cpu, gpu):
        np.testing.assert_allclose(b.kinetic_cv_tensors, a.kinetic_cv_tensors, rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.trace(b.kinetic_cv_tensors, axis1=2, axis2=3), b.kinetic_cv_atoms, rtol=1e-12,
                                   atol=1e-14)


def test_cuda_fixed_atoms_stay_and_follow_the_cpu_engine(synthetic):
    """Fixed atoms stay at their input positions on every bead of a CUDA run, which agrees with the CPU
    run."""
    from ase.constraints import FixAtoms, FixCartesian

    from turbomace import load

    walkers = _walkers()
    for w in walkers:
        w.set_constraint([FixAtoms([0, 1]), FixCartesian(2, mask=(False, False, True))])
    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=20, seed=1, log_interval=5, init="free",
              thermostat=PILE(tau=50.0))
    cpu = pimd([w.copy() for w in walkers], load(synthetic), **kw)
    gpu = pimd([w.copy() for w in walkers], load(synthetic, device="cuda"), **kw)
    for w, a, b in zip(walkers, cpu, gpu):
        np.testing.assert_array_equal(b.beads[:, :2], np.broadcast_to(w.positions[:2], (4, 2, 3)))
        np.testing.assert_array_equal(b.beads[:, 2, 2], np.full(4, w.positions[2, 2]))
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-8)
        np.testing.assert_allclose(b.log["kinetic_cv"], a.log["kinetic_cv"], rtol=1e-7)


def test_cuda_pressure_follows_the_cpu_engine(synthetic):
    """The centroid-virial pressure and stress of an fp64 CUDA run of a periodic crystal agree with the CPU
    run's."""
    from turbomace import load
    from turbomace._testing import bulk_structures

    crystal = bulk_structures(16, 1, (1, 6, 8), seed=2)[0]
    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=10, seed=1, log_interval=5, init="free",
              thermostat=PILE(tau=50.0), log_stress=True)
    cpu = pimd(crystal.copy(), load(synthetic), **kw)
    gpu = pimd(crystal.copy(), load(synthetic, device="cuda"), **kw)
    for name in ("pressure_cv", "stress_cv_xx", "stress_cv_yz"):
        np.testing.assert_allclose(gpu.log[name], cpu.log[name], rtol=1e-7, atol=1e-6)


def test_cuda_pile_g_follows_the_cpu_engine(synthetic):
    """PILE-G on CUDA, in the captured half steps, follows the CPU run."""
    from turbomace import load

    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=20, seed=1, log_interval=5, init="free",
              thermostat=PILE(tau=10.0, centroid="global"))
    cpu = pimd(_walkers(), load(synthetic), **kw)
    gpu = pimd(_walkers(), load(synthetic, device="cuda"), **kw)
    for a, b in zip(cpu, gpu):
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-8)
        np.testing.assert_allclose(b.log["conserved"], a.log["conserved"], rtol=1e-9)


@pytest.mark.parametrize("biased", [False, True])
def test_cuda_barostat_follows_the_cpu_engine(synthetic, biased):
    """Constant-pressure runs on CUDA, with the barostat's step inside the captured half steps and the cell
    changing under the neighbour lists, follow the CPU run; with a centroid restraint, the step reads the bias's
    strain derivative."""
    from turbomace import load
    from turbomace._testing import bulk_structures
    from turbomace.pimd import CentroidBarostat

    crystal = bulk_structures(16, 1, (1, 6, 8), seed=2)[0]
    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=40, seed=1, log_interval=5, init="free",
              thermostat=PILE(tau=50.0), barostat=CentroidBarostat(pressure=1.0, compressibility=0.5, tau=100.0))
    if biased:
        r01 = crystal.get_distance(0, 1, mic=True)
        kw["bias"] = DistanceRestraint(0, 1, r01 + 0.3, 5.0, pbc=True)
    cpu = pimd(crystal.copy(), load(synthetic), **kw)
    gpu = pimd(crystal.copy(), load(synthetic, device="cuda"), **kw)
    np.testing.assert_allclose(gpu.log["volume"], cpu.log["volume"], rtol=1e-9)
    np.testing.assert_allclose(gpu.beads, cpu.beads, rtol=0, atol=1e-7)
    assert np.ptp(cpu.log["volume"]) > 0


def test_cuda_replica_exchange_follows_the_cpu_engine(synthetic):
    """A temperature ladder with replica exchange on CUDA makes the same swaps as on the CPU."""
    from turbomace import load
    from turbomace.pimd import ReplicaExchange

    mol = _walkers()[1]
    kw = dict(beads=4, temperature=[250.0, 300.0, 360.0], timestep=0.25, steps=40, seed=1, log_interval=5,
              init="free", thermostat=PILE(tau=50.0), exchange=ReplicaExchange(interval=10))
    cpu = pimd([mol.copy() for _ in range(3)], load(synthetic), **kw)
    gpu = pimd([mol.copy() for _ in range(3)], load(synthetic, device="cuda"), **kw)
    for a, b in zip(cpu, gpu):
        assert b.exchanges == a.exchanges
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-7)


def test_cuda_exchange_graph_replay_and_restart(synthetic, tmp_path, monkeypatch):
    from ase.constraints import FixAtoms
    from turbomace import load
    from turbomace.pimd import ReplicaExchange

    atoms = _walkers()[1]
    atoms.set_constraint(FixAtoms(indices=[0]))
    model = load(synthetic, device="cuda")
    walkers = [atoms.copy() for _ in range(3)]
    opts = dict(beads=4, temperature=300., timestep=0.2, steps=32, seed=71, log_interval=4,
                trajectory_interval=4, bias=DistanceRestraint(0, 1, [1.2, 1.3, 1.4], [1., 2., 3.]),
                exchange=ReplicaExchange(interval=6))
    monkeypatch.setenv("TM_PIMD_GRAPH", "0")
    monkeypatch.setenv("TM_PIMD_SYNC", "1")
    direct = pimd(walkers, model, **opts)
    monkeypatch.setenv("TM_PIMD_GRAPH", "1")
    monkeypatch.setenv("TM_PIMD_SYNC", "8")
    captured, stats = pimd(walkers, model, return_stats=True, **opts)
    pimd(walkers, model, checkpoint_dir=tmp_path, **dict(opts, steps=16))
    restart = pimd(walkers, model, checkpoint_dir=tmp_path, **opts)
    assert stats.chunks > 0
    assert sum(r.exchanges[1] for r in direct) > 0
    for ordinary, graphed, resumed in zip(direct, captured, restart):
        for r in (graphed, resumed):
            assert r.exchanges == ordinary.exchanges
            np.testing.assert_array_equal(r.beads, ordinary.beads)
            np.testing.assert_array_equal(r.bead_momenta, ordinary.bead_momenta)


def test_cuda_fix_com_follows_the_cpu_engine(synthetic):
    """A fixed centroid centre of mass (FixCom) on CUDA, with PILE-G in the captured half steps: the centre of
    mass stays put and the run follows the CPU run."""
    from ase.constraints import FixCom

    from turbomace import load

    walkers = _walkers()
    for w in walkers:
        w.set_constraint(FixCom())
    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=20, seed=1, log_interval=5, init="free",
              thermostat=PILE(tau=10.0, centroid="global"), trajectory_interval=5)
    cpu = pimd([w.copy() for w in walkers], load(synthetic), **kw)
    gpu = pimd([w.copy() for w in walkers], load(synthetic, device="cuda"), **kw)
    for w, a, b in zip(walkers, cpu, gpu):
        m = w.get_masses()[:, None]
        com = (m * b.trajectory).sum(1) / m.sum()
        np.testing.assert_allclose(com, np.broadcast_to(w.get_center_of_mass(), com.shape), atol=1e-10)
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-8)
        np.testing.assert_allclose(b.log["kinetic_cv"], a.log["kinetic_cv"], rtol=1e-7)


def test_two_devices_follow_one_device_and_restart(synthetic, tmp_path):
    """Walkers split over two physical CUDA devices follow the same walkers on one device, keep their
    structure IDs, and resume from the per-device checkpoints exactly as an uninterrupted two-device run."""
    from turbomace import load
    from turbomace.multi_gpu import MultiGPU

    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    from turbomace._testing import bulk_structures

    walkers = [*_walkers(), *bulk_structures(8, 2, (1, 6, 8), seed=7)]
    ids = [40 + 3 * k for k in range(len(walkers))]
    kw = dict(beads=4, temperature=[300.0, 250.0, 320.0, 280.0], timestep=0.25, steps=20, seed=6, log_interval=5,
              trajectory_interval=10, init="free", structure_ids=ids, bias=DistanceRestraint(0, 1, 1.5, 2.0))
    one = pimd(walkers, load(synthetic, device="cuda:0"), **kw)
    pool = MultiGPU.load(synthetic, devices=["cuda:0", "cuda:1"])
    two, stats = pimd(walkers, pool, return_stats=True, **kw)
    assert set(stats) == {"cuda:0", "cuda:1"}
    for i, (a, b) in enumerate(zip(one, two)):
        assert b.structure_id == ids[i]
        # another batch composition per device: GEMM rounding only (fp64)
        np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-9)
        np.testing.assert_allclose(b.log["kinetic_cv"], a.log["kinetic_cv"], rtol=1e-8)
    pool.pimd(walkers, checkpoint_dir=tmp_path, **dict(kw, steps=10))
    assert (tmp_path / "cuda_0" / "latest").exists() and (tmp_path / "cuda_1" / "latest").exists()
    again, s2 = pool.pimd(walkers, checkpoint_dir=tmp_path, return_stats=True, **kw)
    assert {s.restarted_from for s in s2.values()} == {10}
    for a, b in zip(two, again):
        np.testing.assert_array_equal(b.beads, a.beads)
        np.testing.assert_array_equal(b.trajectory, a.trajectory)


class _FailsWalker:
    """A CUDA model whose systems with ``atoms`` atoms get a NaN energy from call ``after`` on: one walker of a batch
    fails after the half steps have been captured as CUDA graphs."""

    def __init__(self, inner, atoms, after):
        self.inner, self.atoms, self.after, self.calls = inner, atoms, after, 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def compute_torch(self, positions, species, system, *a, **kw):
        out = self.inner.compute_torch(positions, species, system, *a, **kw)
        self.calls += 1
        if self.calls >= self.after:
            counts = torch.bincount(system.long(), minlength=out["energy"].shape[0])
            out["energy"] = torch.where(counts == self.atoms, float("nan"), out["energy"])
        return out


@pytest.mark.parametrize("fused", ["0", "1"])
def test_cuda_dropped_walker_recaptures_the_step_graphs(synthetic, monkeypatch, fused):
    """A walker that fails after the half-step graphs were captured is dropped and the others continue in new
    graphs: the rebind destroys every graph, so the next capture needs a fresh memory pool (torch asserts
    ``use_count > 0`` on the old one). The survivors follow the run without the failing walker, which stops at the
    failure."""
    from ase.build import molecule

    from turbomace import load
    from turbomace._testing import bulk_structures

    monkeypatch.setenv("TM_PIMD_FUSED", fused)
    walkers = [bulk_structures(8, 1, (1, 6, 8), seed=5)[0], molecule("CH3OH"),
               bulk_structures(64, 1, (1, 6, 8), seed=6)[0]]
    assert len({len(w) for w in walkers}) == 3
    kw = dict(beads=4, temperature=300.0, timestep=0.25, steps=12, seed=3, log_interval=4, init="free",
              structure_ids=[0, 1, 2])
    model = load(synthetic, device="cuda")
    for sync in ("1", None):  # single checked steps, then the default speculative chunks
        if sync:
            monkeypatch.setenv("TM_PIMD_SYNC", sync)
        else:
            monkeypatch.delenv("TM_PIMD_SYNC", raising=False)
        runs = pimd(walkers, _FailsWalker(model, len(walkers[1]), after=4), **kw)
        assert [r.failed for r in runs] == [False, True, False]
        assert runs[0].steps == runs[2].steps == 12 and runs[1].steps < 12
        alone = pimd([walkers[0], walkers[2]], model, **dict(kw, structure_ids=[0, 2]))
        for a, b in zip(alone, (runs[0], runs[2])):
            # another batch composition before the drop: GEMM rounding only (fp64)
            np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-9)


def test_cuda_plumed_overlap_matches_the_blocking_path(synthetic, tmp_path, monkeypatch):
    """The overlap of #855 (centroids and cells copied ahead of the force call, the bias computed on the host while
    the device runs the model, its outputs uploaded after) gives the same run as the blocking path
    (TM_PIMD_BIAS_OVERLAP=0) under a barostat, with an ENERGY input (one bead, as ENERGY needs) and a distance
    restraint, through rebuilds."""
    from turbomace import load
    from turbomace.pimd import CentroidBarostat, PlumedBias
    from turbomace.pimd.plumed import plumed_kernel

    pytest.importorskip("plumed")
    if not plumed_kernel():
        pytest.skip("needs a PLUMED kernel (PLUMED_KERNEL)")
    model = load(synthetic, device="cuda")
    walker = _walkers()[:1]
    u0 = float(model.calculate(walker[0])["energy"]) if hasattr(model, "calculate") else 0.0

    def run(tag, overlap):
        d = tmp_path / tag
        d.mkdir()
        (d / "plumed.dat").write_text(
            "UNITS LENGTH=A ENERGY=eV TIME=fs\ne: ENERGY\nre: RESTRAINT ARG=e AT=%r KAPPA=0.05\n"
            "d: DISTANCE ATOMS=1,2\nrd: RESTRAINT ARG=d AT=1.6 KAPPA=2.0\nPRINT ARG=e,d FILE=%s/COLVAR\n" % (u0, d))
        monkeypatch.setenv("TM_PIMD_BIAS_OVERLAP", "1" if overlap else "0")
        out, stats = pimd(walker, model, bias=PlumedBias(d / "plumed.dat", policy="passthrough"), return_stats=True,
                          beads=1, temperature=300.0, timestep=0.5, steps=40, seed=5, log_interval=1, init="free",
                          skin=0.2, barostat=CentroidBarostat(pressure=0.5, compressibility=1.0, tau=100.0))
        return out[0], stats

    a, sa = run("on", True)
    b, sb = run("off", False)
    assert sa.rebuilds == sb.rebuilds > 1 and sa.host_syncs == sb.host_syncs
    assert np.ptp(a.log["volume"]) > 0 and np.ptp(a.log["bias"]) > 0
    np.testing.assert_allclose(a.beads, b.beads, rtol=0, atol=1e-10)
    np.testing.assert_allclose(a.log["volume"], b.log["volume"], rtol=1e-12)
    np.testing.assert_allclose(a.log["bias"], b.log["bias"], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("ladder", [False, True], ids=["ring", "exchange"])
def test_one_ring_across_two_devices_and_restart(synthetic, tmp_path, ladder):
    """Split each ring 4 + 3 beads. Check one walker or an entire ladder across a restart."""
    from turbomace import load
    from turbomace.multi_gpu import MultiGPU
    from turbomace.pimd import ReplicaExchange

    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    crystal = _walkers()[0]
    atoms = [crystal.copy() for _ in range(3)] if ladder else crystal

    def settings():
        # A checkpoint at step 9 always logs that step. Compare the same frames in the uninterrupted run.
        return dict(beads=7, timestep=.2, temperature=[290., 300., 310.] if ladder else 300., seed=1070,
                    log_interval=1, trajectory_interval=2, beads_in_trajectory=True, init="free",
                    structure_ids=[19, 3, 41] if ladder else [59], exchange=ReplicaExchange(2) if ladder else None)

    one = pimd(atoms, load(synthetic, device="cuda:0"), steps=20, **settings())
    pool = MultiGPU.load(synthetic, devices=["cuda:0", "cuda:1"])
    two, stats = pimd(atoms, pool, split_beads=True, steps=20, return_stats=True, **settings())
    assert stats["cuda:0"].force_batches == 2
    pool.pimd(atoms, split_beads=True, steps=9, checkpoint_dir=tmp_path, **settings())
    resumed, again = pool.pimd(atoms, split_beads=True, steps=20, checkpoint_dir=tmp_path,
                               return_stats=True, **settings())
    assert again["cuda:0"].restarted_from == 9
    if ladder:
        assert sum(r.exchanges[0] for r in one) == 10
    else:
        one, two, resumed = [one], [two], [resumed]
    for reference, full, restart in zip(one, two, resumed, strict=True):
        assert not reference.failed
        for result in (full, restart):
            assert not result.failed and result.structure_id == reference.structure_id
            assert result.exchanges == reference.exchanges
            np.testing.assert_allclose(result.beads, reference.beads, rtol=0, atol=1.e-9)
            np.testing.assert_allclose(result.trajectory, reference.trajectory, rtol=0, atol=1.e-9)
            np.testing.assert_array_equal(result.log["step"], reference.log["step"])
            np.testing.assert_allclose(result.log["kinetic_cv"], reference.log["kinetic_cv"], rtol=1.e-8)
