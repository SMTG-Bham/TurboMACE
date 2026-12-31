"""Native centroid bias forces, speculative history and restart."""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, state_from
from turbomace.cv import Distance
from turbomace.md import Metadynamics, MovingRestraint, NativeBias, OPES, Restraint, Wall
from turbomace.pimd import DistanceRestraint, NativeCentroidBias, PlumedBias, pimd
from turbomace.pimd.plumed import plumed_kernel


def walkers():
    return [Atoms("H2", positions=[[0, 0, 0], [x, 0, 0]]) for x in (1., 1.2)]


def test_centroid_derivatives():
    state = state_from(walkers(), P=4)
    state.q[1, 1, 1] += 0.2
    ref = DistanceRestraint(0, 1, [0.7, 1.1], 3.)
    bias = NativeCentroidBias(NativeBias(Restraint(Distance(0, 1), [0.7, 1.1], 3.)))
    for b in (ref, bias):
        b.setup(state, 0.5)
    for x, y in zip(ref.evaluate(0, state), bias.evaluate(0, state)):
        torch.testing.assert_close(x, y)


def make_bias(kind):
    cv = Distance(0, 1, mic=False)
    if kind == "opes":
        return OPES(cv, 0.1, 300., 8., 0.3, 2, adaptive=4, compression=1., capacity=32)
    if kind == "moving":
        return NativeBias(MovingRestraint(cv, [0, 40], [1., 1.2], [1., 2.]),
                          Wall(cv, 1.15, 1., name="wall"))
    return Metadynamics(cv, 0.05, 0.02, 300., 8., 2, capacity=128)


KW = dict(beads=4, temperature=300., timestep=0.5, seed=3, log_interval=1, init="free")


@pytest.mark.parametrize("kind", ["metad", "opes", "moving"])
def test_chunk_replay_and_restart(kind, monkeypatch, tmp_path):
    def run(sync, steps, **kwargs):
        monkeypatch.setenv("TM_PIMD_SYNC", str(sync))
        spec = make_bias(kind)
        results, stats = pimd(walkers(), HarmonicTrap(0.5), steps=steps, skin=0.25, return_stats=True,
                              bias=NativeCentroidBias(spec), **KW, **kwargs)
        return results, stats, getattr(spec, "rows", {})

    ref, singles, expected = run(1, 48)
    many, stats, rows = run(12, 48)
    assert stats.chunks and stats.replays and stats.host_syncs < singles.host_syncs
    run(8, 16, checkpoint_dir=tmp_path, checkpoint_interval=8)
    again, _, resumed = run(8, 48, checkpoint_dir=tmp_path)
    for results, saved in [(many, rows), (again, resumed)]:
        for i, (a, b) in enumerate(zip(ref, results)):
            np.testing.assert_array_equal(a.beads, b.beads)
            np.testing.assert_array_equal(a.bead_momenta, b.bead_momenta)
            np.testing.assert_array_equal(a.log, b.log)
            if expected:
                np.testing.assert_array_equal(expected[i][2], saved[i][2])
                for key, value in expected[i][1].items():
                    np.testing.assert_array_equal(value, saved[i][1][key])
    with pytest.raises(ValueError, match="bias"):
        pimd(walkers(), HarmonicTrap(0.5), steps=48, checkpoint_dir=tmp_path, skin=0.25,
             bias=NativeCentroidBias(make_bias("moving" if kind != "moving" else "opes")), **KW)


def test_native_plumed_metad(tmp_path, monkeypatch):
    pytest.importorskip("plumed")
    if not plumed_kernel():
        pytest.skip("requires PLUMED kernel")
    inputs = []
    for i in range(2):
        path = tmp_path / f"plumed{i}.dat"
        path.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d: DISTANCE ATOMS=1,2 NOPBC
m: METAD ARG=d SIGMA=0.05 HEIGHT=0.02 PACE=2 BIASFACTOR=8 FILE={tmp_path}/HILLS{i}
""")
        inputs.append(path)
    monkeypatch.setenv("TM_PIMD_SYNC", "8")
    spec = make_bias("metad")
    ref, native = [pimd(walkers(), HarmonicTrap(0.5), steps=200, bias=b, trajectory_interval=1, **KW)
                   for b in (PlumedBias(inputs), NativeCentroidBias(spec))]
    for i, (a, b) in enumerate(zip(ref, native)):
        hills = np.loadtxt(tmp_path / f"HILLS{i}")
        rows = spec.rows[i][2]
        np.testing.assert_array_equal(hills[:, 0], rows[:, 0] * KW["timestep"])
        np.testing.assert_allclose(hills[:, 3], rows[:, 3] * 8 / 7, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(a.trajectory, b.trajectory, atol=1e-8, rtol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("beads", [8, 32])
def test_cuda_native_graphs(monkeypatch, tmp_path, beads):
    import os
    import time
    from importlib.util import find_spec

    from support.molecules import water_box
    from turbomace import load

    path = os.getenv("TM_PIMD_OFF23_SMALL")
    if not path:
        pytest.skip("set TM_PIMD_OFF23_SMALL to a MACE-OFF23 small model for the water benchmark")
    if os.getenv("TM_DETERMINISTIC") != "1":
        pytest.skip("set TM_DETERMINISTIC=1 before starting Python for bitwise CUDA comparisons")
    model = load(path, device="cuda")
    atoms = water_box()
    kw = dict(KW, beads=beads, timestep=0.25, log_interval=50, steps=100, return_stats=True,
              init="classical" if beads == 32 else "free")
    inputs = tmp_path / f"plumed{beads}.dat"
    inputs.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d: DISTANCE ATOMS=1,2 NOPBC
m: METAD ARG=d SIGMA=0.05 HEIGHT=0.02 PACE=2 BIASFACTOR=8 FILE={tmp_path}/HILLS{beads}
""")
    pimd([atoms], model, **dict(kw, steps=10))
    cases = [("unbiased", None), ("native", NativeCentroidBias(make_bias("metad"))),
             ("direct", NativeCentroidBias(make_bias("metad")))]
    if find_spec("plumed") and plumed_kernel():  # the comparisons below do not need it
        cases.insert(1, ("plumed", PlumedBias(inputs)))
    for name, bias in cases:
        monkeypatch.setenv("TM_PIMD_GRAPH", "0" if name == "direct" else "1")
        monkeypatch.setenv("TM_PIMD_SYNC", "1" if name == "direct" else "8")
        torch.cuda.synchronize()
        start = time.perf_counter()
        result, stats = pimd([atoms], model, bias=bias, **kw)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(beads, name, elapsed * 1000 / stats.steps, "ms/step", stats.host_syncs, "syncs",
              stats.replays, "replays", flush=True)
        assert stats.steps == kw["steps"] and not result[0].failed
        if name == "native":
            fast = result[0]
            assert stats.chunks > 0
        if name == "direct":
            np.testing.assert_array_equal(fast.beads, result[0].beads)
            np.testing.assert_array_equal(fast.bead_momenta, result[0].bead_momenta)
            np.testing.assert_array_equal(fast.log, result[0].log)

    def opes_run(steps, **kwargs):
        spec = make_bias("opes")
        options = dict(kw, steps=steps, log_interval=1, **kwargs)
        (result,), _ = pimd([atoms], model, bias=NativeCentroidBias(spec), **options)
        assert not result.failed and result.steps == steps
        return result, spec.rows[0][2]

    direct, expected = opes_run(32)
    monkeypatch.setenv("TM_PIMD_GRAPH", "1")
    monkeypatch.setenv("TM_PIMD_SYNC", "8")
    graphed, history = opes_run(32)
    np.testing.assert_array_equal(direct.beads, graphed.beads)
    np.testing.assert_array_equal(direct.bead_momenta, graphed.bead_momenta)
    np.testing.assert_array_equal(direct.log, graphed.log)
    np.testing.assert_array_equal(expected, history)

    def control(steps, **kwargs):
        (result,), _ = pimd([atoms], model, **dict(kw, steps=steps, log_interval=1, **kwargs))
        return result, None

    # A restart rebuilds the neighbour list. Match the rebuild schedule in
    # both runs so model reduction order cannot mask a checkpoint error.
    for name, run in (("unbiased", control), ("opes", opes_run)):
        directory = tmp_path / name
        reference, records = run(32, skin=0.0)
        run(16, skin=0.0, checkpoint_dir=directory, checkpoint_interval=16)
        resumed, rows = run(32, skin=0.0, checkpoint_dir=directory)
        print(beads, name, "restart max |dq|", np.max(np.abs(reference.beads - resumed.beads)), flush=True)
        if rows is not None:
            np.testing.assert_array_equal(records, rows)
        np.testing.assert_array_equal(reference.beads, resumed.beads)
        np.testing.assert_array_equal(reference.bead_momenta, resumed.bead_momenta)
        np.testing.assert_array_equal(reference.log, resumed.log)


def test_drop_before_deposition():
    state = state_from(walkers(), P=4)
    spec = make_bias("metad")
    bias = NativeCentroidBias(spec)
    bias.setup(state, 0.5)
    for step in range(3):
        state.step = step
        bias.evaluate(step, state)
        if step == 2:
            bias.drop([0])
        bias.commit(step)
    bias.close()
    assert set(spec.rows) == {1}
    assert spec.rows[1][2].shape[0] == 1
    assert spec.rows[1][2][0, 1] == pytest.approx(1.2)


@pytest.mark.parametrize("kind", ["opes", "metad"])
def test_shared_centroid_history(kind, monkeypatch):
    def sample(sync):
        monkeypatch.setenv("TM_PIMD_SYNC", str(sync))
        spec = make_bias(kind)
        spec.walkers = (0, 0)
        pimd(walkers(), HarmonicTrap(0.5), steps=24, skin=0.25, bias=NativeCentroidBias(spec), **KW)
        np.testing.assert_array_equal(spec.rows[0][2], spec.rows[1][2])
        return spec.rows[0][2]

    records = sample(1)
    np.testing.assert_array_equal(records, sample(8))
    np.testing.assert_array_equal(records[:, 0], np.repeat(np.arange(4 if kind == "opes" else 2, 25, 2), 2))


def test_native_plumed_opes(tmp_path, monkeypatch):
    import os

    pytest.importorskip("plumed")
    if not plumed_kernel():
        pytest.skip("requires PLUMED kernel")
    plugin = os.getenv("PLUMED_OPES_PLUGIN")
    if not plugin:
        import plumed

        kernel = plumed.Plumed(kernel=plumed_kernel())
        try:
            available = np.zeros(1, dtype=np.intc)
            kernel.cmd("checkAction OPES_METAD", available)
            if not available[0]:
                pytest.skip("requires OPES or PLUMED_OPES_PLUGIN")
        finally:
            kernel.finalize()
    load = f"LOAD FILE={plugin}\n" if plugin else ""
    path = tmp_path / "opes.dat"
    path.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
{load}d: DISTANCE ATOMS=1,2 NOPBC
o: OPES_METAD ARG=d SIGMA=0.2 PACE=2 BIASFACTOR=5 BARRIER=0.3 COMPRESSION_THRESHOLD=0 SIGMA_MIN=0.025 FILE={tmp_path}/KERNELS FMT=%26.17g
""")
    monkeypatch.setenv("TM_PIMD_SYNC", "8")
    spec = OPES(Distance(0, 1, mic=False), 0.2, 300, 5, 0.3, 2, minimum=0.025)
    ref, native = [pimd(walkers()[0], HarmonicTrap(0.5), steps=48, bias=b, trajectory_interval=1, **KW)
                   for b in (PlumedBias(path, policy="passthrough"), NativeCentroidBias(spec))]
    np.testing.assert_allclose(ref.log["bias"], native.log["bias"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(ref.trajectory, native.trajectory, atol=1e-8, rtol=0)
    kernels = np.loadtxt(tmp_path / "KERNELS")
    rows = spec.rows[0][2]
    np.testing.assert_array_equal(kernels[:, 0], rows[:, 0] * KW["timestep"])
    np.testing.assert_allclose(kernels[:, 1:], rows[:, 1:5], atol=1e-7, rtol=0)


@pytest.mark.parametrize("kind", ["metad", "opes"])
@pytest.mark.parametrize("damage", ["amplitude", "step", "nan", "old"])
def test_check_committed_bias(tmp_path, kind, damage):
    from turbomace.pimd import checkpoint

    def run(steps):
        bias = make_bias(kind)
        bias.records = (tmp_path / "first", tmp_path / "second")
        return pimd(walkers(), HarmonicTrap(0.5), steps=steps, checkpoint_dir=tmp_path,
                    bias=NativeCentroidBias(bias), **KW)

    run(12)
    path = checkpoint.latest(tmp_path)
    if damage == "old":
        # A legacy checkpoint contains the pre-deposition energy and kick only.
        (path / "centroid_after.npy").unlink()
        assert all(not r.failed and r.steps == 16 for r in run(16))
        return
    output = (tmp_path / "first").read_bytes()
    history = np.load(path / "centroid_history.npy")
    last = int(np.load(path / "centroid_count.npy")[0]) - 1
    if damage == "step":
        history[0, last, 0] = history[0, last - 1, 0]
        error = "repeated bias deposition at step 10"
    else:
        history[0, last, -2] *= np.nan if damage == "nan" else 2
        error = "sampling history at step 12" if damage == "nan" else "bias energy at step 12"
    np.save(path / "centroid_history.npy", history)
    with pytest.raises((ValueError, RuntimeError), match=error):
        run(16)
    assert (tmp_path / "first").read_bytes() == output


def test_duplicate_commit():
    state = state_from(walkers(), P=4)
    bias = NativeCentroidBias(make_bias("metad"))
    bias.setup(state, 0.5)
    bias.evaluate(2, state)
    bias.commit(2)
    with pytest.raises(RuntimeError, match="bias commit at step 2"):
        bias.commit(2)
    bias.close()
