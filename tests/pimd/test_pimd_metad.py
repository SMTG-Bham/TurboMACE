"""Stage 3: restricted well-tempered metadynamics on the centroid, and its coordinated restart.

PLUMED 2.10.2's METAD deposits no hill on its first update. A fresh run therefore has hills at steps PACE, 2 PACE,
..., and a restart (HILLS restored from the checkpoint's snapshot, a non-propagating update at the checkpoint
step) neither repeats nor loses one, whether the checkpoint falls before, on or after a deposition step. Hill
times and counts match exactly; PLUMED reads the restored hills back from text, so centres, heights, biases and
trajectories agree to the recorded tolerances (rounding level here), not bit for bit.
"""

HILL_RTOL = 1e-12  # centres and heights after a restart
TRAJ_ATOL = 1e-12  # A, bead positions after 15 steps
BIAS_RTOL = 1e-10


def same_hills(a, b):
    assert a.shape == b.shape
    np.testing.assert_array_equal(a[:, 0], b[:, 0])  # deposition times: exact
    np.testing.assert_allclose(a[:, 1:], b[:, 1:], rtol=HILL_RTOL, atol=1e-15)

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace.pimd import PlumedBias, pimd, read_colvar
from turbomace.pimd.plumed import plumed_kernel, validate_input

torch.set_default_dtype(torch.float64)


def _has_plumed():
    try:
        import plumed  # noqa: F401
    except ImportError:
        return False
    k = plumed_kernel()
    return bool(k) and Path(k).exists()


needs_plumed = pytest.mark.skipif(not _has_plumed(), reason="needs PLUMED's binding and kernel (PLUMED_KERNEL)")
DT = 0.5


def metad_input(d, pace, extra=""):
    d.mkdir(parents=True, exist_ok=True)
    p = d / "plumed.dat"
    p.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d1: DISTANCE ATOMS=1,2 NOPBC
m: METAD ARG=d1 SIGMA=0.05 HEIGHT=0.02 PACE={pace} BIASFACTOR=8 FILE={d}/HILLS {extra}
PRINT ARG=d1,m.bias STRIDE=1 FILE={d}/COLVAR
""")
    return p


def hills(d):
    rows = [line.split() for line in (d / "HILLS").read_text().splitlines() if line and not line.startswith("#")]
    return np.array([[float(x) for x in r] for r in rows])


def test_metad_subset(tmp_path):
    ok = metad_input(tmp_path / "ok", 3).read_text()
    assert validate_input(ok, allow_metad=True)["metad"] == [f"{tmp_path}/ok/HILLS"]
    base = f"m: METAD ARG=d SIGMA=0.1 HEIGHT=0.1 PACE=5 BIASFACTOR=10 FILE={tmp_path}/H"
    for extra, msg in (("ADAPTIVE=DIFF", "ADAPTIVE"), ("GRID_MIN=0", "GRID_MIN"), ("WALKERS_N=2", "WALKERS_N"),
                       ("ACCELERATION", "ACCELERATION"), ("CALC_RCT", "CALC_RCT"), ("TAU=1", "TAU"),
                       ("INTERVAL=0,1", "INTERVAL")):
        with pytest.raises(ValueError, match=msg):
            validate_input(f"{base} {extra}", allow_metad=True)
    with pytest.raises(ValueError, match="BIASFACTOR"):
        validate_input(base.replace("BIASFACTOR=10", "BIASFACTOR=1"), allow_metad=True)
    with pytest.raises(ValueError, match="TEMP"):
        validate_input(base + " TEMP=310", allow_metad=True, temperature=300.0)
    with pytest.raises(ValueError, match="absolute"):
        validate_input(base.replace(f"FILE={tmp_path}/H", "FILE=HILLS"), allow_metad=True)
    with pytest.raises(ValueError, match="missing"):
        validate_input(base.replace(" PACE=5", ""), allow_metad=True)


KW = dict(beads=4, temperature=300.0, timestep=DT, seed=3, log_interval=1, init="free")


def walkers():
    return [Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]]), Atoms("H2", positions=[[0, 0, 0], [1.2, 0, 0]])]


@needs_plumed
def test_hill_schedule_of_a_fresh_run(tmp_path):
    steps, pace = 12, 3
    inputs = [metad_input(tmp_path / f"w{w}", pace) for w in range(2)]
    res = pimd(walkers(), HarmonicTrap(0.5), steps=steps, bias=PlumedBias(inputs), **KW)
    for w in range(2):
        h = hills(tmp_path / f"w{w}")
        np.testing.assert_allclose(h[:, 0], DT * pace * np.arange(1, steps // pace + 1))  # none at step 0
        assert h[0, 3] == pytest.approx(0.02 * 8 / 7, rel=1e-6)  # first height HEIGHT * gamma/(gamma - 1)
        assert np.all(h[1:, 3] < h[0, 3])  # well tempering lowers later hills where the bias has grown
        col = read_colvar(tmp_path / f"w{w}" / "COLVAR")
        np.testing.assert_allclose(col["m.bias"], res[w].log["bias"], rtol=0, atol=6e-7)  # COLVAR: 6 decimals
    assert res[0].config["bias"]["metad"] is True


@needs_plumed
@pytest.mark.parametrize("pace,stop", [(1, 6), (3, 5), (3, 6), (3, 7)])
def test_restart_before_on_and_after_deposition(tmp_path, pace, stop):
    """Checkpoints just before (5), on (6) and after (7) a PACE=3 deposition and at PACE=1 give the hills, biases
    and trajectory of the uninterrupted run."""
    steps = 15
    ref_in = [metad_input(tmp_path / "ref" / f"w{w}", pace) for w in range(2)]
    ref = pimd(walkers(), HarmonicTrap(0.5), steps=steps, bias=PlumedBias(ref_in), **KW)
    run_in = [metad_input(tmp_path / "run" / f"w{w}", pace) for w in range(2)]
    ck = tmp_path / "run" / "checkpoint"
    pimd(walkers(), HarmonicTrap(0.5), steps=stop, bias=PlumedBias(run_in), checkpoint_dir=ck, **KW)
    snap = list((ck / f"step{stop:010d}" / "files").iterdir())
    assert len(snap) == 2  # one HILLS snapshot per walker
    again = pimd(walkers(), HarmonicTrap(0.5), steps=steps, bias=PlumedBias(run_in), checkpoint_dir=ck, **KW)
    for w in range(2):
        same_hills(hills(tmp_path / "run" / f"w{w}"), hills(tmp_path / "ref" / f"w{w}"))
        a = read_colvar(tmp_path / "run" / f"w{w}" / "COLVAR")
        b = read_colvar(tmp_path / "ref" / f"w{w}" / "COLVAR")
        np.testing.assert_array_equal(a["time"], b["time"])
        np.testing.assert_allclose(a["m.bias"], b["m.bias"], rtol=1e-6, atol=1e-6)  # printed with 6 decimals
        np.testing.assert_allclose(again[w].beads, ref[w].beads, rtol=0, atol=TRAJ_ATOL)
        np.testing.assert_allclose(again[w].log["bias"], ref[w].log["bias"], rtol=BIAS_RTOL, atol=1e-15)
    assert os.path.exists(str(tmp_path / "run" / "w0" / "COLVAR") + ".continuation.json")


@needs_plumed
def test_older_checkpoint_with_newer_live_history(tmp_path):
    """Resuming from an older checkpoint after the run went on (and deposited more hills) restores the history of
    the checkpoint, never the newer live HILLS."""
    pace, steps = 2, 16
    ref_in = [metad_input(tmp_path / "ref" / f"w{w}", pace) for w in range(2)]
    ref = pimd(walkers(), HarmonicTrap(0.5), steps=steps, bias=PlumedBias(ref_in), **KW)
    run_in = [metad_input(tmp_path / "run" / f"w{w}", pace) for w in range(2)]
    ck = tmp_path / "run" / "checkpoint"
    pimd(walkers(), HarmonicTrap(0.5), steps=12, bias=PlumedBias(run_in), checkpoint_dir=ck, checkpoint_interval=6,
         keep=2, **KW)
    assert len(hills(tmp_path / "run" / "w0")) == 6
    (ck / "latest").write_text("step0000000006\n")  # as if the step-12 checkpoint had never been published
    again = pimd(walkers(), HarmonicTrap(0.5), steps=steps, bias=PlumedBias(run_in), checkpoint_dir=ck, **KW)
    for w in range(2):
        same_hills(hills(tmp_path / "run" / f"w{w}"), hills(tmp_path / "ref" / f"w{w}"))
        np.testing.assert_allclose(again[w].beads, ref[w].beads, rtol=0, atol=TRAJ_ATOL)


@needs_plumed
def test_metad_fills_a_well(tmp_path):
    """Well-tempered metadynamics flattens the centroid distance's free energy: the bias grows over the run and the
    distance explores far more than in the unbiased trap."""
    inputs = [metad_input(tmp_path / f"w{w}", 10) for w in range(4)]
    structures = [Atoms("H2", positions=[[0, 0, 0], [1.0 + 0.1 * w, 0, 0]]) for w in range(4)]
    kw = dict(KW, log_interval=10, trajectory_interval=10)
    biased = pimd(structures, HarmonicTrap(2.0), steps=4000, bias=PlumedBias(inputs), **kw)
    plain = pimd(structures, HarmonicTrap(2.0), steps=4000, **kw)
    assert np.mean([r.log["bias"][-50:].mean() for r in biased]) > 3 * np.mean([r.log["bias"][:50].mean()
                                                                             for r in biased])
    spread = lambda res: np.std(np.concatenate([np.linalg.norm(r.trajectory[:, 1] - r.trajectory[:, 0], axis=-1)
                                                for r in res]))  # noqa: E731
    assert spread(biased) > 1.3 * spread(plain)


# ------------------------------------------------------------------------------------- replay oracle (#735)

def _needs_driver():
    if not _has_plumed():
        return True
    from support.plumed_replay import plumed_binary

    return plumed_binary() is None


needs_driver = pytest.mark.skipif(_needs_driver(), reason="needs PLUMED's binding, kernel and driver")


def full_input(d, pace):
    """``metad_input`` with HILLS and COLVAR at full precision, as the replay needs."""
    p = metad_input(d, pace, extra="FMT=%24.17g")
    p.write_text(p.read_text().replace(f"FILE={d}/COLVAR", f"FILE={d}/COLVAR FMT=%24.17g"))
    return p


def _kt():
    from turbomace import units

    return units.kB * KW["temperature"]


def _replays(tmp_path, inputs):
    from support.plumed_replay import assert_replays

    for w, p in enumerate(inputs):
        assert_replays(p, _kt(), DT, tmp_path / f"replay{w}")


@pytest.mark.parametrize("timestep", [0.0, -0.5, np.inf, np.nan])
def test_metad_replay_refuses_invalid_timestep(tmp_path, timestep):
    from support.plumed_replay import replay_metad

    with pytest.raises(ValueError, match="timestep_fs"):
        replay_metad(full_input(tmp_path, 2), _kt(), timestep, tmp_path)


@pytest.mark.parametrize("rows,reason", [
    ("", "need COLVAR rows"),
    ("nan 1 0", "non-finite"),
    ("0 inf 0", "non-finite"),
    ("0 1 nan", "non-finite"),
    ("0.0000000001 1 0", "start at time 0"),
    ("0 1 0\n0 1 0", "increase strictly"),
    ("0 1 0\n0.45 1 0", "rows are not every"),
])
def test_metad_replay_checks_trace_before_driver(tmp_path, rows, reason):
    from support.plumed_replay import replay_metad

    path = full_input(tmp_path, 2)
    (tmp_path / "COLVAR").write_text("#! FIELDS time d1 m.bias\n" + rows + "\n")
    with pytest.raises(ValueError, match=reason):
        replay_metad(path, _kt(), DT, tmp_path)


@pytest.mark.parametrize("key", ["STRIDE", "PACE"])
def test_metad_replay_rejects_nonpositive_intervals(tmp_path, key):
    from support.plumed_replay import replay_metad

    path = full_input(tmp_path, 1)
    path.write_text(path.read_text().replace(f"{key}=1", f"{key}=0"))
    with pytest.raises(ValueError, match=f"{key} must be positive"):
        replay_metad(path, _kt(), DT, tmp_path)


@pytest.mark.parametrize("options", ["WALKERS_MPI", "WALKERS_N=2 WALKERS_ID=0 WALKERS_DIR=/unused"])
def test_single_colvar_replay_refuses_shared_histories(tmp_path, options):
    from support.plumed_replay import replay_metad

    path = metad_input(tmp_path, 1, extra=options)
    with pytest.raises(ValueError, match="shared walker history"):
        replay_metad(path, _kt(), DT, tmp_path)


def test_metad_replay_checks_temperature(tmp_path):
    from support.plumed_replay import replay_metad

    with pytest.raises(ValueError, match="kt_ev"):
        replay_metad(full_input(tmp_path, 2), np.nan, DT, tmp_path)


def test_replay_rejects_nonfinite_hill(tmp_path):
    from support.plumed_replay import read_hills

    path = tmp_path / "HILLS"
    path.write_text("#! FIELDS time d1 sigma_d1 height biasf\n1 2 0.2 nan 8\n")
    with pytest.raises(ValueError, match="non-finite deposition"):
        read_hills(path)


@needs_driver
@pytest.mark.parametrize("under_run", [False, True])
def test_metad_replay_preserves_finished_run(tmp_path, monkeypatch, under_run):
    """The replay may use the run directory or a relative parent containing spaces."""
    from support.plumed_replay import assert_replays

    inputs = [full_input(tmp_path / f"w{w}", 2) for w in range(2)]
    pimd(walkers(), HarmonicTrap(0.5), steps=5, bias=PlumedBias(inputs), **KW)
    run = inputs[0].parent
    saved = {name: (run / name).read_bytes() for name in ("plumed.dat", "COLVAR", "HILLS")}
    monkeypatch.chdir(tmp_path)
    parent = run if under_run else "test outputs/replay"
    for _ in range(2):
        assert_replays(inputs[0], _kt(), DT, parent)
        assert saved == {name: (run / name).read_bytes() for name in saved}


@needs_driver
@pytest.mark.parametrize("pace,stop", [(1, 6), (3, 5), (3, 6), (3, 7)])
def test_plumed_driver_replays_restarted_runs(tmp_path, pace, stop):
    """PLUMED's driver, fed each walker's COLVAR from step 0, rebuilds the hills and the bias at every row of a run
    resumed just before, on or after a deposition, to 1e-10 and with the same hill times; no reference run."""
    inputs = [full_input(tmp_path / f"w{w}", pace) for w in range(2)]
    ck = tmp_path / "checkpoint"
    pimd(walkers(), HarmonicTrap(0.5), steps=stop, bias=PlumedBias(inputs), checkpoint_dir=ck, **KW)
    pimd(walkers(), HarmonicTrap(0.5), steps=15, bias=PlumedBias(inputs), checkpoint_dir=ck, **KW)
    _replays(tmp_path, inputs)


@needs_driver
def test_plumed_driver_replays_a_resume_from_an_older_checkpoint(tmp_path):
    """Resuming from an older checkpoint after the run deposited more hills replays as one run."""
    inputs = [full_input(tmp_path / f"w{w}", 2) for w in range(2)]
    ck = tmp_path / "checkpoint"
    pimd(walkers(), HarmonicTrap(0.5), steps=12, bias=PlumedBias(inputs), checkpoint_dir=ck, checkpoint_interval=6,
         keep=2, **KW)
    (ck / "latest").write_text("step0000000006\n")
    pimd(walkers(), HarmonicTrap(0.5), steps=16, bias=PlumedBias(inputs), checkpoint_dir=ck, **KW)
    _replays(tmp_path, inputs)


@needs_driver
@pytest.mark.parametrize("mutation", ["lost", "repeated", "other walker"])
def test_plumed_driver_replay_catches_a_corrupted_restart(tmp_path, mutation):
    """The oracle fails a resumed run whose restored history lost its last hill, repeated it, or came from the
    other walker (the checkpoint's HILLS snapshots edited before resuming). The checkpoint is on a deposition step
    (6, PACE=3): the driver's own restart check compares the restarted bias with the saved one only off deposition
    steps (#735), so there the replay is the check that catches it."""
    pace, stop = 3, 6
    inputs = [full_input(tmp_path / f"w{w}", pace) for w in range(2)]
    ck = tmp_path / "checkpoint"
    pimd(walkers(), HarmonicTrap(0.5), steps=stop, bias=PlumedBias(inputs), checkpoint_dir=ck, **KW)
    snap = ck / f"step{stop:010d}" / "files"
    mine, other = snap / "walker0_metad0", snap / "walker1_metad0"
    lines = mine.read_text().splitlines(keepends=True)
    last = max(i for i, line in enumerate(lines) if not line.startswith("#"))
    if mutation == "lost":
        del lines[last]
        mine.write_text("".join(lines))
    elif mutation == "repeated":
        mine.write_text("".join(lines + [lines[last]]))
    else:
        mine.write_text(other.read_text())
    pimd(walkers(), HarmonicTrap(0.5), steps=15, bias=PlumedBias(inputs), checkpoint_dir=ck, **KW)
    from support.plumed_replay import assert_replays

    with pytest.raises(AssertionError):
        assert_replays(inputs[0], _kt(), DT, tmp_path / "replay0")
    assert_replays(inputs[1], _kt(), DT, tmp_path / "replay1")  # the untouched walker still replays


@needs_plumed
@pytest.mark.parametrize("mutation", ["lost", "repeated", "other walker"])
def test_restart_refuses_a_history_that_does_not_reproduce_the_saved_bias(tmp_path, mutation):
    """The driver re-evaluates a restarted bias at the checkpoint and raises unless it gives the bias energy the
    checkpoint saved (#735). The checkpoint at step 7 (PACE=3) holds the hills of steps 3 and 6; a snapshot with
    one of them lost, one repeated, or the other walker's history is refused before the run moves on. Untouched,
    the same restart runs (the tests above, at checkpoints on, before and after a deposition)."""
    stop, pace = 7, 3
    run_in = [metad_input(tmp_path / f"w{w}", pace) for w in range(2)]
    ck = tmp_path / "checkpoint"
    pimd(walkers(), HarmonicTrap(0.5), steps=stop, bias=PlumedBias(run_in), checkpoint_dir=ck, **KW)
    files = ck / f"step{stop:010d}" / "files"
    snap = sorted(files.iterdir())
    assert [p.name for p in snap] == ["walker0_metad0", "walker1_metad0"]
    lines = snap[0].read_text().splitlines(keepends=True)
    header = [line for line in lines if line.startswith("#")]
    rows = [line for line in lines if not line.startswith("#")]
    assert len(rows) == 2
    if mutation == "lost":
        snap[0].write_text("".join(header + rows[:1]))
    elif mutation == "repeated":
        snap[0].write_text("".join(header + rows + rows[-1:]))
    else:
        snap[0].write_text(snap[1].read_text())
    with pytest.raises(RuntimeError, match=f"does not reproduce the checkpoint's bias energy at step {stop} "
                                           r"\(walker 0: "):
        pimd(walkers(), HarmonicTrap(0.5), steps=12, bias=PlumedBias(run_in), checkpoint_dir=ck, **KW)


@needs_plumed
def test_restart_check_reads_full_precision_hills_and_skips_a_set_format(tmp_path):
    """Over 350 hills (PACE=2) and a checkpoint off a deposition step, PLUMED's default HILLS format reproduces the
    saved bias to the check's 1e-10; with FMT=%10.6f the restored bias is off by about 1e-6 relative, by the
    user's choice of precision, so that walker is not compared and the restart runs."""
    for fmt in ("", "FMT=%10.6f"):
        run_in = [metad_input(tmp_path / fmt[-4:] / f"w{w}", 2, fmt) for w in range(2)]
        ck = tmp_path / fmt[-4:] / "checkpoint"
        pimd(walkers(), HarmonicTrap(0.5), steps=701, bias=PlumedBias(run_in), checkpoint_dir=ck, **KW)
        pimd(walkers(), HarmonicTrap(0.5), steps=705, bias=PlumedBias(run_in), checkpoint_dir=ck, **KW)
        assert len(hills(tmp_path / fmt[-4:] / "w0")) == 352


@needs_plumed
def test_a_step_updates_plumed_at_most_once(tmp_path):
    """The second self-check of #735: PLUMED's update (where METAD deposits) runs once per evaluated step. A second
    evaluation before the commit, a second commit and a commit of another step all raise, naming the steps, and
    the history holds exactly one hill per committed deposition step (PACE=1; none on PLUMED's first update)."""
    from support.pimd_helpers import state_from

    state = state_from(walkers(), P=2)
    bias = PlumedBias([metad_input(tmp_path / f"w{w}", 1) for w in range(2)])
    bias.setup(state, DT)
    try:
        bias.evaluate(1, state)
        with pytest.raises(RuntimeError, match="step 1 was evaluated but not committed"):
            bias.evaluate(1, state)
        with pytest.raises(RuntimeError, match="commit for step 2, but step 1 is pending"):
            bias.commit(2)
        bias.commit(1)
        with pytest.raises(RuntimeError, match="commit for step 1, but step None is pending"):
            bias.commit(1)
        bias.evaluate(2, state)
        bias.commit(2)
    finally:
        bias.close()
    for w in range(2):
        np.testing.assert_array_equal(hills(tmp_path / f"w{w}")[:, 0], [DT * 2])  # none on the first update
