"""Validate the shared OPES comparison without requiring a cluster."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bench import shared_opes as bench


@pytest.mark.parametrize("bad", ["--beads 0", "--seed -1", "--repeats 0", "--checkpoint-interval 2",
                                 "--steps 100", "--steps 201", "--checkpoint-interval 0"])
def test_unequal_or_incomplete_intervals(tmp_path, bad):
    with pytest.raises(SystemExit):
        bench._parse(["--model", "water.tmace", "--run-dir", str(tmp_path), *bad.split()])


def test_pair_state_output(tmp_path):
    plain = bench._input(tmp_path, 10, False)
    checked = bench._input(tmp_path, 10, True)
    assert f"STATE_WFILE={tmp_path}/STATE STATE_WSTRIDE=10" in plain
    assert "STATE_RFILE" not in plain
    assert plain == checked.replace(f" STATE_RFILE={tmp_path}/STATE", "")


def _fixture(folder):
    time = np.arange(11) * .25
    angle = np.arange(11) * .01 + 1.7
    bias = angle + .1
    for rank in range(2):
        np.savetxt(folder / f"COLVAR.{rank}", np.column_stack([time, angle + rank, bias]))
    kernels = np.ones((4, 5))
    kernels[:, 0] = np.repeat(time[5::5], 2)
    kernels[:, 1] = np.column_stack([angle[5::5], angle[5::5] + 1]).ravel()
    np.savetxt(folder / "KERNELS", kernels)
    np.savetxt(folder / "STATE", [[time[-1], angle[-1], 1., 1.]])
    return SimpleNamespace(beads=np.ones((2, 3, 3)), bead_momenta=np.zeros((2, 3, 3)),
                           log={"bias": bias, "potential": -bias})


@pytest.mark.parametrize("file,error", [("COLVAR.0", "COLVAR clock"), ("KERNELS", "shared kernel"),
                                        ("STATE", "stale final")])
def test_missing_or_stale_history(tmp_path, file, error):
    result = _fixture(tmp_path)
    data = np.loadtxt(tmp_path / file, ndmin=2)
    data[-1, 0] = 0.
    np.savetxt(tmp_path / file, data)
    with pytest.raises(ValueError, match=error):
        bench._observe(tmp_path, result, 0, 2, 10)


def test_walker_order_and_final_state(tmp_path):
    result = _fixture(tmp_path)
    first = bench._observe(tmp_path, result, 0, 2, 10)
    second = bench._observe(tmp_path, result, 1, 2, 10)
    assert set(first) - set(second) == {"kernels", "state"}
    assert not any(bench._errors(first, first).values())
    with pytest.raises(ValueError, match="fields"):
        bench._errors(first, second)
    np.savetxt(tmp_path / "KERNELS", first["kernels"][[1, 0, 2, 3]])
    with pytest.raises(ValueError, match="kernel order"):
        bench._observe(tmp_path, result, 0, 2, 10)
    result.beads[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        bench._observe(tmp_path, result, 1, 2, 10)
    result.log["bias"][1] += .5
    with pytest.raises(ValueError, match="sampled bias"):
        bench._observe(tmp_path, result, 1, 2, 10)


def test_missing_agreement():
    group = object.__new__(bench._TimedReplicas)
    group.samples = {k: [.0001] for k in ("model and inputs", "checkpoint", "shared history",
                                         "read shared history", "checkpoint step and history")}
    group.samples.update(evaluation=[.01] * 10, deposition=[.01] * 10)
    assert group.profile(1, True, 10)["deposition"]["count"] == 10
    with pytest.raises(RuntimeError, match="evaluation"):
        group.profile(1, False, 10)
    del group.samples["model and inputs"]
    with pytest.raises(RuntimeError, match="model and inputs"):
        group.profile(1, True, 10)


def test_paired_makespans_and_failure_gate():
    def rows(a, b):
        return [dict(rank=i, seconds=v, max_abs={"bias": 0.}) for i, v in enumerate((a, b))]

    runs = [dict(name="plain", repeat=0, ranks=rows(1., 2.)),
            dict(name="checkpoint", repeat=0, ranks=rows(3., 1.)),
            dict(name="checkpoint", repeat=1, ranks=rows(1., 5.)),
            dict(name="plain", repeat=1, ranks=rows(4., 1.))]
    restart = [dict(suffix=row) for row in rows(10., 15.)]
    args = SimpleNamespace(repeats=2, beads=8, steps=100)
    report = bench._summary(runs, restart, 2, args)
    assert report["passed"]
    assert report["medians"]["plain"] == dict(seconds=3., bead_atom_steps_per_s=1600.)
    assert report["medians"]["checkpoint"]["seconds"] == 4.
    assert report["checkpoint_fraction"] == [.5, .25]
    assert report["median_checkpoint_fraction"] == .375
    runs[2]["ranks"][0]["max_abs"]["bias"] = 1.e-15
    assert not bench._summary(runs, restart, 2, args)["passed"]
    runs[2]["ranks"][0]["max_abs"]["bias"] = 0.
    restart[1]["suffix"]["max_abs"]["bias"] = 1.e-7
    assert not bench._summary(runs, restart, 2, args)["passed"]
    runs[1]["ranks"][1]["seconds"] = np.inf
    with pytest.raises(ValueError, match="timing"):
        bench._summary(runs, restart, 2, args)
    runs[1]["ranks"].pop()
    with pytest.raises(ValueError, match="rank list"):
        bench._summary(runs, restart, 2, args)


def test_mpi_shared_opes(tmp_path):
    kernel = os.environ.get("TM_PLUMED_MPI_KERNEL")
    launcher = os.environ.get("MPIEXEC", "mpiexec")
    if not kernel or find_spec("mpi4py") is None or not shutil.which(launcher):
        pytest.skip("needs TM_PLUMED_MPI_KERNEL with MPI and OPES, mpi4py and an MPI launcher")
    root = Path(__file__).resolve().parents[2]
    model = root / "python/turbomace_doctor/data/doctor.tmace"
    folder = tmp_path / "shared"
    env = dict(os.environ, PLUMED_KERNEL=kernel, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run([launcher, "-n", "2", sys.executable, "-m", "mpi4py", "-m", "turbomace_doctor",
                    "bench", "shared-opes",
                    "--model", str(model), "--run-dir", str(folder), "--steps", "20", "--beads", "2",
                    "--checkpoint-interval", "10", "--repeats", "1"], env=env, cwd=root, check=True, timeout=90)
    report = json.loads((folder / "results.json").read_text())
    assert report["summary"]["passed"]
    assert len(report["ranks"]) == 2
    for pair in report["restart"]:
        assert pair["prefix"]["profile"]["model and inputs"]["count"] == 1
        assert pair["suffix"]["profile"]["checkpoint step and history"]["count"] == 1
        assert pair["suffix"]["profile"]["evaluation"]["count"] == 10
    assert report["summary"]["restart_max_abs"]["kernels"] < 1.e-10
