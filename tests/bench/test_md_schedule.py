"""Exercise the benchmark's decisions and reporting without running dynamics on a GPU."""

import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import turbomace
from bench import md_schedule as study
from turbomace._repeated import _MPA
from turbomace.md import driver
from turbomace.model import TurboMACE


@pytest.fixture
def device(monkeypatch, tmp_path):
    model = object.__new__(TurboMACE)
    model.program = SimpleNamespace(ops=[SimpleNamespace(op=op) for op in _MPA.split()])
    model.r_max = 6.
    model.radial = "spline"
    model.dispersion = None
    model.precision = "fp32"
    path = tmp_path / "alloy.tmace"
    path.write_bytes(b"test model")
    for var in ("TM_DETERMINISTIC", "TM_SKIN_ROWS", "TM_JIT", "TM_CONV_ATOMIC"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TM_MD_NVT_TUNE", "0")
    monkeypatch.setenv("TM_MD_NVE_TUNE", "keep")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (32 << 30, 32 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(turbomace, "load", lambda *args, **kwargs: model)
    calls = []

    def run(self, structures, *, steps, temperature, return_stats):
        atom, = structures
        assert return_stats and self.trajectory_interval == 0
        cfg = dict(self._options, steps=steps, dt=self.timestep * .098, traj_interval=0, callback=None,
                   force_dev=False)
        item = SimpleNamespace(n=len(atom), numbers=atom.numbers, pbc=atom.pbc, cell=atom.cell.array,
                               velocities=atom.get_velocities(), cons=[], steps_done=0, schedule=None)
        dev = torch.device("cuda")
        decision = driver._fixed_cell_tuning(cfg, [item], dev, model)
        width = decision if decision is not None else driver.resolve_skin(self.skin, len(atom), True)
        width = max(width, driver._packed_skin(cfg, [item], dev, model))
        calls.append((width, decision))
        log = np.zeros(2, dtype=[("step", int), ("energy", float), ("stress", float, (3, 3))])
        log["step"] = [0, steps]
        if len(calls) == 6:  # first timed call only, an end-of-study comparison misses this
            log["energy"][-1] = .25
            log["stress"][-1, 2, 0] = .125
            atom.positions[0, 2] += .0625
        stats = driver.MDStats(skin=width, rebuilds=len(calls), steps=steps, atom_steps=steps * len(atom))
        return [driver.MDResult(atom, 0., False, steps, log)], stats

    monkeypatch.setattr(driver.MD, "run", run)
    return [str(path), "--precision", "fp32", "--systems", "hea500", "--thermostats", "langevin",
            "--timesteps", "1", "--rounds", "2", "--log-stress"], calls


@pytest.mark.parametrize("arms,policy", [
    (["default", "narrow"], [(2., 1.), (.64, .64)]),
    (["wide-control", "narrow"], [(1., None), (.64, .64)]),
    (["control", "default"], [(2., None), (2., 1.)]),
    (["control", "forced"], [(2., None), (2., 1.)]),
])
def test_alloy_matrix(device, tmp_path, arms, policy):
    argv, calls = device
    output = tmp_path / "report.json"
    original = driver._fixed_cell_tuning
    assert study.main(argv + ["--arms", *arms, "--output", str(output)]) == 0
    assert driver._fixed_cell_tuning is original
    assert os.environ["TM_MD_NVT_TUNE"] == "0" and os.environ["TM_MD_NVE_TUNE"] == "keep"
    report = json.loads(output.read_text())
    assert report["sha256"] == hashlib.sha256(b"test model").hexdigest()
    assert report["arms"] == arms
    case, = report["cases"]
    assert case["default_skin"] == 2. and case["default_tuned_skin"] == 1.
    assert case["seed"] == 19482 + 500
    assert calls == [(2., 1.)] + policy * 2 + (policy + policy[::-1]) * 2
    assert [s["arm"] for s in case["samples"]] == (arms + arms[::-1]) * 2
    assert [s["rebuilds"] for s in case["samples"]] == list(range(6, 14))
    assert len(case["runs"][arms[0]]) == 4
    assert case[arms[0] + "_atom_steps_s"] > 0
    assert case["dpos"] == pytest.approx(.0625) and case["dstress_gpa"] == .125
    assert case["denergy"] == .25 and case["checks"][-1]["denergy"] == 0.


@pytest.mark.parametrize("bath,dt", [("nve", ".5"), ("nhc", "2"), ("gjf", "1"), ("andersen", ".5"),
                                      ("bussi", "2"), ("berendsen", "2")])
def test_original_forced_study(device, bath, dt):
    argv, calls = device
    assert study.main(argv + ["--systems", "si512", "--thermostats", bath, "--timesteps", dt]) == 0
    assert calls[0][1] is None and calls[-2][1] is not None


def test_reject_missed_dispatch_and_restore_environment(device, monkeypatch):
    argv, _ = device
    original = driver._fixed_cell_tuning
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (8, 0))
    with pytest.raises(RuntimeError, match="narrow schedule unavailable"):
        study.main(argv + ["--arms", "default", "narrow"])
    with pytest.raises(RuntimeError, match="forced schedule unavailable"):
        study.main(argv)
    assert driver._fixed_cell_tuning is original
    assert os.environ["TM_MD_NVT_TUNE"] == "0" and os.environ["TM_MD_NVE_TUNE"] == "keep"


def test_noop_and_invalid_logs(device):
    argv, _ = device
    with pytest.raises(RuntimeError, match="same schedule"):
        study.main(argv + ["--arms", "default", "forced"])
    a = SimpleNamespace(log=np.zeros(1, dtype=[("step", int)]))
    b = SimpleNamespace(log=np.ones(1, dtype=[("step", int)]))
    with pytest.raises(RuntimeError, match="matching"):
        study.compare(a, b)


@pytest.mark.parametrize("options", [["--rounds", "0"], ["--timesteps", "nan"], ["--steps", "127"],
                                     ["--arms", "control", "control"], ["--arms", "control", "narrow"],
                                     ["--arms", "wide-control", "narrow", "--timesteps", "1", "--thermostats", "nve"]])
def test_bad_options(options):
    with pytest.raises(SystemExit, match="2"):
        study.main(["model", *options])


def test_reject_aborted_trajectory(device, monkeypatch):
    argv, _ = device
    original = driver.MD.run

    def fail(*args, **kwargs):
        results, stats = original(*args, **kwargs)
        results[0].failed = True
        return results, stats

    monkeypatch.setattr(driver.MD, "run", fail)
    with pytest.raises(RuntimeError, match="single uninterrupted"):
        study.main(argv)


def test_model_cannot_be_overwritten(device):
    argv, _ = device
    with pytest.raises(SystemExit, match="2"):
        study.main(argv + ["--output", argv[0]])


@pytest.mark.cuda
def test_live_alloy(tmp_path, monkeypatch):
    model = os.getenv("TM_REPEATED_MPA0")
    if not model or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100 and TM_REPEATED_MPA0")
    for var in ("TM_DETERMINISTIC", "TM_SKIN_ROWS", "TM_JIT", "TM_CONV_ATOMIC"):
        monkeypatch.delenv(var, raising=False)
    path = tmp_path / "alloy.json"
    study.main([model, "--precision", "fp32", "--systems", "hea500", "--thermostats", "langevin", "bussi",
                "--timesteps", "1", "--steps", "128", "--rounds", "1", "--log-stress",
                "--arms", "default", "narrow", "--output", str(path)])
    cases = json.loads(path.read_text())["cases"]
    assert len(cases) == 2
    for case in cases:
        assert case["default_skin"] == 2 and case["narrow_skin"] == .64
        assert len(case["checks"]) == 2 and np.isfinite(case["dstress_gpa"])


def test_missing_stress_and_nonfinite_results(device, monkeypatch):
    argv, _ = device
    original = driver.MD.run

    def broken(*args, **kwargs):
        results, stats = original(*args, **kwargs)
        result, = results
        if drop:
            result.log = result.log[["step", "energy"]]
        else:
            result.log["stress"][-1] = np.nan
        return results, stats

    monkeypatch.setattr(driver.MD, "run", broken)
    drop = True
    with pytest.raises(RuntimeError, match="missing requested"):
        study.main(argv)
    drop = False
    with pytest.raises(RuntimeError, match="non-finite"):
        study.main(argv)
