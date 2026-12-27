"""Order, validation and diagnostic separation in the PIMD timing study (#1071)."""

from collections import Counter
from itertools import permutations
import json

import numpy as np
import pytest

from bench import pimd_schedule as study


@pytest.fixture
def model(monkeypatch):
    from ase.build import molecule
    import turbomace
    from support.pimd_helpers import HarmonicTrap

    trap = HarmonicTrap(.4)
    monkeypatch.setattr(turbomace, "load", lambda path, **kw: trap)
    monkeypatch.setattr(study, "water_box", lambda n: molecule("H2O"))
    monkeypatch.delenv("TM_PROFILE", raising=False)
    return trap


def test_schedule_orders_and_repeat_diagnostics(tmp_path, monkeypatch, model):
    import turbomace.pimd as api
    from bench import pimd as bench

    calls = []
    original = api.pimd

    def run(*args, **kwargs):
        calls.append((kwargs["mode_state"], kwargs["combine_thermostat"], kwargs["steps"], kwargs.get("return_stats")))
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "pimd", run)
    path = tmp_path / "model.tmace"
    path.write_bytes(b"example")
    output = tmp_path / "out" / "schedule.json"
    bench.main(["schedule", "--device", "cpu", "--model", str(path), "--molecules", "1", "--walkers", "3",
                "--beads", "4", "--steps", "5", "--warmup", "2", "--log-interval", "3", "--output", str(output)])
    data = json.loads(output.read_text())
    assert len(calls) == 24
    assert [c[2] for c in calls] == [2] * 3 + [5] * 21
    assert [bool(c[3]) for c in calls] == [False] * 21 + [True] * 3
    assert Counter(map(tuple, data["orders"])) == Counter(permutations(("beads", "modes", "joined")))
    settings = {"beads": (False, False), "modes": (True, False), "joined": (True, True)}
    assert [c[:2] for c in calls[3:-3]] == [settings[a] for order in data["orders"] for a in order]
    assert data["bead_atoms"] == 36 and all(n == 36 for n in model.batch_atoms)
    assert len(data["meta"]["model_sha256"]) == len(data["structure_sha256"]) == 64
    assert data["meta"]["walkers"] == 3
    assert len(data["meta"]["runtime"]["cpu_extension_sha256"]) == 64
    assert set(data["comparisons"]) == {"modes_vs_beads", "joined_vs_modes", "joined_vs_beads"}
    assert data["modes_vs_beads_max_abs"]["beads"] < 1.e-12
    for arm in data["arms"].values():
        assert len(arm["samples"]) == 6 and arm["repeats_bitwise_equal"]
        median = np.median([s["wall_s"] for s in arm["samples"]])
        assert arm["median_ms_per_step"] == pytest.approx(1e3 * median / 5)
        assert arm["bead_atom_steps_per_s"] == pytest.approx(36 * 5 / median)
        assert arm["profile"]["stage_ms_per_step"]["propagation"] > 0
        assert arm["profile"]["step_graph_replays"] == 0
        assert max(arm["profile"]["max_abs_from_first"].values()) == 0
    assert len({a["samples"][0]["results_sha256"] for a in data["arms"].values()}) >= 2
    for key, pair in data["comparisons"].items():
        b, a = (data["arms"][name]["samples"] for name in key.split("_vs_"))
        expected = [y["wall_s"] / x["wall_s"] - 1 for x, y in zip(a, b, strict=True)]
        assert pair["change_fractions"] == expected
        assert pair["median_change_fraction"] == pytest.approx(np.median(expected))


@pytest.mark.parametrize("mistake,call,message", [
    ("id", 1, "incomplete PIMD batch"),
    ("nonfinite", 4, "non-finite"),
    ("shape", 11, "bead shape"),
    ("cadence", 21, "incomplete log"),
    ("wrong arm", 16, "unexpected PIMD"),
    ("profile", 24, "propagation profile"),
])
def test_schedule_checks_each_run(monkeypatch, model, mistake, call, message):
    import turbomace.pimd as api

    original = api.pimd
    calls = 0

    def run(*args, **kwargs):
        nonlocal calls
        calls += 1
        out = original(*args, **kwargs)
        if calls == call:
            if mistake == "profile":
                out[1].steps = 0
            elif mistake == "id":
                out[0].structure_id = 5
            elif mistake == "nonfinite":
                out[0].bead_momenta[0, 0, 0] = np.nan
            elif mistake == "shape":
                out[0].beads = out[0].beads[:1]
            elif mistake == "cadence":
                out[0].log["step"][0] = 1
            elif mistake == "wrong arm":
                out[0].config["mode_state"] = not kwargs["mode_state"]
        return out

    monkeypatch.setattr(api, "pimd", run)
    with pytest.raises(RuntimeError, match=message):
        study.compare(model, device="cpu", molecules=1, walkers=1, beads=2, steps=2, warmup=1,
                      rounds=1, log_interval=10, skin=.5)
    assert calls == call


def test_cuda_schedule_memory_and_replays_with_stand_ins(monkeypatch, tmp_path, model):
    from types import SimpleNamespace
    import torch
    import turbomace.pimd as api

    original = api.pimd
    resets = []
    syncs = []

    def run(*args, **kwargs):
        out = original(*args, **kwargs)
        if kwargs.get("return_stats"):
            out[1].step_graph_setup_s = .0001
            out[1].step_graph_captures = 2
            out[1].step_graph_replays = 2 * (kwargs["steps"] - 1)
        return out

    monkeypatch.setattr(api, "pimd", run)
    monkeypatch.setattr(study, "_runtime_metadata", lambda torch, core, device: {"device": device})
    monkeypatch.setattr(study, "_sync", lambda device: syncs.append(device))
    monkeypatch.setattr(study, "engine_device_bytes", lambda model: 8192)
    monkeypatch.delenv("TM_PIMD_GRAPH", raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: SimpleNamespace(uuid="GPU-test"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: resets.append(1))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: len(resets) * 1024)
    path = tmp_path / "model.tmace"
    path.write_bytes(b"example")
    output = tmp_path / "schedule.json"
    study.main(["--model", str(path), "--molecules", "1", "--beads", "2", "--steps", "3", "--warmup", "1",
                "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["meta"]["gpu_uuid"] == "GPU-test"
    assert len(resets) == 18 and syncs == ["cuda"] * 36
    arms = report["arms"].values()
    assert all(a["profile"]["step_graph_replays"] == 4 for a in arms)
    assert all(s["engine_device_bytes"] == 8192 for a in arms for s in a["samples"])
    assert sorted(s["peak_torch_bytes"] for a in arms for s in a["samples"]) == list(range(1024, 19 * 1024, 1024))


def test_half_step_profile_requires_real_replays():
    from turbomace.pimd.driver import PIMDStats

    stats = PIMDStats(steps=3, step_graph_captures=2, step_graph_replays=4, step_graph_setup_s=.002)
    stats.times["propagation"] = .006
    got = study._profile(stats, 3, True)
    assert got["step_graph_setup_s"] == .002 and got["stage_ms_per_step"]["propagation"] == 2.
    assert got["step_graph_captures"] == 2 and got["step_graph_replays"] == 4
    with pytest.raises(RuntimeError, match="unexpected step graph"):
        study._profile(stats, 3, False)
    for captures, launches in ((1, 5), (2, 3), (6, 0)):
        stats.step_graph_captures, stats.step_graph_replays = captures, launches
        with pytest.raises(RuntimeError, match="half-step capture or replay"):
            study._profile(stats, 3, True)


@pytest.mark.parametrize("flags", [["--rounds", "0"], ["--steps", "0"], ["--log-interval", "-1"],
                                   ["--skin", "nan"], ["--skin", "-0.1"], []])
def test_bad_controls_fail_before_model_load(flags, monkeypatch):
    monkeypatch.setenv("TM_PROFILE", "0" if flags else "1")
    with pytest.raises(SystemExit) as error:
        study.main(["--model", "missing.tmace", *flags])
    assert error.value.code == 2
