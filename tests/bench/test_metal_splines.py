"""Host contracts for the separate Metal process-footprint and coefficient measurements."""
from copy import deepcopy

import numpy as np
import pytest

from bench import metal_splines as study


def memory(mode, size, peak=None):
    return {f"radial 4 {mode}": size, "spline_tables": size,
            "spline_tables_peak": size if peak is None else peak, "op_workspaces": 0}


def values():
    return dict(energy=np.ones(1), forces=np.arange(6.).reshape(2, 3), stress=np.zeros((1, 3, 3)))


@pytest.mark.parametrize("mode,size", [("cubic", 100), ("quintic", 80), ("exact", 0)])
def test_transition_overlap_and_thresholds(mode, size):
    assert study._transition(memory(mode, size, size + 32), 32, 80) == mode
    with pytest.raises(RuntimeError, match="overlap"):
        study._transition(memory(mode, size), 32, 80)
    if size:
        limit = 80 if mode == "quintic" else study.CUBIC
        with pytest.raises(RuntimeError, match="budget"):
            study._transition(memory(mode, limit + 1), 0, 80)


@pytest.mark.parametrize("record", [
    memory("cubic", 0), memory("exact", 1), memory("other", 20), memory("quintic", -1),
    dict(memory("quintic", 50), spline_tables=20), {}, {**memory("cubic", 4), "radial 9 exact": 0},
])
def test_inconsistent_radial_report_rejected(record):
    with pytest.raises(ValueError):
        study._mode(record)


@pytest.mark.parametrize("key,value", [
    ("forces", np.ones(6)), ("energy", np.ones(2)), ("stress", np.zeros((3, 3))), ("energy", np.array([np.nan])),
])
def test_outputs_reject_broadcasts_and_nonfinite_values(key, value):
    with pytest.raises(ValueError, match=key):
        study._outputs(dict(values(), **{key: value}), 2)


@pytest.mark.parametrize("change", ["output", "fixture", "program", "size", "mode", "none", "previous_failure"])
def test_growth_matches_control_across_processes(change):
    case, md_case = study._cases(0, 8, 2, 3, 100)
    grown_case, = study._cases(3, 8, 2, 3, 100)
    control = dict(case=case, mode="quintic", released=memory("quintic", 8), outputs_sha256=study._outputs(values(), 2),
                   accuracy={"passed": True}, provenance={"fixture_sha256": "cell", "program_sha256": "prog"})
    md = dict(control, case=md_case, md={"seconds": 1}, outputs_sha256="ignore-md-row")
    grown = dict(deepcopy(control), case=grown_case)
    if change == "output":
        other = values()
        # Identical shape and maximum component, with one changed force.
        other["forces"][0, 0] += 1e-14
        grown["outputs_sha256"] = study._outputs(other, 2)
    elif change in ("fixture", "program"):
        grown["provenance"][change + "_sha256"] = "different"
    elif change == "size":
        grown["released"] = memory("quintic", 9)
    elif change == "mode":
        grown["mode"] = "cubic"
    elif change == "previous_failure":
        grown["accuracy"]["passed"] = False
    study._compare_fresh([grown, control, md])
    assert grown["accuracy"]["passed"] == (change == "none")
    assert grown["accuracy"]["matches_fresh_outputs"] == (change != "output")
    assert grown["accuracy"]["matches_fresh_inputs"] == (change not in ("fixture", "program"))
    assert grown["accuracy"]["matches_fresh_allocation"] == (change not in ("mode", "size"))
    assert control["accuracy"] == {"passed": True}


@pytest.mark.parametrize("different", ["release", "forced", "neither"])
def test_worker_checks_all_static_predictions_without_increasing_timed_work(
        different, tmp_path, monkeypatch):
    from bench import suite
    import turbomace

    # Verify the worker protocol independently of Apple drivers.
    class Engine:
        def __init__(self, device):
            self.engine = self
            self.spline_mem_budget = 1 << 30
            self.calls = 0
            self.device = device
            self.forced = bool(engines)
            self.released = False
            engines.append(self)

        def memory_report(self):
            return memory("quintic", 80, 80 if self.forced or self.calls == 1 else 160)

        def release_workspace(self):
            self.released = True

        def compute(self, atoms):
            self.calls += 1
            result = values()
            if (different == "release" and self.released) or (
                different == "forced" and self.forced and self.device == "metal"
            ):
                result["forces"][1, 0] += 1e-12
            return result

    engines = []
    model = tmp_path / "stub.tmace"
    model.write_bytes(b"host-only worker control")
    monkeypatch.setattr(turbomace, "load", lambda model, device, **kw: Engine(device))
    monkeypatch.setattr(turbomace._core, "has_metal", True, raising=False)
    monkeypatch.setattr(turbomace._core, "metal_devices", lambda: ["test"], raising=False)
    monkeypatch.setattr(suite, "_runtime_metadata", lambda *a: {"gpu": {}})
    monkeypatch.setattr(suite, "_footprint_bytes", lambda **kw: 10)
    monkeypatch.setattr(study, "_fixture", lambda n, make=study._fixture: make(n)[:2])
    monkeypatch.setenv("TM_METAL_QUINTIC", "1")
    row, = study._worker(str(model), 3, 8, None, 1, 4, 10)
    assert [tm.calls for tm in engines] == [2 + 3 + 4, 1, 1]
    assert len(row["timing"]["samples_seconds"]) == 4
    check = row["accuracy"]
    assert check["passed"] == (different == "neither")
    assert check["identical_after_release"] == (different != "release")
    assert check["forced_path"]["identical"] == (different != "forced")
    assert check["forced_path"]["passed"]


@pytest.mark.parametrize("failure", ["signal", "empty", "wrong_case", "truncated", "failed", "none"])
def test_worker_exit_cannot_preserve_an_old_pass(tmp_path, monkeypatch, failure):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from bench import suite

    def launch(command, *, input, **kwargs):
        request = json.loads(input)
        path = Path(command[-1])
        assert json.loads(path.read_text())["status"] == "running"
        assert json.loads((tmp_path / "comparison.json").read_text())["status"] == "running"
        rows = []
        for case in study._cases(request["initial"], request["final"], request["threads"],
                                 request["samples"], request["md_steps"]):
            row = dict(status="success", case_id=suite.case_id(case), case=case, accuracy={"passed": True},
                       released=memory("quintic", 32), mode="quintic", outputs_sha256="same",
                       provenance={"program_sha256": "same", "fixture_sha256": str(request["final"])})
            if "steps" in case:
                row["md"] = {"seconds": 1}
            rows.append(row)
        fail = failure if path.name == "auto-0-8.json" else "none"
        if fail == "failed":
            rows[0]["status"] = "failed"
        if fail == "wrong_case":
            rows[0]["case"]["initial"] = 99
        if fail == "truncated":
            rows.pop()
        if fail != "empty":
            suite._write_json(path, rows)
        return SimpleNamespace(returncode=-9 if fail == "signal" else 0)

    def compare(before, after, **kwargs):
        assert before["status"] == after["status"] == "pass"
        assert len(before["results"]) == len(after["results"]) == 9
        assert kwargs == dict(threshold=.03, strict=True)
        return dict(status="pass")

    monkeypatch.setattr(study.subprocess, "run", launch)
    monkeypatch.setattr(suite, "_source_metadata", lambda: {"runner_sha256": "test"})
    monkeypatch.setattr(suite, "compare_reports", compare)
    model = tmp_path / "mpa.tmace"
    model.touch()
    for name in ("comparison", "512", "auto", "auto-0-8"):
        suite._write_json(tmp_path / f"{name}.json", dict(status="pass"))
    code = study.main([str(model), "--output", str(tmp_path)])
    result = json.loads((tmp_path / "comparison.json").read_text())
    auto = json.loads((tmp_path / "auto.json").read_text())
    old = json.loads((tmp_path / "512.json").read_text())
    if failure == "none":
        assert not code and result["status"] == auto["status"] == old["status"] == "pass"
    else:
        assert code and result["status"] == auto["status"] == "fail"
        assert auto["failure"] == result
        assert result["policy"] == "auto" and result["request"]["final"] == 8
        assert result["worker_returncode"] == (-9 if failure == "signal" else None)
        assert old["status"] == "running" and len(old["results"]) == 2
