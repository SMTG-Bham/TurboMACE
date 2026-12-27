"""The CUDA spline-table study's parsing, element sets and case lists (no GPU needed; #970-#972, #1024)."""

import argparse
from collections import Counter

import pytest

from bench.cuda_spline_tables import BIG, SETS, cases, cell, parse_profile, single

# Lines as cuda_radial.cu and cuda_table_device.cuh print them under TM_PROFILE.
PROFILE = """\
spline tables (device): 28 pairs (21 reused, 7 built)
spline tables (device): 28 pair(s), 1309 intervals, 1794 columns: colmax 3.2 ms, search 41.5 ms, fill 12.0 ms, 64 rows per batch
CUDA radial: quintic, 503316480 coefficient bytes
spline tables: direct fp32 upload 88.1 ms (480 MB)
HOST_TABLE cubic rows 30720 columns 1024 bytes 503316480 capacity 503316480 direct 1
"""


def test_script_help_without_project_on_pythonpath(tmp_path):
    from pathlib import Path
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[2] / "bench" / "cuda_spline_tables.py"
    run = subprocess.run([sys.executable, "-E", str(script), "--help"], cwd=tmp_path,
                         check=True, text=True, capture_output=True)
    assert "--verify-growth" in run.stdout


def test_profile_lines_give_the_choice_bytes_reuse_and_timings():
    p = parse_profile(PROFILE)
    assert (p["radial"], p["bytes"]) == ("quintic", 503316480)
    assert (p["pairs"], p["reused"], p["built"]) == (28, 21, 7)
    assert p["search_ms"] == [41.5] and p["fill_ms"] == [12.0] and p["colmax_ms"] == [3.2]
    assert p["intervals"] == 1309 and p["device_build"]
    assert p["host_tables"] == [{"radial": "cubic", "rows": 30720, "columns": 1024,
                                 "bytes": 503316480, "capacity": 503316480, "direct": 1}]
    assert p["upload"] == [{"kind": "direct fp32 upload", "ms": 88.1, "MB": 480}]


def test_the_last_preparation_wins_and_every_one_is_kept():
    p = parse_profile("CUDA radial: cubic, 100 coefficient bytes\nCUDA radial: exact, 0 coefficient bytes\n")
    assert p["radial"] == "exact" and [t["radial"] for t in p["tables"]] == ["cubic", "exact"]
    assert not p["device_build"] and "pairs" not in p


def test_element_sets_are_nested_and_distinct():
    for n, z in SETS.items():
        assert len(z) == n == len(set(z))
    assert set(SETS[8]) < set(SETS[12]) < set(SETS[30])


def test_every_element_of_the_set_is_in_the_cell():
    at = cell(SETS[30], 1536)
    counts = Counter(at.numbers.tolist())
    assert len(at) == 1536 and set(counts) == set(SETS[30])
    assert max(counts.values()) - min(counts.values()) <= 1  # assigned evenly, then shuffled
    assert (cell(SETS[8], 256).numbers == cell(SETS[8], 256).numbers).all()  # seeded


def _args(**kw):
    return argparse.Namespace(**{"model": "m.tmace", "atoms": 1536, "warmup": 3, "calls": 20, "budget": None,
                                 "add": None, **kw})


def test_select_forces_each_table_with_a_budget_both_fit():
    got = {label: (spec, env) for label, spec, env in cases("select", [8], ["fp32"], _args())}
    assert set(got) == {"fp32 8 auto", "fp32 8 cubic", "fp32 8 quintic", "fp32 8 exact"}
    assert got["fp32 8 auto"][1] == {} and "budget" not in got["fp32 8 auto"][0]  # the default budget
    assert got["fp32 8 cubic"] == ({**got["fp32 8 cubic"][0], "budget": BIG}, {"TM_CUDA_QUINTIC": 0})
    assert got["fp32 8 quintic"][1] == {"TM_CUDA_QUINTIC": 1}
    assert got["fp32 8 exact"][0]["exact"]


def test_grow_and_host_prepare_all_but_the_last_element():
    for study, key in (("grow", "TM_TABLE_INCR"), ("host", "TM_TABLE_DEVICE")):
        for label, spec, env in cases(study, [12], ["fp64"], _args()):
            if "->" in label:
                assert tuple(spec["prepare"]) == SETS[12][:-1] and key in env
            else:
                assert "prepare" not in spec


def test_an_added_element_replaces_the_last_of_the_set():
    got = {label: spec for label, spec, _ in cases("grow", [8], ["fp32"], _args(add=3))}
    assert got["fp32 7->8 incr=1"]["numbers"] == SETS[8][:-1] + (3,)
    assert tuple(got["fp32 7->8 incr=1"]["prepare"]) == SETS[8][:-1]
    assert got["fp32 8 fresh"]["numbers"] == SETS[8][:-1] + (3,)


def test_single_element_crystals_have_the_named_size():
    for name, symbol in (("si216", "Si"), ("al108", "Al"), ("c512", "C")):
        at = single(name)
        assert len(at) == int(name.lstrip("acils")) and set(at.get_chemical_symbols()) == {symbol}
    with pytest.raises(ValueError):
        single("si100")


def test_grid_cases_alternate_the_fixed_grid_in_abba_order():
    got = list(cases("grid", [], ["mixed"], _args(structures=["si64"])))
    assert [label for label, _, _ in got] == ["mixed si64 default", "mixed si64 steps=3", "mixed si64 steps=3",
                                              "mixed si64 default"]
    assert [env for _, _, env in got] == [{}, {"TM_GRID_STEPS": 3}, {"TM_GRID_STEPS": 3}, {}]
    assert all(spec["structure"] == "si64" for _, spec, _ in got)


def test_host_profile_separates_interleave_upload_and_reuse():
    profile = parse_profile("""spline tables: 10 pair(s) (6 reused, 23 segments redone), 12937 intervals, 1794 columns:
TABLE_HASH 7d61488fbeb95623 rows 12937 tables 10 err 1.28e-07
CUDA radial: cubic, 371343648 coefficient bytes
spline tables: host layout 34.700 ms, upload 6.125 ms
spline tables: device layout + upload 40.8 ms (354 MB)
""")
    assert profile["conversion"] == [{"layout_ms": 34.7, "upload_ms": 6.125}]
    assert profile["reused"] == 6 and profile["segments_redone"] == 23
    assert profile["intervals"] == 12937 and not profile["device_build"]
    assert profile["table_hashes"] == [{"hash": "7d61488fbeb95623", "rows": 12937, "tables": 10, "error": 1.28e-7}]


def test_layout_checks_are_separate_from_abba_pairs():
    arms = list(cases("layout", [8], ["fp32"], _args(repeats=2, quintic=True)))
    assert len(arms) == 20
    for prepare, group in ((False, arms[:10]), (True, arms[10:])):
        assert [e["TM_TABLE_DIRECT"] for _, _, e in group] == [0, 1] + [0, 1, 1, 0] * 2
        for idx, (_, spec, env) in enumerate(group):
            assert ("prepare" in spec) == prepare
            assert env["TM_TABLE_DEVICE"] == 0 and env["TM_TABLE_PAR"] == env["TM_CUDA_QUINTIC"] == 1
            assert env["TM_DETERMINISTIC"] == 1 and env["TM_CONV_ATOMIC"] == 0
            assert bool(env["TM_TABLE_HASH"]) == bool(spec.get("verify")) == (idx < 2)
            assert spec["calls"] == (1 if idx < 2 else 20)


@pytest.mark.parametrize("change", ["hash", "outputs", "bytes", "layout", "missing", "exact", "device", None])
def test_layout_detects_changed_outputs_and_wrong_paths(change):
    from bench.cuda_spline_tables import _check_layout

    checks = {}
    for direct in (0, 1):
        out = {"radial": "cubic", "tables": [{"radial": "cubic", "bytes": 48}], "conversion": [{"layout_ms": 0.1}],
               "upload": [{"kind": "direct fp32 upload" if direct else "device layout + upload"}],
               "outputs": {"forces": "same"}, "table_hashes": [{"hash": "same"}]}
        if direct:
            if change == "hash":
                out["table_hashes"][0]["hash"] = "different"
            if change == "outputs":
                out["outputs"]["forces"] = "different"
            if change == "bytes":
                out["tables"][0]["bytes"] = 20
            if change == "layout":
                out["upload"][0]["kind"] = "device layout + upload"
            if change == "missing":
                del out["table_hashes"]
            if change == "exact":
                out["radial"] = "exact"
            if change == "device":
                out["device_build"] = True
        _check_layout(out, {"verify": True, "numbers": [14, 8], "precision": "fp32"},
                      {"TM_TABLE_DIRECT": direct}, checks)
        assert ("error" in out) == bool(direct and change)


def test_layout_fingerprints_cover_stress_and_reject_bad_values():
    from bench.cuda_spline_tables import _fingerprints

    inputs = {"energy": 1., "forces": [[1., 2., 3.]], "stress": [0.] * 6}
    ref = _fingerprints(inputs)
    inputs["stress"][1] = -0.
    assert ref["stress"] != _fingerprints(inputs)["stress"]
    inputs["forces"][0][2] = float("nan")
    with pytest.raises(ValueError, match="invalid forces"):
        _fingerprints(inputs)


def test_layout_cli_keeps_hash_processes_out_of_timing(tmp_path, monkeypatch):
    import json
    import torch
    from bench import cuda_spline_tables as study

    class DummySampler:
        samples = [(0, 20)]
        method = "test"
        uuid = "GPU-test"
        name = "test"
        stopped = False

        def stop(self):
            self.stopped = True

    def run(spec, env, sampler, base):
        if not env:  # unmeasured cache warmup
            return {}
        direct = env["TM_TABLE_DIRECT"] and spec["precision"] == "fp32"
        r = {"radial": "cubic", "bytes": 1024, "tables": [{"radial": "cubic", "bytes": 1024}],
             "first_s": 0.5, "median_ms": 1, "peak_vram_total_mib": 5, "retained_vram_steady_mib": 4,
             "peak_rss_mb": 100, "env": env}
        if direct:
            r["upload"] = [{"kind": "direct fp32 upload"}]
        else:
            r.update(upload=[{"kind": "device layout + upload"}], conversion=[{"layout_ms": 0.5}])
        if spec.get("verify"):
            r.update(outputs={"stress": "0"}, table_hashes=[{"hash": "h"}])
        return r

    sampler = DummySampler()
    monkeypatch.setattr(study, "Sampler", lambda: sampler)
    monkeypatch.setattr(study.time, "sleep", lambda t: None)
    monkeypatch.setattr(study, "run_case", run)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "test")
    path = tmp_path / "study.json"
    args = ["layout", "model.tmace", "--sets", "2", "--repeats", "1", "--output", str(path)]
    assert study.main(args) == 0 and sampler.stopped
    out = json.loads(path.read_text())
    assert len(out["cases"]) == 16 and len(out["verification"]) == 8
    assert all("outputs" not in r and "table_hashes" not in r for r in out["cases"])
    assert [r["repeat"] for r in out["cases"][:4]] == [0, 0, 1, 1]

    def changed(spec, *args):
        r = run(spec, *args)
        if r and not spec.get("verify"):
            r["tables"][0]["bytes"] = 2048
        return r

    monkeypatch.setattr(study, "run_case", changed)
    sampler.stopped = False
    assert study.main(args) == 1 and sampler.stopped
    assert "differs" in json.loads(path.read_text())["cases"][-1]["error"]


@pytest.mark.parametrize("study", ["grow", "host", "layout"])
def test_reject_duplicate_addition_in_every_growth_study(study):
    from bench import cuda_spline_tables as tables

    with pytest.raises(ValueError, match="starting set"):
        list(cases(study, [8], ["fp32"], _args(add=38)))
    with pytest.raises(SystemExit):
        tables.main([study, "m.tmace", "--sets", "8", "12", "--add", "8"])


@pytest.mark.parametrize("study,option", [("select", "--add"), ("grid", "--budget"), ("grow", "--add"),
                                           ("host", "--budget")])
def test_reject_irrelevant_or_negative_options(study, option):
    from bench import cuda_spline_tables as tables

    with pytest.raises(SystemExit):
        tables.main([study, "m.tmace", option, "-1"])


def test_sampler_resolves_the_visible_gpu_by_uuid(monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from uuid import UUID

    import torch
    from bench import cuda_spline_tables as tables

    uid = UUID("12345678-1234-5678-9abc-def012345678")
    name = f"GPU-{uid}"
    for value in (uid, uid.bytes, name, str(uid)):
        assert tables._gpu_uuid(value) == name
    for value in (None, "GPU-0", UUID(int=0), b""):
        with pytest.raises(ValueError, match="UUID"):
            tables._gpu_uuid(value)

    calls = []
    lib = SimpleNamespace(nvmlInit_v2=lambda: 0,
                          nvmlDeviceGetHandleByUUID=lambda value, handle: calls.append(value) or 0,
                          nvmlShutdown=lambda: calls.append("shutdown"))
    monkeypatch.setattr(ctypes, "CDLL", lambda path: lib)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,1")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(name="A100", uuid=uid))
    monkeypatch.setattr(tables.Sampler, "_poll", lambda self, dt: None)
    sampler = tables.Sampler()
    sampler.stop()
    assert sampler.method == "nvml-1ms" and calls == [name.encode(), "shutdown"]
    lib.nvmlDeviceGetHandleByUUID = lambda value, handle: 1
    process = SimpleNamespace(stdout=["unparseable", "2026/11/20 12:00:00.000, 123"],
                              terminate=lambda: calls.append("terminate"), wait=lambda: None)
    monkeypatch.setattr(tables.subprocess, "Popen", lambda args, **kw: calls.append(args[:3]) or process)
    sampler = tables.Sampler()
    sampler.stop()
    assert sampler.method == "nvidia-smi-20ms"
    assert calls[-3:] == ["shutdown", ["nvidia-smi", "-i", name], "terminate"]
    assert [v for t, v in sampler.samples] == [123.0]


def test_grid_control_does_not_inherit_trial_settings(monkeypatch):
    import json
    from types import SimpleNamespace
    from bench import cuda_spline_tables as tables

    monkeypatch.setenv("TM_GRID_STEPS", "3")
    monkeypatch.setenv("TM_TABLE_DEVICE", "0")
    monkeypatch.setattr(tables.time, "sleep", lambda seconds: None)
    seen = []

    def run(args, env, **kw):
        seen.append(env)
        stamps = dict(start=1., loaded=2., first=3., steady=4., end=5.)
        return SimpleNamespace(stdout=json.dumps(dict(stamps=stamps)), stderr="", returncode=0)

    monkeypatch.setattr(tables.subprocess, "run", run)
    sampler = SimpleNamespace(samples=[(4.1, 25.)], peak=lambda start, end: 33.)
    spec = dict(model="m.tmace", structure="si64")
    assert tables.run_case(spec, {}, sampler, 12.)["retained_vram_steady_mib"] == 13.
    assert "TM_GRID_STEPS" not in seen[0] and "TM_TABLE_DEVICE" not in seen[0]
    sampler.samples = []
    assert "error" in tables.run_case(spec, {"TM_GRID_STEPS": 3}, sampler, 12.)
    assert seen[-1]["TM_GRID_STEPS"] == "3"


@pytest.mark.parametrize("failure", ["no samples", "warm-up", "case"])
def test_sampler_stops_after_errors(monkeypatch, failure):
    from types import SimpleNamespace
    from bench import cuda_spline_tables as tables

    sampler = SimpleNamespace(samples=[] if failure == "no samples" else [(0, 10.)], uuid="GPU-test",
                              method="test", name="test", stopped=False)
    sampler.stop = lambda: setattr(sampler, "stopped", True)
    monkeypatch.setattr(tables, "Sampler", lambda: sampler)
    monkeypatch.setattr(tables.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(tables, "run_case",
                        lambda spec, *args: {"error": failure} if failure == "warm-up" or "structure" in spec else {})
    args = ["grid", "m.tmace", "--precision", "fp64", "--structures", "si64"]
    if failure == "no samples":
        with pytest.raises(RuntimeError, match="no GPU memory"):
            tables.main(args)
    else:
        assert tables.main(args) == 1
    assert sampler.stopped


@pytest.mark.parametrize("args", [["grid"], ["grow", "--precision", "mixed"], ["grow", "--repeats", "1"],
                                  ["grow", "--sets", "2", "2"], ["grow", "--precision", "fp64", "fp64"]])
def test_invalid_growth_controls_fail_before_device_lookup(args):
    from bench import cuda_spline_tables as study

    with pytest.raises(SystemExit) as caught:
        study.main([args[0], "m.tmace", "--verify-growth", *args[1:]])
    assert caught.value.code == 2


def _growth_case(spec, env, sampler, base):
    from bench import cuda_spline_tables as study

    if not env:
        return {}
    verify = bool(spec.get("verify"))
    assert env["TM_TABLE_CACHE"] == 0 and env["TM_TABLE_DEVICE"] == env["TM_TABLE_TRACE"] == 1
    assert env["TM_PROFILE"] == env["TM_TABLE_HASH"] == int(verify)
    assert env["TM_DETERMINISTIC"] == 1 and env["TM_CONV_ATOMIC"] == 0
    arm = spec["growth_arm"]
    assert ("prepare" in spec) == (arm != "fresh")
    if arm != "fresh":
        assert env["TM_TABLE_INCR"] == (arm == "incremental")
    lines = []
    n = len(spec["numbers"])
    for size in ([n - 1, n] if spec.get("prepare") else [n]):
        reused = int(size == n and arm == "incremental" and n != 8)
        tables = size * 2
        lines.append(f"DEVICE_TABLE cubic rows 19 bytes 4096 pairs {tables} reused {reused} err 2.5e-8")
        if verify:
            lines.append(f"spline tables (device): {tables} pair(s), 19 intervals, 4 columns: "
                         "colmax 1.1 ms, search 3.1 ms, fill 13.4 ms")
            lines.append(f"TABLE_HASH {'a' * 64} rows 19 tables {tables} err 2.5e-8")
            lines.append("CUDA radial: cubic, 4096 coefficient bytes")
    return {**study.parse_profile("\n".join(lines)), "spec": spec, "env": env,
            "source": {"model_sha256": "1" * 64, "extension_sha256": "2" * 64, "gpu_uuid": sampler.uuid},
            "outputs": {"energy": "1", "forces": "2", "stress": "3"},
            "load_s": 0.5, "first_s": 0.9 if arm == "incremental" else 1,
            "median_ms": 2., "atom_steps_per_s": 128000.,
            "peak_rss_mb": 800., "peak_vram_total_mib": 20., "retained_vram_steady_mib": 10.}


def _run_growth(tmp_path, monkeypatch, run=_growth_case):
    import json
    from types import SimpleNamespace
    from bench import cuda_spline_tables as study

    sampler = SimpleNamespace(samples=[(0, 20)], uuid="GPU-test", name="test", method="test", stopped=False)
    sampler.stop = lambda: setattr(sampler, "stopped", True)
    monkeypatch.setattr(study, "Sampler", lambda: sampler)
    monkeypatch.setattr(study.time, "sleep", lambda t: None)
    monkeypatch.setattr(study, "run_case", run)
    path = tmp_path / "growth.json"
    rc = study.main(["grow", "m.tmace", "--verify-growth", "--sets", "8", "12", "--output", str(path)])
    assert sampler.stopped
    return rc, json.loads(path.read_text())


def test_growth_verifies_then_alternates_in_fresh_processes(tmp_path, monkeypatch):
    rc, out = _run_growth(tmp_path, monkeypatch)
    assert rc == 0 and out["status"] == "pass" and not out["grid_cache"]
    assert len(out["verification"]) == 12 and len(out["cases"]) == 24
    assert [r["spec"]["growth_arm"] for r in out["cases"]] == [
        "incremental", "rebuild", "fresh", "rebuild", "incremental", "fresh"] * 4
    assert [r["repeat"] for r in out["cases"]] == [0, 0, 0, 1, 1, 1] * 4
    assert [r["reused"] for r in out["summary"]] == [0, 1, 0, 1]
    assert [r["built"] for r in out["summary"]] == [16, 23, 16, 23]
    for row in out["summary"]:
        assert row["comparisons"]["first_s"]["change_fraction"] == pytest.approx(-0.1)
        assert row["medians"]["fresh"]["atom_steps_per_s"] == 128000.
        assert row["comparisons"]["median_ms"]["status"] == "pass"


@pytest.mark.parametrize("failure", ["no trace", "stale hash", "old extension", "unexpected reuse", "host",
                                     "child error", "profile", "outputs", "first", "final", "uuid", "binary",
                                     "timed", "timed profile", "missing memory"])
def test_growth_stops_on_incomplete_or_inconsistent_evidence(tmp_path, monkeypatch, failure):
    def change(spec, *args):
        row = _growth_case(spec, *args)
        if not row or spec["growth_arm"] != "rebuild":
            return row
        if spec.get("verify"):
            if failure == "no trace":
                row.pop("device_tables")
            elif failure == "stale hash":
                row["table_hashes"][1]["rows"] += 1
            elif failure == "old extension":
                row["table_hashes"][0]["hash"] = "1234"
            elif failure == "unexpected reuse":
                row["device_tables"][1]["reused"] = 1
            elif failure == "host":
                row["upload"] = [{"kind": "device layout + upload"}]
            elif failure == "child error":
                return {"error": "out of memory"}
            elif failure == "profile":
                row["tables"].pop()
            elif failure == "outputs":
                del row["outputs"]["forces"]
            elif failure in ("first", "final"):
                row["table_hashes"][int(failure == "final")]["hash"] = "b" * 64
            elif failure == "uuid":
                row["source"]["gpu_uuid"] = "another device"
            elif failure == "binary":
                row["source"]["extension_sha256"] = "3" * 64
            elif failure == "missing memory":
                row["peak_vram_total_mib"] = None
        elif failure == "timed":
            row["outputs"]["stress"] = "changed"
        elif failure == "timed profile":
            row["tables"].append({"radial": "cubic", "bytes": 4096})
        return row

    rc, out = _run_growth(tmp_path, monkeypatch, change)
    assert rc == 1 and out["status"] == "error"
    bad = out["cases"] if failure.startswith("timed") else out["verification"]
    assert len(bad) == 2 and bad[-1]["error"]
    if bad is out["verification"]:
        assert not out["cases"]


@pytest.mark.parametrize("times,status", [([2.06, 2.06], "pass"), ([2.09, 2.11], "regression"),
                                          ([1.98, 2.24], "inconclusive")])
def test_growth_wall_gate(tmp_path, monkeypatch, times, status):
    trials = iter(times * 4)

    def change(spec, *args):
        row = _growth_case(spec, *args)
        if row and spec["growth_arm"] == "incremental" and not spec.get("verify"):
            row["median_ms"] = next(trials)
        return row

    rc, out = _run_growth(tmp_path, monkeypatch, change)
    assert rc == int(status != "pass") and out["status"] == status
    for summary in out["summary"]:
        assert summary["comparisons"]["median_ms"]["status"] == status
        assert summary["comparisons"]["median_ms"]["noisy"] == (status == "inconclusive")


def test_growth_child_fingerprints_outside_timed_loop(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    import turbomace
    from bench import cuda_spline_tables as study

    path = tmp_path / "model.tmace"
    path.write_bytes(b"example")
    props = SimpleNamespace(uuid="BADF00D0-0011-4826-abbc-7BE76F097122")
    state = {"calls": 0, "different": False}
    samples = []

    def compute(*args, **kwargs):
        state["calls"] += 1
        return {"energy": state["calls"] if state["different"] else 1.,
                "forces": [[1., 2., 3.]], "stress": [0.] * 6}

    def fake_load(model, **kw):
        assert model == str(path) and kw["elements"] == [14]
        return SimpleNamespace(compute=compute)

    fingerprint = study._fingerprints

    def record(outputs):
        samples.append(state["calls"])
        return fingerprint(outputs)

    monkeypatch.setattr(study, "_fingerprints", record)
    monkeypatch.setattr(study, "_rss_mb", lambda: 5.)
    monkeypatch.setattr(study, "_peak_rss_mb", lambda: 10.)
    monkeypatch.setattr(study.time, "sleep", lambda _: None)
    monkeypatch.setattr(turbomace, "load", fake_load)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    spec = dict(precision="fp64", model=str(path), prepare=[14], numbers=[14, 8], atoms=256,
                warmup=1, calls=3, growth_arm="incremental")
    row = study.child(spec)
    assert state["calls"] == 5 and samples == [1]
    assert row["source"]["gpu_uuid"] == "GPU-" + props.uuid.lower()
    assert len(row["source"]["extension_sha256"]) == len(row["source"]["model_sha256"]) == 64
    state["different"] = True
    with pytest.raises(ValueError, match="changed on a repeated call"):
        study.child(dict(spec, verify=True, calls=1, warmup=0))
    assert samples == [1, 6, 7]
