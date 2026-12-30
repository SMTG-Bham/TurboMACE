"""The CUDA spline-table study's parsing, element sets and case lists (no GPU needed; #970-#972, #1024)."""

import argparse
from collections import Counter

import pytest

from bench.cuda_spline_tables import ARMS, BIG, SETS, cases, cell, parse_profile, single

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
    assert "--verify-growth" in run.stdout and "--verify-selection" in run.stdout


def test_profile_lines_give_the_choice_bytes_reuse_and_timings():
    p = parse_profile(PROFILE)
    assert (p["radial"], p["bytes"]) == ("quintic", 503316480)
    assert (p["pairs"], p["reused"], p["built"]) == (28, 21, 7)
    assert p["search_ms"] == [41.5] and p["fill_ms"] == [12.0] and p["colmax_ms"] == [3.2]
    assert p["intervals"] == 1309 and p["device_build"]
    assert p["host_tables"] == [{"radial": "cubic", "rows": 30720, "columns": 1024,
                                 "bytes": 503316480, "capacity": 503316480, "direct": 1}]
    assert p["upload"] == [{"kind": "direct fp32 upload", "ms": 88.1, "MB": 480}]


def test_profile_lines_of_bspline_tables():
    p = parse_profile("B-spline tables (device): 28 pair(s) (21 reused, 7 built), 90 runs, 3000 rows, 1794 columns: "
                      "search 41.5 ms (5000 MLP rows), fill 12.0 ms\nCUDA radial: bspline, 100 coefficient bytes\n")
    assert (p["radial"], p["pairs"], p["reused"], p["built"]) == ("bspline", 28, 21, 7)
    assert p["search_ms"] == [41.5] and p["fill_ms"] == [12.0] and p["device_build"]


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
                                 "add": None, "arms": ARMS, **kw})


def test_select_forces_each_table_with_a_budget_both_fit():
    got = {label: (spec, env) for label, spec, env in cases("select", [8], ["fp32"], _args())}
    assert set(got) == {"fp32 8 auto", "fp32 8 cubic", "fp32 8 bspline", "fp32 8 quintic", "fp32 8 exact"}
    assert got["fp32 8 auto"][1] == {} and "budget" not in got["fp32 8 auto"][0]  # the default budget
    assert got["fp32 8 cubic"] == ({**got["fp32 8 cubic"][0], "budget": BIG}, {"TM_CUDA_QUINTIC": 0})
    assert got["fp32 8 quintic"][1] == {"TM_CUDA_QUINTIC": 1}
    assert got["fp32 8 bspline"] == ({**got["fp32 8 cubic"][0]}, {"TM_BSPLINE": 1})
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
            assert env["TM_PROFILE"] == int(idx < 2)
            assert env["TM_TABLE_TRACE"] == env["TM_TABLE_INCR"] == 1
            assert spec["layout_arm"] == ("B" if env["TM_TABLE_DIRECT"] else "A")
            assert spec["calls"] == (1 if idx < 2 else 20)


def _outputs(spec):
    return {"energy": ["<f8", [1], "1" * 64], "forces": ["<f8", [spec["atoms"], 3], "2" * 64],
            "stress": ["<f8", [3, 3], "3" * 64]}


@pytest.mark.parametrize("damage", [
    lambda row: row.update(atoms=32),
    lambda row: row["outputs"]["forces"][1].pop(),
    lambda row: row["outputs"]["stress"][1].append(1),
    lambda row: row["outputs"].update(energy=["<f8", [1], "invalid"]),
    lambda row: row["outputs"].update(forces=["<i8", [256, 3], "a" * 64]),
    lambda row: row["outputs"].update(stress="incomplete"),
])
def test_every_fingerprint_must_cover_the_requested_structure(damage):
    from bench import cuda_spline_growth as growth

    spec = dict(atoms=256)
    row = dict(atoms=256, outputs=_outputs(spec), load_s=.5, first_s=1., median_ms=1., atom_steps_per_s=256000.,
               peak_rss_mb=100., peak_vram_total_mib=5., retained_vram_steady_mib=4.,
               source=dict(model_sha256="1" * 64, extension_sha256="2" * 64, gpu_uuid="gpu"))
    growth.check_observations(row, spec, "gpu", {})
    assert "error" not in row
    damage(row)
    growth.check_observations(row, spec, "gpu", {})
    assert "fingerprints" in row["error"]


def _layout_case(spec, env, sampler, base):
    if not env:
        return {}
    verify = bool(spec.get("verify"))
    assert env["TM_PROFILE"] == env["TM_TABLE_HASH"] == int(verify)
    assert env["TM_TABLE_TRACE"] == env["TM_TABLE_INCR"] == 1
    assert env["TM_TABLE_DIRECT"] == (spec["layout_arm"] == "B")
    fp32 = spec["precision"] == "fp32"
    direct = env["TM_TABLE_DIRECT"] and fp32
    radial, width = ("quintic", 6) if env.get("TM_CUDA_QUINTIC") else ("cubic", 4)
    lines = []
    for rows in ([8, 16] if spec.get("prepare") else [16]):
        size = rows * 256 * width * (4 if fp32 else 8)
        capacity = size if direct else size + size // 4
        lines.append(f"HOST_TABLE {radial} rows {rows} columns 256 bytes {size} capacity {capacity} direct {int(direct)}")
        if verify:
            lines.append(f"CUDA radial: {radial}, {size} coefficient bytes")
            lines.append(f"TABLE_HASH {'a' * 16} rows {rows} tables 3 err 2.5e-8")
            if direct:
                lines.append("spline tables: direct fp32 upload 0.1 ms (0 MB)")
            else:
                lines.append("spline tables: host layout 0.2 ms, upload 0.1 ms")
                lines.append("spline tables: device layout + upload 0.3 ms (0 MB)")
    return {**parse_profile("\n".join(lines)), "env": env, "spec": spec,
            "source": {"model_sha256": "1" * 64, "extension_sha256": "2" * 64, "gpu_uuid": sampler.uuid},
            "atoms": spec["atoms"], "outputs": _outputs(spec),
            "load_s": 0.5, "first_s": 0.9 if direct else 1., "median_ms": 1., "atom_steps_per_s": 256000.,
            "peak_vram_total_mib": 5., "retained_vram_steady_mib": 4., "peak_rss_mb": 100.,
            "rss_after_first_mb": 90., "rss_steady_mb": 70. if direct else 95.}


@pytest.mark.parametrize("verify,damage", [
    (True, lambda r: r["table_hashes"][0].update(hash="b" * 16)),
    (True, lambda r: r["table_hashes"][1].update(error=2e-7)),
    (True, lambda r: r["outputs"].update(forces="different")),
    (True, lambda r: r["outputs"].pop("stress")),
    (True, lambda r: r["tables"][0].update(bytes=20)),
    (True, lambda r: r["upload"][1].update(kind="device layout + upload")),
    (True, lambda r: r.pop("table_hashes")),
    (True, lambda r: r["tables"][0].update(radial="exact")),
    (True, lambda r: r.update(device_build=True)),
    (True, lambda r: r.update(conversion=[{"layout_ms": 1}])),
    (True, lambda r: r["host_tables"][0].update(radial="cubic")),
    (True, lambda r: r["table_hashes"][1].update(rows=15)),
    (True, lambda r: r["host_tables"][0].update(capacity=49153)),
    (True, lambda r: r["host_tables"].pop()),
    (True, lambda r: r.update(rss_after_first_mb=float("nan"))),
    (True, lambda r: r.update(peak_rss_mb=0)),
    (True, lambda r: r["source"].update(gpu_uuid="another device")),
    (True, lambda r: r["source"].update(extension_sha256="3" * 64)),
    (True, lambda r: r["upload"].pop()),
    (True, lambda r: r.update(error="out of memory")),
    (False, lambda r: r["outputs"].update(stress="different")),
    (False, lambda r: r["host_tables"][1].update(capacity=98303)),
    (False, lambda r: r.update(table_hashes=[{"hash": "a" * 16}])),
    (False, lambda r: r.update(upload=[{"kind": "direct fp32 upload"}])),
    (False, lambda r: r.update(conversion=[{"layout_ms": 0.1}])),
    (False, lambda r: r["tables"].append({"radial": "quintic", "bytes": 98304})),
    (False, lambda r: r["source"].update(model_sha256="bad")),
])
def test_layout_detects_changed_outputs_and_wrong_paths(verify, damage):
    from types import SimpleNamespace
    from bench import cuda_spline_layout as layout

    checks = {}
    sampler = SimpleNamespace(uuid="GPU-test")
    # Prepare one element, then add the other. Changing either table invalidates the pair.
    for _, spec, env in cases("layout", [2], ["fp32"], _args(repeats=1, quintic=True)):
        if "prepare" not in spec:
            continue
        out = _layout_case(spec, env, sampler, 0)
        inject = verify == bool(spec.get("verify")) and spec["layout_arm"] == "B"
        if inject:
            damage(out)
        layout.check(out, spec, sampler.uuid, checks)
        if inject:
            assert out["error"]
            return
        assert "error" not in out
    pytest.fail("did not exercise the requested arm")


def test_layout_fingerprints_cover_stress_and_reject_bad_values():
    from bench.cuda_spline_tables import _fingerprints

    inputs = {"energy": 1., "forces": [[1., 2., 3.]], "stress": [[0.] * 3 for _ in range(3)]}
    ref = _fingerprints(inputs, 1)
    inputs["stress"][1][2] = -0.
    assert ref["stress"] != _fingerprints(inputs, 1)["stress"]
    with pytest.raises(ValueError, match="invalid forces"):
        _fingerprints(inputs, 2)
    with pytest.raises(ValueError, match="invalid stress"):
        _fingerprints(dict(inputs, stress=[0.] * 6), 1)
    with pytest.raises(ValueError, match="invalid energy"):
        _fingerprints(dict(inputs, energy=None), 1)
    inputs["forces"][0][2] = float("nan")
    with pytest.raises(ValueError, match="invalid forces"):
        _fingerprints(inputs, 1)


@pytest.mark.parametrize("precision,trial,status", [
    ("fp32", [1.03, 1.03], "pass"),
    ("fp32", [1.04, 1.05], "regression"),
    ("fp32", [0.99, 1.12], "inconclusive"),
    ("fp64", [0.95, 0.95], "inconclusive"),
    ("fp64", [1.04, 1.04], "inconclusive"),
    ("fp64", [0.97, 0.97], "pass"),
])
def test_layout_comparison_gate(tmp_path, monkeypatch, precision, trial, status):
    values = iter(trial * 2)

    def change(spec, *args):
        row = _layout_case(spec, *args)
        if row and not spec.get("verify") and spec["layout_arm"] == "B":
            row["median_ms"] = next(values)
        return row

    rc, out = _run_layout(tmp_path, monkeypatch, change, "--quintic", "--precision", precision)
    assert rc == int(status != "pass") and out["status"] == status
    for row in out["summary"]:
        assert row["radial"] == "quintic"
        assert row["comparisons"]["median_ms"]["status"] == status
        assert row["comparisons"]["median_ms"]["noisy"] == (trial[1] - trial[0] > 0.03)


@pytest.mark.parametrize("options", [["--sets", "2", "2"], ["--precision", "fp32", "fp32"], ["--precision", "mixed"]])
def test_layout_rejects_ambiguous_cases(options):
    from bench.cuda_spline_tables import main

    with pytest.raises(SystemExit) as exc:
        main(["layout", "m.tmace", *options])
    assert exc.value.code == 2


def _run_layout(tmp_path, monkeypatch, run, *options):
    import json
    from types import SimpleNamespace
    from bench import cuda_spline_tables as study

    sampler = SimpleNamespace(samples=[(0, 20)], uuid="GPU-test", name="test", method="test", stopped=False)
    sampler.stop = lambda: setattr(sampler, "stopped", True)
    monkeypatch.setattr(study, "Sampler", lambda: sampler)
    monkeypatch.setattr(study.time, "sleep", lambda t: None)
    monkeypatch.setattr(study, "run_case", run)
    path = tmp_path / "study.json"
    rc = study.main(["layout", "model.tmace", "--sets", "2", "--repeats", "1", "--output", str(path), *options])
    assert sampler.stopped
    return rc, json.loads(path.read_text())


def test_layout_cli_keeps_hash_processes_out_of_timing(tmp_path, monkeypatch):
    rc, out = _run_layout(tmp_path, monkeypatch, _layout_case)
    assert rc == 0 and out["status"] == "pass" and out["threshold_fraction"] == 0.03
    assert all(len(out[k]) == 64 for k in ("runner_sha256", "comparison_sha256", "growth_sha256"))
    assert len(out["cases"]) == 16 and len(out["verification"]) == 8
    assert all(r["outputs"] and "table_hashes" not in r and "upload" not in r for r in out["cases"])
    assert all(r["outputs"] and r["table_hashes"] and r["upload"] for r in out["verification"])
    assert [r["repeat"] for r in out["cases"][:4]] == [0, 0, 1, 1]
    assert [row["prepare"] for row in out["summary"]] == [[], [14]] * 2
    for row in out["summary"]:
        fp32 = row["precision"] == "fp32"
        assert row["capacity_bytes"]["B"] == (row["bytes"] if fp32 else row["capacity_bytes"]["A"])
        assert row["medians"]["B"]["rss_steady_mb"] == (70 if fp32 else 95)
        assert row["comparisons"]["first_s"]["change_fraction"] == pytest.approx(-0.1 if fp32 else 0)

    def changed(spec, *args):
        r = _layout_case(spec, *args)
        if r and not spec.get("verify"):
            r["host_tables"][0]["capacity"] += 1
        return r

    rc, out = _run_layout(tmp_path, monkeypatch, changed)
    assert rc == 1 and out["status"] == "error" and len(out["cases"]) == 1
    assert "differs" in out["cases"][-1]["error"]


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
    monkeypatch.setenv("TM_PROFILE", "1")
    monkeypatch.setenv("TM_TABLE_HASH", "1")
    _, trial, flags = list(cases("layout", [2], ["fp32"], _args(repeats=1, quintic=False)))[2]
    assert "error" not in tables.run_case(trial, flags, sampler, 12.)
    assert "TM_GRID_STEPS" not in seen[-1] and seen[-1]["TM_TABLE_TRACE"] == "1"
    assert seen[-1]["TM_PROFILE"] == seen[-1]["TM_TABLE_HASH"] == seen[-1]["TM_TABLE_DEVICE"] == "0"
    for key in tables.policy.SWITCHES:
        monkeypatch.setenv(key, "unexpected")
    flags = {"TM_CUDA_QUINTIC": 1, "TM_DETERMINISTIC": 1, "TM_CONV_ATOMIC": 0}
    for options in (dict(selection_arm="quintic"), dict(selection_warmup=True)):
        assert "error" not in tables.run_case(options, flags, sampler, 12.)
        assert {k: seen[-1][k] for k in tables.policy.SWITCHES if k in seen[-1]} == {k: str(v) for k, v in flags.items()}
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

    if "growth_arm" not in spec:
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
        kind = "bspline" if env.get("TM_BSPLINE") == 1 else "cubic"
        lines.append(f"DEVICE_TABLE {kind} rows 19 bytes 4096 pairs {tables} reused {reused} err 2.5e-8")
        if verify:
            if kind == "bspline":
                lines.append(f"B-spline tables (device): {tables} pair(s) ({reused} reused, {tables - reused} built), "
                             "5 runs, 19 rows, 4 columns: search 3.1 ms (500 MLP rows), fill 13.4 ms")
            else:
                lines.append(f"spline tables (device): {tables} pair(s), 19 intervals, 4 columns: "
                             "colmax 1.1 ms, search 3.1 ms, fill 13.4 ms")
            lines.append(f"TABLE_HASH {'a' * 64} rows 19 tables {tables} err 2.5e-8")
            lines.append(f"CUDA radial: {kind}, 4096 coefficient bytes")
    return {**study.parse_profile("\n".join(lines)), "spec": spec, "env": env,
            "source": {"model_sha256": "1" * 64, "extension_sha256": "2" * 64, "gpu_uuid": sampler.uuid},
            "atoms": spec["atoms"], "outputs": _outputs(spec),
            "load_s": 0.5, "first_s": 0.9 if arm == "incremental" else 1,
            "median_ms": 2., "atom_steps_per_s": 128000.,
            "peak_rss_mb": 800., "peak_vram_total_mib": 20., "retained_vram_steady_mib": 10.}


def _run_study(tmp_path, monkeypatch, run, args):
    import json
    from types import SimpleNamespace
    from bench import cuda_spline_tables as study

    sampler = SimpleNamespace(samples=[(0, 20)], uuid="GPU-test", name="test", method="test", stopped=False)
    sampler.stop = lambda: setattr(sampler, "stopped", True)
    monkeypatch.setattr(study, "Sampler", lambda: sampler)
    monkeypatch.setattr(study.time, "sleep", lambda t: None)
    monkeypatch.setattr(study, "run_case", run)
    path = tmp_path / "study.json"
    rc = study.main([*args, "--output", str(path)])
    assert sampler.stopped
    return rc, json.loads(path.read_text())


def _run_growth(tmp_path, monkeypatch, run=_growth_case):
    return _run_study(tmp_path, monkeypatch, run, ["grow", "m.tmace", "--verify-growth", "--sets", "8", "12"])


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


@pytest.mark.parametrize("failure", [None, "start", "end", "fresh", "bytes", "timed"])
def test_required_bspline_growth(tmp_path, monkeypatch, failure):
    def run(spec, env, *args):
        assert env["TM_BSPLINE"] == 1
        row = _growth_case(spec, env, *args)
        if not row:
            return row
        assert spec["required_radial"] == "bspline"
        if failure == "timed" and not spec.get("verify"):
            row["device_tables"][-1]["radial"] = "quintic"
        if spec.get("verify"):
            if failure == "bytes":
                row["tables"][0]["bytes"] -= 1
            elif failure in ("start", "end") or (failure == "fresh" and spec["growth_arm"] == "fresh"):
                index = 0 if failure == "start" else -1
                row["device_tables"][index]["radial"] = row["tables"][index]["radial"] = "cubic"
        return row

    rc, out = _run_study(tmp_path, monkeypatch, run,
                         ["grow", "m", "--verify-growth", "--bspline", "--sets", "12", "--add", "3"])
    if failure:
        assert rc == 1 and out["status"] == "error"
        rows = out["cases"] if failure == "timed" else out["verification"]
        expected = "profile" if failure == "bytes" else "expected bspline"
        assert expected in rows[-1]["error"]
    else:
        assert rc == 0 and out["status"] == "pass"
        assert all(r["radial"] == "bspline" and r["reused"] == 1 for r in out["summary"])
        assert len(out["verification"]) == 6 and len(out["cases"]) == 12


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


@pytest.mark.parametrize("arm", [{"growth_arm": "incremental"}, {"layout_arm": "B"}])
def test_comparison_child_fingerprints_outside_timed_loop(tmp_path, monkeypatch, arm):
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
        return {"energy": float(state["calls"]) if state["different"] else 1.,
                "forces": [[1., 2., 3.]] * 256, "stress": [[0.] * 3] * 3}

    def fake_load(model, **kw):
        assert model == str(path) and kw["elements"] == [14]
        return SimpleNamespace(compute=compute)

    fingerprint = study._fingerprints

    def record(outputs, atoms):
        samples.append(state["calls"])
        return fingerprint(outputs, atoms)

    monkeypatch.setattr(study, "_fingerprints", record)
    monkeypatch.setattr(study, "_rss_mb", lambda: 5.)
    monkeypatch.setattr(study, "_peak_rss_mb", lambda: 10.)
    monkeypatch.setattr(study.time, "sleep", lambda _: None)
    monkeypatch.setattr(turbomace, "load", fake_load)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    spec = dict(precision="fp64", model=str(path), prepare=[14], numbers=[14, 8], atoms=256,
                warmup=1, calls=3, **arm)
    row = study.child(spec)
    assert state["calls"] == 5 and samples == [1, 5]
    assert row["rss_after_first_mb"] == row["rss_steady_mb"] == 5
    assert row["source"]["gpu_uuid"] == "GPU-" + props.uuid.lower()
    assert len(row["source"]["extension_sha256"]) == len(row["source"]["model_sha256"]) == 64
    state["different"] = True
    with pytest.raises(ValueError, match="changed on a repeated call"):
        study.child(dict(spec, verify=True, calls=1, warmup=0))
    assert samples == [1, 5, 6, 7]
    with pytest.raises(ValueError, match="between first and final"):
        study.child(spec)
    assert samples[-2:] == [8, 12]


@pytest.mark.parametrize("flags", [
    "grow m --verify-selection", "select m --verify-selection --precision mixed",
    "select m --verify-selection --precision fp32 fp32", "select m --verify-selection --sets 2 2",
    "select m --verify-selection --arms bspline bspline",
    "select m --verify-selection --bspline", "grow m --bspline",
    "select m --verify-selection --repeats 1", "select m --verify-selection --repeats 0",
    "select m --verify-selection --budget 4", "select m --verify-selection --verify-growth",
])
def test_selection_rejects_incompatible_options_before_device_lookup(flags):
    from bench import cuda_spline_tables as study

    with pytest.raises(SystemExit) as error:
        study.main(flags.split())
    assert error.value.code == 2


def _selection_case(spec, env, sampler, base):
    from bench import suite

    if spec.get("selection_warmup"):
        assert spec["warmup"] == 0 and spec["calls"] == 1
        assert env["TM_DETERMINISTIC"] == env["TM_PROFILE"] == 1 and env["TM_CONV_ATOMIC"] == 0
        if spec.get("exact"):
            return {"radial": "exact"}
        if env.get("TM_BSPLINE"):
            return {"radial": "bspline"}
        return {"radial": "quintic" if env["TM_CUDA_QUINTIC"] else "cubic"}
    assert env["TM_DETERMINISTIC"] == env["TM_PROFILE"] == 1 and env["TM_CONV_ATOMIC"] == 0
    arm = spec["selection_arm"]
    assert env.get("TM_CUDA_QUINTIC") == {"cubic": 0, "quintic": 1}.get(arm)
    assert env.get("TM_BSPLINE") == (1 if arm == "bspline" else None)
    mode = "exact" if arm == "auto" else arm  # an automatic fallback is allowed
    size = 0 if mode == "exact" else 4096
    case = dict(precision=spec["precision"], radial=mode)
    accuracy = dict(oracle="TurboMACE CPU fp64 exact", passed=True, repeat_bitwise_equal=True,
                    max_absolute_error=dict(energy_per_atom=0., forces=0., stress=0.),
                    absolute_tolerances=suite._accuracy_limits(case))
    return {**parse_profile(f"CUDA radial: {mode}, {size} coefficient bytes"), "accuracy": accuracy,
            "spec": spec, "env": env, "precision": spec["precision"], "atoms": spec["atoms"], "outputs": _outputs(spec),
            "device_bytes": 80 << 30, "budget": spec.get("budget", 4 << 30),
            "cuda_radial": {"operators": {f"radial 2 {mode}": size}, "total_bytes": size},
            "source": {"model_sha256": "1" * 64, "extension_sha256": "2" * 64, "gpu_uuid": sampler.uuid},
            "fixture_sha256": "3" * 64, "cpu_extension_sha256": "4" * 64, "cpu_outputs_sha256": "5" * 64,
            "load_s": .5, "first_s": .1, "median_ms": 1., "atom_steps_per_s": 1.e6,
            "peak_rss_mb": 100., "peak_vram_total_mib": 10., "retained_vram_steady_mib": 5.}


def test_selection_checks_all_policies_and_accepts_automatic_fallback(tmp_path, monkeypatch):
    rc, out = _run_study(tmp_path, monkeypatch, _selection_case, ["select", "m", "--sets", "2", "--verify-selection"])
    assert rc == 0 and out["verify_selection"] and out["status"] == "verified"
    assert "threshold_fraction" not in out and len(out["suite_sha256"]) == 64
    assert [r["spec"]["selection_arm"] for r in out["cases"]] == [
        arm for arm in ARMS for _ in range(2)] * 2
    assert [r["repeat"] for r in out["cases"]] == [0, 1] * 10
    assert [r["budget"] for r in out["cases"]] == ([4 << 30] * 2 + [BIG] * 6 + [4 << 30] * 2) * 2


@pytest.mark.parametrize("arm", ["auto", "bspline", "cubic"])
def test_selection_warms_each_possible_receiver_before_timing(tmp_path, monkeypatch, arm):
    seen = []

    def run(spec, env, *args):
        seen.append((spec.get("selection_warmup"), spec["precision"], spec["numbers"],
                     env.get("TM_CUDA_QUINTIC"), env.get("TM_BSPLINE"), spec.get("exact", False)))
        return _selection_case(spec, env, *args)

    rc, out = _run_study(tmp_path, monkeypatch, run,
                         ["select", "m", "--sets", "8", "--arms", arm, "--verify-selection"])
    assert rc == 0 and len(out["cases"]) == 4
    expected = {"cubic": (0, None, False), "bspline": (None, 1, False),
                "quintic": (1, None, False), "exact": (None, None, True)}
    modes = list(expected.values()) if arm == "auto" else [expected[arm]]
    assert seen[:-4] == [(True, p, SETS[2], *mode) for p in ("fp32", "fp64") for mode in modes]
    assert all(not warm and numbers == SETS[8] for warm, _, numbers, *_ in seen[-4:])


def test_selection_rejects_a_warmup_on_the_wrong_receiver(monkeypatch, capsys):
    from types import SimpleNamespace
    from bench import cuda_spline_tables as study

    sampler = SimpleNamespace(samples=[(0, 20)], uuid="GPU-test", method="test", stop=lambda: None)
    monkeypatch.setattr(study, "Sampler", lambda: sampler)
    monkeypatch.setattr(study.time, "sleep", lambda t: None)

    def fallback(spec, env, *args):
        assert spec["selection_warmup"] and env["TM_BSPLINE"] == 1
        return {"radial": "cubic"}

    monkeypatch.setattr(study, "run_case", fallback)
    assert study.main(["select", "m", "--arms", "bspline", "--verify-selection"]) == 1
    assert "warm-up for fp32 2 bspline used cubic" in capsys.readouterr().err


@pytest.mark.parametrize("damage", [
    lambda r: r["tables"].clear(),
    lambda r: r.update(cuda_radial={"operators": {"radial 2 exact": 0}, "total_bytes": 0},
                       tables=[{"radial": "exact", "bytes": 0}]),
    lambda r: r["cuda_radial"].update(total_bytes=0),
    lambda r: r.update(budget=4 << 30),
    lambda r: r.update(precision="fp64"),
    lambda r: r.update(device_bytes=40 << 30),
    lambda r: r.update(cpu_outputs_sha256="b" * 64),
    lambda r: r.update(fixture_sha256="a" * 64),
    lambda r: r.update(cpu_extension_sha256="0" * 64),
    lambda r: r["outputs"].pop("forces"),
    lambda r: r["outputs"].update(stress=["<f8", [3, 3], "6" * 64]),
    lambda r: r["accuracy"].update(passed=False),
    lambda r: r["accuracy"].update(oracle="unverified"),
    lambda r: r["accuracy"].update(repeat_bitwise_equal=False),
    lambda r: r["accuracy"]["absolute_tolerances"].update(forces=1.),
    lambda r: r["accuracy"]["max_absolute_error"].update(forces=1.),
    lambda r: r["accuracy"]["max_absolute_error"].pop("energy_per_atom"),
    lambda r: r["accuracy"]["max_absolute_error"].update(stress=float("inf")),
    lambda r: r["source"].update(gpu_uuid="another device"),
    lambda r: r.update(source=None),
    lambda r: r["source"].update(model_sha256=1),
    lambda r: r.update(first_s="invalid"),
    lambda r: r.update(error="out of memory"),
])
def test_selection_keeps_failure_and_stops_on_bad_evidence(tmp_path, monkeypatch, damage):
    calls = 0

    def change(spec, *args):
        nonlocal calls
        row = _selection_case(spec, *args)
        if spec.get("selection_arm") == "cubic":
            calls += 1
            if calls == 2:
                damage(row)
        return row

    rc, out = _run_study(tmp_path, monkeypatch, change, ["select", "m", "--sets", "2", "--verify-selection"])
    assert rc == 1 and out["status"] == "error"
    assert len(out["cases"]) == 4 and out["cases"][-1]["error"]


def test_selection_oracle_runs_after_measurement_on_identical_atoms(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import torch
    import turbomace
    from bench import cuda_spline_tables as study
    from bench import suite

    source = tmp_path / "m.tmace"
    source.write_bytes(b"model")
    props = SimpleNamespace(uuid="BADF00D0-0011-4826-abbc-7BE76F097122", total_memory=80 << 30)
    jobs = []
    program = object()
    reference = dict(energy=np.array([2.]), forces=np.zeros((256, 3)), stress=np.zeros((1, 3, 3)))

    def compute(at, forces, stress):
        assert forces and stress
        jobs.append(at)
        return dict(energy=2., forces=np.zeros((256, 3)), stress=np.eye(3) * 1.e-6)

    def cpu(atoms, forces, stress):
        assert forces and stress and atoms == [jobs[-1]]
        jobs.append("oracle")
        return reference

    def load(model, **kwargs):
        if model is program:
            assert kwargs == dict(device="cpu", precision="fp64", radial="exact", num_threads=1)
            return SimpleNamespace(compute=cpu)
        assert model == str(source) and kwargs == dict(device="cuda", precision="fp32")
        engine = SimpleNamespace(memory_report=lambda: {"radial 2 cubic": 4096, "spline_tables": 4096})
        return SimpleNamespace(compute=compute, device="cuda:0", precision="fp32", program=program, engine=engine,
                               notices=[], spline_mem_budget=4 << 30)

    monkeypatch.setattr(study, "_rss_mb", lambda: 5.)
    monkeypatch.setattr(study, "_peak_rss_mb", lambda: 10.)
    monkeypatch.setattr(study.time, "sleep", lambda _: None)
    monkeypatch.setattr(turbomace, "load", load)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    row = study.child(dict(precision="fp32", model=str(source), numbers=SETS[2], atoms=256,
                           warmup=1, calls=2, selection_arm="auto"))
    assert len(jobs) == 5 and jobs[-1] == "oracle" and all(a is jobs[0] for a in jobs[:-1])
    assert row["accuracy"]["repeat_bitwise_equal"] and row["accuracy"]["passed"]
    assert row["accuracy"]["max_absolute_error"] == dict(energy_per_atom=0., forces=0., stress=1.e-6)
    assert row["cpu_outputs_sha256"] == suite._array_hash(reference)
    assert row["cuda_radial"]["total_bytes"] == 4096
