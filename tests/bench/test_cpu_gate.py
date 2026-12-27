"""The CPU timing gate: noise rule of `compare`, environment checks, round aggregation, the driver, the configs."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from bench import cpu_gate, suite

ROOT = Path(__file__).resolve().parents[2]


def runtime(sha="ext"):
    return {
        "python": "3.12.0", "platform": "test-linux", "machine": "x86_64", "cpu_model": "test-cpu", "cpu_count": 72,
        "cpu_isa": "v3", "cpu_extension_sha256": sha, "packages": {"numpy": "1"}, "engine_threads": 16,
        "torch_threads": 16, "cuda_build": False, "environment": {"OMP_NUM_THREADS": "16"}, "extension_sha256": sha,
        "build_provenance": {"status": "recorded", "settings": {
            "cache": {"CMAKE_BUILD_TYPE": "Release"}, "compiler_versions": {"cxx": "g++"},
            "blas_libraries": {"libblas": "hash"}}},
    }


def worker_row(median, sha="ext", rss=1000, warnings=(), atoms=64):
    return {
        "status": "success", "atoms": atoms, "systems": 1, "edges_at_cutoff": 10,
        "timing": suite.timing_stats([median] * 3, atoms=atoms, systems=1),
        "accuracy": {"passed": True, "oracle": "test"}, "memory": {"process_peak_rss_bytes": rss},
        "provenance": {"fixture_sha256": "f", "program_sha256": "p", "model_source": {"v": 1}, "runtime": runtime(sha)},
        "environment_check": {"checked": True, "controlled": not warnings, "warnings": list(warnings)},
        "worker_returncode": 0, "stdout_tail": "", "stderr_tail": "",
    }


def report(case, rounds, sha="ext", warnings=()):
    """A finished report whose single case has the given round medians (seconds)."""
    row = cpu_gate.aggregate_rounds([worker_row(m, sha, warnings=warnings) for m in rounds])
    identity = suite.case_id(case)
    return {"schema_version": 1, "status": "pass", "finished_utc": "2026-11-12T12:00:00Z", "rounds": len(rounds),
            "controlled": not warnings, "expected_case_ids": [identity],
            "metadata": {"commit": "abc", "runner_sha256": "runner"},
            "results": [{"case_id": identity, "case": case, **row}]}


CASE = {"name": "graph-64-t16-fp64", "device": "cpu", "threads": 16, "precision": "fp64"}


def verdict(base_rounds, cand_rounds, **kwargs):
    return suite.compare_reports(report(CASE, base_rounds), report(CASE, cand_rounds), **kwargs)


def test_slowdown_with_separated_rounds_is_a_regression():
    result = verdict([1.00, 1.01, 1.02], [1.06, 1.07, 1.08])
    assert result["status"] == "fail" and result["comparisons"][0]["status"] == "regression"


def test_slowdown_inside_the_round_noise_is_inconclusive_not_a_pass_or_a_fail():
    result = verdict([1.00, 1.05, 1.10], [1.02, 1.09, 1.12])  # median +4%, rounds overlap
    row = result["comparisons"][0]
    assert result["status"] == "inconclusive" and row["status"] == "inconclusive"
    assert row["noisy"] and result["noisy_cases"] == [row["case_id"]]


def test_strict_mode_applies_the_plain_median_rule_to_the_same_reports():
    result = verdict([1.00, 1.05, 1.10], [1.02, 1.09, 1.12], strict=True)
    assert result["status"] == "fail" and "noisy_cases" not in result


def test_small_changes_pass_and_a_spread_above_the_threshold_is_flagged():
    result = verdict([1.00, 1.01, 1.02], [1.00, 1.02, 1.03])
    assert result["status"] == "pass" and not result["comparisons"][0]["noisy"]
    result = verdict([1.00, 1.08, 1.10], [1.00, 1.02, 1.03])
    assert result["status"] == "pass" and result["comparisons"][0]["noisy"]


def test_two_rounds_are_not_enough_for_the_noise_rule():
    base = report(CASE, [1.0, 1.0, 1.0])
    cand = report(CASE, [1.2, 1.2, 1.2])
    for r in (base, cand):
        del r["results"][0]["timing"]["round_medians_seconds"]
        del r["results"][0]["timing"]["round_samples_seconds"]
    assert suite.compare_reports(base, cand)["status"] == "fail"


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("change", [
    "stale", "nonpositive", "nonfinite", "bool", "lost_round", "lost_sample", "changed_sample",
    "case_count", "report_count", "missing_medians", "unequal_groups",
])
def test_compare_rejects_inconsistent_round_times(strict, change):
    a, b = report(CASE, [1.] * 3), report(CASE, [1.04, 1.05, 1.06])
    row = b["results"][0]
    timing = row["timing"]
    if change == "stale":
        timing["median_seconds"] = 1.  # a regression would appear to pass
    elif change in ("nonpositive", "nonfinite", "bool"):
        timing["round_medians_seconds"][0] = {"nonpositive": 0., "nonfinite": float("inf"), "bool": True}[change]
    elif change == "lost_round":
        timing["round_medians_seconds"].pop()
    elif change == "lost_sample":
        row["case"] = a["results"][0]["case"] = {**CASE, "samples": 3}
        timing["round_samples_seconds"][1].pop()
    elif change == "changed_sample":
        timing["round_samples_seconds"][2] = [1.] * 3
    elif change == "case_count":
        row["rounds"] = 4
    elif change == "report_count":
        b["rounds"] = 4
    elif change == "missing_medians":
        del timing["round_medians_seconds"]
    else:
        timing["round_samples_seconds"].append([1.06] * 3)
    for base, cand in ((a, b), (b, a)):
        assert suite.compare_reports(base, cand, strict=strict)["status"] == "incomparable"


def test_gate_keeps_all_samples_and_the_lower_middle_round_for_an_even_count():
    rows = [worker_row(m) for m in (1.2, .9, 1.3, 1.0)]
    combined = cpu_gate.aggregate_rounds(rows)
    t = combined["timing"]
    assert t["median_seconds"] == 1.1 and t["samples_seconds"] == [1.] * 3
    assert t["round_samples_seconds"] == [[m] * 3 for m in (1.2, .9, 1.3, 1.0)]
    assert "round 4" in t["samples_note"]
    rows[-1]["timing"]["samples_seconds"][0] = -1.
    assert t["round_samples_seconds"][-1] == [1.] * 3
    assert cpu_gate.aggregate_rounds(rows)["status"] == "error"


def test_older_reports_with_round_medians_still_use_the_noise_rule():
    a, b = report(CASE, [1., 1.05, 1.10]), report(CASE, [1.02, 1.09, 1.12])
    for item in (a, b):
        del item["results"][0]["timing"]["round_samples_seconds"]
    assert suite.compare_reports(a, b)["status"] == "inconclusive"


def test_driver_detects_an_incomplete_set_of_rounds(tmp_path):
    builds = {"base": {suite.case_id(CASE): [worker_row(1.)] * 2}}
    result = cpu_gate.build_report("base", tmp_path, "one", [CASE], builds, 3, "start")
    assert result["status"] == "fail" and "expected 3 rounds" in result["results"][0]["error"]


def test_uncontrolled_environment_is_reported_and_can_make_a_case_incomparable():
    warning = "node busy before the timed calls: other processes used 3.0 cores"
    base, cand = report(CASE, [1.0] * 3), report(CASE, [1.0] * 3, warnings=[warning])
    result = suite.compare_reports(base, cand)
    assert result["status"] == "pass" and result["uncontrolled_environment"]
    assert result["comparisons"][0]["environment_warnings"] == [warning]
    strict = suite.compare_reports(base, cand, require_controlled=True)
    assert strict["status"] == "incomparable" and warning in strict["comparisons"][0]["reason"]


@pytest.mark.parametrize("check", [None, {"checked": False, "controlled": True},
                                        {"checked": True, "controlled": False}])
def test_controlled_comparison_requires_positive_observations(check):
    base, cand = report(CASE, [1.0] * 3), report(CASE, [1.0] * 3)
    cand["results"][0]["environment_check"] = check
    assert suite.compare_reports(base, cand)["status"] == "pass"
    result = suite.compare_reports(base, cand, require_controlled=True)
    assert result["status"] == "incomparable"
    assert "not verified" in result["comparisons"][0]["reason"]


def test_strict_suite_run_fails_when_control_is_unobserved(tmp_path, monkeypatch):
    row = worker_row(1.0)
    del row["environment_check"]
    monkeypatch.setattr(suite, "worker_env", lambda case: {})
    monkeypatch.setattr(suite, "run_worker", lambda *args: row)
    config = {"name": "test", "cases": [CASE]}
    for strict, code in ((False, 0), (True, 1)):
        output = tmp_path / f"results-{strict}.json"
        assert suite.run_suite(config, output, require_controlled=strict) == code
        assert json.loads(output.read_text())["controlled"] is False


@pytest.mark.parametrize("threads,affinity,node,env,foreign,expected", [
    (16, 36, 72, {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}, {"a": 0.1}, []),
    (16, 36, 72, {}, {"a": 0.0}, ["OMP_PROC_BIND", "OMP_PLACES"]),
    (16, 36, 72, {"OMP_PROC_BIND": "false", "OMP_PLACES": "cores"}, {}, ["OMP_PROC_BIND"]),
    (1, 36, 72, {}, {}, []),
    (64, 36, 72, {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}, {}, ["oversubscribed"]),
    (64, 72, 72, {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}, {}, []),
    (8, 72, 72, {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}, {}, ["not restricted"]),
    (16, 36, 72, {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}, {"before": 4.0, "during": 0.2}, ["node busy before"]),
])
def test_environment_warnings(threads, affinity, node, env, foreign, expected):
    warnings = suite._environment_warnings(threads, affinity, node, env, foreign)
    assert len(warnings) == len(expected)
    assert all(any(key in text for text in warnings) for key in expected)


def test_environment_watch_finds_no_foreign_load_on_an_idle_python_process(monkeypatch):
    if not Path("/proc/stat").exists():
        pytest.skip("needs /proc/stat")
    monkeypatch.setenv("OMP_PROC_BIND", "close")
    monkeypatch.setenv("OMP_PLACES", "cores")
    watch = suite._EnvironmentWatch({"device": "cpu", "threads": 1})
    check = watch.finish()
    assert check["checked"] and set(check["foreign_cores"]) == {"before the timed calls", "during the timed calls"}
    assert suite._EnvironmentWatch({"device": "metal", "threads": 1}).finish() is None


def test_aggregate_uses_the_median_round_and_keeps_the_first_rounds_accuracy():
    rows = [worker_row(0.9, rss=1), worker_row(1.5, rss=2), worker_row(1.0, rss=3)]
    rows[0]["accuracy"] = {"passed": True, "oracle": "full"}
    rows[1]["accuracy"] = rows[2]["accuracy"] = {"passed": True, "oracle": "none"}
    out = cpu_gate.aggregate_rounds(rows)
    assert out["timing"]["median_seconds"] == 1.0 and out["timing"]["round_medians_seconds"] == [0.9, 1.5, 1.0]
    assert out["memory"]["process_peak_rss_bytes"] == 3 and out["rounds"] == 3
    assert out["accuracy"]["oracle"] == "full"
    assert out["timing"]["round_spread_fraction"] == pytest.approx(0.6)
    assert "stdout_tail" not in out


@pytest.mark.parametrize("field", [
    "fixture_sha256", "program_sha256", "model_source", "cpu_extension_sha256", "extension_sha256",
    "cpu_isa", "engine_threads", "atoms", "systems", "edges_at_cutoff",
])
@pytest.mark.parametrize("round_index", [0, 2])
def test_gate_preserves_the_identity_of_every_worker(field, round_index):
    rows = [worker_row(t) for t in (1., 1.001, 1.002)]
    # The middle round supplies the timing. Neither the validated round
    # nor the last one can use a different input or CPU kernel.
    changed = rows[round_index]
    if field in changed:
        changed[field] += 1
    elif field in changed["provenance"]:
        changed["provenance"][field] = {"v": 2} if field == "model_source" else "other"
    else:
        runtime = changed["provenance"]["runtime"]
        runtime[field] = {"cpu_isa": "v4", "engine_threads": 8}.get(field, "other")

    out = cpu_gate.aggregate_rounds(rows)
    assert out["status"] == "error" and "round" in out["error"]
    base = report(CASE, [1.] * 3)
    candidate = report(CASE, [1.] * 3)
    candidate["results"][0].update(out)
    assert suite.compare_reports(base, candidate, require_controlled=True)["status"] == "incomparable"


@pytest.mark.parametrize("change", ["accuracy", "repeat", "missing", "median", "missing_module"])
def test_gate_rejects_invalid_rounds_with_success_status(change):
    rows = [worker_row(t) for t in (1., 1.001, 1.002)]
    later = rows[-1]
    if change == "accuracy":
        later["accuracy"]["passed"] = False
    elif change == "repeat":
        later["accuracy"]["repeat_bitwise_equal"] = False
    elif change == "missing":
        del later["accuracy"]
    elif change == "median":
        later["timing"]["median_seconds"] = float("nan")
    else:
        del later["provenance"]["runtime"]["cpu_extension_sha256"]
    out = cpu_gate.aggregate_rounds(rows)
    assert out["status"] == "error" and "round 3" in out["error"]
    json.dumps(out, allow_nan=False)


def test_gate_accepts_different_core_numbers_and_retains_full_validation():
    rows = [worker_row(t) for t in (1., 1.001, 1.002)]
    for index, row in enumerate(rows):
        row["provenance"]["runtime"]["cpu_affinity"] = list(range(index, index + 16))
        row["accuracy"]["oracle"] = "full" if not index else "repeat"
        row["accuracy"]["repeat_bitwise_equal"] = True
    out = cpu_gate.aggregate_rounds(rows)
    assert out["status"] == "success" and out["accuracy"] == rows[0]["accuracy"]
    assert out["timing"]["median_seconds"] == 1.001
    assert verdict([1.] * 3, [1.] * 3)["status"] == "pass"
    assert suite.compare_reports(report(CASE, [1.] * 3, sha="original"),
                                 report(CASE, [1.] * 3, sha="optimized"))["status"] == "pass"


@pytest.mark.parametrize("field", ["extension_sha256", "cpu_extension_sha256"])
def test_same_build_requires_the_active_binary_in_each_case(field):
    base, other = report(CASE, [1.] * 3), report(CASE, [1.] * 3)
    # Replacing only the dispatch target can keep the base module identical.
    other["results"][0]["provenance"]["runtime"][field] = "changed"
    comparison = suite.compare_reports(base, other)
    assert comparison["status"] == "pass"
    assert not cpu_gate.summarise(comparison, base, other, .03)["same_build"]


def test_changed_round_is_an_error_in_the_report(tmp_path):
    rows = [worker_row(t) for t in (1., 1.001, 1.002)]
    rows[0]["provenance"]["fixture_sha256"] = "validated-on-another-fixture"
    builds = {"cand": {suite.case_id(CASE): rows}}
    result = cpu_gate.build_report("cand", tmp_path, "one", [CASE], builds, 3, "start")
    failed, = result["results"]
    assert result["status"] == "fail" and failed["status"] == "error"
    assert "fixture" in failed["error"] and "timing" not in failed


def test_aggregate_keeps_the_first_rounds_profile():
    rows = [worker_row(0.9), worker_row(1.5), worker_row(1.0)]
    rows[0]["profile"] = {"calls": 3, "wall_ms": 1.0}
    rows[1]["profile"] = rows[2]["profile"] = None
    assert cpu_gate.aggregate_rounds(rows)["profile"] == {"calls": 3, "wall_ms": 1.0}


def test_worker_profiles_only_in_the_first_round(monkeypatch, tmp_path):
    seen = []

    def fake_run(command, cwd, env, text, capture_output, timeout):
        seen.append(env["TM_BENCH_PROFILE_CALLS"])
        return subprocess.CompletedProcess(command, 1, "", "")

    monkeypatch.setattr(cpu_gate.subprocess, "run", fake_run)
    monkeypatch.delenv("TM_BENCH_PROFILE_CALLS", raising=False)
    for r in range(3):
        cpu_gate.run_worker("python", tmp_path, CASE, [], r, 10, False)
    monkeypatch.setenv("TM_BENCH_PROFILE_CALLS", "0")
    cpu_gate.run_worker("python", tmp_path, CASE, [], 0, 10, False)
    assert seen == ["3", "0", "0", "0"]


def test_a_failed_round_is_not_averaged_away():
    rows = [worker_row(1.0), {"status": "error", "error": "boom", "stderr_tail": "x"}, worker_row(1.0)]
    out = cpu_gate.aggregate_rounds(rows)
    assert out["status"] == "error" and out["error"] == "boom"


def test_aggregate_merges_environment_warnings_of_all_rounds():
    rows = [worker_row(1.0), worker_row(1.0, warnings=["node busy"]), worker_row(1.0)]
    check = cpu_gate.aggregate_rounds(rows)["environment_check"]
    assert not check["controlled"] and check["warnings"] == ["node busy"]


def test_aggregate_requires_an_environment_observation_in_each_round():
    rows = [worker_row(1.0), worker_row(1.0), worker_row(1.0)]
    del rows[1]["environment_check"]
    row = cpu_gate.aggregate_rounds(rows)
    assert not row["environment_check"]["checked"]
    assert not row["environment_check"]["controlled"]
    assert row["environment_check"]["rounds_checked"] == 2
    base, cand = report(CASE, [1.0] * 3), report(CASE, [1.0] * 3)
    cand["results"][0].update(row)
    assert suite.compare_reports(base, cand, require_controlled=True)["status"] == "incomparable"


def test_build_order_alternates_by_round_and_by_case():
    firsts = {(r, i): cpu_gate.order_of(r, i)[0] for r in range(2) for i in range(2)}
    assert firsts[(0, 0)] == "base" and firsts[(1, 0)] == "cand" and firsts[(0, 1)] == "cand" and firsts[(1, 1)] == "base"
    assert set(cpu_gate.order_of(0, 0)) == {"base", "cand"}


def test_pinning_prefix_depends_on_the_thread_count():
    one, wide = "numactl --cpunodebind=0 --membind=0", "numactl --interleave=all"
    assert cpu_gate.pin_prefix(16, 36, one, wide) == one.split()
    assert cpu_gate.pin_prefix(36, 36, one, wide) == one.split()
    assert cpu_gate.pin_prefix(64, 36, one, wide) == wide.split()
    assert cpu_gate.pin_prefix(64, 36, one, "") == []


def test_matrix_covers_fp32_twins_16_threads_sweep_and_a_large_case():
    def cases(name):
        return suite.load_config(ROOT / "bench" / "configs" / f"{name}.json")["cases"]

    assert {c["precision"] for c in cases("cpu-fp32")} == {"fp32"}
    sixteen = cases("cpu-16t")
    assert {c["threads"] for c in sixteen} == {16} and {c["precision"] for c in sixteen} == {"fp32", "fp64"}
    assert {8 * c["structure"]["repeat"] ** 3 for c in sixteen} == {64, 216, 512, 1000, 10648}
    sweep = cases("cpu-sweep")
    assert {c["threads"] for c in sweep} == {1, 2, 4, 8, 16, 32, 64}
    assert {c["structure"]["repeat"] for c in sweep} == {5}
    (large,) = cases("cpu-large")
    assert 90_000 <= 8 * large["structure"]["repeat"] ** 3 <= 110_000 and large["validate"] == "repeat"
    real = cases("cpu-real")
    assert {5 * c["structure"]["repeat"] ** 3 for c in real} == {40, 135, 320, 1080, 10985}
    assert {c["structure"]["kind"] for c in real} == {"perovskite"}


def test_names_are_unique_across_the_gate_configs():
    configs = [ROOT / "bench" / "configs" / f"{n}.json" for n in ("cpu", "cpu-fp32", "cpu-16t", "cpu-sweep", "cpu-large")]
    cases = cpu_gate.select_cases(configs)
    assert len({c["name"] for c in cases}) == len(cases) == 23 + 5 + 10 + 14 + 1
    assert [c["name"] for c in cpu_gate.select_cases(configs, only="^graph-(64|216|512|1000|10648)-t16-fp32$")] == [
        f"graph-{n}-t16-fp32" for n in (64, 216, 512, 1000, 10648)]
    with pytest.raises(ValueError):
        cpu_gate.select_cases([configs[0], configs[0]])


def test_validate_field_is_checked_and_absent_cases_keep_their_identifiers(tmp_path):
    config = {"schema_version": 1, "name": "t", "cases": [{"name": "a"}]}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(config))
    case = suite.load_config(path)["cases"][0]
    assert "validate" not in case
    config["cases"][0]["validate"] = "nothing"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        suite.load_config(path)


def test_perovskite_fixture_needs_sr_ti_o():
    pytest.importorskip("ase")
    case = {"batch": 1, "structure": {"kind": "perovskite", "repeat": 2, "seed": 1}}
    with pytest.raises(suite.UnsupportedCase):
        suite._structures(case, [1, 6, 8])
    (atoms,) = suite._structures(case, [8, 22, 38])
    assert len(atoms) == 40 and sorted(set(atoms.get_chemical_symbols())) == ["O", "Sr", "Ti"]


def fake_gate(monkeypatch, tmp_path, slowdown, rounds=3, same_binary=True):
    """Run cpu_gate.main with a worker that returns synthetic timings: the candidate is `slowdown` times the base."""
    config = {"schema_version": 1, "name": "fake", "defaults": {"device": "cpu", "threads": 2, "samples": 3},
              "cases": [{"name": "one"}, {"name": "two", "precision": "fp32"}]}
    path = tmp_path / "fake.json"
    path.write_text(json.dumps(config))
    calls = []

    def worker(python, root, case, prefix, round_index, timeout, validate_all):
        calls.append((str(python), case["name"], round_index, prefix))
        jitter = 1 + 0.004 * ((round_index * 7 + len(calls)) % 3)
        median = 0.01 * jitter * (slowdown if python == "cand-python" else 1.0)
        return worker_row(median, sha="same" if same_binary or python == "base-python" else "other")

    monkeypatch.setattr(cpu_gate, "run_worker", worker)
    out = tmp_path / "out"
    code = cpu_gate.main(["--config", str(path), "--output", str(out), "--base-python", "base-python", "--base-root",
                          str(tmp_path), "--cand-python", "cand-python", "--cand-root", str(tmp_path),
                          "--rounds", str(rounds), "--one-socket", "numactl --cpunodebind=0 --membind=0",
                          "--socket-cores", "36"])
    return code, out, calls


def test_driver_passes_a_run_of_the_same_binary_and_writes_the_reports(monkeypatch, tmp_path, capsys):
    code, out, calls = fake_gate(monkeypatch, tmp_path, slowdown=1.0)
    assert code == 0
    for name in ("base.json", "cand.json", "compare.json", "table.txt", "table.md", "gate.json", "runs.jsonl"):
        assert (out / name).is_file(), name
    gate = json.loads((out / "gate.json").read_text())
    assert gate["status"] == "pass" and gate["same_build"] and gate["too_noisy_cases"] == []
    cand = json.loads((out / "cand.json").read_text())
    assert cand["rounds"] == 3 and all(len(r["timing"]["round_medians_seconds"]) == 3 for r in cand["results"])
    assert len(calls) == 2 * 2 * 3 and all(c[3] == ["numactl", "--cpunodebind=0", "--membind=0"] for c in calls)
    assert [c[0] for c in calls[:4]] == ["base-python", "cand-python", "cand-python", "base-python"]  # interleaved
    assert {c[2] for c in calls} == {0, 1, 2}
    assert "gate PASS" in capsys.readouterr().out
    # the reports are bench.suite reports: the standalone compare accepts them
    assert suite.compare_reports(json.loads((out / "base.json").read_text()), cand)["status"] == "pass"


def test_driver_fails_a_slowdown_above_the_threshold(monkeypatch, tmp_path):
    code, out, _ = fake_gate(monkeypatch, tmp_path, slowdown=1.10)
    gate = json.loads((out / "gate.json").read_text())
    assert code == 1 and gate["status"] == "fail" and gate["regressions"] == ["one", "two"]


def test_driver_lists_two_runs_of_one_build_that_differ_by_more_than_the_threshold_as_too_noisy(monkeypatch, tmp_path):
    code, out, _ = fake_gate(monkeypatch, tmp_path, slowdown=1.04)
    gate = json.loads((out / "gate.json").read_text())
    assert gate["same_build"] and gate["too_noisy_cases"] == ["one", "two"]


def test_driver_needs_three_rounds(tmp_path):
    with pytest.raises(SystemExit):
        cpu_gate.main(["--config", "x", "--output", str(tmp_path), "--base-python", "p", "--base-root", "r",
                       "--cand-python", "p", "--cand-root", "r", "--rounds", "2"])


def test_slurm_script_avoids_the_word_the_site_scheduler_rejects():
    text = (ROOT / "scripts" / "cluster" / "cpu_gate.slurm").read_text()
    assert ("mod" + "ule") not in text.lower() and "\r" not in text
    assert text.startswith("#!/bin/bash") and "--exclusive" in text and "OMP_PROC_BIND=close" in text


def test_allowed_cpus_counts_the_union_over_threads():
    if not hasattr(suite.os, "sched_getaffinity"):
        pytest.skip("needs sched_getaffinity")
    assert suite._allowed_cpus() >= len(suite.os.sched_getaffinity(0))


@pytest.mark.parametrize("device", ["cuda", "cuda:1", "hip", "hip:1"])
@pytest.mark.parametrize("foreign,expected", [(0.1, True), (2., False), (None, False)])
def test_gpu_controlled_requires_observed_host_conditions(monkeypatch, device, foreign, expected):
    monkeypatch.setattr(suite.sys, "platform", "linux")
    monkeypatch.setattr(suite, "_allowed_cpus", lambda: 1)
    monkeypatch.setattr(suite.os, "cpu_count", lambda: 32)
    # A quiet preflight. During timing, one core belongs to this worker.
    busy = None if foreign is None else 2.0 + foreign
    snapshots = iter(((0., 1., 0.), (.5, 1., 0.), (1., 1., 0.), (2., busy, 1.)))
    monkeypatch.setattr(suite._EnvironmentWatch, "_snapshot", staticmethod(lambda: next(snapshots)))
    monkeypatch.setattr(suite.time, "sleep", lambda _: None)
    report = suite._EnvironmentWatch({"device": device, "threads": 1}).finish()
    assert report["scope"] == "host CPU affinity and node CPU load"
    assert report["checked"] is (foreign is not None)
    assert report["controlled"] is expected
    assert suite._report_controlled([{"status": "success", "environment_check": report}]) is expected
    if foreign == 2.:
        assert "node busy during the timed calls" in report["warnings"][0]


@pytest.mark.parametrize("device", ["cuda:0", "hip:0"])
def test_gpu_controlled_no_observation_off_linux(monkeypatch, device):
    monkeypatch.setattr(suite.sys, "platform", "darwin")
    assert suite._EnvironmentWatch({"device": device, "threads": 1}).finish() is None
