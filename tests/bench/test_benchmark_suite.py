"""Benchmark orchestration checks that do not require a model, compiler or GPU."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from bench import suite


@pytest.fixture
def benchmark_config():
    return {
        "schema_version": 1,
        "name": "unit-test",
        "defaults": {
            "device": "cpu", "threads": 1, "warmup": 1,
            "samples": 3, "iterations": 2, "radial": "spline",
            "precision": "fp64", "outputs": "efs",
        },
        "cases": [{
            "name": "small-bulk", "scope": "graph",
            "model": {"kind": "synthetic", "variant": "residual", "seed": 0},
            "structure": {"kind": "bulk", "repeat": 1, "seed": 1},
            "batch": 1,
        }],
    }


def write_config(tmp_path, config):
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(config))
    return path


def test_config_inherits_defaults_and_honors_case_overrides(tmp_path, benchmark_config):
    benchmark_config["cases"][0]["threads"] = 2
    config = suite.load_config(write_config(tmp_path, benchmark_config))
    case = config["cases"][0]
    assert case["threads"] == 2
    assert case["samples"] == 3
    assert case["iterations"] == 2
    assert case["device"] == "cpu"


@pytest.mark.parametrize("device", ["cpu", "metal", "cuda", "cuda:1", "hip", "hip:1", "hpu", "hpu:1"])
def test_config_accepts_each_backend(tmp_path, benchmark_config, device):
    benchmark_config["cases"][0]["device"] = device
    config = suite.load_config(write_config(tmp_path, benchmark_config))
    assert config["cases"][0]["device"] == device


@pytest.mark.parametrize("field,value", [("samples", 0), ("warmup", -1), ("scope", "unknown"), ("device", "unknown")])
def test_invalid_case_is_rejected_before_work_starts(tmp_path, benchmark_config, field, value):
    benchmark_config["cases"][0][field] = value
    with pytest.raises(ValueError):
        suite.load_config(write_config(tmp_path, benchmark_config))


def test_empty_suite_is_rejected(tmp_path, benchmark_config):
    benchmark_config["cases"] = []
    with pytest.raises(ValueError):
        suite.load_config(write_config(tmp_path, benchmark_config))


def test_list_command_works_without_site_packages(tmp_path, benchmark_config):
    path = write_config(tmp_path, benchmark_config)
    result = subprocess.run(
        [sys.executable, "-S", "-m", "bench.suite", "list", "--config", str(path)],
        cwd=Path(__file__).resolve().parents[2], text=True, capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "small-bulk" in result.stdout


def test_case_id_is_independent_of_json_key_order(tmp_path, benchmark_config):
    case = suite.load_config(write_config(tmp_path, benchmark_config))["cases"][0]
    reordered = dict(reversed(list(case.items())))
    reordered["model"] = dict(reversed(list(case["model"].items())))
    assert suite.case_id(case) == suite.case_id(reordered)


@pytest.mark.parametrize("change", [{"threads": 2}, {"model": {"kind": "synthetic", "variant": "residual", "seed": 1}}])
def test_case_id_distinguishes_workload_changes(tmp_path, benchmark_config, change):
    case = suite.load_config(write_config(tmp_path, benchmark_config))["cases"][0]
    altered = deepcopy(case)
    altered.update(change)
    assert suite.case_id(case) != suite.case_id(altered)


def test_timing_statistics_use_median_and_preserve_raw_samples():
    samples = [0.5, 0.1, 0.3, 0.2, 0.4]
    stats = suite.timing_stats(samples, atoms=120, systems=3)
    assert stats["samples_seconds"] == samples
    assert stats["median_seconds"] == pytest.approx(0.3)
    assert stats["min_seconds"] == pytest.approx(0.1)
    assert 0.4 <= stats["p95_seconds"] <= 0.5
    assert stats["atoms_per_second"] == pytest.approx(400)
    assert stats["systems_per_second"] == pytest.approx(10)


@pytest.mark.parametrize("samples", [[], [math.nan]])
def test_timing_statistics_reject_invalid_measurements(samples):
    with pytest.raises(ValueError):
        suite.timing_stats(samples, atoms=10, systems=1)


@pytest.fixture
def successful_report(tmp_path, benchmark_config):
    case = suite.load_config(write_config(tmp_path, benchmark_config))["cases"][0]
    return {
        "schema_version": 1,
        "status": "pass", "finished_utc": "2026-10-27T12:00:00Z",
        "expected_case_ids": [suite.case_id(case)],
        "metadata": {"commit": "baseline-commit", "runner_sha256": "same-runner"},
        "results": [{
            "case_id": suite.case_id(case), "case": case, "status": "success",
            "accuracy": {"passed": True},
            "timing": suite.timing_stats([1.0, 1.0, 1.0], atoms=8, systems=1),
            "provenance": {
                "fixture_sha256": "same-fixture", "program_sha256": "same-program",
                "model_source": {"synthetic_factory_version": 1},
                "runtime": {
                    "python": "3.12.0", "platform": "test-linux", "machine": "x86_64",
                    "cpu_model": "test-cpu", "cpu_count": 4,
                    "cpu_isa": "base", "cpu_extension_sha256": "baseline-cpu-extension",
                    "packages": {"numpy": "test-version"},
                    "engine_threads": 1, "torch_threads": 1, "cuda_build": False,
                    "environment": {"OMP_NUM_THREADS": "1"},
                    "build_provenance": {"status": "recorded", "settings": {
                        "cache": {"CMAKE_BUILD_TYPE:STRING": "Release"},
                        "compiler_versions": {"cxx": "test-compiler"},
                        "blas_libraries": {"libblas": "same-blas-hash"},
                    }},
                    "extension_sha256": "baseline-extension",
                },
            },
        }],
    }


def _set_sample_times(row, seconds):
    """Simulate an actual slowdown, including the samples that produced the median."""
    values = [seconds] * row["case"]["samples"]
    row["timing"].update(suite.timing_stats(values, row.get("atoms", 8), row.get("systems", 1)))


@pytest.mark.parametrize("median,status", [(1.03, "pass"), (1.031, "fail")])
def test_comparison_applies_strict_regression_threshold(successful_report, median, status):
    candidate = deepcopy(successful_report)
    _set_sample_times(candidate["results"][0], median)
    comparison = suite.compare_reports(successful_report, candidate)
    assert comparison["status"] == status
    assert comparison["comparisons"][0]["change_fraction"] == pytest.approx(median - 1)


def test_comparison_allows_changed_engine_revision(successful_report):
    candidate = deepcopy(successful_report)
    candidate["metadata"]["commit"] = "optimized-commit"
    candidate["results"][0]["provenance"]["runtime"]["extension_sha256"] = "optimized-extension"
    candidate["results"][0]["provenance"]["runtime"]["cpu_extension_sha256"] = "optimized-cpu-extension"
    assert suite.compare_reports(successful_report, candidate)["status"] == "pass"


def test_comparison_allows_other_cores_and_cmake_file_hash(successful_report):
    base = successful_report["results"][0]["provenance"]["runtime"]
    base["cpu_affinity"] = [4, 5, 6, 7]
    base["build_provenance"]["settings"]["cmake_project_sha256"] = "a"
    candidate = deepcopy(successful_report)
    runtime = candidate["results"][0]["provenance"]["runtime"]
    runtime["cpu_affinity"] = [54, 55, 56, 57]
    runtime["build_provenance"]["settings"]["cmake_project_sha256"] = "b"
    assert suite.compare_reports(successful_report, candidate)["status"] == "pass"
    runtime["cpu_affinity"] = [54, 55]
    assert suite.compare_reports(successful_report, candidate)["status"] == "incomparable"
    runtime["cpu_affinity"] = [54, 55, 56, 57]
    base["platform"] = "Linux-4.18.0-553.169.1.el8_10.x86_64-x86_64-with-glibc2.28"
    runtime["platform"] = "Linux-4.18.0-553.174.1.el8_10.x86_64-x86_64-with-glibc2.28"
    assert suite.compare_reports(successful_report, candidate)["status"] == "pass"  # kernel patch level
    runtime["platform"] = "Linux-4.18.0-553.174.1.el8_10.x86_64-x86_64-with-glibc2.34"
    assert suite.compare_reports(successful_report, candidate)["status"] == "incomparable"
    runtime["platform"] = base["platform"]
    runtime["build_provenance"]["settings"]["cache"]["CMAKE_BUILD_TYPE:STRING"] = "Debug"
    assert suite.compare_reports(successful_report, candidate)["status"] == "incomparable"


def test_execution_switches_are_recorded_in_benchmark_provenance(monkeypatch):
    monkeypatch.setenv("TM_PLAN", "0")
    monkeypatch.setattr(suite, "_command", lambda args: "test-git-output")
    assert suite._source_metadata()["config_environment"]["TM_PLAN"] == "0"


def test_changed_runner_is_incomparable(successful_report):
    candidate = deepcopy(successful_report)
    candidate["metadata"]["runner_sha256"] = "different-runner"
    assert suite.compare_reports(successful_report, candidate)["status"] == "incomparable"


def test_missing_runner_hash_on_both_reports_is_incomparable(successful_report):
    del successful_report["metadata"]["runner_sha256"]
    assert suite.compare_reports(successful_report, deepcopy(successful_report))["status"] == "incomparable"


@pytest.mark.parametrize("field", ["fixture_sha256", "runtime"])
def test_missing_provenance_on_both_reports_is_incomparable(successful_report, field):
    del successful_report["results"][0]["provenance"][field]
    assert suite.compare_reports(successful_report, deepcopy(successful_report))["status"] == "incomparable"


@pytest.mark.parametrize("field", ["python", "cpu_isa"])
def test_incomplete_runtime_on_both_reports_is_incomparable(successful_report, field):
    del successful_report["results"][0]["provenance"]["runtime"][field]
    assert suite.compare_reports(successful_report, deepcopy(successful_report))["status"] == "incomparable"


def test_unfinished_reports_are_incomparable(successful_report):
    del successful_report["status"]
    assert suite.compare_reports(successful_report, deepcopy(successful_report))["status"] == "incomparable"


def test_matching_partial_case_subsets_cannot_pass_comparison(successful_report):
    successful_report["expected_case_ids"].append("case-never-completed")
    assert suite.compare_reports(successful_report, deepcopy(successful_report))["status"] == "incomparable"


def test_unrecorded_build_is_incomparable_even_when_both_reports_match(successful_report):
    runtime = successful_report["results"][0]["provenance"]["runtime"]
    runtime["build_provenance"] = {"status": "unrecorded"}
    assert suite.compare_reports(successful_report, deepcopy(successful_report))["status"] == "incomparable"


def test_cuda_comparison_requires_gpu_provenance(successful_report):
    row = successful_report["results"][0]
    row["case"]["device"] = "cuda:0"
    row["case_id"] = suite.case_id(row["case"])
    successful_report["expected_case_ids"] = [row["case_id"]]
    assert suite.compare_reports(successful_report, deepcopy(successful_report))["status"] == "incomparable"


@pytest.fixture
def hip_report(successful_report):
    row = successful_report["results"][0]
    row["case"]["device"] = "hip:0"
    row["case_id"] = suite.case_id(row["case"])
    successful_report["expected_case_ids"] = [row["case_id"]]
    runtime = row["provenance"]["runtime"]
    runtime.update(gpu={"backend": "hip", "architecture": "gfx90a", "wave_size": 64},
                   hip_build_info={"compiled_hip_version": 60200000, "architectures": "gfx90a"},
                   hip_runtime_version=60200000, hip_extension_sha256="hip-baseline",
                   hip_build_provenance={"status": "recorded", "settings": {
                       "cache": {"CMAKE_HIP_ARCHITECTURES": "gfx90a"},
                       "compiler_versions": {"CMAKE_HIP_COMPILER": "hip-clang-version"},
                       "blas_libraries": {}, "hip_libraries": {"libamdhip64": "runtime-hash"},
                   }})
    row["memory"] = {"hip_owned_device": {"current_bytes": 1024, "peak_bytes": 2048,
                                          "scope": "process-wide DeviceBuffer allocated capacity per device"},
                     "process_peak_rss_before_validation_bytes": 4096}
    return successful_report


@pytest.fixture
def radial_pair(hip_report):
    report = hip_report
    spline, = report["results"]
    exact = deepcopy(spline)
    report["results"].append(exact)
    for row, mode in ((spline, "cubic"), (exact, "exact")):
        if mode == "exact":
            row["case"]["radial"] = "exact"
            row["case_id"] = suite.case_id(row["case"])
            report["expected_case_ids"].append(row["case_id"])
        row.update(atoms=8, systems=1)
        row["accuracy"].update(oracle="model", absolute_tolerances=suite._accuracy_limits(row["case"]),
                               max_absolute_error=dict(energy_per_atom=0., forces=0., stress=0.))
        row["provenance"]["runtime"]["hip_switches"] = {"TM_REX_DIRECT": "1"}
        size = 128 if mode == "exact" else 0
        tables = 0 if size else 400
        memory = {"radial 3 " + mode: tables, "n_nodes": 8, "n_edges": 12, "tile_rows_active": 5,
                  "spline_tables": tables, "radial_exact_held": 3 * size, "radial_exact_scratch": size,
                  "radial_exact_planned": 3 * size, "radial_graph_weights": size,
                  "radial_graph_derivatives": size, "radial_view_weights": 0, "radial_view_derivatives": 0}
        row["memory"]["hip_engine_memory_report"] = memory
        samples = []
        for u, v in ((.1, .3), (.3, .2), (.5, .1)):
            parts = {"conv recv pass": 3.}
            if size:
                parts.update({"radial Wm": u, "radial dWm": v, "radial staged final": .05})
            samples.append({"parts_ms": parts, "engine_calls": 1})
        row["hip_event_profile"] = dict(samples=samples, calls=3, radial_layout=suite._hip_radial_layout(memory))
    exact["timing"] = suite.timing_stats([1.5, 1.6, 1.8], 8, 1)
    return report


def test_hip_radial_summary(radial_pair, tmp_path):
    from bench import hip_radial

    source = tmp_path / "hip.json"
    output = tmp_path / "summary.json"
    source.write_text(json.dumps(radial_pair))
    assert hip_radial.main([str(source), "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["report_sha256"] == suite._file_hash(source)
    pair, = result["pairs"]
    exact = pair["exact"]
    assert exact["wall_ms"] == 1600 and exact["atom_steps_per_second"] == 5
    assert exact["buffers_bytes"]["radial_exact_held"] == 384 and exact["owned_device_peak_bytes"] == 2048
    assert exact["final_layer_ms"]["final_total"] == pytest.approx(.55)
    assert pair["spline"]["final_layer_ms"]["final_total"] == 0
    assert pair["spline"]["buffers_bytes"]["spline_tables"] == 400
    assert pair["exact_over_spline_wall"] == 1.6
    with pytest.raises(SystemExit):
        hip_radial.main([str(source), "--output", str(source)])
    source.write_text("{}")
    with pytest.raises(SystemExit):
        hip_radial.main([str(source), "--output", str(output)])


@pytest.mark.parametrize("key,value", [
    ("status", "error"),
    ("provenance.fixture_sha256", "new"),
    ("provenance.runtime.hip_extension_sha256", "changed"),
    ("provenance.runtime.hip_switches.TM_REX_DIRECT", "0"),
    ("provenance.runtime.hip_build_provenance.status", "unrecorded"),
    ("accuracy.max_absolute_error.stress", 0.5),
    ("accuracy.absolute_tolerances.forces", 1.0),
    ("hip_event_profile.radial_layout.tile_rows_active", 99),
    ("hip_event_profile.calls", 4),
    ("timing.median_seconds", 1.1),
    ("memory.hip_engine_memory_report.radial_exact_held", 0),
    ("memory.hip_engine_memory_report.radial_graph_weights", -1),
    ("memory.hip_engine_memory_report.spline_tables", 64),
])
def test_hip_radial_rejects_incompatible_runs(radial_pair, key, value):
    from bench import hip_radial

    target = radial_pair["results"][1]
    *path, field = key.split(".")
    for item in path:
        target = target[item]
    target[field] = value
    with pytest.raises(ValueError):
        hip_radial.summarize(radial_pair)


def test_hip_radial_rejects_fallback_and_partial_coverage(radial_pair):
    from bench import hip_radial

    spline, exact = radial_pair["results"]
    memory = spline["memory"]["hip_engine_memory_report"]
    memory["radial 7 exact"] = 0
    spline["hip_event_profile"]["radial_layout"] = suite._hip_radial_layout(memory)
    with pytest.raises(ValueError, match="every HIP radial"):
        hip_radial.summarize(radial_pair)
    del memory["radial 7 exact"]
    spline["hip_event_profile"]["radial_layout"] = suite._hip_radial_layout(memory)
    parts = exact["hip_event_profile"]["samples"][0]["parts_ms"]
    del parts["radial dWm"]
    with pytest.raises(ValueError, match="final-layer events"):
        hip_radial.summarize(radial_pair)
    parts["radial dWm"] = float("nan")
    with pytest.raises(ValueError, match="invalid final-layer"):
        hip_radial.summarize(radial_pair)
    radial_pair["results"].pop()
    with pytest.raises(ValueError, match="manifest"):
        hip_radial.summarize(radial_pair)
    radial_pair["expected_case_ids"].pop()
    with pytest.raises(ValueError, match="one exact"):
        hip_radial.summarize(radial_pair)


def test_hip_radial_rejects_repeat_cases_and_views(radial_pair):
    from bench import hip_radial

    spline, exact = radial_pair["results"]
    exact["hip_event_profile"]["samples"][0]["engine_calls"] = 2
    with pytest.raises(ValueError, match="one native evaluation"):
        hip_radial.summarize(radial_pair)
    exact["hip_event_profile"]["samples"][0]["engine_calls"] = 1
    memory = exact["memory"]["hip_engine_memory_report"]
    memory.update(radial_view_weights=128, radial_graph_weights=0)
    with pytest.raises(ValueError, match="graph-sized"):
        hip_radial.summarize(radial_pair)
    memory.update(radial_view_weights=0, radial_exact_held=256)
    with pytest.raises(ValueError, match="unexpected materialised"):
        hip_radial.summarize(radial_pair)
    exact["case"].update(name="renamed", radial="spline")
    exact["case_id"] = suite.case_id(exact["case"])
    radial_pair["expected_case_ids"][1] = exact["case_id"]
    with pytest.raises(ValueError, match="duplicate"):
        hip_radial.summarize(radial_pair)


def test_require_complete_idle_samples_and_same_pci_address(hip_report):
    row = hip_report["results"][0]
    row["provenance"]["runtime"]["hip_switches"] = {suite.hip_idle.MARKER: "1"}
    record = dict(index=0, pci_bus_id="0000:cb:00.0", source="amdgpu/gpu_busy_percent",
                  interval_s=.25, before=[0]*4, after=[0]*4)
    row["hip_idle_samples"] = record
    row["hip_event_profile"] = {"hip_idle_samples": deepcopy(record)}
    assert suite.compare_reports(hip_report, deepcopy(hip_report))["status"] == "pass"

    def reject(**changes):
        candidate = deepcopy(hip_report)
        candidate["results"][0].update(changes)
        assert suite.compare_reports(hip_report, candidate)["status"] == "incomparable"

    reject(hip_idle_samples=None)
    reject(hip_idle_samples=dict(record, index=1))
    reject(hip_idle_samples=dict(record, after=[0, 1, 0, 0]))
    reject(hip_event_profile={})
    displaced = dict(record, pci_bus_id="0000:cc:00.0")
    reject(hip_event_profile={"hip_idle_samples": displaced})
    reject(hip_idle_samples=displaced, hip_event_profile={"hip_idle_samples": displaced})


def test_hip_comparison_allows_changed_extension_and_applies_gate(hip_report):
    candidate = deepcopy(hip_report)
    candidate["results"][0]["provenance"]["runtime"]["hip_extension_sha256"] = "hip-candidate"
    assert suite.compare_reports(hip_report, candidate)["status"] == "pass"
    _set_sample_times(candidate["results"][0], 1.031)
    assert suite.compare_reports(hip_report, candidate)["status"] == "fail"


def test_sender_comparison_holds_binary_and_numerical_checks_fixed(hip_report):
    before = hip_report["results"][0]
    before["accuracy"]["repeat_bitwise_equal"] = True
    before["provenance"]["runtime"]["hip_sender"] = {"sender": "block", "chunk_rows": 0}
    other = deepcopy(hip_report)
    after = other["results"][0]
    runtime = after["provenance"]["runtime"]
    runtime["hip_sender"] = {"sender": "wave", "chunk_rows": 5}
    after["memory"]["hip_engine_memory_report"] = {"sender_chunk_bytes": 256}
    assert suite.compare_reports(hip_report, other)["status"] == "incomparable"
    compare = lambda: suite.compare_reports(hip_report, other, compare_hip_sender=True)
    report = compare()
    assert report["status"] == "pass"
    row = report["comparisons"][0]
    assert row["candidate_sender_list_bytes"] == 256 and row["baseline_peak_bytes"] == 2048
    _set_sample_times(after, 1.031)
    assert compare()["status"] == "fail"
    after["accuracy"]["repeat_bitwise_equal"] = False
    assert compare()["status"] == "incomparable"
    after["accuracy"]["repeat_bitwise_equal"] = True
    runtime["hip_extension_sha256"] = "rebuilt"
    assert compare()["status"] == "incomparable"


def test_sender_run_checks_actual_dispatch_and_chunking():
    runtime = {"hip_sender": {"sender": "wave", "chunk_rows": 7}, "gpu": {"wave_size": 64}}
    report = dict(hip_sender_width=64, sender_chunks=4, sender_chunk_bytes=42)
    suite._check_hip_sender(runtime, report, 22)
    for k, v in (("hip_sender_width", 32), ("sender_chunks", 3), ("sender_chunk_bytes", 0)):
        with pytest.raises(ValueError, match="HIP sender"):
            suite._check_hip_sender(runtime, {**report, k: v}, 22)


@pytest.mark.parametrize("field", ["hip_build_provenance", "hip_runtime_version"])
def test_hip_comparison_rejects_missing_native_provenance(hip_report, field):
    del hip_report["results"][0]["provenance"]["runtime"][field]
    assert suite.compare_reports(hip_report, deepcopy(hip_report))["status"] == "incomparable"


def test_hip_comparison_requires_recorded_compiler_arch_and_libraries(hip_report):
    del hip_report["results"][0]["provenance"]["runtime"]["hip_build_provenance"]["settings"]["hip_libraries"]
    assert suite.compare_reports(hip_report, deepcopy(hip_report))["status"] == "incomparable"


@pytest.mark.parametrize("memory", [
    {}, {"hip_owned_device": {"current_bytes": 2, "peak_bytes": 1, "scope": "owned"},
         "process_peak_rss_before_validation_bytes": 4096},
])
def test_hip_comparison_requires_valid_owned_peak_and_host_peak(hip_report, memory):
    hip_report["results"][0]["memory"] = memory
    assert suite.compare_reports(hip_report, deepcopy(hip_report))["status"] == "incomparable"


def test_hip_case_supports_both_precisions_and_radial_modes(tmp_path, benchmark_config):
    benchmark_config["defaults"].update(device="hip:0", precision="fp32", radial="exact")
    case = suite.load_config(write_config(tmp_path, benchmark_config))["cases"][0]
    assert (case["device"], case["precision"], case["radial"]) == ("hip:0", "fp32", "exact")


def test_cuda_exact_matrix():
    cases = suite.load_config(suite.ROOT / "bench/configs/single_element_exact_cuda.json")["cases"]
    assert {(c["device"], c["radial"], c["precision"], c["structure"]["repeat"]) for c in cases} == {
        ("cuda", "exact", precision, repeat) for precision in ("fp32", "fp64") for repeat in (2, 3, 4)
    }


def test_hip_matrix_lists_without_site_packages():
    result = subprocess.run([sys.executable, "-S", "-m", "bench.hip", "--list"],
                            cwd=suite.ROOT, text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert len(result.stdout.splitlines()) == 8
    assert "hip:0 graph exact fp64" in result.stdout
    assert "hip:0 graph spline fp32" in result.stdout


def test_changed_case_cannot_reuse_an_existing_identifier(successful_report):
    candidate = deepcopy(successful_report)
    candidate["results"][0]["case"]["batch"] = 2
    assert suite.compare_reports(successful_report, candidate)["status"] == "incomparable"


def test_changed_provenance_is_incomparable(successful_report):
    candidate = deepcopy(successful_report)
    candidate["results"][0]["provenance"]["program_sha256"] = "different-model"
    assert suite.compare_reports(successful_report, candidate)["status"] == "incomparable"


def test_unsuccessful_cases_cannot_pass_comparison(successful_report):
    candidate = deepcopy(successful_report)
    candidate["results"][0]["status"] = "skipped"
    assert suite.compare_reports(successful_report, candidate)["status"] == "incomparable"


def test_failed_accuracy_cannot_pass_even_with_success_status(successful_report):
    candidate = deepcopy(successful_report)
    candidate["results"][0]["accuracy"]["passed"] = False
    candidate["results"][0]["timing"]["median_seconds"] = 0.01
    assert suite.compare_reports(successful_report, candidate)["status"] == "incomparable"


def test_missing_or_additional_cases_are_not_silently_ignored(successful_report):
    baseline, candidate = deepcopy(successful_report), deepcopy(successful_report)
    extra = deepcopy(candidate["results"][0])
    extra["case_id"] = "extra-case"
    candidate["results"].append(extra)
    result = suite.compare_reports(baseline, candidate)
    assert result["status"] == "incomparable"
    assert len(result["comparisons"]) == 2


def test_empty_reports_are_not_a_successful_baseline():
    empty = {"schema_version": 1, "results": []}
    assert suite.compare_reports(empty, empty)["status"] == "incomparable"


def test_duplicate_case_ids_are_rejected(successful_report):
    candidate = deepcopy(successful_report)
    candidate["results"].append(deepcopy(candidate["results"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        suite.compare_reports(successful_report, candidate)


@pytest.mark.parametrize("median", [0, "1.0"])
def test_invalid_report_timings_are_incomparable(successful_report, median):
    candidate = deepcopy(successful_report)
    candidate["results"][0]["timing"]["median_seconds"] = median
    assert suite.compare_reports(successful_report, candidate)["status"] == "incomparable"


@pytest.mark.parametrize("backend", ["cpu", "hip", "cuda"])
@pytest.mark.parametrize("change", [
    "median", "count", "elapsed", "nanoseconds", "iterations", "warmup", "nonpositive", "truth", "timing",
])
def test_gate_matches_each_timed_sample_to_its_clock(backend, change, request):
    if backend == "cuda":
        base, other = request.getfixturevalue("cuda_spline_reports")
    else:
        base = request.getfixturevalue("hip_report" if backend == "hip" else "successful_report")
        other = deepcopy(base)
    for report in (base, other):
        row = report["results"][0]
        n = row["case"]["iterations"]
        row["timing"].update(iterations_per_sample=n, sample_elapsed_ns=[n * 10**9] * row["case"]["samples"])
    options = {"compare_cuda_quintic": backend == "cuda"}
    assert suite.compare_reports(base, other, **options)["status"] == "pass"
    row = other["results"][0]
    t = row["timing"]
    if change == "median":
        t["median_seconds"] = .9
    elif change == "count":
        t["samples_seconds"].pop()
        t["sample_elapsed_ns"].pop()
    elif change == "elapsed":
        t["sample_elapsed_ns"][0] += 1
    elif change == "nanoseconds":
        t["sample_elapsed_ns"].pop()
    elif change == "iterations":
        t["iterations_per_sample"] += 1
    elif change == "warmup":
        t["warmup_calls"] = row["case"]["warmup"] + 1
    elif change == "nonpositive":
        t["samples_seconds"][1] = 0.
    elif change == "truth":
        t["median_seconds"] = True
    else:
        row["timing"] = None
    result = suite.compare_reports(base, other, **options)
    assert result["status"] == "incomparable" and "timing" in result["comparisons"][0]["reason"]


def test_summarised_time_needs_the_matching_samples_without_nanoseconds(successful_report):
    candidate = deepcopy(successful_report)
    candidate["results"][0]["timing"]["samples_seconds"] = [1.1] * 3
    assert suite.compare_reports(successful_report, candidate)["status"] == "incomparable"


def test_repeat_validation_requires_finite_identical_values():
    import numpy as np

    actual = {"energy": np.array([1.])}
    assert suite._repeat_validation(actual, actual)["passed"]
    changed = {"energy": np.nextafter(actual["energy"], 2.)}
    result = suite._repeat_validation(actual, changed)
    assert not result["passed"] and not result["repeat_bitwise_equal"]
    bad = {"energy": np.array([np.inf])}
    assert not suite._repeat_validation(bad, bad)["passed"]


def test_repeat_compares_bits_shapes_and_all_keys():
    import numpy as np

    left = {"energy": np.zeros(1)}
    assert not suite._repeat_validation({}, {})["passed"]
    for right in ({"energy": np.array([-0.])}, {"energy": np.zeros(1, dtype=np.float32)},
                  {"energy": np.zeros((1, 1))}, dict(left, forces=np.zeros((3, 3))), {}):
        result = suite._repeat_validation(left, right)
        assert not result["repeat_bitwise_equal"] and not result["passed"]
    a = np.arange(24.).reshape(4, 6)[:, ::2]
    assert suite._bitwise_equal(dict(left, forces=a), dict(left, forces=a.copy()))


@pytest.mark.parametrize("torch_tensor", [False, True])
def test_benchmark_snapshots_outputs_before_reusing_buffers(torch_tensor):
    import numpy as np

    data = {"energy": np.zeros(1), "forces": np.zeros((2, 3)), "dE_dstrain": np.ones((1, 3, 3))}
    if torch_tensor:
        torch = pytest.importorskip("torch")
        data = {k: torch.from_numpy(v) for k, v in data.items()}
    cells, pbcs = [np.eye(3)], [np.zeros(3)]
    first = suite._result_arrays(data, cells, pbcs)
    data["dE_dstrain"][0, 0, 0] += 1.
    second = suite._result_arrays(data, cells, pbcs)
    # Neither derivative enters the periodic accuracy error. They still differ in a bitwise repeat.
    np.testing.assert_array_equal(first["stress"], second["stress"])
    assert not suite._repeat_validation(first, second)["passed"]
    data["energy"][0] += 1.
    data["forces"][1, 0] += 1.
    assert first["energy"][0] == second["energy"][0] == 0.
    assert first["forces"][1, 0] == second["forces"][1, 0] == 0.


@pytest.mark.parametrize("outputs", ["e", "ef", "efs"])
def test_required_fields_on_a_repeat(outputs):
    import numpy as np

    atoms = [range(2), range(3)]
    valid = dict(energy=np.zeros(2), forces=np.zeros((5, 3)), stress=np.zeros((2, 3, 3)))
    expected = dict(list(valid.items())[:len(outputs)])
    suite._check_outputs(expected, atoms, outputs, "repeat")
    for key in expected:
        partial = expected.copy()
        del partial[key]
        for faulty in (partial, dict(expected, **{key: expected[key][:1]}),
                       dict(expected, **{key: expected[key].astype(np.int32)})):
            with pytest.raises(ValueError, match="repeat " + key):
                suite._check_outputs(faulty, atoms, outputs, "repeat")


def test_gate_requires_repeat_evidence_in_repeat_only_cases(successful_report):
    row, = successful_report["results"]
    row["case"]["validate"] = "repeat"
    row["case_id"] = suite.case_id(row["case"])
    successful_report["expected_case_ids"] = [row["case_id"]]
    for flag, expected in [(None, "incomparable"), (False, "incomparable"), (True, "pass")]:
        if flag is not None:
            row["accuracy"]["repeat_bitwise_equal"] = flag
        assert suite.compare_reports(successful_report, successful_report)["status"] == expected


def test_invalid_comparison_threshold_is_rejected(successful_report):
    with pytest.raises(ValueError):
        suite.compare_reports(successful_report, successful_report, math.nan)


@pytest.mark.parametrize("failure", ["false-success", "timeout"])
def test_worker_failure_is_recorded_and_fails_run(tmp_path, monkeypatch, benchmark_config, failure):
    config = suite.load_config(write_config(tmp_path, benchmark_config))
    output = tmp_path / "report.json"
    monkeypatch.setattr(suite, "_source_metadata", lambda: {})

    def worker(args, **kwargs):
        assert all(kwargs["env"][name] == "1" for name in suite.THREAD_VARIABLES)
        assert kwargs["env"]["PYTHONHASHSEED"] == "0"
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])
        if failure == "false-success":
            Path(args[-1]).write_text(json.dumps({"status": "success"}))
        return subprocess.CompletedProcess(args, returncode=7, stdout="", stderr="worker diagnostic")

    monkeypatch.setattr(suite.subprocess, "run", worker)
    assert suite.run_suite(config, output, timeout=1) != 0
    report = json.loads(output.read_text())
    assert report["status"] == "fail"
    assert report["results"][0]["status"] == ("timeout" if failure == "timeout" else "error")
    assert report["results"][0]["error"]


@pytest.mark.parametrize("require_all,exit_code", [(False, 0), (True, 1)])
def test_optional_skips_are_explicit_and_require_all_fails(tmp_path, monkeypatch, benchmark_config,
                                                        require_all, exit_code):
    config = suite.load_config(write_config(tmp_path, benchmark_config))
    optional = deepcopy(config["cases"][0])
    optional["name"] = "optional-case"
    config["cases"].append(optional)
    output = tmp_path / "report.json"
    monkeypatch.setattr(suite, "_source_metadata", lambda: {})

    def worker(args, **kwargs):
        case = json.loads(Path(args[-2]).read_text())
        status = "skipped" if case["name"] == "optional-case" else "success"
        Path(args[-1]).write_text(json.dumps({"status": status}))
        return subprocess.CompletedProcess(args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(suite.subprocess, "run", worker)
    assert suite.run_suite(config, output, require_all=require_all) == exit_code
    report = json.loads(output.read_text())
    assert [row["status"] for row in report["results"]] == ["success", "skipped"]


def test_run_with_only_skipped_cases_cannot_establish_a_baseline(tmp_path, monkeypatch, benchmark_config):
    config = suite.load_config(write_config(tmp_path, benchmark_config))
    output = tmp_path / "report.json"
    monkeypatch.setattr(suite, "_source_metadata", lambda: {})

    def worker(args, **kwargs):
        Path(args[-1]).write_text(json.dumps({"status": "skipped", "error": "unavailable"}))
        return subprocess.CompletedProcess(args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(suite.subprocess, "run", worker)
    assert suite.run_suite(config, output) != 0
    assert json.loads(output.read_text())["status"] == "fail"


def test_cpu_fp32_benchmark_runs_and_records_active_engine(tmp_path, benchmark_config):
    pytest.importorskip("torch")
    pytest.importorskip("mace")
    pytest.importorskip("ase")
    from turbomace import _isa

    benchmark_config["defaults"].update(precision="fp32", warmup=1, samples=1, iterations=1)
    config = suite.load_config(write_config(tmp_path, benchmark_config))
    output = tmp_path / "fp32-report.json"
    assert suite.run_suite(config, output, timeout=60, require_all=True) == 0
    row = json.loads(output.read_text())["results"][0]
    assert row["status"] == "success"
    assert row["accuracy"]["passed"]
    assert row["timing"]["median_seconds"] > 0
    runtime = row["provenance"]["runtime"]
    assert runtime["cpu_isa"] == _isa.name
    assert runtime["cpu_extension_sha256"] == suite._file_hash(_isa.cpu.__file__)
    assert {"TM_ISA", "TM_PLAN"} <= runtime["environment"].keys()
    # the profile pass after the timed samples: per-op and per-stage means of 3 calls
    profile = row["profile"]
    assert profile["calls"] == 3 and profile["engine_calls"] == 3
    assert {"graph", "geometry", "harmonics", "zero_grad", "dE_dvec", "forces", "virial"} <= profile["stages_ms"].keys()
    assert profile["ops"] and all(op["forward_ms"] >= 0 and op["backward_ms"] >= 0 for op in profile["ops"])
    assert 0 < profile["recorded_ms"] <= profile["engine_ms"] <= profile["wall_ms"]
    assert profile["recorded_ms"] == pytest.approx(profile["engine_ms"], rel=0.02)


def test_profile_pass_can_be_turned_off(tmp_path, monkeypatch, benchmark_config):
    config = suite.load_config(write_config(tmp_path, benchmark_config))
    monkeypatch.setattr(suite, "_source_metadata", lambda: {})
    seen = []

    def worker(args, **kwargs):
        seen.append(kwargs["env"]["TM_BENCH_PROFILE_CALLS"])
        Path(args[-1]).write_text(json.dumps({"status": "success"}))
        return subprocess.CompletedProcess(args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(suite.subprocess, "run", worker)
    assert suite.run_suite(config, tmp_path / "report.json", profile_calls=0) == 0
    assert seen == ["0"]


def test_profile_table_reports_per_call_means_and_coverage():
    record = {"calls": 2, "total_ms": 20.0, "stages": {"graph": 1.0, "geometry": 3.0},
              "ops": [{"index": 0, "name": "conv", "forward_ms": 6.0, "backward_ms": 9.0}],
              "parts": [{"op": 0, "part": "conv bwd: spline", "ms": 4.0}]}
    table = suite.profile_table(record, [11_000_000, 13_000_000], 2)
    assert table["wall_ms"] == pytest.approx(12.0)
    assert table["engine_ms"] == pytest.approx(10.0)
    assert table["stages_ms"] == {"graph": 0.5, "geometry": 1.5}
    assert table["ops"][0]["forward_ms"] == 3.0 and table["ops"][0]["backward_ms"] == 4.5
    assert table["recorded_ms"] == pytest.approx(9.5)
    assert table["coverage"] == pytest.approx(9.5 / 12.0)
    assert table["outside_engine_ms"] == pytest.approx(2.0)
    assert table["parts"] == [{"op": 0, "part": "conv bwd: spline", "ms": 2.0}]


@pytest.mark.parametrize("kind,count", [("bulk", 8), ("triclinic", 2), ("molecule", 4)])
def test_structure_fixtures_are_seeded_and_respect_model_elements(benchmark_config, kind, count):
    np = pytest.importorskip("numpy")
    pytest.importorskip("ase")
    case = deepcopy(benchmark_config["cases"][0])
    case.update(batch=2, structure={"kind": kind, "repeat": 1, "seed": 17})
    first, second = suite._structures(case, [6, 14]), suite._structures(case, [6, 14])
    assert len(first) == 2
    for left, right in zip(first, second):
        assert len(left) == count
        assert set(left.numbers).issubset({6, 14})
        np.testing.assert_array_equal(left.positions, right.positions)
        np.testing.assert_array_equal(left.numbers, right.numbers)
        np.testing.assert_array_equal(left.cell.array, right.cell.array)
        np.testing.assert_array_equal(left.pbc, right.pbc)
    assert not np.array_equal(first[0].positions, first[1].positions)
    case["structure"]["seed"] += 1
    changed = suite._structures(case, [6, 14])
    assert not np.array_equal(first[0].positions, changed[0].positions)


def test_mgo_trajectory_start(tmp_path, benchmark_config):
    np = pytest.importorskip("numpy")
    bulk = pytest.importorskip("ase.build").bulk
    benchmark_config["cases"][0].update(batch=2, structure={"kind": "mgo", "repeat": 5, "seed": 13})
    case = suite.load_config(write_config(tmp_path, benchmark_config))["cases"][0]
    with pytest.raises(suite.UnsupportedCase, match="Mg and O"):
        suite._structures(case, [8, 14])
    frames = suite._structures(case, [8, 12])
    assert len(frames) == 2
    for i, atoms in enumerate(frames):
        reference = bulk("MgO", "rocksalt", a=4.21, cubic=True) * 5
        reference.rattle(.01, seed=13 + i)
        assert atoms.pbc.all() and len(atoms) == 1000
        np.testing.assert_array_equal(atoms.numbers, reference.numbers)
        np.testing.assert_array_equal(atoms.positions, reference.positions)
        np.testing.assert_array_equal(atoms.cell.array, reference.cell.array)


@pytest.mark.parametrize("source", ["actual", "expected"])
@pytest.mark.parametrize("key,shape", [
    ("energy", (1,)), ("energy", (2, 1)), ("forces", (1, 3)), ("forces", (4, 1)),
    ("stress", (2, 1, 3)), ("stress", (3, 3, 3)), ("stress", None),
])
def test_accuracy_refuses_incomplete_batches_before_broadcast_or_indexing(source, key, shape):
    import numpy as np
    from ase import Atoms

    atoms = [Atoms("HH", pbc=True, cell=[8] * 3), Atoms("HH")]
    full = dict(energy=np.zeros(2), forces=np.zeros((4, 3)), stress=np.zeros((2, 3, 3)))
    partial = full.copy()
    if shape is None:
        del partial[key]
    else:
        partial[key] = np.zeros(shape)
    left, right = (partial, full) if source == "actual" else (full, partial)
    with pytest.raises(ValueError, match=source + " " + key):
        suite._accuracy(left, right, atoms, suite.DEFAULTS, "test oracle")


@pytest.mark.parametrize("shape", [(1, 3, 3), (2, 3, 1), (3, 3, 3)])
def test_strain_conversion_requires_a_tensor_per_structure(shape):
    import numpy as np

    cells, pbc = [np.eye(3)] * 2, [np.ones(3), np.zeros(3)]
    with pytest.raises(ValueError, match="dE_dstrain"):
        suite._result_arrays(dict(dE_dstrain=np.zeros(shape)), cells, pbc)


def test_complete_batches_keep_the_original_nonperiodic_stress_convention():
    import numpy as np
    from ase import Atoms

    atoms = [Atoms("H", pbc=True, cell=[2] * 3), Atoms("HHH", cell=[4] * 3)]
    full = dict(energy=np.zeros(2), forces=np.zeros((4, 3)), dE_dstrain=np.ones((2, 3, 3)))
    actual = suite._result_arrays(full, [a.cell for a in atoms], [a.pbc for a in atoms])
    np.testing.assert_allclose(actual["stress"][0], 1 / 8)
    np.testing.assert_array_equal(actual["stress"][1], np.zeros((3, 3)))
    ref = dict(actual, stress=actual["stress"].copy())
    ref["stress"][1] = 12.
    assert suite._accuracy(actual, ref, atoms, suite.DEFAULTS, "test oracle")["passed"]


@pytest.mark.parametrize("error", [1e-3, math.nan])
def test_accuracy_gate_rejects_large_and_nonfinite_errors(benchmark_config, error):
    np = pytest.importorskip("numpy")
    ase = pytest.importorskip("ase")
    case = {**benchmark_config["defaults"], **benchmark_config["cases"][0]}
    atoms = [ase.Atoms("CC", positions=[[0, 0, 0], [1, 0, 0]], cell=np.eye(3) * 5, pbc=True)]
    expected = {"energy": np.array([0.0]), "forces": np.zeros((2, 3)), "stress": np.zeros((1, 3, 3))}
    actual = {key: value.copy() for key, value in expected.items()}
    actual["energy"][0] = error
    accuracy = suite._accuracy(actual, expected, atoms, case, "test oracle")
    assert accuracy["passed"] is False
    if math.isfinite(error):
        assert accuracy["max_absolute_error"]["energy_per_atom"] == pytest.approx(error / 2)


def test_accuracy_checks_requested_derivatives(benchmark_config):
    np = pytest.importorskip("numpy")
    ase = pytest.importorskip("ase")
    case = {**benchmark_config["defaults"], **benchmark_config["cases"][0]}
    atoms = [ase.Atoms("H", positions=[[0, 0, 0]], cell=np.eye(3) * 5, pbc=True)]
    expected = {"energy": np.zeros(1), "forces": np.zeros((1, 3)), "stress": np.zeros((1, 3, 3))}
    actual = {key: value.copy() for key, value in expected.items()}
    actual["stress"].flat[0] = 0.1
    accuracy = suite._accuracy(actual, expected, atoms, case, "test oracle")
    assert not accuracy["passed"]
    assert accuracy["max_absolute_error"]["stress"] == pytest.approx(0.1)


def test_energy_only_accuracy_does_not_require_force_or_stress_outputs(benchmark_config):
    np = pytest.importorskip("numpy")
    ase = pytest.importorskip("ase")
    case = {**benchmark_config["defaults"], "outputs": "e"}
    result = {"energy": np.array([0.0])}
    atoms = [ase.Atoms("H", positions=[[0, 0, 0]])]
    assert suite._accuracy(result, result, atoms, case, "test oracle")["passed"]


def test_replay_comparison_requires_equal_bytes_and_verified_mode(hip_report):
    before = hip_report["results"][0]
    before["case"].update(scope="resident", cache=True, samples=2, iterations=3)
    _set_sample_times(before, 1.)
    before["case_id"] = suite.case_id(before["case"])
    hip_report["expected_case_ids"] = [before["case_id"]]
    before["accuracy"]["repeat_bitwise_equal"] = True
    before["provenance"]["runtime"]["hip_switches"] = {
        "TM_HIP_EXPERIMENTAL_GRAPH": "1", "TM_BENCH_HIP_REPLAY": "staged"}
    before["memory"]["hip_timed_replay"] = dict(replays=6, direct_replays=0, staging_bytes=768,
                                                staging_bytes_avoided=0)
    other = deepcopy(hip_report)
    after = other["results"][0]
    runtime = after["provenance"]["runtime"]
    runtime["hip_switches"]["TM_BENCH_HIP_REPLAY"] = "direct"
    metrics = after["memory"]["hip_timed_replay"]
    metrics.update(direct_replays=6, staging_bytes=0, staging_bytes_avoided=768)
    assert suite.compare_reports(hip_report, other)["status"] == "incomparable"

    def compare():
        return suite.compare_reports(hip_report, other, compare_hip_replay=True)

    result = compare()
    assert result["status"] == "pass"
    assert result["comparisons"][0]["timed_staging_bytes_avoided"] == 768
    assert result["comparisons"][0]["candidate_peak_bytes"] == 2048
    _set_sample_times(after, 1.031)
    assert compare()["status"] == "fail"
    for obj, key, new in [(metrics, "replays", 7), (metrics, "direct_replays", 5),
                          (metrics, "staging_bytes_avoided", 96), (metrics, "staging_bytes", 768),
                          (after["accuracy"], "repeat_bitwise_equal", False),
                          (runtime, "hip_extension_sha256", "different"),
                          (runtime["hip_switches"], "TM_HIP_EXPERIMENTAL_GRAPH", "0")]:
        previous, obj[key] = obj[key], new
        assert compare()["status"] == "incomparable"
        obj[key] = previous
    with pytest.raises(ValueError, match="only one"):
        suite.compare_reports(hip_report, other, compare_hip_replay=True, compare_hip_sender=True)


@pytest.fixture
def device_reports(hip_report):
    row = hip_report["results"][0]
    row["provenance"].update(fixture_sha256="1" * 64, program_sha256="2" * 64, model_source={"file_sha256": "3" * 64})
    row["provenance"]["runtime"]["gpu"]["name"] = "AMD fixture"
    row["provenance"]["runtime"]["torch_hip"] = "6.2"
    row["memory"].update(torch_peak_allocated_bytes=1024, torch_peak_reserved_bytes=2048)
    row["accuracy"].update(oracle="fp64", repeat_bitwise_equal=True, units={"energy_per_atom": "eV/atom"},
                           max_absolute_error={"energy_per_atom": 1e-10}, absolute_tolerances={"energy_per_atom": 1e-8})
    row.update(atoms=8, systems=1, edges_at_cutoff=40)
    row["timing"].update(setup_seconds=10, first_call_seconds=2.0, iterations_per_sample=2, warmup_calls=1)
    hip_report["metadata"].update(commit="a" * 40, runner_sha256="b" * 64, dirty=False, status="")
    cuda_report = deepcopy(hip_report)
    cuda = cuda_report["results"][0]
    runtime = cuda["provenance"]["runtime"]
    for key in list(runtime):
        if "hip" in key:
            runtime.pop(key)
    runtime.update(gpu={"compute_capability": [8, 0], "name": "NVIDIA fixture"}, torch_cuda="12.9", cuda_build=True)
    runtime["build_provenance"]["settings"].update(
        cache={"CMAKE_CUDA_ARCHITECTURES": "80"}, compiler_versions={"CMAKE_CUDA_COMPILER": "fixture"})
    cuda["memory"].pop("hip_owned_device")
    cuda["timing"].update(suite.timing_stats([.25] * 3, 8, 1), first_call_seconds=1.5)
    for report, backend in ((hip_report, "hip"), (cuda_report, "cuda")):
        measurement = report["results"][0]
        measurement["case"].update(device=backend + ":0", scope="resident", outputs="e",
                                   model={"kind": "program", "path": f"/{backend}/model.tmace"})
        measurement["case_id"] = suite.case_id(measurement["case"])
        report["expected_case_ids"] = [measurement["case_id"]]
    return hip_report, cuda_report


@pytest.mark.parametrize("kind", ["device", "radial"])
def test_device_comparisons_reject_stale_raw_clock_readings(kind, request):
    from bench.device_pair import pair
    from bench.hip_radial import summarize

    if kind == "device":
        analyze, reports = pair, request.getfixturevalue("device_reports")
    else:
        analyze, reports = summarize, (request.getfixturevalue("radial_pair"),)
    for report in reports:
        row = report["results"][0]
        iters = row["case"]["iterations"]
        t = row["timing"]
        t.update(iterations_per_sample=iters,
                 sample_elapsed_ns=[round(x * 1e9 * iters) for x in t["samples_seconds"]])
    analyze(*reports)
    for report in reports:
        elapsed = report["results"][0]["timing"]["sample_elapsed_ns"]
        elapsed[0] += 1
        with pytest.raises(ValueError, match="nanoseconds"):
            analyze(*reports)
        elapsed[0] -= 1


def test_match_torchsim_versions_in_device_reports(device_reports):
    from bench.device_pair import pair

    for report in device_reports:
        measurement = report["results"][0]
        measurement["case"]["scope"] = "torchsim"
        measurement["case_id"] = suite.case_id(measurement["case"])
        report["expected_case_ids"] = [measurement["case_id"]]
        measurement["provenance"]["runtime"]["packages"] = {"torch-sim-atomistic": "0.5.0"}
    left, right = device_reports
    assert pair(left, right)["pairs"][0]["workload"]["case"]["torch_sim_version"] == "0.5.0"
    right["results"][0]["provenance"]["runtime"]["packages"]["torch-sim-atomistic"] = "0.8.0"
    with pytest.raises(ValueError):
        pair(left, right)


def test_device_pair_preserves_hip_idle_samples(device_reports):
    from bench.device_pair import pair

    hip, cuda = device_reports
    row = hip["results"][0]
    row["provenance"]["runtime"]["hip_switches"] = {suite.hip_idle.MARKER: "1"}
    row["hip_idle_samples"] = dict(index=0, pci_bus_id="0000:cb:00.0", source="amdgpu/gpu_busy_percent",
                                   interval_s=.25, before=[0]*4, after=[0]*4)
    result = pair(hip, cuda)
    assert result["pairs"][0]["hip"]["hip_idle_samples"] == row["hip_idle_samples"]
    assert "hip_idle_samples" not in result["pairs"][0]["cuda"]


def test_device_pair_reports_observations_without_regression_gate(tmp_path, device_reports):
    from bench.device_pair import pair
    left, right = device_reports
    old = deepcopy(device_reports)
    result = pair(left, right)
    assert "status" not in result and "threshold" not in result and result["controlled"] is False
    assert result["pairs"][0]["hip_over_cuda_median_time"] == 4
    assert result["pairs"][0]["hip_over_cuda_first_call"] == pytest.approx(4 / 3)
    assert result["pairs"][0]["hip"]["memory"]["hip_owned_device"]["peak_bytes"] == 2048
    assert device_reports == old
    assert suite.compare_reports(left, right)["status"] == "incomparable"
    a, b, out = (tmp_path / name for name in ("hip.json", "cuda.json", "pair.json"))
    a.write_text(json.dumps(left))
    b.write_text(json.dumps(right))
    assert suite.main(["pair", str(a), str(b), "--output", str(out)]) == 0
    assert json.loads(out.read_text()) == result
    with pytest.raises(SystemExit):
        suite.main(["pair", str(a), str(b), "--output", str(a)])
    assert json.loads(a.read_text()) == left


@pytest.mark.parametrize("field", ["dirty", "commit", "runner_sha256", "manifest", "duplicate", "program_sha256",
                                   "fixture_sha256", "file", "oracle", "tolerance", "error", "scope", "threads",
                                   "throughput", "memory", "compiler", "runtime", "failure", "hidden-case-change"])
def test_device_pair_rejects_unmatched_or_incomplete_evidence(device_reports, field):
    from bench.device_pair import pair
    left, right = device_reports
    row = right["results"][0]
    if field in ("commit", "runner_sha256", "dirty"):
        right["metadata"][field] = True if field == "dirty" else "c" * len(right["metadata"][field])
    elif field == "manifest":
        right["expected_case_ids"].clear()
    elif field == "duplicate":
        right["results"].append(deepcopy(row))
    elif field in ("program_sha256", "fixture_sha256"):
        row["provenance"][field] = "0" * 64
    elif field == "file":
        row["provenance"]["model_source"]["file_sha256"] = "0" * 64
    elif field == "oracle":
        row["accuracy"].pop("max_absolute_error")
    elif field == "tolerance":
        row["accuracy"]["absolute_tolerances"]["energy_per_atom"] = 1e-7
    elif field == "error":
        row["accuracy"]["max_absolute_error"]["energy_per_atom"] = 1.0
    elif field in ("scope", "threads"):
        row["case"][field] = "graph" if field == "scope" else 2
        row["case_id"] = suite.case_id(row["case"])
        right["expected_case_ids"] = [row["case_id"]]
    elif field == "throughput":
        row["timing"]["atoms_per_second"] *= 2
    elif field == "memory":
        row["memory"].pop("torch_peak_allocated_bytes")
    elif field == "compiler":
        row["provenance"]["runtime"]["build_provenance"]["settings"]["compiler_versions"].clear()
    elif field == "runtime":
        left["results"][0]["provenance"]["runtime"].pop("torch_hip")
    elif field == "failure":
        row["status"] = "error"
    else:
        row["case"]["precision"] = "fp32"
    with pytest.raises(ValueError):
        pair(left, right)


def test_graph_builder_comparison_requires_actual_dispatch(hip_report):
    before = hip_report["results"][0]
    before["case"].update(scope="resident", cache=False, samples=2, iterations=3)
    _set_sample_times(before, 1.)
    before["case_id"] = suite.case_id(before["case"])
    hip_report["expected_case_ids"] = [before["case_id"]]
    before["accuracy"]["repeat_bitwise_equal"] = True
    before["provenance"]["runtime"]["hip_switches"] = {"TM_HIP_DEVICE_GRAPH_EDGES": "0"}
    before["memory"]["hip_timed_graph_builds"] = {"host": 6, "device": 0}
    other = deepcopy(hip_report)
    after = other["results"][0]
    runtime = after["provenance"]["runtime"]
    runtime["hip_switches"]["TM_HIP_DEVICE_GRAPH_EDGES"] = "1"
    after["memory"]["hip_timed_graph_builds"] = {"host": 0, "device": 6}
    assert suite.compare_reports(hip_report, other)["status"] == "incomparable"

    def compare():
        return suite.compare_reports(hip_report, other, compare_hip_builder=True)

    result = compare()
    assert result["status"] == "pass"
    assert result["comparisons"][0]["candidate_builds"] == {"host": 0, "device": 6}
    _set_sample_times(after, 1.031)
    assert compare()["status"] == "fail"
    for obj, key, bad in [(after["memory"], "hip_timed_graph_builds", {"host": 1, "device": 5}),
                          (runtime, "hip_extension_sha256", "rebuilt"),
                          (runtime, "hip_switches", {"TM_HIP_DEVICE_GRAPH_EDGES": "1", "TM_SORTED_OFFSETS": "0"}),
                          (before["accuracy"], "repeat_bitwise_equal", False)]:
        old, obj[key] = obj[key], bad
        assert compare()["status"] == "incomparable"
        obj[key] = old
    for row in (before, after):
        row["provenance"]["runtime"]["hip_switches"]["TM_HIP_DEVICE_GRAPH_CHECK"] = "1"
    assert compare()["status"] == "incomparable"


def test_builder_counts_require_timed_dispatch_at_threshold():
    def report(h, d):
        return {"hip_host_graph_builds": h, "hip_device_graph_builds": d}
    before = report(2, 3)
    assert suite._builder_delta(before, report(7, 3), 99, 100, 5) == dict(host=5, device=0)
    assert suite._builder_delta(before, report(2, 8), 100, 100, 5) == dict(host=0, device=5)
    assert suite._builder_delta(before, report(7, 3), 100, 0, 5) == dict(host=5, device=0)
    for bad in ({}, report(3, 7), report(2, 9), report(2, 3)):
        with pytest.raises(ValueError, match="graph build count"):
            suite._builder_delta(before, bad, 100, 100, 5)

@pytest.mark.parametrize("baseline,candidate", [("block", "walk"), ("walk", "rtc"), ("rtc", "pair")])
def test_symcon_comparison_requires_timed_calls_and_matching_binary(hip_report, baseline, candidate):
    other = deepcopy(hip_report)
    for report, mode in ((hip_report, baseline), (other, candidate)):
        item, = report["results"]
        item["accuracy"]["repeat_bitwise_equal"] = True
        runtime = item["provenance"]["runtime"]
        runtime["hip_switches"] = {**suite.HIP_SYMCON[mode], "TM_HIP_EXPERIMENTAL_GRAPH": "0",
                                   "TM_SYMCON_JIT_PART": "64"}
        before = {"hip_symcon_block": 0, "hip_symcon_walk": 0, "rtc_symcon_launches": 0}
        key = "hip_symcon_" + mode if mode in ("block", "walk") else "rtc_symcon_launches"
        before[key] = 12
        after = {**before, key: 24, "rtc_symcon_fallbacks": 0, "rtc_symcon_nodes": {"rtc": 1, "pair": 2}.get(mode, 0)}
        item["memory"]["hip_engine_memory_report"] = after
        item["memory"]["hip_timed_symcon"] = suite._symcon_delta(mode, before, after, 6)

    def compare():
        return suite.compare_reports(hip_report, other, compare_hip_symcon=True)

    assert suite.compare_reports(hip_report, other)["status"] == "incomparable"
    assert compare()["status"] == "pass"
    assert compare()["comparisons"][0]["candidate_symcon"]["mode"] == candidate
    with pytest.raises(ValueError, match="one HIP policy"):
        suite.compare_reports(hip_report, other, compare_hip_symcon=True, compare_hip_sender=True)
    _set_sample_times(item, 1.031)
    assert compare()["status"] == "fail"
    for mapping, field, change in ((runtime, "hip_extension_sha256", "rebuilt"),
                                   (runtime["hip_switches"], "TM_SYMCON_JIT_PART", "128"),
                                   (runtime["hip_switches"], "TM_HIP_EXPERIMENTAL_GRAPH", "1"),
                                   (item["accuracy"], "repeat_bitwise_equal", False),
                                   (item["memory"]["hip_timed_symcon"], "calls", 5),
                                   (after, key, 12), (after, "hip_symcon_block", 1),
                                   (after, "rtc_symcon_fallbacks", 1), (after, "rtc_symcon_nodes", 4)):
        previous = mapping[field]
        mapping[field] = change
        assert compare()["status"] == "incomparable", field
        mapping[field] = previous


@pytest.mark.parametrize("mode", ["forward", "receiver", "both", "unsplit", "buffered", "locations", "reverse"])
def test_conv_comparison_verifies_each_launch_and_gradient_buffer(hip_report, mode):
    other = deepcopy(hip_report)
    control = "separate" if mode == "reverse" else "generic"
    for report, selected in ((hip_report, control), (other, mode)):
        item, = report["results"]
        item["accuracy"]["repeat_bitwise_equal"] = True
        runtime = item["provenance"]["runtime"]
        switches = suite._conv_switches(selected, item["case"]["precision"])
        runtime["hip_switches"] = {**switches, "TM_HIP_EXPERIMENTAL_GRAPH": "0", "TM_HIP_CONV_GHBUF_BYTES": "8192"}
        fwd = selected not in ("generic", "receiver")
        recv = selected not in ("generic", "forward")
        buffered = selected == "buffered"
        locations = selected == "locations"
        reverse = selected == "reverse"
        assert switches["TM_HIP_CONV_REVERSE"] == str(int(reverse))
        if selected in ("separate", "reverse"):
            assert switches["TM_HIP_CONV_TERMS"] == suite._conv_switches(selected, "fp32")["TM_HIP_CONV_TERMS"] == "32"
        assert switches["TM_HIP_CONV_LOC"] == str(int(locations))
        parts = 2 if selected == "unsplit" else 4
        after = dict(hip_conv_ops=2, hip_conv_fwd_parts=parts if fwd else 0,
                     hip_conv_recv_parts=parts if recv else 0, hip_conv_buffer_parts=2 if buffered else 0,
                     rtc_conv_fwd_fallbacks=0, rtc_conv_recv_fallbacks=0, rtc_conv_buffer_fallbacks=0,
                     hip_conv_reverse_parts=2 if reverse else 0, rtc_conv_reverse_fallbacks=0,
                     hip_reverse_ops=1 if reverse else 0, hip_reverse_host_bytes=128 if reverse else 0,
                     conv_gh_edge=4096 if buffered else 0, n_edges=16,
                     conv_spline_loc=320 if locations else 0, hip_loc_budget=1024 if locations else -1)
        deltas = dict(hip_conv_fwd_generic=0 if fwd else 12, hip_conv_recv_generic=0 if recv else 12,
                      rtc_conv_fwd_launches=6 * after["hip_conv_fwd_parts"],
                      rtc_conv_recv_launches=12 if buffered or reverse else 6 * after["hip_conv_recv_parts"],
                      rtc_conv_reverse_launches=6 * after["hip_conv_reverse_parts"],
                      hip_reverse_checks=6 if reverse else 0, hip_reverse_passes=6 if reverse else 0,
                      hip_reverse_sorts=0, hip_reverse_rejected=0,
                      rtc_conv_buffer_launches=6 * after["hip_conv_buffer_parts"],
                      hip_gh_gathers=6 if buffered else 0, hip_gh_refusals=0, hip_loc_refusals=0,
                      hip_loc_fills=6 if locations else 0, hip_loc_hits=18 if locations else 0)
        before = {key: 10 for key in deltas}
        after.update({key: before[key] + count for key, count in deltas.items()})
        item["memory"]["hip_engine_memory_report"] = after
        item["memory"]["hip_timed_conv"] = suite._conv_delta(selected, before, after, 6, "fp64")

    def compare():
        return suite.compare_reports(hip_report, other, compare_hip_conv=True)

    assert suite.compare_reports(hip_report, other)["status"] == "incomparable"
    assert compare()["status"] == "pass"
    assert compare()["comparisons"][0]["candidate_conv"]["mode"] == mode
    assert suite._conv_switches("both", "fp32")["TM_HIP_CONV_TERMS"] == "128"
    assert suite._conv_switches("both", "fp64")["TM_HIP_CONV_TERMS"] == "56"
    with pytest.raises(ValueError, match="unknown HIP convolution schedule"):
        suite._conv_switches("both", "fp16")
    baseline = hip_report["results"][0]["provenance"]["runtime"]
    binary = runtime.pop("hip_extension_sha256")
    del baseline["hip_extension_sha256"]
    assert compare()["status"] == "incomparable"
    runtime["hip_extension_sha256"] = baseline["hip_extension_sha256"] = binary
    with pytest.raises(ValueError, match="one HIP policy"):
        suite.compare_reports(hip_report, other, compare_hip_conv=True, compare_hip_symcon=True)
    _set_sample_times(item, 1.031)
    assert compare()["status"] == "fail"
    for mapping, field, change in ((runtime, "hip_extension_sha256", "other"),
                                   (runtime["hip_switches"], "TM_HIP_CONV_GHBUF_BYTES", "4096"),
                                   (runtime["hip_switches"], "TM_HIP_CONV_OUTPUTS", "8"),
                                   (item["accuracy"], "repeat_bitwise_equal", False),
                                   (item["memory"]["hip_timed_conv"], "calls", 1),
                                   (after, "hip_conv_ops", 0), (after, "hip_conv_recv_generic", 11),
                                   (after, "rtc_conv_fwd_launches", 9), (after, "rtc_conv_recv_fallbacks", 1),
                                   (after, "hip_gh_refusals", 11), (after, "hip_gh_gathers", 11),
                                   (after, "hip_loc_refusals", 11), (after, "hip_loc_fills", 15),
                                   (after, "hip_loc_hits", 27), (after, "conv_spline_loc", 40),
                                   (after, "hip_reverse_sorts", 11), (after, "hip_reverse_checks", 15),
                                   (after, "hip_reverse_rejected", 11), (after, "hip_reverse_passes", 15),
                                   (after, "hip_reverse_host_bytes", 10), (after, "hip_reverse_ops", 3),
                                   (after, "rtc_conv_reverse_fallbacks", 1), (after, "rtc_conv_reverse_launches", 23),
                                   (after, "hip_loc_budget", 1), (after, "conv_gh_edge", 0 if buffered else 12)):
        previous = mapping[field]
        mapping[field] = change
        assert compare()["status"] == "incomparable", field
        mapping[field] = previous

    for field in ("rtc_conv_fwd_launches", "hip_conv_recv_generic", "rtc_conv_recv_launches"):
        if deltas[field]:
            with pytest.raises(ValueError, match="convolution count"):
                suite._conv_delta(mode, before, {**after, field: before[field]}, 6, "fp64")
    if locations:
        for field, value in (("n_edges", 17), ("conv_spline_loc", 0), ("hip_loc_budget", None)):
            with pytest.raises(ValueError, match="spline locations"):
                suite._conv_delta(mode, before, {**after, field: value}, 6, "fp64")
        for_fp32 = suite._conv_delta(mode, before, {**after, "conv_spline_loc": 192}, 6, "fp32")
        assert for_fp32["location_bytes"] == 192
    if reverse:
        assert suite.compare_reports(other, hip_report, compare_hip_conv=True)["status"] == "incomparable"
        for field, value in (("scope", "resident"), ("radial", "exact"), ("cache", False)):
            assert not suite._valid_hip_conv({**item, "case": {**item["case"], field: value}})
        for field, value in (("hip_reverse_host_bytes", 0), ("hip_reverse_host_bytes", (8 << 20) + 1),
                             ("hip_reverse_ops", None), ("hip_reverse_ops", 0)):
            with pytest.raises(ValueError, match="reverse edge"):
                suite._conv_delta(mode, before, {**after, field: value}, 6, "fp64")
        # Recomputing a missing part with the regular receiver is still a fallback.
        with pytest.raises(ValueError, match="convolution count"):
            suite._conv_delta(mode, before, {**after, "rtc_conv_reverse_launches": 21,
                                             "rtc_conv_recv_launches": 23}, 6, "fp64")
    if mode == "unsplit":
        with pytest.raises(ValueError, match="parts"):
            suite._conv_delta(mode, before, {**after, "hip_conv_recv_parts": 3}, 6, "fp64")


def test_linear_comparison_checks_dispatch_and_controls(hip_report):
    candidate = deepcopy(hip_report)
    for report, rows in ((hip_report, 0), (candidate, 64)):
        item, = report["results"]
        item["accuracy"]["repeat_bitwise_equal"] = True
        runtime = item["provenance"]["runtime"]
        runtime["hip_switches"] = {"TM_HIP_EXPERIMENTAL_GRAPH": "0", "TM_HIP_LINEAR_ROWS": str(rows),
                                   "TM_BENCH_HIP_LINEAR": "1", "TM_HIP_SENDER": "block"}
        before = dict(hip_linear_forward=1, hip_linear_backward=2, hip_linear_products=4, hip_linear_fallbacks=1)
        after = {**before, "hip_linear_requested": rows, "hip_linear_rows": rows}
        if rows:
            after.update(hip_linear_forward=13, hip_linear_backward=8, hip_linear_products=40, hip_linear_fallbacks=7)
        item["memory"]["hip_engine_memory_report"] = after
        item["memory"]["hip_timed_linear"] = suite._linear_delta(rows, before, after, 6, True)

    def compare():
        return suite.compare_reports(hip_report, candidate, compare_hip_linear=True)

    assert suite.compare_reports(hip_report, candidate)["status"] == "incomparable"
    assert compare()["status"] == "pass"
    assert compare()["comparisons"][0]["candidate_linear"]["counts"]["hip_linear_products"] == 36
    assert suite.compare_reports(candidate, hip_report, compare_hip_linear=True)["status"] == "incomparable"
    with pytest.raises(ValueError, match="one HIP policy"):
        suite.compare_reports(hip_report, candidate, compare_hip_linear=True, compare_hip_replay=True)
    _set_sample_times(item, 1.031)
    assert compare()["status"] == "fail"
    for mapping, field, change in ((runtime, "hip_extension_sha256", "rebuilt"),
                                   (runtime["hip_switches"], "TM_HIP_SENDER", "wave"),
                                   (runtime["hip_switches"], "TM_HIP_EXPERIMENTAL_GRAPH", "1"),
                                   (item["accuracy"], "repeat_bitwise_equal", False),
                                   (item["memory"]["hip_timed_linear"], "calls", 5),
                                   (after, "hip_linear_forward", 6), (after, "hip_linear_products", 19),
                                   (after, "hip_linear_backward", 7), (after, "hip_linear_fallbacks", 0),
                                   (after, "hip_linear_requested", 0), (after, "hip_linear_rows", 0)):
        original = mapping[field]
        mapping[field] = change
        assert compare()["status"] == "incomparable", field
        mapping[field] = original
    forward = {**after, "hip_linear_backward": 2}
    assert suite._linear_delta(64, before, forward, 6, False)["counts"]["hip_linear_backward"] == 0
    with pytest.raises(ValueError, match="dispatch"):
        suite._linear_delta(0, before, {**after, "hip_linear_requested": 0, "hip_linear_rows": 0}, 6, True)


@pytest.mark.parametrize("replay", [None, "staged"])
def test_reduction_comparison_verifies_launches_and_replay(hip_report, replay):
    from bench import hip_reductions as hr

    candidate = deepcopy(hip_report)
    for report, mode in ((hip_report, "fold-off"), (candidate, "fold-on")):
        item, = report["results"]
        item["case"]["scope"] = "resident"
        item["case_id"] = suite.case_id(item["case"])
        report["expected_case_ids"] = [item["case_id"]]
        item.update(atoms=8, systems=1)
        item["accuracy"]["repeat_bitwise_equal"] = True
        runtime = item["provenance"]["runtime"]
        env = runtime["hip_switches"] = hr.switches(mode, replay)
        memory = item["memory"]
        launches = {"zero_multi": 1, "seed": int(mode == "fold-off"), "sys_energy": int(mode == "fold-off")}
        before = {"hip_reduction/" + k: 0 for k in launches}
        after = {**before, "tile_rows_active": 0}
        if replay:
            env["TM_BENCH_HIP_REPLAY"] = replay
            memory["hip_timed_replay"] = dict(replays=6, direct_replays=0, staging_bytes=1024, staging_bytes_avoided=0)
            for k, v in launches.items():
                before["hip_graph_reduction/" + k] = after["hip_graph_reduction/" + k] = v
        else:
            after.update({"hip_reduction/" + k: 6 * v for k, v in launches.items()})
        memory["hip_engine_memory_report"] = after
        memory["hip_timed_reductions"] = hr.timed(mode, before, after, 6, replay, 8, 1)

    def compare():
        return suite.compare_reports(hip_report, candidate, compare_hip_reductions=True)

    assert suite.compare_reports(hip_report, candidate)["status"] == "incomparable"
    assert compare()["status"] == "pass"
    assert compare()["comparisons"][0]["candidate_reductions"]["kernels_per_call"] == {"zero_multi": 1}
    assert suite.compare_reports(hip_report, hip_report, compare_hip_reductions=True)["status"] == "incomparable"
    with pytest.raises(ValueError, match="one HIP policy"):
        suite.compare_reports(hip_report, candidate, compare_hip_reductions=True, compare_hip_linear=True)
    _set_sample_times(item, 1.031)
    assert compare()["status"] == "fail"
    for mapping, key, bad in ((runtime, "hip_extension_sha256", "changed"), (env, "TM_TAIL_FOLD", "0"),
                              (item["accuracy"], "repeat_bitwise_equal", False),
                              (memory["hip_timed_reductions"], "calls", 7), (after, "hip_reduction/seed", 6)):
        orig = mapping[key]
        mapping[key] = bad
        assert compare()["status"] == "incomparable"
        mapping[key] = orig
    if replay:
        memory["hip_timed_replay"]["replays"] -= 1
        assert compare()["status"] == "incomparable"

@pytest.fixture
def cuda_spline_reports(successful_report, monkeypatch):
    from types import SimpleNamespace
    from bench import cuda_spline_policy as policy

    for switch in policy.SWITCHES:
        monkeypatch.delenv(switch, raising=False)
    model = SimpleNamespace(spline_mem_budget=4 << 30, notices=[])
    props = SimpleNamespace(uuid=bytes(range(16)))
    report = successful_report
    row = report["results"][0]
    case = suite.load_config(suite.ROOT / "bench/configs/cuda_spline_policy.json")["cases"][-1]
    case["model"] = {"kind": "program", "path": "mpa.tmace"}
    row.update(case=case, case_id=suite.case_id(case), atoms=1536, systems=1)
    _set_sample_times(row, 1.)
    row["provenance"]["model_source"] = {"file_sha256": "same-model"}
    report["expected_case_ids"] = [row["case_id"]]
    row["accuracy"].update(repeat_bitwise_equal=True, absolute_tolerances=suite._accuracy_limits(case),
                           max_absolute_error={"energy_per_atom": 0., "forces": 1e-8, "stress": 1e-10})
    row["timing"]["first_call_seconds"] = .25
    runtime = row["provenance"]["runtime"]
    runtime.update(gpu={"total_memory_bytes": 80 << 30}, cuda_build=True)
    model.engine = SimpleNamespace(memory_report=lambda: {"radial 4 exact": 0, "spline_tables": 0, "arena": 1})
    row["memory"] = {"cuda_radial": policy.tables(model), "process_peak_rss_before_validation_bytes": 100,
                     "cuda_device_used_after_timing_bytes": 200}
    monkeypatch.setenv("TM_CUDA_QUINTIC", "0")
    runtime["cuda_spline"] = policy.provenance(model, props)
    candidate = deepcopy(report)
    right = candidate["results"][0]
    monkeypatch.delenv("TM_CUDA_QUINTIC")
    right["provenance"]["runtime"]["cuda_spline"] = policy.provenance(model, props)
    model.engine = SimpleNamespace(memory_report=lambda: {"radial 4 quintic": 800, "spline_tables": 800})
    right["memory"]["cuda_radial"] = policy.tables(model)
    return report, candidate


def test_compare_cuda_quintic_requires_explicit_mode_and_keeps_evidence(cuda_spline_reports):
    left, right = cuda_spline_reports
    original = deepcopy(cuda_spline_reports)
    assert suite.compare_reports(left, right)["status"] == "incomparable"
    result = suite.compare_reports(left, right, compare_cuda_quintic=True)
    assert result["status"] == "pass"
    row, = result["comparisons"]
    assert row["baseline_radial"]["operators"] == {"radial 4 exact": 0}
    assert row["candidate_radial"]["operators"] == {"radial 4 quintic": 800}
    assert row["candidate_first_seconds"] == .25 and row["baseline_peak_rss_bytes"] == 100
    assert row["candidate_device_used_bytes"] == 200
    assert original == cuda_spline_reports
    assert suite.compare_reports(right, left, compare_cuda_quintic=True)["status"] == "incomparable"
    with pytest.raises(ValueError, match="one HIP policy"):
        suite.compare_reports(left, right, compare_hip_builder=True, compare_cuda_quintic=True)
    _set_sample_times(right["results"][0], 1.04)
    assert suite.compare_reports(left, right, compare_cuda_quintic=True)["status"] == "fail"


@pytest.mark.parametrize("path,value", [
    ("provenance.runtime.extension_sha256", "another"),
    ("provenance.runtime.cuda_spline.gpu_uuid", "00112233-4455-6677-8899-aabbccddeeff"),
    ("provenance.runtime.cuda_spline.gpu_uuid", None),
    ("provenance.runtime.cuda_spline.switches.TM_TABLE_DEVICE", "0"),
    ("provenance.runtime.cuda_spline.switches.TM_CUDA_QUINTIC", "1"),
    ("provenance.runtime.cuda_spline.budget", 3 << 30),
    ("memory.cuda_radial", {}),
    ("memory.cuda_radial.operators", {"radial 4 cubic": 300}),
    ("memory.cuda_radial.operators", {"radial 4 exact": 800}),
    ("memory.cuda_radial.operators", {"radial 4 missing": 800}),
    ("memory.cuda_radial.operators", {"radial 4 quintic": 800, "radial 7 exact": 0}),
    ("memory.cuda_radial", {"operators": {"radial 4 cubic": 0}, "total_bytes": 0}),
    ("memory.cuda_radial", {"operators": {"radial 4 quintic": 5 << 30}, "total_bytes": 5 << 30}),
    ("memory.process_peak_rss_before_validation_bytes", None),
    ("memory.cuda_device_used_after_timing_bytes", 0),
    ("accuracy.repeat_bitwise_equal", False),
    ("accuracy.max_absolute_error.forces", 1.),
    ("accuracy.max_absolute_error.stress", None),
    ("accuracy.absolute_tolerances.energy_per_atom", 1.),
    ("timing.first_call_seconds", math.inf),
])
def test_cuda_quintic_gate_rejects_missing_or_unmatched_evidence(cuda_spline_reports, path, value):
    left, right = cuda_spline_reports
    keys = path.split(".")
    target = right["results"][0]
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    assert suite.compare_reports(left, right, compare_cuda_quintic=True)["status"] == "incomparable"


@pytest.mark.parametrize("override", ["0", "1"])
def test_cuda_quintic_gate_requires_automatic_bspline_policy(cuda_spline_reports, override):
    """The quintic flag masks this switch for the baseline, but the candidate reads it."""
    for report in cuda_spline_reports:
        row = report["results"][0]
        row["provenance"]["runtime"]["cuda_spline"]["switches"]["TM_BSPLINE"] = override
    result = suite.compare_reports(*cuda_spline_reports, compare_cuda_quintic=True)
    assert result["status"] == "incomparable"


def test_cuda_quintic_gate_accepts_automatic_bspline(cuda_spline_reports):
    left, right = cuda_spline_reports
    radial = right["results"][0]["memory"]["cuda_radial"]
    radial.update(operators={"radial 4 bspline": 256}, total_bytes=256)
    result = suite.compare_reports(left, right, compare_cuda_quintic=True)
    assert result["status"] == "pass"
    assert result["comparisons"][0]["candidate_radial"] == radial


@pytest.mark.parametrize("kind,size", [("cubic", 240), ("exact", 0)])
def test_cuda_quintic_cli_preserves_unchanged_controls(cuda_spline_reports, kind, size, tmp_path):
    paths = []
    for i, report in enumerate(cuda_spline_reports):
        radial = report["results"][0]["memory"]["cuda_radial"]
        radial.update(operators={f"radial 4 {kind}": size}, total_bytes=size)
        path = tmp_path / f"arm-{i}.json"
        path.write_text(json.dumps(report))
        paths.append(str(path))
    result = tmp_path / "comparison.json"
    assert suite.main(["compare", *paths, "--compare-cuda-quintic", "--output", str(result)]) == 0
    row, = json.loads(result.read_text())["comparisons"]
    assert row["candidate_radial"]["operators"] == {f"radial 4 {kind}": size}
