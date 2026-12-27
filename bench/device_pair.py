"""Describe matched HIP and CUDA measurements. No speed threshold applies across devices."""

from __future__ import annotations

import math
import re
import statistics

if __package__:
    from . import suite
else:
    import suite


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _accuracy(row):
    accuracy = row["accuracy"]
    errors, limits = accuracy["max_absolute_error"], accuracy["absolute_tolerances"]
    required = {"e": {"energy_per_atom"}, "ef": {"energy_per_atom", "forces"},
                "efs": {"energy_per_atom", "forces", "stress"}}[row["case"]["outputs"]]
    if (accuracy.get("passed") is not True or not accuracy.get("oracle")
            or type(accuracy.get("repeat_bitwise_equal")) is not bool or set(errors) != required
            or any(not _positive(limits[k]) or type(v) not in (float, int)
                   or not 0 <= v <= limits[k] for k, v in errors.items())):
        raise ValueError("missing or failed numerical oracle")
    return {key: accuracy[key] for key in ("oracle", "units", "absolute_tolerances")}


def _workload(row):
    # Local paths may differ. Check both the file digest and the loaded program digest.
    case = dict(row["case"])
    case.pop("device")
    if case["scope"] not in ("resident", "e2e", "ase", "torchsim"):
        raise ValueError("use resident, torchsim, e2e or ase for matching boundaries")
    provenance = row["provenance"]
    if case["scope"] == "torchsim":
        version = provenance["runtime"]["packages"].get("torch-sim-atomistic")
        if not version:
            raise ValueError("missing torch-sim version")
        case["torch_sim_version"] = version
    source = provenance["model_source"]
    if case["model"]["kind"] in ("checkpoint", "program"):
        if not re.fullmatch("[0-9a-f]{64}", source.get("file_sha256", "")):
            raise ValueError("missing model file hash")
        case["model"] = {"kind": case["model"]["kind"]}
    if any(not re.fullmatch("[0-9a-f]{64}", provenance[key]) for key in ("fixture_sha256", "program_sha256")):
        raise ValueError("invalid fixture or program hash")
    if any(type(row[key]) is not int or row[key] < 1 for key in ("atoms", "systems")):
        raise ValueError("missing atom or system count")
    return {"case": case, "atoms": row["atoms"], "systems": row["systems"],
            "edges_at_cutoff": row["edges_at_cutoff"], "model_source": source,
            "program_sha256": provenance["program_sha256"], "fixture_sha256": provenance["fixture_sha256"],
            "validation": _accuracy(row)}


def _measurement(row, backend):
    runtime = row["provenance"]["runtime"]
    if not runtime["gpu"].get("name"):
        raise ValueError("missing device name")
    if backend == "cuda":
        settings = runtime["build_provenance"]["settings"]
        if (not runtime["cuda_build"] or not runtime.get("torch_cuda") or not runtime.get("extension_sha256")
                or not runtime["gpu"].get("compute_capability")
                or not settings["compiler_versions"].get("CMAKE_CUDA_COMPILER")
                or not settings["cache"].get("CMAKE_CUDA_ARCHITECTURES")):
            raise ValueError("CUDA device, compiler or architecture missing")
    elif row["case"]["scope"] in ("resident", "torchsim") and not runtime.get("torch_hip"):
        raise ValueError("ROCm PyTorch version missing")
    memory = row["memory"]
    required = ["process_peak_rss_before_validation_bytes"]
    if row["case"]["scope"] in ("resident", "torchsim"):
        required.extend(["torch_peak_allocated_bytes", "torch_peak_reserved_bytes"])
    if any(type(memory.get(k)) is not int or memory[k] <= 0 for k in required):
        raise ValueError("missing host or Torch memory measurements")
    timing, case = row["timing"], row["case"]
    median, samples = timing["median_seconds"], timing["samples_seconds"]
    if (not all(_positive(timing[key]) for key in ("median_seconds", "first_call_seconds", "setup_seconds"))
            or len(samples) != case["samples"] or not all(map(_positive, samples))
            or not math.isclose(median, statistics.median(samples))
            or timing["iterations_per_sample"] != case["iterations"] or timing["warmup_calls"] != case["warmup"]
            or not math.isclose(timing["atoms_per_second"], row["atoms"] / median)):
        raise ValueError("invalid timings or throughput")
    return {"case_id": row["case_id"], "device": case["device"], "runtime": runtime,
            "timing": timing, "memory": memory, "accuracy": row["accuracy"],
            **({"hip_idle_samples": row["hip_idle_samples"]} if "hip_idle_samples" in row else {}),
            "environment_check": row.get("environment_check"), "controlled": suite._environment_controlled(row)}


def _index(report, backend):
    if report["schema_version"] != suite.SCHEMA_VERSION:
        raise ValueError("unsupported suite report schema")
    rows = report["results"]
    problem = suite._completion_problem(report, {r["case_id"] for r in rows})
    if problem:
        raise ValueError(problem)
    indexed = {}
    for row in rows:
        case = row["case"]
        if (row["status"] != "success" or row["case_id"] != suite.case_id(case)
                or not re.fullmatch(backend + r"(?::[0-9]+)?", case["device"])):
            raise ValueError(f"expected successful {backend} cases with matching IDs")
        problem = suite._provenance_problem(row)
        if problem:
            raise ValueError(problem)
        workload = _workload(row)
        key = suite._digest(workload)
        if key in indexed:
            raise ValueError("duplicate measurement of a matched workload")
        indexed[key] = (workload, _measurement(row, backend))
    return indexed


def pair(hip, cuda):
    """Return cold and warmed observations, or fail without emitting partial ratios."""
    try:
        for report in (hip, cuda):
            meta = report["metadata"]
            if (meta.get("dirty") is not False or meta.get("status") != ""
                    or not re.fullmatch("[0-9a-f]{40,64}", meta.get("commit", ""))
                    or not re.fullmatch("[0-9a-f]{64}", meta.get("runner_sha256", ""))):
                raise ValueError("require clean checkouts with recorded Git and runner hashes")
        if any(hip["metadata"][k] != cuda["metadata"][k] for k in ("commit", "runner_sha256")):
            raise ValueError("source revision or runner changed")
        left, right = _index(hip, "hip"), _index(cuda, "cuda")
        if left.keys() != right.keys():
            raise ValueError("mismatched workloads, programs, structures or validation settings")
        rows = []
        for key, (workload, amd) in left.items():
            nvidia = right[key][1]
            rows.append({"workload": workload, "hip": amd, "cuda": nvidia,
                         "hip_over_cuda_median_time": amd["timing"]["median_seconds"] / nvidia["timing"]["median_seconds"],
                         "hip_over_cuda_first_call": amd["timing"]["first_call_seconds"] / nvidia["timing"]["first_call_seconds"]})
        return {"schema_version": 1, "kind": "cross-device observations", "commit": hip["metadata"]["commit"],
                "runner_sha256": hip["metadata"]["runner_sha256"],
                "hip_report_sha256": suite._digest(hip), "cuda_report_sha256": suite._digest(cuda),
                "controlled": all(r[k]["controlled"] for r in rows for k in ("hip", "cuda")), "pairs": rows}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"malformed device report ({exc})") from exc
