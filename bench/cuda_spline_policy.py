"""Verify the CUDA cubic-only and automatic policies at the same budget (#970)."""

import math
import os
from uuid import UUID

SWITCHES = ("TM_CUDA_QUINTIC", "TM_CUDA_QUINTIC_PAIRS", "TM_CUDA_QUINTIC_WIDE", "TM_CUDA_GRID_PRUNE",
            "TM_PAIR_GRID", "TM_GRID_STEPS", "TM_TABLE_DEVICE", "TM_TABLE_INCR", "TM_TABLE_CACHE",
            "TM_TABLE_DIRECT", "TM_TABLE_PAR", "TM_TABLE_HASH", "TM_TABLE_TRACE", "TM_CONV_ATOMIC",
            "TM_DETERMINISTIC", "TM_AUTO_CKPT", "TM_CUDA_ALLOCATOR")


def provenance(model, properties):
    """Identify the actual device and the parameters controlling radial preparation."""
    uid = getattr(properties, "uuid", None)
    if isinstance(uid, bytes):
        uid = UUID(bytes=uid)
    return {"gpu_uuid": str(uid).removeprefix("GPU-") if uid is not None else None,
            "budget": model.spline_mem_budget, "switches": {k: os.environ.get(k) for k in SWITCHES}}


def tables(model):
    report = model.engine.memory_report()
    return {"operators": {k: v for k, v in report.items() if k.startswith("radial ")},
            "total_bytes": report.get("spline_tables"), "notices": list(model.notices)}


def _table_matches(active, total, budget, automatic):
    """One prepared radial. Both policies may fall back to the exact MLP."""
    ((label, size),) = active["operators"].items()
    prefix, output, kind = label.split()
    return (prefix == "radial" and output.isdecimal() and type(size) is int
            and type(active["total_bytes"]) is int and active["total_bytes"] == size
            and kind in {"cubic", "quintic", "exact"} and (automatic or kind != "quintic")
            and type(total) is int and total > 0 and type(budget) is int
            and budget == min(4 << 30, max(512 << 20, total // 16))
            and 0 <= size <= budget and (kind == "exact") == (size == 0))


def _workload(case, row):
    spec = case["structure"]
    return (case["device"].startswith("cuda") and case["radial"] == "spline"
            and case["precision"] in ("fp32", "fp64") and case["spline_tol"] == 1e-7
            and spec["kind"] == "spline_alloy" and spec["elements"] in (2, 8, 12, 30)
            and spec["seed"] == 0 and spec["repeat"] == 1
            and case["model"]["kind"] in ("program", "checkpoint")
            and row["provenance"]["model_source"].get("file_sha256")
            and case["scope"] == "e2e" and case["outputs"] == "efs"
            and row["atoms"] == 1536 and row["systems"] == 1)


def _accurate(case, accuracy, limits):
    errors = accuracy["max_absolute_error"]
    return (not case.get("tolerances") and accuracy["absolute_tolerances"] == limits
            and accuracy["repeat_bitwise_equal"] is True and case.get("validate", "oracle") == "oracle"
            and all(type(errors[k]) in (float, int) and math.isfinite(errors[k]) and 0 <= errors[k] <= limits[k]
                    for k in ("energy_per_atom", "forces", "stress")))


def problem(before, after, accuracy_limits):
    """Explain why a cubic-only versus automatic comparison is incomplete."""
    for row, automatic in ((before, False), (after, True)):
        try:
            case = row["case"]
            if not _workload(case, row):
                return "expected the 1536-atom CUDA spline alloy with energies, forces and stress"
            if not _accurate(case, row["accuracy"], accuracy_limits(case)):
                return "missing CUDA oracle errors at the original limits or failed bitwise repeat"
            runtime = row["provenance"]["runtime"]
            policy = runtime["cuda_spline"]
            if (UUID(policy["gpu_uuid"]).int == 0 or runtime["cuda_build"] is not True
                    or not isinstance(runtime["extension_sha256"], str) or not runtime["extension_sha256"]):
                return "missing CUDA device or extension identity"
            switches = policy["switches"]
            if (set(switches) != set(SWITCHES) or switches["TM_CUDA_QUINTIC"] != (None if automatic else "0")
                    or switches["TM_TABLE_HASH"] is not None or switches["TM_TABLE_TRACE"] is not None):
                return "expected cubic-only then automatic CUDA tables without tracing or hashing"
            memory = row["memory"]
            if not _table_matches(memory["cuda_radial"], runtime["gpu"]["total_memory_bytes"],
                                  policy["budget"], automatic):
                return "invalid CUDA interpolation mode, coefficient bytes or default budget"
            first = row["timing"]["first_call_seconds"]
            if type(first) not in (float, int) or not math.isfinite(first) or first <= 0:
                return "missing first-call latency"
            if any(type(memory[k]) is not int or memory[k] <= 0 for k in
                   ("process_peak_rss_before_validation_bytes", "cuda_device_used_after_timing_bytes")):
                return "missing host or device memory measurement"
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            return f"incomplete CUDA spline evidence ({exc})"
    return None
