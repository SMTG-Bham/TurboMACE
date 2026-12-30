"""Verify CUDA spline selection with default and forced policies (#970)."""

import math
import os
import re
from uuid import UUID

SWITCHES = ("TM_BSPLINE", "TM_CUDA_QUINTIC", "TM_CUDA_QUINTIC_PAIRS", "TM_CUDA_QUINTIC_WIDE",
            "TM_CUDA_GRID_PRUNE", "TM_PAIR_GRID", "TM_GRID_STEPS", "TM_TABLE_DEVICE", "TM_TABLE_INCR", "TM_TABLE_CACHE",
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


def _table_matches(active, total, budget, automatic, override=None):
    """Check the prepared radial at the default or explicitly requested budget."""
    ((label, size),) = active["operators"].items()
    prefix, output, kind = label.split()
    return (prefix == "radial" and output.isdecimal() and type(size) is int
            and type(active["total_bytes"]) is int and active["total_bytes"] == size
            and kind in {"cubic", "bspline", "quintic", "exact"} and (automatic or kind in {"cubic", "exact"})
            and type(total) is int and total > 0 and type(budget) is int
            and budget == (min(4 << 30, max(512 << 20, total // 16)) if override is None else override)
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
            # TM_CUDA_QUINTIC masks TM_BSPLINE only in the cubic control.
            # Even matching overrides would force or disable it in the candidate.
            if switches.get("TM_BSPLINE") is not None:
                return "unset TM_BSPLINE to compare cubic-only and automatic CUDA tables"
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


def selection_reference(model, atoms, result, device_bytes):
    """Check the actual table path after both timing and memory sampling have ended."""
    import numpy as np
    from bench import suite
    from turbomace import _isa, load

    if model.device != "cuda:0":
        raise ValueError("the spline study samples logical CUDA device zero")
    active = tables(model)
    (label,) = active["operators"]
    radial = label.split()[-1]
    case = {"outputs": "efs", "precision": model.precision, "radial": radial}
    # The study passes a single Atoms. Restore the batch axes for the suite's comparison.
    actual = {"energy": np.atleast_1d(result["energy"]), "forces": np.asarray(result["forces"]),
              "stress": np.asarray(result["stress"])[None]}
    control = load(model.program, device="cpu", precision="fp64", radial="exact", num_threads=1)
    expected = control.compute([atoms], forces=True, stress=True)
    accuracy = suite._accuracy(actual, expected, [atoms], case, "TurboMACE CPU fp64 exact")
    return dict(accuracy=accuracy, cuda_radial=active, budget=model.spline_mem_budget,
                device_bytes=device_bytes, precision=model.precision,
                fixture_sha256=suite._array_hash(dict(positions=atoms.positions, numbers=atoms.numbers,
                                                     cell=atoms.cell.array, pbc=atoms.pbc)),
                cpu_outputs_sha256=suite._array_hash(expected), cpu_extension_sha256=suite._file_hash(_isa.cpu.__file__))


def check(row, spec, uuid, checks):
    """Verify one profiling row against its CPU control, requested arm and previous repeats."""
    from bench import cuda_spline_growth as growth, suite

    if "error" in row:
        return
    growth.check_observations(row, spec, uuid, checks)
    if "error" in row:
        return
    try:
        arm = spec["selection_arm"]
        total, budget = row["device_bytes"], row["budget"]
        active = row["cuda_radial"]
        if (not _table_matches(active, total, budget, True, spec.get("budget"))
                or row["precision"] != spec["precision"]):
            raise ValueError("wrong device capacity, spline budget, active table or precision")
        ((label, size),) = active["operators"].items()
        mode = label.split()[-1]
        if (arm != "auto" and arm != mode) or row["tables"] != [{"radial": mode, "bytes": size}]:
            raise ValueError("requested path, profile or active coefficient bytes disagree")
        case = dict(precision=spec["precision"], radial=mode)
        accuracy = row["accuracy"]
        if (accuracy["passed"] is not True or accuracy["oracle"] != "TurboMACE CPU fp64 exact"
                or not _accurate(case, accuracy, suite._accuracy_limits(case))):
            raise ValueError("missing or inaccurate energy, forces or stress")
        fixture = (spec["atoms"], tuple(spec["numbers"]))
        control = (row["fixture_sha256"], row["cpu_outputs_sha256"], row["cpu_extension_sha256"])
        if (not all(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) for value in control)
                or checks.setdefault("cpu", control[2]) != control[2]
                or checks.setdefault("device_bytes", total) != total
                or checks.setdefault(fixture, control) != control):
            raise ValueError("changed CPU reference, structure or device capacity")
        signature = (label, size, row["outputs"])
        if checks.setdefault((fixture, spec["precision"], arm), signature) != signature:
            raise ValueError("table or outputs changed between repeated workers")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        row["error"] = f"invalid CUDA selection evidence ({exc})"
