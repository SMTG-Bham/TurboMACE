"""Compare CUDA host spline uploads and check the unchanged fp64 path (#972)."""

import math
import re
import statistics

if __package__:
    from . import cuda_spline_growth as growth
else:
    import cuda_spline_growth as growth


def _key(spec):
    return spec["precision"], tuple(spec["numbers"]), tuple(spec.get("prepare", ()))


def check(row, spec, uuid, checks):
    """Verify table contents separately, then require the same path and outputs in timed workers."""
    if "error" in row:
        return
    growth.check_observations(row, spec, uuid, checks)
    if "error" in row:
        return
    if not all(0 < (row.get(k) or 0) < math.inf for k in ("rss_after_first_mb", "rss_steady_mb")):
        row["error"] = "invalid retained host memory sample"
        return
    key, arm = _key(spec), spec["layout_arm"]
    tables = row.get("host_tables", [])
    if row.get("device_build") or len(tables) != (2 if spec.get("prepare") else 1):
        row["error"] = "expected one host table per preparation, check exact or device fallback"
        return
    fp32 = spec["precision"] == "fp32"
    direct = arm == "B" and fp32
    for t in tables:
        width = {"cubic": 4, "quintic": 6}.get(t["radial"], 0)
        size = t["rows"] * t["columns"] * width * (4 if fp32 else 8)
        if row["env"].get("TM_CUDA_QUINTIC") and width != 6:
            row["error"] = "forced quintic was unavailable"
            return
        if (not 0 < size == t["bytes"] <= t["capacity"] or t["direct"] != direct
                or (direct and t["capacity"] != size)):
            row["error"] = "unexpected host layout, table size or device allocation"
            return

    logical = [{"radial": t["radial"], "bytes": t["bytes"]} for t in tables]
    hashes = row.get("table_hashes", [])
    uploads, conversions = row.get("upload", []), row.get("conversion", [])
    actual = (tables, row["outputs"])
    if spec.get("verify"):
        kind = "direct fp32 upload" if direct else "device layout + upload"
        if (row["tables"] != logical or [u["kind"] for u in uploads] != [kind] * len(tables)
                or len(conversions) != (0 if direct else len(tables))):
            row["error"] = f"expected {kind} and a matching profile for every preparation"
            return
        if (len(hashes) != len(tables)
                or any(not re.fullmatch("[0-9a-f]{16}", h["hash"]) or h["rows"] != t["rows"]
                       or h["tables"] <= 0 or not 0 <= h["error"] < math.inf for h, t in zip(hashes, tables))):
            row["error"] = "missing or inconsistent logical coefficient hashes"
            return
        reference = (hashes, row["outputs"], logical)
        if checks.setdefault(key, reference) != reference:
            row["error"] = "layouts disagree on coefficients, stored errors, table bytes or deterministic outputs"
            return
        checks[key, arm] = actual
    elif hashes or uploads or conversions or row["tables"] or checks.get((key, arm)) != actual:
        row["error"] = "timed trial has profiling enabled or differs from verification"
        return
    row["tables"] = logical
    row.update(logical[-1])


def summarize(cases):
    """Keep extensions separate from fresh builds. Treat drift in the fp64 control as inconclusive."""
    groups = {}
    for row in cases:
        spec = row["spec"]
        groups.setdefault(_key(spec), {"A": [], "B": []})[spec["layout_arm"]].append(row)
    result = []
    metrics = ("load_s", "first_s", "median_ms", "atom_steps_per_s", "peak_rss_mb", "rss_after_first_mb",
               "rss_steady_mb", "peak_vram_total_mib", "retained_vram_steady_mib")
    for (precision, numbers, prepare), arms in groups.items():
        medians = {arm: {k: statistics.median(r[k] for r in rows) for k in metrics} for arm, rows in arms.items()}
        capacities = {arm: rows[0]["host_tables"][-1]["capacity"] for arm, rows in arms.items()}
        summary = {"precision": precision, "numbers": numbers, "prepare": prepare, **arms["A"][0]["tables"][-1],
                   "capacity_bytes": capacities, "medians": medians, "comparisons": {}}
        for metric in ("first_s", "median_ms"):
            times = growth.compare_times([r[metric] for r in arms["A"]], [r[metric] for r in arms["B"]])
            drift = abs(times["change_fraction"])
            if (precision == "fp64" and drift > growth.THRESHOLD
                    and not math.isclose(drift, growth.THRESHOLD, rel_tol=1e-12)):
                times["status"] = "inconclusive"
            summary["comparisons"][metric] = times
        result.append(summary)
    return result
