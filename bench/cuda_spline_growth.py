"""Validation and paired timing of CUDA device table growth (#971)."""

import math
import re
import statistics

ARMS = ("incremental", "rebuild", "fresh")
THRESHOLD = 0.03


def plan(triples, repeats, *, bspline=False):
    """Profile and check all three preparations, then alternate which growth path runs first."""
    rows = iter(triples)
    for first in rows:
        group = (first, next(rows), next(rows))
        for rep in range(-1, repeats):
            verify = rep < 0
            for index in ((1, 0, 2) if not verify and rep % 2 else (0, 1, 2)):
                label, spec, env = group[index]
                run = dict(spec, growth_arm=ARMS[index])
                if verify:
                    run.update(verify=True, warmup=0, calls=1)
                flags = dict(TM_TABLE_DEVICE=1, TM_TABLE_CACHE=0, TM_TABLE_TRACE=1,
                             TM_TABLE_HASH=int(verify), TM_PROFILE=int(verify),
                             TM_DETERMINISTIC=1, TM_CONV_ATOMIC=0, **env)
                if bspline:
                    flags["TM_BSPLINE"] = 1
                    run["required_radial"] = "bspline"
                yield label, run, flags


def output_shapes(atoms):
    # ascontiguousarray promotes the scalar energy to a one-element array.
    return {"energy": [1], "forces": [atoms, 3], "stress": [3, 3]}


def valid_outputs(outputs, atoms):
    """A fingerprint for every complete floating-point result of one structure."""
    if not isinstance(outputs, dict):
        return False
    for name, shape in output_shapes(atoms).items():
        item = outputs.get(name)
        if (not isinstance(item, list) or len(item) != 3 or item[0] not in ("<f4", "<f8", ">f4", ">f8")
                or item[1] != shape or not isinstance(item[2], str) or not re.fullmatch("[0-9a-f]{64}", item[2])):
            return False
    return True


def check_observations(row, spec, uuid, checks):
    """Require comparable child processes, complete fingerprints and valid measurements."""
    source = row.get("source", {})
    if (not uuid or not isinstance(source, dict) or source.get("gpu_uuid") != uuid
            or not all(isinstance(source.get(k), str) and re.fullmatch("[0-9a-f]{64}", source[k])
                       for k in ("model_sha256", "extension_sha256"))):
        row["error"] = "missing model or extension identity, or child GPU differs from sampler"
    elif checks.setdefault("source", source) != source:
        row["error"] = "binary, model or runtime changed"
    elif row.get("atoms") != spec["atoms"] or not valid_outputs(row.get("outputs"), spec["atoms"]):
        row["error"] = "missing or incomplete output fingerprints"
    elif not all(type(row.get(k)) in (float, int) and math.isfinite(row[k]) and row[k] > 0
                 for k in ("load_s", "first_s", "median_ms", "atom_steps_per_s", "peak_rss_mb",
                           "peak_vram_total_mib", "retained_vram_steady_mib")):
        row["error"] = "invalid time, throughput or memory sample"


def check(row, spec, uuid, checks):
    """Reject silent fallbacks, changed devices, differing results and timed runs on another path."""
    if "error" in row:
        return
    key = (spec["precision"], tuple(spec["numbers"]))
    arm = spec["growth_arm"]
    tables = row.get("device_tables", [])
    verifying = spec.get("verify")
    check_observations(row, spec, uuid, checks)
    if "error" in row:
        return
    if len(tables) != (2 if spec.get("prepare") else 1) or row.get("upload") or row.get("host_tables"):
        row["error"] = "expected one device table per preparation, check exact or host fallback"
        return
    for i, t in enumerate(tables):
        if spec.get("required_radial") and t["radial"] != spec["required_radial"]:
            row["error"] = f"expected {spec['required_radial']} at preparation {i + 1}, got {t['radial']}"
            return
        if (t["radial"] not in ("cubic", "bspline", "quintic") or min(t["rows"], t["bytes"], t["pairs"]) <= 0
                or not 0 <= t["reused"] <= t["pairs"] or not 0 <= t["error"] < math.inf
                or (t["reused"] and (i == 0 or arm != "incremental"))):
            row["error"] = "invalid device table or reuse counters"
            return
    final = tables[-1]
    row.update(radial=final["radial"], bytes=final["bytes"], pairs=final["pairs"],
               reused=final["reused"], built=final["pairs"] - final["reused"])
    hashes = row.get("table_hashes", [])
    actual = (tables, row["outputs"])
    if verifying:
        if (len(hashes) != len(tables) or len(row.get("tables", [])) != len(tables)
                or len(row.get("search_ms", [])) < len(tables)
                or any(not re.fullmatch("[0-9a-f]{64}", h["hash"])
                       or (t["radial"] == "bspline" and t["bytes"] != b["bytes"])
                       or (h["rows"], h["tables"], h["error"], b["radial"])
                       != (t["rows"], t["pairs"], t["error"], t["radial"])
                       for h, t, b in zip(hashes, tables, row["tables"]))):
            row["error"] = "missing or inconsistent device table hashes and profile"
            return
        # The last table can have different copy counts even when all of its bytes agree.
        reference = (hashes[-1], dict(final, reused=0), row["tables"][-1], row["outputs"])
        if checks.setdefault((key, "final"), reference) != reference:
            row["error"] = "final coefficients, grid, stored error or deterministic outputs differ"
        if spec.get("prepare"):
            start = (hashes[0], tables[0], row["tables"][0])
            if checks.setdefault((key, "start"), start) != start:
                row["error"] = "preparations disagree before growth"
        checks[key, arm] = actual
    elif hashes or row.get("tables") or checks.get((key, arm)) != actual:
        row["error"] = "timed trial has profiling enabled or differs from verification"


def compare_times(baseline, candidate):
    """Compare independent processes. A slowdown with overlapping ranges needs another run."""
    change = statistics.median(candidate) / statistics.median(baseline) - 1
    status = "pass"
    if change > THRESHOLD and not math.isclose(change, THRESHOLD, rel_tol=1e-12):
        status = "regression" if min(candidate) > max(baseline) else "inconclusive"
    return {"change_fraction": change, "status": status,
            "noisy": any(max(v) - min(v) > THRESHOLD * statistics.median(v) for v in (baseline, candidate))}


def summarize(cases):
    """Use medians of fresh processes. Keep zero-reuse additions as a separate result."""
    groups = {}
    for row in cases:
        spec = row["spec"]
        key = (spec["precision"], tuple(spec["numbers"]))
        groups.setdefault(key, {arm: [] for arm in ARMS})[spec["growth_arm"]].append(row)
    result = []
    for (precision, numbers), arms in groups.items():
        metrics = ("load_s", "first_s", "median_ms", "atom_steps_per_s", "peak_rss_mb",
                   "peak_vram_total_mib", "retained_vram_steady_mib")
        medians = {arm: {k: statistics.median(r[k] for r in rows) for k in metrics} for arm, rows in arms.items()}
        run = arms["incremental"][0]
        summary = {"precision": precision, "numbers": numbers, "radial": run["radial"],
                   "reused": run["reused"], "built": run["built"], "medians": medians, "comparisons": {}}
        for metric in ("first_s", "median_ms"):
            summary["comparisons"][metric] = compare_times([r[metric] for r in arms["rebuild"]],
                                                           [r[metric] for r in arms["incremental"]])
        result.append(summary)
    return result
