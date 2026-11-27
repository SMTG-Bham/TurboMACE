"""Summarize independent MD or relaxation comparison runs from one baseline manifest.

    python -m bench.repeat_stats bench/baselines/SET run1.json run2.json run3.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from bench.report import table

# The axes of the four compare_md/relax and sweep_md/relax drivers. max_atoms is
# the resolved batch budget: even identical command lines can select different budgets.
CASE_FIELDS = ("tool", "atoms", "count", "optimizer", "cell", "ensemble", "batching", "refill",
               "max_atoms", "log_interval", "skin")
METRICS = ("wall_s", "s_per_structure", "s_per_structure_1000", "atom_steps_per_s", "structures_per_s", "ms_per_step")


def _cases(rows, name):
    cases = {}
    for row in rows:
        key = tuple((k, row[k]) for k in CASE_FIELDS if k in row and row[k] != "-")
        if not row.get("tool") or key in cases:
            raise ValueError(f"{name}: missing tool or duplicate case {dict(key)}")
        cases[key] = row
    if not cases:
        raise ValueError(f"{name}: empty rows")
    return cases


def summarize(archive, files, metric="wall_s"):
    if len(files) < 2:
        raise ValueError("select at least two independent runs from the manifest")
    paths = [archive / name for name in files]
    if len({(st.st_dev, st.st_ino) for st in map(Path.stat, paths)}) != len(paths):
        raise ValueError("the same result file was selected more than once")
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    reference = None
    runs = []
    for name, path in zip(files, paths):
        entry = manifest["files"][name]
        record = json.loads(path.read_text(encoding="utf-8"))
        args = record.pop("args")
        args.pop("output", None)
        rows = record.pop("rows")
        if args["precision"] not in ("fp32", "fp64") or not record["environment"]:
            raise ValueError(f"{name}: missing precision or environment")
        identity = {field: entry[field] for field in ("kind", "hardware", "commit")}
        identity.update(hardware_details=manifest["hardware"][entry["hardware"]], model=manifest["model"])
        if not all(identity.values()):
            raise ValueError(f"{name}: incomplete manifest identity")
        identity.update(args=args, recorded=record)
        if reference is None:
            reference = identity
        elif identity != reference:
            changed = [k for k in identity if reference.get(k) != identity[k]]
            raise ValueError(f"{name} differs from {files[0]} in {', '.join(changed)}")
        cases = _cases(rows, name)
        if runs and cases.keys() != runs[0].keys():
            raise ValueError(f"{name}: workload or row settings differ from {files[0]}")
        runs.append(cases)

    stats = []
    for key in runs[0]:
        samples = []
        errors = {}
        for name, cases in zip(files, runs):
            row = cases[key]
            value = row.get(metric)
            if row.get("error") or row.get("failed"):
                errors[name] = row.get("error") or f"{row['failed']} structures failed"
            elif type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                errors[name] = f"missing or invalid {metric}"
            else:
                samples.append(value)
        result = {"case": dict(key), "complete": len(samples)}
        if errors:
            result["errors"] = errors  # preserve successful cases, never time just the successful subset
        else:
            result.update(median=median(samples), minimum=min(samples), maximum=max(samples))
        stats.append(result)
    return {"inputs": files, "identity": reference, "metric": metric, "rows": stats}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path, help="directory containing manifest.json and the raw results")
    parser.add_argument("files", nargs="+", help="result filenames as recorded in manifest.json")
    parser.add_argument("--metric", choices=METRICS, default="wall_s")
    parser.add_argument("--json", action="store_true", help="include the matched configuration and per-file errors")
    args = parser.parse_args(argv)
    try:
        report = summarize(args.archive, args.files, args.metric)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        rows = []
        for row in report["rows"]:
            case = ", ".join(f"{k}={v}" for k, v in row["case"].items())
            values = [f"{row[k]:.6g}" if k in row else "–" for k in ("median", "minimum", "maximum")]
            rows.append([case, f"{row['complete']}/{len(args.files)}", *values])
        print(f"{args.metric} across independent runs")
        print(table(["Case", "Valid", "Median", "Min", "Max"], rows))
    return int(any("errors" in r for r in report["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
