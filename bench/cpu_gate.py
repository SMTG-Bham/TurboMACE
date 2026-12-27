"""Controlled CPU timing gate: a base build against a candidate build, interleaved (see bench/README.md).

Runs every case of one or more bench/configs/*.json files in a fresh interpreter, ROUNDS times for each of the two
builds, alternating which build goes first so that neither gets the warmer or the colder machine. It writes one
bench.suite report per build (`base.json`, `cand.json`; the same runner, so `python -m bench.suite compare` accepts
them), the comparison (`compare.json`), a table (`table.txt`, `table.md`) and `gate.json`. The two builds are
whatever `--base-python` and `--cand-python` import; pin the node outside (scripts/cluster/cpu_gate.slurm does).

    python bench/cpu_gate.py --base-python B/.venv/bin/python --base-root B --cand-python C/.venv/bin/python \
        --cand-root C --config bench/configs/cpu.json --output out/ --rounds 3

Per case the report keeps the round medians (`timing.round_medians_seconds`); `timing.median_seconds` is their
median, which is what `compare` gates on, with the noise rule of `bench.suite.compare_reports`. Exit status 0 only
when the comparison passes.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import shlex
import statistics
import subprocess  # noqa: F401  (the worker runs through suite.run_worker; tests patch subprocess.run here)
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import suite  # noqa: E402  (standard library only at import time)

LABELS = ("base", "cand")


def _median_row_index(medians):
    """Index of the median round (the lower of the two middle ones for an even count)."""
    return sorted(range(len(medians)), key=lambda i: medians[i])[(len(medians) - 1) // 2]


def _binary(row):
    """Identify both the base module and the module selected by the CPU dispatcher."""
    runtime = row.get("provenance", {}).get("runtime", {})
    return runtime.get("extension_sha256"), runtime.get("cpu_extension_sha256")


def _round_problem(first, row):
    accuracy = row.get("accuracy")
    if not isinstance(accuracy, dict) or accuracy.get("passed") is not True:
        return "accuracy validation missing or failed"
    if accuracy.get("repeat_bitwise_equal", True) is not True:
        return "bitwise repeat failed"
    timing = row.get("timing")
    median = timing.get("median_seconds") if isinstance(timing, dict) else None
    if not suite._positive_times([median]):
        return "invalid median timing"
    samples = timing.get("samples_seconds")
    if not suite._positive_times(samples) or statistics.median(samples) != median:
        return "invalid samples or inconsistent median"
    if problem := suite._provenance_problem(row):
        return problem
    if not all(_binary(row)):
        return "missing CPU binary identity"
    # The suite allows the extension to change between builds. Each build
    # must use its own round 1 binaries for the whole comparison.
    if _binary(first) != _binary(row):
        return "CPU binary changed since round 1"
    if any(row.get(k) != first.get(k) for k in ("atoms", "systems", "edges_at_cutoff")):
        return "workload size changed since round 1"
    if suite._comparable_provenance(row) != suite._comparable_provenance(first):
        return "model, fixture or runtime settings changed since round 1"
    return None


def aggregate_rounds(rows):
    """One bench.suite result row from the worker rows of the successive rounds of one case and build.

    The first round is the validated one (the later rounds may skip the accuracy oracle), so its accuracy is kept, and
    the only one with a per-op profile pass, so its profile is kept.
    A case that failed or was skipped in any round keeps that round's row, so a failure cannot hide in an average.
    """
    for row in rows:
        if row.get("status") != "success":
            return {key: value for key, value in row.items() if key not in ("stdout_tail", "stderr_tail") or row.get("error")}
    for number, row in enumerate(rows, 1):
        if problem := _round_problem(rows[0], row):
            return {"status": "error", "error": f"round {number}: {problem}"}
    medians = [row["timing"]["median_seconds"] for row in rows]
    selected = _median_row_index(medians)
    out = deepcopy(rows[selected])
    out["accuracy"] = deepcopy(rows[0]["accuracy"])
    if "profile" in rows[0]:  # only round 1 runs the profile pass
        out["profile"] = deepcopy(rows[0]["profile"])
    timing = out["timing"]
    median = statistics.median(medians)
    timing.pop("sample_elapsed_ns", None)
    timing.update(median_seconds=median, round_medians_seconds=medians,
                  round_samples_seconds=[list(row["timing"]["samples_seconds"]) for row in rows],
                  mad_seconds=statistics.median(abs(v - median) for v in medians),
                  min_seconds=min(medians), round_spread_fraction=(max(medians) - min(medians)) / median,
                  atoms_per_second=out["atoms"] / median, systems_per_second=out["systems"] / median,
                  samples_note=f"samples_seconds are from round {selected + 1} (lower middle round for even counts)")
    out["rounds"] = len(rows)
    checks = [row["environment_check"] for row in rows if row.get("environment_check")]
    if checks:
        rounds_checked = sum(check.get("checked") is True for check in checks)
        checked = rounds_checked == len(rows)
        out["environment_check"] = {**checks[-1], "checked": checked,
                                    "controlled": suite._report_controlled(rows),
                                    "warnings": suite._environment_warnings_of(*rows),
                                    "rounds_checked": rounds_checked}
    out.pop("stdout_tail", None)
    out.pop("stderr_tail", None)
    return out


def select_cases(configs, model=None, only=None, skip=None):
    """The cases of all configs in order, names unique, filtered by regular expressions on the name."""
    cases, names = [], set()
    for path in configs:
        for case in suite.load_config(path, model)["cases"]:
            if case["name"] in names:
                raise ValueError(f"case name {case['name']} appears in more than one config")
            names.add(case["name"])
            if only and not re.search(only, case["name"]):
                continue
            if skip and re.search(skip, case["name"]):
                continue
            cases.append(case)
    if not cases:
        raise ValueError("no cases selected")
    return cases


def order_of(round_index, case_index):
    """(first, second) build of this case in this round: flips with the round and with the case."""
    return LABELS if (round_index + case_index) % 2 == 0 else LABELS[::-1]


def pin_prefix(threads, socket_cores, one_socket, wide):
    """Command prefix that binds a case: one socket while its threads fit on it, else the wide setting."""
    command = one_socket if threads <= socket_cores else wide
    return shlex.split(command) if command else []


def run_worker(python, root, case, prefix, round_index, timeout, validate_all):
    """One fresh worker process for one case (bench.suite.run_worker, the protocol of bench.suite.run_suite)."""
    env = suite.worker_env(case)
    env["TM_BENCH_ENGINE_ROOT"] = str(root)
    if round_index > 0 and not validate_all:
        env["TM_BENCH_VALIDATE"] = "repeat"  # the oracle ran in round 1; later rounds only time
    else:
        env.pop("TM_BENCH_VALIDATE", None)
    # the per-op profile pass (after the timed samples) runs in round 1 only; TM_BENCH_PROFILE_CALLS=0 skips it
    env["TM_BENCH_PROFILE_CALLS"] = env.get("TM_BENCH_PROFILE_CALLS", "3") if round_index == 0 else "0"
    return suite.run_worker(case, env, timeout, python=python, prefix=prefix, cwd=root, tail=2000)


def build_report(label, root, config_name, cases, per_case_rows, rounds, started):
    saved = suite.ENGINE_ROOT
    suite.ENGINE_ROOT = Path(root)  # git revision and build provenance of this build, not of the harness checkout
    try:
        metadata = suite._source_metadata()
    finally:
        suite.ENGINE_ROOT = saved
    results = []
    for case in cases:
        identity = suite.case_id(case)
        workers = per_case_rows[label][identity]
        if len(workers) != rounds:
            result = {"status": "error", "error": f"expected {rounds} rounds, received {len(workers)}"}
        else:
            result = aggregate_rounds(workers)
        row = {"case_id": identity, "case": case, **result}
        if row["status"] == "success" and (problem := suite._round_timing_problem({"rounds": rounds}, row)):
            row = {"case_id": identity, "case": case, "status": "error", "error": problem}
        results.append(row)
    statuses = [row["status"] for row in results]
    failed = any(s in {"error", "timeout"} for s in statuses) or "success" not in statuses
    return {"schema_version": suite.SCHEMA_VERSION, "name": config_name,
            "config_sha256": suite._digest({"name": config_name, "cases": cases}), "metadata": {**metadata, "gate_label": label},
            "results": results, "expected_case_ids": [suite.case_id(case) for case in cases], "rounds": rounds,
            "controlled": suite._report_controlled(results),
            "started_utc": started, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "fail" if failed else "pass"}


def _ms(seconds):
    return f"{seconds * 1e3:.3f}"


def table_rows(base, cand, comparison, threshold):
    """Rows of the pass/fail table: one per case, with the noise columns of the round medians."""
    by_id = {row["case_id"]: row for row in comparison["comparisons"]}
    base_rows = {row["case_id"]: row for row in base["results"]}
    cand_rows = {row["case_id"]: row for row in cand["results"]}
    out = []
    for identity in base["expected_case_ids"]:
        result, b, c = by_id.get(identity, {}), base_rows.get(identity, {}), cand_rows.get(identity, {})
        case = b.get("case") or c.get("case") or {}
        flags = []
        if result.get("noisy"):
            flags.append("noisy")
        if result.get("environment_warnings"):
            flags.append("uncontrolled")
        spread = lambda r: (f"{100 * r['timing']['round_spread_fraction']:.1f}%"  # noqa: E731
                            if r.get("timing", {}).get("round_spread_fraction") is not None else "-")
        out.append({"case": case.get("name", identity), "precision": case.get("precision"), "threads": case.get("threads"),
                    "atoms": b.get("atoms") or c.get("atoms"),
                    "base_ms": _ms(result["baseline_seconds"]) if "baseline_seconds" in result else "-",
                    "base_spread": spread(b),
                    "cand_ms": _ms(result["candidate_seconds"]) if "candidate_seconds" in result else "-",
                    "cand_spread": spread(c),
                    "change": f"{100 * result['change_fraction']:+.1f}%" if "change_fraction" in result else "-",
                    "verdict": result.get("status", "missing") + (": " + result["reason"] if result.get("reason") else ""),
                    "flags": ",".join(flags)})
    return out


COLUMNS = (("case", "case"), ("precision", "prec"), ("threads", "thr"), ("atoms", "atoms"), ("base_ms", "base ms"),
           ("base_spread", "spread"), ("cand_ms", "cand ms"), ("cand_spread", "spread"), ("change", "change"),
           ("verdict", "verdict"), ("flags", "flags"))


def format_table(rows, markdown=False):
    cells = [[str(r[key]) for key, _ in COLUMNS] for r in rows]
    heads = [name for _, name in COLUMNS]
    if markdown:
        lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
        return "\n".join(lines + ["| " + " | ".join(c) + " |" for c in cells])
    widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(heads)]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(line, widths)).rstrip() for line in [heads, *cells])


def summarise(comparison, base, cand, threshold):
    """gate.json: the verdict, the cases that cannot be gated on, and whether the two builds are the same binary."""
    def binaries(report):
        return {row["case_id"]: _binary(row) for row in report["results"]}

    modules = binaries(base)
    same_build = bool(modules) and modules == binaries(cand) and all(all(pair) for pair in modules.values())
    spread = set(comparison.get("noisy_cases", []))
    # the same binary twice must agree within the threshold: a case that does not is too noisy to gate on. Between
    # different builds the evidence for that is the spread of the rounds.
    too_noisy = {row["case_id"] for row in comparison["comparisons"]
                 if same_build and "change_fraction" in row and abs(row["change_fraction"]) > threshold}
    if not same_build:
        too_noisy = spread
    names = {row["case_id"]: row["case"]["name"] for row in base["results"]}
    return {"status": comparison["status"], "threshold_fraction": threshold, "rounds": base["rounds"],
            "same_build": same_build, "controlled": base["controlled"] and cand["controlled"],
            "base_commit": base["metadata"].get("commit"), "cand_commit": cand["metadata"].get("commit"),
            "too_noisy_cases": sorted(names.get(i, i) for i in too_noisy),
            "spread_flagged_cases": sorted(names.get(i, i) for i in spread),
            "regressions": sorted(names[r["case_id"]] for r in comparison["comparisons"] if r["status"] == "regression"),
            "inconclusive": sorted(names[r["case_id"]] for r in comparison["comparisons"] if r["status"] == "inconclusive"),
            "incomparable": sorted(names.get(r["case_id"], r["case_id"]) for r in comparison["comparisons"]
                                   if r["status"] == "incomparable")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", action="append", required=True, help="bench/configs file; repeat to merge several")
    parser.add_argument("--output", required=True, help="directory for base.json, cand.json, compare.json, tables")
    parser.add_argument("--base-python", required=True)
    parser.add_argument("--base-root", required=True, help="checkout of the base build (git revision, build provenance)")
    parser.add_argument("--cand-python", required=True)
    parser.add_argument("--cand-root", required=True)
    parser.add_argument("--rounds", type=int, default=3, help="interleaved rounds per case and build (at least 3)")
    parser.add_argument("--threshold", type=float, default=0.03)
    parser.add_argument("--timeout", type=float, default=1800, help="seconds per worker, setup and validation included")
    parser.add_argument("--model", help="trusted local .tmace program or checkpoint replacing every case's model")
    parser.add_argument("--only", help="regular expression: run only cases whose name matches")
    parser.add_argument("--skip", help="regular expression: skip cases whose name matches")
    parser.add_argument("--one-socket", default="", help="command prefix for cases whose threads fit one socket")
    parser.add_argument("--wide", default="", help="command prefix for cases with more threads than --socket-cores")
    parser.add_argument("--socket-cores", type=int, default=1 << 30)
    parser.add_argument("--validate-all-rounds", action="store_true", help="run the accuracy oracle in every round")
    parser.add_argument("--require-controlled", action="store_true",
                        help="require a verified controlled environment in every timing round")
    parser.add_argument("--list", action="store_true", help="print the selected cases and exit")
    args = parser.parse_args(argv)
    if args.rounds < 3:
        parser.error("--rounds must be at least 3")
    cases = select_cases(args.config, args.model, args.only, args.skip)
    if args.list:
        for case in cases:
            print(f"{case['name']}  {case['precision']} {case['threads']} threads")
        return 0
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    roots = {"base": (args.base_python, args.base_root), "cand": (args.cand_python, args.cand_root)}
    rows = {label: {suite.case_id(case): [] for case in cases} for label in LABELS}
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log = (out / "runs.jsonl").open("a")
    print(f"gate: {len(cases)} cases x {args.rounds} rounds x 2 builds", flush=True)
    for r in range(args.rounds):
        for i, case in enumerate(cases):
            identity = suite.case_id(case)
            prefix = pin_prefix(case["threads"], args.socket_cores, args.one_socket, args.wide)
            line = []
            for label in order_of(r, i):
                python, root = roots[label]
                row = run_worker(python, root, case, prefix, r, args.timeout, args.validate_all_rounds)
                rows[label][identity].append(row)
                median = row.get("timing", {}).get("median_seconds")
                check = row.get("environment_check") or {}
                log.write(json.dumps({"round": r + 1, "build": label, "case": case["name"], "status": row.get("status"),
                                      "median_seconds": median, "error": row.get("error"),
                                      "warnings": check.get("warnings", [])}) + "\n")
                log.flush()
                line.append(f"{label} {_ms(median) + ' ms' if median else row.get('status')}"
                            + (" (uncontrolled)" if check.get("warnings") else ""))
            print(f"round {r + 1}/{args.rounds} {case['name']}: " + ", ".join(line), flush=True)
    name = "+".join(Path(c).stem for c in args.config)
    reports = {label: build_report(label, roots[label][1], name, cases, rows, args.rounds, started) for label in LABELS}
    for label in LABELS:
        suite._write_json(out / f"{label}.json", reports[label])
    comparison = suite.compare_reports(reports["base"], reports["cand"], args.threshold, args.require_controlled)
    suite._write_json(out / "compare.json", comparison)
    table = table_rows(reports["base"], reports["cand"], comparison, args.threshold)
    (out / "table.txt").write_text(format_table(table) + "\n")
    (out / "table.md").write_text(format_table(table, markdown=True) + "\n")
    summary = summarise(comparison, reports["base"], reports["cand"], args.threshold)
    suite._write_json(out / "gate.json", summary)
    print(format_table(table))
    print(f"\ngate {summary['status'].upper()}: threshold {100 * args.threshold:g}%, {args.rounds} rounds, "
          f"{'same binary on both sides' if summary['same_build'] else 'different builds'}, "
          f"{'controlled' if summary['controlled'] else 'NOT CONTROLLED (see warnings in the reports)'}")
    for key in ("regressions", "inconclusive", "incomparable", "too_noisy_cases"):
        if summary[key]:
            print(f"{key.replace('_', ' ')}: {', '.join(summary[key])}")
    return 0 if comparison["status"] == "pass" and all(r["status"] == "pass" for r in reports.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
