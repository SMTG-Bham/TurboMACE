"""dd_records.py -- read the #120 domain-decomposition records (collect.py's output) for the plots.

Records are ``{"job", "log", "kind", "data"}`` in log order. A job's main log (its name ends in ``-<job id>``) can hold
several runs with the same tag (the 1-3 GPU jobs ran ``w170k-r1`` on 1, 2 and 3 GPUs), so there a run's HALO lines are
one block between other records; a per-case log (``<tag>.log`` in the job's directory) holds one run, whose HALO lines
other ranks' MODE lines can interleave, so there they are grouped by tag. A HALO block counts only when every rank of
a run with a DD line of the same tag printed (a run whose output was cut off at the job's end is dropped)."""
import collections
import json
import re
import statistics as st
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "benchmarks" / "sulis-dd-2026-11" / "records.jsonl"


def load(path=DEFAULT):
    with open(path) as f:
        return [json.loads(line) for line in f]


def series(tag):
    """A run's tag without its repeat: ``w170k-r2`` -> ``w170k`` (``s6M-b`` was a second 6.66M job)."""
    return re.sub(r"-r\d+$", "", tag).replace("s6M-b", "s6M")


def _by_log(records, jobs):
    logs = collections.OrderedDict()
    for r in records:
        if r["job"] in jobs:
            logs.setdefault((r["job"], r["log"]), []).append(r)
    return logs


def runs(records, jobs, keep=None, spread=False):
    """``(series, gpus) -> [(atoms, ms per step)]`` and ``(series, gpus) -> [halo %]`` (exposed halo wait as % of the
    step, mean over ranks, one value per run; with ``spread`` a (mean, fastest rank, slowest rank) tuple) for the DD
    and HALO records of ``jobs``; ``keep`` limits the series."""
    step, halo = collections.defaultdict(list), collections.defaultdict(list)
    for (job, log), recs in _by_log(records, jobs).items():
        gpus = collections.defaultdict(set)
        for r in recs:
            if r["kind"] == "DD" and "ms_per_step" in r["data"]:
                d = r["data"]
                if keep is None or series(d["tag"]) in keep:
                    gpus[d["tag"]].add(d["gpus"])
                    step[(series(d["tag"]), d["gpus"])].append((d["atoms"], d["ms_per_step"]))
        if re.search(r"-\d{5,}\.log$", log):  # a main log: blocks of consecutive HALO records
            blocks, run = [], []
            for r in recs + [None]:
                if r is not None and r["kind"] == "HALO":
                    run.append(r["data"])
                elif run:
                    blocks.append(run)
                    run = []
        else:  # a per-case log: one run, grouped by tag
            by_tag = collections.OrderedDict()
            for r in recs:
                if r["kind"] == "HALO":
                    by_tag.setdefault(r["data"]["tag"], []).append(r["data"])
            blocks = list(by_tag.values())
        for run in blocks:
            tag = run[0]["tag"]
            assert len({x["rank"] for x in run}) == len(run) and len({x["tag"] for x in run}) == 1, (job, log, tag)
            if len(run) in gpus.get(tag, ()):
                g = [x["gap_ms"] / x["step_ms"] * 100 for x in run]
                halo[(series(tag), len(run))].append((st.mean(g), min(g), max(g)) if spread else st.mean(g))
    return step, halo


def capacity(records, jobs):
    """``mode -> {gpus: (largest atoms that ran, first atoms that failed)}`` from the CAPSEARCH records of ``jobs``."""
    cap = collections.defaultdict(dict)
    for r in records:
        if r["job"] in jobs and r["kind"] == "CAPSEARCH":
            d = r["data"]
            cap[d["tiling"]][d["gpus"]] = (d["max_atoms"], d["first_fail_atoms"])
    return cap
