"""Gather domain MD profiles after the timed interval and check rank coverage (#120)."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from bench.domain import collect

TIMES = ("compute", "engine", "exchange", "update", "build", "halo_wait", "halo_xfer")
COUNTS = ("n_build", "n_compute", "halo_bytes", "halo_rounds")
HALO_KEYS = ("halo_gap_fwd_us", "halo_gap_bwd_us", "halo_cb_us", "halo_rounds", "halo_overlap_fwd", "halo_overlap_bwd")


def pack(acc, halo, edges):
    """One fixed-width suffix for dd.py's existing float64 all-gather.

    Each rank can have different engine counters available. Include an explicit
    presence flag so a missing GPU timer never becomes a measured zero.
    """
    return [edges, int(bool(halo))] + [acc[k] for k in TIMES + COUNTS] + [halo.get(k, 0) for k in HALO_KEYS]


def rank_records(values, *, prof, rank, gpus, atoms, steps, tag, job, step_ms, owned, ghosts):
    """Convert one gathered row back to the traditional DDPROF and HALO records."""
    edges, has_halo, *counters = values
    meta = dict(rank=rank, gpus=gpus, atoms=atoms, tag=tag, job=job, step_ms=round(float(step_ms), 2))
    data = dict(zip(TIMES + COUNTS, counters))
    if prof:
        rec = {k: round(1e3 * float(data[k]) / steps, 3) for k in TIMES}
        rec.update({k: int(data[k]) for k in COUNTS})
        seconds = float(data["halo_xfer"])
        yield "DDPROF", dict(**rec, **meta, owned=int(owned), ghosts=int(ghosts), edges=int(edges),
                             halo_mb_per_step=round(rec["halo_bytes"] / steps / 2**20, 2),
                             halo_gbps=round(rec["halo_bytes"] / seconds / 1e9, 2) if seconds > 0 else None)
    if has_halo:
        fwd, bwd, cb, rounds, f, b = map(float, counters[-len(HALO_KEYS):])
        yield "HALO", dict(**meta, gap_fwd_ms=round(fwd / 1e3 / steps, 2), gap_bwd_ms=round(bwd / 1e3 / steps, 2),
                           gap_ms=round((fwd + bwd) / 1e3 / steps, 2), cb_ms=round(cb / 1e3 / steps, 2),
                           rounds_per_step=round(rounds / steps, 2), overlapped=[int(f), int(b)])



def _selected(source, tag, gpus):
    """Select exactly one launch. A filename timestamp is only a fallback for a missing job id."""
    headers, rows = [], []
    for rec in collect.records(source):
        if rec.get("kind") not in ("DD", "DDPROF"):
            continue
        d = rec.get("data")
        if not isinstance(d, dict) or "raw" in d:
            raise ValueError(f"unreadable {rec['kind']} in {source}")
        if d.get("tag") != tag or d.get("gpus") != gpus:
            continue
        if type(d["gpus"]) is not int:
            raise ValueError("invalid GPU count")
        if rec["kind"] == "DD":
            if d.get("prof") is True:
                headers.append(rec)
        else:
            rows.append(rec)
    if len(headers) != 1:
        raise ValueError(f"expected exactly one profiled DD for {tag!r} on {gpus} GPU(s), got {len(headers)}")
    header, = headers
    job = header["data"].get("job") or header.get("job")
    for rec in rows:
        # Older DDPROF rows have no job id of their own. A shared log
        # associates them with the parent even if its suffix was a time.
        own = rec["data"].get("job")
        if not own and rec.get("log") != header.get("log"):
            own = rec.get("job")
            if not own or not job:
                raise ValueError("cannot match ranks from separate logs without job ids")
        if own and str(own) != str(job):
            raise ValueError("rank profiles belong to different jobs")
    return header["data"], job, [rec["data"] for rec in rows]


def summarise(source, tag, gpus):
    """Return per-rank diagnostics. These synchronised profiles are excluded from speed comparisons."""
    if type(gpus) is not int or gpus < 1:
        raise ValueError("expected a positive GPU count")
    run, job, rows = _selected(source, tag, gpus)
    if any(type(run.get(k)) is not int or run[k] <= 0 for k in ("atoms", "steps")):
        raise ValueError("expected a positive atom and step count")
    ranks = [row.get("rank") for row in rows]
    if any(type(r) is not int or r < 0 or r >= gpus for r in ranks) or len(set(ranks)) != len(ranks):
        raise ValueError("invalid or duplicate rank")
    if len(rows) != gpus:
        if gpus - len(rows) > 100:
            raise ValueError(f"missing ranks ({len(rows)} of {gpus} present)")
        raise ValueError(f"missing ranks {sorted(set(range(gpus)) - set(ranks))}")
    rows.sort(key=lambda r: r["rank"])
    # Older jobs did not separate arrival waits from transfer or record
    # the size of each rank. Do not fill any missing measurement with zero.
    sizes = ("owned", "ghosts", "edges")
    if not any(set(sizes).intersection(r) for r in rows):
        sizes = ()
    split = any({"halo_wait", "halo_xfer", "halo_bytes", "halo_rounds"}.intersection(r) for r in rows)
    timing = ("step_ms",) + (TIMES if split else TIMES[:-2])
    counts = sizes + (COUNTS if split else COUNTS[:2])
    for row in rows:
        if (type(row.get("atoms")) is not int or row["atoms"] != run["atoms"]
                or row.get("n_compute") != run["steps"]):
            raise ValueError("rank atom or compute count disagrees with DD")
        for key in counts:
            if type(row.get(key)) is not int or row[key] < 0:
                raise ValueError(f"rank {row['rank']} needs a nonnegative integer {key}")
        for key in timing:
            if type(row.get(key)) not in (float, int) or not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f"rank {row['rank']} needs a finite nonnegative {key}")
        if row["step_ms"] <= 0 or row["n_build"] > run["steps"]:
            raise ValueError("invalid rank step time or build count")
    if sizes and sum(r["owned"] for r in rows) != run["atoms"]:
        raise ValueError("owned rows do not cover the structure")
    if len({r["n_build"] for r in rows}) != 1 or (split and len({r["halo_rounds"] for r in rows}) != 1):
        raise ValueError("different build or halo round counts across ranks")
    protocol = run.get("protocol")
    if protocol is not None and not isinstance(protocol, dict):
        raise ValueError("invalid timing protocol")
    if protocol and protocol.get("timer") == "max rank":
        if run.get("ms_per_step") != max(r["step_ms"] for r in rows):
            raise ValueError("maximum rank time disagrees with DD")

    ranges = {}
    for k in timing + sizes:
        v = [r[k] for r in rows]
        peak = max(v)
        ranges[k] = dict(min=min(v), median=median(v), max=peak,
                         max_ranks=[i for i, x in enumerate(v) if x == peak])
    return dict(tag=tag, job=job, atoms=run["atoms"], gpus=gpus, steps=run["steps"],
                protocol=protocol, ranges=ranges, ranks=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="job log or collected .jsonl file")
    ap.add_argument("--tag", required=True, help="exact label of one profiled launch")
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)
    try:
        report = summarise(args.source, args.tag, args.gpus)
        if args.output:
            if args.output.exists() and args.output.samefile(args.source):
                raise ValueError("choose a different output file")
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        ap.error(str(exc))
    print("Profile only. Time per step in ms. Owned atoms, ghosts and edges are final graph counts.")
    print(f"{'metric':<12} {'min':>10} {'median':>10} {'max':>10}   ranks at maximum")
    for key, r in report["ranges"].items():
        print(f"{key:<12} {r['min']:10.3f} {r['median']:10.3f} {r['max']:10.3f}   {r['max_ranks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
