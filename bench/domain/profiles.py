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
    return [edges, int(all(k in halo for k in HALO_KEYS))] + [acc[k] for k in TIMES + COUNTS] + [
        halo.get(k, 0) for k in HALO_KEYS]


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
        # A mostly hidden interval can be well below 0.005 ms per step.
        yield "HALO", dict(**meta, steps=steps, gap_fwd_ms=round(fwd / 1e3 / steps, 6),
                           gap_bwd_ms=round(bwd / 1e3 / steps, 6), gap_ms=round((fwd + bwd) / 1e3 / steps, 6),
                           cb_ms=round(cb / 1e3 / steps, 6), rounds=int(rounds),
                           rounds_per_step=round(rounds / steps, 6), overlapped=[int(f), int(b)])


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


def _rank_order(rows, gpus):
    ranks = [row.get("rank") for row in rows]
    if any(type(r) is not int or r < 0 or r >= gpus for r in ranks) or len(set(ranks)) != len(ranks):
        raise ValueError("invalid or duplicate rank")
    if len(rows) != gpus:
        if gpus - len(rows) > 100:
            raise ValueError(f"missing ranks ({len(rows)} of {gpus} present)")
        raise ValueError(f"missing ranks {sorted(set(range(gpus)) - set(ranks))}")
    rows.sort(key=lambda r: r["rank"])


def _ranges(rows, metrics):
    ranges = {}
    for k in metrics:
        v = [r[k] for r in rows]
        peak = max(v)
        ranges[k] = dict(min=min(v), median=median(v), max=peak,
                         max_ranks=[i for i, x in enumerate(v) if x == peak])
    return ranges


def summarise(source, tag, gpus):
    """Return per-rank diagnostics. These synchronised profiles are excluded from speed comparisons."""
    if type(gpus) is not int or gpus < 1:
        raise ValueError("expected a positive GPU count")
    run, job, rows = _selected(source, tag, gpus)
    if any(type(run.get(k)) is not int or run[k] <= 0 for k in ("atoms", "steps")):
        raise ValueError("expected a positive atom and step count")
    _rank_order(rows, gpus)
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

    return dict(tag=tag, job=job, atoms=run["atoms"], gpus=gpus, steps=run["steps"],
                protocol=protocol, ranges=_ranges(rows, timing + sizes), ranks=rows)


def _select_events(source, tag, gpus, job):
    """Legacy event rows omit the GPU count. Never join runs by rounded step time."""
    headers, events = [], []
    for record in collect.records(source):
        if record.get("kind") not in ("DD", "HALO"):
            continue
        d = record.get("data")
        if not isinstance(d, dict) or "raw" in d:
            raise ValueError(f"unreadable {record['kind']} in {source}")
        if d.get("tag") != tag:
            continue
        (headers if record["kind"] == "DD" else events).append(record)

    def launch(r):
        return r["data"].get("job") or r.get("job")

    options = [h for h in headers if h["data"].get("gpus") == gpus
               and (job is None or str(launch(h)) == str(job))]
    if len(options) != 1:
        raise ValueError(f"expected exactly one DD for {tag!r} on {gpus} GPU(s), got {len(options)}")
    header, = options
    run, current = header["data"], launch(header)
    # A launcher can emit different files per rank. Their job ids must then match.
    same_job = [h for h in headers if str(launch(h)) == str(current)]
    rows = []
    for rec in events:
        row = rec["data"]
        if "gpus" in row:
            if type(row["gpus"]) is not int:
                raise ValueError("invalid GPU count")
            if row["gpus"] != gpus:
                continue
        # A filename suffix may be a timestamp. An explicit DD job id wins within that same source.
        together = (rec.get("log"), rec.get("job")) == (header.get("log"), header.get("job"))
        own = row.get("job") or (current if together else rec.get("job"))
        if not together and (not own or not current):
            raise ValueError("cannot match separate logs without job ids")
        if str(own) != str(current):
            if job is not None or any(str(launch(h)) == str(own) for h in headers):
                continue
            raise ValueError("event and header belong to different jobs")
        if "gpus" not in row and len(same_job) != 1:
            raise ValueError("ambiguous legacy HALO records without GPU counts")
        rows.append(row)
    return run, current, rows


def halo_summary(source, tag, gpus, job=None):
    """Exposed CUDA intervals, without introducing the barriers used by --prof."""
    if type(gpus) is not int or gpus < 1:
        raise ValueError("expected a positive GPU count")
    run, current, rows = _select_events(source, tag, gpus, job)
    if run.get("prof") is not False:
        raise ValueError("choose a launch without the synchronised profile")
    if any(type(run.get(k)) is not int or run[k] <= 0 for k in ("atoms", "steps", "gpus")):
        raise ValueError("expected a positive atom, GPU and step count")
    _rank_order(rows, gpus)

    def finite(r, key):
        v = r.get(key)
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError(f"need a finite nonnegative {key}")
        return v

    metrics = ("gap_fwd_ms", "gap_bwd_ms", "gap_ms", "cb_ms", "step_ms")
    for row in rows:
        for k in ("atoms", "steps"):
            if k in row and (type(row[k]) is not int or row[k] != run[k]):
                raise ValueError(f"rank {row['rank']} disagrees with DD on {k}")
        for k in metrics:
            finite(row, k)
        if row["step_ms"] <= 0 or row["gap_ms"] > row["step_ms"] + .01:
            raise ValueError("invalid step time or gap longer than the step")
        # All three values are rounded independently. Older logs gave only two decimal places.
        unit = 1e-6 if "rounds" in row else .01
        if abs(row["gap_fwd_ms"] + row["gap_bwd_ms"] - row["gap_ms"]) > 1.5 * unit:
            raise ValueError("gap disagrees with the sum of the two directions")
        rounds = finite(row, "rounds_per_step")
        if rounds <= 0:
            raise ValueError("no event rounds recorded")
        steps = run["steps"]
        if "rounds" in row and (type(row["rounds"]) is not int or round(row["rounds"] / steps, 6) != rounds):
            raise ValueError("inconsistent round counts")
        both = row.get("overlapped")
        if (not isinstance(both, list) or len(both) != 2 or any(type(n) is not int or n < 0 for n in both)
                or sum(both) > row.get("rounds", (rounds + .005) * steps)):
            raise ValueError("invalid overlap counts")
    if len({r["rounds_per_step"] for r in rows}) != 1:
        raise ValueError("different round counts across ranks")
    if len({r.get("rounds") for r in rows}) != 1:
        raise ValueError("missing or different event round totals across ranks")
    protocol = run.get("protocol")
    step = finite(run, "ms_per_step")
    if protocol is None:
        if step != rows[0]["step_ms"]:
            raise ValueError("rank zero time disagrees with DD")
    elif not isinstance(protocol, dict) or protocol.get("timer") != "max rank":
        raise ValueError("unknown timer protocol")
    elif step != max(r["step_ms"] for r in rows):
        raise ValueError("maximum rank time disagrees with DD")
    return dict(tag=tag, job=current, atoms=run["atoms"], gpus=gpus, steps=run["steps"], step_ms=step,
                protocol=protocol, ranges=_ranges(rows, metrics), ranks=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="job log or collected .jsonl file")
    ap.add_argument("--tag", required=True, help="exact label of one profiled launch")
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--events", action="store_true", help="use CUDA events from TM_HALO_TIME=1 without --prof")
    ap.add_argument("--job", help="select one job with --events when the same tag was reused")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)
    if args.job is not None and not args.events:
        ap.error("--job requires --events")
    try:
        if args.events:
            report = halo_summary(args.source, args.tag, args.gpus, args.job)
        else:
            report = summarise(args.source, args.tag, args.gpus)
        if args.output:
            if args.output.exists() and args.output.samefile(args.source):
                raise ValueError("choose a different output file")
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        ap.error(str(exc))
    if args.events:
        print("CUDA events in ms per step. Use each rank's gap_ms. Callback time can overlap.")
    else:
        print("Profile only. Time per step in ms. Owned atoms, ghosts and edges are final graph counts.")
    print(f"{'metric':<12} {'min':>10} {'median':>10} {'max':>10}   ranks at maximum")
    digits = 6 if args.events else 3
    for key, r in report["ranges"].items():
        print(f"{key:<12} {r['min']:10.{digits}f} {r['median']:10.{digits}f} {r['max']:10.{digits}f}   {r['max_ranks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
