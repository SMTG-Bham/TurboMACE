"""C3 / C2: probes at fixed fractions of a package's own maximum (read from its C1 summary record).

    python -m bench.plan.fill --package tm --precision fp32 --fractions 0.5 0.7 0.85 0.95 --row C3
    python -m bench.plan.fill --package mt --precision fp32 --atoms 2000 8000 20000 --row C2

Each probe is a fresh process (``bench.plan.capacity.run_probe``); calls=N records every call, the last is steady state.
"""
from __future__ import annotations

import argparse
import json
import types

from bench.plan.capacity import record, run_probe
from bench.plan.records import read_jsonl

D = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b/bench/baselines/plan-2026-11"


def max_atoms(pkg, prec, model="omat0"):
    best = None
    for r in read_jsonl(f"{D}/C1-{pkg}.jsonl", skip_blank=False):
        if r["provenance"].get("summary") and r["precision"] == prec and r["model"] == model:
            best = r["metric"]["max_atoms"]
    if not best:
        raise SystemExit(f"no C1 summary for {pkg} {prec}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--model", default="omat0")
    ap.add_argument("--structure", default="srtio3")
    ap.add_argument("--row", default="C3")
    ap.add_argument("--fractions", type=float, nargs="*", default=[])
    ap.add_argument("--atoms", type=int, nargs="*", default=[])
    ap.add_argument("--calls", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--rss-cap", type=float, default=170.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = a.out or f"{D}/{a.row}-{a.package}.jsonl"
    sizes = list(a.atoms)
    if a.fractions:
        m = max_atoms(a.package, a.precision, a.model)
        sizes += [(int(f * m), f, m) for f in a.fractions]
    try:
        own = max_atoms(a.package, a.precision, a.model)
    except SystemExit:
        own = None
    for s in sizes:
        n, frac, mx = (s, None, None) if isinstance(s, int) else s
        if own and isinstance(s, int) and n > own * 1.02:  # beyond the package's own C1 maximum: record without running
            ns = types.SimpleNamespace(package=a.package, precision=a.precision, model=a.model,
                                       structure=a.structure, calls=a.calls)
            rec = record(ns, dict(status="oom", reason=f"above the package's C1 maximum ({own} atoms)"), n, row=a.row)
            rec["metric"]["own_max_atoms"] = own
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(a.package, n, "oom (above C1 max)", flush=True)
            continue
        d = run_probe(["--package", a.package, "--precision", a.precision, "--model", a.model,
                       "--structure", a.structure, "--calls", str(a.calls), "--atoms", str(n)],
                      a.timeout, a.rss_cap)
        ns = types.SimpleNamespace(package=a.package, precision=a.precision, model=a.model,
                                   structure=a.structure, calls=a.calls)
        rec = record(ns, d, n, row=a.row)
        rec["metric"]["fill_fraction"] = frac
        rec["metric"]["own_max_atoms"] = mx
        rec["metric"]["call_s"] = d.get("call_s")
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(a.package, a.precision, n, frac, rec["status"], rec["metric"]["ms_per_call"], rec["metric"]["peak_mem_mb"],
              rec["reason"][:100], flush=True)


if __name__ == "__main__":
    main()
