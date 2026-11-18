#!/usr/bin/env python
"""Tables for the #301 bound: analyse.py results.jsonl [save_dir]."""
import glob
import json
import os
import statistics as st
import sys

import numpy as np

rows, prof = {}, {}
for line in open(sys.argv[1]):
    if line.startswith("RESULT "):
        r = json.loads(line[7:])
        if r["profiled"]:
            continue
        rows.setdefault((r["atoms"], r["precision"], r["threads"], r["order"]), []).append(r)
    elif line.startswith("PROFILE "):
        p = json.loads(line[8:])
        prof[p["case"]] = p

ORD = ("shuffled", "block", "natural", "morton")
print("## Wall time per call, graph mode: median of the round medians (ms), [min-max of round medians]")
print("| atoms | prec | thr | " + " | ".join(ORD) + " | morton vs natural | shuffled vs morton | block vs natural |")
print("|---:|---|---:|" + "---:|" * (len(ORD) + 3))
for key in sorted({k[:3] for k in rows}):
    med = {}
    cells = []
    for o in ORD:
        v = [r["median_ms"] for r in rows.get(key + (o,), [])]
        if not v:
            cells.append("-")
            continue
        med[o] = st.median(v)
        cells.append(f"{med[o]:.1f} [{min(v):.1f}-{max(v):.1f}] n{len(v)}")
    def ch(a, b):
        return f"{100 * (med[a] / med[b] - 1):+.1f}%" if a in med and b in med else "-"
    print(f"| {key[0]} | {key[1]} | {key[2]} | " + " | ".join(cells) +
          f" | {ch('morton', 'natural')} | {ch('shuffled', 'morton')} | {ch('block', 'natural')} |")

print("\n## Atom-steps/s (median), peak RSS (GB), edges")
for key in sorted(rows):
    v = rows[key]
    m = st.median(r["median_ms"] for r in v)
    print(f"{key}: {key[0] / (m / 1e3):.0f} atom-steps/s, rss {max(r['maxrss_gb'] for r in v):.2f} GB, "
          f"edges {v[0]['edges']}, in-process spread max {max(r['spread_pct'] for r in v):.1f}%, "
          f"nl {st.median(r['nl_ms'] for r in v):.0f} ms")

print("\n## Energy per order (eV) and difference from natural")
for key in sorted({k[:3] for k in rows}):
    e = {o: rows[key + (o,)][0]["energy"] for o in ORD if key + (o,) in rows}
    if "natural" in e:
        print(f"{key}: " + ", ".join(f"{o} {e[o]:.10f} ({e[o] - e['natural']:+.2e}, rel {abs(e[o] - e['natural']) / abs(e['natural']):.1e})" for o in e))

if len(sys.argv) > 2:
    print("\n## Forces (mapped back to natural order) and virial against natural, from the saved runs")
    for f in sorted(glob.glob(os.path.join(sys.argv[2], "*-natural.npz"))):
        base = np.load(f)
        stem = f[:-len("natural.npz")]
        for o in ORD:
            if o == "natural" or not os.path.exists(stem + o + ".npz"):
                continue
            x = np.load(stem + o + ".npz")
            df = np.abs(x["forces"] - base["forces"]).max()
            dv = np.abs(x["virial"] - base["virial"]).max()
            print(f"{os.path.basename(stem)}{o}: max|dF| {df:.2e} eV/A (max|F| {np.abs(base['forces']).max():.2f}), "
                  f"max|dvirial| {dv:.2e}, dE {float(x['energy'] - base['energy']):+.2e}")

if prof:
    print("\n## Per-op profile (median ms per call, by op name)")
    for key in sorted({(p["case"].rsplit("-", 1)[0]) for p in prof.values()}):
        ps = {o: prof.get(f"{key}-{o}") for o in ORD}
        names = set()
        for p in ps.values():
            if p:
                names |= set(p["by_name"])
        tot = {o: sum(p["by_name"].values()) for o, p in ps.items() if p}
        top = sorted(names, key=lambda n: -max((p["by_name"].get(n, 0) for p in ps.values() if p), default=0))[:14]
        print(f"\n### {key}")
        print("| op | " + " | ".join(ORD) + " | morton vs natural | shuffled vs natural |")
        print("|---|" + "---:|" * (len(ORD) + 2))
        for n in top:
            v = {o: p["by_name"].get(n, 0.0) for o, p in ps.items() if p}
            def ch(a, b):
                return f"{100 * (v[a] / v[b] - 1):+.1f}%" if a in v and b in v and v[b] > 0 else "-"
            print(f"| {n} | " + " | ".join(f"{v[o]:.2f}" if o in v else "-" for o in ORD) +
                  f" | {ch('morton', 'natural')} | {ch('shuffled', 'natural')} |")
        print("| ops sum | " + " | ".join(f"{tot[o]:.2f}" if o in tot else "-" for o in ORD) + " | | |")
        print("| wall | " + " | ".join(f"{ps[o]['wall_median_ms']:.2f}" if ps.get(o) else "-" for o in ORD) + " | | |")
