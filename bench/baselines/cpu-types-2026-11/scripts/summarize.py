"""Markdown tables from a cpu_matrix.sbatch timing run (#315): summarize.py <timing.jsonl> <title>

Per case (precision, atoms, threads): the median of the round medians of v4 (ms and atom-steps/s), and every other
variant as the ratio of its median to v4's, with "*" when the round ranges of the two do not overlap. Then the fp32/fp64
ratio of each variant, and the fastest variant per case.
"""
import json
import statistics as st
import sys
from collections import defaultdict

rows = defaultdict(lambda: defaultdict(list))
prov = {}
for line in open(sys.argv[1]):
    if not line.startswith("RESULT "):
        continue
    r = json.loads(line[7:])
    rows[(r["precision"], r["atoms"], r["threads"])][r["tag"]].append(r["median_ms"])
    prov.setdefault(r["tag"], r["isa"])
title = sys.argv[2] if len(sys.argv) > 2 else ""
order = ["v4", "v3", "base", "v4lin0", "v4chk", "v4s64", "v4w512"]
tags = [t for t in order if any(t in v for v in rows.values())]
print(f"### {title}\n")
print("Median of the round medians; ratios are variant / v4 (above 1: slower than v4); `*`: the round ranges do not "
      "overlap; rounds per cell in brackets when not 3.\n")
print("| prec | atoms | thr | v4 ms | v4 atom-steps/s | " + " | ".join(t for t in tags if t != "v4") + " | fastest |")
print("|---|---:|---:|---:|---:|" + "---:|" * (len(tags) - 1) + "---|")
for k in sorted(rows, key=lambda k: (k[0] != "fp64", k[1], k[2])):
    d = rows[k]
    if "v4" not in d:
        continue
    ref = st.median(d["v4"])
    cells = []
    for t in tags:
        if t == "v4":
            continue
        if t not in d:
            cells.append("-")
            continue
        m = st.median(d[t])
        apart = max(d[t]) < min(d["v4"]) or min(d[t]) > max(d["v4"])
        n = "" if len(d[t]) == 3 else f" ({len(d[t])})"
        cells.append(f"{m / ref:.3f}{'*' if apart else ''}{n}")
    best = min(d, key=lambda t: st.median(d[t]))
    print(f"| {k[0]} | {k[1]} | {k[2]} | {ref:.2f} | {k[1] * 1000 / ref:,.0f} | " + " | ".join(cells) + f" | {best} |")
print("\nfp32 / fp64 time ratio (v4, v3, base):\n")
print("| atoms | thr | v4 | v3 | base |")
print("|---:|---:|---:|---:|---:|")
for (prec, a, t) in sorted(rows):
    if prec != "fp64" or ("fp32", a, t) not in rows:
        continue
    out = []
    for tag in ("v4", "v3", "base"):
        x, y = rows[("fp32", a, t)].get(tag), rows[("fp64", a, t)].get(tag)
        out.append(f"{st.median(x) / st.median(y):.3f}" if x and y else "-")
    print(f"| {a} | {t} | " + " | ".join(out) + " |")
