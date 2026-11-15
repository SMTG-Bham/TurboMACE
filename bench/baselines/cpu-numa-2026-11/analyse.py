#!/usr/bin/env python
"""Tables of the #298 quick test from quick-<job>.jsonl (CASE lines of numa_case.py). Usage: analyse.py file.jsonl"""
import json
import statistics as st
import sys

rows = {}
prof, regs = {}, {}
for line in open(sys.argv[1]):
    if not line.startswith("CASE "):
        continue
    r = json.loads(line[5:])
    k = (r["tag"], r["precision"], r["atoms"], r["threads"], r["rank"])
    rows.setdefault(k, []).append(r["unprofiled"]["median_ms"])
    if r["tag"].startswith("P-"):
        prof[k] = r.get("ops")
        regs[k] = (r.get("regions"), r.get("numa_gb"))


def rounds(tag, prec, atoms, T):
    """Per round: the call time (ms); a two-process pair: the slower rank's median."""
    a = rows.get((tag, prec, atoms, T, 0))
    if not a:
        return None
    b = rows.get((tag, prec, atoms, T, 1))
    return [max(x, y) for x, y in zip(a, b)] if b else a


def fmt(v):
    return f"{st.median(v):9.1f} ({min(v):.0f}-{max(v):.0f})"


print("## Times: median of the round medians (round range), ms per call\n")
print("A two-process pair (2p) computes the system twice, once per socket; its per-system time is half the pair's.\n")
print("| prec | atoms | thr | 1p-loc | 1p-il | 1p-m0 | 2p-L (pair) | 2p-I (pair) | 2p-R (pair) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
keys = sorted({(k[1], k[2], k[3]) for k in rows if k[0].startswith("1p")})
for prec, atoms, T in keys:
    Tp = T // 2
    cells = [rounds(t, prec, atoms, T) for t in ("1p-loc", "1p-il", "1p-m0")]
    cells += [rounds(t, prec, atoms, Tp) for t in ("2p-L", "2p-I", "2p-R")]
    print(f"| {prec} | {atoms} | {T} | " + " | ".join(fmt(c) if c else "" for c in cells) + " |")

print("\n## Ratios (median of per-round ratios)\n")
print("- il/loc, m0/loc: one process over both sockets, interleaved or all on node 0, against local first touch")
print("- ideal: 1 - (2p-L pair / 2) / 1p-loc: the most a call over both sockets could gain if every access were")
print("  local AND the two sockets never synchronised (upper bound on anything placement can do)")
print("- place: 1 - 2p-L / 2p-I: the gain of making the remote half of the accesses local, with the thread")
print("  structure fixed (36 threads per socket, each socket its own process)")
print("- R/L: all remote against all local (two processes)\n")
print("| prec | atoms | thr | il/loc | m0/loc | ideal bound | place bound | R/L |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")


def ratio(a, b, f):
    if not a or not b:
        return ""
    v = [f(x, y) for x, y in zip(a, b)]
    return f"{100 * st.median(v):+.1f}% ({100 * min(v):+.1f} to {100 * max(v):+.1f})"


for prec, atoms, T in keys:
    Tp = T // 2
    loc, il, m0 = (rounds(t, prec, atoms, T) for t in ("1p-loc", "1p-il", "1p-m0"))
    L, I, R = (rounds(t, prec, atoms, Tp) for t in ("2p-L", "2p-I", "2p-R"))
    print(f"| {prec} | {atoms} | {T} | {ratio(il, loc, lambda a, b: a / b - 1)} | {ratio(m0, loc, lambda a, b: a / b - 1)} | "
          f"{ratio(L, loc, lambda a, b: 1 - (a / 2) / b)} | {ratio(L, I, lambda a, b: 1 - a / b)} | "
          f"{ratio(R, L, lambda a, b: a / b - 1)} |")

if regs:
    print("\n## Page placement per region (part P, fraction of pages per node; rank 0 of a pair)\n")
    print("| case | prec | atoms | process total GB per node | arena | graph | geom | tables |")
    print("|---|---|---:|---|---|---|---|---|")
    for k in sorted(regs):
        if k[4] != 0:
            continue
        rg, tot = regs[k]
        rg = rg or {}

        def cell(n):
            d = rg.get(n)
            return "" if not d else f"{d['GB']:.2f} GB: " + " ".join(f"{a}={b}" for a, b in d.items() if a != "GB")
        print(f"| {k[0]} t{k[3]} | {k[1]} | {k[2]} | {tot} | {cell('arena')} | {cell('graph')} | {cell('geom')} | {cell('tables')} |")

if prof:
    print("\n## Per-op profile (part P, median ms; ops and stages above 2% of the call)\n")
    for prec in ("fp64", "fp32"):
        for atoms in sorted({k[2] for k in prof}):
            cols = [(t, T) for t, T in (("P-1p-loc", 72), ("P-1p-il", 72), ("P-2p-L", 36), ("P-2p-I", 36))
                    if prof.get((t, prec, atoms, T, 0))]
            if not cols:
                continue
            ps = [prof[(t, prec, atoms, T, 0)] for t, T in cols]
            tot = ps[0]["total"]
            names = [n for n in ps[0] if n != "total" and ps[0][n] > 0.02 * tot]
            names.sort(key=lambda n: -ps[0][n])
            print(f"\n{prec} {atoms} atoms\n")
            print("| op | " + " | ".join(f"{t} t{T}" for t, T in cols) + " | 2p-I / 2p-L |")
            print("|---|" + "---:|" * (len(cols) + 1))
            for n in names + ["total"]:
                vals = [p.get(n, 0) for p in ps]
                rr = ""
                if len(cols) == 4 and vals[2]:
                    rr = f"{100 * (vals[3] / vals[2] - 1):+.1f}%"
                print(f"| {n} | " + " | ".join(f"{v:.1f}" for v in vals) + f" | {rr} |")
