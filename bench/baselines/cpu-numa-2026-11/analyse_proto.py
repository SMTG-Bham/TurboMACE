#!/usr/bin/env python
"""Tables of a #298 prototype job (CASE lines of numa_case.py): each variant against a reference variant.
Usage: analyse_proto.py file.jsonl"""
import json
import statistics as st
import sys

rows, energy, prof, regs = {}, {}, {}, {}
for line in open(sys.argv[1]):
    if not line.startswith("CASE "):
        continue
    r = json.loads(line[5:])
    k = (r["tag"], r["precision"], r["atoms"], r["threads"])
    rows.setdefault(k, []).append(r["unprofiled"]["median_ms"])
    energy.setdefault(k, set()).add(r.get("energy"))
    if r["tag"].startswith("P-"):
        prof[k] = r.get("ops")
        regs[k] = (r.get("regions"), r.get("numa_gb"))

# (variant, reference, threads)
PAIRS = [(v, "base-loc", 72) for v in ("cand-loc", "stat-loc", "stat-il")] + [("stat-il", "stat-loc", 72)]
PAIRS += [("stat-s1", "base-s1", t) for t in (16, 36)]
PAIRS += [(v, "base-loc", 72) for v in ("bal-loc", "bal-il", "cand-il")] + [("bal-s1", "base-s1", t) for t in (16, 36)]
PAIRS += [(v, "base-s1", t) for v in ("cand-s1",) for t in (16, 36)]
PAIRS += [(v, "base-loc", t) for v in ("split-loc", "split-il") for t in (72, 64)] + [("split-il", "split-loc", 72)]
PAIRS += [("split-s1", "base-s1", t) for t in (16, 36)]
PAIRS += [(v, "base-loc", t) for v in ("ft-loc", "ft-il", "nosplit-loc") for t in (72, 64)]
PAIRS += [("ft-loc", "split-loc", t) for t in (72, 64)] + [("ft-il", "ft-loc", 72)]
PAIRS += [(v, "base-s1", t) for v in ("ft-s1",) for t in (16, 36)]
PAIRS += [("off-loc", "base-loc", t) for t in (72, 64)] + [("cand-loc", "off-loc", t) for t in (72, 64)]
PAIRS += [("cand-loc", "base-loc", 64)] + [("cand-s1", "base-s1", t) for t in (1,)]
PAIRS += [("basb-s1", "base-s1", t) for t in (16, 36)]


def fmt(v):
    return f"{st.median(v):.1f} ({min(v):.1f}-{max(v):.1f})"


print("| prec | atoms | thr | variant | ms (round range) | reference | ms (round range) | change | ranges overlap | energy equal |")
print("|---|---:|---:|---|---:|---|---:|---:|---|---|")
for prec in ("fp64", "fp32"):
    for atoms in sorted({k[2] for k in rows}):
        for v, ref, T in PAIRS:
            a, b = rows.get((v, prec, atoms, T)), rows.get((ref, prec, atoms, T))
            if not a or not b:
                continue
            ch = 100 * (st.median(a) / st.median(b) - 1)
            ov = "yes" if min(a) <= max(b) and min(b) <= max(a) else "no"
            eq = energy[(v, prec, atoms, T)] == energy[(ref, prec, atoms, T)] and len(energy[(v, prec, atoms, T)]) == 1
            print(f"| {prec} | {atoms} | {T} | {v} | {fmt(a)} | {ref} | {fmt(b)} | {ch:+.1f}% | {ov} | {eq} |")

hashes = {}
for line in open(sys.argv[1]):
    if line.startswith("CASE "):
        r = json.loads(line[5:])
        if r.get("hash"):
            hashes.setdefault((r["precision"], r["atoms"], r["threads"]), {})[r["tag"]] = r["hash"]
if hashes:
    print("\n## Byte identity (sha256 of energy, forces, virial, per-atom energies)\n")
    print("| prec | atoms | thr | variants | all equal |")
    print("|---|---:|---:|---|---|")
    for k in sorted(hashes):
        d = hashes[k]
        print(f"| {k[0]} | {k[1]} | {k[2]} | {', '.join(sorted(d))} | {len(set(d.values())) == 1} |")

if regs:
    print("\n## Page placement per region\n")
    for k in sorted(regs):
        rg, tot = regs[k]
        rg = rg or {}
        s = "; ".join(f"{n} {d['GB']:.2f} GB " + " ".join(f"{a}={b}" for a, b in d.items() if a != "GB")
                      for n, d in rg.items() if n != "detail")
        print(f"- {k}: total {tot}; {s}")
if prof:
    print("\n## Profiles (ms)\n")
    for prec in ("fp64", "fp32"):
        for atoms in sorted({k[2] for k in prof}):
            cols = sorted(t for t in {k[0] for k in prof} if (t, prec, atoms, 72) in prof)
            if not cols:
                continue
            ps = [prof[(t, prec, atoms, 72)] for t in cols]
            tot = ps[0]["total"]
            names = sorted((n for n in ps[0] if n != "total" and ps[0][n] > 0.02 * tot), key=lambda n: -ps[0][n])
            print(f"\n{prec} {atoms}\n\n| op | " + " | ".join(cols) + " |\n|---|" + "---:|" * len(cols))
            for n in names + ["total"]:
                print(f"| {n} | " + " | ".join(f"{p.get(n, 0):.1f}" for p in ps) + " |")
