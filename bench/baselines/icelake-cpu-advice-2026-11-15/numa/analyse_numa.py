"""Tables of numa.sbatch (#318 round 2) from the CASE lines of numa_case.py.  Usage: analyse_numa.py numa.jsonl"""
import json
import statistics as st
import sys

rows = {}
for line in open(sys.argv[1]):
    if not line.startswith("CASE "):
        continue
    r = json.loads(line[5:])
    rows.setdefault((r["tag"], r["precision"], r["atoms"], r["threads"]), []).append(r["unprofiled"]["median_ms"])


def med(k):
    return st.median(rows[k]) if k in rows else None


def rng(k):
    return f"{min(rows[k]):.1f}-{max(rows[k]):.1f}"


print("## One process over both sockets: variant against local first touch, 72 threads (and the split at 64)\n")
print("| prec | atoms | thr | variant | ms (round range) | reference | ms (round range) | change |")
print("|---|---:|---:|---|---|---|---|---:|")
for prec in ("fp64", "fp32"):
    for n in (1080, 10985, 98415):
        for var, ref, t in (("1p-off-72", "1p-loc-72", 72), ("1p-off-64", "1p-loc-64", 64), ("1p-il", "1p-loc-72", 72),
                            ("1p-m0", "1p-loc-72", 72)):
            a, b = (var, prec, n, t), (ref, prec, n, t)
            if a in rows and b in rows:
                print(f"| {prec} | {n} | {t} | {var} | {med(a):.1f} ({rng(a)}) | {ref} | {med(b):.1f} ({rng(b)}) | "
                      f"{100 * (med(a) / med(b) - 1):+.1f}% |")
print("\n## Two processes, one per socket (36 threads each, each computing the whole structure)\n")
print("Throughput: structures per second of the two processes together against one process with 72 threads.\n")
print("| prec | atoms | memory | ms per call (2p) | ms per call (1p, 72 thr) | throughput 2p / 1p |")
print("|---|---:|---|---|---|---:|")
for prec in ("fp64", "fp32"):
    for n in (10985, 98415):
        one = med(("1p-loc-72", prec, n, 72))
        for tag, label in (("2p-L", "each process on its own node"), ("2p-I", "interleaved")):
            k = (tag, prec, n, 36)
            if k in rows and one:
                print(f"| {prec} | {n} | {label} | {med(k):.1f} ({rng(k)}) | {one:.1f} | {2 * one / med(k):.2f} |")
