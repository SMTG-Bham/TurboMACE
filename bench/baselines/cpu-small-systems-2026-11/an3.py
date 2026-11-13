import json, sys, statistics as st
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for prec in ("fp64","fp32"):
    print(f"### {prec}, 40 atoms, 16 threads, graph, per-process median of 100 calls (ms)\n")
    print("| variant | n | sorted per-process medians | min | median | max |\n|---|---|---|---|---|---|")
    for lab in dict.fromkeys(r["tag"] for r in rows):
        v=sorted(r["unprofiled"]["median_ms"] for r in rows if r["tag"]==lab and r["precision"]==prec)
        if v: print(f"| {lab[2:]} | {len(v)} | {' '.join(f'{x:.2f}' for x in v)} | {v[0]:.3f} | {st.median(v):.3f} | {v[-1]:.3f} |")
    print()
