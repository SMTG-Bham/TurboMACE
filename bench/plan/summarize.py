"""Markdown tables from bench/baselines/plan-2026-11/*.jsonl: python -m bench.plan.summarize [row ...]"""
import glob, json, sys
from collections import defaultdict
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "baselines" / "plan-2026-11"
rows = sys.argv[1:] or ["P1", "P3", "P4", "P2", "P5", "P6"]
for row in rows:
    recs = [json.loads(l) for f in sorted(glob.glob(str(D / f"{row}-*.jsonl"))) for l in open(f)]
    if not recs or row in ("D1", "D2", "D3", "D4", "D5", "U2", "F1"):
        continue
    print(f"\n### {row}\n")
    cols = sorted({(r["package"], r["precision"], r["scope"]) for r in recs})
    keyf = lambda r: (r["model"], r["structure"], r["atoms"], r["batch"], r["outputs"])
    keys = sorted({keyf(r) for r in recs}, key=lambda k: (k[0], k[4], k[3], k[2]))
    print("| model | struct | atoms | batch | out | " + " | ".join("/".join(c) for c in cols) + " |")
    print("|" + "---|" * (5 + len(cols)))
    for k in keys:
        cells = []
        for c in cols:
            r = next((r for r in recs if keyf(r) == k and (r["package"], r["precision"], r["scope"]) == c), None)
            if r is None:
                cells.append("")
            elif r["status"] == "ok":
                m = r["metric"]; f = (r.get("fidelity") or {})
                s = f"{m['atom_steps_per_s']:.3g} ({m['ms_per_call']:.3g} ms)"
                if f.get("ok") is False:
                    s += " FID!"
                cells.append(s)
            else:
                cells.append(f"{r['status']}: {r['reason'][:50]}")
        print("| " + " | ".join(map(str, k)) + " | " + " | ".join(cells) + " |")
if any(r in ("D1", "D2", "D3", "D4", "D5", "U2", "F1") for r in rows):
    from bench.plan.summarize_g1 import run
    run([r for r in rows if r in ("D1", "D2", "D3", "D4", "D5", "U2", "F1")])
