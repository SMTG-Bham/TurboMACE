"""Markdown tables from bench/baselines/plan-2026-11/*.jsonl: python -m bench.plan.summarize [row ...]"""
import glob, json, sys
from collections import defaultdict
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "baselines" / "plan-2026-11"
rows = sys.argv[1:] or ["P1", "P3", "P4", "P2", "P5", "P6"]


def ktable(row):
    """Kernel rows K1-K7 (bench/plan/kernels.py): one table per kernel, one row per (config, size, precision), one column per
    package; cell = fwd+bwd us (TFLOP/s, % of the A100 roofline where a FLOP count exists) or the failure status."""
    recs = [json.loads(l) for f in sorted(glob.glob(str(D / f"{row}-*.jsonl"))) for l in open(f)]
    recs = [r for r in recs if r.get("kernel") and not r["kernel"].startswith("call_total")]
    if not recs:
        return
    print(f"\n### {row}\n")
    def col(r):
        p = r["params"]
        c = r["package"]
        if r["package"] == "tm" and row in ("K3", "K7") and p.get("radial"):
            c += f" {p['radial']}" + (f" tol {p['spline_tol']:g}" if p.get("spline_tol") else "")
        return c
    def key(r):
        p = r["params"]
        return (r["kernel"], r["precision"], p.get("variant"), p.get("C"), p.get("lmax"), p.get("corr"), p.get("nb", 8),
                len(p["zs"]) if p.get("zs") else 3, p.get("n"), p.get("r_max", 6.0))
    cols = sorted({col(r) for r in recs}, key=lambda c: (c.split()[0] != "tm", c))
    keys = sorted({key(r) for r in recs}, key=lambda k: tuple(str(x) for x in k[:2]) + k[2:3] + tuple(-1 if x is None else x for x in k[3:]))
    kernels = []
    for k in keys:
        if k[0] not in kernels:
            kernels.append(k[0])
    for kern in kernels:
        print(f"\n**{kern}** (fwd+bwd, us; TFLOP/s and % of roofline where counted)\n")
        print("| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | " + " | ".join(cols) + " |")
        print("|" + "---|" * (11 + len(cols)))
        for k in [k for k in keys if k[0] == kern]:
            cells, at, ed = [], "", ""
            for c in cols:
                r = next((r for r in reversed(recs) if key(r) == k and col(r) == c), None)  # a later record (re-run) wins
                if r is None:
                    cells.append("")
                    continue
                at = r["params"].get("atoms") or at
                ed = r["params"].get("edges") or ed
                if r["status"] == "ok":
                    m = r["metric"]
                    t = f"{m['us']:.4g}"
                    if m.get("tflops") and kern == "symcon":
                        t += f" ({m['tflops']:.2f} eff. TF)"
                    elif m.get("tflops"):
                        t += f" ({m['tflops']:.2f} TF" + (f", {m['pct_roofline']:.0f}%" if m.get("pct_roofline") else (f", {m['pct_peak']:.0f}% peak" if m.get("pct_peak") else "")) + ")"
                    cells.append(t)
                else:
                    cells.append(f"{r['status']}" + (": " + r["reason"][:40] if r["status"] != "oom" else ""))
            print("| " + " | ".join(map(str, [k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[9], at, ed])) + " | " + " | ".join(cells) + " |")


for row in rows:
    if row in ("K1", "K2", "K3", "K4", "K5", "K6", "K7"):
        ktable(row)
        continue
    recs = [json.loads(l) for f in sorted(glob.glob(str(D / f"{row}-*.jsonl"))) for l in open(f)]
    if not recs:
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
