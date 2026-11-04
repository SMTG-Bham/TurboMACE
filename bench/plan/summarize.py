"""Markdown tables from bench/baselines/plan-2026-11/*.jsonl: python -m bench.plan.summarize [row ...]
Rows with a dedicated table: S1 (speed-up/efficiency), F3 (ablations), K9 (ISA), U1 (setup), D1 (MD), P1/P6 CPU (IceLake).
Later records replace earlier ones with the same key (reruns are appended to the same files)."""
import glob, json, sys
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
    if not recs or row in ("D1", "D2", "D3", "D4", "D5", "U2", "F1"):
        continue
    print(f"\n### {row}\n")


def load(row):
    return [json.loads(l) for f in sorted(glob.glob(str(D / f"{row}-*.jsonl"))) for l in open(f) if l.strip()]


def latest(recs, key):
    d = {}
    for r in recs: d[key(r)] = r
    return list(d.values())


def cell(r, unit="atom_steps_per_s"):
    if r is None: return ""
    if r["status"] != "ok": return f"{r['status']}: {r['reason'][:60]}"
    m = r["metric"]; f = (r.get("fidelity") or {})
    s = f"{m['atom_steps_per_s']:.3g} ({m['ms_per_call']:.3g} ms)"
    return s + (" FID!" if f.get("ok") is False else "")


def generic(row, device=None):
    recs = load(row)
    if not device:
        for dv in sorted({r["device"] for r in recs}): generic(row, dv)
        return
    recs = [r for r in recs if r["device"] == device]
    if not recs: return
    kf = lambda r: (r["package"], r["precision"], r["scope"], r["model"], r["structure"], r["atoms"], r["batch"], r["outputs"], r["device"], r.get("threads"))
    recs = latest(recs, kf)
    print(f"\n### {row}{' ' + device if device else ''}\n")
    cols = sorted({(r["package"], r["precision"], r["scope"]) for r in recs})
    keyf = lambda r: (r["model"], r["structure"], r["atoms"], r["batch"], r["outputs"])
    keys = sorted({keyf(r) for r in recs}, key=lambda k: (k[0], k[1], k[4], k[3], k[2]))
    print("| model | struct | atoms | batch | out | " + " | ".join("/".join(c) for c in cols) + " |")
    print("|" + "---|" * (5 + len(cols)))
    for k in keys:
        cells = [cell(next((r for r in recs if keyf(r) == k and (r["package"], r["precision"], r["scope"]) == c), None)) for c in cols]
        print("| " + " | ".join(map(str, k)) + " | " + " | ".join(cells) + " |")


def s1():
    recs = latest([r for r in load("S1") if r["device"] == "IceLake"], lambda r: (r["package"], r["precision"], r["atoms"], r["threads"]))
    if not recs: return
    ths = sorted({r["threads"] for r in recs})
    print("\n### S1 strong scaling (atom-steps/s; speed-up vs 1 thread and efficiency at the largest thread count run)\n")
    print("| atoms | prec | package | " + " | ".join(map(str, ths)) + " | speed-up | efficiency |")
    print("|" + "---|" * (6 + len(ths)))
    for n in sorted({r["atoms"] for r in recs}):
        for pr in ("fp64", "fp32"):
            for p in ("tm", "sx-thr", "mt"):
                rs = {r["threads"]: r for r in recs if r["atoms"] == n and r["precision"] == pr and r["package"] == p}
                if not rs: continue
                v = {t: r["metric"]["atom_steps_per_s"] for t, r in rs.items() if r["status"] == "ok"}
                cs = [f"{v[t]:.0f}" if t in v else (rs[t]["status"] if t in rs else "not run") for t in ths]
                if 1 in v and v:
                    tm_ = max(v); sp = v[tm_] / v[1]; ex = f"{sp:.1f} (@{tm_})", f"{100 * sp / tm_:.0f}%"
                else:
                    ex = ("", "")
                print(f"| {n} | {pr} | {p} | " + " | ".join(cs) + f" | {ex[0]} | {ex[1]} |")


def f3():
    recs = [r for r in load("F3") if r["device"] == "IceLake"]
    if not recs: return
    print("\n### F3 ablations (tm, 16 threads, ms/call; default = mean of the two DEFAULT runs; ratio = off / default)\n")
    for m in sorted({r["model"] for r in recs}):
        for pr in ("fp64", "fp32"):
            rs = [r for r in recs if r["model"] == m and r["precision"] == pr]
            if not rs: continue
            # only the latest campaign: records with tag from the last date block
            dflt = [r for r in rs if r["tag"] == "DEFAULT" and r["status"] == "ok"][-2:]
            if not dflt:
                print(f"- {m} {pr}: " + "; ".join(sorted({f"{r['status']} {r['reason'][:70]}" for r in rs}))); continue
            base = sum(r["metric"]["ms_per_call"] for r in dflt) / len(dflt)
            runs = ", ".join("%.1f" % r["metric"]["ms_per_call"] for r in dflt)
            print(f"- {m} {pr} ({rs[-1]['atoms']} atoms, default {base:.1f} ms, runs {runs}): ", end="")
            out = []
            seen = {}
            for r in rs:
                if r["tag"] != "DEFAULT": seen[r["tag"]] = r
            for t, r in seen.items():
                out.append(f"{t} {r['metric']['ms_per_call']:.1f} ({r['metric']['ms_per_call'] / base:.2f}x)" if r["status"] == "ok" else f"{t} {r['status']}")
            print(", ".join(out))


def k9():
    recs = latest([r for r in load("K9") if r["device"] == "IceLake"], lambda r: (r["model"], r["precision"], r["atoms"], r["tag"]))
    if not recs: return
    print("\n### K9 ISA levels (tm, 16 threads, ase scope, ms/call)\n")
    isas = ["base", "v3", "v4", "auto"]
    print("| model | atoms | prec | " + " | ".join(isas) + " |"); print("|" + "---|" * (3 + len(isas)))
    for k in sorted({(r["model"], r["atoms"], r["precision"]) for r in recs}):
        cs = []
        for i in isas:
            r = next((r for r in recs if (r["model"], r["atoms"], r["precision"]) == k and r["tag"] == f"isa={i}"), None)
            cs.append("" if r is None else f"{r['metric']['ms_per_call']:.1f}" if r["status"] == "ok" else f"{r['status']}")
        print(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(cs) + " |")


def u1():
    recs = [r for r in load("U1") if r["device"] == "IceLake" and "run2" in r["tag"]] or []
    if not recs: return
    print("\n### U1 setup, OMAT-0 (s; fresh process each; run 2)\n")
    print("| package | prec | tag | import | export | load | first call | to first call | RSS MB |"); print("|" + "---|" * 9)
    for r in recs:
        s = r["provenance"].get("setup", {}); m = r["metric"]
        g = lambda k: f"{s[k]:.1f}" if k in s else ""
        print(f"| {r['package']} | {r['precision']} | {r['tag']} | {g('import_s')} | {g('export_s')} | {g('load_s')} | {g('first_call_s')} | {g('total_to_first_call_s')} | {m.get('peak_rss_mb', 0):.0f} |"
              if r["status"] == "ok" else f"| {r['package']} | {r['precision']} | {r['tag']} | {r['status']}: {r['reason'][:80]} |||||||")


def d1():
    recs = latest([r for r in load("D1") if "driver" in r], lambda r: (r["driver"], r["ensemble"], r["precision"], r["atoms"]))
    if not recs: return
    print("\n### D1 MD throughput (IceLake, 16 threads, 1000 atoms SrTiO3, OMAT-0, dt 1 fs, skin 0.5 A)\n")
    print("| ensemble | prec | driver | ms/step | atom-steps/s | ns/day | rebuilds (2N steps) | note |"); print("|" + "---|" * 8)
    for r in sorted(recs, key=lambda r: (r["ensemble"], r["precision"], r["driver"])):
        m = r["metric"]
        print(f"| {r['ensemble']} | {r['precision']} | {r['driver']} | {m['ms_per_step']:.1f} | {m['atom_steps_per_s']:.0f} | {m['ns_per_day']:.3f} | {m.get('rebuilds_2N', '')} | |"
              if r["status"] == "ok" else f"| {r['ensemble']} | {r['precision']} | {r['driver']} | {r['status']}: {r['reason'][:80]} ||||||")


if __name__ == "__main__":
    rows = sys.argv[1:] or ["P1", "P3", "P4", "P2", "P5", "P6", "S1", "F3", "K9", "U1", "D1"]
    for row in rows:
        {"S1": s1, "F3": f3, "K9": k9, "U1": u1, "D1": d1}.get(row, lambda: generic(row))()
if any(r in ("D1", "D2", "D3", "D4", "D5", "U2", "F1") for r in rows):
    from bench.plan.summarize_g1 import run
    run([r for r in rows if r in ("D1", "D2", "D3", "D4", "D5", "U2", "F1")])
