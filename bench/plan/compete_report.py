"""Tables of the competitor matrix: ``python -m bench.plan.compete_report [dir] > tables.md``.

Reads ``<row>-<package>.jsonl`` of ``bench/baselines/compete-2026-11`` (the last record of a case wins) and prints one
markdown table per metric: TurboMACE against each competitor, atom-steps/s (ms per call) and the ratio. ``prev-*``
subdirectories (earlier TurboMACE builds) are read only for the before/after table.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from bench.plan.records import read_jsonl

STORE = Path(os.environ.get("TM_DATA_STORE") or Path(__file__).resolve().parents[3] / "TurboMACE-data-store")
D = Path(sys.argv[1]) if len(sys.argv) > 1 else STORE / "bench" / "baselines" / "compete-2026-11"
COMP_GRAPH = ["mt-cueq13", "mt-oeq"]
COMP_ASE = ["sx012-cap", "sx012-thr"]


def load(d):
    out = {}
    for f in sorted(Path(d).glob("*.jsonl")):
        for r in read_jsonl(f):
            if r.get("provenance", {}).get("summary"):
                key = (r["row"], r["package"], r["precision"], "summary", 0, 0)
            else:
                key = (r["row"], r["package"], r["precision"], r.get("scope"), r["atoms"], r.get("batch", 1))
            out[key] = r
    return out


def cell(r, ms=True):
    if r is None:
        return ""
    if r["status"] != "ok":
        return r["status"]
    m = r["metric"]
    fid = (r.get("fidelity") or {}).get("ok")
    s = f"{m['atom_steps_per_s']:.3g}"
    if ms and m.get("ms_per_call"):
        s += f" ({m['ms_per_call']:.3g} ms)"
    if fid is False:
        s += " FID!"
    return s


def val(r):
    return r["metric"]["atom_steps_per_s"] if r and r["status"] == "ok" and r["metric"].get("atom_steps_per_s") else None


def ratio(a, b):
    return f"{a / b:.2f}x" if a and b else ""


def rows_of(R, row, pkgs, prec):
    return sorted({k[4] for k in R if k[0] == row and k[1] in pkgs and k[2] == prec and k[3] != "summary"})


def throughput(R, row, title, prec):
    sizes = rows_of(R, row, ["tm"] + COMP_GRAPH + COMP_ASE, prec)
    print(f"\n### {title}, {prec}: atom-steps/s (ms per call); FID! = failed the fidelity gate\n")
    print("| atoms | tm graph | tm e2e | mt-cueq13 graph | mt-oeq graph | mt-cueq13 ase | mt-oeq ase | sx012-cap ase | sx012-thr ase | tm graph / best graph competitor | tm e2e / best ASE-scope competitor |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for n in sizes:
        g = R.get((row, "tm", prec, "graph", n, 1))
        e = R.get((row, "tm", prec, "e2e", n, 1))
        c1 = R.get((row, "mt-cueq13", prec, "graph", n, 1))
        c2 = R.get((row, "mt-oeq", prec, "graph", n, 1))
        s1 = R.get((row, "sx012-cap", prec, "ase", n, 1))
        s2 = R.get((row, "sx012-thr", prec, "ase", n, 1))
        bg = max([v for v in (val(c1), val(c2)) if v], default=None)
        a1 = R.get((row, "mt-cueq13", prec, "ase", n, 1))
        a2 = R.get((row, "mt-oeq", prec, "ase", n, 1))
        bs = max([v for v in (val(s1), val(s2), val(a1), val(a2)) if v], default=None)
        print(f"| {n} | {cell(g)} | {cell(e)} | {cell(c1)} | {cell(c2)} | {cell(a1)} | {cell(a2)} | {cell(s1)} | {cell(s2)} | {ratio(val(g), bg)} | {ratio(val(e), bs)} |")


def batching(R, prec):
    sizes = sorted({k[4] for k in R if k[0] == "B1" and k[2] == prec})
    batches = sorted({k[5] for k in R if k[0] == "B1" and k[2] == prec})
    for n in sizes:
        print(f"\n### B1 batching, {n} atoms per structure, {prec}: atom-steps/s (ms per call)\n")
        print("| batch | tm graph | mt-cueq13 graph | mt-oeq graph | sx012-cap ase (serial) | tm / best graph competitor | tm / sx |")
        print("|---|---|---|---|---|---|---|")
        for b in batches:
            t = R.get(("B1", "tm", prec, "graph", n, b))
            c1 = R.get(("B1", "mt-cueq13", prec, "graph", n, b))
            c2 = R.get(("B1", "mt-oeq", prec, "graph", n, b))
            s = R.get(("B1", "sx012-cap", prec, "ase", n, b))
            if not any((t, c1, c2, s)):
                continue
            bg = max([v for v in (val(c1), val(c2)) if v], default=None)
            print(f"| {b} | {cell(t)} | {cell(c1)} | {cell(c2)} | {cell(s)} | {ratio(val(t), bg)} | {ratio(val(t), val(s))} |")


def capacity():
    print("\n### Capacity: largest system completing the requested workload, with energy, forces and stress\n")
    print("| row | package | precision | workload | max atoms | ms/EFS call at max | peak device MB | bytes/atom (device peak / atoms) |")
    print("|---|---|---|---|---|---|---|---|")
    allr = []
    for f in sorted(Path(D).glob("C*.jsonl")):
        allr += list(read_jsonl(f))
    cases = {}
    for r in allr:
        prov = r.get("provenance", {})
        workload = f"MD steps × {prov['md_steps']}" if prov.get("md_steps") else f"jittered calls × {prov.get('calls', 3)}"
        key = (r["row"], r["package"], r["precision"], workload)
        cases.setdefault(key, []).append(r)
    for k, rs in sorted(cases.items()):
        prefix = "| " + " | ".join(k)
        summary = rs[-1] if rs[-1].get("provenance", {}).get("summary") else None
        oks = [r for r in rs if r["status"] == "ok" and not r.get("provenance", {}).get("summary")]
        mx = summary["metric"]["max_atoms"] if summary and summary["status"] == "ok" else None
        if mx is None:
            label = "inconclusive" if summary else "no summary"
            last_ok = summary["metric"].get("last_ok_atoms") if summary else None
            if last_ok:
                label += f" (last pass {last_ok:,})"
            print(f"{prefix} | {label} | | | |")
            continue
        last = next((r for r in reversed(oks) if r["atoms"] == mx), None)
        ms = last["metric"].get("ms_per_call") if last else None
        pm = last["metric"].get("peak_mem_mb") if last else None
        bpa = (pm * 2**20 / last["atoms"]) if last and pm else None
        print(f"{prefix} | {mx:,} | {ms and round(ms)} | {pm and round(pm)} | {bpa and round(bpa)} |")


def first_call(R):
    print("\n### First call (setup + first E/F/S call), seconds, from the T1 records\n")
    print("| atoms | prec | tm setup / first | mt-cueq13 | mt-oeq | sx012-cap |")
    print("|---|---|---|---|---|---|")
    for prec in ("fp32", "fp64"):
        for n in rows_of(R, "T1", ["tm"], prec):
            def fc(pkg, scope):
                r = R.get(("T1", pkg, prec, scope, n, 1))
                return f"{r.get('setup_s', 0):.1f} / {r.get('first_call_s', 0):.1f}" if r and r["status"] == "ok" and "first_call_s" in r else ""
            print(f"| {n} | {prec} | {fc('tm', 'graph')} | {fc('mt-cueq13', 'graph')} | {fc('mt-oeq', 'graph')} | {fc('sx012-cap', 'ase')} |")


def drivers():
    print("\n### D1 / D4 driver rows (TurboMACE against torch-sim)\n")
    print("| row | package | case | metric | status |")
    print("|---|---|---|---|---|")
    for f in sorted(Path(D).glob("D*.jsonl")):
        for r in read_jsonl(f):
            m = r.get("metric") or {}
            v = r.get("variant") or {}
            key = {k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in m if k in (
                "atom_steps_per_s", "wall_s", "ms_per_step", "ms_per_call", "gpu_util_pct", "evals_per_structure", "structures_per_s", "ns_per_day", "rebuild_frac")}
            print(f"| {r['row']} | {r['package']} | {r['atoms']} atoms {v} | {key} | {r['status']} {r.get('reason', '')[:80]} |")


def torchsim_batching(R):
    """torch-sim (mace-torch MaceModel) and torch-sim driving TurboMACE, from the plan's P2 rows (A100-80, 7 Nov, earlier TurboMACE build)."""
    P = Path(D).parents[0] / "plan-2026-11"
    old = {}
    for pkg in ("ts-mt", "ts-tm"):
        f = P / f"P2-{pkg}.jsonl"
        if f.exists():
            for r in read_jsonl(f):
                old[(pkg, r["precision"], r["atoms"], r.get("batch", 1))] = r
    print("\n### torch-sim batching, fp32 (plan rows P2, torch-sim 0.6.2; ts-tm drives an earlier TurboMACE build, so compare ts-mt with tm)\n")
    print("| atoms | batch | tm graph (now) | ts-mt (torch-sim + mace-torch e3nn) | ts-tm (torch-sim + earlier TurboMACE) | tm / ts-mt |")
    print("|---|---|---|---|---|---|")
    for n in (60, 180):
        for b in sorted({k[3] for k in old if k[2] == n}):
            t = R.get(("B1", "tm", "fp32", "graph", n, b))
            a = old.get(("ts-mt", "fp32", n, b))
            c = old.get(("ts-tm", "fp32", n, b))
            print(f"| {n} | {b} | {cell(t)} | {cell(a)} | {cell(c)} | {ratio(val(t), val(a))} |")


def before_after():
    old = load(D / "prev-tm-2026-11-06")
    new = load(D)
    print("\n### TurboMACE before (6 Nov build, before #71-#88) and after (main 6f4caaf), atom-steps/s\n")
    print("| row | scope | prec | atoms | batch | before | after | after / before |")
    print("|---|---|---|---|---|---|---|---|")
    for k in sorted(old):
        if k[1] != "tm" or k[3] == "summary" or k not in new:
            continue
        a, b = val(old[k]), val(new[k])
        if a and b:
            print(f"| {k[0]} | {k[3]} | {k[2]} | {k[4]} | {k[5]} | {a:.3g} | {b:.3g} | {b / a:.2f}x |")


if __name__ == "__main__":
    R = load(D)
    for prec in ("fp32", "fp64"):
        throughput(R, "T1", "T1 OMAT-0 medium on SrTiO3", prec)
    for prec in ("fp32", "fp64"):
        throughput(R, "T2", "T2 MPA-0 medium on water", prec)
    for prec in ("fp32", "fp64"):
        batching(R, prec)
    capacity()
    first_call(R)
    drivers()
    torchsim_batching(R)
    before_after()
