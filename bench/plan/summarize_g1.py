"""Tables for the G1 rows (D1-D5, U2, F1): python -m bench.plan.summarize_g1 [row ...]  (also called by summarize.py)"""
import json
import sys

from bench.plan.records import read_jsonl, row_files
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "baselines" / "plan-2026-11"


def load(row):
    out = []
    for f in row_files(D, row):
        if f.name.endswith("-check.jsonl"):
            continue
        out.extend(read_jsonl(f))
    return out


def cell(r, fn):
    if r is None:
        return ""
    if r["status"] != "ok":
        return f"{r['status']}: {(r['reason'] or '')[:40]}"
    s = fn(r)
    f = r.get("fidelity") or {}
    return s + (" FID!" if f.get("ok") is False else "")


def table(title, rows, keys, colf, fn, keyhdr):
    cols = sorted({colf(r) for r in rows})
    ks = sorted({keys(r) for r in rows}, key=lambda k: tuple((0, x, "") if isinstance(x, (int, float)) else (1, 0, str(x)) for x in k))
    print(f"\n### {title}\n")
    print("| " + " | ".join(keyhdr) + " | " + " | ".join(cols) + " |")
    print("|" + "---|" * (len(keyhdr) + len(cols)))
    for k in ks:
        cs = []
        for c in cols:
            r = [x for x in rows if keys(x) == k and colf(x) == c]
            cs.append(cell(r[-1] if r else None, fn))
        print("| " + " | ".join(map(str, k)) + " | " + " | ".join(cs) + " |")


def run(rows):
    for row in rows:
        recs = load(row)
        if not recs:
            continue
        v = lambda r: r.get("variant") or {}
        if row == "D5":
            table("D5 interface overhead, fp32, efs: us per call (atom-steps/s)", recs, lambda r: (r["atoms"],),
                  lambda r: f"{r['package']}/{r['scope']}", lambda r: f"{r['metric']['ms_per_call']*1e3:.0f} ({r['metric']['atom_steps_per_s']:.3g})", ["atoms"])
            base = {r["atoms"]: r["metric"]["ms_per_call"] for r in recs if r["package"] == "tm" and r["scope"] == "graph" and r["status"] == "ok"}
            print("\nOverhead over tm graph (us per call): ")
            cols = sorted({f"{r['package']}/{r['scope']}" for r in recs})
            print("| atoms | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1))
            for n in sorted(base):
                cs = []
                for c in cols:
                    r = [x for x in recs if x["atoms"] == n and f"{x['package']}/{x['scope']}" == c and x["status"] == "ok"]
                    cs.append(f"{(r[-1]['metric']['ms_per_call'] - base[n]) * 1e3:.0f}" if r else "")
                print(f"| {n} | " + " | ".join(cs) + " |")
        elif row == "D1":
            table("D1 MD throughput: atom-steps/s (ms/step, ns/day at dt, rebuild fraction)", recs,
                  lambda r: (v(r)["ensemble"], r["atoms"], r["precision"]), lambda r: r["package"],
                  lambda r: f"{r['metric']['atom_steps_per_s']:.3g} ({r['metric']['ms_per_call']:.3g} ms, {r['metric']['ns_per_day']:.3g} ns/d"
                  + (f", rb {r['metric']['rebuild_fraction']:.3f}" if "rebuild_fraction" in r["metric"] else "") + ")",
                  ["ensemble", "atoms", "prec"])
        elif row == "D2":
            print("\n### D2 MD step breakdown (ms per step; model / neighbour / integrator+other)\n")
            print("| ensemble | atoms | package | total | model | neighbour | integrator+other | note |\n|---|---|---|---|---|---|---|---|")
            for r in sorted(recs, key=lambda r: (v(r)["ensemble"], r["atoms"], r["package"])):
                if r["status"] != "ok":
                    print(f"| {v(r)['ensemble']} | {r['atoms']} | {r['package']} | {r['status']}: {r['reason'][:50]} | | | | |")
                    continue
                b = r["metric"].get("breakdown", {})
                g = lambda k: f"{b[k]:.3g}" if k in b else ""
                print(f"| {v(r)['ensemble']} | {r['atoms']} | {r['package']} | {g('total_ms')} | {g('model_ms') or g('model_forward_ms')} | "
                      f"{g('neighbour_ms') or g('nl_build_ms')} | {g('integrator_other_ms')} | {b.get('note', '')[:60]} |")
        elif row in ("D3", "D4"):
            chk = {}
            f = D / f"{row}-check.jsonl"
            if f.exists():
                for c in read_jsonl(f, skip_blank=False):
                    chk[c["tag"]] = c
            def fn(r):
                m = r["metric"]; c = chk.get(m.get("tag"), {})
                s = f"{m['wall_s']:.3g} s, {m['evals_per_structure']:.1f} calls/struct, {m['structures_per_s']:.3g} str/s"
                if "converged_pct_independent" in c:
                    s += f", conv {c['converged_pct_independent']:.0f}%"
                if "dE_mean" in c:
                    s += f", dE {c['dE_mean']:.1e}/{c['n_other_minimum']} other"
                if m.get("gpu_util_pct") is not None:
                    s += f", util {m['gpu_util_pct']:.0f}%"
                return s
            table(f"{row} relaxation (fp32, fmax per row; wall, calls per structure, structures/s, independent tm-fp64 convergence, "
                  "energy differences to tm)", recs,
                  lambda r: (v(r)["n"], v(r)["fmax"], v(r)["optimizer"], "cell" if v(r)["cell"] else "fixed", v(r).get("policy", "default")),
                  lambda r: r["package"], fn, ["n", "fmax", "optimizer", "cell", "policy"])
        elif row == "U2":
            table("U2 dispersion, fp32, efs: ms per call (overhead over MACE alone)", recs, lambda r: (r["atoms"], r["scope"]),
                  lambda r: v(r).get("name", r["package"]), lambda r: f"{r['metric']['ms_per_call']:.3g}", ["atoms", "scope"])
            print("\nOverhead of the dispersion term, % of the MACE-only call\n")
            names = sorted({v(r).get("name") for r in recs} - {"tm"})
            print("| atoms | scope | " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 2))
            for (n, sc) in sorted({(r["atoms"], r["scope"]) for r in recs}):
                base = [r for r in recs if r["atoms"] == n and r["scope"] == sc and v(r).get("name") == "tm" and r["status"] == "ok"]
                if not base:
                    continue
                b = base[-1]["metric"]["ms_per_call"]
                cs = []
                for nm in names:
                    x = [r for r in recs if r["atoms"] == n and r["scope"] == sc and v(r).get("name") == nm and r["status"] == "ok"]
                    cs.append(f"{100 * (x[-1]['metric']['ms_per_call'] / b - 1):.0f}%" if x else "")
                print(f"| {n} | {sc} | " + " | ".join(cs) + " |")
        elif row == "F1":
            print("\n### F1 accuracy against speed (errors against mace-torch fp64 on the same structure; ms per call)\n")
            print("| atoms | package | prec | variant | ms/call | atom-steps/s | E err (eV/atom) | max F err (eV/A) | max S err | status |\n|---|---|---|---|---|---|---|---|---|---|")
            for r in sorted(recs, key=lambda r: (r["atoms"], r["package"], r["precision"], json.dumps(v(r)))):
                m = r.get("metric") or {}; f = r.get("fidelity") or {}
                g = lambda x: f"{x:.2e}" if isinstance(x, float) else ""
                print(f"| {r['atoms']} | {r['package']} | {r['precision']} | {json.dumps(v(r))} | {m.get('ms_per_call', 0):.3g} | "
                      f"{m.get('atom_steps_per_s', 0):.3g} | {g(f.get('E'))} | {g(f.get('F'))} | {g(f.get('S'))} | {r['status']} {r['reason'][:40]} |")


if __name__ == "__main__":
    run(sys.argv[1:] or ["D1", "D2", "D3", "D4", "D5", "U2", "F1"])
