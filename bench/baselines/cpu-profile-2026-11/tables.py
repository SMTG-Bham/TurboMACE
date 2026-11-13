#!/usr/bin/env python
"""Markdown tables from profile_cases.py output ("PROF <json>" lines): python tables.py <file>... > tables.md"""
import json
import sys


def load(paths):
    rows = []
    for path in paths:
        for line in open(path):
            if line.startswith("PROF "):
                rows.append(json.loads(line[5:]))
    return rows


def by_name(q):
    out = {}
    for op in q["ops"]:
        out[f"fwd {op['name']}"] = out.get(f"fwd {op['name']}", 0.0) + op["forward_ms"]
        out[f"bwd {op['name']}"] = out.get(f"bwd {op['name']}", 0.0) + op["backward_ms"]
    return out


def main():
    rows = load(sys.argv[1:])
    main_rows = [r for r in rows if r["tag"] == "main"]
    pc_rows = {(r["precision"], r["threads"], r["atoms"]): r for r in rows if r["tag"] == "profconv"}
    key = lambda r: (r["precision"], r["threads"], r["atoms"])  # noqa: E731
    main_rows.sort(key=key)
    print("## Wall time and coverage (per-call medians)\n")
    print("Unprofiled: median of the timed calls without the record. Profiled wall: the compute_graph call timed in "
          "Python with the record on; engine: the engine's own call time; recorded: sum of stages and ops; "
          "coverage = recorded / profiled wall (median and minimum over the calls).\n")
    print("| case | edges | unprofiled ms | profiled wall ms | engine ms | recorded ms | coverage | min coverage | "
          "recorded/engine | outside engine ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in main_rows:
        q = r["profiled"]
        print(f"| {r['case']} | {r['edges']} | {r['unprofiled']['median_ms']:.3f} | {q['wall_ms']:.3f} | "
              f"{q['engine_ms']:.3f} | {q['recorded_ms']:.3f} | {100 * q['coverage']:.2f}% | "
              f"{100 * q['coverage_min']:.2f}% | {100 * q['engine_coverage']:.3f}% | {q['outside_engine_ms']:.3f} |")
    for prec in ("fp32", "fp64"):
        for thr in sorted({r["threads"] for r in main_rows}):
            sel = [r for r in main_rows if r["precision"] == prec and r["threads"] == thr]
            if not sel:
                continue
            print(f"\n## {prec}, {thr} thread{'s' if thr > 1 else ''}: ms per call (share of the profiled wall)\n")
            print("| stage / op | " + " | ".join(f"{r['atoms']} atoms" for r in sel) + " |")
            print("|---|" + "---:|" * len(sel))
            names = []
            for r in sel:
                for k, v in r["profiled"]["stages_ms"].items():
                    if k not in names and v > 0:
                        names.append(k)
            ops = []
            for r in sel:
                for k in by_name(r["profiled"]):
                    if k not in ops:
                        ops.append(k)
            ops.sort(key=lambda k: -max(by_name(r["profiled"]).get(k, 0) for r in sel))

            def cell(r, v):
                return f"{v:.3f} ({100 * v / r['profiled']['wall_ms']:.1f}%)"
            for k in ops:
                if max(by_name(r["profiled"]).get(k, 0) for r in sel) <= 0:
                    continue
                print(f"| {k} | " + " | ".join(cell(r, by_name(r["profiled"]).get(k, 0)) for r in sel) + " |")
            for k in names:
                print(f"| stage {k} | " + " | ".join(cell(r, r["profiled"]["stages_ms"].get(k, 0)) for r in sel)
                      + " |")
            print("| outside engine (Python, binding, outputs) | " +
                  " | ".join(cell(r, r["profiled"]["outside_engine_ms"]) for r in sel) + " |")
            print("| **profiled wall** | " + " | ".join(f"**{r['profiled']['wall_ms']:.3f}**" for r in sel) + " |")
            print("| first call: graph + prepare (spline tables) | " + " | ".join(
                f"{r['first_call']['stages_ms']['graph']:.3f} + {r['first_call']['stages_ms']['prepare']:.3f}"
                for r in sel) + " |")
    if pc_rows:
        print("\n## Conv split (TURBOMACE_PROFILE_CONV build; ms per call, summed over the conv ops)\n")
        print("The conv's forward and backward in this build against the normal build show how much the per-thread "
              "clocks perturb it; 'clock reads' is their estimated cost, 'other' the rest of the loops' wall time "
              "(idle threads at the end of the loop, scheduling).\n")
        parts = []
        for r in pc_rows.values():
            for p in r["profiled"]["parts"]:
                if p["part"] not in parts:
                    parts.append(p["part"])
        parts.sort()
        sel = [pc_rows[k] for k in sorted(pc_rows)]
        print("| part | " + " | ".join(r["case"] for r in sel) + " |")
        print("|---|" + "---:|" * len(sel))
        normal = {key(r): r for r in main_rows}
        for label, fn in (("conv fwd, normal build", lambda r: by_name(normal[key(r)]["profiled"]).get("fwd conv", 0)
                           if key(r) in normal else float("nan")),
                          ("conv fwd, this build", lambda r: by_name(r["profiled"]).get("fwd conv", 0)),
                          ("conv bwd, normal build", lambda r: by_name(normal[key(r)]["profiled"]).get("bwd conv", 0)
                           if key(r) in normal else float("nan")),
                          ("conv bwd, this build", lambda r: by_name(r["profiled"]).get("bwd conv", 0))):
            print(f"| {label} | " + " | ".join(f"{fn(r):.3f}" for r in sel) + " |")
        for part in parts:
            vals = []
            for r in sel:
                v = sum(p["ms"] for p in r["profiled"]["parts"] if p["part"] == part)
                tot = by_name(r["profiled"]).get("fwd conv" if "fwd" in part else "bwd conv", 0)
                vals.append(f"{v:.3f} ({100 * v / tot:.1f}%)" if tot else f"{v:.3f}")
            print(f"| {part} | " + " | ".join(vals) + " |")


if __name__ == "__main__":
    main()
