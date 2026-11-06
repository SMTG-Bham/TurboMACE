"""ab.py OUTER CALLS INNER spec... (spec = model:dev:prec:n). Per outer round: one opt-base process ('x') and one
worktree process alternating TM_NL_FUSE off/on in INNER rounds of CALLS calls."""
import os, sys
AFF = os.sched_getaffinity(0)
print("affinity", len(AFF), flush=True)
import subprocess, numpy as np, collections
WT = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-nonlinear"
BASE = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-base"
RUN = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/wt_run.sh"
B1 = WT + "/build/nl/bench1.py"
outer, calls, inner = int(sys.argv[1]), sys.argv[2], sys.argv[3]
specs = sys.argv[4:]
wtv = os.environ.get("WTV", "off,on")
res = collections.defaultdict(list)
for r in range(outer):
    for sp in specs:
        m, dev, prec, n = sp.rsplit(":", 3)
        for wt, vs in ((BASE, "x"), (WT, wtv)):
            env = dict(os.environ); env.pop("TM_NL_FUSE", None)
            out = subprocess.run(["bash", RUN, wt, "python", B1, m, dev, prec, n, calls, inner, vs], env=env, preexec_fn=lambda: os.sched_setaffinity(0, AFF),
                                 capture_output=True, text=True)
            lines = [l.split() for l in out.stdout.splitlines() if l.startswith("RESULT")]
            aff = [l for l in out.stdout.splitlines() if l.startswith("AFF")]
            print(sp, wt[-12:], aff, flush=True)
            if not lines: print("FAIL", sp, wt, out.stderr[-1500:], flush=True)
            for l in lines:
                v = "base" if wt == BASE else ("wt" if l[1] == "x" else l[1])
                res[(sp, v)] += [float(x) for x in l[4:]]
                print(f"outer {r} {sp} {v} med {l[2]} min {l[3]} rounds {' '.join(l[4:])}", flush=True)
print("SUMMARY median of round medians (min round)")
for sp in specs:
    row = [f"{v} {np.median(res[(sp, v)]):8.3f} ({min(res[(sp, v)]):8.3f})" for v in ["base", "wt"] + wtv.split(",") if res[(sp, v)]]
    print(f"{sp.split('/')[-1]:32s} " + " | ".join(row), flush=True)
