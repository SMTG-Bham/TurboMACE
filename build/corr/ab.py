"""A/B timings in alternating rounds: python ab.py ROUNDS CALLS CASE[,CASE...] VARIANT [VARIANT...]
CASE = model:dev:prec:cells; VARIANT = label=WT[:K=V[:K=V]] (WT 'base' or 'corr')."""
import json, os, subprocess, sys, statistics as st
AFF = os.sched_getaffinity(0)
print("affinity", len(AFF), flush=True)
H = os.path.dirname(os.path.abspath(__file__))
R = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/"
WTS = {"base": R + "opt-base", "corr": R + "opt-corr"}
rounds, calls = int(sys.argv[1]), sys.argv[2]
cases = sys.argv[3].split(",")
variants = []
for v in sys.argv[4:]:
    label, rest = v.split("=", 1)
    parts = rest.split(":")
    env = dict(p.split("=", 1) for p in parts[1:])
    variants.append((label, WTS.get(parts[0], parts[0]), env))
res = {(c, v[0]): [] for c in cases for v in variants}
for r in range(rounds):
    for c in cases:
        model, dev, prec, cells = c.split(":")
        order = variants if r % 2 == 0 else variants[::-1]
        for label, wt, env in order:
            e = dict(os.environ); e.pop("TM_PROFILE", None); e.update(env)
            p = subprocess.run(["bash", R + "tiling/build/wt_run.sh", wt, "python", os.path.join(H, "bench.py"),
                                model, dev, prec, cells, calls], env=e, capture_output=True, text=True,
                               preexec_fn=lambda: os.sched_setaffinity(0, AFF))
            if p.returncode:
                print("FAIL", c, label, p.stderr[-1500:]); continue
            d = json.loads([l for l in p.stdout.splitlines() if l.startswith("{")][-1])
            res[(c, label)].append((st.median(d["ms"]), min(d["ms"]), d["energy"], d["fmax"]))
            print("  run", r, c, label, f"{st.median(d['ms']):.3f}", flush=True)
            if d.get("aff") != 16: print("WARN affinity", d.get("aff"), flush=True)
for c in cases:
    print(f"== {c}")
    b = None
    for label, _, _ in variants:
        x = res[(c, label)]
        if not x: continue
        med = st.median(m for m, _, _, _ in x); mn = min(m for _, m, _, _ in x)
        b = b or med
        print(f"   {label:14s} median {med:9.3f} ms  min {mn:9.3f}  ({100*(med/b-1):+5.1f}%)  runs "
              + " ".join(f"{m:.2f}" for m, _, _, _ in x) + f"  E={x[-1][2]:.10f}")
    sys.stdout.flush()
