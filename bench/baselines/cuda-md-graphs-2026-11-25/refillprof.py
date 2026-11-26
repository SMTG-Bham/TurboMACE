"""#503 refill-step profile of batched relaxation: host time of each part of a refill window (A100-80, OMAT-0 medium,
relax_set(256), ExpCell, fmax 0.05). Wraps the driver's refill pieces with perf_counter timers (host time; the GPU is
idle in a refill window, so host time is the window) and the evaluations that follow a refill or a rebuild with CUDA
synchronisation at their end (the eager first call of a new list, the second call that captures).

  refillprof.py OPT PREC STEPS
Prints 'PROF_JSON {...}': medians (ms) and counts per part."""
import json, os, sys, time
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch
import turbomace
import turbomace.relax.driver as drv
import turbomace._evaluation as ev
from bench.plan.drv import relax_set
from turbomace.relax import FIRE, LBFGS, ExpCell, Relaxation

opt, prec, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
T = {}


def timed(name, fn):
    def w(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T.setdefault(name, []).append(1e3 * (time.perf_counter() - t0))
    return w


for name in ("_stash", "_merge", "_harvest", "_flush"):
    setattr(drv, name, timed(name, getattr(drv, name)))
drv._BatchedRelaxRun.admit = timed("admit", drv._BatchedRelaxRun.admit)
drv._Batch.__init__ = timed("new_batch", drv._Batch.__init__)
import turbomace._driver_graph as dg
ev.build_graph = timed("build_graph", ev.build_graph)
ev.graph_inputs = timed("graph_inputs", ev.graph_inputs)
real_eval = ev.BatchedEvaluator.evaluate
since = {"n": 99}


def evaluate(self, batch, *a, rebuild, **k):
    fresh = rebuild or batch.nl is None
    since["n"] = 0 if fresh else since["n"] + 1
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = real_eval(self, batch, *a, rebuild=rebuild, **k)
    torch.cuda.synchronize()
    tag = {0: "eval_first", 1: "eval_second"}.get(since["n"], "eval_replay")
    T.setdefault(tag, []).append(1e3 * (time.perf_counter() - t0))
    return out


ev.BatchedEvaluator.evaluate = evaluate
tm = turbomace.load(os.environ["TM_OMAT_TMACE"], device="cuda", precision=prec)
real_ct = tm.compute_torch


def compute_torch(*a, **k):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = real_ct(*a, **k)
    torch.cuda.synchronize()
    tag = {0: "engine_first", 1: "engine_second"}.get(since["n"], "engine_replay")
    T.setdefault(tag, []).append(1e3 * (time.perf_counter() - t0))
    return out


tm.compute_torch = compute_torch
structs = relax_set(256)
Relaxation(tm, optimizer=FIRE(), cell=ExpCell()).run(structs[:64], fmax=0.05, steps=50)
T.clear()
ma = int(os.environ["MAXATOMS"]) if os.environ.get("MAXATOMS") else None
rx = Relaxation(tm, optimizer={"fire": FIRE, "lbfgs": LBFGS}[opt](), cell=ExpCell(), max_atoms=ma)
t0 = time.perf_counter()
res, st = rx.run(structs, fmax=0.05, steps=steps, return_stats=True)
wall = time.perf_counter() - t0
out = dict(opt=opt, prec=prec, max_atoms=ma, wall_s=round(wall, 3), steps=int(st.steps), refills=int(st.refills),
           rebuilds=int(st.rebuilds), env={k: v for k, v in os.environ.items() if k.startswith("TM_G")},
           parts={k: dict(n=len(v), median_ms=round(float(np.median(v)), 3), total_ms=round(float(np.sum(v)), 1))
                  for k, v in sorted(T.items())}, host=os.uname().nodename, torch=torch.__version__)
print("PROF_JSON " + json.dumps(out), flush=True)
