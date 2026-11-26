"""tcall.py MODEL N PREC [CALLS]: wall time of compute() (forces, stress, a new neighbour list per call, positions jittered)
on rattled SrTiO3 of >= N atoms; MODEL a .tmace file. Prints 'TC_JSON {...}' (median and calls); KPROF=1 adds a kernel
profile of one more call (prof.py's) to RAW/kp-<TAG>.json and prints its top kernels."""
import os, sys, time, json, statistics
sys.path.insert(0, os.environ.get("W", "."))
import numpy as np, torch, turbomace
from bench.plan import probe
model, n, prec = sys.argv[1], int(sys.argv[2]), sys.argv[3]
calls = int(sys.argv[4]) if len(sys.argv) > 4 else 5
at = probe.perovskite(n)
tm = turbomace.load(model, device="cuda", precision=prec, spline_tol=1e-7)
rng = np.random.default_rng(0)
def call(j=True):
    if j:
        at.positions += 0.002 * rng.normal(size=at.positions.shape)
    return tm.compute(at, forces=True, stress=True, max_atoms=len(at))
t0 = time.perf_counter(); call(False); torch.cuda.synchronize(); first = time.perf_counter() - t0
for _ in range(int(os.environ.get("WARM", "2"))):
    call(); torch.cuda.synchronize()
ts = []
for _ in range(calls):
    torch.cuda.synchronize(); t0 = time.perf_counter(); r = call(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
out = dict(model=os.path.basename(model), atoms=len(at), prec=prec, tag=os.environ.get("TAG", ""), first_s=first,
           calls_s=[round(x, 5) for x in ts], med_s=statistics.median(ts),
           e=float(np.sum(r["energy"])), fabs=float(np.abs(r["forces"]).sum()))
print("TC_JSON " + json.dumps(out), flush=True)
if os.environ.get("KPROF") == "1":
    import importlib.util
    spec = importlib.util.spec_from_file_location("prof", os.path.join(os.path.dirname(os.path.abspath(__file__)), "prof.py"))
    prof = importlib.util.module_from_spec(spec); spec.loader.exec_module(prof)
    kp = prof.kprof(lambda: call())
    raw = os.environ.get("RAW", ".")
    json.dump(dict(meta=out, **kp), open(f"{raw}/kp-{os.environ.get('TAG', 'x')}.json", "w"))
    print(f"KP busy {kp.get('busy_ms', 0):.1f} ms span {kp.get('span_ms', 0):.1f} ms", flush=True)
    for name, (c, ms) in sorted(kp["kern"].items(), key=lambda kv: -kv[1][1])[:40]:
        print(f"KP kern {ms:10.2f} ms {c:7d} x  {name}", flush=True)
os._exit(0)
