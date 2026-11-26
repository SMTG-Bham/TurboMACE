"""roomprobe.py N PREC [CALLS]: compute() calls with TM_DEBUG room lines; memory_report diff between calls."""
import os, sys, json, time
sys.path.insert(0, os.environ.get("W", "."))
import numpy as np, torch, turbomace
from bench.plan import probe
n, prec = int(sys.argv[1]), sys.argv[2]
calls = int(sys.argv[3]) if len(sys.argv) > 3 else 3
at = probe.perovskite(n)
tm = turbomace.load(os.environ.get("OMAT", "<dev>/omat.tmace"),
                    device="cuda", precision=prec, spline_tol=1e-7)
rng = np.random.default_rng(0)
prev = None
for c in range(calls):
    at.positions += 0.002 * rng.normal(size=at.positions.shape)
    print(f"=== call {c + 1}", file=sys.stderr, flush=True)
    t0 = time.perf_counter(); r = tm.compute(at, forces=True, stress=True, max_atoms=len(at)); torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    rep = {k: int(v) for k, v in dict(tm.engine.memory_report()).items() if isinstance(v, (int, float))}
    f, t = torch.cuda.mem_get_info()
    print(f"CALL {c + 1}: {dt:.3f} s, free after {f / 2**30:.3f} GiB, E {float(np.sum(r['energy'])):.10e} "
          f"F {float(np.abs(r['forces']).sum()):.10e}", flush=True)
    if prev is not None:
        for k in sorted(set(rep) | set(prev)):
            a, b = prev.get(k, 0), rep.get(k, 0)
            if a != b and abs(b - a) >= (1 << 20):
                print(f"  diff {k}: {a / 2**20:.1f} -> {b / 2**20:.1f} MiB", flush=True)
    prev = rep
print("MEMREP " + json.dumps(prev), flush=True)
os._exit(0)
