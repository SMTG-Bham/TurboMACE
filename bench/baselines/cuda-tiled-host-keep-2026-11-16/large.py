"""large.py N PREC MODE [CALLS] [S0 S1] -- MACE-OMAT-0 medium on rattled SrTiO3 of >= N atoms.
MODE compute: compute() with a new neighbour list every call (positions jittered), CALLS timed calls after 3 warm-up,
              then one call under torch.profiler.  MODE md: turbomace.md NVT Langevin, skin list, fixed cell; ms/step from
              the difference of an S0-step and an S1-step run (after a warm-up run), then a profiled run of PROF_STEPS steps.
Prints 'LG_JSON {...}' and writes raw kernel aggregates to $RAW/raw-<tag>.json."""
import os, sys, time, json, statistics, importlib.util
import numpy as np, torch
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
from kprof import agg
spec = importlib.util.spec_from_file_location("probe", "<project>/TurboMACE/bench/plan/probe.py")
probe = importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)
import turbomace
n, prec, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3]
calls = int(sys.argv[4]) if len(sys.argv) > 4 else 30
s0, s1 = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (10, 40)
tag = f"{mode}-{n}-{prec}"
at = probe.perovskite(n)
N = len(at)
tm = turbomace.load("<project>/omat.tmace", device="cuda", precision=prec, spline_tol=1e-7)
e = tm.engine
if os.environ.get("TILE_ROWS"): e.tile_rows = int(os.environ["TILE_ROWS"])
out = dict(tag=tag, atoms=N, prec=prec, mode=mode)
rng = np.random.default_rng(0)
raw = {}
if mode == "compute":
    cap = float(os.environ.get("CAP_S", 900))

    def call(jit=True):
        if jit:
            at.positions += 0.002 * rng.normal(size=at.positions.shape)
        return tm.compute(at, forces=True, stress=True, max_atoms=N)
    t0 = time.perf_counter(); call(False); torch.cuda.synchronize(); out["first_call_s"] = time.perf_counter() - t0
    for _ in range(int(os.environ.get("WARM", "3"))):  # warm-up calls before the timed ones
        call(); torch.cuda.synchronize()
    ts = []; t_start = time.perf_counter()
    for i in range(calls):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        r = call(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
        try:  # same jitter sequence in every run, so these compare across builds
            out["energy_last"] = float(np.asarray(r["energy"], dtype=np.float64).sum())
            out["fabs_sum_last"] = float(np.abs(np.asarray(r["forces"], dtype=np.float64)).sum())
        except Exception as ex:
            out["result_err"] = repr(ex)
        if time.perf_counter() - t_start > cap and len(ts) >= 10:
            break
    out.update(ncalls=len(ts), call_ms_med=1e3 * statistics.median(ts), call_ms_min=1e3 * min(ts), call_ms_mean=1e3 * statistics.mean(ts),
               call_ms_sd=1e3 * statistics.pstdev(ts), atoms_per_s=N / statistics.median(ts))
    try:
        mr = dict(e.memory_report())
        out["tile_rows_active"] = int(mr.get("tile_rows_active", -1))
        out["mem"] = {k: int(v) for k, v in mr.items() if isinstance(v, (int, float)) and ("tile" in k or "host" in k or "arena" in k or "device_used" in k)}
    except Exception as ex:
        out["mem_err"] = repr(ex)
    by, tot, span = agg(lambda: call()) if not os.environ.get("NOPROF") else ({}, 0.0, 0.0)
    out.update(kern_ms=tot, span_ms=span)
    raw = {"compute": by}
elif mode == "md":
    from turbomace.md import md, NVT, Langevin
    ens = NVT(Langevin(friction=0.01))

    def run(steps):
        torch.cuda.synchronize(); t = time.perf_counter()
        res, st = md([at], tm, ensemble=ens, steps=steps, temperature=300, timestep=1.0, return_stats=True, seed=1, log_interval=10)
        torch.cuda.synchronize()
        return time.perf_counter() - t, st
    run(int(os.environ.get("WARM_STEPS", 5)))
    w0, st0 = run(s0)
    w1, st1 = run(s1)
    per = (w1 - w0) / (s1 - s0)
    out.update(s0=s0, s1=s1, w0=w0, w1=w1, ms_per_step=1e3 * per, atom_steps_per_s=N / per,
               rebuilds_per_step=(st1.rebuilds - st0.rebuilds) / (s1 - s0), syncs_per_step=(st1.host_syncs - st0.host_syncs) / (s1 - s0),
               replays=st1.replays - st0.replays, max_atoms_budget=st1.max_atoms, batch_atoms=list(st1.batch_atoms))
    ns = int(os.environ.get("PROF_STEPS", 10))
    by, tot, span = agg(lambda: run(ns)) if not os.environ.get("NOPROF") else ({}, 0.0, 0.0)
    out.update(prof_steps=ns, kern_ms_per_step=tot / ns, span_ms=span)
    raw = {"md": by, "md_steps": ns}
print("LG_JSON " + json.dumps(out), flush=True)
json.dump(dict(meta=out, **raw), open(os.environ.get("RAW", D) + f"/raw-{tag}.json", "w"))
os._exit(0)
