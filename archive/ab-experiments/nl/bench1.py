"""Timing: bench1.py MODEL DEVICE PREC n calls rounds VARIANTS -> 'RESULT variant median-of-round-medians min'.
VARIANTS comma list of on/off (TM_NL_FUSE at load) or 'x' (no switch); variants alternate in rounds in-process.
E+F+stress, fixed graph; CUDA event-timed compute_torch on a prepared graph."""
import os, sys, time
print("AFF", len(os.sched_getaffinity(0)), flush=True)
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), "bench"))
from memory_breakdown import perovskite
from turbomace import load
path, dev, prec, n, calls, rounds = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
variants = sys.argv[7].split(",")
if path.startswith("water:"):
    sys.path.insert(0, "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build")
    from water import water_unit
    at = water_unit() * (n, n, n); path = path[6:]
else:
    at = perovskite(n)
def mk(v):
    if v == "off": os.environ["TM_NL_FUSE"] = "0"
    else: os.environ.pop("TM_NL_FUSE", None)
    return load(path, device="cuda:0" if dev == "cuda" else "cpu", precision=prec)
models = {v: mk(v) for v in variants}
if dev == "cuda":
    import torch
    from turbomace.neighbors import batched_neighbor_list
    from turbomace._graph_version import next_graph_version
    d = "cuda:0"
    tm0 = models[variants[0]]
    pos = torch.as_tensor(at.positions, dtype=torch.float64, device=d).contiguous()
    cell = torch.as_tensor(at.cell.array, dtype=torch.float64, device=d)[None].contiguous()
    pbc = torch.ones((1, 3), dtype=torch.bool, device=d)
    system = torch.zeros(len(at), dtype=torch.int64, device=d)
    snd, rcv, esys, sh = batched_neighbor_list(pos, cell, pbc, tm0.r_max, system, 1, compact=True)
    species = torch.as_tensor(tm0.species_of(at.numbers), device=d)
    s32 = system.to(torch.int32)
    vers = {}
    for v, tm in models.items():
        vers[v] = next_graph_version(); tm.prepare_graph(species, s32, snd, rcv, sh, 1, vers[v])
    def run(v, k):
        tm = models[v]; ts = []
        for i in range(k):
            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            st.record(); tm.compute_torch(pos, species, s32, None, None, None, 1, vers[v], forces=True, virial=True, cells=cell); en.record()
            torch.cuda.synchronize(); ts.append(st.elapsed_time(en))
        return ts
else:
    from turbomace.neighbors import build_graph
    g, _, _ = build_graph([at], models[variants[0]].r_max, models[variants[0]].species_of); g.version = 777
    def run(v, k):
        ts = []
        for i in range(k):
            t0 = time.perf_counter(); models[v].compute_graph(g, forces=True, virial=True); ts.append((time.perf_counter() - t0) * 1e3)
        return ts
for v in variants: run(v, 5)  # warm-up
med = {v: [] for v in variants}; mins = {v: [] for v in variants}
for r in range(rounds):
    for v in variants:
        ts = run(v, calls); med[v].append(np.median(ts)); mins[v].append(min(ts))
for v in variants:
    print(f"RESULT {v} {np.median(med[v]):.4f} {min(mins[v]):.4f} {' '.join(f'{x:.3f}' for x in med[v])}", flush=True)
