"""run_calls.py MODEL DEVICE PREC N CALLS WARM -> prints per-call ms (graph cached, E+F+stress) as 'T <ms>' lines on stdout"""
import sys, os, time
print(f"AFF {len(os.sched_getaffinity(0))}", file=sys.stderr, flush=True)
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../bench"))
from memory_breakdown import perovskite
from turbomace import load
path, dev, prec, n, calls, warm = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
a = perovskite(n)
tm = load(path, device=dev, precision=prec)
if dev == "cpu":
    for i in range(warm + calls):
        t0 = time.perf_counter(); r = tm.compute(a); t = (time.perf_counter() - t0) * 1e3
        if i >= warm: print(f"T {t:.4f}", flush=True)
        if i == warm - 1: print("MARK", file=sys.stderr, flush=True)
    print(f"E {float(np.sum(r['energy'])):.10f} F0 {r['forces'][0].tolist()}")
else:
    import torch
    from turbomace.neighbors import batched_neighbor_list
    from turbomace._graph_version import next_graph_version
    d = "cuda:0"
    pos = torch.as_tensor(a.positions, dtype=torch.float64, device=d).contiguous()
    cell = torch.as_tensor(a.cell.array, dtype=torch.float64, device=d)[None].contiguous()
    pbc = torch.ones((1, 3), dtype=torch.bool, device=d)
    system = torch.zeros(len(a), dtype=torch.int64, device=d)
    snd, rcv, esys, sh = batched_neighbor_list(pos, cell, pbc, tm.r_max, system, 1, compact=True)
    species = torch.as_tensor(tm.species_of(a.numbers), device=d)
    s32 = system.to(torch.int32); v = next_graph_version()
    tm.prepare_graph(species, s32, snd, rcv, sh, 1, v)
    for i in range(warm + calls):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record(); out = tm.compute_torch(pos, species, s32, None, None, None, 1, v, forces=True, virial=True, cells=cell); en.record()
        torch.cuda.synchronize()
        if i >= warm: print(f"T {st.elapsed_time(en):.4f}", flush=True)
        if i == warm - 1: print("MARK", file=sys.stderr, flush=True)
    print("E", out[0].sum().item() if isinstance(out, (tuple, list)) else out)
print(f"natoms {len(a)}")
