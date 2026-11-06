"""K8: one neighbour-list case in a fresh process. Records builds/s and ms per build (full list, cutoff + optional skin)."""
import argparse, json, os, resource, statistics, threading, time, platform
REPS = {1000: 6, 3000: 9, 10000: 13, 30000: 19, 100000: 27, 300000: 40, 1000000: 58}
ap = argparse.ArgumentParser()
ap.add_argument("--pkg", required=True); ap.add_argument("--atoms", type=int, required=True)
ap.add_argument("--cell", default="cubic"); ap.add_argument("--skin", type=float, default=0.0)
ap.add_argument("--threads", type=int, default=16); ap.add_argument("--out", required=True)
ap.add_argument("--samples", type=int, default=12); ap.add_argument("--budget", type=float, default=120)
a = ap.parse_args()
import numpy as np
from ase import Atoms
rec = {"row": "K8", "package": a.pkg, "model": "none", "device": "IceLake", "precision": "fp64", "structure": f"srtio3-{a.cell}",
       "atoms": 0, "batch": 1, "outputs": "nl", "scope": "nl", "threads": a.threads, "status": "ok", "reason": "",
       "skin": a.skin, "cutoff": 6.0 + a.skin, "metric": {}, "samples": 0, "fidelity": {},
       "provenance": {"affinity_count": len(os.sched_getaffinity(0)), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                      "host": platform.node(), "date": time.strftime("%Y-%m-%d %H:%M:%S")}}
print("affinity", rec["provenance"]["affinity_count"], vars(a), flush=True)
done = [False]
def emit():
    rec["metric"]["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
def watch():
    while not done[0]:
        rs = int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e9
        if rs > 120:
            rec["status"] = "oom"; rec["reason"] = "RSS exceeded 120 GB cap (watchdog)"; emit(); os._exit(3)
        time.sleep(0.4)
threading.Thread(target=watch, daemon=True).start()
try:
    r = REPS[a.atoms]; at0 = Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                                  cell=[3.905] * 3, pbc=True)
    at = at0.repeat((r, r, r))
    if a.cell == "triclinic":
        c = at.cell.array.copy(); L = c[0, 0]
        at.set_cell([[L, 0, 0], [0.3 * L, L, 0], [0.2 * L, 0.25 * L, L]], scale_atoms=True)
    at.rattle(0.05, seed=1); n = len(at); rec["atoms"] = n
    cut = 6.0 + a.skin
    pos, cell, pbc = at.positions.copy(), at.cell.array.copy(), np.array([True] * 3)
    if a.pkg == "tm":
        from turbomace import _core
        f = lambda: _core.neighbor_list(np.ascontiguousarray(pos), np.ascontiguousarray(cell), [True] * 3, cut)
        cnt = lambda o: len(o[0])
        import turbomace._core as core; rec["provenance"]["engine_threads"] = core.num_threads()
    elif a.pkg == "vesin":
        from vesin import NeighborList
        nl = NeighborList(cutoff=cut, full_list=True)
        f = lambda: nl.compute(points=pos, box=cell, periodic=True, quantities="ijS"); cnt = lambda o: len(o[0])
    elif a.pkg == "matscipy":
        from matscipy.neighbours import neighbour_list
        f = lambda: neighbour_list("ijS", at, cut); cnt = lambda o: len(o[0])
    elif a.pkg == "ase":
        from ase.neighborlist import neighbor_list
        f = lambda: neighbor_list("ijS", at, cut); cnt = lambda o: len(o[0])
    elif a.pkg == "torch-sim":
        import torch, torch_sim.neighbors as tn
        torch.set_num_threads(a.threads)
        P = torch.as_tensor(pos); C = torch.as_tensor(cell[None]); B = torch.ones(1, 3, dtype=torch.bool)
        S = torch.zeros(n, dtype=torch.long)
        f = lambda: tn.torchsim_nl(P, C, B, cut, S); cnt = lambda o: o[0].shape[1]
        rec["provenance"]["engine_threads"] = torch.get_num_threads()
        rec["provenance"]["torchsim_nl"] = "torch_sim.neighbors.torchsim_nl (public default selector)"
    else:
        raise ValueError(a.pkg)
    t = time.perf_counter(); o = f(); first = time.perf_counter() - t
    rec["metric"]["edges"] = int(cnt(o)); rec["metric"]["first_call_s"] = first
    print("edges", cnt(o), "first", first, flush=True)
    ts = []
    ns = max(3, min(a.samples, int(a.budget / max(first, 1e-3))))
    for _ in range(ns):
        t = time.perf_counter(); o = f(); ts.append(time.perf_counter() - t)
    med = statistics.median(ts); rec["samples"] = ns
    if ns < 10: rec["provenance"]["note"] = f"only {ns} samples: build too slow ({first:.1f} s)"
    rec["metric"].update({"builds_per_s": 1 / med, "ms_per_call": med * 1e3, "ms_min": min(ts) * 1e3, "ms_max": max(ts) * 1e3,
                          "atom_steps_per_s": n / med, "edges_per_s": cnt(o) / med})
    done[0] = True; emit()
except Exception as e:
    import traceback; traceback.print_exc()
    rec["status"] = "failed"; rec["reason"] = f"{type(e).__name__}: {e}"[:400]; emit()
