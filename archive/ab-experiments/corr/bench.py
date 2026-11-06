"""One timing/profile run: python bench.py MODEL DEVICE PREC CELLS CALLS
MODEL: path to .tmace, or synthetic name from build/corr/models/<name>.tmace (made by mkmodels.py).
Prints one JSON line {"ms": [...]} on stdout; with TM_PROFILE=1 the engine prints per-op times on stderr."""
import json, os, sys, time
AFF = len(os.sched_getaffinity(0))
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from turbomace import load, Graph
from turbomace.neighbors import _single_nl

def perov(n, numbers=None):
    from ase import Atoms
    a = 3.905
    unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=np.eye(3) * a, pbc=True)
    at = unit * (n, n, n)
    at.rattle(0.02, seed=0)
    if numbers is not None:  # map Sr, Ti, O -> model elements
        m = {38: numbers[0], 22: numbers[1], 8: numbers[2]}
        at.numbers = [m[z] for z in at.numbers]
    return at

def main():
    model, dev, prec, cells, calls = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    path = model if model.endswith(".tmace") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", model + ".tmace")
    tm = load(path, device=dev, precision=prec)
    zs = tm.program.meta["atomic_numbers"] if hasattr(tm, "program") else None
    nums = None
    if zs is not None and not {8, 22, 38} <= set(zs):
        nums = [zs[-1], zs[len(zs) // 2], zs[0]]
    at = perov(cells, nums)
    rmax = float(tm.program.meta["r_max"])
    i, j, S = _single_nl(at, rmax)
    shifts = S @ at.cell.array
    g = Graph(positions=at.positions, species=np.asarray([zs.index(z) for z in at.numbers], np.int32),
              system=np.zeros(len(at), np.int32), sender=j.astype(np.int32), receiver=i.astype(np.int32),
              shifts=shifts, n_systems=1, version=1)
    for _ in range(3):
        r = tm.compute_graph(g)
    if os.environ.get("TM_PROFILE"):
        print("@@START", file=sys.stderr, flush=True)
    ts = []
    for _ in range(calls):
        t0 = time.perf_counter()
        r = tm.compute_graph(g)
        ts.append((time.perf_counter() - t0) * 1e3)
    print(json.dumps({"ms": ts, "N": len(at), "E": len(i), "energy": float(r["energy"][0]),
                      "fmax": float(np.abs(r["forces"]).max()), "aff": AFF}))

if __name__ == "__main__":
    main()
