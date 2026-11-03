"""Setup time (load + first call, NVRTC compile) per model: python setup.py MODEL DEV PREC CELLS"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench
from turbomace import load, Graph
from turbomace.neighbors import _single_nl
import numpy as np
model, dev, prec, cells = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
path = model if model.endswith(".tmace") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", model + ".tmace")
t0 = time.perf_counter()
tm = load(path, device=dev, precision=prec)
zs = tm.program.meta["atomic_numbers"]
nums = None if {8, 22, 38} <= set(zs) else [zs[-1], zs[len(zs) // 2], zs[0]]
at = bench.perov(cells, nums)
i, j, S = _single_nl(at, float(tm.program.meta["r_max"]))
g = Graph(positions=at.positions, species=np.asarray([zs.index(z) for z in at.numbers], np.int32),
          system=np.zeros(len(at), np.int32), sender=j.astype(np.int32), receiver=i.astype(np.int32),
          shifts=S @ at.cell.array, n_systems=1, version=1)
t1 = time.perf_counter()
tm.compute_graph(g)
t2 = time.perf_counter()
print(json.dumps({"load_s": t1 - t0, "first_call_s": t2 - t1}))
