"""review worker: one process, one model/variant; prints @@R json."""
import os, sys, time, json, hashlib
import numpy as np
from ase import Atoms
model, dev, prec, ncell, reps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
a = 3.905
unit = Atoms("SrTiO3", scaled_positions=[[0,0,0],[.5,.5,.5],[.5,.5,0],[.5,0,.5],[0,.5,.5]], cell=np.eye(3)*a, pbc=True)
at = unit * (ncell,)*3
at.rattle(0.02, seed=0)
import turbomace
from turbomace import load
kw = dict(device=dev, precision=prec)
if dev == "cuda": kw["spline_mem_budget"] = 4 << 30
tm = load(model, **kw)
sync = lambda: None
if dev == "cuda":
    import torch; sync = torch.cuda.synchronize
for _ in range(4): r = tm.compute(at, forces=True, stress=True, max_atoms=len(at))
sync()
ts = []
for _ in range(reps):
    t = time.perf_counter(); r = tm.compute(at, forces=True, stress=True, max_atoms=len(at)); sync(); ts.append(time.perf_counter()-t)
f = np.ascontiguousarray(np.asarray(r["forces"], dtype=np.float64))
print("@@R " + json.dumps(dict(ms=1e3*float(np.median(ts)), mn=1e3*float(np.min(ts)), E=float(np.sum(r["energy"])),
      fh=hashlib.md5(f.tobytes()).hexdigest()[:10], fmax=float(np.abs(f).max()), path=os.path.dirname(turbomace.__file__))), flush=True)
