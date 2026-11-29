import os, sys, time, statistics, warnings, numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from speed import water, gpu_lock, time_calls
from turbomace import load
at = water(81)
ref = load(os.path.expanduser("~/.cache/mace/omol.tmace"), device="cpu", precision="fp64").compute([at])
for budget in (None, 8 << 30):
    t = time.time()
    tm = load(os.path.expanduser("~/.cache/mace/omol.tmace"), device="metal", precision="fp32", spline_mem_budget=budget)
    r = tm.compute([at])
    print("budget", budget, "load+first call", f"{time.time()-t:.1f}s", "fallback:", any("falling back" in n for n in tm.notices),
          "dE/atom vs cpu fp64 %.1e dF %.1e" % (abs(r["energy"][0]-ref["energy"][0])/len(at), np.abs(r["forces"]-ref["forces"]).max()))
    with gpu_lock(os.environ.get("TM_GPU_LOCK")):
        best = min(time_calls(lambda a: tm.compute([a]), at, 10) for _ in range(2))
    print(f"  {best*1e3:.1f} ms, {len(at)/best:,.0f} atom-steps/s")
    del tm
