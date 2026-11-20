"""#118: one small structure relaxed with the tree's defaults (SKIN=default) or a given skin. usage: rlx.py PREC CASE"""
import json, os, sys, time
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch
import turbomace
from turbomace.relax import Relaxation
relax = Relaxation._run_with_options
prec, case = sys.argv[1], sys.argv[2]
tm = turbomace.load("<project>/omat.tmace", device="cuda", precision=prec)
if case.startswith("sto"):
    from ase.spacegroup import crystal
    rep = {"40": 2, "135": 3, "320": 4}[case[3:]]
    at = crystal(["Sr", "Ti", "O", "O", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                 spacegroup=221, cellpar=[3.905] * 3 + [90] * 3).repeat((rep,) * 3)
else:
    from ase.build import bulk
    at = bulk("Si", "diamond", a=5.43, cubic=True).repeat({"64": 2, "216": 3}[case[2:]])
at.rattle(float(os.environ.get("RATTLE", "0.25")), seed=3)
SKIN = os.environ.get("SKIN", "default")
kw = dict(fmax=0.02, steps=400, **({} if SKIN == "default" else {"skin": SKIN if SKIN == "auto" else float(SKIN)}))
relax([at.copy()], tm, **{**kw, "steps": 5})
for rep in range(3):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    res, st = relax([at.copy()], tm, return_stats=True, **kw)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    r = res[0]
    print("RESULT " + json.dumps(dict(kind="relax", prec=prec, case=case, atoms=len(at), wall_ms=round(1e3 * wall, 2), steps=int(st.steps),
          ms_per_step=round(1e3 * wall / max(int(st.steps), 1), 4), rebuilds=int(st.rebuilds), skin=SKIN, skin_used=getattr(st, "skin", None),
          converged=bool(r.converged), energy=repr(float(r.energy)))), flush=True)
os._exit(0)
