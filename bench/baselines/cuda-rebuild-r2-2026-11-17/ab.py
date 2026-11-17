"""#118 round 2: whole-run wall time of the rebuild-heavy benchmarks, for an A/B of trees and switches.

usage: ab.py LABEL REPS SPEC [SPEC ...]
  SPEC relax:PREC:fire|lbfgs:exp|no   (256 structures of relax_set, fmax 0.05, 500 steps, refill eager, as phases.py)
       md:PREC:CASE:nvt|npt:STEPS     (CASE from cases.py; skin "auto", 600 K, 1 fs for cells, else 2 fs)
One RESULT line (JSON) per timed run: wall ms, steps, rebuilds, refills, energy and position checksums."""
import json, os, sys, time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import torch

WT = os.environ["WT"]
sys.path.insert(0, WT)
import turbomace
from cases import make

MODEL = "<project>/omat.tmace"
label, reps = sys.argv[1], int(sys.argv[2])
models = {}


def tm_of(prec):
    if prec not in models:
        models[prec] = turbomace.load(MODEL, device="cuda", precision=prec)
    return models[prec]


env = {k: v for k, v in os.environ.items() if k.startswith("TM_")}
for spec in sys.argv[3:]:
    p = spec.split(":")
    tm = tm_of(p[1])
    if p[0] == "relax":
        from bench.plan.drv import relax_set
        from turbomace.relax import ExpCell, FIRE, LBFGS, NoCell, Relaxation
        relax = Relaxation._run_with_options
        structs = relax_set(256, max_atoms=40, seed=0)
        kw = dict(optimizer={"fire": FIRE(), "lbfgs": LBFGS()}[p[2]], cell=ExpCell() if p[3] == "exp" else NoCell(),
                  fmax=0.05, steps=500, refill="eager")
        relax(structs[:32], tm, **{**kw, "steps": 3})
        relax(structs, tm, **kw)
        for rep in range(reps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            res, st = relax(structs, tm, return_stats=True, **kw)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            print("RESULT " + json.dumps(dict(label=label, spec=spec, rep=rep, wall_ms=round(1e3 * wall, 2), steps=int(st.steps),
                  rebuilds=int(st.rebuilds), refills=int(st.refills), e_sum=repr(float(sum(r.energy for r in res))),
                  steps_sum=int(sum(int(r.steps) for r in res)), env=env, host=os.uname().nodename)), flush=True)
    else:
        from turbomace.md import MD, NPT, NVT, CRescale, Langevin
        case, ens_name, steps = p[2], p[3], int(p[4])
        structs = make(case)
        ens = NVT(Langevin(friction=0.01)) if ens_name == "nvt" else NPT(Langevin(friction=0.01), CRescale(pressure=0.0, compressibility=0.01, tau=100.0))
        md = MD(tm, ensemble=ens, timestep=1.0 if case.startswith("cells") else 2.0, log_interval=50)
        md.run([a.copy() for a in structs], temperature=600.0, steps=50)
        for rep in range(reps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            res, st = md.run([a.copy() for a in structs], temperature=600.0, steps=steps, return_stats=True)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
            print("RESULT " + json.dumps(dict(label=label, spec=spec, rep=rep, wall_ms=round(1e3 * wall, 2), steps=steps,
                  rebuilds=int(st.rebuilds), skin=st.skin, e_sum=repr(float(sum(r.energy for r in res))),
                  pos_sum=repr(float(sum(np.abs(r.atoms.positions).sum() for r in res))), env=env,
                  host=os.uname().nodename)), flush=True)
os._exit(0)
