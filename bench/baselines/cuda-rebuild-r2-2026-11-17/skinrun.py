"""#118 round 2, avenues 7-9: MD (and relaxation) wall time against the Verlet skin, every skin in one process, alternated.

usage: skinrun.py DEVICE PREC SPEC [SPEC ...]
  DEVICE cuda|cpu; SPEC = kind:case:ens:steps[:temp[:dt]]  (kind md|rlx; ens nvt|npt; for rlx: rlx:case:fire|lbfgs:steps:fmax:rattle)
  SKINS (environment, default "0.5,auto"): the skins, comma separated (numbers or "auto").
  REPS (default 2): rounds; each round runs every skin once, the order reversed every other round.
Each MD case starts every skin from the same structure (a liquid is first equilibrated once with skin 0.5: EQ steps).
RESULT lines: one JSON per timed run (wall ms, ms per step, rebuilds, skin used, energy and position checksums)."""
import json, os, sys, time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import torch

sys.path.insert(0, os.environ["WT"])
import turbomace
from cases import make

MODEL = "<project>/omat.tmace"
dev, prec = sys.argv[1], sys.argv[2]
specs = sys.argv[3:]
SKINS = [s if s == "auto" else float(s) for s in os.environ.get("SKINS", "0.5,auto").split(",")]
REPS = int(os.environ.get("REPS", "2"))
tm = turbomace.load(MODEL, device=dev, precision=prec)
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)


def md_case(case, ens_name, steps, temp, dt):
    from turbomace.md import MD, NPT, NVT, CRescale, Langevin
    ens = NVT(Langevin(friction=0.01)) if ens_name == "nvt" else NPT(Langevin(friction=0.01), CRescale(pressure=0.0, compressibility=0.01, tau=100.0))
    structs = make(case)
    eq = int(os.environ.get("EQ", "0")) if case.startswith("water") else 0
    if eq:  # a liquid: equilibrate once (skin 0.5), then every skin starts from the same configuration
        res = MD(tm, ensemble=ens, timestep=dt, skin=0.5, log_interval=100).run(structs, temperature=temp, steps=eq)
        structs = [r.atoms for r in res]
        print("EQ " + json.dumps(dict(case=case, failed=[bool(r.failed) for r in res], energy=[float(r.energy) for r in res])), flush=True)
    mds = {s: MD(tm, ensemble=ens, timestep=dt, skin=s, log_interval=100) for s in SKINS}
    for s in SKINS:
        mds[s].run([a.copy() for a in structs], temperature=temp, steps=min(50, steps))  # warm-up
    for rep in range(REPS):
        for s in (SKINS if rep % 2 == 0 else SKINS[::-1]):
            sync(); t0 = time.perf_counter()
            res, st = mds[s].run([a.copy() for a in structs], temperature=temp, steps=steps, return_stats=True)
            sync(); wall = time.perf_counter() - t0
            print("RESULT " + json.dumps(dict(kind="md", dev=dev, prec=prec, case=case, ens=ens_name, atoms=sum(len(a) for a in structs),
                  steps=steps, temp=temp, dt=dt, skin=s, skin_used=st.skin, rep=rep, wall_ms=round(1e3 * wall, 2),
                  ms_per_step=round(1e3 * wall / steps, 4), rebuilds=int(st.rebuilds), failed=int(sum(bool(r.failed) for r in res)),
                  e_sum=repr(float(sum(r.energy for r in res))),
                  pos_abs_sum=repr(float(sum(np.abs(r.atoms.positions).sum() for r in res))))), flush=True)


def rlx_case(case, opt, steps, fmax, rattle):
    from turbomace.relax import ExpCell, FIRE, LBFGS, NoCell, Relaxation
    relax = Relaxation._run_with_options
    structs = make(case)
    for a in structs:
        a.rattle(rattle, seed=3)
    o = {"fire": FIRE(), "lbfgs": LBFGS()}[opt]
    cellf = ExpCell() if all(a.pbc.all() for a in structs) else NoCell()
    for s in SKINS:
        relax([a.copy() for a in structs], tm, optimizer=o, cell=cellf, fmax=fmax, steps=5, skin=s)
    for rep in range(REPS):
        for s in (SKINS if rep % 2 == 0 else SKINS[::-1]):
            sync(); t0 = time.perf_counter()
            res, st = relax([a.copy() for a in structs], tm, optimizer=o, cell=cellf, fmax=fmax, steps=steps, skin=s,
                            return_stats=True)
            sync(); wall = time.perf_counter() - t0
            print("RESULT " + json.dumps(dict(kind="rlx", dev=dev, prec=prec, case=case, opt=opt, atoms=sum(len(a) for a in structs),
                  fmax=fmax, rattle=rattle, skin=s, skin_used=st.skin, rep=rep, wall_ms=round(1e3 * wall, 2), steps=int(st.steps),
                  ms_per_step=round(1e3 * wall / max(int(st.steps), 1), 4), rebuilds=int(st.rebuilds),
                  converged=int(sum(bool(r.converged) for r in res)), e_sum=repr(float(sum(r.energy for r in res))))), flush=True)


for spec in specs:
    p = spec.split(":")
    t0 = time.perf_counter()
    if p[0] == "md":
        md_case(p[1], p[2], int(p[3]), float(p[4]) if len(p) > 4 else 600.0, float(p[5]) if len(p) > 5 else 2.0)
    else:
        rlx_case(p[1], p[2], int(p[3]), float(p[4]), float(p[5]))
    print(f"CASE_DONE {spec} {time.perf_counter() - t0:.1f} s", flush=True)
os._exit(0)
