"""#503 batched relaxation timing: MACE-OMAT-0 medium on bench.plan.drv.relax_set (A100-80).

  relax256.py OPT PREC COUNT STEPS ROUNDS ENVSETS
OPT fire|lbfgs, ExpCell, fmax 0.05. ENVSETS as in mdsmall.py (interleaved per round, env read per run; switches that
the engine reads once per process cannot be A/B'd here). Prints 'RX_JSON {...}': structure steps per second, refills,
rebuilds, and checksums of the final energies and positions."""
import json, os, sys, time
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch
import turbomace
from bench.plan.drv import relax_set
from turbomace.relax import FIRE, LBFGS, ExpCell, Relaxation

opt, prec, count, steps, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
sets = []
for part in sys.argv[6].split(";"):
    label, _, kv = part.partition(":")
    sets.append((label, dict(x.split("=", 1) for x in kv.split("+") if x)))
tm = turbomace.load(os.environ["TM_OMAT_TMACE"], device="cuda", precision=prec)
structs = relax_set(count)
known = {k for _, e in sets for k in e}


def run(env, n=steps, ss=structs):
    for k in known:
        os.environ.pop(k, None)
    os.environ.update(env)
    ma = int(os.environ["MAXATOMS"]) if os.environ.get("MAXATOMS") else None
    rx = Relaxation(tm, optimizer={"fire": FIRE, "lbfgs": LBFGS}[opt](), cell=ExpCell(), max_atoms=ma)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    res, st = rx.run(ss, fmax=0.05, steps=n, return_stats=True)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, res, st


run(sets[0][1], 50, structs[:64])
for r in range(rounds):
    for label, env in sets:
        wall, res, st = run(env)
        ssteps = sum(int(x.steps) for x in res)
        out = dict(opt=opt, prec=prec, count=count, label=label, round=r, env=env, wall_s=round(wall, 3),
                   struct_steps_per_s=round(ssteps / wall, 1), steps=int(st.steps), refills=int(st.refills),
                   rebuilds=int(st.rebuilds), converged=sum(bool(x.converged) for x in res),
                   e_sum=repr(float(sum(float(x.energy) for x in res))),
                   pos=repr(float(sum(np.abs(x.atoms.positions).sum() for x in res))), host=os.uname().nodename, torch=torch.__version__)
        print("RX_JSON " + json.dumps(out), flush=True)
