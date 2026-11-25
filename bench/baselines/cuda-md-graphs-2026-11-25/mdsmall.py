"""#503 small-system MD timing: MACE-OMAT-0 medium fp32 on rattled SrTiO3 (A100-80), ms per MD step.

  mdsmall.py ENS N STEPS ROUNDS ENVSETS
ENS: nvt (Langevin), crescale (NpT Langevin + CRescale), mc (Langevin + MonteCarloBarostat interval 25),
     piston (Langevin + LangevinPiston), nhc (NoseHooverChain), nhc_crescale.
ENVSETS: ';'-separated 'label:K=V+K=V' sets, interleaved round by round in one process (env read per run).
Prints 'MD_JSON {...}' per run: ms/step, syncs, rebuilds, graph chunks, final energy and positions checksum."""
import json, os, sys, time
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch
import turbomace
from bench.plan.probe import perovskite
from turbomace.md import (MD, NPT, NVT, CRescale, Langevin, LangevinPiston, MonteCarloBarostat, NoseHooverChain)

ens_name, n, steps, rounds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sets = []
for part in sys.argv[5].split(";"):
    label, _, kv = part.partition(":")
    sets.append((label, dict(x.split("=", 1) for x in kv.split("+") if x)))
tm = turbomace.load(os.environ["TM_OMAT_TMACE"], device="cuda", precision=os.environ.get("PREC", "fp32"))
at = perovskite(n)
ENS = {"nvt": lambda: NVT(Langevin(0.01)),
       "crescale": lambda: NPT(Langevin(0.01), CRescale(compressibility=0.01, tau=200)),
       "mc": lambda: NPT(Langevin(0.01), MonteCarloBarostat(interval=25)),
       "piston": lambda: NPT(Langevin(0.01), LangevinPiston(compressibility=0.01, tau=500)),
       "nhc": lambda: NVT(NoseHooverChain(tau=50)),
       "nhc_crescale": lambda: NPT(NoseHooverChain(tau=50), CRescale(compressibility=0.01, tau=200))}
known = {k for _, e in sets for k in e}


def run(env, nsteps):
    for k in known:
        os.environ.pop(k, None)
    os.environ.update(env)
    md = MD(tm, ensemble=ENS[ens_name](), timestep=2.0, log_interval=100, seed=3)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    res, st = md.run([at], temperature=600.0, steps=nsteps, return_stats=True)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, res[0], st


run(sets[0][1], 300)  # warm-up (engine plan, kernels)
for r in range(rounds):
    for label, env in sets:
        wall, res, st = run(env, steps)
        out = dict(ens=ens_name, atoms=len(at), label=label, round=r, env=env, ms_per_step=round(1e3 * wall / steps, 4),
                   host_syncs=int(st.host_syncs), rebuilds=int(st.rebuilds), graph_chunks=int(st.graph_chunks),
                   replays=int(st.replays), energy=repr(float(res.energy)),
                   pos=repr(float(np.abs(res.atoms.positions).sum())), cell=repr(float(np.abs(res.atoms.cell.array).sum())),
                   host=os.uname().nodename, torch=torch.__version__)
        print("MD_JSON " + json.dumps(out), flush=True)
