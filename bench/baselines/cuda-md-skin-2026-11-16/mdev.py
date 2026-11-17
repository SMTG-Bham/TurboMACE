"""#118: what a neighbour-list rebuild costs in small-cell MD, call by call. Host time of every engine call, grouped by
the number of engine calls since the last rebuild (0 = the first call on a new list), with the rebuild's own parts
(build_graph, prepare_graph). No extra synchronisation: the wall time of the run is the run's.
usage: mdev.py PREC CASE(cells64|sto135|si64) ENS(nvt|npt) STEPS"""
import json, os, sys, time, collections, statistics
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np, torch
WT = os.environ["WT"]; sys.path.insert(0, WT)
import turbomace
import turbomace._evaluation as ev
from bench.plan.drv import relax_set
from turbomace.md import MD, NVT, NPT, Langevin, CRescale

prec, case, ens_name, steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
tm = turbomace.load("<project>/omat.tmace", device="cuda", precision=prec)
if case == "cells64":
    structs = relax_set(64, max_atoms=40, seed=1)
elif case.startswith("sto") and case != "sto135":
    from ase.spacegroup import crystal
    rep = {"5": (1, 1, 1), "40": (2, 2, 2), "320": (4, 4, 4), "1080": (6, 6, 6), "2560": (8, 8, 8), "5000": (10, 10, 10)}[case[3:]]
    at = crystal(["Sr", "Ti", "O", "O", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                 spacegroup=221, cellpar=[3.905] * 3 + [90] * 3).repeat(rep)
    at.rattle(0.02, seed=1)
    structs = [at]
elif case.startswith("hot"):  # a disordered, diffusing start: Si with every atom displaced by about 0.5 A, run hot
    from ase.build import bulk
    at = bulk("Si", "diamond", a=5.43, cubic=True).repeat({"64": 2, "216": 3, "512": 4}[case[3:]])
    at.rattle(0.3, seed=7)
    structs = [at]
elif case.startswith("si") and case != "si64":
    from ase.build import bulk
    at = bulk("Si", "diamond", a=5.43, cubic=True).repeat({"8": 1, "216": 3, "512": 4, "1000": 5}[case[2:]])
    at.rattle(0.02, seed=1)
    structs = [at]
elif case == "sto135":
    from ase.spacegroup import crystal
    at = crystal(["Sr", "Ti", "O", "O", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                 spacegroup=221, cellpar=[3.905] * 3 + [90] * 3).repeat((3, 3, 3))
    at.rattle(0.02, seed=1)
    structs = [at]
else:
    from ase.build import bulk
    at = bulk("Si", "diamond", a=5.43, cubic=True).repeat(2)
    at.rattle(0.02, seed=1)
    structs = [at]
SINCE = [99]
CALLS = collections.defaultdict(list)
PARTS = collections.defaultdict(list)


def timed(f, key):
    def g(*a, **k):
        t = time.perf_counter()
        r = f(*a, **k)
        PARTS[key].append(time.perf_counter() - t)
        return r
    return g


f_build = ev.build_graph


def build(*a, **k):
    t = time.perf_counter()
    r = f_build(*a, **k)
    PARTS["build_graph"].append(time.perf_counter() - t)
    SINCE[0] = 0
    return r


ev.build_graph = build
tm.prepare_graph = timed(tm.prepare_graph, "prepare_graph")
f_ct = tm.compute_torch


def ct(*a, **k):
    t = time.perf_counter()
    r = f_ct(*a, **k)
    CALLS[min(SINCE[0], 6)].append(time.perf_counter() - t)
    SINCE[0] += 1
    return r


tm.compute_torch = ct
ens = NVT(Langevin(friction=0.01)) if ens_name == "nvt" else NPT(Langevin(friction=0.01), CRescale(pressure=0.0, compressibility=0.01, tau=100.0))
SKIN, TEMP = os.environ.get("SKIN", "0.5"), float(os.environ.get("TEMP", "600"))
SKIN = SKIN if SKIN in ("auto", "default") else float(SKIN)  # "default": no skin argument (the tree's own default)
DT = float(os.environ.get("DT", "1.0" if case == "cells64" else "2.0"))
md = MD(tm, ensemble=ens, timestep=DT, log_interval=50, **({} if SKIN == "default" else {"skin": SKIN}))
X0 = [a.positions.copy() for a in structs]
md.run(structs, temperature=TEMP, steps=20)
for rep in range(2):
    CALLS.clear(); PARTS.clear()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    res, st = md.run(structs, temperature=TEMP, steps=steps, return_stats=True)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    med = lambda v: round(1e3 * statistics.median(v), 4) if v else None
    out = dict(prec=prec, case=case, ens=ens_name, atoms=sum(len(a) for a in structs), steps=steps, wall_ms=round(1e3 * wall, 2),
               ms_per_step=round(1e3 * wall / steps, 4), rebuilds=getattr(st, "rebuilds", None),
               engine_calls=sum(len(v) for v in CALLS.values()),
               call_host_ms_by_calls_since_rebuild={str(k): [med(v), len(v)] for k, v in sorted(CALLS.items())},
               parts_ms={k: [med(v), len(v), round(1e3 * sum(v), 2)] for k, v in PARTS.items()},
               engine_host_total_ms=round(1e3 * sum(sum(v) for v in CALLS.values()), 2),
               rms_disp=round(float(np.sqrt(np.mean([((r.atoms.positions - x0) ** 2).sum(axis=1).mean() for r, x0 in zip(res, X0)]))), 3),
               failed=int(sum(bool(r.failed) for r in res)), skin=SKIN, skin_used=getattr(st, "skin", None), temp=TEMP, dt=DT, dge=os.environ.get("TM_DEVICE_GRAPH_EDGES", "default"), e_sum=repr(float(sum(r.energy for r in res))),
               pos_abs_sum=repr(float(sum(np.abs(r.atoms.positions).sum() for r in res))))
    print("RESULT " + json.dumps(out), flush=True)
os._exit(0)
