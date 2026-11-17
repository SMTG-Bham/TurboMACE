"""#118 round 2, avenue 1: each part of a rebuild window on the current tree, in host time and in wall time.

usage: win.py relax PREC OPT(fire|lbfgs) CELL(exp|no)      (256 structures, as phases.py of round 1)
       win.py md PREC CASE ENS(nvt|npt) STEPS               (CASE from cases.py; SKIN, TEMP, DT from the environment)

Three views, printed as RESULT lines (one JSON each):
- mode "host": host time of each part (no extra synchronisation; the run's own wall time is valid), and the GPU-timeline
  length of every step window: a CUDA event is recorded at the start of every evaluation (no sync), so the time from
  one evaluation's event to the next is that step's share of the run's wall time, bubbles included. Windows are labelled
  "rebuild" (this evaluation rebuilt the list), "after" (the one after a rebuild), "plain", or "refill" (a new or
  changed batch, relaxation only). The wall cost of a rebuild = (rebuild - plain) + (after - plain) on that timeline.
- mode "sync": the same run with torch.cuda.synchronize() before and after each part: each part's own wall time
  (its host time plus the GPU time it waits for), with nothing overlapping it. That run's wall time is not valid.
"""
import collections, json, os, statistics, sys, time, weakref

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np
import torch

WT = os.environ["WT"]
sys.path.insert(0, WT)
import turbomace
import turbomace._driver_graph as dg
import turbomace._evaluation as ev
import turbomace.neighbors as nb
from cases import make

MODEL = "<project>/omat.tmace"
MODE = ["host"]
T, C = collections.defaultdict(float), collections.defaultdict(int)
EVS = []  # (event, rebuild, batch id, host time)


def wrap_fn(f, key):
    def g(*a, **k):
        if MODE[0] == "sync":
            torch.cuda.synchronize()
        t = time.perf_counter()
        r = f(*a, **k)
        if MODE[0] == "sync":
            torch.cuda.synchronize()
        T[key] += time.perf_counter() - t
        C[key] += 1
        return r
    return g


def wrap(mod, name, key):
    setattr(mod, name, wrap_fn(getattr(mod, name), key))


wrap(nb, "_cuda_nl_core", "nl_search")
wrap(nb, "_cuda_nl_args", "nl_args")
wrap(dg, "_host_cell_lin", "host_lin")
wrap(dg, "skin_reference", "skin_ref")
wrap(ev, "build_graph", "build_graph")
wrap(ev, "graph_inputs", "graph_inputs")
_orig_eval = ev.BatchedEvaluator.evaluate


LASTB = [None]
REFILL = [False]


def evaluate(self, batch, positions, cell, *, rebuild, **kw):
    rb = bool(rebuild) or batch.nl is None
    # a refill (the relax driver merges in place and drops the list) or a new batch: no list yet
    new = batch.nl is None or LASTB[0] is None or LASTB[0]() is not batch
    LASTB[0] = weakref.ref(batch)
    REFILL[0] = new
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    EVS.append((e, rb, new, time.perf_counter()))
    return _orig_eval(self, batch, positions, cell, rebuild=rebuild, **kw)


ev.BatchedEvaluator.evaluate = evaluate
kind, prec = sys.argv[1], sys.argv[2]
tm = turbomace.load(MODEL, device="cuda", precision=prec)
tm.prepare_graph = wrap_fn(tm.prepare_graph, "prepare_graph")
_ct = tm.compute_torch
SINCE = [99]


def ct(*a, **k):
    key = ("compute_first_refill" if REFILL[0] else "compute_first") if SINCE[0] == 0 else "compute_second" if SINCE[0] == 1 else "compute"
    if MODE[0] == "sync":
        torch.cuda.synchronize()
    t = time.perf_counter()
    r = _ct(*a, **k)
    if MODE[0] == "sync":
        torch.cuda.synchronize()
    T[key] += time.perf_counter() - t
    C[key] += 1
    SINCE[0] += 1
    return r


tm.compute_torch = ct
_bg = ev.build_graph


def bg(*a, **k):
    r = _bg(*a, **k)
    SINCE[0] = 0
    return r


ev.build_graph = bg


def windows():
    torch.cuda.synchronize()
    lab = collections.defaultdict(list)
    for i in range(len(EVS) - 1):
        e0, rb, new0, h0 = EVS[i]
        e1, _, new1, h1 = EVS[i + 1]
        prev = EVS[i - 1] if i else None
        if kind == "relax" and new1:
            name = "pre_refill"  # harvest and merge before the next evaluation
        elif kind == "relax" and new0:
            name = "refill"  # the first evaluation of a new or changed batch (its list is new)
        elif rb:
            name = "rebuild"
        elif prev is not None and prev[1]:
            name = "after"
        else:
            name = "plain"
        lab[name].append((e0.elapsed_time(e1), 1e3 * (h1 - h0)))
    out = {}
    for name, v in lab.items():
        g = [x[0] for x in v]
        h = [x[1] for x in v]
        out[name] = dict(n=len(v), gpu_med=round(statistics.median(g), 4), gpu_mean=round(statistics.fmean(g), 4),
                         host_med=round(statistics.median(h), 4), host_mean=round(statistics.fmean(h), 4))
    if "plain" in out and "rebuild" in out:
        p = out["plain"]["gpu_med"]
        out["wall_cost_per_rebuild_ms"] = round(out["rebuild"]["gpu_mean"] - p
                                                + (out["after"]["gpu_mean"] - p if "after" in out else 0.0), 4)
        hp = out["plain"]["host_med"]
        out["host_cost_per_rebuild_ms"] = round(out["rebuild"]["host_mean"] - hp
                                                + (out["after"]["host_mean"] - hp if "after" in out else 0.0), 4)
    return out


def report(base, wall, nreb):
    per = {k: round(1e3 * T[k] / max(C[k], 1), 4) for k in T}
    parts = {k: [round(1e3 * T[k], 2), C[k]] for k in T}
    win = per.get("build_graph", 0) + per.get("prepare_graph", 0)
    other = per.get("build_graph", 0) - per.get("nl_search", 0) - per.get("nl_args", 0) - per.get("skin_ref", 0)
    out = dict(base, mode=MODE[0], wall_ms=round(1e3 * wall, 2), rebuilds=nreb, per_call_ms=per, parts_total_ms_calls=parts,
               window_ms=round(win, 4), build_other_ms=round(other, 4))
    if MODE[0] == "host":
        out["windows"] = windows()
    print("RESULT " + json.dumps(out), flush=True)


if kind == "relax":
    from bench.plan.drv import relax_set
    from turbomace.relax import ExpCell, FIRE, LBFGS, NoCell, Relaxation
    relax = Relaxation._run_with_options
    opt, cell = sys.argv[3], sys.argv[4]
    structs = relax_set(256, max_atoms=40, seed=0)
    kw = dict(optimizer={"fire": FIRE(), "lbfgs": LBFGS()}[opt], cell=ExpCell() if cell == "exp" else NoCell(), fmax=0.05,
              steps=500, refill="eager")
    if os.environ.get("SKIN"):
        kw["skin"] = os.environ["SKIN"] if os.environ["SKIN"] == "auto" else float(os.environ["SKIN"])
    relax(structs[:32], tm, **{**kw, "steps": 3})
    relax(structs, tm, **kw)
    for mode in ("host", "host", "sync"):
        MODE[0] = mode
        T.clear(); C.clear(); EVS.clear()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        res, st = relax(structs, tm, return_stats=True, **kw)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        report(dict(kind="relax", prec=prec, opt=opt, cell=cell, steps=int(st.steps), skin=st.skin, refills=int(st.refills),
                    e_sum=repr(float(sum(r.energy for r in res))), n_conv=int(sum(bool(r.converged) for r in res)),
                    host=os.uname().nodename), wall, int(st.rebuilds))
else:
    from turbomace.md import MD, NPT, NVT, CRescale, Langevin
    case, ens_name, steps = sys.argv[3], sys.argv[4], int(sys.argv[5])
    structs = make(case)
    ens = NVT(Langevin(friction=0.01)) if ens_name == "nvt" else NPT(Langevin(friction=0.01), CRescale(pressure=0.0, compressibility=0.01, tau=100.0))
    SKIN = os.environ.get("SKIN", "default")
    TEMP = float(os.environ.get("TEMP", "600"))
    DT = float(os.environ.get("DT", "1.0" if case.startswith("cells") else "2.0"))
    md = MD(tm, ensemble=ens, timestep=DT, log_interval=50,
            **({} if SKIN == "default" else {"skin": SKIN if SKIN == "auto" else float(SKIN)}))
    md.run(structs, temperature=TEMP, steps=20)
    for mode in ("host", "host", "sync"):
        MODE[0] = mode
        T.clear(); C.clear(); EVS.clear()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        res, st = md.run(structs, temperature=TEMP, steps=steps, return_stats=True)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        report(dict(kind="md", prec=prec, case=case, ens=ens_name, atoms=sum(len(a) for a in structs), steps=steps,
                    ms_per_step=round(1e3 * wall / steps, 4), skin=st.skin, temp=TEMP, dt=DT,
                    e_sum=repr(float(sum(r.energy for r in res))), host=os.uname().nodename), wall, int(st.rebuilds))
os._exit(0)
