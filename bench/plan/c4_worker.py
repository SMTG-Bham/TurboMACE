"""One C4 configuration in a fresh process (radial tables). Writes one ``C4_JSON`` line.

    python bench/plan/c4_worker.py --elements 3|8 --precision fp64 --tol 1e-7 [--exact] [--budget GiB] [--ref ref.npz|--save-ref ref.npz]

Env TM_PAIR_GRID=0 gives the shared-grid (not per-pair) tables. Error is against the fp64 exact-radial result on
the same structure (reference written by --save-ref from an exact fp64 run).
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-pairrep/build/pr")
from ase import Atoms  # noqa: E402

OMAT = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace"


def perovskite(n, mix, seed=0):
    a = 3.905
    unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=np.eye(3) * a, pbc=True)
    at = unit * (n, n, n)
    if mix:
        rng = np.random.default_rng(seed)
        z = at.numbers.copy()
        A, B = z == 38, z == 22
        z[A] = rng.choice([38, 56, 20], A.sum())
        z[B] = rng.choice([22, 40, 72, 41], B.sum())
        at.numbers = z
    at.rattle(0.02, seed=seed)
    return at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elements", type=int, default=3)
    ap.add_argument("--precision", default="fp64")
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--budget", type=float, default=0, help="spline budget GiB (0: default)")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--ref", default="")
    ap.add_argument("--save-ref", default="")
    a = ap.parse_args()
    import io
    import contextlib
    import torch
    import turbomace
    from turbomace.neighbors import build_graph
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    free0, tot = torch.cuda.mem_get_info()
    at = perovskite(a.n, a.elements == 8)
    kw = dict(device="cuda", precision=a.precision, elements=sorted(set(at.numbers.tolist())),
              radial="exact" if a.exact else "spline", spline_tol=a.tol)
    if a.budget:
        kw["spline_mem_budget"] = int(a.budget * 2**30)
    t0 = time.perf_counter()
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tm = turbomace.load(OMAT, **kw)
        g, _, _ = build_graph([at], tm.r_max, tm.species_of)
        load_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        out = tm.compute_graph(g, forces=True, virial=True)
        torch.cuda.synchronize()
        first_s = time.perf_counter() - t1
    notices = [str(x.message)[:300] for x in w] + [str(x)[:300] for x in getattr(tm, "notices", [])]
    free1, _ = torch.cuda.mem_get_info()
    rep = {k: int(v) for k, v in dict(tm.engine.memory_report()).items() if isinstance(v, (int, float))}
    for _ in range(3):
        tm.compute_graph(g, forces=True, virial=True)
    ts = []
    for _ in range(a.samples):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        tm.compute_graph(g, forces=True, virial=True)
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    E = float(np.sum(out["energy"]))
    F = np.asarray(out["forces"], dtype=np.float64)
    S = np.asarray(out.get("virial", out.get("stress", 0.0)), dtype=np.float64)
    res = dict(row="C4", package="tm", model="omat0", device="A100-80", precision=a.precision,
               structure="srtio3" if a.elements == 3 else "mix8", atoms=len(at), batch=1, outputs="efs", scope="graph",
               threads=None, status="ok", reason="", samples=len(ts))
    m = dict(elements=a.elements, spline_tol=None if a.exact else a.tol, radial="exact" if a.exact else "spline",
             per_pair_grid=os.environ.get("TM_PAIR_GRID", "1") != "0", budget_gib=a.budget or "default",
             load_s=load_s, first_call_s=first_s, ms_per_call=float(np.median(ts)), ms_min=min(ts), ms_max=max(ts),
             atom_steps_per_s=len(at) / (np.median(ts) * 1e-3), device_used_mb=(free0 - free1) / 2**20,
             memory_report=rep, notices=notices)
    if a.save_ref:
        np.savez(a.save_ref, E=E, F=F, S=S)
    if a.ref:
        r = np.load(a.ref)
        m["err"] = dict(E_per_atom=abs(E - float(r["E"])) / len(at), F_max=float(np.abs(F - r["F"]).max()),
                        S_max=float(np.abs(S - r["S"]).max()))
        res["fidelity"] = dict(E=m["err"]["E_per_atom"], F=m["err"]["F_max"], S=m["err"]["S_max"],
                               ok=m["err"]["F_max"] < 1e-2)
    res["metric"] = m
    res["provenance"] = dict(node=os.uname().nodename, time=time.strftime("%Y-%m-%dT%H:%M:%S"), ref=a.ref)
    print("C4_JSON " + json.dumps(res), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
