#!/usr/bin/env python
"""Time the CPU engine on SrTiO3 supercells as a periodic graph or as one domain with a halo (#293; copied for #312 with an output digest).

Runs whichever TurboMACE the running Python imports. Both graph kinds go through the raw engine call
(model.engine.compute) on a graph built once (fixed version), energy + forces + virial.

  --graph periodic   the native neighbour list: every edge has its reverse edge
  --graph halo       the same structure as one domain: every periodic image used as a sender becomes an explicit
                     ghost atom (zero shifts), only owned atoms receive edges, and the engine's halo copies the
                     ghosts' layer inputs from their owners and returns their gradients (as the LAMMPS CPU path does
                     for images of a rank's own atoms; here the copy is a Python callback)

Prints one JSON line per case (prefix "RESULT "); with --profile also the engine's per-op time record
(prefix "PROFILE ", ms per call).
"""
import argparse
import hashlib
import json
import os
import resource
import time

import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
DEFAULT_MODEL = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace"


def srtio3(n_atoms):
    from ase import Atoms

    n = round((n_atoms / 5) ** (1 / 3))
    if 5 * n ** 3 != n_atoms:
        raise SystemExit(f"--sizes: {n_atoms} is not 5 n^3")
    a = 3.905
    unit = Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                 cell=[a, a, a], pbc=True)
    at = unit * (n, n, n)
    at.rattle(0.02, seed=1)
    return at


def periodic_graph(at, model):
    from turbomace.neighbors import build_graph

    g, _, _ = build_graph([at], model.r_max, model.species_of)
    n = len(at)
    return dict(pos=np.ascontiguousarray(g.positions, dtype=np.float64),
                species=np.ascontiguousarray(g.species, dtype=np.int32),
                sender=np.ascontiguousarray(g.sender, dtype=np.int32),
                receiver=np.ascontiguousarray(g.receiver, dtype=np.int32),
                shifts=np.ascontiguousarray(g.shifts, dtype=np.float64), N=n, n_own=n)


def halo_graph(p, cell):
    """The periodic graph p as one domain with explicit ghosts. The engine forms vec = pos[receiver] -
    pos[sender] + shift, so the ghost of sender s on an edge with shift sh sits at pos[s] - sh."""
    n = p["N"]
    img = np.rint(p["shifts"] @ np.linalg.inv(cell)).astype(np.int64)
    cross = np.any(img != 0, axis=1)
    keys = np.concatenate([p["sender"][cross, None].astype(np.int64), img[cross]], axis=1)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    owner = uniq[:, 0]
    gpos = p["pos"][owner] - uniq[:, 1:].astype(np.float64) @ cell
    sender = p["sender"].copy()
    sender[cross] = (n + inverse).astype(np.int32)
    # peers: the c-th image of an owned row goes to peer c, so a row appears once per peer
    order = np.argsort(owner, kind="stable")
    so = owner[order]
    first = np.r_[True, so[1:] != so[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(so)), 0))
    rank = np.arange(len(so)) - start
    send_rows, recv_rows, off = [], [], [0]
    for c in range(int(rank.max()) + 1 if len(rank) else 0):
        sel = order[rank == c]
        send_rows.append(owner[sel])
        recv_rows.append(n + sel)
        off.append(off[-1] + len(sel))
    cat = lambda xs: np.ascontiguousarray(np.concatenate(xs) if xs else np.zeros(0), dtype=np.int32)  # noqa: E731
    return dict(pos=np.ascontiguousarray(np.concatenate([p["pos"], gpos])),
                species=np.ascontiguousarray(np.concatenate([p["species"], p["species"][owner]]), dtype=np.int32),
                sender=np.ascontiguousarray(sender, dtype=np.int32), receiver=p["receiver"],
                shifts=np.zeros_like(p["shifts"]), N=n + len(owner), n_own=n, owner=owner,
                send_rows=cat(send_rows), recv_rows=cat(recv_rows), off=off,
                ghost_sender_edges=int(cross.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    ap.add_argument("--sizes", default="320,1080")
    ap.add_argument("--graph", choices=("periodic", "halo"), default="periodic")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--model", default=os.environ.get("TM_BENCH_MODEL", DEFAULT_MODEL))
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    import turbomace
    from turbomace import _isa

    model = turbomace.load(args.model, device="cpu", precision=args.precision)
    eng = model.engine
    threads = int(_isa.cpu.num_threads())
    version = 0
    for n_atoms in [int(s) for s in args.sizes.split(",") if s]:
        at = srtio3(n_atoms)
        g = periodic_graph(at, model)
        if args.graph == "halo":
            g = halo_graph(g, at.cell.array)

            def exchange(reverse, cols, send, recv):
                recv[:] = send

            eng.set_halo(g["off"], g["send_rows"], g["off"], g["recv_rows"], 0, exchange)
        N, n_own, E = g["N"], g["n_own"], len(g["sender"])
        system = np.zeros(N, dtype=np.int32)
        energy, forces, virial, node_e = np.zeros(1), np.zeros((N, 3)), np.zeros((1, 3, 3)), np.zeros(N)
        version += 1

        def call():
            eng.compute(g["pos"], g["species"], system, g["sender"], g["receiver"], g["shifts"], 1, version, True,
                        True, energy, forces, virial, node_e)

        reps = args.repeats or (50 if n_atoms <= 64 else 20 if n_atoms <= 400 else 10 if n_atoms <= 2000 else 4)
        warm = 3 if n_atoms < 5000 else 1
        t0 = time.perf_counter()
        call()
        first_ms = (time.perf_counter() - t0) * 1e3
        for _ in range(warm):
            call()
        if args.profile:
            eng.set_profiling(True)
            eng.reset_profile()
        ts = []
        for _ in range(reps):
            t1 = time.perf_counter()
            call()
            ts.append(time.perf_counter() - t1)
        a = np.asarray(ts) * 1e3
        med = float(np.median(a))
        e_own = float(node_e[:n_own].sum())
        f_own = forces[:n_own].copy()
        if args.graph == "halo":
            np.add.at(f_own, g["owner"], forces[n_own:])
        out = {"case": f"SrTiO3-{n_atoms}-{args.precision}-{args.graph}-t{threads}", "graph": args.graph,
               "model": os.path.basename(args.model), "notices": list(getattr(eng, "notices", ()) or ()),
               "atoms": n_atoms, "rows": N, "ghosts": N - n_own, "edges": E,
               "ghost_sender_edges": g.get("ghost_sender_edges", 0), "precision": args.precision,
               "threads": threads, "isa": _isa.name, "tag": args.tag, "first_ms": first_ms, "median_ms": med,
               "min_ms": float(a.min()), "max_ms": float(a.max()), "q1_ms": float(np.percentile(a, 25)),
               "q3_ms": float(np.percentile(a, 75)), "spread_pct": float(100 * (a.max() - a.min()) / med),
               "n": int(a.size), "energy_per_atom": e_own / n_atoms, "fmax": float(np.abs(f_own).max()),
               "fsum": float(np.abs(f_own.sum(axis=0)).max()),
               "atom_steps_per_s": n_atoms / (med * 1e-3),
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
               "owned_rows": int(eng.owned_rows), "profiled": bool(args.profile),
               "sha": hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in (energy, forces, virial, node_e))).hexdigest()[:16],
               "env": {k: v for k, v in os.environ.items() if k.startswith("TM_CONV") or k.startswith("TM_HALO") or k in ("TM_ISA",)}}
        print("RESULT " + json.dumps(out), flush=True)
        if args.profile:
            P = eng.profile()
            calls = max(1, int(P["calls"]))
            by = {}
            for o in P["ops"]:
                by["fwd " + o["name"]] = by.get("fwd " + o["name"], 0.0) + o["forward_ms"] / calls
                by["bwd " + o["name"]] = by.get("bwd " + o["name"], 0.0) + o["backward_ms"] / calls
            stages = {k: v / calls for k, v in P["stages"].items()}
            print("PROFILE " + json.dumps({"case": out["case"], "tag": args.tag, "model": out["model"], "calls": calls,
                                           "total_ms": P["total_ms"] / calls, "by_name": by, "stages": stages}),
                  flush=True)
            eng.set_profiling(False)
        if args.graph == "halo":
            eng.clear_halo()


if __name__ == "__main__":
    main()
