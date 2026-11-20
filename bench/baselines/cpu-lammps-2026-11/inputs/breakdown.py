#!/usr/bin/env python
"""#312: the LAMMPS CPU pair style's graph replayed on the bare engine, to split its gap to the bare engine.

SrTiO3 n^3 x 5 atoms (cpu_case_bench.srtio3), MACE-OMAT-0 medium, energy + forces + virial, cached graph (fixed
version). Variants (one model each):
  A  periodic graph at the model cutoff, Cartesian shifts (the bare engine: cpu_case_bench --mode graph)
  B  periodic graph at cutoff + skin (the skin pairs LAMMPS keeps in its graph between list rebuilds)
  C  B as LAMMPS hands it to the engine on one rank: periodic images as explicit ghost rows (only owned
     receivers), zero shifts, the halo of image peers with a copy callback (chunk 256), as lammps_cpu.cpp does
Wall time per call (profiling off), then the engine's time record (stages, conv) over as many calls, then
the cost of a graph rebuild (calls with a new version each). Run with TM_CONV_FUSE=0 to see the unfused conv.
Prints one JSON line per (size, variant), prefix "BREAK ".
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/supervisor")
from cpu_case_bench import srtio3, stats  # noqa: E402


def domain(g, n, cell):
    """Explicit-ghost graph of the periodic images graph g (int32 image indices)."""
    snd = np.asarray(g.sender, dtype=np.int64)
    rcv = np.asarray(g.receiver, dtype=np.int32)
    img = np.asarray(g.shifts, dtype=np.int64)
    assert np.abs(img).max() <= 1, "cell smaller than the cutoff"
    code = (img[:, 0] + 1) * 9 + (img[:, 1] + 1) * 3 + (img[:, 2] + 1)
    is_img = code != 13
    key = snd[is_img] * 27 + code[is_img]
    uk, inv = np.unique(key, return_inverse=True)
    owner = uk // 27
    uc = uk % 27
    nvec = np.stack([uc // 9 - 1, (uc // 3) % 3 - 1, uc % 3 - 1], axis=1).astype(np.float64)
    pos = np.asarray(g.positions, dtype=np.float64)
    gpos = pos[owner] - nvec @ cell  # vec = pos[r] - ghost = pos[r] - pos[s] + n . cell
    sender = snd.copy()
    sender[is_img] = n + inv
    first = np.searchsorted(owner, owner, side="left")
    c = np.arange(len(uk)) - first  # c-th image of its owner -> peer c (a row once per peer)
    order = np.lexsort((owner, c))
    counts = np.bincount(c) if len(c) else np.zeros(0, dtype=np.int64)
    off = [0] + list(np.cumsum(counts).astype(np.int64))
    species = np.concatenate([np.asarray(g.species, dtype=np.int32), np.asarray(g.species, dtype=np.int32)[owner]])
    return dict(pos=np.concatenate([pos, gpos]), species=species, sender=sender.astype(np.int32), receiver=rcv,
                N=n + len(uk), n_own=n, ghosts=len(uk), send_rows=owner[order].astype(np.int32),
                recv_rows=(n + order).astype(np.int32), off=[int(v) for v in off])


def summarize(prof, calls):
    st = {k: v / calls for k, v in prof["stages"].items()}
    fwd = sum(o["forward_ms"] for o in prof["ops"]) / calls
    bwd = sum(o["backward_ms"] for o in prof["ops"]) / calls
    conv = sum(o["forward_ms"] + o["backward_ms"] for o in prof["ops"] if o["name"] == "conv") / calls
    first = sum(o["forward_ms"] + o["backward_ms"] for o in prof["ops"][:1]) / calls
    return {"prof_total_ms": prof["total_ms"] / calls, "ops_ms": fwd + bwd, "fwd_ms": fwd, "bwd_ms": bwd,
            "conv_ms": conv, "stages_ms": st, "first_op_ms": first}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--precision", default="fp32")
    p.add_argument("--sizes", default="1080,10985")
    p.add_argument("--skin", type=float, default=0.5)
    p.add_argument("--variants", default="A,B,C")
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--model", default="/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    import turbomace
    from turbomace import _isa, next_graph_version
    from turbomace.neighbors import build_graph

    for n_atoms in [int(s) for s in a.sizes.split(",")]:
        at = srtio3(n_atoms)
        cell = np.asarray(at.cell.array, dtype=np.float64)
        reps = 10 if n_atoms < 5000 else 4
        for var in a.variants.split(","):
            model = turbomace.load(a.model, device="cpu", precision=a.precision)
            rc = model.r_max + (0.0 if var == "A" else a.skin)
            eng = model.engine
            if var in ("A", "B"):
                g, _, _ = build_graph([at], rc, model.species_of)
                g.version = next_graph_version()
                E, N, ghosts = len(g.sender), len(at), 0

                def call(version=None):
                    if version is not None:
                        g.version = version
                    model.compute_graph(g, forces=True, virial=True)
            else:
                gi, _, _ = build_graph([at], rc, model.species_of, images=True)
                d = domain(gi, len(at), cell)
                E, N, ghosts = len(d["sender"]), d["N"], d["ghosts"]
                shifts = np.zeros((E, 3))
                system = np.zeros(N, dtype=np.int32)
                energy, forces, virial, node_e = np.zeros(1), np.zeros((N, 3)), np.zeros((1, 3, 3)), np.zeros(N)

                def exchange(reverse, cols, send, recv):  # image peers only: send layout = receive layout
                    recv[:] = send

                eng.set_halo(d["off"], d["send_rows"], d["off"], d["recv_rows"],
                             min(a.chunk, max(1, eng.halo_width)), exchange)
                ver = [next_graph_version()]

                def call(version=None):
                    if version is not None:
                        ver[0] = version
                    eng.compute(d["pos"], d["species"], system, d["sender"], d["receiver"], shifts, 1, ver[0],
                                True, True, energy, forces, virial, node_e)
            call()
            for _ in range(2 if n_atoms < 5000 else 1):
                call()
            ts = []
            for _ in range(reps):
                t = time.perf_counter()
                call()
                ts.append(time.perf_counter() - t)
            eng.set_profiling(True)
            eng.reset_profile()
            for _ in range(reps):
                call()
            prof = summarize(eng.profile(), reps)
            eng.reset_profile()
            rb = []
            for _ in range(2):  # graph rebuilds: a new version each call
                t = time.perf_counter()
                call(next_graph_version())
                rb.append(time.perf_counter() - t)
            reb = summarize(eng.profile(), 2)
            eng.set_profiling(False)
            out = {"tag": a.tag, "variant": var, "atoms": n_atoms, "precision": a.precision, "skin": a.skin,
                   "rows": N, "ghosts": ghosts, "edges": E, "isa": _isa.name,
                   "threads": int(_isa.cpu.num_threads()), "conv_fuse": os.environ.get("TM_CONV_FUSE", ""),
                   **stats(ts), **prof, "rebuild_call_ms": 1e3 * float(np.median(rb)),
                   "rebuild_graph_ms": reb["stages_ms"].get("graph", 0.0),
                   "rebuild_plan_ms": reb["stages_ms"].get("plan", 0.0)}
            print("BREAK " + json.dumps(out), flush=True)
            del model, eng


if __name__ == "__main__":
    main()
