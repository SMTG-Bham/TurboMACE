"""tstats.py N R [R ...] -- distinct sender rows per receiver tile of R rows (the engine's tiles: internal rows sorted by
species, stable in input order) for rattled SrTiO3 of >= N atoms, in the generator's cell order and after a Morton sort
of the atoms (what a spatial key within each species would give). Also the rows a sliding row cache (the host offload's)
must fetch at least: senders of tile t that tile t-1 did not have. Prints 'TS_JSON {...}'."""
import os, sys, json, importlib.util
import numpy as np, torch
spec = importlib.util.spec_from_file_location("probe", "<project>/scratch/2026-11/dev/h-overlap/cap/probe.py")
probe = importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prof import morton_order
from turbomace.neighbors import batched_neighbor_list

n = int(sys.argv[1]); Rs = [int(x) for x in sys.argv[2:]]
at0 = probe.perovskite(n)
N = len(at0)
dev = torch.device("cuda")
res = dict(atoms=N)
for order in ("cell", "morton"):
    at = at0 if order == "cell" else at0[morton_order(at0)]
    pos = torch.as_tensor(at.positions, dtype=torch.float64, device=dev)
    cell = torch.as_tensor(at.cell.array[None], dtype=torch.float64, device=dev)
    pbc = torch.ones(1, 3, dtype=torch.bool, device=dev)
    system = torch.zeros(N, dtype=torch.int64, device=dev)
    snd, rcv, _, sh = batched_neighbor_list(pos, cell, pbc, 6.0, system, 1, compact=True, with_system=False)
    del sh, pos, system
    torch.cuda.empty_cache()
    E = int(snd.numel())
    sp = torch.as_tensor(at.numbers, device=dev)
    perm = torch.sort(sp, stable=True).indices          # internal row -> atom
    inv = torch.empty(N, dtype=torch.int32, device=dev); inv[perm] = torch.arange(N, device=dev, dtype=torch.int32)
    r_int = inv[rcv.long()]                              # receiver rows (internal), int32
    del rcv
    s_int = inv[snd.long()]
    del snd
    torch.cuda.empty_cache()
    for R in Rs:
        T = (N + R - 1) // R
        tile = r_int // R
        per_tile = torch.zeros(T, dtype=torch.int64, device=dev)
        miss = torch.zeros(T, dtype=torch.int64, device=dev)
        chunk = max(1, int(3e8 // max(1, E // T)))
        prev_s = s_int[:0].long()
        for t0 in range(0, T, chunk):
            t1 = min(T, t0 + chunk)
            m = (tile >= t0) & (tile < t1)
            key = torch.unique((tile[m] - t0).long() * N + s_int[m].long())  # tile t's senders, local key (t-t0)*N+s
            del m
            tl, ss = key // N, key % N
            per_tile[t0:t1] += torch.bincount(tl, minlength=t1 - t0)
            have = torch.isin(key, torch.cat([(tl + 1) * N + ss, prev_s]))  # also a sender of the tile before
            miss[t0:t1] += torch.bincount(tl[~have], minlength=t1 - t0)
            prev_s = ss[tl == t1 - 1 - t0]
            del key, tl, ss, have
        pt = per_tile.double()
        res[f"{order}-{R}"] = dict(tiles=T, edges=E, rows=R, snd_mean=float(pt.mean()), snd_max=float(pt.max()),
                                   snd_per_row=float(pt.sum() / N), miss_per_row=float(miss.double().sum() / N),
                                   miss_mean=float(miss.double().mean()))
        print(order, R, json.dumps(res[f"{order}-{R}"]), flush=True)
        del tile
    del r_int, s_int
    torch.cuda.empty_cache()
print("TS_JSON " + json.dumps(res), flush=True)
os._exit(0)
