"""Where does ``TurboMACE.compute`` spend its time for many structures, and would chunking or the GPU
neighbour list help? Rattled MgO cells, energy + forces + stress, on a CUDA model.

* A  loop:     ``model.compute(a)`` for each structure
* B  one call: ``model.compute(list)``, split into the host neighbour list (``build_graph``) and the engine call
* C  chunks:   ``model.compute(chunk)`` with chunks of at most ``--budget`` atoms
* D  GPU path: positions to the device, ``batched_neighbor_list`` on the GPU, ``compute_torch`` (as relax/md do)

plus one very large list in a single ``compute()`` call, to see whether it runs out of memory. Findings and
the A100 numbers: ``PERF_NOTES.md`` ("TurboMACE.compute on many structures").

    python -m bench.diagnose_compute --model build/models/mace-omat-0-medium.model --precision fp32
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.compare_common import load_mace_model  # noqa: E402
from bench.sweep_relax import structures_of  # noqa: E402
import turbomace as tm  # noqa: E402
from turbomace import next_graph_version  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402
from turbomace.neighbors import batched_neighbor_list, build_graph  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--precision", default="fp32")
p.add_argument("--budget", type=int, default=8192)
p.add_argument("--repeats", type=int, default=3)
args = p.parse_args()

dev = torch.device("cuda")
model = tm.load(export_model(load_mace_model(args.model)), device="cuda", precision=args.precision)


def sync():
    torch.cuda.synchronize()


def best(fn):
    out = None
    times = []
    for _ in range(args.repeats):
        sync()
        t = time.perf_counter()
        out = fn()
        sync()
        times.append(time.perf_counter() - t)
    return min(times), out


def gpu_path(structs):
    pos = torch.as_tensor(np.concatenate([a.positions for a in structs]), dtype=torch.float64, device=dev)
    cell = torch.as_tensor(np.stack([a.cell.array for a in structs]), dtype=torch.float64, device=dev)
    pbc = torch.as_tensor(np.stack([a.pbc for a in structs]), device=dev)
    counts = [len(a) for a in structs]
    system = torch.repeat_interleave(torch.arange(len(structs), device=dev), torch.tensor(counts, device=dev))
    species = torch.as_tensor(model.species_of(np.concatenate([a.numbers for a in structs])), device=dev)
    snd, rcv, esys, sh = batched_neighbor_list(pos, cell, pbc, model.r_max, system, len(structs))
    shifts = torch.einsum("ej,ejk->ek", sh.to(dev), cell[esys.to(dev)]).contiguous()
    return model.compute_torch(pos, species, system.to(torch.int32), snd.to(dev), rcv.to(dev), shifts,
                               len(structs), version=next_graph_version(), forces=True, virial=True)


def chunks(structs, budget):
    out, cur, n = [], [], 0
    for a in structs:
        if cur and n + len(a) > budget:
            out.append(cur)
            cur, n = [], 0
        cur.append(a)
        n += len(a)
    return out + ([cur] if cur else [])


print(f"MACE-OMAT-0 medium, {args.precision}, {torch.cuda.get_device_name()}, budget {args.budget} atoms", flush=True)
print(f"{'atoms':>6} {'count':>6} | {'A loop':>9} {'B one call':>11} {'(nl':>8} {'engine)':>8} | {'C chunks':>9} | {'D GPU path':>10} |"
      f" {'A/B':>6} {'B/C':>5} {'B/D':>5}   (seconds per 1000 structures; nl = host neighbour list)", flush=True)
for size, count in ((8, 4096), (64, 1024), (216, 256), (512, 64), (1728, 16)):
    structs = structures_of(size, count, 0)
    model.compute(structs[:4])  # warm-up (spline tables, kernels)
    gpu_path(structs[:4])
    loop_n = min(count, 256)  # the loop is slow for tiny cells: time a subset, scale per structure
    t_a, _ = best(lambda: [model.compute(a) for a in structs[:loop_n]])
    t_nl, _ = best(lambda: build_graph(structs, model.r_max, model.species_of))
    try:
        t_b, _ = best(lambda: model.compute(structs))
        b = t_b / count
    except Exception as exc:  # e.g. out of memory
        t_b, b = float("nan"), float("nan")
        print("  one call failed:", type(exc).__name__, str(exc)[:100])
        torch.cuda.empty_cache()
    t_c, _ = best(lambda: [model.compute(c) for c in chunks(structs, args.budget)])
    t_d, _ = best(lambda: gpu_path(structs))
    a, c, d = t_a / loop_n, t_c / count, t_d / count
    print(f"{len(structs[0]):>6} {count:>6} | {1e3 * a:>9.3f} {1e3 * b:>11.3f} {1e3 * t_nl / count:>8.3f} {1e3 * (b - t_nl / count):>8.3f} |"
          f" {1e3 * c:>9.3f} | {1e3 * d:>10.3f} | {a / b:>6.1f} {b / c:>5.2f} {b / d:>5.2f}", flush=True)

print("\nvery large list in one compute() call:", flush=True)
for size, count in ((8, 65536), (64, 16384)):
    structs = structures_of(size, count, 1)
    torch.cuda.empty_cache()
    try:
        t, _ = best(lambda: model.compute(structs))
        print(f"  {size} x {count} = {size * count} atoms: ok, {t:.1f} s", flush=True)
    except Exception as exc:
        print(f"  {size} x {count} = {size * count} atoms: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        torch.cuda.empty_cache()
    try:
        t, _ = best(lambda: [model.compute(c) for c in chunks(structs, args.budget)])
        print(f"    same in chunks of {args.budget} atoms: ok, {t:.1f} s", flush=True)
    except Exception as exc:
        print(f"    chunks: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
