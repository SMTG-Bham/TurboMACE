"""Where does ``TurboMACE.compute`` spend its time for many structures on a CUDA model? Rattled MgO
cells, energy + forces + stress.

* A  loop:      ``model.compute(a)`` for each structure
* H  host path: the host neighbour list (``build_graph``) and one engine call: ``compute(list)`` before
  it moved to the GPU list, and still its path for calls under 128 atoms
* B  one call:  ``model.compute(list)`` (GPU neighbour list, chunks under the automatic atom budget)
* C  chunks:    ``model.compute(list, max_atoms=--budget)``
* D  GPU path:  positions to the device, ``batched_neighbor_list`` on the GPU, ``compute_torch`` by hand

then one very large list in a single ``compute()`` call (it used to run out of memory), and the host and GPU
paths for single structures and small batches, which set the 128-atom threshold in ``compute``. Findings
and the A100 numbers: ``archive/PERF_NOTES-2026-10.md`` ("TurboMACE.compute on many structures").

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


def host_path(structs):
    g, cells, pbcs = build_graph(structs, model.r_max, model.species_of)
    return model._compute_built(structs, g, cells, pbcs, True, True, False, False)


def gpu_compute(structs):
    return model._compute_cuda(structs, True, True, False, False, None)


def mgo(reps, count, seed=0):
    from ase.build import bulk

    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        at = bulk("MgO", "rocksalt", a=4.21, cubic=True) * reps
        at.set_cell(at.cell @ (np.eye(3) + rng.normal(scale=0.02, size=(3, 3))), scale_atoms=True)
        at.rattle(0.05, seed=seed + i)
        out.append(at)
    return out


def per_call(fn, batches):
    t, _ = best(lambda: [fn(b) for b in batches])
    return t / len(batches)


print(f"MACE-OMAT-0 medium, {args.precision}, {torch.cuda.get_device_name()}, budget {args.budget} atoms", flush=True)
print(f"{'atoms':>6} {'count':>6} | {'A loop':>9} {'H host':>9} {'B one call':>11} {'C chunks':>9} {'D GPU path':>10} |"
      f" {'A/B':>6} {'H/B':>5} {'B/C':>5} {'B/D':>5}   (seconds per 1000 structures)", flush=True)
for size, count in ((8, 4096), (64, 1024), (216, 256), (512, 64), (1728, 16)):
    structs = structures_of(size, count, 0)
    model.compute(structs[:4])  # warm-up (spline tables, kernels)
    host_path(structs[:4])
    gpu_path(structs[:4])
    loop_n = min(count, 256)  # the loop is slow for tiny cells: time a subset, scale per structure
    t_a, _ = best(lambda: [model.compute(a) for a in structs[:loop_n]])
    t_h, _ = best(lambda: host_path(structs))
    t_b, _ = best(lambda: model.compute(structs))
    t_c, _ = best(lambda: model.compute(structs, max_atoms=args.budget))
    t_d, _ = best(lambda: gpu_path(structs))
    a, h, b, c, d = t_a / loop_n, t_h / count, t_b / count, t_c / count, t_d / count
    print(f"{len(structs[0]):>6} {count:>6} | {1e3 * a:>9.3f} {1e3 * h:>9.3f} {1e3 * b:>11.3f}"
          f" {1e3 * c:>9.3f} {1e3 * d:>10.3f} | {a / b:>6.1f} {h / b:>5.2f} {b / c:>5.2f} {b / d:>5.2f}", flush=True)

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

print("\nsingle structure per call: ms per call (H host path, G GPU path)", flush=True)
print(f"{'atoms':>6} {'H':>8} {'G':>8} {'H/G':>6}", flush=True)
for reps in ((1, 1, 1), (1, 1, 2), (1, 2, 2), (2, 2, 2), (2, 2, 3), (2, 3, 3), (3, 3, 3), (4, 4, 4)):
    batches = [[a] for a in mgo(reps, 64)]
    host_path(batches[0]), gpu_compute(batches[0])
    h, g = per_call(host_path, batches), per_call(gpu_compute, batches)
    print(f"{len(batches[0][0]):>6} {1e3 * h:>8.3f} {1e3 * g:>8.3f} {h / g:>6.2f}", flush=True)

print("\nbatches of 8-atom cells: ms per call", flush=True)
print(f"{'count':>6} {'H':>8} {'G':>8} {'H/G':>6}", flush=True)
cells = mgo((1, 1, 1), 64 * 32)
for k in (1, 2, 4, 8, 16, 32):
    batches = [cells[i:i + k] for i in range(0, 64 * k, k)]
    host_path(batches[0]), gpu_compute(batches[0])
    h, g = per_call(host_path, batches), per_call(gpu_compute, batches)
    print(f"{k:>6} {1e3 * h:>8.3f} {1e3 * g:>8.3f} {h / g:>6.2f}", flush=True)
