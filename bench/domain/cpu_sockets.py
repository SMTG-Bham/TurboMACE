"""One CPU domain per socket (#577): time per ``DomainSystem.compute`` (energy, forces, stress) of rattled FCC Cu on
the CPU, one gloo process per domain, appended as a JSON line (the slowest rank's time per call). Run one task per
rank, threads bound, for example on a two-socket node with 2 x 48 cores::

    export OMP_PLACES=cores OMP_PROC_BIND=close OPENBLAS_NUM_THREADS=1
    OMP_NUM_THREADS=96 srun -n 1 -c 96 --cpu-bind=cores python bench/domain/cpu_sockets.py --model M --reps 30 30 28 --out r.jsonl
    OMP_NUM_THREADS=48 srun -n 2 -c 48 --cpu-bind=cores -m block:block python bench/domain/cpu_sockets.py --model M --reps 30 30 28 --out r.jsonl

Each rank prints its CPUs and NUMA nodes, so the binding can be checked. See ``bench/domain/cpu_sockets.md``.
"""

import argparse
import glob
import json
import os
import statistics
import time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="a .tmace file (the #577 runs: MACE-MP-0 medium)")
ap.add_argument("--reps", type=int, nargs=3, required=True)
ap.add_argument("--precision", default="fp64")
ap.add_argument("--warm", type=int, default=2)
ap.add_argument("--timed", type=int, default=10)
ap.add_argument("--out", required=True)
a = ap.parse_args()

import numpy as np
import torch
import torch.distributed as dist
from ase.build import bulk
from turbomace import load
from turbomace.domain_decomposition import (
    Comm,
    DistributedAtoms,
    DomainSystem,
    Grid,
    init_from_slurm,
)

rank, size, dev = init_from_slurm("gloo", device="cpu")
cpus = sorted(os.sched_getaffinity(0))
nodes = sorted({int(os.path.basename(p)[4:]) for c in cpus for p in glob.glob(f"/sys/devices/system/cpu/cpu{c}/node*")})
import turbomace._core as _core  # noqa: E402

engine_threads = _core.num_threads()  # the calling thread's OpenMP count, which the CPU engine uses
print(f"rank {rank}/{size}: {len(cpus)} cpus {cpus[0]}-{cpus[-1]}, NUMA {nodes}, OMP_NUM_THREADS="
      f"{os.environ.get('OMP_NUM_THREADS')}, engine threads {engine_threads}, torch threads {torch.get_num_threads()}",
      flush=True)
if os.environ.get("OMP_NUM_THREADS") and engine_threads != int(os.environ["OMP_NUM_THREADS"]):
    # torch applies MKL_NUM_THREADS to the main thread's OpenMP count when it starts its pool
    raise SystemExit(f"the engine would run {engine_threads} threads, not OMP_NUM_THREADS (MKL_NUM_THREADS set?)")

at = bulk("Cu", "fcc", a=3.61, cubic=True) * tuple(a.reps)
rng = np.random.default_rng(12345)
at.positions += rng.uniform(-0.05, 0.05, size=at.positions.shape)  # as LAMMPS displace_atoms random 0.05
tm = load(a.model, device="cpu", precision=a.precision)
grid = Grid(at.cell.array, size, tm.r_max)
da = DistributedAtoms.from_replicated(at, grid, rank, dev)
comm = Comm()
dom = DomainSystem(tm, da, comm)
t0 = time.perf_counter()
dom.build()
t_build = time.perf_counter() - t0
times, waits, spins, copies = [], [], [], []
shm = dom._shm if dom._shm is not None and dom._shm.on else None
for k in range(a.warm + a.timed):
    dist.barrier()
    t0 = time.perf_counter()
    s0 = (shm.wait_s, shm.copy_s) if shm else (0.0, 0.0)
    out = dom.compute(forces=True, stress=True)
    t = torch.tensor([time.perf_counter() - t0], dtype=torch.float64)
    comm.allreduce(t, "max")  # the slowest rank
    if k >= a.warm:
        times.append(float(t[0]))
        waits.append(dom._wait)
        if shm:  # the shared-memory halo: waiting for the neighbours, and copying
            spins.append(shm.wait_s - s0[0])
            copies.append(shm.copy_s - s0[1])
rec = dict(atoms=len(at), precision=a.precision, ranks=size, threads=int(os.environ.get("OMP_NUM_THREADS", "0")),
           dims=list(grid.dims), median_s=statistics.median(times), min_s=min(times), times=times,
           build_s=t_build, energy=out["energy"], owned=dom.stats["owned"], ghosts=dom.stats["ghosts"],
           halo_wait_s_rank0=statistics.median(waits),
           transport="shm" if shm else ("gloo" if size > 1 else "none"),
           halo_spin_s_rank0=statistics.median(spins) if spins else None,
           halo_copy_s_rank0=statistics.median(copies) if copies else None, numa=nodes,
           job=os.environ.get("SLURM_JOB_ID"))
if rank == 0:
    print(json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
dist.destroy_process_group()
