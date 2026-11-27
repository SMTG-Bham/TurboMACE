"""allreduce_rows.py -- what one gathered constraint call exchanges (#514): the all-reduce of an ``N x 3`` float64 field
(positions, velocities or forces, by atom id) between the job's ranks, at several N, next to the same call for the
``C x 3`` rows of the constrained atoms only (the sparse exchange). Rank 0 prints ``AR {json}`` lines (best and mean of
20 calls, CUDA events). Launch: ``python -m torch.distributed.run --nproc_per_node=P allreduce_rows.py``."""
import json

import torch
import torch.distributed as dist

from turbomace.domain_decomposition import init_from_slurm

rank, size, device = init_from_slurm("nccl")
for n in (3_000, 30_000, 300_000, 1_000_000, 3_000_000, 10_000_000):
    for frac in (1.0, 0.1, 0.01):
        rows = max(int(n * frac), 1)
        x = torch.zeros((rows, 3), dtype=torch.float64, device=device)
        for _ in range(3):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(20):
            dist.barrier()
            ev0.record()
            dist.all_reduce(x)
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1))
        if rank == 0:
            print("AR " + json.dumps(dict(ranks=size, atoms=n, rows=rows, mb=round(rows * 24 / 2**20, 2),
                                          best_ms=round(min(times), 4), mean_ms=round(sum(times) / len(times), 4))),
                  flush=True)
dist.destroy_process_group()
