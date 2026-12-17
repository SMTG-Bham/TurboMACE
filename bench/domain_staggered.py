"""Four-rank CUDA benchmark for conditional cut planes on heterogeneous cells.

torchrun --standalone --nproc-per-node=4 -m bench.domain_staggered model.tmace
"""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from ase.build import bulk

from turbomace import load
from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--reps", type=int, default=16)
    parser.add_argument("--precision", default="fp64")
    args = parser.parse_args()
    rank, size, dev = init_from_slurm()
    if size != 4:
        raise ValueError("run with four ranks")
    tm = load(args.model, device=dev, precision=args.precision)
    comm = Comm()
    whole = bulk("Si", cubic=True, a=5.43) * ((args.reps,) * 3)
    x, y, _ = whole.get_scaled_positions().T
    rng = np.random.default_rng(515)
    cases = {"uniform": whole,
             "diagonal": whole[((x < .5) == (y < .5)) | (rng.random(len(x)) < .3)],
             "cavity": whole[(x - .35)**2 + (y - .35)**2 > .28**2]}
    for label, atoms in cases.items():
        grid = Grid(atoms.cell.array, size, tm.r_max + .4, dims=(2, 2, 1))
        local = DistributedAtoms.from_replicated(atoms, grid, rank, dev)
        dom = DomainSystem(tm, local, comm, skin=.4)
        ref = dom.compute()
        forces = torch.zeros((len(atoms), 3), device=dev, dtype=torch.float64)
        forces[local.ids] = ref["forces"]
        comm.allreduce(forces)
        # Warm both repartitioning paths before recording setup costs.
        for mode in (False, True):
            dom.rebalance("edges", staggered=mode)
            dom.compute()
        for staggered in (False, True, True, False):
            dist.barrier()
            torch.cuda.synchronize()
            t0 = perf_counter()
            dom.rebalance("edges", staggered=staggered)
            torch.cuda.synchronize()
            setup = (perf_counter() - t0) * 1000
            for _ in range(5):
                out = dom.compute()
            torch.testing.assert_close(out["forces"], forces[local.ids], atol=1e-9, rtol=1e-9)
            torch.testing.assert_close(out["stress"], ref["stress"], atol=1e-10, rtol=1e-9)
            np.testing.assert_allclose(out["energy"], ref["energy"], rtol=1e-10)
            times = []
            torch.cuda.reset_peak_memory_stats()
            for _ in range(5):
                dist.barrier()
                torch.cuda.synchronize()
                t0 = perf_counter()
                for _ in range(32):
                    dom.compute()
                torch.cuda.synchronize()
                elapsed = torch.tensor([(perf_counter() - t0) * 1000 / 32], device=dev)
                times.append(float(comm.allreduce(elapsed, "max")[0]))
            peak = torch.tensor([torch.cuda.max_memory_allocated() / 2**20, setup], device=dev)
            peak, setup = comm.allreduce(peak, "max").tolist()
            if rank == 0:
                print(label, len(atoms), staggered, "active", grid.staggered, "edge_max_mean", dom.stats["edges_imbalance"],
                      "setup_ms", setup, "ms", median(times), "atoms/s", 1000 * len(atoms) / median(times),
                      "peak_torch_MiB", peak, "samples", times, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
