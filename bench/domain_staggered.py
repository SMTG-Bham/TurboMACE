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
from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm, run_md


def trajectory(tm, atoms, comm, dev, steps, label, alternative):
    """Time complete NVE from identical conditions, including partitioning and migrations."""
    reference = None
    for staggered in (False, alternative, alternative, False):
        grid = Grid(atoms.cell.array, comm.size, tm.r_max + .4, dims=(2, 2, 1))
        local = DistributedAtoms.from_replicated(atoms, grid, comm.rank, dev)
        dom = DomainSystem(tm, local, comm, skin=.4)
        dist.barrier()
        torch.cuda.synchronize()
        t0 = perf_counter()
        dom.rebalance("edges", staggered=staggered)
        log = run_md(dom, steps, timestep=.5, seed=515, log_interval=steps)
        torch.cuda.synchronize()
        elapsed = torch.tensor([(perf_counter() - t0) * 1000 / steps], device=dev)
        ms = float(comm.allreduce(elapsed, "max")[0])
        state = torch.zeros((len(atoms), 7), device=dev, dtype=torch.float64)
        state[local.ids, :3] = local.positions + local.image.double() @ torch.as_tensor(grid.cell, device=dev)
        state[local.ids, 3:6] = local.velocities
        state[local.ids, 6] = 1.
        comm.allreduce(state)
        assert bool((state[:, 6] == 1).all())
        if reference is None:
            reference = state
        err = float((state - reference).abs().max())
        if comm.rank == 0:
            print("NVE", label, staggered, "ms/step", ms, "atom-steps/s", 1000 * len(atoms) / ms,
                  "rebuilds", dom.stats["rebuilds"], "last", log[-1], "max_state_delta", err, flush=True)
        torch.testing.assert_close(state, reference, atol=1.e-8, rtol=0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--reps", type=int, default=16)
    parser.add_argument("--precision", choices=["fp64", "fp32"], default="fp64")
    parser.add_argument("--steps", type=int, default=0, help="also compare complete fp64 NVE runs")
    parser.add_argument("--auto", action="store_true", help="test the automatic selector against shared planes")
    args = parser.parse_args()
    alternative = "auto" if args.auto else True
    if args.steps < 0 or (args.steps and args.precision != "fp64"):
        parser.error("--steps requires a nonnegative count and fp64")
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
        for mode in (False, alternative):
            dom.rebalance("edges", staggered=mode)
            dom.compute()
        for staggered in (False, alternative, alternative, False):
            dist.barrier()
            torch.cuda.synchronize()
            t0 = perf_counter()
            dom.rebalance("edges", staggered=staggered)
            torch.cuda.synchronize()
            setup = (perf_counter() - t0) * 1000
            for _ in range(5):
                out = dom.compute()
            differences = torch.tensor([
                abs(out["energy"] - ref["energy"]) / len(atoms),
                float((out["forces"] - forces[local.ids]).abs().max()),
                float((out["stress"] - ref["stress"]).abs().max()),
            ], dtype=torch.float64, device=dev)
            errors = np.array(comm.allreduce(differences, "max").tolist())
            limits = [5e-10, 1e-9, 1e-10] if args.precision == "fp64" else [5e-7, 1e-5, 5e-8]
            if not np.all(errors <= limits):
                raise AssertionError((label, staggered, errors, limits))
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
                      "peak_torch_MiB", peak, "samples", times, "errors", errors.tolist(), flush=True)
        if args.steps:
            trajectory(tm, atoms, comm, dev, args.steps, label, alternative)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
