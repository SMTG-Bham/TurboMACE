"""Strong scaling of a fixed periodic structure with Gloo host staging. Launch with torchrun."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from bench import suite
from tests.support.halo_helpers import _cell


def _evaluate(args, comm, device, model):
    import torch
    import torch.distributed as dist
    from turbomace.domain_decomposition import DistributedAtoms, DomainSystem, Grid

    dev = torch.device(device)
    atoms = _cell(reps=args.reps)
    n = len(atoms)
    grid = Grid(atoms.cell.array, comm.size, model.r_max + args.skin, dims=args.grid)
    local = DistributedAtoms.from_replicated(atoms, grid, comm.rank, dev)
    dom = DomainSystem(model, local, comm, skin=args.skin, halo_buffer_mb=args.halo_buffer_mb)
    if model.is_hip:
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    samples, exchanges = [], []
    try:
        dist.barrier()
        start = time.perf_counter()
        first = dom.compute()
        setup = time.perf_counter() - start
        for _ in range(args.samples):
            dist.barrier()
            start = time.perf_counter()
            dom.update_ghosts()
            step = dom.compute()
            samples.append(time.perf_counter() - start)
            exchanges.append(dom._wait)
            same = (step["energy"] == first["energy"] and torch.equal(step["forces"], first["forces"])
                    and torch.equal(step["stress"], first["stress"]))
            if not comm.allreduce(torch.tensor([int(same)], device="cpu"), "min").item():
                raise RuntimeError("repeated domain evaluation changed at identical positions")
        data = dict(rank=comm.rank, device=model.device, stats=dom.stats, seconds=samples,
                    halo_exchange_seconds=exchanges, setup_and_first_call_seconds=setup,
                    peak_rss_bytes=suite._peak_rss_bytes())
        if model.is_hip:
            from turbomace import _hip_backend

            data.update(hip_device=torch.cuda.get_device_name(dev), torch_hip=torch.version.hip,
                        hip_owned_device=_hip_backend.load_backend().memory_stats(dev.index),
                        engine=model.engine.memory_report(), torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(dev),
                        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(dev))
        ranks = [None] * comm.size
        dist.all_gather_object(ranks, data)
        forces = torch.zeros((n, 3), dtype=torch.float64, device=dev)
        forces[local.ids] = first["forces"].double()
        comm.allreduce(forces)
    finally:
        dom.close()
    if comm.rank:
        return
    # Run the ordinary single-rank reference last, outside the timing and memory window.
    reference = model.compute(atoms)
    tol = 1e-10 if args.precision == "fp64" else 2e-5
    errors = {}
    for key, value in (("energy", first["energy"]), ("forces", forces.cpu().numpy()),
                       ("stress", first["stress"].cpu().numpy())):
        errors[key] = float(np.max(np.abs(value - reference[key])))
        limit = tol * max(1e-12, float(np.max(np.abs(reference[key]))))
        if not np.isfinite(errors[key]) or errors[key] > limit:
            raise ValueError(f"{key} error {errors[key]} exceeds {limit}")
    wall = np.max([row["seconds"] for row in ranks], axis=0)
    timing = suite.timing_stats(wall.tolist(), n, 1)
    timing["atom_steps_per_second"] = timing["atoms_per_second"]
    return dict(model=str(args.model), atoms=n, grid=grid.dims, precision=model.precision, torch=str(torch.__version__),
                transport="gloo", halo_buffer_mb=args.halo_buffer_mb, skin=args.skin,
                timing=timing, max_absolute_error=errors, ranks=ranks)


def main():
    import torch.distributed as dist
    from turbomace import load
    from turbomace.domain_decomposition import Comm, init_from_slurm

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="TurboMACE model supporting H, C and O")
    ap.add_argument("--device", choices=("hip", "cpu"), default="hip")
    ap.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    ap.add_argument("--reps", type=int, default=4, help="repeat count along each axis of the same cubic cell")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--skin", type=float, default=0.4)
    ap.add_argument("--halo-buffer-mb", type=float, default=256.)
    ap.add_argument("--grid", type=int, nargs=3)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.samples < 1 or args.reps < 1 or args.skin < 0 or not np.isfinite(args.skin):
        ap.error("use positive samples and reps and a finite nonnegative skin")
    if args.grid is not None and min(args.grid) <= 0:
        ap.error("each grid dimension must be positive")
    os.environ["TM_DD_SHM"] = "0"
    rank, _, device = init_from_slurm("gloo", device=args.device)
    try:
        target = device.replace("cuda:", "hip:")
        model = load(args.model, device=target, precision=args.precision)
        result = _evaluate(args, Comm(), device, model)
        if rank == 0:
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(f"{result['atoms']} atoms {result['grid']} {result['timing']['atoms_per_second']:.1f} atom-steps/s")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
