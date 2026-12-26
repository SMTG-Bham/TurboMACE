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


def _memory(model, dev):
    data = dict(peak_rss_bytes=suite._peak_rss_bytes())
    if model.is_hip:
        import torch
        from turbomace import _hip_backend

        data.update(hip_device=torch.cuda.get_device_name(dev), torch_hip=torch.version.hip,
                    hip_owned_device=_hip_backend.load_backend().memory_stats(dev.index),
                    engine=model.engine.memory_report(), torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(dev),
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(dev))
    return data


def _run(args, model, atoms, grid):
    from turbomace.md import MD, NVE, NVT, Langevin
    from turbomace.relax import FIRE, LBFGS, ExpCell, NoCell, Relaxation

    common = dict(skin=args.skin, domains=grid, halo_buffer_mb=args.halo_buffer_mb,
                  balance=args.balance if grid is not None else None)
    if args.mode in ("nve", "langevin"):
        ensemble = NVE() if args.mode == "nve" else NVT(Langevin(friction=0.02))
        sim = MD(model, ensemble=ensemble, noise="hash", timestep=args.timestep, seed=13, log_interval=1,
                 log_stress=True, **common)
        return sim.run(atoms, steps=args.steps, return_stats=True)
    sim = Relaxation(model, optimizer=FIRE() if args.mode == "fire" else LBFGS(),
                     cell=ExpCell() if args.mode == "lbfgs-cell" else NoCell(), **common)
    return sim.run(atoms, steps=args.steps, fmax=1e-8, return_stats=True)


def _snapshot(result):
    a = result.atoms
    values = dict(energy=np.asarray(result.energy), positions=a.positions.copy(), cell=a.cell.array.copy(),
                  forces=a.get_forces())
    if "stress" in a.calc.results:
        values["stress"] = a.get_stress()
    if hasattr(result, "log"):
        values["velocities"] = a.get_velocities()
        for key in ("energy", "kinetic", "conserved", "pressure"):
            values["log_" + key] = np.asarray(result.log[key])
    return values


def _check(values, reference, precision):
    if set(values) != set(reference):
        raise ValueError("domain and single-process outputs differ")
    errors = {}
    for key, value in values.items():
        expected = reference[key]
        if value.shape != expected.shape:
            raise ValueError(f"{key} shape changed from {expected.shape} to {value.shape}")
        errors[key] = float(np.max(np.abs(value - expected)))
        limit = (1e-9 if precision == "fp64" else 2e-5) * max(1.0, float(np.max(np.abs(expected))))
        if not np.isfinite(errors[key]) or errors[key] > limit:
            raise ValueError(f"{key} error {errors[key]} exceeds {limit}")
    return errors


def _simulation(args, comm, device, model):
    from contextlib import ExitStack
    from unittest.mock import patch

    import torch
    import torch.distributed as dist
    from turbomace.domain_decomposition import Comm, DomainSystem, Grid

    atoms = _cell(reps=args.reps)
    if args.weak:
        atoms *= tuple(args.grid)
    atoms.set_velocities(np.random.default_rng(3).normal(0, 0.01, size=(len(atoms), 3)))
    grid = Grid(atoms.cell.array, comm.size, model.r_max + args.skin, dims=args.grid)
    dev = torch.device(device)
    warm, _ = _run(args, model, atoms, grid)
    warm.domain.close()
    if warm.failed or warm.steps == 0:
        raise RuntimeError("domain warm-up failed or took no steps")
    expected_steps = warm.steps
    del warm
    if model.is_hip:
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    timings = []

    def timed(f):
        def wrapper(*a, **k):
            start = time.perf_counter()
            out = f(*a, **k)
            row[f.__name__ + "_seconds"] += time.perf_counter() - start
            if f.__name__ == "compute":
                row["feature_exchange_seconds"] += a[0]._wait
                row["evaluations"] += 1
            return out
        return wrapper

    # Include construction, rebuilds and the gather in wall time. Communication within build and
    # compute is also counted under exchange/allreduce, so these timers must not be added together.
    with ExitStack() as stack:
        for cls, name in ((Comm, "exchange"), (Comm, "allreduce"), (DomainSystem, "build"), (DomainSystem, "compute")):
            stack.enter_context(patch.object(cls, name, timed(getattr(cls, name))))
        for sample in range(args.samples):
            row = dict(exchange_seconds=0., allreduce_seconds=0., feature_exchange_seconds=0., build_seconds=0.,
                       compute_seconds=0., evaluations=0)
            dist.barrier()
            start = time.perf_counter()
            result, stats = _run(args, model, atoms, grid)
            if model.is_hip:
                torch.cuda.current_stream(dev).synchronize()
            row.update(wall_seconds=time.perf_counter() - start, rebuilds=stats.rebuilds,
                       last_domain=dict(result.domain.stats))
            timings.append(row)
            result.domain.close()
            if result.failed or result.steps != expected_steps:
                raise RuntimeError("domain simulation failed or changed its step count")
            current = _snapshot(result)
            if sample == 0:
                first = current
            else:
                _check(current, first, args.precision)
    data = dict(rank=comm.rank, device=model.device, samples=timings, **_memory(model, dev))
    ranks = [None] * comm.size
    dist.all_gather_object(ranks, data)
    if comm.rank:
        return
    ref, _ = _run(args, model, atoms, None)
    if ref.failed or ref.steps != expected_steps:
        raise RuntimeError("single-device reference failed or took a different number of steps")
    errors = _check(first, _snapshot(ref), args.precision)
    times = np.array([[sample["wall_seconds"] for sample in r["samples"]] for r in ranks])
    timing = suite.timing_stats(times.max(axis=0), len(atoms) * expected_steps, expected_steps)
    timing["atom_steps_per_second"] = timing.pop("atoms_per_second")
    timing["steps_per_second"] = timing.pop("systems_per_second")
    return dict(model=str(args.model), mode=args.mode, atoms=len(atoms), grid=grid.dims, precision=model.precision,
                steps=expected_steps, scaling="weak" if args.weak else "strong", balance=args.balance, skin=args.skin,
                ranks=ranks, torch=str(torch.__version__), transport="gloo", halo_buffer_mb=args.halo_buffer_mb,
                timing=timing, max_absolute_error=errors)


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
                    **_memory(model, dev))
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
    ap.add_argument("--mode", choices=("evaluate", "nve", "langevin", "fire", "lbfgs", "lbfgs-cell"), default="evaluate")
    ap.add_argument("--weak", action="store_true", help="repeat the base cell by the rank grid for weak scaling")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--balance", type=float, help="maximum to mean busy time threshold for load balancing")
    ap.add_argument("--timestep", type=float, default=0.05)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.samples < 1 or args.reps < 1 or args.skin < 0 or not np.isfinite(args.skin):
        ap.error("use positive samples and reps and a finite nonnegative skin")
    if args.grid is not None and min(args.grid) <= 0:
        ap.error("each grid dimension must be positive")
    if args.weak and (args.grid is None or args.mode == "evaluate"):
        ap.error("--weak requires a simulation mode and an explicit grid")
    if args.mode != "evaluate" and (args.skin <= 0 or args.steps <= 0):
        ap.error("simulation needs positive skin and steps")
    if args.balance is not None and (args.mode == "evaluate" or not np.isfinite(args.balance) or args.balance < 1):
        ap.error("use --balance >= 1 for simulations")
    os.environ["TM_DD_SHM"] = "0"
    rank, _, device = init_from_slurm("gloo", device=args.device)
    try:
        target = device.replace("cuda:", "hip:")
        model = load(args.model, device=target, precision=args.precision)
        measure = _evaluate if args.mode == "evaluate" else _simulation
        result = measure(args, Comm(), device, model)
        if rank == 0:
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(f"{result['atoms']} atoms {result['grid']} {result['timing']['atom_steps_per_second']:.1f} atom-steps/s")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
