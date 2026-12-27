"""Check and time shared PLUMED OPES histories for water on MPI ranks (#1026).

Launch with mpiexec -n 2 python -m mpi4py -m bench.shared_opes --model
water.tmace --run-dir new-shared-directory. Each MPI rank advances one
ring. Every run checks the model across ranks. The last run is a separate
instrumented continuation, excluded from the uninterrupted timings.
"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from ase.build import molecule

from bench.suite import _file_hash, _peak_rss_bytes, _runtime_metadata, _source_metadata
from turbomace import _core, load
from turbomace.pimd import PlumedBias, PlumedReplicas


_DT = .25
_PACE = 5
_ATOL = 1.e-10


class _TimedReplicas(PlumedReplicas):
    """Time unmodified agreements. A collective can include waiting for other walkers."""

    def __init__(self, comm):
        super().__init__(comm)
        self.samples = defaultdict(list)
        self.after_checkpoint = None

    def _agree(self, stage, value=None):
        start = perf_counter()
        super()._agree(stage, value)
        end = perf_counter()
        self.samples[stage].append(end - start)
        if stage == "checkpoint":
            self.after_checkpoint = end
        if stage == "shared history":
            # The production adapter reads the shared record between these two agreements.
            if self.after_checkpoint is None:
                raise RuntimeError("shared history without a checkpoint agreement")
            self.samples["read shared history"].append(start - self.after_checkpoint)
            self.after_checkpoint = None

    def profile(self, checkpoints, resume, steps):
        updates = steps + int(not resume)
        expected = {"evaluation": updates, "deposition": updates,
                    "model and inputs": 1, "shared history": checkpoints, "checkpoint": checkpoints,
                    "read shared history": checkpoints, "checkpoint step and history": int(resume)}
        for key, count in expected.items():
            if len(self.samples.get(key, [])) != count:
                raise RuntimeError(f"expected {count} agreement(s) for {key}")
        return {k: dict(count=len(v), seconds=sum(v), maximum_s=max(v)) for k, v in self.samples.items()}


def _parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="fresh directory on a shared filesystem")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="one visible GPU per local rank")
    parser.add_argument("--beads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--checkpoint-interval", type=int, default=100, help="also the OPES state write interval")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--repeats", type=int, default=2, help="pairs of direct and checkpointed timings")
    args = parser.parse_args(argv)
    interval = args.checkpoint_interval
    if interval < _PACE or interval % _PACE or args.steps < 2 * interval or args.steps % interval:
        parser.error(f"need at least two complete checkpoint intervals, each a multiple of {_PACE}")
    if args.beads < 1 or args.repeats < 1 or args.seed < 0:
        parser.error("beads and repeats must be positive and seed non-negative")
    args.run_dir = args.run_dir.resolve()
    if any(c.isspace() or c == "#" for c in str(args.run_dir)):
        parser.error("choose a directory without whitespace or # for PLUMED")
    return args


def _input(folder, interval, checkpoint):
    state = f" STATE_WFILE={folder}/STATE STATE_WSTRIDE={interval}"
    if checkpoint:
        state += f" STATE_RFILE={folder}/STATE"
    return ("UNITS LENGTH=A ENERGY=eV TIME=fs\n"
            "angle: ANGLE ATOMS=2,1,3 NOPBC\n"
            f"o: OPES_METAD ARG=angle SIGMA=0.05 PACE={_PACE} BARRIER=0.1 WALKERS_MPI FILE={folder}/KERNELS{state}\n"
            f"PRINT ARG=angle,o.bias STRIDE=1 FILE={folder}/COLVAR FMT=%.17g\n")


def _run(comm, model, atoms, args, folder, steps, *, checkpoint, profile=False, resume=False):
    import torch

    interval = args.checkpoint_interval
    path = folder / "plumed.dat"
    if not comm.rank and not resume:
        folder.mkdir()
        path.write_text(_input(folder, interval, checkpoint))
    comm.Barrier()
    group = (_TimedReplicas if profile else PlumedReplicas)(comm)
    bias = PlumedBias(path, policy="passthrough", continuation=resume)
    settings = dict(beads=args.beads, steps=steps, timestep=_DT, temperature=300., seed=args.seed, log_interval=1)
    if checkpoint:
        settings.update(checkpoint_dir=folder / f"ck{comm.rank}", checkpoint_interval=interval)
    if model.is_cuda:
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
    comm.Barrier()
    start = perf_counter()
    result = group.run(atoms.copy(), model, bias=bias, **settings)
    if model.is_cuda:
        torch.cuda.synchronize(model.device)
    seconds = perf_counter() - start
    comm.Barrier()
    if (result.failed or result.stopped or result.steps != steps or result.structure_id != comm.rank
            or not np.array_equal(result.log["step"], np.arange(steps + 1))):
        raise ValueError("incomplete or misassigned walker")
    row = dict(rank=comm.rank, seconds=seconds, peak_rss_bytes=_peak_rss_bytes(),
               torch_peak_bytes=torch.cuda.max_memory_allocated(model.device) if model.is_cuda else None)
    if profile:
        advanced = interval if resume else steps
        row["profile"] = group.profile(advanced // interval, resume, advanced)
    return row, result


def _observe(folder, result, rank, size, steps):
    colvar = np.loadtxt(folder / f"COLVAR.{rank}", ndmin=2)
    if colvar.shape != (steps + 1, 3) or not np.allclose(colvar[:, 0], np.arange(steps + 1) * _DT,
                                                        rtol=0, atol=_ATOL):
        raise ValueError(f"wrong COLVAR clock or shape for walker {rank}")
    if not np.allclose(result.log["bias"], colvar[:, 2], rtol=0, atol=_ATOL):
        raise ValueError(f"COLVAR disagrees with the sampled bias on walker {rank}")
    fields = dict(positions=result.beads, momenta=result.bead_momenta, potential=result.log["potential"],
                  bias=result.log["bias"], angle=colvar[:, 1])
    if rank == 0:
        kernels = np.loadtxt(folder / "KERNELS", ndmin=2)
        times = np.repeat(np.arange(_PACE, steps + 1, _PACE) * _DT, size)
        if (kernels.shape != (len(times), 5)
                or not np.allclose(kernels[:, 0], times, rtol=0, atol=_ATOL)):
            raise ValueError("wrong shared kernel count or clock")
        # A correct clock alone cannot detect swapped walkers.
        angles = np.stack([np.loadtxt(folder / f"COLVAR.{k}", usecols=1)[_PACE::_PACE]
                           for k in range(size)], axis=1)
        if not np.allclose(kernels[:, 1], angles.ravel(), rtol=0, atol=_ATOL):
            raise ValueError("kernel order disagrees with walker angles")
        state = np.loadtxt(folder / "STATE", ndmin=2)
        if (not len(state) or state.shape[1] != 4
                or not np.allclose(state[:, 0], steps * _DT, rtol=0, atol=_ATOL)):
            raise ValueError("missing or stale final OPES state")
        fields.update(kernels=kernels, state=state)
    if not all(np.isfinite(v).all() for v in fields.values()):
        raise ValueError(f"nonfinite output on walker {rank}")
    return fields


def _errors(reference, measured):
    if set(reference) != set(measured) or any(v.shape != measured[k].shape for k, v in reference.items()):
        raise ValueError("changed fields or shapes in the OPES comparison")
    return {k: float(np.max(np.abs(v - measured[k]))) for k, v in reference.items()}


def _summary(runs, restart, size, args):
    """Each pair shares the same PLUMED state write schedule on both sides."""
    paired, timed_errors, restart_errors = {}, {}, {}
    for run in [*runs, dict(name="restart", ranks=[pair["suffix"] for pair in restart])]:
        rows = run["ranks"]
        worst = restart_errors if run["name"] == "restart" else timed_errors
        if [row["rank"] for row in rows] != list(range(size)):
            raise ValueError("incomplete or unordered rank list")
        for row in rows:
            if not np.isfinite(row["seconds"]) or row["seconds"] <= 0:
                raise ValueError("invalid rank timing")
            for field, error in row["max_abs"].items():
                if not np.isfinite(error):
                    raise ValueError(f"nonfinite difference in {field}")
                worst[field] = max(worst.get(field, 0.), error)
        if run["name"] != "restart":
            paired[run["repeat"], run["name"]] = max(row["seconds"] for row in rows)
    medians = {}
    for name in ("plain", "checkpoint"):
        seconds = median(paired[i, name] for i in range(args.repeats))
        medians[name] = dict(seconds=seconds, bead_atom_steps_per_s=3 * args.beads * args.steps * size / seconds)
    changes = [paired[i, "checkpoint"] / paired[i, "plain"] - 1. for i in range(args.repeats)]
    return dict(medians=medians, checkpoint_fraction=changes, median_checkpoint_fraction=median(changes),
                timed_max_abs=timed_errors, restart_max_abs=restart_errors, restart_atol=_ATOL,
                passed=not any(timed_errors.values()) and all(e <= _ATOL for e in restart_errors.values()))


def _device(comm, device):
    if device == "cpu":
        return device
    from mpi4py import MPI
    import torch

    local = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        count = torch.cuda.device_count()
        if count != 1 and count < local.size:
            raise RuntimeError("launch one local rank per GPU")
        index = 0 if count == 1 else local.rank
        torch.cuda.set_device(index)
        uuid = getattr(torch.cuda.get_device_properties(index), "uuid", None)
        if not uuid:
            raise RuntimeError("need PyTorch with GPU UUIDs to verify one walker per device")
        uuid = str(uuid)
        if len(set(local.allgather(uuid))) != local.size:
            raise RuntimeError("multiple walkers assigned the same GPU")
        return f"cuda:{index}"
    finally:
        local.Free()


def main(argv=None):
    args = _parse(argv)
    import mpi4py
    from mpi4py import MPI
    import torch

    comm = MPI.COMM_WORLD
    if comm.size < 2:
        raise ValueError("use at least two MPI ranks")
    if any(other != args for other in comm.allgather(args)):
        raise ValueError("use the same arguments and shared directory on all ranks")
    if comm.rank == 0:
        source = dict(_source_metadata(), runner_sha256=_file_hash(Path(__file__)))
        args.run_dir.mkdir(parents=True)
    comm.Barrier()
    device = _device(comm, args.device)
    model = load(str(args.model), device=device, precision="fp64")
    atoms = molecule("H2O")
    atoms.set_angle(1, 0, 2, 100 + 10 * comm.rank / (comm.size - 1))
    kernel = os.environ.get("PLUMED_KERNEL")
    local = dict(rank=comm.rank, host=MPI.Get_processor_name(), device=device,
                 plumed_sha256=_file_hash(kernel) if kernel and Path(kernel).is_file() else None,
                 runtime=_runtime_metadata(torch, _core, device))
    ranks = comm.gather(local, root=0)
    _run(comm, model, atoms, args, args.run_dir / "warmup", 2 * _PACE, checkpoint=False)
    runs = []
    reference = None
    for i in range(args.repeats):
        for name in (("plain", "checkpoint") if i % 2 == 0 else ("checkpoint", "plain")):
            folder = args.run_dir / f"{i}-{name}"
            row, result = _run(comm, model, atoms, args, folder, args.steps, checkpoint=name == "checkpoint")
            measured = _observe(folder, result, comm.rank, comm.size, args.steps)
            if reference is None:
                reference = measured
            row["max_abs"] = _errors(reference, measured)
            runs.append(dict(name=name, repeat=i, ranks=comm.gather(row, root=0)))
    folder = args.run_dir / "restart"
    prefix, _ = _run(comm, model, atoms, args, folder, args.steps - args.checkpoint_interval,
                     checkpoint=True, profile=True)
    suffix, result = _run(comm, model, atoms, args, folder, args.steps, checkpoint=True, profile=True, resume=True)
    suffix["max_abs"] = _errors(reference, _observe(folder, result, comm.rank, comm.size, args.steps))
    restart = comm.gather(dict(prefix=prefix, suffix=suffix), root=0)
    if comm.rank == 0:
        summary = _summary(runs, restart, comm.size, args)
        bias = result.config["bias"]
        report = dict(ranks=ranks, timings=runs, restart=restart, opes_pace=_PACE,
                      summary=summary, repeats=args.repeats, mpi4py=mpi4py.__version__,
                      model=result.config["model"],
                      plumed={k: bias[k] for k in ("kernel_version", "binding_version")},
                      steps=args.steps, beads=args.beads, dt_fs=_DT, seed=args.seed,
                      checkpoint_interval=args.checkpoint_interval, model_sha256=_file_hash(args.model),
                      mpi=MPI.Get_library_version().strip(), source=source)
        data = json.dumps(report, indent=2, allow_nan=False)
        (args.run_dir / "results.json").write_text(data + "\n")
        print("wrote", args.run_dir / "results.json")
        if not summary["passed"]:
            raise ValueError("OPES replay changed or the restarted run exceeded its tolerance. See results.json")


if __name__ == "__main__":
    main()
