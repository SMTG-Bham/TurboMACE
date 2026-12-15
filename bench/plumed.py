"""Matched MD/PIMD runs and fixed-history PLUMED measurements. See bench/README.md."""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from itertools import product
from pathlib import Path

import numpy as np

from bench.pimd import _sync, engine_device_bytes, water_box
from bench.suite import _peak_rss_bytes


def _time(fn, repeats, device="cpu"):
    samples = []
    for _ in range(repeats):
        _sync(device)
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append(time.perf_counter() - start)
    return samples


def _inputs(root, count, action, stride, hills=0, bins=0):
    paths = []
    for i in range(count):
        path = root / f"w{i}.dat"
        text = "UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
        if action == "energy":
            text += "e: ENERGY\nr: RESTRAINT ARG=e AT=0 KAPPA=.00001\n"
        elif action == "metad":
            text += f"m: METAD ARG=d SIGMA=.05 HEIGHT=.005 PACE=10 BIASFACTOR=8 FILE={root}/h{i}\n"
        elif action == "history":
            # The fixed history is prepared once. No new hills are deposited during the timed run.
            shutil.copyfile(root.parent / f"read-{hills}-0.hills", root / f"h{i}")
            grid = f"GRID_MIN=.4 GRID_MAX=1.6 GRID_BIN={bins}" if bins else ""
            text = "RESTART\n" + text
            text += f"m: METAD ARG=d SIGMA=.05 HEIGHT=.005 PACE=100000000 BIASFACTOR=8 FILE={root}/h{i} {grid}\n"
        else:
            text += "r: RESTRAINT ARG=d AT=.97 KAPPA=5\n"
        if stride:
            text += f"PRINT ARG=d FILE={root}/c{i} STRIDE={stride}\n"
        path.write_text(text)
        paths.append(path)
    return paths


def _commands(bias, atoms, count, args):
    """Measure setup separately from warmed, repeated calls on a fixed geometry."""
    batch = bias._new_batch()
    pos = np.tile(atoms.positions, (count, 1))
    cells = np.tile(np.asarray(atoms.cell), (count, 1, 1))
    out = np.empty(count), np.empty_like(pos), np.empty_like(cells)
    try:
        start = time.perf_counter()
        for w, path in enumerate(bias.inputs):
            batch.add(w, str(path), str(bias.logs[w]), atoms.get_masses(), bool(atoms.pbc.all()),
                      .02585, .25, False, False)
        setup = time.perf_counter() - start
        step = 0

        def advance(n):
            nonlocal step
            for _ in range(n):
                if batch.calculate(step, pos, cells, False, *out):
                    raise ValueError("command microbenchmark requires position inputs")
                batch.commit()
                step += 1

        advance(args.warmup)
        times = _time(lambda: advance(args.steps), args.repeat)
        return dict(batch_setup_ms=1000*setup, commands_us=1e6*np.median(times)/args.steps)
    finally:
        batch.close()


def case(model, root, args, molecules, count, beads, mode, action, stride, hills=0, bins=0):
    import torch
    from ase.build import molecule
    from turbomace.md import MD, NPT, NVT, CRescale, Langevin
    from turbomace.pimd import CentroidBarostat, DistanceRestraint, PlumedBias, pimd

    atoms = water_box(molecules) if molecules else molecule("H2O")
    structures = [atoms.copy() for _ in range(count)]
    inputs = _inputs(root, count, action, stride, hills, bins)
    cuda = args.device.startswith("cuda")
    options = dict(backend="python" if mode == "python" else "native",
                   threads=1 if mode == "python" else args.threads, overlap=mode == "overlap",
                   mode="passthrough" if action in ("energy", "history") else "managed")
    external = mode not in ("none", "torch")
    ensemble = NPT(Langevin(), CRescale()) if args.npt else NVT(Langevin())
    md = MD(model, ensemble=ensemble, timestep=.25, log_interval=args.steps)
    i = 0

    def run(n, stats=False):
        nonlocal i
        i += 1
        bias = None
        if external:
            bias = PlumedBias(inputs, **options)
        elif mode == "torch":
            bias = DistanceRestraint(0, 1, .97, 5.)
        if beads:
            result = pimd(structures, model, beads=beads, steps=n, bias=bias, timestep=.25,
                          barostat=CentroidBarostat() if args.npt else None, log_interval=args.steps,
                          checkpoint_dir=root / f"ck{i}" if args.checkpoint else None,
                          checkpoint_interval=args.checkpoint, return_stats=stats)
        else:
            result = md.run(structures, steps=n, return_stats=stats, **({"bias": bias} if bias else {}))
        for row in result[0] if stats else result:
            if row.failed or row.steps != n:
                raise RuntimeError(f"walker stopped at step {row.steps} of {n}")
        return result

    data = dict(mode=mode, action=action, atoms=len(atoms), periodic=bool(molecules), walkers=count,
                beads=beads, print_stride=stride, driver="pimd" if beads else "md")
    if external and action == "restraint":
        data.update(_commands(PlumedBias(inputs, **options), atoms, count, args))
    run(args.warmup)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    samples = _time(lambda: run(args.steps), args.repeat, args.device)
    elapsed = np.median(samples)
    data.update(walls_s=samples, ms_per_step=1000*elapsed/args.steps,
                atom_steps_per_s=len(atoms)*count*max(1, beads)*args.steps/elapsed,
                process_peak_rss_bytes=_peak_rss_bytes(), engine_device_bytes=engine_device_bytes(model),
                torch_peak_bytes=torch.cuda.max_memory_allocated() if cuda else None)
    _, stats = run(args.steps, stats=True)
    data.update(rebuilds=stats.rebuilds, host_syncs=stats.host_syncs,
                retries=stats.force_retries if beads else stats.oom_retries)
    if beads:
        data["stage_ms_per_step"] = {k: v*1000/args.steps for k, v in stats.times.items()}
    if mode == "overlap" and args.trace:
        from bench.plumed_trace import timeline

        data.update(timeline(lambda: run(min(32, args.steps))))
    if hills:
        data.update(hills=hills, bins=bins)
        for w in range(count):
            if sum(not s.startswith("#") for s in (root / f"h{w}").read_text().splitlines()) != hills:
                raise RuntimeError("fixed METAD history changed during timing")
    return data


def histories(root, args):
    """Compare grids with direct summation on exactly the same HILLS file."""
    from turbomace._plumed import _Context, plumed_kernel

    pos = np.array([[0., 0., 0.], [1., 0., 0.]])
    source = root / "source.hills"

    def make(name, bins=None):
        path = root / f"{name}.dat"
        target = root / f"{name}.hills"
        grid = f"GRID_MIN=.4 GRID_MAX=1.6 GRID_BIN={bins}" if bins else ""
        if bins is not None:
            shutil.copyfile(source, target)
        path.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
                        f"m: METAD ARG=d SIGMA=.05 HEIGHT=.005 PACE={1 if bins is None else 100000000} "
                        f"BIASFACTOR=8 FILE={target} {grid}\n")
        return _Context(2, np.ones(2), None, .02585, .5, path, root / f"{name}.log", bins is not None, plumed_kernel())

    def step(ctx, n, flush=False):
        value = ctx.calc(n, pos, flush)
        ctx.update()
        return value, ctx.forces[0, 0]

    writer = make("source")
    start = 0
    rows = []
    try:
        step(writer, 0)
        for end in sorted(set(args.history)):
            t0 = time.perf_counter()
            for n in range(start+1, end+1):
                pos[1, 0] = 1 + .17*np.sin(.2*n)
                step(writer, n, n == end)
            deposit = (time.perf_counter() - t0) * 1e6/(end-start)
            start = end
            if sum(not line.startswith("#") for line in source.read_text().splitlines()) != end:
                raise RuntimeError("unexpected deposition count")
            for bins in (0, 120, 240):
                t0 = time.perf_counter()
                reader = make(f"read-{end}-{bins}", bins)
                try:
                    step(reader, end)
                    restart = 1000*(time.perf_counter()-t0)
                    scan = []
                    for i, x in enumerate(np.linspace(.401, 1.599, 501)):
                        pos[1, 0] = x
                        scan.append(step(reader, end+1+i))
                    if not bins:
                        reference = np.array(scan)
                    diff = abs(np.array(scan) - reference)
                    pos[1, 0] = 1.
                    next_step = iter(range(end+502, end+502+args.steps*args.repeat))

                    def sample():
                        for _ in range(args.steps):
                            step(reader, next(next_step))

                    wall = _time(sample, args.repeat)
                    rows.append(dict(hills=end, bins=bins, restart_ms=restart, deposit_us=deposit,
                                     evaluation_us=np.median(wall)*1e6/args.steps,
                                     max_error_ev=diff[:, 0].max(), max_error_ev_a=diff[:, 1].max(),
                                     edge_error_ev_a=diff[[0, -1], 1].max()))
                finally:
                    reader.close()
    finally:
        writer.close()
    return rows


def main(argv=None):
    import torch
    from turbomace import load
    from turbomace.pimd import PlumedBias

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", default="fp32")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--walkers", type=int, nargs="+", default=[1, 8])
    p.add_argument("--beads", type=int, nargs="+", default=[0, 1, 8], help="0 selects classical MD")
    p.add_argument("--molecules", type=int, nargs="+", default=[0], help="0 selects one isolated water")
    p.add_argument("--print-stride", type=int, nargs="+", default=[0])
    p.add_argument("--history", type=int, nargs="*", default=[])
    p.add_argument("--grid-bins", type=int, nargs="+", default=[0, 120, 240], help="0 selects direct summation")
    p.add_argument("--modes", nargs="+", choices=["none", "torch", "python", "native", "overlap"])
    p.add_argument("--actions", nargs="+", choices=["restraint", "energy", "metad", "history"], default=["restraint"])
    p.add_argument("--checkpoint", type=int, default=0)
    p.add_argument("--npt", action="store_true")
    p.add_argument("--trace", action="store_true", help="separate NVTX pass for CUDA overlap cases")
    args = p.parse_args(argv)
    cuda = args.device.startswith("cuda")
    if args.modes is None:
        args.modes = ["none", "torch", "python", "native"] + (["overlap"] if cuda else [])
    if min(args.steps, args.repeat, args.warmup, args.threads, *args.walkers, *args.history) < 1:
        p.error("steps, warmup, repeats, walkers, threads and histories must be positive")
    if min(args.checkpoint, *args.molecules, *args.beads, *args.print_stride, *args.grid_bins) < 0:
        p.error("counts cannot be negative")
    if "history" in args.actions and not args.history:
        p.error("--actions history requires --history N [N ...]")
    if args.npt and 0 in args.molecules:
        p.error("NPT needs periodic water boxes")
    if not cuda and "overlap" in args.modes:
        p.error("overlap requires CUDA")
    model = load(str(args.model.expanduser()), device=args.device, precision=args.precision)
    kernel = None
    if args.history or set(args.modes) - {"torch", "none"}:
        info = PlumedBias([], backend="auto" if set(args.modes) & {"native", "overlap"} else "python")
        info.describe()
        kernel = info.versions
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    try:
        binding = importlib.metadata.version("plumed")
    except importlib.metadata.PackageNotFoundError:
        binding = None
    report = dict(arguments=vars(args), kernel=kernel, torch=torch.__version__,
                  cpu=cpu, python=platform.python_version(), plumed_binding=binding,
                  gpu=torch.cuda.get_device_name(args.device) if cuda else None,
                  omp=os.environ.get("OMP_NUM_THREADS"), blas=os.environ.get("OPENBLAS_NUM_THREADS"),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if args.history:
            report["histories"] = histories(root, args)
        for m, w, b, mode, action, stride in product(args.molecules, args.walkers, args.beads, args.modes,
                                                     args.actions, args.print_stride):
            if (mode == "torch" and (not b or action != "restraint")) or (action == "energy" and b > 1):
                continue
            if not b and args.checkpoint:
                continue
            sizes = product(args.history, args.grid_bins) if action == "history" else [(0, 0)]
            for hills, bins in sizes:
                with tempfile.TemporaryDirectory(dir=root) as work:
                    row = case(model, Path(work), args, m, w, b, mode, action, stride, hills, bins)
                    report["runs"].append(row)
                    print(m, w, b, mode, action, stride, hills, bins, round(row["ms_per_step"], 4), flush=True)
    if not report["runs"]:
        p.error("no compatible driver, action and backend combinations selected")
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
