"""Path-integral force throughput: i-PI served by ``turbomace-ipi`` clients against ``turbomace.pimd``.

i-PI sends one configuration (one bead) per socket request, so its rate is limited by its server loop and the
per-request cost of a small force call. ``turbomace.pimd`` evaluates every bead of every walker in one engine call.
This script measures both on the same system, model, precision and machine, in one process tree:

* **i-PI:** the ``i-pi`` executable (a black box; ``--ipi`` or ``TM_IPI``) runs NVT PIMD (PILE-L) for ``--steps``
  steps from its documented XML input, served by ``N`` ``turbomace-ipi`` clients on the GPU or the CPU (``--clients``,
  e.g. ``cuda:1 cuda:4 cpu:4``). The rate is the clients' total requests over the longest client's time from its first
  request (``turbomace.ipi.serve``'s ``ClientStats``), so model
  loading is not counted. CPU clients share the job's
  cores (``OMP_NUM_THREADS`` = cores / clients). GPU clients get one thread each.
* **Batched i-PI:** with ``--batch-wait-ms``, one worker coalesces requests from several ASE sockets.
  It starts its service clock with the first request after warming the model. The full wall time also
  includes startup. Use ``--cuda-devices cuda:0 cuda:1`` to give both drivers the same pool.
* **turbomace.pimd:** the same system with ``W`` walkers (``--walkers``), best of ``--repeat`` runs of ``--pimd-steps``
  steps after a warm-up run; bead evaluations/s = ``W * P * steps / wall``.

Systems: ``--system molecule`` (one water molecule, open boundaries) or ``--system box`` (``--molecules`` waters at
1 g/cm^3 in a periodic cube, ``bench.pimd.water_box``: on a grid, not equilibrated; the rate, not the physics, is
measured).

With `--target-sem-mev`, both drivers log centroid-virial kinetic energy on the same step grid. The report
combines independent walkers after the requested discard. It extrapolates the production portion of the run
at the measured variance and sampling efficiency, adding setup and equilibration once. The native report
pairs each timed repeat with its own precision estimate. Timing repeats reuse the same noise streams.
Use equilibrated, representative runs to interpret the projection.

    TM_IPI=$PWD/.conda/ref/bin/i-pi python -m bench.pimd_ipi --model ~/.cache/mace/MACE-OFF23_small.tmace \\
        --system box --molecules 32 --beads 32 --steps 400 --clients cuda:1 cuda:4 cpu:4 --walkers 1 8 --output ipi.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

_INPUT = """<simulation verbosity='low'>
  <output prefix='sim'>
    <properties stride='{stride}' filename='out'> [ step, potential{{electronvolt}}, kinetic_cv{{electronvolt}} ]
    </properties>
  </output>
  <total_steps>{steps}</total_steps>
  <prng><seed>31415</seed></prng>
  <ffsocket name='tm' mode='unix' pbc='{pbc}'><address>{address}</address></ffsocket>
  <system>
    <initialize nbeads='{beads}'>
      <file mode='xyz' units='angstrom'> init.xyz </file>
      <velocities mode='thermal' units='kelvin'> {temperature} </velocities>
    </initialize>
    <forces><force forcefield='tm'/></forces>
    <ensemble><temperature units='kelvin'> {temperature} </temperature></ensemble>
    <motion mode='dynamics'>
      <fixcom> False </fixcom>
      <dynamics mode='nvt'>
        <timestep units='femtosecond'> {timestep} </timestep>
        <thermostat mode='pile_l'><tau units='femtosecond'> {tau} </tau><pile_lambda> 1.0 </pile_lambda></thermostat>
      </dynamics>
    </motion>
  </system>
</simulation>
"""


def _cores() -> int:
    """Cores this process may run on (the job's allocation, not the whole node)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def system(kind: str, molecules: int):
    from ase.build import molecule

    if kind == "molecule":
        return molecule("H2O")
    from bench.pimd import water_box

    return water_box(molecules)


def precision_report(series, steps, atoms, discard, target, wall, active, total_steps):
    """Precision of mean K_cv in meV/atom. Walkers are independent and have the same sampling grid."""
    from turbomace.pimd.statistics import mean_and_error, pooled_mean

    keep = np.asarray(steps) > discard
    if keep.sum() < 2:
        raise ValueError("target SEM needs at least two logged steps after discard")
    stats = [mean_and_error(np.asarray(values)[keep] * (1000.0 / atoms)) for values in series]
    if not np.isfinite(stats).all():
        raise ValueError("nonfinite kinetic-energy precision estimate")
    mean, sem = pooled_mean(stats, "kinetic_cv")
    production = active * (1 - discard / total_steps)
    fixed = wall - production
    return dict(observable="kinetic_cv", mean_meV_per_atom=mean, sem_meV_per_atom=sem,
                effective_samples_per_walker=[float(keep.sum() / g) for _, _, g in stats],
                samples_per_walker=int(keep.sum()), discard_steps=discard, target_sem_meV_per_atom=target,
                measured_wall_s=wall, setup_and_discard_s=fixed,
                projected_wall_s=fixed + production * (sem / target)**2)


def _account(row, devices, atoms, beads, steps, wall):
    """Charge the entire requested allocation, including any idle devices."""
    n = len(devices) if row["device"] == "cuda" else 0
    row.update(devices=devices, gpu_count=n, gpu_hours=wall * n / 3600,
               wall_s=wall, wall_ms_per_step=1e3 * wall / steps,
               bead_atom_steps_per_s=atoms * beads * steps * row.get("walkers", 1) / wall)
    if "precision" in row:
        for estimate in row.get("precision_by_repeat", [row["precision"]]):
            estimate["projected_gpu_hours"] = estimate["projected_wall_s"] * n / 3600
    return row


def _property_samples(path, steps, stride):
    """i-PI logs a uniform grid. Its last sample can precede the final step."""
    data = np.loadtxt(path, ndmin=2)
    grid = np.arange(0, steps + 1, stride)
    if data.shape != (len(grid), 3) or not np.array_equal(data[:, 0], grid):
        raise ValueError("i-PI property output does not cover the requested sampling grid")
    if not np.isfinite(data).all():
        raise ValueError("non-finite i-PI potential or kinetic energy")
    return grid, data[:, 2]


def run_ipi(ipi, model_path, atoms, beads, steps, clients, device, precision, workdir, temperature=300.0,
            timestep=0.25, tau=100.0, *, target=None, discard=0, interval=1, batch_wait_ms=None, devices=None):
    """One i-PI run with independent clients or a single process batching their force calls."""
    from ase.io import write

    workdir.mkdir(parents=True, exist_ok=True)
    address = f"tm_bench_{os.getpid()}_{device}_{clients}"
    periodic = bool(atoms.pbc.all())
    cell = atoms.cell.lengths() if periodic else (50.0, 50.0, 50.0)
    lines = [str(len(atoms)), "# CELL(abcABC): {:.10f} {:.10f} {:.10f} 90.0 90.0 90.0 positions{{angstrom}} "
             "cell{{angstrom}}".format(*cell)]
    lines += [f"{s} {x:.12f} {y:.12f} {z:.12f}" for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions)]
    (workdir / "init.xyz").write_text("\n".join(lines) + "\n")
    stride = max(1, steps // 10) if target is None else interval
    (workdir / "input.xml").write_text(_INPUT.format(stride=stride, steps=steps, address=address,
                                                     pbc="true" if periodic else "false", beads=beads,
                                                     temperature=temperature, timestep=timestep, tau=tau))
    write(workdir / "species.xyz", atoms)
    sock = Path(f"/tmp/ipi_{address}")
    if sock.exists():
        sock.unlink()
    batched = batch_wait_ms is not None
    devices = devices or (["cuda:0"] if device == "cuda" else [device])
    cpu_share = max(1, _cores() // (1 if batched else clients))
    threads = 1 if device.startswith("cuda") else min(cpu_share, int(os.environ.get("OMP_NUM_THREADS", cpu_share)))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    t0 = time.perf_counter()
    with ExitStack() as files:
        server_log = workdir / "ipi.log"
        log = files.enter_context(server_log.open("w"))
        server = subprocess.Popen([ipi, "input.xml"], cwd=workdir,
                                  stdout=log, stderr=subprocess.STDOUT)
        procs = []
        client_logs = []
        try:
            for _ in range(600):
                if sock.exists():
                    break
                if server.poll() is not None:
                    raise RuntimeError(server_log.read_text())
                time.sleep(0.1)
            else:
                raise TimeoutError("i-PI did not open its socket in 60 seconds")
            module = "bench.ipi_batch" if batched else "turbomace.ipi"
            args = (["--devices", *devices, "--clients", str(clients), "--wait-ms", str(batch_wait_ms)]
                    if batched else ["--device", device])
            for i in range(1 if batched else clients):
                path = workdir / f"client-{i}.log"
                out = files.enter_context(path.open("w"))
                procs.append(subprocess.Popen([sys.executable, "-m", module, "--model", str(model_path),
                                               "--structure", str(workdir / "species.xyz"), "--unix", address,
                                               "--precision", precision, *args], env=env, stdout=out,
                                              stderr=subprocess.STDOUT))
                client_logs.append(path)
            deadline = time.monotonic() + 7200
            while server.poll() is None:
                for proc, path in zip(procs, client_logs):
                    if proc.poll() not in (None, 0):
                        raise RuntimeError(path.read_text())
                if time.monotonic() >= deadline:
                    raise TimeoutError("i-PI exceeded the two-hour timeout")
                time.sleep(0.1)
            if server.returncode:
                raise RuntimeError(server_log.read_text())
            wall = time.perf_counter() - t0
            requests, seconds, batch = [], [], {}
            for proc, path in zip(procs, client_logs):
                proc.wait(timeout=120)
                output = path.read_text()
                prefix = "turbomace-ipi-batch:" if batched else "turbomace-ipi:"
                lines = [line for line in output.splitlines() if line.startswith(prefix)]
                if proc.returncode or not lines:
                    raise RuntimeError(output)
                if batched:
                    batch = json.loads(lines[-1][len(prefix):])
                    requests, seconds = batch.pop("client_requests"), batch.pop("client_seconds")
                else:
                    words = lines[-1].split()
                    requests.append(int(words[1]))
                    seconds.append(float(words[4]))
        finally:
            for proc in [server, *procs]:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            sock.unlink(missing_ok=True)
    active = batch["service_s"] if batched else max(seconds)
    if not np.isfinite(active) or active <= 0:
        raise ValueError("no i-PI client recorded a positive service time")
    total = sum(requests)
    expected = beads * (steps + 1)
    if total != expected:
        raise ValueError(f"i-PI served {total} requests, expected {expected}")
    label = "batched sockets" if batched else "turbomace-ipi client(s)"
    row = {"forces": f"i-PI + {clients} {label} on {device}", "clients": clients, "device": device,
           "requests": total, "expected_requests": expected, "client_requests": requests,
           "client_seconds": seconds, "ipi_wall_s": wall, "bead_evaluations_per_s": total / active}
    if batched:
        sizes = {int(k): v for k, v in batch["batch_sizes"].items()}
        if (not sizes or min(sizes) < 1 or max(sizes) > clients or min(sizes.values()) < 1
                or sum(k * v for k, v in sizes.items()) != batch["computed_beads"]
                or batch["computed_beads"] > total or len(requests) != clients):
            raise ValueError("inconsistent i-PI batch accounting")
        row.update(batch, batch_wait_ms=batch_wait_ms, omp_threads_per_process=threads,
                   max_devices_per_batch=min(max(sizes), len(devices)), cached_requests=total - batch["computed_beads"])
    else:
        row["omp_threads_per_client"] = threads
    step, kinetic = _property_samples(workdir / "sim.out", steps, stride)
    if target is not None:
        row["precision"] = precision_report([kinetic], step, len(atoms), discard, target, wall, active, steps)
    return _account(row, devices, len(atoms), beads, steps, wall)


def run_pimd(model, atoms, beads, steps, walkers, repeat, warmup, device, *, target=None, discard=0, interval=1,
             load_seconds=0.0, devices=None):
    import torch

    from bench.pimd import check_pimd_run, engine_device_bytes
    from bench.suite import _peak_rss_bytes
    from turbomace.pimd import PILE, pimd

    devices = devices or (["cuda:0"] if device == "cuda" else [device])
    shared = len(devices) > 1
    cuda = devices if device == "cuda" else []

    def sync():
        for d in cuda:
            torch.cuda.synchronize(d)

    kw = dict(beads=beads, temperature=300.0, timestep=0.25, thermostat=PILE(tau=100.0), init="classical",
              log_interval=1 << 30 if target is None else interval, split_beads=shared)
    batch = [atoms] * walkers
    started = time.perf_counter()
    warm = pimd(batch, model, steps=warmup, **kw)
    shape = (beads, len(atoms), 3)
    check_pimd_run(warm, walkers, warmup, shape, kw["log_interval"])
    sync()
    for d in cuda:
        torch.cuda.reset_peak_memory_stats(d)
    setup = load_seconds + (time.perf_counter() - started)
    walls = []
    estimates = []
    for _ in range(repeat):
        sync()
        t0 = time.perf_counter()
        first_log = []

        def mark_start(frame):
            if frame.step == 0:
                first_log.append(time.perf_counter())

        results = pimd(batch, model, steps=steps, callback=mark_start if target is not None else None, **kw)
        sync()
        end = time.perf_counter()
        check_pimd_run(results, walkers, steps, shape, kw["log_interval"])
        walls.append(end - t0)
        if target is not None:
            if len(first_log) != 1:
                raise RuntimeError("missing the step-zero time for PIMD precision")
            # The final off-stride row is required above but excluded from the uniform i-PI grid.
            grid = np.arange(0, steps + 1, interval)
            series = [r.log["kinetic_cv"][:len(grid)] for r in results]
            estimates.append(precision_report(series, grid, len(atoms), discard, target,
                                              setup + walls[-1], end - first_log[0], steps))
    best = int(np.argmin(walls))
    wall = walls[best]
    models = model.models if shared else [model]
    row = {"forces": f"turbomace.pimd on {device}, {walkers} walker(s)", "walkers": walkers, "device": device,
           "walls_s": walls, "selected_repeat": best, "split_beads": shared,
           "bead_evaluations_per_s": walkers * beads * steps / wall,
           "process_peak_rss_bytes": _peak_rss_bytes(), "peak_torch_bytes": {
               d: int(torch.cuda.max_memory_allocated(d)) for d in cuda},
           "engine_device_bytes": {m.device: engine_device_bytes(m) for m in models}}
    if target is not None:
        row["precision_by_repeat"] = estimates
        row["precision"] = estimates[best]
    return _account(row, devices, len(atoms), beads, steps, setup + wall)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="a .tmace model")
    p.add_argument("--ipi", default=os.environ.get("TM_IPI"), help="the i-pi executable (default: $TM_IPI)")
    p.add_argument("--system", choices=["molecule", "box"], default="box")
    p.add_argument("--molecules", type=int, default=32)
    p.add_argument("--beads", type=int, default=32)
    p.add_argument("--precision", default="fp64", choices=["fp64", "fp32"])
    p.add_argument("--steps", type=int, default=100, help="i-PI steps; turbomace.pimd runs --pimd-steps")
    p.add_argument("--pimd-steps", type=int, default=400)
    p.add_argument("--clients", nargs="*", default=["cuda:1", "cuda:4", "cpu:4"],
                   help="i-PI client sets as device:count")
    p.add_argument("--batch-wait-ms", type=float, help="batch socket requests in one worker, wait up to N ms")
    p.add_argument("--cuda-devices", nargs="+", help="CUDA pool for both batched i-PI and native bead forces")
    p.add_argument("--walkers", type=int, nargs="*", default=[1, 8])
    p.add_argument("--pimd-device", choices=["cpu", "cuda"],
                   help="TurboMACE device (default: CPU for a CPU-only client list, otherwise CUDA if available)")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--target-sem-mev", type=float, help="project wall time to this K_cv standard error in meV/atom")
    p.add_argument("--discard-steps", type=int, default=0, help="exclude steps through this step from the estimate")
    p.add_argument("--sample-interval", type=int, default=1, help="log K_cv every N steps for the precision estimate")
    p.add_argument("--workdir", default=None, help="keep i-PI's inputs and logs here (default: a temporary dir)")
    p.add_argument("--output")
    args = p.parse_args(argv)
    if min(args.steps, args.pimd_steps, args.warmup, args.repeat, args.beads, args.molecules, *args.walkers) < 1:
        p.error("step counts, repeat, warmup and system sizes must be positive")
    specs = []
    for spec in args.clients:
        backend, _, count = spec.partition(":")
        if backend not in {"cpu", "cuda"} or not count.isdecimal() or int(count) < 1:
            p.error("give each client set as cpu:N or cuda:N with positive N")
        specs.append((backend, int(count)))
    if args.batch_wait_ms is not None:
        if not np.isfinite(args.batch_wait_ms) or args.batch_wait_ms < 0:
            p.error("--batch-wait-ms must be finite and non-negative")
        if any(n > args.beads for _, n in specs):
            p.error("use at most one batched socket per bead")
    if args.cuda_devices:
        counts = [n for device, n in specs if device == "cuda"]
        if args.batch_wait_ms is None or not counts or args.pimd_device == "cpu":
            p.error("--cuda-devices requires batched CUDA clients and a matching native device")
        if len(args.cuda_devices) > min(counts):
            p.error("give at least one CUDA socket per requested device")
    if args.target_sem_mev is not None:
        lengths = ([args.steps] if args.clients else []) + ([args.pimd_steps] if args.walkers else [])
        if not np.isfinite(args.target_sem_mev) or args.target_sem_mev <= 0:
            p.error("target SEM must be finite and positive")
        if args.discard_steps < 0 or args.sample_interval < 1:
            p.error("discard must be nonnegative and sample interval positive")
        discarded = args.discard_steps // args.sample_interval
        if any(n // args.sample_interval - discarded < 2 for n in lengths):
            p.error("target SEM requires at least two logged samples after discard")
    sampling = dict(target=args.target_sem_mev, discard=args.discard_steps, interval=args.sample_interval)
    if args.clients:
        executable = shutil.which(args.ipi) if args.ipi else None
        if executable is None:
            p.error("give --ipi or set TM_IPI to an i-pi executable")
        args.ipi = str(Path(executable).resolve())
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    import turbomace
    from bench.suite import _file_hash

    if args.cuda_devices:
        visible = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if len(set(args.cuda_devices)) != len(args.cuda_devices) or not set(args.cuda_devices).issubset(visible):
            p.error(f"choose distinct visible CUDA devices from {visible}")
        if not turbomace._core.has_cuda:
            p.error("a CUDA-enabled TurboMACE build is required")
    model_path = Path(args.model).expanduser()
    atoms = system(args.system, args.molecules)
    tmp = None if args.workdir else tempfile.TemporaryDirectory()
    root = Path(args.workdir or tmp.name)
    meta = {"model": args.model, "precision": args.precision, "system": args.system, "atoms": len(atoms),
            "beads": args.beads, "ipi_steps": args.steps, "pimd_steps": args.pimd_steps, "temperature_K": 300.0,
            "timestep_fs": 0.25, "thermostat": "PILE-L, centroid tau 100 fs", "ipi": args.ipi,
            "gpu": (torch.cuda.get_device_name(args.cuda_devices[0]) if args.cuda_devices else
                    torch.cuda.get_device_name() if torch.cuda.is_available() else None),
            "cores": _cores(), "turbomace": turbomace.__version__, "torch": torch.__version__}
    if args.target_sem_mev is not None:
        meta.update(sample_interval_steps=args.sample_interval, discard_steps=args.discard_steps,
                    target_sem_meV_per_atom=args.target_sem_mev)
    if model_path.is_file():
        meta["model_sha256"] = _file_hash(model_path)
    if args.cuda_devices:
        meta["cuda_devices"] = {d: {"name": torch.cuda.get_device_name(d),
                                    "uuid": str(getattr(torch.cuda.get_device_properties(d), "uuid", ""))}
                                for d in args.cuda_devices}
    rows = []
    for device, n in specs:
        r = run_ipi(args.ipi, model_path, atoms, args.beads, args.steps, n, device,
                    args.precision, root / f"ipi_{device}_{n}", **sampling, batch_wait_ms=args.batch_wait_ms,
                    devices=args.cuda_devices if device == "cuda" else None)
        rows.append(r)
        print(json.dumps(r, allow_nan=False), flush=True)
        if "max_devices_per_batch" in r and r["max_devices_per_batch"] < r["gpu_count"]:
            print("WARNING: no socket batch filled the requested GPU pool", file=sys.stderr)
    if args.walkers:
        client_devices = {r["device"] for r in rows}
        prefer_cuda = client_devices != {"cpu"} and torch.cuda.is_available() and turbomace._core.has_cuda
        device = args.pimd_device or ("cuda" if args.cuda_devices or prefer_cuda else "cpu")
        meta["pimd_device"] = device
        started = time.perf_counter()
        if args.cuda_devices and len(args.cuda_devices) > 1:
            from turbomace.multi_gpu import MultiGPU

            model = MultiGPU.load(model_path, devices=args.cuda_devices, precision=args.precision)
        else:
            model = turbomace.load(str(model_path), device=(args.cuda_devices or [device])[0], precision=args.precision)
        load_seconds = time.perf_counter() - started
        for w in args.walkers:
            r = run_pimd(model, atoms, args.beads, args.pimd_steps, w, args.repeat, args.warmup, device,
                         load_seconds=load_seconds, devices=args.cuda_devices, **sampling)
            rows.append(r)
            print(json.dumps(r, allow_nan=False), flush=True)
    if tmp is not None:
        tmp.cleanup()
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1, allow_nan=False) + "\n")
    best_ipi = {}
    for r in rows:
        if "clients" in r and ("max_devices_per_batch" not in r or r["max_devices_per_batch"] >= r["gpu_count"]):
            device = r["device"]
            best_ipi[device] = max(best_ipi.get(device, 0), r["bead_evaluations_per_s"])
    for r in rows:
        matched = best_ipi.get(r["device"])
        ratio = ""
        if "walkers" in r and matched:
            ratio = f" ({r['bead_evaluations_per_s'] / matched:.2f}x the best i-PI rate on {r['device']})"
        print(f"{r['forces']}: {r['bead_evaluations_per_s']:.0f} bead evaluations/s{ratio}")


if __name__ == "__main__":
    main()
