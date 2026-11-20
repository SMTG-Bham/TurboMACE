"""Path-integral force throughput: i-PI served by ``turbomace-ipi`` clients against ``turbomace.pimd`` (#145, #368).

i-PI sends one configuration (one bead) per socket request, so its rate is limited by its server loop and the
per-request cost of a small force call. ``turbomace.pimd`` evaluates every bead of every walker in one engine call.
This script measures both on the same system, model, precision and machine, in one process tree:

* **i-PI:** the ``i-pi`` executable (a black box; ``--ipi`` or ``TM_IPI``) runs NVT PIMD (PILE-L) for ``--steps``
  steps from its documented XML input, served by ``N`` ``turbomace-ipi`` clients on the GPU or the CPU (``--clients``,
  e.g. ``cuda:1 cuda:4 cpu:4``). The rate is the clients' total requests over the longest client's time from its first
  request (``turbomace.ipi.serve``'s ``ClientStats``, printed to 0.1 s: run at least tens of seconds), so model
  loading is not counted. CPU clients share the job's
  cores (``OMP_NUM_THREADS`` = cores / clients); GPU clients get one thread each.
* **turbomace.pimd:** the same system with ``W`` walkers (``--walkers``), best of ``--repeat`` runs of ``--steps``
  steps after a warm-up run; bead evaluations/s = ``W * P * steps / wall``.

Systems: ``--system molecule`` (one water molecule, open boundaries) or ``--system box`` (``--molecules`` waters at
1 g/cm^3 in a periodic cube, ``bench.pimd.water_box``: on a grid, not equilibrated; the rate, not the physics, is
measured).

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


def run_ipi(ipi, model_path, atoms, beads, steps, clients, device, precision, workdir, temperature=300.0,
            timestep=0.25, tau=100.0):
    """One i-PI run served by ``clients`` ``turbomace-ipi`` processes on ``device``; the clients' request counts
    and times, and i-PI's wall time."""
    from ase.io import write

    workdir.mkdir(parents=True, exist_ok=True)
    address = f"tm_bench_{os.getpid()}_{device}_{clients}"
    periodic = bool(atoms.pbc.all())
    cell = atoms.cell.lengths() if periodic else (50.0, 50.0, 50.0)
    lines = [str(len(atoms)), "# CELL(abcABC): {:.10f} {:.10f} {:.10f} 90.0 90.0 90.0 positions{{angstrom}} "
             "cell{{angstrom}}".format(*cell)]
    lines += [f"{s} {x:.12f} {y:.12f} {z:.12f}" for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions)]
    (workdir / "init.xyz").write_text("\n".join(lines) + "\n")
    (workdir / "input.xml").write_text(_INPUT.format(stride=max(1, steps // 10), steps=steps, address=address,
                                                     pbc="true" if periodic else "false", beads=beads,
                                                     temperature=temperature, timestep=timestep, tau=tau))
    write(workdir / "species.xyz", atoms)
    sock = Path(f"/tmp/ipi_{address}")
    if sock.exists():
        sock.unlink()
    cpu_share = max(1, _cores() // clients)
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
            for i in range(clients):
                path = workdir / f"client-{i}.log"
                out = files.enter_context(path.open("w"))
                procs.append(subprocess.Popen([sys.executable, "-m", "turbomace.ipi", "--model", str(model_path),
                                               "--structure", str(workdir / "species.xyz"), "--unix", address,
                                               "--device", device, "--precision", precision], env=env,
                                              stdout=out, stderr=subprocess.STDOUT))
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
            requests, seconds = [], []
            for proc, path in zip(procs, client_logs):
                proc.wait(timeout=120)
                output = path.read_text()
                lines = [line for line in output.splitlines() if line.startswith("turbomace-ipi:")]
                if proc.returncode or not lines:
                    raise RuntimeError(output)
                words = lines[-1].split()
                requests.append(int(words[1]))
                seconds.append(float(words[4]))
        finally:
            for proc in [server, *procs]:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            sock.unlink(missing_ok=True)
    if max(seconds) <= 0:
        raise ValueError("client times rounded to zero at 0.1 s precision; increase --steps")
    total = sum(requests)
    expected = beads * (steps + 1)
    return {"forces": f"i-PI + {clients} turbomace-ipi client(s) on {device}", "clients": clients, "device": device,
            "omp_threads_per_client": threads, "requests": total, "expected_requests": expected,
            "client_requests": requests, "client_seconds": seconds, "ipi_wall_s": wall,
            "bead_evaluations_per_s": total / max(seconds)}


def run_pimd(model, atoms, beads, steps, walkers, repeat, warmup, device):
    import torch

    from turbomace.pimd import PILE, pimd

    kw = dict(beads=beads, temperature=300.0, timestep=0.25, thermostat=PILE(tau=100.0), init="classical",
              log_interval=1 << 30)
    batch = [atoms] * walkers
    pimd(batch, model, steps=warmup, **kw)
    walls = []
    for _ in range(repeat):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = pimd(batch, model, steps=steps, **kw)
        if any(r.failed or r.steps != steps for r in results):
            raise RuntimeError("a PIMD walker stopped before the benchmark finished")
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        walls.append(time.perf_counter() - t0)
    wall = min(walls)
    return {"forces": f"turbomace.pimd on {device}, {walkers} walker(s)", "walkers": walkers, "device": device,
            "walls_s": walls, "bead_evaluations_per_s": walkers * beads * steps / wall}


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
    p.add_argument("--walkers", type=int, nargs="*", default=[1, 8])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--workdir", default=None, help="keep i-PI's inputs and logs here (default: a temporary dir)")
    p.add_argument("--output")
    args = p.parse_args(argv)
    if args.clients:
        executable = shutil.which(args.ipi) if args.ipi else None
        if executable is None:
            p.error("give --ipi or set TM_IPI to an i-pi executable")
        args.ipi = str(Path(executable).resolve())
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    import turbomace

    atoms = system(args.system, args.molecules)
    tmp = None if args.workdir else tempfile.TemporaryDirectory()
    root = Path(args.workdir or tmp.name)
    meta = {"model": args.model, "precision": args.precision, "system": args.system, "atoms": len(atoms),
            "beads": args.beads, "ipi_steps": args.steps, "pimd_steps": args.pimd_steps, "temperature_K": 300.0,
            "timestep_fs": 0.25, "thermostat": "PILE-L, centroid tau 100 fs", "ipi": args.ipi,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "cores": _cores(), "turbomace": turbomace.__version__, "torch": torch.__version__}
    rows = []
    for spec in args.clients:
        device, n = spec.split(":")
        r = run_ipi(args.ipi, Path(args.model).expanduser(), atoms, args.beads, args.steps, int(n), device,
                    args.precision, root / f"ipi_{device}_{n}")
        rows.append(r)
        print(json.dumps(r), flush=True)
    if args.walkers:
        device = "cuda" if torch.cuda.is_available() and turbomace._core.has_cuda else "cpu"
        model = turbomace.load(str(Path(args.model).expanduser()), device=device, precision=args.precision)
        for w in args.walkers:
            r = run_pimd(model, atoms, args.beads, args.pimd_steps, w, args.repeat, args.warmup, device)
            rows.append(r)
            print(json.dumps(r), flush=True)
    if tmp is not None:
        tmp.cleanup()
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1) + "\n")
    best_ipi = max((r["bead_evaluations_per_s"] for r in rows if "clients" in r), default=None)
    for r in rows:
        ratio = f" ({r['bead_evaluations_per_s'] / best_ipi:.0f}x the best i-PI rate)" if best_ipi and \
            "walkers" in r else ""
        print(f"{r['forces']}: {r['bead_evaluations_per_s']:.0f} bead evaluations/s{ratio}")


if __name__ == "__main__":
    main()
