"""LAMMPS plugin throughput: NVE MD with ``pair_style turbomace`` on a rattled SrTiO3 supercell, in atom-steps/s.

The plugin and the run command come from the same variables as the LAMMPS tests (``tests/support/lammps_helpers.py``):
``TM_LAMMPS_PLUGIN`` / ``TM_LAMMPS_RUN`` for the plain plugin, ``TM_LAMMPS_KK_PLUGIN`` / ``TM_LAMMPS_KK_RUN`` for the
KOKKOS one; the run command is a template with ``{n}`` for the rank count, e.g.
``TM_LAMMPS_RUN="mpirun -np {n} lmp"``. ``--plugin`` and ``--run`` override them. Variants as in the tests: ``plain``
(CUDA, GPU-aware MPI), ``staged`` (CUDA, host-staged), ``kk`` / ``kk_staged`` (KOKKOS), ``cpu``, ``metal`` and
``hip`` (host-staged, TM_LAMMPS_HIP_PLUGIN and TM_LAMMPS_HIP_RUN). For ``kk_hip``, use TM_LAMMPS_KK_HIP_PLUGIN
and TM_LAMMPS_KK_HIP_RUN ending with ``-pk kokkos newton on neigh half``. The command adds ``gpu/aware off``.

Each (variant, ranks) runs ``--warmup`` steps and then ``--steps`` timed steps in one LAMMPS process; the rate is
from LAMMPS's own "Loop time" line of the timed run. Keep screen output on to check both loops, the MPI grid,
precision and the pair style. The threads option sets OMP_NUM_THREADS. The JSON also records LAMMPS's own thread
count and process total. CUDA Kokkos plugins must name the exchange mode in their startup message.

    TM_LAMMPS_PLUGIN=build/lammps/turbomaceplugin.so TM_LAMMPS_RUN="mpirun -np {n} lmp" \\
        python -m bench.lammps_md --model omat.tmace --variant cpu --ranks 1,2 --cells 4 --steps 100
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shlex
import subprocess
import tempfile

import numpy as np

# variant: (plugin and run variables, extra pair_style keywords, text appended to the run command, environment)
VARIANTS = {
    "plain": ("TM_LAMMPS_PLUGIN", "TM_LAMMPS_RUN", "device cuda gpu_aware yes", "", {"OMPI_MCA_pml": "ucx"}),
    "staged": ("TM_LAMMPS_PLUGIN", "TM_LAMMPS_RUN", "device cuda gpu_aware no", "", {}),
    "kk": ("TM_LAMMPS_KK_PLUGIN", "TM_LAMMPS_KK_RUN", "device cuda", " gpu/aware on", {"OMPI_MCA_pml": "ucx"}),
    "kk_staged": ("TM_LAMMPS_KK_PLUGIN", "TM_LAMMPS_KK_RUN", "device cuda", " gpu/aware off", {}),
    "cpu": ("TM_LAMMPS_PLUGIN", "TM_LAMMPS_RUN", "device cpu", "", {}),
    "metal": ("TM_LAMMPS_PLUGIN", "TM_LAMMPS_RUN", "device metal", "", {}),
    "hip": ("TM_LAMMPS_HIP_PLUGIN", "TM_LAMMPS_HIP_RUN", "device hip", "", {"TM_LAMMPS_PROFILE": "1"}),
    "kk_hip": ("TM_LAMMPS_KK_HIP_PLUGIN", "TM_LAMMPS_KK_HIP_RUN", "device hip", " gpu/aware off",
               {"TM_LAMMPS_PROFILE": "1"}),
}
LOOP = re.compile(r"Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms\s*$")
GRID = re.compile(r"(\d+) by (\d+) by (\d+) MPI processor grid")
USAGE = re.compile(r"(\d+) MPI tasks x (\d+|no) OpenMP threads")


def mpi_grids(output, ranks):
    """Validate every grid. Some parity tests change the box after reading the input."""
    grids = [tuple(map(int, dims)) for dims in GRID.findall(output)]
    if not grids or len(grids) != output.count("MPI processor grid"):
        raise ValueError("missing or malformed LAMMPS MPI processor grid")
    for grid in grids:
        if min(grid) < 1 or math.prod(grid) != ranks:
            raise ValueError(f"LAMMPS MPI processor grid {grid} disagrees with the requested {ranks} ranks")
    return grids


def loop_summary(output, ranks, warmup, steps, atoms):
    """Check the structure and both runs before computing rates from the second run."""
    grids = mpi_grids(output, ranks)
    if len(grids) != 1:
        raise ValueError("expected one LAMMPS MPI processor grid")
    if steps <= 0 or warmup < 0 or atoms <= 0:
        raise ValueError("expected positive steps and atoms and nonnegative warmup")
    loops = [LOOP.search(line) for line in output.splitlines() if "Loop time of" in line]
    if len(loops) != 2 or not all(loops):
        raise ValueError("expected two complete LAMMPS loop records")
    times = []
    procs = int(loops[0][2])
    for loop, expected in zip(loops, (warmup, steps)):
        if int(loop[3]) != expected:
            raise ValueError(f"LAMMPS ran {loop[3]} steps, expected {expected}")
        if int(loop[4]) != atoms:
            raise ValueError(f"LAMMPS reported {loop[4]} atoms, expected {atoms}")
        if int(loop[2]) != procs or procs < ranks or procs % ranks:
            raise ValueError("inconsistent LAMMPS procs across runs or MPI ranks")
        try:
            seconds = float(loop[1])
        except ValueError as exc:
            raise ValueError(f"invalid LAMMPS loop time {loop[1]}") from exc
        if not math.isfinite(seconds) or seconds < 0 or (expected and seconds == 0):
            raise ValueError(f"invalid LAMMPS loop time {seconds} for {expected} steps")
        times.append(seconds)
    # LAMMPS counts MPI ranks x its own OpenMP threads. A build without
    # OpenMP can still load a threaded TurboMACE plugin.
    threads = procs // ranks
    usage = USAGE.findall(output)
    if len(usage) != output.count("MPI tasks x") or len(usage) not in (0, 2):
        raise ValueError("incomplete MPI task and thread reports")
    for tasks, omp in usage:
        if int(tasks) != ranks or (1 if omp == "no" else int(omp)) != threads:
            raise ValueError("LAMMPS MPI tasks or OpenMP threads disagree with the loop records")
    rate = atoms * steps / times[1]
    ms = 1e3 * times[1] / steps
    if not (0 < rate < math.inf and 0 < ms < math.inf):
        raise ValueError("invalid LAMMPS rate")
    return {"mpi_grid": grids[0], "lammps_procs": procs, "lammps_threads": threads, "atoms": atoms, "steps": steps,
            "loop_s": times[1], "atom_steps_per_s": rate, "ms_per_step": ms, "warmup_loop_s": times[0]}


def check_pair_style(output, variant, precision):
    """Check the loaded backend, precision and Kokkos suffix against the plugin's own log."""
    models = re.findall(r"TurboMACE: .* \((\w+)\), cutoff \S+ A, \d+ elements, (.*)", output)
    if len(models) != 1:
        raise ValueError("expected a single TurboMACE pair style report")
    actual, backend = models[0]
    if actual != precision:
        raise ValueError(f"LAMMPS ran {actual}, expected {precision}")
    expected = {
        "cpu": r"on the CPU\b.*",
        "metal": r"on the Metal GPU\b.*",
        "plain": r"CUDA device \d+ on rank 0, GPU-aware MPI exchange",
        "staged": r"CUDA device \d+ on rank 0, host-staged MPI exchange",
        "kk": r"CUDA device \d+ on rank 0, KOKKOS GPU-aware MPI exchange",
        "kk_staged": r"CUDA device \d+ on rank 0, KOKKOS host-staged MPI exchange",
        "hip": r"HIP device \d+ on rank 0, host-staged MPI exchange",
        "kk_hip": r"HIP device \d+ on rank 0, KOKKOS host-staged MPI exchange",
    }
    if not re.fullmatch(expected[variant], backend.strip()):
        raise ValueError(f"LAMMPS pair style {backend!r} disagrees with variant {variant}")
    return backend.strip()


def hip_rank_profiles(stderr, ranks, precision):
    """Require a complete, unambiguous diagnostic from each rank."""
    pattern = re.compile(r"\[turbomace lammps profile\] hip-(fp32|fp64) "
                         r"rank (\d+) device (\d+) calls (\d+) builds (\d+) owned (\d+) ghosts (\d+) edges (\d+) "
                         r"peak_device_buffer_bytes (\d+) pinned_bytes (\d+) mpi_staged_bytes (\d+) peak_rss_bytes (-?\d+)")
    fields = ("rank", "device", "calls", "builds", "owned", "ghosts", "edges", "peak_device_buffer_bytes",
              "pinned_bytes", "mpi_staged_bytes", "peak_rss_bytes")
    profiles = []
    for actual, *values in pattern.findall(stderr):
        if actual != precision:
            raise ValueError(f"HIP LAMMPS ran {actual}, expected {precision}")
        profiles.append(dict(zip(fields, map(int, values))))
    profiles.sort(key=lambda p: p["rank"])
    if [p["rank"] for p in profiles] != list(range(ranks)):
        raise ValueError("missing or duplicate HIP rank profile, check TM_LAMMPS_PROFILE and the plugin version")
    return profiles


def write_data(path, cells):
    from ase import Atoms
    from ase.io import write

    unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=np.eye(3) * 3.905, pbc=True)
    atoms = unit * (cells, cells, cells)
    atoms.rattle(0.02, seed=0)
    write(path, atoms, format="lammps-data", specorder=["Sr", "Ti", "O"], masses=True)
    return len(atoms)


def script(plugin, model, precision, extra, warmup, steps):
    return f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {plugin}
pair_style turbomace {model} precision {precision} {extra}
pair_coeff * * Sr Ti O
velocity all create 300.0 4928459 mom yes rot yes
fix integrate all nve
timestep 0.001
thermo {max(1, steps // 4)}
run {warmup}
run {steps}
"""


def run_case(args, variant, ranks, workdir, atoms):
    plugin_var, run_var, extra, suffix, env_extra = VARIANTS[variant]
    plugin = args.plugin or os.environ.get(plugin_var, "")
    run = args.run or os.environ.get(run_var, "")
    if not (plugin and os.path.exists(plugin) and run):
        raise SystemExit(f"variant {variant}: set {plugin_var} (an existing plugin) and {run_var} (a run command with "
                         "{n}), or pass --plugin and --run")
    with open(os.path.join(workdir, "in.lmp"), "w") as fh:
        fh.write(script(os.path.abspath(plugin), os.path.abspath(args.model), args.precision, extra, args.warmup, args.steps))
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), **env_extra)
    cmd = shlex.split((run + suffix).format(n=ranks)) + ["-in", "in.lmp"]
    out = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=args.timeout, env=env)
    if out.returncode != 0:
        raise SystemExit(f"LAMMPS failed ({variant}, {ranks} ranks, exit {out.returncode}):\n"
                         f"{(out.stdout + out.stderr)[-3000:]}")
    row = {"variant": variant, "ranks": ranks, "threads": args.threads}
    row.update(loop_summary(out.stdout, ranks, args.warmup, args.steps, atoms))
    row["pair_style"] = check_pair_style(out.stdout, variant, args.precision)
    if variant in ("hip", "kk_hip"):
        profiles = hip_rank_profiles(out.stderr, ranks, args.precision)
        if sum(p["owned"] for p in profiles) != atoms:
            raise ValueError("HIP LAMMPS ownership disagrees with the timed run")
        if (len({p["calls"] for p in profiles}) != 1 or profiles[0]["calls"] < args.warmup + args.steps
                or any(not 0 < p["builds"] <= p["calls"] for p in profiles)):
            raise ValueError("HIP LAMMPS call or graph build counts disagree with the timed run")
        row["rank_profiles"] = profiles
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a .tmace file that covers Sr, Ti and O")
    ap.add_argument("--variant", default="cpu", help="comma-separated: " + ", ".join(VARIANTS))
    ap.add_argument("--ranks", default="1", help="comma-separated MPI rank counts (default 1)")
    ap.add_argument("--cells", type=int, default=4, help="SrTiO3 repeats per direction (default 4: 320 atoms)")
    ap.add_argument("--precision", default="fp32", choices=("fp32", "fp64"))
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--threads", type=int, default=os.environ.get("TM_LAMMPS_OMP_THREADS", "4"),
                    help="OMP_NUM_THREADS per rank (default TM_LAMMPS_OMP_THREADS or 4)")
    ap.add_argument("--plugin", help="plugin .so (default from the variant's variable)")
    ap.add_argument("--run", help="run command template with {n} (default from the variant's variable)")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    variants = args.variant.split(",")
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        ap.error(f"unknown variant(s) {unknown}; choose from {', '.join(VARIANTS)}")
    try:
        rank_counts = [int(r) for r in args.ranks.split(",")]
    except ValueError:
        ap.error("--ranks must be a comma-separated list of positive integers")
    if min(rank_counts) < 1 or min(args.cells, args.steps, args.threads) < 1 or args.warmup < 0:
        ap.error("--ranks, --cells, --steps and --threads must be positive and --warmup must be nonnegative")
    if not 0 < args.timeout < math.inf:
        ap.error("--timeout must be finite and positive")
    rows = []
    with tempfile.TemporaryDirectory() as workdir:
        natoms = write_data(os.path.join(workdir, "data.lmp"), args.cells)
        for variant in variants:
            for ranks in rank_counts:
                row = run_case(args, variant, ranks, workdir, natoms)
                rows.append(row)
                print("LAMMPSBENCH", json.dumps(row), flush=True)
    print(f"SrTiO3 {natoms} atoms, {args.precision}, {args.steps} timed steps after {args.warmup}")
    print(f"{'variant':10s} {'ranks':>5s} {'ms/step':>9s} {'atom-steps/s':>14s}")
    for r in rows:
        print(f"{r['variant']:10s} {r['ranks']:5d} {r['ms_per_step']:9.3f} {r['atom_steps_per_s']:14.4g}")
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump({"args": vars(args), "host": platform.node(), "rows": rows}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
