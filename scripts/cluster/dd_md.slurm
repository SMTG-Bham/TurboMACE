#!/bin/bash
# One large structure over many GPUs with turbomace.domain_decomposition (one task per GPU, NCCL). Set --account/--qos and the
# node/GPU counts for your cluster, e.g. 64 nodes x 4 GPUs:
#   sbatch --account=<proj> --nodes=64 --ntasks-per-node=4 --gres=gpu:4 scripts/cluster/dd_md.slurm \
#          model.tmace 400 100
# Arguments: model, supercell repeats of the SrTiO3 unit cell per axis (5 atoms each), MD steps in total.
# Checkpoints go to ${TM_CKPT:-dd_ckpt} every ${TM_CKPT_EVERY:-1000} steps; submitting the same command again
# resumes from the latest one (on any number of GPUs) until the total is reached. With TM_TRAJ_EVERY=n each
# rank appends positions every n steps to ${TM_TRAJ:-dd_traj}/rank<r>.tmtraj (turbomace.domain_decomposition.traj
# reads them).
#SBATCH --job-name=tm-dd
#SBATCH --cpus-per-task=8
#SBATCH --time=2:00:00
set -euo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$ROOT/scripts/cluster/env.sh"
source "${TURBOMACE_VENV:-$ROOT/.venv-cluster}/bin/activate"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=${MASTER_PORT:-29500}
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# --export=ALL: some sites (BlueBEAR) submit with --export=NONE, which also gives srun steps an empty environment
srun --export=ALL python - "$@" <<'PY'
import sys, time
import numpy as np
from ase import Atoms
from turbomace import load
import os
from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm, restart, run_md
from turbomace.md import NVT, Langevin

model_path, reps, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rank, size, device = init_from_slurm()
tm = load(model_path, device=device, precision="fp32")
unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
             cell=np.eye(3) * 3.905, pbc=True)
skin = 0.5
grid = Grid(unit.cell.array * reps, size, tm.r_max + skin)
ckpt, every = os.environ.get("TM_CKPT", "dd_ckpt"), int(os.environ.get("TM_CKPT_EVERY", "1000"))
if os.path.exists(os.path.join(ckpt, "latest")):
    atoms, done = restart(ckpt, grid, rank, device)
else:
    atoms, done = DistributedAtoms.from_unit_cell(unit, (reps,) * 3, grid, rank, device, rattle=0.02, seed=0), 0
steps -= done
if steps <= 0:
    sys.exit(0)  # already finished
if rank == 0:
    print(f"starting at step {done}, {steps} to go", flush=True)
system = DomainSystem(tm, atoms, Comm(), skin=skin)
t = time.perf_counter()
log = run_md(system, steps, first_step=done, timestep=2.0, ensemble=NVT(Langevin(friction=0.01)), temperature=300.0,
             log_interval=10,
             checkpoint_dir=ckpt, checkpoint_interval=every, trajectory=os.environ.get("TM_TRAJ", "dd_traj"),
             trajectory_interval=int(os.environ.get("TM_TRAJ_EVERY", "0")),
             callback=(lambda s, e, k, T: print(f"step {s} E {e:.6f} eV T {T:.1f} K", flush=True)) if rank == 0 else None)
if rank == 0:
    n = 5 * reps ** 3
    dt = time.perf_counter() - t
    print(f"{n} atoms on {size} GPUs (grid {grid.dims}): {steps} steps in {dt:.1f} s, "
          f"{n * steps / dt / 1e6:.2f} M atom-steps/s", flush=True)
PY
