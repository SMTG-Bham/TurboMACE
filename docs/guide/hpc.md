# Running on HPC clusters (Slurm)

This page covers building TurboMACE on a cluster and running it in Slurm jobs: one GPU, several GPUs on one
node, and many nodes. The examples use the scripts in `scripts/cluster/`, written for BlueBEAR (University of
Birmingham, BEAR Apps 2024a); on another cluster, change the module names and the `#SBATCH` lines.
These are NVIDIA CUDA examples. AMD HIP builds and supported workflows are described in {doc}`hip`.

## Environment and build

On most clusters PyTorch, CUDA and BLAS should come from the site's modules rather than pip, so that they
match the drivers and interconnect. Build TurboMACE in a virtual environment layered on the module PyTorch:

```bash
source scripts/cluster/env.sh          # module load CUDA, CMake, OpenBLAS, PyTorch (BlueBEAR names)
bash scripts/cluster/build.sh          # venv .venv-cluster + mace-torch, torch-sim, ase; CPU + CUDA build
```

For CPU speed, build with GCC 14.3 or newer where the cluster offers it (4-11% faster than GCC 13.3, the BEAR Apps
2024a default, with rounding-level differences in the AVX2 and AVX-512 modules; {doc}`../performance`, "Choosing
settings for speed"). Set `CXX` to it before the first build, in a fresh build directory, and load the same
compiler module in the jobs too: the extension then needs its newer `libstdc++`.

`build.sh` creates the environment in `.venv-cluster` (or `$TURBOMACE_VENV`) with `--system-site-packages`,
installs the Python dependencies, builds the CPU and CUDA backends for `$TURBOMACE_CUDA_ARCH` (default
`80;90`: A100 and H100) and prints whether CUDA was built. Run it on a node where the modules (and `nvcc`)
are available. The equivalent manual build is:

```bash
TURBOMACE_CUDA=ON pip install --no-build-isolation -e . \
    -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80 \
    -Ccmake.define.BLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so"
```

The CUDA build needs `libcuda` when it is imported and `libnvrtc` for its model-specialised kernels (without it,
the generic kernels run, several times slower), so load the CUDA module in every job that uses it. See {doc}`../getting-started/installation` for the build options. `libcuda` comes with the NVIDIA
driver, which CPU-only nodes do not have: to use a CUDA build there (for CPU runs or the CPU tests), add the
toolkit's stub directory (`$EBROOTCUDA/lib64/stubs` on BlueBEAR, `$CUDA_HOME/lib64/stubs` elsewhere) to
`LD_LIBRARY_PATH`, or install a CPU build. Without either, the test suite stops with a one-line message.

Points that apply on most clusters:

- Login nodes usually have no GPU: build the CPU backend there if you like, but run CUDA work in a job.
- Keep scripts and data on the shared filesystem, not node-local `/tmp`, so compute nodes can see them.
- Set `OMP_NUM_THREADS` to the CPU cores of the job (`$SLURM_CPUS_PER_TASK`) for CPU runs.
- HIP spline preparation also uses this host thread count, including GNU builds.
  Reserve those CPU cores explicitly and keep the same count in baseline/candidate comparisons.
- Set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` in jobs that load mace-torch checkpoints (export, comparisons).
- Some clusters (BlueBEAR among them) do not copy the submitting shell's environment into a job: pass what
  you need with `sbatch --export=ALL,NAME=value`, or set it in the script.

## One GPU

```bash
#!/bin/bash
#SBATCH --job-name=tm-relax
#SBATCH --account=<project>
#SBATCH --qos=<gpu-qos>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
set -euo pipefail
source scripts/cluster/env.sh
source .venv-cluster/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python relax_many.py
```

with, for example:

```python
# relax_many.py
from ase.io import read, write

import turbomace as tm
from turbomace.relax import FIRE, ExpCell, Relaxation

model = tm.load("model.tmace", device="cuda", precision="fp32")
structures = read("candidates.extxyz", index=":")
results = Relaxation(model, optimizer=FIRE(), cell=ExpCell()).run(structures, fmax=0.02)
write("relaxed.extxyz", [r.atoms for r in results])
print(sum(r.converged for r in results), "of", len(results), "converged")
```

`relax` and `md` pick their batch size from the free GPU memory, so one job can work through thousands of
structures. Submit with `sbatch job.sh`.

## Several GPUs on one node

For many independent structures, request the GPUs on one node and use {doc}`multi-gpu` in a single process:

```bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
...
python screen.py        # uses turbomace.MultiGPU.load("model.tmace") over all four GPUs
```

## Many nodes: one structure over many GPUs

{doc}`large-systems` runs one process per GPU. Start one Slurm task per GPU and point the processes at the
first node:

```bash
#!/bin/bash
#SBATCH --job-name=tm-dd
#SBATCH --account=<project>
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
set -euo pipefail
source scripts/cluster/env.sh
source .venv-cluster/bin/activate
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
srun --export=ALL python run_md.py
```

`--export=ALL` passes the job's environment (modules, venv) to the tasks. Some sites, BlueBEAR among them, submit
jobs with `--export=NONE`, which also gives a plain `srun` step an empty environment: the tasks then cannot even
find `python`. The same applies to `mpirun` across nodes, whose remote daemons start through `srun`; there, set
`export SLURM_EXPORT_ENV=ALL` before `mpirun`.

In the script, {func}`~turbomace.domain_decomposition.init_from_slurm` reads `SLURM_PROCID`,
`SLURM_NTASKS` and `SLURM_LOCALID` (or `RANK`, `WORLD_SIZE` and `LOCAL_RANK` under `torchrun`), selects the
task's GPU and initialises NCCL; it returns `(rank, world_size, device)`. Load the model on that device.

Jobs longer than the time limit chain through checkpoints: with `checkpoint_dir` set, submitting the same
script again resumes from the latest checkpoint, on any number of nodes ({doc}`large-systems`).
`scripts/cluster/dd_md.slurm` is a complete example (SrTiO3 supercells, Langevin MD, checkpoints and per-rank
trajectories):

```bash
sbatch --account=<project> --nodes=4 --ntasks-per-node=4 --gres=gpu:4 \
    scripts/cluster/dd_md.slurm model.tmace 200 10000     # model, repeats per axis, total steps
```

## Interactive work

For a short edit-run loop, hold a GPU allocation and run steps inside it:

```bash
sbatch --account=<project> --qos=<gpu-qos> --gres=gpu:1 --wrap "sleep 14400"
squeue --me                                          # note the job id
srun --jobid=<id> --overlap -n 1 bash my_step.sh
scancel <id>                                         # when done
```

`--overlap` lets steps share the allocation. `-n 1` starts exactly one copy of the command;
otherwise a multi-task allocation can launch duplicate benchmark processes. Cancel it when you finish.

## Other scripts in `scripts/cluster/`

| Script | Purpose |
| --- | --- |
| `env.sh`, `build.sh` | Modules and the build above |
| `test.slurm` | The test suite on one GPU |
| `merged_gate.slurm` | The checks before a merge in one job: build, CUDA suite, generic kernels, q1 parity, MD/relax/torch-sim tests, relax and NpT at 2M atoms (80 GB GPU), compute-sanitizer, and the CUDA benchmark matrix against `BASE` (default `origin/main`) built and run in the same job; `STAGES=` selects stages, logs in `build/gate/<job>` |
| `racecheck.slurm` | compute-sanitizer alone over the specialised and generic kernels |
| `relax_gpu.slurm`, `md_gpu.slurm`, `relax_sweep*.slurm` | The relaxation and MD benchmarks of {doc}`../performance` (pass the Python environment with `--export=ALL,TM_ENV=<env>`) |
| `dd_md.slurm` | Domain-decomposed MD across nodes |
| `build_lammps_plugin.sh`, `lammps_env.sh` | The LAMMPS plugin ({doc}`lammps`) |

## Profiling on a cluster

`TM_PROFILE=1` prints per-operation timings to standard error. Some sites forbid GPU performance counters, so
Nsight Compute may fail with `ERR_NVGPUCTRPERM`; `torch.profiler` and `TM_PROFILE` still work. See
{doc}`../performance` for timing GPU code correctly.
