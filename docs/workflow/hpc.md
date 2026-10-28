# Running on HPC

TurboMACE ships scripts for BlueBEAR, the University of Birmingham HPC service (BEAR Apps 2024a). Build and test jobs need a GPU for the CUDA backend; the CPU backend works on any node.

## General notes

- Login nodes have no GPU. You can build the CPU backend there, but CUDA tests, benchmarks and CUDA models need a GPU allocation.
- The PyTorch module used here exists only for Ice Lake and A100 nodes, so run the build and the jobs on those node types.
- PyTorch, CUDA and OpenBLAS must come from BEAR Apps modules, not pip.
- Do not `module purge` without reloading `bear-apps/2024a/live`; `scripts/cluster/env.sh` does this for you.
- Scripts that you pass to `srun` or `sbatch` must live on the shared project filesystem (RDS), not on node-local `/tmp`, or compute nodes will not see them.

Account and QOS names below are placeholders: use your own.

## Environment and build

```bash
source scripts/cluster/env.sh
bash scripts/cluster/build.sh
```

`env.sh` loads `bear-apps/2024a/live`, CUDA 12.6.0, CMake, OpenBLAS and PyTorch 2.7.1 (CUDA 12.6.0) from BEAR Apps. `build.sh` creates a virtual environment (`.venv-cluster`, or the path in `TURBOMACE_VENV`) layered on the module PyTorch, installs mace-torch, torch-sim-atomistic and the other Python dependencies, and builds the CPU and CUDA backends for `TURBOMACE_CUDA_ARCH` (default `80;90`: A100 and H100). Run it on a node with the required modules; it prints whether CUDA was built.

An incremental rebuild after C++ changes:

```bash
TURBOMACE_CUDA=ON pip install --no-build-isolation -e . \
    -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80 \
    -Ccmake.define.BLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so" \
    -Cbuild-dir=$PWD/build/cuda
```

The CUDA module provides `libnvrtc` and `libcuda`, which are needed at import time.

## Batch jobs

Submit tests and benchmarks from the repository root:

```bash
sbatch --account=<project> --qos=<gpu-qos> scripts/cluster/test.slurm
sbatch --account=<project> --qos=<gpu-qos> scripts/cluster/bench.slurm
```

Both scripts request one GPU (`--gpus=1`), source `env.sh`, activate the virtual environment and run from `$SLURM_SUBMIT_DIR`. `test.slurm` runs the full test suite (30 minutes) and writes `test-results-<jobid>.txt`; `bench.slurm` (one hour) runs the ad hoc script `bench/bench_gpu.py` on MACE-MP-0 medium, which it downloads into `~/.cache/mace/` if missing. For the reproducible suite use the interactive pattern below.

## Interactive GPU development

For a short edit-build-test loop, reserve a GPU once, then run each step inside the reservation:

```bash
sbatch --account=<project> --qos=<gpu-qos> --gpus=1 --wrap "sleep 14400"
squeue --me                                        # note the job id
srun --jobid=<id> --overlap bash scripts/my_step.sh
scancel <id>                                       # when done
```

`--overlap` lets several `srun` steps share the reserved allocation. Cancel the reservation when you finish; per-user GPU limits apply.

Example step script, saved on RDS:

```bash
#!/bin/bash
set -euo pipefail
source scripts/cluster/env.sh
source .venv-cluster/bin/activate
python -m bench.suite run --config bench/configs/cuda.json \
    --output bench/results/cuda.json --require-all
```

## Notes

- Nsight counters are not permitted on BlueBEAR (`ERR_NVGPUCTRPERM`). Use `torch.profiler` or `TM_PROFILE=1`.
- The first CUDA call per model compiles NVRTC kernels (a second or two). Time steady-state calls only; see {doc}`performance`.
- On other clusters, adjust the module names in `env.sh`; `build.sh` says so in its header.
