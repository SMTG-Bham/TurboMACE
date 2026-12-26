#!/bin/bash -l
# Submit from the checkout on /work after following build_tools/README.md:
# sbatch --account=<budget> --export=ALL,TM_ENV=/work/.../hip-env scripts/archer2/hip_test.slurm
# Or pass --chdir=/work/.../TurboMACE when submitting from elsewhere.
# This is one GPU in the development partition, not an exclusive timing run.
# ARCHER2 assigns CPUs in proportion to GPUs; do not request tasks/CPUs here.
#SBATCH --job-name=tmace-hip-check
#SBATCH --partition=gpu
#SBATCH --qos=gpu-shd
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00

set -eo pipefail
: "${TM_ENV:?Set TM_ENV to the HIP validation virtual environment on /work}"
if [[ ! -f scripts/hip/validate.py ]]; then
    echo "Submit from the TurboMACE checkout on /work or pass --chdir to sbatch" >&2
    exit 1
fi
module load craype-x86-milan craype-accel-amd-gfx90a rocm/6.3.4
module load pytorch/2.9.1-gpu
source "${TM_ENV}/bin/activate"
set -u
export XDG_CACHE_HOME="$PWD/build/hip-cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
mkdir -p "$MPLCONFIGDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
srun -n 1 python scripts/hip/validate.py --expected-gfx gfx90a --expected-wave-size 64 --output "build/hip-validation/${SLURM_JOB_ID}"
