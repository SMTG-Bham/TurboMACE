#!/bin/bash -l
set -eo pipefail
module load PrgEnv-gnu craype-x86-milan craype-accel-amd-gfx90a rocm/6.3.4 pytorch/2.9.1-gpu
task_root=/work/e05/e05/ogs353/turbomace-hip-20261111
source "$task_root/hip-env/bin/activate"
set -u
cd "$task_root/checkout"
export XDG_CACHE_HOME="$task_root/cache"
export PIP_CACHE_DIR="$task_root/cache/pip"
export MPLCONFIGDIR="$task_root/cache/matplotlib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
exec "$@"
