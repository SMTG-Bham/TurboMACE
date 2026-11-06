#!/bin/bash
# k_run.sh '<case json>' : one kernel case on GPU 0, host cores slice 0:16 of the step's affinity (needs srun -c 32)
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
cd $HERE
exec taskset -c $(bash $R/tiling/build/core_slice.sh 0 16) python3 -m bench.plan.kernels case "$@"
