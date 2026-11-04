#!/bin/bash
# run_g0.sh <env: tm|cueq|sx> <cmd...>: GPU 0, host cores c[0:16] of the step's own affinity (needs srun -n 1 -c 32)
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
E=$1; shift
exec taskset -c $(bash $R/tiling/build/core_slice.sh 0 16) bash $HERE/bench/plan/envs/$E.sh "$@"
