#!/bin/bash
# k_sweep.sh <k1|k2|...> [--pkgs tm,mt] : a kernel sweep on GPU 0 and host cores 0:16 (srun --jobid=<id> --overlap -n 1 -c 32 bash bench/plan/k_sweep.sh k1)
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
cd $HERE
exec taskset -c $(bash $R/tiling/build/core_slice.sh 0 16) python3 -m bench.plan.kernels sweep "$@"
