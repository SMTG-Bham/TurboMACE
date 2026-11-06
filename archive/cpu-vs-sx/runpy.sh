#!/bin/bash
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; T=$R/tiling/build
CORES=$(bash $T/core_slice.sh 0 16); wt=$1; shift
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= taskset -c $CORES bash $T/wt_run_cpu.sh $wt python "$@" 2>&1 | grep -v Warn
