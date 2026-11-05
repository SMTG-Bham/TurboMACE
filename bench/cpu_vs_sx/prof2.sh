#!/bin/bash
# prof2.sh <wt> <atoms> <prec> [env...]: conv-only profile lines + median
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; T=$R/tiling/build
CORES=$(bash $T/core_slice.sh 0 16); wt=$1; n=$2; pr=$3; shift 3
env "$@" TM_PROFILE=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= taskset -c $CORES bash $T/wt_run_cpu.sh $wt python $R/cpu-vs-sx/bench/plan/cpu_case.py --pkg tm --row P --model omat0 --prec $pr --atoms $n --scope graph --threads 16 --samples 6 --warmup 2 --no-fid --out /dev/null 2>&1 | grep -E "conv|symcon|median" | tail -12
