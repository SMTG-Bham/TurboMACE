#!/bin/bash
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; T=$R/tiling/build
CORES=$(bash $T/core_slice.sh 0 16)
TM_PROFILE=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= taskset -c $CORES bash $T/wt_run_cpu.sh $1 python $R/cpu-vs-sx/bench/plan/cpu_case.py --pkg tm --row P --model omat0 --prec fp64 --atoms 1000 --scope ase --threads 16 --samples 3 --warmup 1 --no-fid --out /dev/null 2>&1
