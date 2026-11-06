#!/bin/bash
# case.sh <threads> <pkg> [driver args]: one fresh process on the first <threads> cores of my slice (c[16:32])
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/plan
thr=$1; pkg=$2; shift 2
SL=$(bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/core_slice.sh 16 32)
CORES=$(echo $SL | cut -d, -f1-$thr)
case $pkg in sx*) source $D/env_sx.sh;; *) source $D/env_tm.sh;; esac
export OMP_NUM_THREADS=$thr OPENBLAS_NUM_THREADS=$thr MKL_NUM_THREADS=$thr
unset OMP_PROC_BIND OMP_PLACES
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c
timeout ${CASE_TIMEOUT:-1200} taskset -c $CORES python $D/cpu_case.py --pkg $pkg --threads $thr "$@"
rc=$?; [ $rc -ne 0 ] && echo "case rc=$rc"; exit 0
