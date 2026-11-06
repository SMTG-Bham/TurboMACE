#!/bin/bash
# r2_case.sh <threads> <pkg> [cpu_case.py args]: one fresh process pinned to cores CORE0..CORE0+threads-1 (default CORE0=0).
# No OMP_PROC_BIND/OMP_PLACES. Extra environment (TM_*, SYMMETRIX_*) is inherited.
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-cpu/bench/plan
thr=$1; pkg=$2; shift 2
c0=${CORE0:-0}; CORES=$c0-$((c0+thr-1))
case $pkg in sx*) source $D/r2_env.sh sx;; *) source $D/r2_env.sh tm;; esac
export OMP_NUM_THREADS=$thr OPENBLAS_NUM_THREADS=$thr MKL_NUM_THREADS=$thr
unset OMP_PROC_BIND OMP_PLACES
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-cpu
timeout ${CASE_TIMEOUT:-1500} taskset -c $CORES python $D/cpu_case.py --pkg $pkg --threads $thr "$@"
rc=$?; [ $rc -ne 0 ] && echo "case rc=$rc"; exit 0
