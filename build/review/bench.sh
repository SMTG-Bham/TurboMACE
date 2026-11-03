#!/bin/bash
# copy of tiling/build/opt_bench.sh adapted to job 60592734 (cores 36-67): same lock, GPU 1, upper 16 cores
L=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/locks/bench.lock
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16
unset OMP_PROC_BIND OMP_PLACES
exec flock -x $L taskset -c 52-67 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/wt_run.sh "$@"
