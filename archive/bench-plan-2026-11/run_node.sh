#!/bin/bash
# run_node.sh <args to bench.plan.common run>: executes on the reservation, GPU 0, cores 0:7
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
exec taskset -c $(bash $R/tiling/build/core_slice.sh 0 7) bash $R/bench-plan-a/bench/plan/envs/tm.sh python -m bench.plan.common run "$@"
