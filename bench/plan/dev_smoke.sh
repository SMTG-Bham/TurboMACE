#!/bin/bash
# CPU API smoke test of drv.py (cores 30,31 only): dev_smoke.sh <case-json>
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
cd $R/bench-run2-g1
export G1_DEV=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
exec taskset -c 30,31 bash bench/plan/envs/tm.sh python -m bench.plan.drv worker "$1"
