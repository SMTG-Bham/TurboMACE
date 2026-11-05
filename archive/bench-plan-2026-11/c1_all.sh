#!/bin/bash
# C1 on GPU 1: all packages, fp32 then fp64. Run through srun on the reserved node.
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
O=$W/bench/baselines/plan-2026-11
cap() { # env package precision start [growth]
  bash $W/bench/plan/run.sh $1 python -m bench.plan.capacity --package $2 --precision $3 --start $4 --growth ${5:-2} --out $O/C1-$2.jsonl
}
cap tm tm-tiled fp32 4000000
cap tm tm fp32 600000
cap sx sx-cap fp32 2000000
cap sx sx-thr fp32 500000
cap cueq mt-cueq fp32 20000
cap tm mt fp32 5000
cap tm tm fp64 300000
cap tm tm-tiled fp64 2000000
cap sx sx-cap fp64 1000000
cap sx sx-thr fp64 250000
cap cueq mt-cueq fp64 10000
cap tm mt fp64 3000
# rerun after the OOM classifier fix (Kokkos "failed to allocate" was recorded as 'failed')
cap sx sx-cap fp32 250000
