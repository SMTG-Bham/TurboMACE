#!/bin/bash
# resume of C1 after the first driver was stopped (1-core affinity bug, mace-torch version change); run with srun -c 32
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
O=$W/bench/baselines/plan-2026-11
cap() { # env package precision start [extra args]
  e=$1; p=$2; pr=$3; s=$4; shift 4
  bash $W/bench/plan/run.sh $e python -m bench.plan.capacity --package $p --precision $pr --start $s --out $O/C1-$p.jsonl "$@"
}
cap sx sx-thr fp32 1500000 --known-ok 1026895 --known-bad 2080880
cap sx sx-cap fp32 250000
cap cueq mt-cueq fp32 20000
cap cueq mt fp32 5000
cap tm tm fp64 300000
cap tm tm-tiled fp64 2000000
cap sx sx-cap fp64 1000000
cap sx sx-thr fp64 250000
cap cueq mt-cueq fp64 10000
cap cueq mt fp64 3000
