#!/bin/bash
# C1 resume 2 (run with srun -c 32 --cpu-bind=none): mace-torch fp32 summary, then fp64 rows for tm, tm-tiled, mt-cueq, mt.
# Symmetrix rows are NOT here: its capacity runs must reproduce the earlier configuration (see sxl/compare.sh, capacity logs).
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
O=$W/bench/baselines/plan-2026-11
cap() { e=$1; p=$2; pr=$3; s=$4; shift 4
  bash $W/bench/plan/run.sh $e python -m bench.plan.capacity --package $p --precision $pr --start $s --out $O/C1-$p.jsonl "$@"; }
cap cueq mt fp32 5000 --known-ok 11830 --known-bad 12675
cap tm tm fp64 300000
cap tm tm-tiled fp64 2000000
cap cueq mt-cueq fp64 10000
cap cueq mt fp64 3000
echo "C1 RESUME2 DONE $(date +%H:%M)"
