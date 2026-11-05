#!/bin/bash
# F4: 20 fresh-process repeats of tm fp32 OMAT-0 1000 atoms 16 threads (and fp64 at 135 atoms)
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/plan
O=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/baselines/plan-2026-11
for i in $(seq 1 20); do for cfg in "fp32 1000" "fp64 135"; do set -- $cfg
  echo "=== $(date +%T) F4 rep $i $1 $2"
  bash $D/case.sh 16 tm --row F4 --prec $1 --atoms $2 --scope ase --tag rep$i --out $O/F4-tm.jsonl --samples 30 --budget 60 --no-fid 2>&1 | grep -E "median|rc=|rror" | cut -c1-250
done; done; echo F4 DONE
