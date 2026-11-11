#!/bin/bash
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/plan
O=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/baselines/plan-2026-11
for n in 200 1000; do for pr in fp64 fp32; do for isa in base v3 v4 auto; do
  echo "=== $(date +%T) K9 isa=$isa $pr n=$n"
  TM_ISA=$isa bash $D/case.sh 16 tm --row K9 --prec $pr --atoms $n --scope ase --tag isa=$isa --out $O/K9-tm.jsonl --budget 40 --samples 15 2>&1 | grep -E "affinity|median|rc=|rror|Warn" | cut -c1-250
done; done; done; echo K9 DONE
