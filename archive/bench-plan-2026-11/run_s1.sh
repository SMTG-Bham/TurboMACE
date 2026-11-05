#!/bin/bash
# S1: CPU strong scaling, threads 1,2,4,8 (16 comes from P1 at 200/1000/4000 atoms, rerun here for identical conditions); fp64
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/plan
O=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/baselines/plan-2026-11
for n in 200 1000 4000; do for t in 16 8 4 2 1; do for p in tm mt sx-thr; do
  echo "=== $(date +%T) S1 $p t=$t n=$n"
  bash $D/case.sh $t $p --row S1 --prec ${PREC:-fp64} --atoms $n --scope ase --out $O/S1-$p.jsonl --budget 40 --samples 10 --no-fid 2>&1 | grep -E "affinity|median|rc=|rror" | cut -c1-250
done; done; done; echo S1 DONE
