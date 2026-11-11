#!/bin/bash
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c
until grep -q "P1 DONE" $D/logs/p1.log; do sleep 20; done
for s in k9 s1 u1 f3 f4 k8; do
  [ $(date +%H%M) -ge 2215 ] && [ $(date +%H%M) -lt 2300 ] && { echo "past 22:15, skip $s"; continue; }
  bash $D/bench/plan/run_$s.sh > $D/logs/$s.log 2>&1
done
echo CHAIN DONE > $D/logs/chain.done
