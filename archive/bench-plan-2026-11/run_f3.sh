#!/bin/bash
# F3: one TM_* switch off at a time, tm fp64 and fp32, 1000 atoms (srtio3), OMAT-0 and MPA-0; 16 threads
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/plan
O=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/baselines/plan-2026-11
for m in omat0 mpa0; do for pr in fp64 fp32; do
 for sw in DEFAULT TM_PLAN=0 TM_OVERWRITE=0 TM_CONV_FUSE=0 TM_CONV_CHUNK=16 TM_SYMCON_DFS=0 TM_NODE_DIV=0 TM_NL_FUSE=0 TM_ATT_PAIR=0 DEFAULT; do
  echo "=== $(date +%T) F3 $m $pr $sw"
  if [ $sw = DEFAULT ]; then E=""; else E="env $sw"; fi
  $E bash $D/case.sh 16 tm --row F3 --model $m --prec $pr --atoms 1000 --scope ase --tag "$sw" --out $O/F3-tm.jsonl --budget 40 --samples 15 --no-fid 2>&1 | grep -E "affinity|median|rc=|rror" | cut -c1-250
 done; done; done; echo F3 DONE
