#!/bin/bash
# r2_main.sh: whole run-2 CPU campaign on the exclusive node. Socket 0 = cores 0-35 (stream A), socket 1 = cores 36-71 (stream B).
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-cpu/bench/plan
L=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-cpu/logs; mkdir -p $L
echo "stage1 $(date)"
( CORE0=0 bash $D/r2_s1.sh > $L/s1_lo.log 2>&1 ) &
( CORE0=36 bash $D/r2_p1.sh > $L/p1.log 2>&1 ) &
wait
echo "stage2 $(date)"
THR="64" CORE0=0 bash $D/r2_s1.sh > $L/s1_64.log 2>&1
CORE0=0 bash $D/r2_s1_100k.sh > $L/s1_100k.log 2>&1
echo "stage3 $(date)"
( CORE0=0 bash -c "bash $D/r2_p1_mt.sh > $L/p1_mt.log 2>&1; bash $D/r2_p6.sh > $L/p6.log 2>&1; bash $D/r2_u1.sh > $L/u1.log 2>&1" ) &
( CORE0=36 bash -c "bash $D/r2_f3.sh > $L/f3.log 2>&1; bash $D/r2_k9.sh > $L/k9.log 2>&1; bash $D/r2_d1.sh > $L/d1.log 2>&1" ) &
wait
echo "ALL DONE $(date)"
