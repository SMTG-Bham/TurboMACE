#!/bin/bash
# P2 extended: batches to 1024 (60 and 180 atom structures), plus torch-sim (ts-mt, ts-tm) over the whole batch range
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-g1
R="bash bench/plan/run_g1.sh tm python -m bench.plan.common run --row P2 --prec fp32"
RC="bash bench/plan/run_g1.sh cueq python -m bench.plan.common run --row P2 --prec fp32"
for S in 2x2x3 3x3x4; do
  $R --pkgs tm --sizes $S --batches 128,256,512,1024 --stop-on-fail
  $R --pkgs ts-tm,ts-mt --sizes $S --batches 1,2,4,8,16,32,64,128,256,512,1024 --stop-on-fail
  $R --pkgs mt,mt-cueq --sizes $S --batches 128,256,512 --stop-on-fail
done
