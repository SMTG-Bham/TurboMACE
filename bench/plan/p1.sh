#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-a
for prec in fp32 fp64; do
bash bench/plan/run_node.sh --row P1 --pkgs tm,mt,mt-cueq,sx-cap,sx-thr --sizes 2,3,4,6,8,10,13,16,20,26,32,40 --prec $prec --stop-on-fail
done
