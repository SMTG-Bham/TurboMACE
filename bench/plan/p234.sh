#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-a
R="bash bench/plan/run_node.sh"
# P3 output cost
$R --row P3 --pkgs tm,mt,mt-cueq,sx-cap,sx-thr --sizes 3,6,10 --prec fp32 --outputs e,ef,efs
# P4 precision (fidelity vs mace-torch fp64 included in each record)
$R --row P4 --pkgs tm,mt,mt-cueq,sx-cap,sx-thr --sizes 3,6 --prec fp32,fp64
# P2 batched throughput: 60 and 180 atoms
$R --row P2 --pkgs tm,mt,mt-cueq,sx-cap,sx-thr --sizes 2x2x3,3x3x4 --prec fp32 --batches 1,2,4,8,16,32,64 --stop-on-fail
