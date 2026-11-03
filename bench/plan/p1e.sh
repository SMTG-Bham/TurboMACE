#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-a
R="bash bench/plan/run_node.sh"
$R --row P1 --pkgs tm,mt,mt-cueq --sizes 1,2,3,4,6,10,16,26 --prec fp32 --scope e2e --stop-on-fail
$R --row P1 --pkgs tm --sizes 1 --prec fp32,fp64 --scope graph
$R --row P1 --pkgs mt,mt-cueq,sx-cap,sx-thr --sizes 1 --prec fp32 --scope graph
