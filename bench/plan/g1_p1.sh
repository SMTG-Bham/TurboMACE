#!/bin/bash
# P1 toward 1e7 atoms: tm graph and e2e (auto tiling), fp32; fp64 to its own limit; sx-cap beyond the earlier 320k
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-g1
R="bash bench/plan/run_g1.sh tm python -m bench.plan.common run --row P1 --timeout 3600"
$R --pkgs tm --scope graph --prec fp32 --sizes 50,63,74,100,126 --stop-on-fail
$R --pkgs tm --scope e2e --prec fp32 --sizes 50,63,74,100,126 --stop-on-fail
$R --pkgs tm --scope graph --prec fp64 --sizes 50,63,100 --stop-on-fail
$R --pkgs tm --scope e2e --prec fp64 --sizes 50,63,100 --stop-on-fail
bash bench/plan/run_g1.sh sx python -m bench.plan.common run --row P1 --timeout 3600 --pkgs sx-cap,sx-thr --prec fp32 --sizes 50,58 --stop-on-fail
