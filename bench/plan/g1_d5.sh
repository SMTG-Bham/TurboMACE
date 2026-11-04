#!/bin/bash
# D5 interface overhead (run via: srun --jobid=J --overlap -n 1 -c 32 bash bench/plan/g1_d5.sh)
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-g1
R="bash bench/plan/run_g1.sh tm python -m bench.plan.common run --row D5 --prec fp32"
S=1,2,3,4,6,8,12,16,24,32
$R --pkgs tm --scope graph --sizes $S --stop-on-fail
$R --pkgs tm --scope e2e --sizes $S --stop-on-fail
$R --pkgs ase-tm --sizes $S --stop-on-fail
$R --pkgs ts-tm --sizes $S --stop-on-fail
$R --pkgs mt --scope graph --sizes 1,2,3,4,6,8,10 --stop-on-fail
$R --pkgs mt --scope ase --sizes 1,2,3,4,6,8,10 --stop-on-fail
$R --pkgs ts-mt --sizes 1,2,3,4,6,8,10 --stop-on-fail
