#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-a
R="bash bench/plan/run_node.sh"
for v in residual plain_first density agnesi_zbl corr2_lmax2 corr4 three_layers nonlinear att; do
  $R --row P5 --model syn:$v --structure cho --sizes 3 --pkgs tm,mt,mt-cueq --prec fp32
done
for c in 32 128 256; do
  $R --row P5 --model syn:residual:$c --structure cho --sizes 3 --pkgs tm,mt,mt-cueq --prec fp32
done
# P6: OFF23 medium, water boxes (n molecules ~ 8, 64, 216, 1000), and other foundation models on SrTiO3
for m in off23s off23m; do
  $R --row P6 --model $m --structure water --sizes 8,27,64,125 --pkgs tm,mt,mt-cueq,sx-cap,sx-thr --prec fp32 --stop-on-fail
done
for m in mpa0 mp0b3; do
  $R --row P6 --model $m --structure srtio3 --sizes 3,6 --pkgs tm,mt,mt-cueq,sx-cap,sx-thr --prec fp32
done
