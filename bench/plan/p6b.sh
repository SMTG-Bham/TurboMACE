#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-a
R="bash bench/plan/run_node.sh"
$R --row P6 --model mpa0 --structure srtio3 --sizes 3,6 --pkgs tm --prec fp32
for m in off23s off23m; do
  $R --row P6 --model $m --structure water --sizes 8,27,64,125 --pkgs sx-cap,sx-thr --prec fp32
done
$R --row P6 --model off23m --structure water --sizes 343,1000,4096 --pkgs tm,mt,mt-cueq,sx-cap,sx-thr --prec fp32 --stop-on-fail
$R --row P6 --model off23m --structure water --sizes 8,125,1000 --pkgs tm,mt,sx-thr --prec fp64
