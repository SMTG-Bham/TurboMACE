#!/bin/bash
set -euo pipefail
ulimit -c 0
export R=/work/e05/e05/ogs353/turbomace-hip-20261111
O="$R/checkpoint-213"
for precision in fp64 fp32; do
 atoms=54872
 if test "$precision" = fp32; then atoms=110592; fi
 for radial in exact spline; do
  dir="$O/final-calibration/$precision-$radial"
  mkdir -p "$dir"
  env LD_PRELOAD="$O/hip_alloc_trace.so:$LD_PRELOAD" TM_HIP_ALLOC_TRACE="$dir/alloc.jsonl" bash "$R/run_checkpoint_213_source.sh" python "$O/calibrate_final.py" --precision "$precision" --radial "$radial" --atoms "$atoms" --reserve-mib 512 --output "$dir/result" > "$dir/run.log" 2>&1
  echo "$precision $radial final calibration done"
 done
done
