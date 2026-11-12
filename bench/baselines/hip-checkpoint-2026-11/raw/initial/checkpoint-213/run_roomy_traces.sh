#!/bin/bash
set -euo pipefail
ulimit -c 0
export R=/work/e05/e05/ogs353/turbomace-hip-20261111
O="$R/checkpoint-213"
for precision in fp64 fp32; do
 for radial in exact spline; do
  dir="$O/roomy-traces-r2/$precision-$radial"
  mkdir -p "$dir"
  env LD_PRELOAD="$O/hip_alloc_trace.so:$LD_PRELOAD" TM_HIP_ALLOC_TRACE="$dir/alloc.jsonl" bash "$R/run_checkpoint_213_source.sh" python "$O/roomy_trace-r2.py" --atoms 16384 --precision "$precision" --radial "$radial" --output "$dir/result" > "$dir/run.log" 2>&1
  echo "$precision $radial done"
 done
done
