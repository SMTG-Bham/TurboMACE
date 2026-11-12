#!/bin/bash
set -euo pipefail
ulimit -c 0
export R=/work/e05/e05/ogs353/turbomace-hip-20261111
O="$R/checkpoint-213"
for radial in exact spline; do
 dir="$O/post-oom-calibration/fp64-$radial"
 mkdir -p "$dir"
 env LD_PRELOAD="$O/hip_alloc_trace.so:$LD_PRELOAD" TM_HIP_ALLOC_TRACE="$dir/alloc.jsonl" bash "$R/run_checkpoint_213_source.sh" python "$O/calibrate_after_oom.py" --precision fp64 --radial "$radial" --atoms 16384 --reserve-mib 512 --output "$dir/result" > "$dir/run.log" 2>&1
 echo "fp64 $radial post-OOM calibration done"
done
