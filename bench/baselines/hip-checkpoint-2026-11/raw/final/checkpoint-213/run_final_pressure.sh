#!/bin/bash
set -euo pipefail
ulimit -c 0
export R=/work/e05/e05/ogs353/turbomace-hip-20261111
O="$R/checkpoint-213"
mkdir -p "$O/final-pressure-logs"
for precision in fp64 fp32; do
 for radial in exact spline; do
  bash "$R/run_checkpoint_213_source.sh" python "$O/run_verified_case.py" --precision "$precision" --radial "$radial" > "$O/final-pressure-logs/$precision-$radial.log" 2>&1
  echo "$precision $radial final pressure passed"
 done
done
