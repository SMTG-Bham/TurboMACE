#!/bin/bash
set -euo pipefail
ulimit -c 0
export R=/work/e05/e05/ogs353/turbomace-hip-20261111
O="$R/checkpoint-213"
mkdir -p "$O/profiles"
for precision in fp64 fp32; do
 for radial in exact spline; do
  for checkpoint in 0 1; do
   env TM_PROFILE=1 bash "$R/run_checkpoint_213_source.sh" python "$O/checkpoint_profile.py" --precision "$precision" --radial "$radial" --checkpoint "$checkpoint" --output "$O/profiles/$precision-$radial-$checkpoint.json" > "$O/profiles/$precision-$radial-$checkpoint.log" 2>&1
   echo "$precision $radial checkpoint=$checkpoint profile done"
  done
 done
done
