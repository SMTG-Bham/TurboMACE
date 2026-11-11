#!/bin/bash
set -euo pipefail
ulimit -c 0
task_root=/work/e05/e05/ogs353/turbomace-hip-20261111
output="$task_root/checkout/build/qualification/15888420-candidate-v3"
mkdir -p "$output"
exec > "$output/rank-3-pressure-r4.log" 2>&1
date -u
printf 'PHYSICAL_GPU=3 LOGICAL_DEVICE=hip:0 SLURM_STEP_GPUS=%s\n' "${SLURM_STEP_GPUS-}"
taskset -pc $$
rocm-smi --showuniqueid --json
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES TM_PROFILE
export ROCR_VISIBLE_DEVICES=3
set +e
python scripts/hip/qualify_batching.py --device hip:0 --atoms 8192 --minimum-free-mib 64 --output "$output/batching-r4"
status=$?
set -e
printf '%s\n' "$status" > "$output/batching-r4.exit"
printf 'PRESSURE_EXIT=%s\n' "$status"
exit "$status"
