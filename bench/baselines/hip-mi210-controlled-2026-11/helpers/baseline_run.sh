#!/bin/bash
set -euo pipefail
task_root=/work/e05/e05/ogs353/turbomace-hip-20261111
cd "$task_root/checkout"
report="$PWD/build/hip-validation/15888420-main-2cf975b"
mkdir -p "$report"
export ROCR_VISIBLE_DEVICES=0
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES TM_PROFILE
python "$task_root/prepare_baseline.py" 2>&1 | tee "$report/baseline-preparation.log"
rocm-smi --showuniqueid --showmeminfo vram --showuse --showpids --json > "$report/rocm-smi-before.json"
date -u > "$report/baseline-started.txt"
python -m bench.suite run --config "$report/baseline-config.json" --require-all --timeout 600 \
    --output "$report/baseline.json" 2>&1 | tee "$report/baseline.log"
date -u > "$report/baseline-finished.txt"
rocm-smi --showuniqueid --showmeminfo vram --showuse --showpids --json > "$report/rocm-smi-after.json"
python "$task_root/check_baseline.py" "$report/baseline.json"
printf 'BASELINE_COMPLETE\n'
