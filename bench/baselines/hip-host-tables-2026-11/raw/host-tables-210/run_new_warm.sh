#!/bin/bash
set -euo pipefail
R=/work/e05/e05/ogs353/turbomace-hip-20261111
O="$R/host-tables-210/new-warm"
mkdir -p "$O"
cd "$R/candidate-host-tables-210"
rocm-smi --showuniqueid --showmeminfo vram --showuse --showpids --json > "$O/rocm-before.json"
date -u > "$O/start.txt"
python "$R/host-tables-210/audit_warm.py" "$O/runtime-audit.json"
python -m bench.suite run --config "$R/checkout/build/hip-validation/15888420-main-2cf975b/baseline-config.json" --require-all --timeout 600 --output "$O/standard.json" > "$O/standard.log" 2>&1
python build/amd-sprint/mixed_batch_bench.py --device hip:0 --output "$O/mixed.json" --warmup 3 --samples 7 --iterations 5 --threads 1 --timeout 1200 > "$O/mixed.log" 2>&1
date -u > "$O/end.txt"
rocm-smi --showuniqueid --showmeminfo vram --showuse --showpids --json > "$O/rocm-after.json"
