#!/bin/bash
set -euo pipefail
ulimit -c 0
export R=/work/e05/e05/ogs353/turbomace-hip-20261111
O="$R/checkpoint-213"
cd "$R/checkout"
python "$O/preserve.py" > "$O/preservation.log" 2>&1
/bin/date -u > "$O/pressure-start.txt"
bash "$R/run_checkpoint_213_source.sh" python "$R/candidate-checkpoint-213/build/checkpoint/qualify_checkpoint.py" --device hip:0 --output "$O/pressure" > "$O/pressure.log" 2>&1
/bin/date -u > "$O/pressure-end.txt"
mkdir -p "$O/new-warm"
rocm-smi --showuniqueid --showmeminfo vram --showuse --showpids --json > "$O/new-warm/rocm-before.json"
bash "$R/run_checkpoint_213_source.sh" python "$R/host-tables-210/audit_warm.py" "$O/new-warm/runtime-audit.json"
/bin/date -u > "$O/new-warm/start.txt"
bash "$R/run_checkpoint_213_source.sh" python -m bench.suite run --config "$R/checkout/build/hip-validation/15888420-main-2cf975b/baseline-config.json" --require-all --timeout 600 --output "$O/new-warm/standard.json" > "$O/new-warm/standard.log" 2>&1
bash "$R/run_checkpoint_213_source.sh" python "$R/candidate-checkpoint-213/build/amd-sprint/mixed_batch_bench.py" --device hip:0 --output "$O/new-warm/mixed.json" --warmup 3 --samples 7 --iterations 5 --threads 1 --timeout 1200 > "$O/new-warm/mixed.log" 2>&1
/bin/date -u > "$O/new-warm/end.txt"
rocm-smi --showuniqueid --showmeminfo vram --showuse --showpids --json > "$O/new-warm/rocm-after.json"
for scope in standard mixed; do
 set +e
 python -m bench.suite compare "$R/host-tables-210/new-warm/$scope.json" "$O/new-warm/$scope.json" --output "$O/$scope-compare.json" > "$O/$scope-compare.log" 2>&1
 code=$?
 set -e
 echo "$code" > "$O/$scope-compare.exit"
done
