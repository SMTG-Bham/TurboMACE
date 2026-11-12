#!/bin/bash
set -euo pipefail
export R=/work/e05/e05/ogs353/turbomace-hip-20261111
export CXX=g++
O="$R/host-tables-210"
phase() { date -u; echo "$1" | tee "$O/current-phase.txt"; }
cd "$R/checkout"
phase APPLY_210
sha256sum "$O/source.tar"
test "$(sha256sum "$O/source.tar" | cut -d' ' -f1)" = 551128c7913bc698377c86168f4eb777a622d7d198546123092a0652a7358268
tar -xf "$O/source.tar"
python - <<'PY'
import hashlib,json
from pathlib import Path
for r in json.loads(Path('build/host-tables/integrated-production-manifest.json').read_text()):
 assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256'],r
print('INTEGRATION_HASHES_PASS')
PY
phase BUILD_210
bash "$R/build_candidate_only.sh" > "$O/build.log" 2>&1
python build_tools/record_build.py --build-dir build/hip-archer2-gnu > "$O/provenance.log" 2>&1
python "$O/preserve_new.py" > "$O/preservation.log" 2>&1
phase NATIVE_210
python scripts/hip/validate.py --output "$O/native" > "$O/native.log" 2>&1
python -m pytest -q -W ignore tests/backends/test_spline_accuracy.py > "$O/spline-tests.log" 2>&1
phase WARM_NEW_124
bash "$R/run_host_tables_210_source.sh" bash "$O/run_new_warm.sh"
for scope in standard mixed; do
 set +e
 python -m bench.suite compare "$O/old-warm/$scope.json" "$O/new-warm/$scope.json" --output "$O/$scope-compare.json" > "$O/$scope-compare.log" 2>&1
 compare_exit=$?
 set -e
 echo "$compare_exit" > "$O/$scope-compare.exit"
done
phase BUILD_NEW_PROBE
python "$R/cold_ab.py" build-probe --root "$R/candidate-host-tables-210" --build-dir "$R/candidate-host-tables-210/build/recorded-cmake" --output "$O/new-probe" > "$O/new-probe.log" 2>&1
phase COLD_NEW_PROBES_PROFILE
python "$R/cold_phased.py" resume --old-cache "$O/old-cold/old-cache.json" --old-root "$R/baseline-feature-v3" --old-extensions "$R/baseline-feature-v3/python/turbomace" --new-root "$R/candidate-host-tables-210" --new-extensions "$R/candidate-host-tables-210/python/turbomace" --old-probe "$O/old-probe/table-probe" --new-probe "$O/new-probe/table-probe" --assets "$O/assets-r3" --output "$O/cold-comparison" --python "$R/hip-env/bin/python" --device hip:0 --threads 1 4 16 --repeats 3 --profiles > "$O/cold-comparison.log" 2>&1
phase COMPLETE_210
