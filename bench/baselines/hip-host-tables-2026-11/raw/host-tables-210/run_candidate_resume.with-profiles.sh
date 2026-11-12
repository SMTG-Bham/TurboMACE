#!/bin/bash
set -euo pipefail
export R=/work/e05/e05/ogs353/turbomace-hip-20261111
O="$R/host-tables-210"
phase() { date -u; echo "$1" | tee "$O/current-phase.txt"; }
cd "$R/checkout"
phase SPLINE_TEST_GNU_FIX
mkdir -p "$O/compiler-path"
ln -s "$(command -v g++)" "$O/compiler-path/c++"
readlink -f "$O/compiler-path/c++" > "$O/spline-test-compiler.txt"
"$O/compiler-path/c++" --version >> "$O/spline-test-compiler.txt"
env PATH="$O/compiler-path:$PATH" python -m pytest -q -W ignore tests/backends/test_spline_accuracy.py > "$O/spline-tests-r2.log" 2>&1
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
