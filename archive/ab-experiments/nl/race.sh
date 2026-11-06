#!/bin/bash
# racecheck/memcheck on the nl_gate kernels (q1 parity, nonlinear variants)
SAN=$(command -v compute-sanitizer || echo "$EBROOTCUDA/bin/compute-sanitizer")
export OMP_NUM_THREADS=4
for tool in racecheck memcheck; do
  for k in "fp32_against_mace and nonlinear" ; do
    echo "=== $tool -k $k"
    TM_GRAPH=0 timeout 2400 "$SAN" --tool $tool --print-limit 10 --show-backtrace no --error-exitcode 86 \
      python -m pytest -q -s -W ignore -p no:cacheprovider tests/qualification/test_q1_parity.py -k "$k" 2>&1 \
      | grep -a -E "passed|failed|SUMMARY|hazard|Error" | sort | uniq -c | head -8
    echo "exit ${PIPESTATUS[0]}"
  done
done
