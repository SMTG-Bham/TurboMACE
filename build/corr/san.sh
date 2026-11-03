#!/bin/bash
# racecheck / memcheck over the depth-first symcon kernels (NVRTC and generic walk) and the generic path
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
SAN=$(command -v compute-sanitizer || echo "$EBROOTCUDA/bin/compute-sanitizer")
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 TM_DEBUG=1
run() {  # run <tool> <env...> -- <pytest -k>
  local tool=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  echo "=== $tool ${envs[*]} -k '$1'"
  env "${envs[@]}" timeout 1800 "$SAN" --tool "$tool" --racecheck-report hazard --print-limit 10 --show-backtrace no \
    --error-exitcode 86 python -m pytest -q -s -W ignore -p no:cacheprovider tests/qualification/test_q1_parity.py -k "$1" 2>&1 \
    | grep -a -E "passed|failed|SUMMARY|hazard|Error|symcon" | sort | uniq -c | sort -rn | head -8
  echo "exit ${PIPESTATUS[0]}"
}
K="test_cuda_fp64_against_cpu_and_fp32_against_mace and"
run racecheck TM_JIT=1 TM_GRAPH=0 -- "$K corr4"
run racecheck TM_JIT=0 TM_GRAPH=0 -- "$K corr4"
run racecheck TM_SYMCON_JIT_MAX=1 TM_GRAPH=0 -- "$K corr4"
run racecheck TM_JIT=1 TM_GRAPH=0 -- "$K att"
run racecheck TM_JIT=0 TM_GRAPH=0 -- "$K att"
run memcheck TM_JIT=1 TM_GRAPH=0 -- "$K corr4"
run memcheck TM_SYMCON_JIT_MAX=1 TM_GRAPH=0 -- "$K corr4"
