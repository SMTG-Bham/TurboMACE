#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
R="srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_run.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr"
SAN=/rds/bear-apps/2024a/EL8-ice/software/CUDA/12.6.0/bin/compute-sanitizer
F="--tool racecheck --racecheck-report hazard --print-limit 10 --show-backtrace no --error-exitcode 86"
for k in "fp32_against_mace and corr4" "fp32_against_mace and att and not att_"; do
 for jit in 1 0; do
  echo "=== racecheck TM_JIT=$jit -k '$k'"
  TM_JIT=$jit TM_GRAPH=0 $R $SAN $F python -m pytest -q -s -W ignore -p no:cacheprovider tests/qualification/test_q1_parity.py -k "$k" 2>&1 | grep -a -E "passed|failed|SUMMARY|Error" | sort | uniq -c
 done
done
for env in "TM_SYMCON_JIT_MAX=20000" "TM_SYMCON_JIT_MAX=1"; do
 echo "=== racecheck $env big corr4 fp64 fp32"
 env $env TM_GRAPH=0 $R $SAN $F python build/corr/sancheck.py fp64 fp32 2>&1 | grep -a -E "SUMMARY|Error|^fp" | sort | uniq -c
done
echo RDONE
