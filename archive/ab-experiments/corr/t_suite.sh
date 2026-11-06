#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
R="srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_run.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr"
$R python -m pytest -q -W ignore -p no:cacheprovider tests -m "not cuda and not slow" -x 2>&1 | tail -15 > build/corr/t_cpu_suite.log
$R python -m pytest -q -W ignore -p no:cacheprovider tests/test_cuda.py tests/test_cuda_symcon.py tests/qualification/test_q1_parity.py -m "cuda or not cuda" -k "cuda or jit" 2>&1 | tail -15 > build/corr/t_cuda.log
TM_JIT=0 TM_GRAPH=0 $R python -m pytest -q -W ignore -p no:cacheprovider tests/qualification/test_q1_parity.py -k "cuda and (corr4 or att or hidden_l2 or corr2 or per_layer)" 2>&1 | tail -8 > build/corr/t_cuda_jit0.log
echo TDONE
