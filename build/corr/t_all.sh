#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
R="srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_run.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr"
F='^[A-Za-z]*/\|^bear\|^nodejs\|^ICU\|^OpenSSL\|^GCC'
$R python -m pytest -q -W ignore -p no:cacheprovider tests -m "not cuda and not slow" 2>&1 | grep -v "$F" | tail -15 > build/corr/t_cpu.log
CT="tests/test_cuda.py tests/test_cuda_symcon.py tests/test_cuda_memory.py tests/test_cuda_tiling.py tests/qualification/test_q1_parity.py"
$R python -m pytest -q -W ignore -p no:cacheprovider $CT -m cuda 2>&1 | grep -v "$F" | tail -15 > build/corr/t_cuda.log
TM_JIT=0 TM_GRAPH=0 $R python -m pytest -q -W ignore -p no:cacheprovider tests/test_cuda.py tests/qualification/test_q1_parity.py -m cuda 2>&1 | grep -v "$F" | tail -15 > build/corr/t_cuda_jit0.log
echo TDONE
