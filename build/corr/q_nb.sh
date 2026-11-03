#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
B="srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_bench.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr python build/corr/ab.py"
F='^[A-Za-z]*/\|^bear\|^nodejs\|^ICU\|^OpenSSL\|^GCC'
$B 3 20 c4_128:cuda:fp64:8,c4_128:cuda:fp32:8,c4_32l3:cuda:fp32:8 nb1=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr/build/snap/nb:TM_SYMCON_NB=1 nb2=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr/build/snap/nb:TM_SYMCON_NB=2 nb4=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr/build/snap/nb:TM_SYMCON_NB=4 2>&1 | grep -v "$F" > build/corr/ab_cuda_nb.log
echo QDONE
