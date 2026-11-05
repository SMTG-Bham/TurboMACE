#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
B="srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_bench.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr python build/corr/ab.py"
F='^[A-Za-z]*/\|^bear\|^nodejs\|^ICU\|^OpenSSL\|^GCC'
$B 3 20 /rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace:cuda:fp32:6,/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace:cuda:fp64:6,c3_128:cuda:fp32:8 base=base corr=corr 2>&1 | grep -v "$F" > build/corr/ab_cuda_c3a.log
$B 3 20 hl2_128:cuda:fp32:8,plc_128:cuda:fp32:8,c2_128:cuda:fp32:8 base=base corr=corr 2>&1 | grep -v "$F" > build/corr/ab_cuda_c3b.log
$B 3 20 c3_256:cuda:fp32:8,/rds/projects/s/scanlodo-sse-workflows/TurboMACE/models/off_medium.tmace:cuda:fp32:8,hl2_128:cuda:fp64:8 base=base corr=corr 2>&1 | grep -v "$F" > build/corr/ab_cuda_c3c.log
echo QDONE
