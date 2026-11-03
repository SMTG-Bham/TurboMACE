#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
B="srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_bench.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr python build/corr/ab.py"
F='^[A-Za-z]*/\|^bear\|^nodejs\|^ICU\|^OpenSSL\|^GCC'
V="base=base corr=corr chunked=corr:TM_SYMCON_DFS=0 rows=corr:TM_SYMCON_DFS=0:TM_SYMCON_CHUNK=0"
$B 3 20 c4_128:cpu:fp32:5,c4_128:cpu:fp64:5 $V 2>&1 | grep -v "$F" > build/corr/ab_cpu_a.log
$B 3 20 /rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace:cpu:fp32:6,/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace:cpu:fp64:6 $V 2>&1 | grep -v "$F" > build/corr/ab_cpu_b.log
$B 3 20 c3_128:cpu:fp32:5,hl2_128:cpu:fp32:5 $V 2>&1 | grep -v "$F" > build/corr/ab_cpu_c.log
echo QDONE
