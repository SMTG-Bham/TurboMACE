#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
B="srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_bench.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr python build/corr/ab.py"
F='^[A-Za-z]*/\|^bear\|^nodejs\|^ICU\|^OpenSSL\|^GCC'
V="base=base walk=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr/build/snap/dfs1 chunked=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr/build/snap/dfs1:TM_SYMCON_DFS=0 rows=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr/build/snap/dfs1:TM_SYMCON_DFS=0:TM_SYMCON_CHUNK=0"
$B 3 20 c4_128:cpu:fp32:5,/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace:cpu:fp32:6 $V 2>&1 | grep -v "$F" > build/corr/ab_cpu_a.log
$B 3 20 /rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace:cpu:fp64:6,c3_128:cpu:fp32:5 $V 2>&1 | grep -v "$F" > build/corr/ab_cpu_b.log
echo QDONE
