#!/bin/bash
# TM_SYMCON_NODES A/B (CPU), snapshot build/snap/nodes
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
while ! grep -q PDONE build/corr/q_r5.out 2>/dev/null; do sleep 20; done
S=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr/build/snap/nodes
O=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace
srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_bench.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr python build/corr/ab.py 4 15 c4_128:cpu:fp32:5,$O:cpu:fp32:6,c3_128:cpu:fp32:5,$O:cpu:fp64:6 n1=$S n2=$S:TM_SYMCON_NODES=2 2>&1 | grep -v '^[A-Za-z]*/\|^bear\|^nodejs\|^ICU\|^OpenSSL\|^GCC' > build/corr/ab_r6_nodes.log
echo NDONE
