#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
while ! grep -q QDONE build/corr/q_r4.out 2>/dev/null; do sleep 20; done
srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_bench.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr bash build/corr/q_prof2.sh 2>&1 | grep -v '^[A-Za-z]*/\|^bear\|^nodejs\|^ICU\|^OpenSSL\|^GCC' > build/corr/prof2.log
echo PDONE
