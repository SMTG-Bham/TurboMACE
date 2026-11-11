#!/bin/bash
# restart 2 (08:30): remaining CPU/CUDA A/B across the corr variants and OFF
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
B="srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_bench.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr python build/corr/ab.py"
F='^[A-Za-z]*/\|^bear\|^nodejs\|^ICU\|^OpenSSL\|^GCC'
M=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/models
V="base=base corr=corr dfs0=corr:TM_SYMCON_DFS=0"
$B 3 15 c4_128:cpu:fp64:5,hl2_128:cpu:fp32:5,c2_128:cpu:fp32:5,plc_128:cpu:fp32:5,$M/off_medium.tmace:cpu:fp32:5 $V 2>&1 | grep -v "$F" > build/corr/ab_r2_cpu.log
$B 3 20 hl2_128:cuda:fp32:8,c2_128:cuda:fp32:8,plc_128:cuda:fp32:8,c3_256:cuda:fp32:8,$M/off_small.tmace:cuda:fp32:8,$M/off_medium.tmace:cuda:fp64:8 base=base corr=corr 2>&1 | grep -v "$F" > build/corr/ab_r2_cuda.log
echo QDONE
