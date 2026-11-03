#!/bin/bash
# per-op profiles and setup times (one locked call)
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr; Bs=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-base
P="python build/corr/prof.py"
$P $W 20 c4_128:cuda:fp64:8 c4_128:cuda:fp32:8 c4_32l3:cuda:fp32:8 c4_128:cpu:fp32:5 c4_128:cpu:fp64:5 /rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace:cpu:fp32:6
$P $Bs 20 c4_128:cpu:fp32:5 /rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace:cpu:fp32:6
for wt in $Bs $W; do for m in c4_128 c4_32l3 /rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace; do for p in fp32 fp64; do
  echo "setup $wt $m $p $(bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/wt_run.sh $wt python build/corr/setup.py $m cuda $p 4 2>/dev/null | tail -1)"
done; done; done
echo "setup TM_JIT=0 c4_128 fp64 corr $(TM_JIT=0 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/wt_run.sh $W python build/corr/setup.py c4_128 cuda fp64 4 2>/dev/null | tail -1)"
