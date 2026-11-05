#!/bin/bash
# one locked call: TM_SYMCON_NODES A/B (CPU), OFF-small symcon DFS 1/0 per-op profile, branch per-op profiles
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr
S=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-corr/build/snap/nodes
O=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace
M=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/models
python build/corr/ab.py 3 15 c4_128:cpu:fp32:5,$O:cpu:fp32:6 n1=$S n2=$S:TM_SYMCON_NODES=2 > build/corr/ab_r7_nodes.log 2>&1
for dfs in 1 0 1 0; do python build/corr/prof.py $S 20 $M/off_small.tmace:cuda:fp32:8 TM_SYMCON_DFS=$dfs; done > build/corr/prof_r7_off.log 2>&1
python build/corr/prof.py $S 10 c4_128:cuda:fp32:8 $O:cpu:fp32:6 c4_128:cpu:fp32:5 > build/corr/prof_r7.log 2>&1
