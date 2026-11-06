#!/bin/bash
# run inside one opt_bench.sh call: CUDA A/B vs opt-base for nl/nlm, then OMAT (no fusion) base vs worktree
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-nonlinear; D=$W/build/nl
python $D/ab.py 2 15 4 $D/nl.tmace:cuda:fp64:10 $D/nl.tmace:cuda:fp32:10 $D/nlm.tmace:cuda:fp64:10 $D/nlm.tmace:cuda:fp32:10 > $D/ab_cuda_base.txt 2>&1
WTV=x python $D/ab.py 2 15 4 /rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace:cuda:fp32:10 /rds/projects/s/scanlodo-sse-workflows/TurboMACE/omat.tmace:cpu:fp32:6 > $D/ab_omat.txt 2>&1
