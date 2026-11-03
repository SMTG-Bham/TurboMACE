#!/bin/bash
# run inside opt_bench.sh: profiles of nl, nlm, res on both engines using the given worktree
WT=$1; D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-nonlinear/build/nl
for m in nl nlm res; do
  for p in fp64 fp32; do
    python $D/prof.py $D/$m.tmace cuda $p 10 20
    python $D/prof.py $D/$m.tmace cpu $p 6 10
  done
done
