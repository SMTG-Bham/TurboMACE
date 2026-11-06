#!/bin/bash
# S1 at 98415 atoms (tm, sx-thr only; mt does not fit in the time budget: 110 GB and about 60 s per call already at 10k)
source $(dirname $0)/r2_lib.sh
for pr in fp64 fp32; do for t in 64 32 16 8; do for p in tm sx-thr; do
  run $t $p --row S1 --prec $pr --atoms 98415 --scope ase --out $O/S1-$p.jsonl --budget 60 --samples 5 --no-fid --tag run2
done; done; done; echo S1-100k DONE
