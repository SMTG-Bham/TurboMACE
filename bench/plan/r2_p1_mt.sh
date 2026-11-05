#!/bin/bash
source $(dirname $0)/r2_lib.sh
for n in ${SIZES:-5 40 135 200 320 1000 2000 4000 10000}; do for pr in fp64 fp32; do
  run 16 mt --row P1 --model omat0 --prec $pr --atoms $n --scope ase --out $O/P1-mt.jsonl --budget 40 --tag run2
done; done; echo P1-mt DONE
