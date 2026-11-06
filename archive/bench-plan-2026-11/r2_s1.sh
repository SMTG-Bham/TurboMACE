#!/bin/bash
# S1 strong scaling 1..64 threads (whole node, serial). Args: optional PREC list in $PRECS.
source $(dirname $0)/r2_lib.sh
for pr in ${PRECS:-fp64 fp32}; do
 for n in ${SIZES:-1000 10000}; do
  for t in ${THR:-32 16 8 4 2 1}; do
   for p in tm sx-thr mt; do
    if [ $p = mt ] && [ $n -ge 10000 ] && [ $t -lt 16 ]; then echo "SKIP mt n=$n t=$t (calls of 100-300 s; cell not run, see REPORT-CPU2)"; continue; fi
    BUD=40; SM=10; [ $p = mt ] && { BUD=30; SM=6; }
    run $t $p --row S1 --prec $pr --atoms $n --scope ase --out $O/S1-$p.jsonl --budget $BUD --samples $SM --no-fid --tag run2
   done
  done
 done
done
echo S1 DONE
