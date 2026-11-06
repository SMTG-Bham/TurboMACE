#!/bin/bash
# P6 CPU structure kinds at about 1000 atoms, 16 threads. mt fp64 first (it writes the fidelity reference for new structures).
source $(dirname $0)/r2_lib.sh
for cfg in "omat0 srtio3 1000" "omat0 slab 1000" "omat0 triclinic 1000" "off23m water 999" "off23m droplet 999"; do read m st n <<< "$cfg"
 for pr in fp64 fp32; do for p in mt tm sx-cap sx-thr; do
  run 16 $p --row P6 --model $m --struct $st --prec $pr --atoms $n --scope ase --out $O/P6-$p.jsonl --budget 40 --tag run2-cpu
 done; done
done; echo P6 DONE
