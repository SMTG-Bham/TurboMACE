#!/bin/bash
# K9 ISA levels (tm, 16 threads, ase scope): MPA-0 1000, OFF23 small water 999, OMAT-0 4000 and 1000 (post-fix repeat)
source $(dirname $0)/r2_lib.sh
for cfg in "mpa0 srtio3 1000" "off23s water 999" "omat0 srtio3 4000"; do read m st n <<< "$cfg"
 for pr in fp64 fp32; do for isa in base v3 v4 auto; do
  TM_ISA=$isa bash -c "source $D/r2_lib.sh; run 16 tm --row K9 --model $m --struct $st --prec $pr --atoms $n --scope ase --tag isa=$isa --out $O/K9-tm.jsonl --budget 40 --samples 15"
 done; done
done; echo K9 DONE
