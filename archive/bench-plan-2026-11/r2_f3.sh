#!/bin/bash
# F3 ablations: one TM_* switch off at a time, tm, 1000/999 atoms, 16 threads, ase scope. MPA-0 (SrTiO3) and OFF23 small (water box)
source $(dirname $0)/r2_lib.sh
SW="DEFAULT TM_PLAN=0 TM_OVERWRITE=0 TM_CONV_FUSE=0 TM_CONV_CHUNK=16 TM_CONV_SKIP=0 TM_SYMCON_DFS=0 TM_NODE_DIV=0 TM_NL_FUSE=0 TM_ATT_PAIR=0 DEFAULT"
for cfg in "mpa0 srtio3 1000" "off23s water 999"; do read m st n <<< "$cfg"
 for pr in fp64 fp32; do for sw in $SW; do
  if [ $sw = DEFAULT ]; then E=""; else E="env $sw"; fi
  echo "--- F3 $m $pr $sw"
  $E bash -c "source $D/r2_lib.sh; run 16 tm --row F3 --model $m --struct $st --prec $pr --atoms $n --scope ase --tag '$sw' --out $O/F3-tm.jsonl --budget 40 --samples 15 --no-fid"
 done; done
done; echo F3 DONE
