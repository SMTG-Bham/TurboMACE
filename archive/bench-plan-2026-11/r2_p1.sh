#!/bin/bash
# P1 CPU, 16 threads on cores CORE0.. : ladder; each (config) chain stops at its first non-ok. CFG env overrides.
source $(dirname $0)/r2_lib.sh
declare -A dead
CFG=${CFG:-"tm:fp64:ase tm:fp32:ase tm:fp64:graph tm:fp32:graph sx-cap:fp64:ase sx-thr:fp64:ase sx-cap:fp32:ase sx-thr:fp32:ase"}
for n in ${SIZES:-5 40 135 200 320 1000 2000 4000 10000}; do
  for c in $CFG; do
    [ -n "${dead[$c]}" ] && continue
    IFS=: read p pr sc <<< "$c"
    run 16 $p --row P1 --model omat0 --prec $pr --atoms $n --scope $sc --out $O/P1-$p.jsonl --budget ${BUDGET:-40} --tag run2
    last=$(tail -1 $O/P1-$p.jsonl | python3 -c "import sys,json;r=json.loads(sys.stdin.read());print(r['status'])")
    [ "$last" != ok ] && { dead[$c]=1; echo "CHAIN STOP $c at $n: $last"; }
  done
done
echo P1 DONE
