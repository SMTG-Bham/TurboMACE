#!/bin/bash
# P1-CPU: single-call speed vs size, 16 threads. sizes ascending; each (pkg,prec) chain stops at its first non-ok.
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/plan
O=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/baselines/plan-2026-11
mkdir -p $O; cd $D
declare -A dead
CFG="mt:fp64 tm:fp64 sx-cap:fp64 sx-thr:fp64 mt:fp32 tm:fp32 sx-cap:fp32 sx-thr:fp32"
for n in ${SIZES:-5 40 135 200 320 1000 2000 4000 10000}; do
  for c in $CFG; do
    p=${c%:*}; pr=${c#*:}
    [ -n "${dead[$c]}" ] && continue
    out=$O/P1-$p.jsonl
    echo "=== $(date +%T) P1 $p $pr $n"
    bash $D/case.sh 16 $p --row P1 --model omat0 --prec $pr --atoms $n --scope ase --out $out --budget ${BUDGET:-40} 2>&1 | grep -v -E "^(bear|GCC|ICU|Open|node)" | grep -E "affinity|setup|first|median|rc=|Error|error" | cut -c1-300
    last=$(tail -1 $out | python3 -c "import sys,json;r=json.loads(sys.stdin.read());print(r['status'],r['atoms'],r['package'],r['precision'])")
    case "$last" in ok*) ;; *) dead[$c]=1; echo "CHAIN STOP $c: $last";; esac
  done
done
echo P1 DONE
