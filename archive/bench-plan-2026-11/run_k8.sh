#!/bin/bash
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/plan
O=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/baselines/plan-2026-11
SL=$(bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/core_slice.sh 16 32)
source $D/env_tm.sh
export OMP_NUM_THREADS=16; unset OMP_PROC_BIND OMP_PLACES
declare -A dead
for n in 1000 10000 100000 1000000; do for cell in cubic triclinic; do for skin in 0.0 0.5; do
  if [ $n = 1000000 ] && ! { [ $cell = cubic ] && [ $skin = 0.0 ]; } && ! { [ $cell = triclinic ] && [ $skin = 0.5 ]; }; then continue; fi
  for p in tm vesin matscipy torch-sim ase; do
    k=$p$cell$skin; [ -n "${dead[$k]}" ] && continue
    echo "=== $(date +%T) K8 $p n=$n $cell skin=$skin"
    timeout 900 taskset -c $SL python $D/cpu_nl.py --pkg $p --atoms $n --cell $cell --skin $skin --out $O/K8-$p.jsonl 2>&1 | grep -E "affinity|^edges|rror" | cut -c1-200
    st=$(tail -1 $O/K8-$p.jsonl | python3 -c "import sys,json;r=json.loads(sys.stdin.read());print(r['status'],r['atoms'])")
    case $st in ok*) ;; *) dead[$k]=1; echo "STOP $k $st";; esac
  done
done; done; done; echo K8 DONE
