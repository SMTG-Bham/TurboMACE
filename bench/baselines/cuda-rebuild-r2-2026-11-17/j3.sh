#!/bin/bash
# #118 r2 A/B on one node: main (cuda-r2-base) against the branch with each new switch off in turn, whole-run wall time
# of the 256-structure relaxations and batched / small MD, alternated; then the rebuild windows (win.py) of both trees;
# then the adaptive skin (TM_SKIN_ADAPT) against "auto", alternated processes.
set -uo pipefail
D=<project>/scratch/2026-11/cuda-r2
F=$D/r118
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
J=$SLURM_JOB_ID
OUT=$F/j3-$J.jsonl
( . $D/bin/env.sh cuda-rebuild-118; cd $W; python -m py_compile python/turbomace/md/driver.py && echo PYCOMPILE_OK
  python -m pytest -q -p no:cacheprovider -W ignore --basetemp=$F/tmp-t2 tests/backends/cuda/test_cuda_rebuild_path.py tests/backends/cuda/test_cuda_neighbors.py tests/backends/cuda/test_cuda_owned_graph.py tests/backends/cuda/test_cuda_skin_auto.py tests/interfaces/test_skin_neighbors.py --tb=short -rs < /dev/null 2>&1 | tail -25 )
SPECS="relax:fp32:fire:exp relax:fp32:lbfgs:no relax:fp64:fire:exp relax:fp64:lbfgs:no md:fp32:cells64:nvt:600 md:fp32:cells64:npt:600 md:fp32:sto135:nvt:1000"
ab() {  # ab <tree> <label> [VAR=value ...]
  local tree=$1 lab=$2; shift 2
  ( . $D/bin/env.sh $tree; for kv in "$@"; do export "$kv"; done
    timeout 1500 python -W ignore $F/ab.py $lab 3 $SPECS < /dev/null 2>&1 | grep -E "^RESULT|rror|Traceback|File " | cut -c1-2000 \
      | tee -a $OUT.log | grep "^RESULT" | sed "s/^RESULT //" >> $OUT )
  echo "  $lab done $(date +%T)"
}
for round in 1 2; do
  echo "== round $round $(date +%T)"
  ab cuda-r2-base base
  ab cuda-rebuild-118 cand
  ab cuda-rebuild-118 cand-onecall0 TM_NL_ONECALL=0
  ab cuda-rebuild-118 cand-table0 TM_SKIN_TABLE=0
  ab cuda-rebuild-118 cand-check0 TM_GRAPH_CHECK=0
  ab cuda-rebuild-118 cand-graph1 TM_NL_GRAPH=1
  ab cuda-rebuild-118 cand-prefetch1 TM_MD_PREFETCH=1
  ab cuda-rebuild-118 cand-alloff TM_NL_ONECALL=0 TM_SKIN_TABLE=0 TM_GRAPH_CHECK=0
done
echo "== windows $(date +%T)"
W1=$F/j3win-$J.jsonl
for tree in cuda-r2-base cuda-rebuild-118; do
  for c in "fp32 fire exp" "fp32 lbfgs no" "fp64 fire exp" "fp64 lbfgs no"; do
    ( . $D/bin/env.sh $tree; timeout 900 python -W ignore $F/win.py relax $c < /dev/null 2>&1 | grep -E "^RESULT|rror|Traceback" \
      | cut -c1-6000 | tee -a $W1.log | grep "^RESULT" | sed "s/^RESULT {/{\"tree\": \"$tree\", /" >> $W1 )
  done
  ( . $D/bin/env.sh $tree; timeout 900 python -W ignore $F/win.py md fp32 cells64 nvt 600 < /dev/null 2>&1 | grep -E "^RESULT|rror|Traceback" \
      | cut -c1-6000 | tee -a $W1.log | grep "^RESULT" | sed "s/^RESULT {/{\"tree\": \"$tree\", /" >> $W1 )
done
echo "== adaptive skin $(date +%T)"
A=$F/j3adapt-$J.jsonl
for p in 1 2; do
  for ad in 0 1; do
    ( . $D/bin/env.sh cuda-rebuild-118; export TM_SKIN_ADAPT=$ad SKINS=auto REPS=2 EQ=2000
      timeout 1800 python -W ignore $F/skinrun.py cuda fp32 md:sto135:nvt:1000 md:si216:nvt:1000 md:sto320:nvt:1000 md:si512:nvt:600 \
        md:si1000:nvt:500 md:sto320:nvt:1500:300:1 md:si1000:nvt:800:300:1 md:hot216:nvt:1500:3000:1 md:water64:nvt:2000:300:0.5 \
        md:sicl150:nvt:1000 md:c60:nvt:1000:600:1 md:c60x8:nvt:1000:600:1 md:sto135:npt:1000 md:si512:npt:600 < /dev/null 2>&1 \
        | grep -E "^RESULT|rror|Traceback|File " | cut -c1-3000 | tee -a $A.log | grep "^RESULT" \
        | sed "s/^RESULT {/{\"adapt\": $ad, /" >> $A
      timeout 900 python -W ignore $F/skinrun.py cuda fp64 md:sto135:nvt:1000 md:si216:nvt:1000 < /dev/null 2>&1 \
        | grep -E "^RESULT|rror|Traceback|File " | cut -c1-3000 | tee -a $A.log | grep "^RESULT" \
        | sed "s/^RESULT {/{\"adapt\": $ad, /" >> $A )
    echo "  adapt $ad process $p done $(date +%T)"
  done
done
wc -l $OUT $W1 $A
grep -v "^RESULT" $OUT.log $W1.log $A.log | head -20
