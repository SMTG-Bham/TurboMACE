#!/bin/bash
# #118 r2 decisive A/B of what is left on the branch (skin reference from the search table, graph check read with the
# build's last copies) against main, and each switch off; 3 rounds alternated. Then the new tests.
set -uo pipefail
D=<project>/scratch/2026-11/cuda-r2
F=$D/r118
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
BUILD_TAIL=5 bash $D/bin/build.sh cuda-rebuild-118 || exit 1
J=$SLURM_JOB_ID
OUT=$F/j4-$J.jsonl
SPECS="relax:fp32:fire:exp relax:fp32:lbfgs:no relax:fp64:fire:exp relax:fp64:lbfgs:no md:fp32:cells64:nvt:600 md:fp32:cells64:npt:600 md:fp32:sto135:nvt:1000"
ab() {
  local tree=$1 lab=$2; shift 2
  ( . $D/bin/env.sh $tree; for kv in "$@"; do export "$kv"; done
    timeout 1500 python -W ignore $F/ab.py $lab 3 $SPECS < /dev/null 2>&1 | grep -E "^RESULT|rror|Traceback|File " | cut -c1-2000 \
      | tee -a $OUT.log | grep "^RESULT" | sed "s/^RESULT //" >> $OUT )
  echo "  $lab done $(date +%T)"
}
for round in 1 2 3; do
  echo "== round $round $(date +%T)"
  ab cuda-r2-base base
  ab cuda-rebuild-118 cand
  ab cuda-rebuild-118 cand-table0 TM_SKIN_TABLE=0
  ab cuda-rebuild-118 cand-check0 TM_GRAPH_CHECK=0
done
( . $D/bin/env.sh cuda-rebuild-118; cd $W
  python -m pytest -q -p no:cacheprovider -W ignore --basetemp=$F/tmp-t4 tests/backends/cuda/test_cuda_rebuild_path.py \
    tests/backends/cuda/test_cuda_neighbors.py tests/backends/cuda/test_cuda_owned_graph.py --tb=short -rs < /dev/null 2>&1 | tail -15 )
