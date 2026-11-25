#!/bin/bash
# #499 job 1: tests touched by the lean L-BFGS and the _advance retry, L-BFGS memory at 2.16M rows, relaxation A/B,
# and the 15.9M MD reservation reproduction.
set -uo pipefail
source <project>/wt/c499-env.sh
export PYTHONPATH=$W${PYTHONPATH:+:$PYTHONPATH}
O=<project>/wt/c499/out-${SLURM_JOB_ID:-local}; mkdir -p $O
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2; git -C $W log --oneline -1
R=<project>/wt/c499/run.py
run() { local label=$1; shift; echo "=== $label $* $(date +%T)"; env LABEL=$label "$@" < /dev/null > $O/$label.out 2> $O/$label.err; echo "rc=$? $(date +%T)"; grep -h "RUN_JSON\|^RUN " $O/$label.out | tee -a $O/runs.jsonl | cut -c1-1500; grep -E "rror|Traceback" $O/$label.err | tail -3; }
P="python -m pytest -q -p no:cacheprovider -W ignore"
echo "=== tests $(date +%T)"
[ "${TESTS:-1}" = 1 ] && $P tests/relax/test_relax.py -k "lbfgs or out_of_memory or graphed or counts_only" tests/relax/test_relax_graphed.py --tb=short 2>&1 | tail -15
for mode in ${MODES:-dbg md}; do case $mode in
mem)
  run mem-graph env TM_LBFGS_LEAN=0 python $R lbfgsmem 2162688 4
  run mem-lean python $R lbfgsmem 2162688 4 ;;
relax)
  run lbfgs2-graph env TM_LBFGS_LEAN=0 python $R relax fp32 2162688 lbfgs 8
  run lbfgs2-lean python $R relax fp32 2162688 lbfgs 8
  run lbfgs2-graph-exp env TM_LBFGS_LEAN=0 CELL=exp python $R relax fp32 2162688 lbfgs 8
  run lbfgs2-lean-exp env CELL=exp python $R relax fp32 2162688 lbfgs 8 ;;
md)
  run md16a-res0 python $R md fp32 15900000 16
  run md16a-res4 env TM_MD_RESERVE_STEPS=4 python $R md fp32 15900000 16 ;;
dbg)
  run dbg-graph env TM_LBFGS_LEAN=0 TM_DEBUG=1 python $R relax fp32 2162688 lbfgs 3
  run dbg-lean env TM_DEBUG=1 python $R relax fp32 2162688 lbfgs 3
  grep -h "room\|tile\|keep\|regen\|materiali\|plan" $O/dbg-graph.err | sort | uniq -c | sort -rn | head -40
  echo ---- lean
  grep -h "room\|tile\|keep\|regen\|materiali\|plan" $O/dbg-lean.err | sort | uniq -c | sort -rn | head -40 ;;
esac; done
echo "END $(date +%T)"
