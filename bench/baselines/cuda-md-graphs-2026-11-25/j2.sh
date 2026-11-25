#!/bin/bash
# #503 job 2: relaxation: refill profile, refill-cost sweep (FIRE and L-BFGS), capture on the first call (TM_GRAPH_FIRST)
set -uo pipefail
export W=<worktree>
source <project>/wt/c499-env.sh
export PYTHONPATH=$W${PYTHONPATH:+:$PYTHONPATH}
D=<project>/wt/c503
O=$D/out-${SLURM_JOB_ID:-local}; mkdir -p $O
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; git -C $W log --oneline -1
for part in ${PARTS:-prof first sweep mem}; do case $part in
prof)
  for opt in fire lbfgs; do for g in 0 1; do
    echo "=== prof $opt first=$g $(date +%T)"
    TM_GRAPH_FIRST=$g python $D/refillprof.py $opt fp32 500 2> $O/prof-$opt-$g.err | tee -a $O/prof.jsonl | cut -c1-1500
  done; done ;;
first)  # separate processes (the engine reads TM_GRAPH_FIRST once), alternated, 3 rounds
  for r in 1 2 3; do for opt in fire lbfgs; do for g in 0 1; do
    TM_GRAPH_FIRST=$g python $D/relax256.py $opt fp32 256 500 1 "first$g:" 2>> $O/first.err | tee -a $O/first.jsonl | cut -c1-300
  done; done; done ;;
sweep)
  for opt in fire lbfgs; do
    python $D/relax256.py $opt fp32 256 500 3 "c4:TM_REFILL_COST=4,4;c8:TM_REFILL_COST=8,4;c12:TM_REFILL_COST=12,4;c16:TM_REFILL_COST=16,8;c2:TM_REFILL_COST=2,2" 2>> $O/sweep.err | tee -a $O/sweep.jsonl | cut -c1-300
  done ;;
mem)  # _BYTES_PER_ATOM re-check: engine memory per atom (forces + virial) of SrTiO3 batches of 1k-20k atoms
  python -m bench.memory_breakdown $TM_OMAT_TMACE --sizes 6 10 16 --precision fp32 fp64 --output $O/mem.json 2>&1 | tail -25 ;;
esac; done
echo "END $(date +%T)"
