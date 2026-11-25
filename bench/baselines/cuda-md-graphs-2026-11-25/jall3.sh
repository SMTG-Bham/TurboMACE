#!/bin/bash
# #503 job 3: tests after the fixes; refill profile with the engine call split; capture on the first call with
# batches under TM_GRAPH_MAX (1024 atoms)
D=<project>/wt/c503
export W=<worktree>
source <project>/wt/c499-env.sh > /dev/null
python -c "import torch; print('torch', torch.__version__)"; hostname
export PYTHONPATH=$W${PYTHONPATH:+:$PYTHONPATH}
O=$D/out-${SLURM_JOB_ID:-local}; mkdir -p $O
python -m pytest -q -p no:cacheprovider -W ignore tests/md -m cuda --tb=short > $O/tests.txt 2>&1; tail -1 $O/tests.txt; grep "^FAILED" $O/tests.txt
for opt in fire lbfgs; do for g in 0 1; do
  TM_GRAPH_FIRST=$g python $D/refillprof.py $opt fp32 500 2>> $O/prof.err | tee -a $O/prof.jsonl | cut -c1-200
  MAXATOMS=1024 TM_GRAPH_FIRST=$g python $D/refillprof.py $opt fp32 500 2>> $O/prof.err | tee -a $O/prof.jsonl | cut -c1-200
done; done
for r in 1 2 3; do for opt in fire lbfgs; do for g in 0 1; do
  MAXATOMS=1024 TM_GRAPH_FIRST=$g python $D/relax256.py $opt fp32 256 500 1 "first$g:" 2>> $O/first.err | tee -a $O/first.jsonl | cut -c1-260
done; done; done
