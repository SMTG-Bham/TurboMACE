#!/bin/bash
D=<project>/wt/c503
ENSS="crescale mc nvt" bash $D/j1.sh
export W=<worktree>
source <project>/wt/c499-env.sh
export PYTHONPATH=$W${PYTHONPATH:+:$PYTHONPATH}
O=$D/out-${SLURM_JOB_ID:-local}; mkdir -p $O
for n in 64 135 1080; do python $D/gbound.py $n | tee -a $O/gbound.jsonl; done
bash $D/j2.sh
