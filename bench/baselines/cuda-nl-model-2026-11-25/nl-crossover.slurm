#!/bin/bash
module purge; module load bluebear
# GPU vs host neighbour list in compute() across models of different cost (main 7870f036, built by split-dissect).
set -u
W=<worktree>
V=<venv>
S=<worktree>/bench/baselines/cuda-nl-model-2026-11-25/crossover.py
A=<models>
cd $W; source scripts/cluster/env.sh >/dev/null 2>&1; source $V/bin/activate
export TMPDIR=<tmp> TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=8
export TM_KERNEL_CACHE=$W/build/kernel-cache
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; git log -1 --format=%h; python -c 'import torch, turbomace; print("torch", torch.__version__, turbomace.__file__)'
SI=1x1x1,2x1x1,2x2x1,2x2x2,3x2x2,4x2x2,3x3x3
for prec in fp32 fp64; do
  python $S synthetic $prec 1,2,3,4
  python $S $A/mp0as.tmace $prec $SI
  python $S $A/mp0m.tmace $prec $SI
  python $S <models>/mace-omat-0-medium.model $prec $SI
  python $S <models>/mace-mpa-0-medium.model $prec $SI
done 2>&1 | grep -E "NL_JSON|Error|Traceback|error"
