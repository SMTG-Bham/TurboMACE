#!/bin/bash
# #503 final timings (module PyTorch): step graphs with a moving cell / component state / Monte-Carlo chunks, off vs on,
# 135 and 1080 atoms; capture on the first call after a rebuild in relaxation (separate processes alternated)
D=<project>/wt/c503
export W=<worktree>
source <project>/wt/c499-env.sh > /dev/null
export PYTHONPATH=$W${PYTHONPATH:+:$PYTHONPATH}
python -c "import torch; print('torch', torch.__version__)"; hostname; git -C $W log --oneline -1; git -C $W diff --stat | tail -1
O=$D/out-${SLURM_JOB_ID:-local}; mkdir -p $O
OFF="off:TM_MD_GRAPH_NPT=0+TM_MD_GRAPH_STATE=0+TM_MD_MC_CHUNKS=0;on:"
for n in 135 1080; do for ens in nvt crescale mc piston nhc nhc_crescale; do
  python $D/mdsmall.py $ens $n 2000 3 "$OFF" 2>> $O/md.err | tee -a $O/md.jsonl | cut -c1-200
done; done
for r in 1 2 3; do for ma in 1024 0; do for opt in fire lbfgs; do for g in 0 1; do
  env MAXATOMS=$([ $ma = 0 ] || echo $ma) TM_GRAPH_FIRST=$g python $D/relax256.py $opt fp32 256 500 1 "first$g-$ma:" 2>> $O/first.err | tee -a $O/first.jsonl | cut -c1-200
done; done; done; done
for g in 0 1; do MAXATOMS=1024 TM_GRAPH_FIRST=$g python $D/refillprof.py lbfgs fp32 500 2>> $O/prof.err | tee -a $O/prof.jsonl | cut -c1-200; done
