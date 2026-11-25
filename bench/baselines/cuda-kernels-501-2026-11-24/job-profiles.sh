#!/bin/bash
# stream A, #501 measurements (cuda-kernels-501 build: main's kernels): kernel profiles for the bounds, conv switches on
# MP-0 models
W=<worktree>
source <wt>/a500-env.sh
D=<dev>; O=$D/out501; M=$D/models; J=${SLURM_JOB_ID}
mkdir -p $O; export W OMP_NUM_THREADS=8 RAW=$O
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; git -C $W log --oneline -1
step() { echo "[$(date +%T)] $*"; }
TMM=<project>/TurboMACE/build/models
[ -f $M/mp0m.tmace ] || python $D/export_any.py $TMM/mace-mp-0-medium.model $M/mp0m.tmace
[ -f $M/mp0bs.tmace ] || python $D/export_any.py $M/mace_agnesi_small.model $M/mp0bs.tmace
[ -f $M/mp0as.tmace ] || python $D/export_any.py $M/2023-12-10-mace-128-L0_energy_epoch-249.model $M/mp0as.tmace
[ -f $M/mh1.tmace ] || python $D/export_any.py ~/.cache/mace/macemh1model $M/mh1.tmace
[ -f $D/omat.tmace ] || python $D/export_omat.py $TMM/mace-omat-0-medium.model $D/omat.tmace
for spec in "102400 fp32" "102400 fp64" "1000000 fp32" "1000000 fp64"; do
  set -- $spec; step "kprof omat $1 $2"
  TAG=omat-$1-$2 KPROF=1 python $D/tcall.py $D/omat.tmace $1 $2 5 2>&1 | grep -E "TC_JSON|^KP" | head -45
done
step "TM_PROFILE omat 1M fp64 (gh sub lists)"; TM_PROFILE=1 WARM=1 python $D/tcall.py $D/omat.tmace 1000000 fp64 1 > $O/tp-1M-fp64-$J.txt 2>&1
grep -iE "gh|sub|cuda host|compute stages" $O/tp-1M-fp64-$J.txt | head -20
step done
