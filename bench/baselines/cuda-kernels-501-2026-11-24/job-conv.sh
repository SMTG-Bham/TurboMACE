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
for r in 1 2; do
  for m in mp0m mp0bs mp0as; do for n in 10240 102400; do
    for cfg in "fp64 auto" "fp64 TM_CONV_SPLIT=0" "fp32 auto" "fp32 TM_RECV_CPT=1"; do
      set -- $cfg; e=$2; [ $e = auto ] && e=
      TAG="$m-$n-$1-${2}" env $e python $D/tcall.py $M/$m.tmace $n $1 7 2>&1 | grep TC_JSON
    done
  done; done
done
step done
