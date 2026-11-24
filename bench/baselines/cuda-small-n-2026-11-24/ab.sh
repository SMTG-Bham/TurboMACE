#!/bin/bash
# ab.sh OUT ROUNDS PRECS CASES -- main build and branch build in alternating processes on one node (meas.py each);
# ENV_MAIN / ENV_BRANCH name the environment scripts; SIDES (default "main branch") may add "off" (the branch with
# every #502 switch off) and "sym32" / "sym64" (the branch with TM_SYMCON_BLOCK=32 / 64).
OUT=$1; ROUNDS=${2:-3}; PRECS=${3:-fp32}; CASES=${4:-90,64,135,320,1080}
WT=${WT:-<project>/wt}  # where the environment scripts live (each sources a build and its venv)
D=$(cd "$(dirname "$0")" && pwd)
mkdir -p $OUT
hostname; nvidia-smi --query-gpu=name --format=csv,noheader
OFF="TM_ZBL_TABLE=0 TM_ZBL_DV=0 TM_LIN_NARROW=0 TM_ZERO_FOLD=0 TM_TAIL_FOLD=0 TM_NL_EXTENT_MB=0 TM_NL_EDGES=0"
for r in $(seq 1 $ROUNDS); do
  for prec in ${PRECS//,/ }; do
    for side in ${SIDES:-main branch}; do
      case $side in
        main) envf=$WT/${ENV_MAIN:-d502-main-env.sh}; pre="";;
        branch) envf=$WT/${ENV_BRANCH:-d502-env.sh}; pre="";;
        off) envf=$WT/${ENV_BRANCH:-d502-env.sh}; pre="$OFF";;
        sym32|sym64) envf=$WT/${ENV_BRANCH:-d502-env.sh}; pre="TM_SYMCON_BLOCK=${side#sym}";;
      esac
      ( source $envf; cd $D; env $pre ONLY=${ONLY:-compute,ase,ase_getf} python meas.py $side-r$r $prec $CASES 2>&1 \
        | grep MEAS_JSON | sed "s/^MEAS_JSON //" >> $OUT/$side-$prec.jsonl )
      echo "round $r $prec $side done $(date +%T)"
    done
  done
done
