#!/bin/bash
# stream A #500 capacity-1: tile growth shares 0.9 vs 0.5 near the capacity limit (three calls each: fit / OOM / time)
source <wt>/a500-env.sh
D=<dev>; O=$D/out; J=${SLURM_JOB_ID}
export W OMP_NUM_THREADS=8
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; git -C $W log --oneline -1; git -C $W status --short | head
step() { echo "[$(date +%T)] $*"; }
ON="TM_TILE_GROW_SHARE=0.9 TM_TILE_REGROW_SHARE=0.9"
for spec in "25740000 fp32" "25000000 fp32" "13000000 fp64" "26000000 fp32"; do
  set -- $spec
  for cfg in "" "$ON"; do
    step "$1 $2 ${cfg:-default}"
    env $cfg TM_DEBUG=1 WARM=0 timeout 1500 python $D/prof.py $1 $2 2 > $O/cap-$1-$2-${cfg:+on}-$J.txt 2>&1; echo "rc $?"
    grep -E "LG_JSON|tiles: (near|regrown)|out of memory|Error" $O/cap-$1-$2-${cfg:+on}-$J.txt | sed 's/"mem".*//' | cut -c1-300 | head -6
  done
done
step done
