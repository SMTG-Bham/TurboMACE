#!/bin/bash
# stream A #500/#499 A/B (cuda-tiled-500 with room_held fix, TM_H_CHUNKED and the tile-growth share switches)
source <wt>/a500-env.sh
D=<dev>; O=$D/out; J=${SLURM_JOB_ID}
export W OMP_NUM_THREADS=8
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; git -C $W log --oneline -1; git -C $W status --short | head
step() { echo "[$(date +%T)] $*"; }
for r in 1 2; do for ch in "" 1; do
  step "24.1M first call r$r TM_H_CHUNKED=$ch"
  TM_H_CHUNKED=$ch TM_PROFILE=1 WARM=0 python $D/prof.py 24100000 fp32 1 > $O/hc-$ch-r$r-$J.txt 2>&1
  grep -E "LG_JSON|compute stages|cuda host: graph 0|host offload: chunks" $O/hc-$ch-r$r-$J.txt | sed 's/"mem".*//' | cut -c1-300
done; done
for cfg in "" "TM_TILE_GROW_SHARE=0.9 TM_TILE_REGROW_SHARE=0.9 TM_TILE_REGROW_REPEAT=1"; do
  step "25.44M regrow: $cfg"
  env $cfg TM_DEBUG=1 TM_ARENA_DUMP=1 WARM=0 python $D/prof.py 25300000 fp32 3 > $O/rg-${cfg:+on}-$J.txt 2>&1
  grep -E "LG_JSON|tiles: (near|regrown)" $O/rg-${cfg:+on}-$J.txt | sed 's/"mem".*//' | cut -c1-300
done
step done
