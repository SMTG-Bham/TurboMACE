#!/bin/bash
# stream A #499/#500 A/B of TM_H_CHUNKED (24.1M first call) and the offload tests with it (cuda-tiled-500 with room_held fix, TM_H_CHUNKED and the tile-growth share switches)
source <wt>/a500-env.sh
D=<dev>; O=$D/out; J=${SLURM_JOB_ID}
export W OMP_NUM_THREADS=8
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; git -C $W log --oneline -1; git -C $W status --short | head
step() { echo "[$(date +%T)] $*"; }
for r in 1 2; do for ch in "" 1; do
  step "24.1M first call r$r TM_H_CHUNKED=$ch"
  TM_H_CHUNKED=$ch TM_PROFILE=1 WARM=0 python $D/prof.py 24100000 fp32 1 > $O/hc3-$ch-r$r-$J.txt 2>&1
  grep -E "LG_JSON|compute stages|cuda host: graph 0|host offload: chunks" $O/hc3-$ch-r$r-$J.txt | sed 's/"mem".*//' | cut -c1-300
done; done
step "offload tests TM_H_CHUNKED=1 (forced offload, small)"
TM_H_CHUNKED=1 TM_H_CHUNK_KB=64 python -m pytest -q -p no:cacheprovider tests/backends/cuda/test_cuda_tiling.py -k "offload or counts_graph" 2>&1 | tail -2
step done
