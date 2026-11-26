#!/bin/bash
# stream A, dev session part 1 (main e96bb84b + the #500 test): test, room probe, 10M profile, first-call A/B,
# 25.3M kernel profile, near-limit tile choices, offload copy blocks
source <wt>/a500-env.sh
D=<dev>; O=$D/out; J=${SLURM_JOB_ID}
export W OMP_NUM_THREADS=16
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; git -C $W log --oneline -1
step() { echo "[$(date +%T)] $*"; }
[ -f $D/omat.tmace ] || python $D/export_omat.py <project>/TurboMACE/build/models/mace-omat-0-medium.model $D/omat.tmace
step test; python -m pytest -q -p no:cacheprovider tests/backends/cuda/test_cuda_tiling.py -k many_system 2>&1 | tail -3
step room; TM_DEBUG=1 TM_ROOM_DUMP=1 python $D/roomprobe.py 1000000 fp64 3 > $O/room-1M-fp64-$J.txt 2>&1
grep -E "CALL|diff|^room|tiles:|not held" $O/room-1M-fp64-$J.txt | head -60
TM_DEBUG=1 TM_ROOM_DUMP=1 python $D/roomprobe.py 10000000 fp32 3 > $O/room-10M-fp32-$J.txt 2>&1
grep -E "CALL|diff|^room.tiles|tiles:|not held" $O/room-10M-fp32-$J.txt | head -40
step tp10; TM_PROFILE=1 WARM=0 python $D/prof.py 10000000 fp32 5 > $O/tp10-$J.txt 2>&1
grep -E "LG_JSON|compute stages|cuda host" $O/tp10-$J.txt | cut -c1-500
step kp10; KPROF=1 WARM=1 RAW=$O TAGX=-kp python $D/prof.py 10000000 fp32 2 > $O/kp10-$J.txt 2>&1
grep -E "^KP (10|gaps|streams)|LG_JSON" $O/kp10-$J.txt | cut -c1-500
for r in 1 2 3; do for cg in "" 1; do
  step "first call r$r TM_COUNTS_GRAPH=$cg"
  TM_COUNTS_GRAPH=$cg TM_PROFILE=1 WARM=0 TAGX=-cg$cg python $D/prof.py 10000000 fp32 2 > $O/fc10-cg$cg-r$r-$J.txt 2>&1
  grep -E "LG_JSON|compute stages|cuda host" $O/fc10-cg$cg-r$r-$J.txt | cut -c1-300
done; done
step kp25; KPROF=1 WARM=0 RAW=$O TAGX=-kp python $D/prof.py 25300000 fp32 1 > $O/kp25-$J.txt 2>&1
grep -E "^KP (25|gaps|streams|idle)|LG_JSON" $O/kp25-$J.txt | cut -c1-400 | head -40
for n in 24100000 25000000; do
  step "near limit $n"; TM_DEBUG=1 TM_PROFILE=1 WARM=0 python $D/prof.py $n fp32 2 > $O/lim-$n-$J.txt 2>&1
  grep -E "LG_JSON|tiles:|compute stages" $O/lim-$n-$J.txt | cut -c1-400
done
for b in 4 16 48; do
  step "copy blocks $b"; TM_H_COPY_BLOCKS=$b WARM=0 python $D/prof.py 25300000 fp32 1 > $O/cb$b-$J.txt 2>&1
  grep -E "LG_JSON" $O/cb$b-$J.txt | cut -c1-300
done
step done
