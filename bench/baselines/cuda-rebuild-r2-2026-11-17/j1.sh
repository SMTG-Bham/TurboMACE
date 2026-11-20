#!/bin/bash
# #118 r2 avenue 1 (rebuild window, host and wall) and avenue 6 (search share at 500-5000 atoms), current main.
set -uo pipefail
D=<project>/scratch/2026-11/cuda-r2
F=$D/r118
. $D/bin/env.sh cuda-rebuild-118
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
OUT=$F/j1-$SLURM_JOB_ID.jsonl
py() { timeout 900 python -W ignore "$@" < /dev/null 2>&1 | grep -E "^RESULT|rror|Traceback|File " | cut -c1-6000 | tee -a $OUT.log | grep "^RESULT" | sed "s/^RESULT //" >> $OUT; }
for c in "fp32 fire exp" "fp32 lbfgs no" "fp64 fire exp" "fp64 lbfgs no"; do
  echo "== relax $c $(date +%T)"; py $F/win.py relax $c
done
echo "== md $(date +%T)"
py $F/win.py md fp32 cells64 nvt 600
py $F/win.py md fp32 cells64 npt 600
py $F/win.py md fp32 sto1080 nvt 600
py $F/win.py md fp32 sto2560 nvt 300
py $F/win.py md fp32 sto5000 nvt 200
py $F/win.py md fp32 si512 nvt 1000
SKIN=0.5 py $F/win.py md fp32 si512 nvt 1000
SKIN=0.5 py $F/win.py md fp32 sto320 nvt 1000
echo "lines $(wc -l < $OUT)"
grep -v "^RESULT" $OUT.log | head -20
