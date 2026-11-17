#!/bin/bash
# #118 r2 avenue 9: the skin of turbomace.md on the CPU (16 threads of an Ice Lake node), 0.5 / 0.75 / 1.0 A, two processes.
set -uo pipefail
D=<project>/scratch/2026-11/cuda-r2
F=$D/r118
. $D/bin/env.sh cuda-r2-base  # current main, so the worktree can change meanwhile
mkdir -p $F/cudastub
[ -e $F/cudastub/libcuda.so.1 ] || ln -sf $EBROOTCUDA/lib64/stubs/libcuda.so $F/cudastub/libcuda.so.1
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$F/cudastub" OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
hostname; grep -m1 "model name" /proc/cpuinfo
OUT=$F/j9-$SLURM_JOB_ID.jsonl
export SKINS=0.5,0.75,1.0 REPS=2
for p in 1 2; do
  echo "== process $p $(date +%T)"
  timeout 3000 python -W ignore $F/skinrun.py cpu fp64 md:si64:nvt:400 md:si216:nvt:250 md:sto1080:nvt:100 < /dev/null 2>&1 \
    | grep -E "^RESULT|^CASE_DONE|rror|Traceback|File " | tee -a $OUT.log | grep "^RESULT" | sed "s/^RESULT //" >> $OUT
  timeout 2400 python -W ignore $F/skinrun.py cpu fp32 md:si216:nvt:250 md:sto1080:nvt:100 < /dev/null 2>&1 \
    | grep -E "^RESULT|^CASE_DONE|rror|Traceback|File " | tee -a $OUT.log | grep "^RESULT" | sed "s/^RESULT //" >> $OUT
done
echo "lines $(wc -l < $OUT)"
