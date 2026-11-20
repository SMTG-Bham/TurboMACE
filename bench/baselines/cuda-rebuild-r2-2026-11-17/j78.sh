#!/bin/bash
# #118 r2 avenues 7 and 8 on current main: the skin map (0.5-1.5 A, 135-2560 atoms) and the systems round 1 did not
# measure (liquid water, clusters and molecules, fp64, NPT, long relaxations), "auto" against 0.5. Two processes each.
set -uo pipefail
D=<project>/scratch/2026-11/cuda-r2
F=$D/r118
. $D/bin/env.sh cuda-r2-base  # current main (the pristine baseline), so the worktree can change meanwhile
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
OUT=$F/j78-$SLURM_JOB_ID.jsonl
run() { timeout 2400 python -W ignore $F/skinrun.py "$@" < /dev/null 2>&1 | grep -E "^RESULT|^EQ|^CASE_DONE|rror|Traceback|File " \
  | cut -c1-3000 | tee -a $OUT.log | grep "^RESULT" | sed "s/^RESULT //" >> $OUT; }
for p in 1 2; do
  echo "== map process $p $(date +%T)"
  SKINS=0.5,0.75,1.0,1.25,1.5 REPS=2 run cuda fp32 md:sto135:nvt:1000 md:si216:nvt:1000 md:sto320:nvt:1000 md:si512:nvt:600 \
    md:si1000:nvt:500 md:sto1080:nvt:400 md:cells64:nvt:600:600:1 md:sto2560:nvt:200 md:sto320:nvt:1500:300:1 \
    md:si1000:nvt:800:300:1 md:hot216:nvt:1500:3000:1
  echo "== systems process $p $(date +%T)"
  EQ=2000 SKINS=0.5,auto REPS=2 run cuda fp32 md:water64:nvt:2000:300:0.5 md:water216:nvt:1000:300:0.5 md:sicl150:nvt:1000 \
    md:c60:nvt:1000:600:1 md:c60x8:nvt:1000:600:1 md:sto135:npt:1000 md:sto320:npt:1000 md:si512:npt:600 \
    rlx:sto320:fire:2000:0.005:0.3 rlx:si512:lbfgs:2000:0.005:0.3 rlx:si216:fire:2000:0.002:0.4 rlx:cells64:fire:1000:0.01:0.1
  SKINS=0.5,auto REPS=2 run cuda fp64 md:sto135:nvt:1000 md:si216:nvt:1000 md:sto320:nvt:1000 rlx:sto320:fire:2000:0.005:0.3
done
echo "lines $(wc -l < $OUT)"
grep -v "^RESULT\|^CASE_DONE\|^EQ" $OUT.log | head -20
