#!/bin/bash
# #105 defaults, job E: the fallback of compute() to stored edges when the counts-only graph after a host-offload call
# runs out of device memory. Build, the memory and tiling tests, then 25.89M atoms fp32 (the second call failed in jobs
# 62004341 and 62019956 without the fallback) and 25.74M (ran). --mem=240G --cpus-per-task=16.
set -uo pipefail
. <project>/scratch/2026-11/cuda-r2/dflt/common.sh
WANT=${1:?expected commit}
GH=<home>/.local/bin/gh
rm -f $F/BUILD_OK $F/BUILD_FAILED
cd <project>/wt/$WTN || exit 1
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "DIRTY_WORKTREE"; git status --short | head; exit 1; fi
GIT_TERMINAL_PROMPT=0 git -c credential.helper= -c credential.helper="!$GH auth git-credential" fetch -q origin cuda-tiled-default-105 || { echo FETCH_FAILED; exit 1; }
git checkout -q -B cuda-tiled-default-105 FETCH_HEAD
HEAD=$(git rev-parse HEAD); echo "head $HEAD"
[ "$HEAD" = "$WANT" ] || { echo "WRONG_COMMIT"; exit 1; }
cd <project>
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; free -g | head -2
BUILD_TAIL=15 bash $D/bin/build.sh $WTN || { echo BUILD_FAILED; exit 1; }
echo $HEAD > $F/BUILD_OK
OUT=$F/e-$SLURM_JOB_ID; mkdir -p $OUT
echo "=== tests $(date +%T)"
( . $D/bin/env.sh $WTN; cd $W
  P="python -m pytest -q -p no:cacheprovider -W ignore"
  T="tests/backends/cuda/test_cuda_tiling.py tests/backends/cuda/test_cuda_memory.py tests/backends/cuda/test_cuda_rebuild_path.py"
  $P --basetemp=$F/tmp-e1 $T --tb=short < /dev/null 2>&1 | tail -12; echo "TOUCHED_RC=${PIPESTATUS[0]} $(date +%T)" )
echo "=== capacity limit $(date +%T)"
ENVS="WARM=0 TAGX=-on" prof on-25.89M 25740000 fp32 3
ENVS="WARM=0 TM_DEBUG=1 TAGX=-on-debug" prof on-debug-25.89M 25740000 fp32 2
grep -nE "^compute: |^regen: want|out of memory|^choices" $OUT/$n-on-debug-25.89M.err | cut -c1-260
ENVS="WARM=0 TAGX=-on" prof on-25.74M 25600000 fp32 2
ENVS="WARM=0 TAGX=-on" prof on-25.44M 25300000 fp32 2
echo "END $(date +%T)"
