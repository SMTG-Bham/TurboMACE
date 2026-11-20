#!/bin/bash
# #105 defaults, job F: the branch merged with main b70d95b9: build and tests (the touched files on the default path
# and with TM_JIT=0 TM_GRAPH=0, tests/md and tests/relax, the CUDA suite), then one 10.0M pair. --mem=240G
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
OUT=$F/f-$SLURM_JOB_ID; mkdir -p $OUT
echo "=== tests $(date +%T)"
( . $D/bin/env.sh $WTN; cd $W
  P="python -m pytest -q -p no:cacheprovider -W ignore"
  T="tests/backends/cuda/test_cuda_tiling.py tests/backends/cuda/test_cuda_memory.py tests/backends/cuda/test_cuda_rebuild_path.py"
  $P --basetemp=$F/tmp-f1 $T --tb=short < /dev/null 2>&1 | tail -12; echo "TOUCHED_RC=${PIPESTATUS[0]} $(date +%T)"
  TM_JIT=0 TM_GRAPH=0 $P --basetemp=$F/tmp-f2 $T --tb=short < /dev/null 2>&1 | tail -12; echo "GENERIC_RC=${PIPESTATUS[0]} $(date +%T)"
  $P --basetemp=$F/tmp-f3 tests/md tests/relax --tb=line -rf < /dev/null 2>&1 | tail -10; echo "MDRELAX_RC=${PIPESTATUS[0]} $(date +%T)"
  $P --basetemp=$F/tmp-f4 tests/ -m "cuda and not slow" --tb=line -rf < /dev/null 2>&1 | tail -12; echo "CUDA_RC=${PIPESTATUS[0]} $(date +%T)" )
echo "=== compute() 10.0M $(date +%T)"
ENVS="TAGX=-on" prof on-10M 10000000 fp32 2
ENVS="$OFF TAGX=-off" prof off-10M 10000000 fp32 2
echo "END $(date +%T)"
