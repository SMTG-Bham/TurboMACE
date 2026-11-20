#!/bin/bash
# #105 defaults, job A: fetch the pushed branch into wt/t105-ab, build, tests, then compute() between 16M atoms and
# the capacity limit with the new defaults and with both switches off. Run with --mem=240G --cpus-per-task=16.
set -uo pipefail
. <project>/scratch/2026-11/cuda-r2/dflt/common.sh
WANT=${1:?expected commit}
GH=<home>/.local/bin/gh
rm -f $F/BUILD_OK $F/BUILD_FAILED
cd <project>/wt/$WTN || exit 1
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "DIRTY_WORKTREE"; git status --short | head; touch $F/BUILD_FAILED; exit 1; fi
GIT_TERMINAL_PROMPT=0 git -c credential.helper= -c credential.helper="!$GH auth git-credential" fetch -q origin cuda-tiled-default-105 || { echo FETCH_FAILED; touch $F/BUILD_FAILED; exit 1; }
git checkout -q -B cuda-tiled-default-105 FETCH_HEAD
HEAD=$(git rev-parse HEAD); echo "head $HEAD"
[ "$HEAD" = "$WANT" ] || { echo "WRONG_COMMIT"; touch $F/BUILD_FAILED; exit 1; }
cd <project>
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; free -g | head -2
BUILD_TAIL=15 bash $D/bin/build.sh $WTN || { echo BUILD_FAILED; touch $F/BUILD_FAILED; exit 1; }
echo $HEAD > $F/BUILD_OK
OUT=$F/a-$SLURM_JOB_ID; mkdir -p $OUT
echo "=== tests $(date +%T)"
( . $D/bin/env.sh $WTN; cd $W
  P="python -m pytest -q -p no:cacheprovider -W ignore"
  T="tests/backends/cuda/test_cuda_tiling.py tests/backends/cuda/test_cuda_memory.py tests/backends/cuda/test_cuda_rebuild_path.py"
  $P --basetemp=$F/tmp-a1 $T --tb=short < /dev/null 2>&1 | tail -12; echo "TOUCHED_RC=${PIPESTATUS[0]} $(date +%T)"
  TM_JIT=0 TM_GRAPH=0 $P --basetemp=$F/tmp-a2 $T --tb=short < /dev/null 2>&1 | tail -12; echo "GENERIC_RC=${PIPESTATUS[0]} $(date +%T)"
  $P --basetemp=$F/tmp-a3 tests/md tests/relax --tb=line -rf < /dev/null 2>&1 | tail -8; echo "MDRELAX_RC=${PIPESTATUS[0]} $(date +%T)"
  $P --basetemp=$F/tmp-a4 tests/ -m "cuda and not slow" --tb=line -rf < /dev/null 2>&1 | tail -12; echo "CUDA_RC=${PIPESTATUS[0]} $(date +%T)" )
echo "=== compute() sizes $(date +%T)"
for N in 16000000 20000000 22000000; do
  ENVS="WARM=1 TAGX=-on" prof on-$N $N fp32 2
  ENVS="WARM=1 $OFF TAGX=-off" prof off-$N $N fp32 2
done
ENVS="WARM=0 TAGX=-on" prof on-25.74M 25740000 fp32 2
ENVS="WARM=0 $OFF TAGX=-off" prof off-25.74M 25740000 fp32 2
for N in 9000000 11000000; do
  ENVS="WARM=1 TAGX=-on" prof on-$N-fp64 $N fp64 2
  ENVS="WARM=1 $OFF TAGX=-off" prof off-$N-fp64 $N fp64 2
done
echo "END $(date +%T)"
