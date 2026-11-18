#!/bin/bash
# #105 defaults, job C: the branch again after the test changes and the 2^31-edge rule: build, the drivers'
# counts-only tests, the int64-edge tests (slow ones included), tests/md and tests/relax, then relaxations with the new
# defaults and with both switches off. Run with --mem=240G --cpus-per-task=16.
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
OUT=$F/c-$SLURM_JOB_ID; mkdir -p $OUT
echo "=== tests $(date +%T)"
( . $D/bin/env.sh $WTN; cd $W
  P="python -m pytest -q -p no:cacheprovider -W ignore"
  T="tests/backends/cuda/test_cuda_tiling.py tests/backends/cuda/test_cuda_memory.py tests/backends/cuda/test_cuda_rebuild_path.py"
  $P --basetemp=$F/tmp-c1 $T --tb=short < /dev/null 2>&1 | tail -12; echo "TOUCHED_RC=${PIPESTATUS[0]} $(date +%T)"
  $P --basetemp=$F/tmp-c2 tests/backends/cuda/test_cuda_int64_edges.py --tb=short -rfs --durations=5 < /dev/null 2>&1 | tail -25; echo "INT64_RC=${PIPESTATUS[0]} $(date +%T)"
  TM_REGEN_ONCE=0 TM_TILE_DEV_KEEP=0 $P --basetemp=$F/tmp-c3 tests/backends/cuda/test_cuda_int64_edges.py --tb=short -rfs --durations=5 < /dev/null 2>&1 | tail -25; echo "INT64_OFF_RC=${PIPESTATUS[0]} $(date +%T)"
  $P --basetemp=$F/tmp-c4 tests/md tests/relax --tb=short -rf --durations=8 < /dev/null 2>&1 | tail -40; echo "MDRELAX_RC=${PIPESTATUS[0]} $(date +%T)" )
echo "=== relaxations $(date +%T)"
ENVS="" cap lbfgs2-on relax fp32 2160000 lbfgs 8
ENVS="$OFF" cap lbfgs2-off relax fp32 2160000 lbfgs 8
ENVS="" cap fire8-on relax fp32 8000000 fire 8
ENVS="$OFF" cap fire8-off relax fp32 8000000 fire 8
ENVS="" cap lbfgs8-on relax fp32 8000000 lbfgs 8
ENVS="$OFF" cap lbfgs8-off relax fp32 8000000 lbfgs 8
ENVS="" cap fire16-on relax fp32 16000000 fire 6
ENVS="$OFF" cap fire16-off relax fp32 16000000 fire 6
ENVS="" cap lbfgs5-fp64-on relax fp64 5000000 lbfgs 6
ENVS="$OFF" cap lbfgs5-fp64-off relax fp64 5000000 lbfgs 6
echo "=== compute() and MD between 10M atoms and the host offload $(date +%T)"
for N in 12000000 13000000 14000000; do
  ENVS="WARM=1 TAGX=-on" prof on-$N $N fp32 3
  ENVS="WARM=1 $OFF TAGX=-off" prof off-$N $N fp32 3
done
ENVS="WARM=1 TAGX=-on" prof on-7.5M-fp64 7500000 fp64 3
ENVS="WARM=1 $OFF TAGX=-off" prof off-7.5M-fp64 7500000 fp64 3
ENVS="" cap md13-on md fp32 13000000 6
ENVS="$OFF" cap md13-off md fp32 13000000 6
echo "END $(date +%T)"
