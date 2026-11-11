#!/bin/bash
# opt_build.sh <worktree>: build a worktree (CPU+CUDA) on cores 0-15 of the GPU node; copies _core*.so into the package
# run: srun --jobid=60537418 --overlap -n 1 -c 32 bash .../tiling/build/opt_build.sh <WT>
WT=$(cd "$1" && pwd)
mkdir -p $WT/build
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling
source scripts/cluster/env.sh >/dev/null 2>&1
source .venv-cluster/bin/activate
B="taskset -c 0-15"
$B cmake -S $WT -B $WT/build/cuda -DCMAKE_BUILD_TYPE=Release -DTURBOMACE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DBLAS_LIBRARIES=$EBROOTOPENBLAS/lib/libopenblas.so -DPython_EXECUTABLE=$PWD/.venv-cluster/bin/python3 \
  -Dnanobind_DIR=$PWD/.venv-cluster/lib/python3.12/site-packages/nanobind/cmake >$WT/build/cmake.log 2>&1 || { tail -20 $WT/build/cmake.log; exit 1; }
$B cmake --build $WT/build/cuda -j 8 > $WT/build/build.log 2>&1; rc=$?
grep -E "error:|Error [0-9]" -A3 $WT/build/build.log | head -60
[ $rc -ne 0 ] && { echo "BUILD FAILED (log $WT/build/build.log)"; exit 1; }
echo "built, not installed"
echo "BUILD OK $(date +%H:%M)"
