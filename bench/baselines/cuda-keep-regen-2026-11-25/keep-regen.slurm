#!/bin/bash
module purge; module load bluebear
# TM_KEEP_REGEN A/B (branch cuda-keep-regen on main 7870f036): the #499 L-BFGS case at 2.16M atoms and compute() controls.
set -u
W=<worktree>
V=<venv>
B=$W/bench/baselines
cd $W; source scripts/cluster/env.sh >/dev/null 2>&1; source $V/bin/activate
export TMPDIR=<tmp> TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=8 W
export TM_KERNEL_CACHE=$W/build/kernel-cache CMAKE_BUILD_PARALLEL_LEVEL=8
export PYTHONPATH=$W${PYTHONPATH:+:$PYTHONPATH}
export TM_OMAT_TMACE=<models>/mace-omat-0-medium.tmace
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | sed -n 2p; git log -1 --format=%h
TURBOMACE_CUDA=ON bash build_tools/build.sh --no-conda --build-dir $W/build/cuda --cuda-arch 80 --blas-libraries "$EBROOTOPENBLAS/lib/libopenblas.so" -- -q > $TMPDIR/keep-regen-build.log 2>&1 && echo build ok || { echo BUILD FAILED; tail $TMPDIR/keep-regen-build.log; exit 1; }
python -c 'import torch, turbomace; print("torch", torch.__version__, turbomace.__file__)'
R=$B/cuda-large-drivers-2026-11-24/run.py
P=<cuda-tiled-500 worktree>/bench/baselines/cuda-tiled-500-2026-11-24/prof.py
echo "=== choices (TM_DEBUG, 2 relax steps)"
for k in 0 1; do echo "-- TM_KEEP_REGEN=$k"; TM_KEEP_REGEN=$k TM_DEBUG=1 python $R relax fp32 2162688 lbfgs 2 2>&1 | grep -E "tile keep:|regen once:|choices:" | sort | uniq -c | head -8; done
for r in 1 2; do
  order="0 1"; [ $r = 2 ] && order="1 0"
  for k in $order; do LABEL=relax-k$k-r$r TM_KEEP_REGEN=$k python $R relax fp32 2162688 lbfgs 8 2>&1 | grep RUN_JSON; done
  for n in 2000000 4000000 10000000; do for k in $order; do TAG=c$n-k$k-r$r TM_KEEP_REGEN=$k python $P $n fp32 3 2>&1 | grep LG_JSON; done; done
  for k in $order; do TAG=c6500000-fp64-k$k-r$r TM_KEEP_REGEN=$k python $P 6500000 fp64 2 2>&1 | grep LG_JSON; done
done
