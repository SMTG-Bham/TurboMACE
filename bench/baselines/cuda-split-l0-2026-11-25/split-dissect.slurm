#!/bin/bash
module purge; module load bluebear
# fp64 conv split rule on L=0 small models: which part (sender split, one-channel receiver) costs time? main 7870f036.
set -u
W=<worktree>
V=<venv>
M=<models>
cd $W; source scripts/cluster/env.sh >/dev/null 2>&1; source $V/bin/activate
export TMPDIR=<tmp> TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=8 W
export TM_KERNEL_CACHE=$W/build/kernel-cache CMAKE_BUILD_PARALLEL_LEVEL=8
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; git log -1 --format=%h
TURBOMACE_CUDA=ON bash build_tools/build.sh --no-conda --build-dir $W/build/cuda --cuda-arch 80 --blas-libraries "$EBROOTOPENBLAS/lib/libopenblas.so" -- -q > $TMPDIR/split-build.log 2>&1 && echo build ok || { echo BUILD FAILED; tail $TMPDIR/split-build.log; exit 1; }
python -c 'import torch; print("torch", torch.__version__)'
T=bench/baselines/cuda-split-l0-2026-11-25/tcall.py
for r in 1 2; do
  for m in mp0bs mp0as mp0m; do for n in 10240 102400; do
    V1=("auto:" "off:TM_CONV_SPLIT=0" "recv2:TM_RECV_CPT=2" "nosend:TM_CONV_SPLIT_MIN=1000000000000")
    [ $r = 2 ] && V1=("nosend:TM_CONV_SPLIT_MIN=1000000000000" "recv2:TM_RECV_CPT=2" "off:TM_CONV_SPLIT=0" "auto:")
    for v in "${V1[@]}"; do name=${v%%:*}; e=${v#*:}
      TAG="$m-$n-fp64-$name-r$r" env $e python $T $M/$m.tmace $n fp64 7 2>&1 | grep TC_JSON
    done
  done; done
done
