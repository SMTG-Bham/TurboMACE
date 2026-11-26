#!/bin/bash
module purge; module load bluebear
# fp64 receiver: the new per-conv rule (l>=1 inputs only) against the old rule (TM_RECV_NARROW_L0=1), branch cuda-split-l0.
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
O=<models>; P=<models>
[ -f $M/omat.tmace ] || python -c "import sys,torch; sys.path.insert(0,'$W'); from turbomace.export.mace_export import export_model; export_model(torch.load('$O/mace-omat-0-medium.model',map_location='cpu',weights_only=False)).save('$M/omat.tmace')"
[ -f $M/mpa.tmace ] || python -c "import torch; from turbomace.export.mace_export import export_model; export_model(torch.load('$P/mace-mpa-0-medium.model',map_location='cpu',weights_only=False)).save('$M/mpa.tmace')"
for r in 1 2; do
  for m in mp0as mp0bs mp0m omat mpa; do for n in 10240 102400; do
    V1=("new:" "old:TM_RECV_NARROW_L0=1"); [ $r = 2 ] && V1=("old:TM_RECV_NARROW_L0=1" "new:")
    for v in "${V1[@]}"; do name=${v%%:*}; e=${v#*:}
      TAG="$m-$n-fp64-$name-r$r" env $e python $T $M/$m.tmace $n fp64 7 2>&1 | grep TC_JSON
    done
  done; done
done
