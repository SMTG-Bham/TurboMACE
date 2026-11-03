#!/bin/bash
# run.sh <tm|cueq|sx> <command...>: run on the reserved node (via srun), GPU 1, cores 7:14 (agent B slice)
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; W=$R/bench-plan-b
kind=$1; shift
source $R/tiling/scripts/cluster/env.sh >/dev/null 2>&1
case $kind in
  tm) source $R/tiling/.venv-cluster/bin/activate;;
  cueq) source $R/tiling/.venv-cluster/bin/activate; source $R/venv-cueq/bin/activate;;
  sx) source $R/sxl/venv/bin/activate; export SYMMETRIX_JIT_CACHE=$HOME/.cache/symmetrix-jit;;
esac
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=$W:$PYTHONPATH
export TM_WT=$W
cd $W
exec taskset -c $(bash $R/tiling/build/core_slice.sh 7 14) "$@"
