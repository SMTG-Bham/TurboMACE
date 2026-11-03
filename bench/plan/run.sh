#!/bin/bash
# run.sh <tm|cueq|sx> <command...>: run on the reserved node, GPU 1, cores c[7:14] of the 32 allocated cores.
# Start the step with `srun -c 32` so the affinity mask is the whole allocation (-c 8 would give the step 8 slurm-chosen cores).
# mace-torch packages (mt, mt-cueq) always use the cuEquivariance venv (mace-torch 0.3.17, same for both).
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; W=$R/bench-plan-b
kind=$1; shift
case " $* " in *" --package mt "*|*" --package mt-cueq "*) kind=cueq;; esac
source $R/tiling/scripts/cluster/env.sh >/dev/null 2>&1
case $kind in
  tm) source $R/tiling/.venv-cluster/bin/activate;;
  cueq) source $R/venv-cueq/bin/activate;;
  sx) source $R/sxl/venv/bin/activate; export SYMMETRIX_JIT_CACHE=$HOME/.cache/symmetrix-jit;;
esac
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=$W:$PYTHONPATH
export TM_WT=$W
cd $W
CORES=$(python3 -c "import os;c=sorted(os.sched_getaffinity(0));print(','.join(map(str,c[7:14])))")
exec taskset -c $CORES "$@"
