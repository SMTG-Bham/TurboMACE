# r2_env.sh <tm|sx>: environment for the run-2 CPU benchmarks (worktree bench-run2-cpu, main build in build/cpupy)
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
WT=$R/bench-run2-cpu
case $1 in
 sx) source $R/tiling/scripts/cluster/env.sh >/dev/null 2>&1
     source $R/sxl/venv/bin/activate
     export SYMMETRIX_BACKEND=cpu TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES=
     export SYMMETRIX_JIT_CACHE=${SYMMETRIX_JIT_CACHE:-$HOME/.cache/symmetrix-jit};;
 *)  source $R/tiling/scripts/cluster/env.sh >/dev/null 2>&1
     source $R/tiling/.venv-cluster/bin/activate
     export PYTHONPATH=$WT/build/wtsite:$WT/build/cpupy:$WT/tests:$PYTHONPATH
     export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES=;;
esac
