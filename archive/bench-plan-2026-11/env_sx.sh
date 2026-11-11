source /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/scripts/cluster/env.sh >/dev/null 2>&1
source /rds/projects/s/scanlodo-sse-workflows/TurboMACE/sxl/venv/bin/activate
export SYMMETRIX_BACKEND=cpu TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES= SYMMETRIX_JIT_CACHE=$HOME/.cache/symmetrix-jit
