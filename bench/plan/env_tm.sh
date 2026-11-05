source /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/scripts/cluster/env.sh >/dev/null 2>&1
source /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/.venv-cluster/bin/activate
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES=
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c
export PYTHONPATH=$W:/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/python:$PYTHONPATH
