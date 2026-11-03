#!/bin/bash
# Symmetrix-XL 0.1.1 (cuda12-sm80)
ROOT=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $ROOT/tiling/scripts/cluster/env.sh >/dev/null 2>&1
source $ROOT/sxl/venv/bin/activate
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SYMMETRIX_JIT_CACHE=$HOME/.cache/symmetrix-jit PYTHONPATH=$HERE:$PYTHONPATH
cd $HERE; exec "$@"
