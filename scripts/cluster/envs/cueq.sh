#!/bin/bash
# mace-torch + cuEquivariance 0.6.1 (this checkout's module env first, then venv-cueq on top)
ROOT=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/env.sh >/dev/null 2>&1
source $HERE/scripts/cluster/envs/_caches.sh
source $ROOT/venv-cueq/bin/activate
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$HERE:$PYTHONPATH
cd $HERE; exec "$@"
