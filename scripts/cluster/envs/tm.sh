#!/bin/bash
# python environment of tm and mt (this checkout's modules and .venv-cluster); usage: tm.sh <cmd...>
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/env.sh >/dev/null 2>&1
source $HERE/scripts/cluster/envs/_caches.sh
source $HERE/.venv-cluster/bin/activate
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$HERE:$PYTHONPATH
cd $HERE; exec "$@"
