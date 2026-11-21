#!/bin/bash
# mace-torch + cuEquivariance 0.6.1 (this checkout's module env first, then venv-cueq on top)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/envs/_activate.sh venv-cueq
cd $HERE; exec "$@"
