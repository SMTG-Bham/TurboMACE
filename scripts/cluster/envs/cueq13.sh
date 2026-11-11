#!/bin/bash
# mace-torch 0.3.17 + cuEquivariance 0.13 + OpenEquivariance 0.8 + torch-sim, installed from pip with pip's own
# torch (as a user would; scratch/2026-11/compete/install_cueq13.sbatch). The BEAR torch is kept off PYTHONPATH.
ROOT=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/env.sh >/dev/null 2>&1
source $HERE/scripts/cluster/envs/_caches.sh
unset PYTHONPATH
source $ROOT/venvs/cueq13/bin/activate
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$HERE
cd $HERE; exec "$@"
