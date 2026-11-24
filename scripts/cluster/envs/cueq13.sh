#!/bin/bash
# mace-torch 0.3.17 + cuEquivariance 0.13 + OpenEquivariance 0.8 + torch-sim, installed from pip with pip's own
# torch (as a user would; scratch/2026-11/compete/install_cueq13.sbatch). The BEAR torch is kept off PYTHONPATH.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/envs/_activate.sh venvs/cueq13 isolated
cd $HERE; exec "$@"
