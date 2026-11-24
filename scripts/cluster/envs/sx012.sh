#!/bin/bash
# Symmetrix-XL 0.1.2 (scratch/2026-11/compete/install_sx012.sbatch), layered on the BEAR torch like sx.sh.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/envs/_activate.sh venvs/sx012
export SYMMETRIX_JIT_CACHE=/tmp/$USER-sxjit012-${SLURM_JOB_ID:-nojob}
# Symmetrix refuses a JIT cache under a group-writable, non-sticky ancestor (the project dir), so it lives in
# the job's node-local /tmp (sticky), never in $HOME; compiled once per job.
mkdir -p -m 700 "$SYMMETRIX_JIT_CACHE"
cd $HERE; exec "$@"
