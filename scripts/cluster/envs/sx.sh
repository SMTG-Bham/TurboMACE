#!/bin/bash
# Symmetrix-XL 0.1.1 (cuda12-sm80)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/envs/_activate.sh sxl/venv
export SYMMETRIX_JIT_CACHE=/tmp/$USER-sxjit-${SLURM_JOB_ID:-nojob}
# Symmetrix refuses a JIT cache under a group-writable, non-sticky ancestor (the project dir), so it lives in
# the job's node-local /tmp (sticky), never in $HOME; compiled once per job.
mkdir -p -m 700 "$SYMMETRIX_JIT_CACHE"
cd $HERE; exec "$@"
