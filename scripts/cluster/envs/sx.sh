#!/bin/bash
# Symmetrix-XL 0.1.1 (cuda12-sm80)
ROOT=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/env.sh >/dev/null 2>&1
source $HERE/scripts/cluster/envs/_caches.sh
source $ROOT/sxl/venv/bin/activate
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SYMMETRIX_JIT_CACHE=/tmp/$USER-sxjit-${SLURM_JOB_ID:-nojob} PYTHONPATH=$HERE:$PYTHONPATH
# Symmetrix refuses a JIT cache under a group-writable, non-sticky ancestor (the project dir), so it lives in
# the job's node-local /tmp (sticky), never in $HOME; compiled once per job.
mkdir -p -m 700 "$SYMMETRIX_JIT_CACHE"
cd $HERE; exec "$@"
