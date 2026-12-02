#!/bin/bash
# Symmetrix-XL 0.2.0 from PyPI (symmetrix-xl + symmetrix-xl-cuda12-sm80 wheels, venvs/sx020; #369), layered on the
# BEAR torch like sx012.sh. The CUDA sm80 backend is selected explicitly: without SYMMETRIX_BACKEND the frontend
# falls back to its CPU backend when it does not match a visible device. Override with SYMMETRIX_BACKEND=cpu on a
# CPU node (model export).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/envs/_activate.sh venvs/sx020
export SYMMETRIX_BACKEND=${SYMMETRIX_BACKEND:-cuda12-sm80}
# The JIT cache must not sit under a group-writable ancestor (the project dir) and needs renameat2, so it lives in
# the job's node-local /tmp (sticky), never in $HOME; compiled once per job.
export SYMMETRIX_JIT_CACHE=${SYMMETRIX_JIT_CACHE:-/tmp/$USER-sxjit020-${SLURM_JOB_ID:-nojob}}
mkdir -p -m 700 "$SYMMETRIX_JIT_CACHE"
cd $HERE; exec "$@"
