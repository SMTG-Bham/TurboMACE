#!/bin/bash
# Shared preamble of the environment wrappers in this directory; sourced, not run:
#   source $HERE/scripts/cluster/envs/_activate.sh <venv> [isolated]
# Loads this checkout's module environment (scripts/cluster/env.sh), then the project caches and the OpenMP thread
# policy (_caches.sh, which also sets TM_PROJECT, the one project root, exported here), activates <venv> (a path
# under TM_PROJECT, or an absolute path) and puts this checkout first on PYTHONPATH. "isolated": PYTHONPATH is
# cleared before the venv is activated and is this checkout alone afterwards (keeps the module environment's torch
# off it). The wrapper then runs its command with `cd $HERE; exec "$@"`.
_tm_here=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $_tm_here/scripts/cluster/env.sh >/dev/null 2>&1
source $_tm_here/scripts/cluster/envs/_caches.sh
export TM_PROJECT
case $1 in /*) _tm_venv=$1 ;; *) _tm_venv=$TM_PROJECT/$1 ;; esac
if [ "${2:-}" = isolated ]; then
  unset PYTHONPATH
  source $_tm_venv/bin/activate
  export PYTHONPATH=$_tm_here
else
  source $_tm_venv/bin/activate
  export PYTHONPATH=$_tm_here:$PYTHONPATH
fi
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
unset _tm_here _tm_venv
