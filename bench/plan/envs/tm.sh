#!/bin/bash
# python environment of tm and mt (tiling venv, turbomace of the tiling worktree, read-only); usage: tm.sh <cmd...>
ROOT=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
export BENCH_ROOT=$HERE
exec bash $ROOT/tiling/build/wt_run.sh $ROOT/tiling bash -c 'export PYTHONPATH=$BENCH_ROOT:$PYTHONPATH; cd $BENCH_ROOT; exec "$@"' x "$@"
