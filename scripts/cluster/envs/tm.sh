#!/bin/bash
# python environment of tm and mt (this checkout's modules and .venv-cluster); usage: tm.sh <cmd...>
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/envs/_activate.sh $HERE/.venv-cluster
cd $HERE; exec "$@"
