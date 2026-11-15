#!/bin/bash
#SBATCH --account=<account>
#SBATCH --qos=bbdefault
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=<project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/%x-%j.out
# Venv and CPU build of wt/m318-<tag> with this node type's own BEAR tree (Sapphire / Emerald Rapids).
#   sbatch --partition=sapphire-shared --job-name=setup-m318-spr setup_node.sbatch spr   (no --export: see env_node.sh)
set -eo pipefail
TAG=${1:?tag}
P=<project>
R=$P/scratch/2026-11/cpu-wave1/cpu-318-claims/r2
W=$P/wt/m318-$TAG
DEPS=$P/wt/.venv-deps-2026-11/lib/python3.12/site-packages
source $R/env_node.sh > $R/setup-env-$TAG.log 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp; mkdir -p $TMPDIR
echo "host $(hostname) job $SLURM_JOB_ID $(date) load $(cut -d' ' -f1-3 /proc/loadavg)"
lscpu | grep "Model name"
echo "python $(which python3)  OpenBLAS $EBROOTOPENBLAS"
case "$EBROOTOPENBLAS" in *EL8-ice*) echo "ERROR: Ice Lake tree loaded on $TAG"; exit 1;; esac
git -C $W log --oneline -1; echo "status: $(git -C $W status --porcelain | wc -l) changes"
V=$W/.venv-cluster
[ -d $V ] || python3 -m venv --system-site-packages $V
echo "$DEPS" > $V/lib/python3.12/site-packages/tm_deps.pth
cd $W
TURBOMACE_CUDA=OFF CMAKE_BUILD_PARALLEL_LEVEL=16 $V/bin/pip install -q --no-deps --no-build-isolation -e . \
  -Ccmake.define.BLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so" -Cbuild-dir=$W/build/cpu 2>&1 | tail -5
$V/bin/python build_tools/record_build.py --build-dir $W/build/cpu > /dev/null
$V/bin/python -c "
import turbomace, numpy, ase, torch
from turbomace import _isa
print('turbomace', turbomace.__file__); print('isa', _isa.name, _isa.cpu.__file__)
print('numpy', numpy.__version__, 'ase', ase.__version__, 'torch', torch.__version__)"
echo "status after: $(git -C $W status --porcelain | wc -l) changes"
echo "m318-$TAG ready"
