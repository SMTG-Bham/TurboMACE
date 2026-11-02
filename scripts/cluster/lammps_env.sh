#!/bin/bash
# Run a command with LAMMPS (BlueBEAR module) and TurboMACE importable by the plugin's embedded Python:
#   scripts/cluster/lammps_env.sh mpirun -np 4 lmp -in in.water
# The LAMMPS module conflicts with the CMake of env.sh, and its SciPy bundle with the venv's numpy, so the
# venv's site-packages come first.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$ROOT/scripts/cluster/env.sh" >/dev/null 2>&1
VENV=${TURBOMACE_VENV:-$ROOT/.venv-cluster}
VENV_SP=$(echo "$VENV"/lib/python3*/site-packages)
module unload CMake >/dev/null 2>&1
module load ${TM_LAMMPS_MODULE:-LAMMPS/22Jul2025-foss-2024a-kokkos} >/dev/null 2>&1 || { echo "LAMMPS module failed to load" >&2; exit 1; }
# the plugin adds TM_PYTHON_SITE with site.addsitedir, so the venv's .pth files (the editable install's
# import hook) are processed too; PYTHONPATH puts the venv's packages before the module's
export TM_PYTHON_SITE=$VENV_SP
export PYTHONPATH=$VENV_SP:$PYTHONPATH
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
exec "$@"
