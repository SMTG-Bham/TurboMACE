#!/bin/bash
# Run a command with LAMMPS (BlueBEAR module) and the CUDA libraries the plugin's libturbomace_lammps.so needs:
#   scripts/cluster/lammps_env.sh mpirun -np 4 lmp -in in.water
# The LAMMPS module conflicts with the CMake of env.sh. No Python is needed at run time.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$ROOT/scripts/cluster/env.sh" >/dev/null 2>&1
module unload CMake >/dev/null 2>&1
module load ${TM_LAMMPS_MODULE:-LAMMPS/22Jul2025-foss-2024a-kokkos} >/dev/null 2>&1 || { echo "LAMMPS module failed to load" >&2; exit 1; }
exec "$@"
