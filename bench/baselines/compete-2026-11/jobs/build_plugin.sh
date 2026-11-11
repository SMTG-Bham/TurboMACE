#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=cm-plugin
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/dev/compete-matrix/%x-%j.out
# TurboMACE KOKKOS LAMMPS plugin of this worktree against the LAMMPS build of the Symmetrix install (same as L1 of 6 Nov)
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
T=$R/wt/compete-matrix
S=$R/sxl
cd $T
source scripts/cluster/env.sh >/dev/null 2>&1
source scripts/cluster/envs/_caches.sh
export TMPDIR=$R/cache/tmp
cmake -S lammps -B build/lammps-kk -DLAMMPS_HEADER_DIR=$S/lammps/src -DTURBOMACE_LAMMPS_LIBRARY=$T/build/cuda/libturbomace_lammps.so \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=$S/lammps/lib/kokkos/bin/nvcc_wrapper -DTURBOMACE_KOKKOS=ON \
  -DLAMMPS_BUILD_DIR=$S/build/a6d5945e4acf363b -DKokkos_ARCH=sm_80 2>&1 | grep -iE "error|warn" | head
cmake --build build/lammps-kk -j 16 2>&1 | grep -E "error|Built target" | head -40
ls -la build/lammps-kk/turbomaceplugin.so
echo end
