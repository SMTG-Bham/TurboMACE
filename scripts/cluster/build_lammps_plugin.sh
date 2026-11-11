#!/bin/bash
# Build the LAMMPS plugin (lammps/) against the BlueBEAR LAMMPS module: fetches that release's headers once
# (outside the repository), then writes build/lammps/turbomaceplugin.so. Needs the TurboMACE CUDA build
# (bash scripts/cluster/build.sh), whose libturbomace_lammps.so the plugin links.
#   bash scripts/cluster/build_lammps_plugin.sh [lammps tag] [header dir]
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TAG=${1:-stable_22Jul2025}
HDR=${2:-$ROOT/../lammps_src}
LIB=${TURBOMACE_LAMMPS_LIBRARY:-$ROOT/build/cuda/libturbomace_lammps.so}
[ -f "$LIB" ] || { echo "no $LIB: build TurboMACE with CUDA first (scripts/cluster/build.sh)" >&2; exit 1; }
bash "$ROOT/scripts/lammps/fetch_headers.sh" "$TAG" "$HDR"
source "$ROOT/scripts/cluster/env.sh" >/dev/null 2>&1
module unload CMake >/dev/null 2>&1
module load ${TM_LAMMPS_MODULE:-LAMMPS/22Jul2025-foss-2024a-kokkos} >/dev/null 2>&1
cmake -S "$ROOT/lammps" -B "$ROOT/build/lammps" -DLAMMPS_HEADER_DIR="$HDR/src" -DTURBOMACE_LAMMPS_LIBRARY="$LIB" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/build/lammps" -j 8
echo "plugin: $ROOT/build/lammps/turbomaceplugin.so"
