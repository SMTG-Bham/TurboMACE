#!/bin/bash
# Fetch the LAMMPS src headers of one release tag (no build) for compiling the TurboMACE plugin:
#   scripts/lammps/fetch_headers.sh stable_22Jul2025 <dest>
# then: cmake -S lammps -B build/lammps -DLAMMPS_HEADER_DIR=<dest>/src
# The tag must match the LAMMPS the plugin is loaded into (lmp -h prints the version).
set -euo pipefail
tag=${1:?usage: fetch_headers.sh <lammps tag> <dest>}
dest=${2:?usage: fetch_headers.sh <lammps tag> <dest>}
if [ -f "$dest/src/lammpsplugin.h" ]; then echo "already there: $dest/src"; exit 0; fi
git clone -q --depth 1 --branch "$tag" --filter=blob:none --sparse https://github.com/lammps/lammps.git "$dest"
cd "$dest"
git sparse-checkout set --no-cone '/src/*.h' '/src/fmt/' '/src/nlohmann/'
echo "LAMMPS $tag headers in $dest/src"
