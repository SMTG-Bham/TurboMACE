#!/bin/bash
# Build TurboMACE with the CUDA backend on a GPU cluster node (or login node with nvcc).
# Adjust the module lines to your cluster (e.g. Baskerville / BlueBEAR).
set -euo pipefail
module purge || true
module load CUDA/12.4.0 GCC/13.2.0 CMake/3.27.6 Python/3.11.5 2>/dev/null || true

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
VENV=${TURBOMACE_VENV:-$ROOT/.venv-cluster}
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cu124
pip install -q mace-torch torch-sim-atomistic vesin ase safetensors pytest nanobind scikit-build-core numpy

# CUDA architectures: 80 = A100, 90 = H100; override with TURBOMACE_CUDA_ARCH
ARCH=${TURBOMACE_CUDA_ARCH:-"80;90"}
TURBOMACE_CUDA=ON pip install -v --no-build-isolation -e "$ROOT" \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="$ARCH" -Cbuild-dir="$ROOT/build/cuda"
python -c "import turbomace._core as c; print('turbomace built, CUDA:', c.has_cuda)"
