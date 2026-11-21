#!/bin/bash
# Build TurboMACE with the CUDA backend on a GPU cluster node (or login node with nvcc).
# Module names are for BlueBEAR (bear-apps 2024a); adjust for other clusters (e.g. Baskerville).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source "$ROOT/scripts/cluster/env.sh"
VENV=${TURBOMACE_VENV:-$ROOT/.venv-cluster}
python3 -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q mace-torch torch-sim-atomistic vesin ase safetensors pytest nanobind scikit-build-core numpy

# CUDA architectures: 80 = A100, 90 = H100; override with TURBOMACE_CUDA_ARCH
ARCH=${TURBOMACE_CUDA_ARCH:-"80;90"}
# build_tools/build.sh also records the build (build/provenance), which bench.suite compare requires
TURBOMACE_CUDA=ON bash "$ROOT/build_tools/build.sh" --no-conda --build-dir "$ROOT/build/cuda" --cuda-arch "$ARCH" \
  --blas-libraries "$EBROOTOPENBLAS/lib/libopenblas.so" -- -v
