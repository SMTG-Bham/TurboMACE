#!/bin/bash
# Semantic check of the CUDA backend with clang (host and sm_80 device side),
# for development machines without nvcc. Not a substitute for an nvcc build.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
for side in "--cuda-host-only" "--cuda-device-only --cuda-gpu-arch=sm_80"; do
  clang++ -x cuda $side -nocudainc -nocudalib -std=c++20 -fsyntax-only -D__CUDACC__ \
    -I"$ROOT/scripts/cuda_stub" -I"$ROOT/cpp/include" "$ROOT"/cpp/src/cuda/*.cu
done
echo "CUDA syntax OK"
