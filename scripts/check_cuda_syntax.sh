#!/bin/bash
# Semantic check of the CUDA backend with clang (host and sm_80 device side),
# for development machines without nvcc. Not a substitute for an nvcc build.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TM_SYNTAX_DIR=$(mktemp -d)
trap 'rm -rf "$TM_SYNTAX_DIR"' EXIT
cmake -DTM_CUDA_MATH_OUTPUT="$TM_SYNTAX_DIR/cuda_math_source.hpp" \
  -P "$ROOT/build_tools/embed_cuda_math.cmake"
for side in "--cuda-host-only" "--cuda-device-only --cuda-gpu-arch=sm_80"; do
  clang++ -x cuda $side -nocudainc -nocudalib -std=c++20 -fsyntax-only -D__CUDACC__ \
    -I"$ROOT/scripts/cuda_stub" -I"$ROOT/cpp/include" -I"$TM_SYNTAX_DIR" "$ROOT"/cpp/src/cuda/*.cu
done
echo "CUDA syntax OK"
