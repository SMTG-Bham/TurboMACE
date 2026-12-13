#!/bin/bash
# Semantic check of the dispersion CUDA sources with clang (host and sm_80 device side), for
# development machines without nvcc, modelled on scripts/check_cuda_syntax.sh. Not a substitute for
# an nvcc build: the runtime API comes from declaration-only stubs (tools/cuda_stub).
#
# Usage: check_cuda_syntax.sh [file.cu ...]   (paths relative to cpp/dispersion; default: all
# covered sources). Not covered: the files that need CUB, cooperative groups or the full set of
# cudaError_t enumerators, which the stub does not declare (SKIP below).
set -euo pipefail
DISP=$(cd "$(dirname "$0")/.." && pwd)
cd "$DISP"
SKIP=" src/cuda/cub_primitives.cu src/cuda/cuda_check.cu src/cuda/k_atm.cu src/cuda/k_eeq.cu \
src/cuda/k_eeq_solver.cu src/cuda/k_eeq_tiles.cu "
if [[ $# -gt 0 ]]; then
  FILES=("$@")
else
  FILES=()
  for f in src/cuda/*.cu bridge.cu; do
    [[ $SKIP == *" $f "* ]] || FILES+=("$f")
  done
fi
for side in "--cuda-host-only" "--cuda-device-only --cuda-gpu-arch=sm_80"; do
  # shellcheck disable=SC2086
  clang++ -x cuda $side -nocudainc -nocudalib -std=c++17 -fsyntax-only -D__CUDACC__ \
    -I"$DISP/tools/cuda_stub" -include cuda_runtime.h -I"$DISP/include" -I"$DISP/../include" \
    -I"$DISP/src" "${FILES[@]}"
done
echo "dispersion CUDA syntax OK (${#FILES[@]} files)"
