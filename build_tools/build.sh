#!/usr/bin/env bash
# Run inside the development environment; CPU by default even when nvcc is on PATH.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${CONDA_PREFIX:?Activate the development Conda environment first}"
CUDA=${TURBOMACE_CUDA:-OFF}
NATIVE=${TURBOMACE_NATIVE:-OFF}
export TURBOMACE_CUDA=$CUDA TURBOMACE_NATIVE=$NATIVE
export CMAKE_PREFIX_PATH="$CONDA_PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
ARGS=(-Cbuild-dir="$ROOT/build/dev-${CUDA}-${NATIVE}" -Ccmake.define.BLA_VENDOR=OpenBLAS)
if [[ -n ${TURBOMACE_CUDA_ARCH:-} ]]; then
    ARGS+=(-Ccmake.define.CMAKE_CUDA_ARCHITECTURES="$TURBOMACE_CUDA_ARCH")
fi
python -m pip install --no-build-isolation --no-deps -e "$ROOT" "${ARGS[@]}"
python -c 'import turbomace._core as c; print("TurboMACE installed; CUDA:", c.has_cuda, "OpenMP threads:", c.num_threads())'
