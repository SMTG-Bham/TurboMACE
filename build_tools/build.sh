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
# CMake caches absolute compiler/BLAS/Python paths. Never reuse another prefix's
# cache, or a cache configured with different host compiler/flag selections.
BUILD_KEY=$(python - <<'PY'
import hashlib, json, os, pathlib, sys
prefix = str(pathlib.Path(os.environ["CONDA_PREFIX"]).resolve())
if prefix != str(pathlib.Path(sys.prefix).resolve()):
    sys.exit("Python must come from the activated Conda environment")
settings = {key: os.environ.get(key) for key in (
    "CC", "CXX", "CUDACXX", "CUDAHOSTCXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS",
    "LDFLAGS", "CMAKE_ARGS", "CMAKE_PREFIX_PATH", "TURBOMACE_CUDA_ARCH", "TURBOMACE_OPENMP")}
settings["prefix"] = prefix
print(hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12])
PY
)
ARGS=(-Cbuild-dir="$ROOT/build/dev-${CUDA}-${NATIVE}-${BUILD_KEY}" -Ccmake.define.BLA_VENDOR=OpenBLAS)
if [[ -n ${TURBOMACE_CUDA_ARCH:-} ]]; then
    ARGS+=(-Ccmake.define.CMAKE_CUDA_ARCHITECTURES="$TURBOMACE_CUDA_ARCH")
fi
python -m pip install --no-build-isolation --no-deps -e "$ROOT" "${ARGS[@]}"
python "$ROOT/build_tools/record_build.py" --build-dir "$ROOT/build/dev-${CUDA}-${NATIVE}-${BUILD_KEY}"
python -c 'import turbomace._core as c; print("TurboMACE installed; CUDA:", c.has_cuda, "OpenMP threads:", c.num_threads())'
