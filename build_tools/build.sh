#!/usr/bin/env bash
# Editable build of the native extension, followed by its build record (build_tools/record_build.py), which
# `bench.suite compare` requires. Run inside the development environment; CPU by default even when nvcc is on PATH.
#
#   bash build_tools/build.sh [options] [-- <extra pip arguments, e.g. -q or -v>]
#
#   --source DIR          tree to install (default: this checkout); its own record_build.py records the build
#   --build-dir DIR       CMake build directory (default: build/dev-<CUDA>-<NATIVE>-<key> of the source tree)
#   --python PY           interpreter for pip and the build record (default: python)
#   --cuda-arch ARCHS     CMAKE_CUDA_ARCHITECTURES (default: $TURBOMACE_CUDA_ARCH in the Conda mode)
#   --blas-libraries LIB  BLAS_LIBRARIES (an explicit BLAS library instead of the Conda OpenBLAS lookup)
#   --no-conda            build outside a Conda environment (a cluster venv with modules): needs --build-dir; no
#                         Conda prefix check, CMAKE_PREFIX_PATH or BLA_VENDOR; only the options above add CMake
#                         definitions; pip resolves dependencies unless --no-deps is given
#   --no-deps             pip --no-deps (always on in the Conda mode)
#
# TURBOMACE_CUDA (default OFF), TURBOMACE_NATIVE (default OFF) and CMAKE_BUILD_PARALLEL_LEVEL (default 4) are read
# from the environment, as are compilers (CC, CXX, ...).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SOURCE=$ROOT BUILD_DIR= PY=python CUDA_ARCH= BLAS= CONDA_MODE=1 NO_DEPS=
while [[ $# -gt 0 ]]; do
    case $1 in
        --source) SOURCE=$(cd "$2" && pwd); shift 2 ;;
        --build-dir) BUILD_DIR=$2; shift 2 ;;
        --python) PY=$2; shift 2 ;;
        --cuda-arch) CUDA_ARCH=$2; shift 2 ;;
        --blas-libraries) BLAS=$2; shift 2 ;;
        --no-conda) CONDA_MODE=; shift ;;
        --no-deps) NO_DEPS=1; shift ;;
        --) shift; break ;;
        *) echo "build.sh: unknown option $1" >&2; exit 2 ;;
    esac
done
CUDA=${TURBOMACE_CUDA:-OFF}
NATIVE=${TURBOMACE_NATIVE:-OFF}
export TURBOMACE_CUDA=$CUDA TURBOMACE_NATIVE=$NATIVE
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
ARGS=()
if [[ -n $CONDA_MODE ]]; then
    : "${CONDA_PREFIX:?Activate the development Conda environment first (or pass --no-conda)}"
    export CMAKE_PREFIX_PATH="$CONDA_PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
    CUDA_ARCH=${CUDA_ARCH:-${TURBOMACE_CUDA_ARCH:-}}
    [[ -z $CUDA_ARCH ]] || export TURBOMACE_CUDA_ARCH=$CUDA_ARCH  # part of the build key
    # CMake caches absolute compiler/BLAS/Python paths. Never reuse another prefix's
    # cache, or a cache configured with different host compiler/flag selections.
    BUILD_KEY=$("$PY" - <<'PY'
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
    BUILD_DIR=${BUILD_DIR:-$SOURCE/build/dev-${CUDA}-${NATIVE}-${BUILD_KEY}}
    ARGS+=(--no-deps -Cbuild-dir="$BUILD_DIR" -Ccmake.define.BLA_VENDOR=OpenBLAS)
else
    [[ -n $BUILD_DIR ]] || { echo "build.sh: --no-conda needs --build-dir" >&2; exit 2; }
    [[ -z $NO_DEPS ]] || ARGS+=(--no-deps)
    ARGS+=(-Cbuild-dir="$BUILD_DIR")
fi
if [[ -n $CUDA_ARCH ]]; then
    ARGS+=(-Ccmake.define.CMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")
fi
if [[ -n $BLAS ]]; then
    ARGS+=(-Ccmake.define.BLAS_LIBRARIES="$BLAS")
fi
"$PY" -m pip install "$@" --no-build-isolation -e "$SOURCE" "${ARGS[@]}"
"$PY" "$SOURCE/build_tools/record_build.py" --build-dir "$BUILD_DIR"
"$PY" -c 'import turbomace._core as c; print("TurboMACE installed; CUDA:", c.has_cuda, "OpenMP threads:", c.num_threads())'
