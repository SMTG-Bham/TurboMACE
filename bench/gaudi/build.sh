#!/usr/bin/env bash
# Build the Gaudi backend's two libraries (libtm_bench.so, libtm_gaudi_rt.so) into build/gaudi.
# Run on a Gaudi node (needs /usr/include/habanalabs and libSynapse).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=${1:-$ROOT/build/gaudi}
SYN_INC=${SYN_INC:-/usr/include/habanalabs}
SYN_LIB=${SYN_LIB:-/usr/lib/habanalabs}
# System compilers even when the conda environment is on PATH: its linker cannot resolve the
# libraries libSynapse.so depends on. They link libSynapse only, not the conda toolchain.
CXX=${CXX_HOST:-/usr/bin/g++}
CC=${CC_HOST:-/usr/bin/gcc}
mkdir -p "$OUT"

# CMake builds the same two libraries with TURBOMACE_GAUDI.
# Glue library: no C++ runtime, only libc.
$CXX -O2 -std=c++17 -Wall -fPIC -fno-exceptions -fno-rtti -fvisibility=hidden -I"$SYN_INC" \
    -c "$ROOT/cpp/src/gaudi/glue.cpp" -o "$OUT/tm_bench.o"
$CC -shared -Wl,--no-undefined -o "$OUT/libtm_bench.so" "$OUT/tm_bench.o" -lpthread

# Runtime of the Gaudi backend prototype (python/turbomace/gaudi): a C API over libSynapse.
runtime=("$ROOT/cpp/src/gaudi/runtime.cpp")
if [[ "${TURBOMACE_GAUDI_HCCL:-OFF}" == ON ]]; then
    runtime+=("$ROOT/cpp/src/gaudi/hccl.cpp")
fi
$CXX -O2 -std=c++20 -Wall -fPIC -shared -I"$SYN_INC" -I"$ROOT/cpp/src/gaudi" "${runtime[@]}" -L"$SYN_LIB" \
    -Wl,-rpath,"$SYN_LIB" -lSynapse -ldl -lpthread -o "$OUT/libtm_gaudi_rt.so"

echo "built into $OUT"
