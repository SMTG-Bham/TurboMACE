#!/usr/bin/env bash
# Build the standalone Gaudi2 experiments (E0-E2) into build/gaudi.
# Run on a Gaudi node (needs /usr/include/habanalabs, libSynapse and tpc-clang).
set -euo pipefail
shopt -s nullglob
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC=$ROOT/bench/gaudi
OUT=${1:-$ROOT/build/gaudi}
SYN_INC=${SYN_INC:-/usr/include/habanalabs}
SYN_LIB=${SYN_LIB:-/usr/lib/habanalabs}
# System compilers even when the conda environment is on PATH: its linker cannot resolve the
# libraries libSynapse.so depends on. These tools link libSynapse only, not the conda toolchain.
CXX=${CXX_HOST:-/usr/bin/g++}
CC=${CC_HOST:-/usr/bin/gcc}
mkdir -p "$OUT"

for k in "$SRC"/tpc/*.c; do
    tpc-clang -march=gaudi2 -O2 -c "$k" -o "$OUT/$(basename "${k%.c}").o"
done

# Glue libraries: no C++ runtime, only libc (see e1_glue.cpp).
glue() {  # glue <name> <source> [extra flags]
    local name=$1 src=$2
    shift 2
    $CXX -O2 -std=c++17 -Wall -fPIC -fno-exceptions -fno-rtti -fvisibility=hidden -I"$SYN_INC" "$@" \
        -c "$src" -o "$OUT/$name.o"
    $CC -shared -Wl,--no-undefined -o "$OUT/lib$name.so" "$OUT/$name.o" -lpthread
}
glue tm_e1 "$SRC/e1_glue.cpp" -DAXPY_ELF_PATH="\"$OUT/e1_axpy.o\""
glue tm_bench "$ROOT/cpp/src/gaudi/glue.cpp"  # the backend's two libraries (also built by CMake, TURBOMACE_GAUDI)

# Runtime of the Gaudi backend prototype (python/turbomace/gaudi): a C API over libSynapse.
$CXX -O2 -std=c++20 -Wall -fPIC -shared -I"$SYN_INC" -I"$ROOT/cpp/src/gaudi" "$ROOT/cpp/src/gaudi/runtime.cpp" -L"$SYN_LIB" \
    -Wl,-rpath,"$SYN_LIB" -lSynapse -ldl -lpthread -o "$OUT/libtm_gaudi_rt.so"

for prog in e0_smoke e1_custom e2_bandwidth run_node; do
    $CXX -O2 -std=c++17 -Wall -I"$SYN_INC" -I"$ROOT/cpp/src/gaudi" "$SRC/$prog.cpp" -L"$SYN_LIB" -Wl,-rpath,"$SYN_LIB" -lSynapse -ldl \
        -o "$OUT/$prog"
done
echo "built into $OUT"
