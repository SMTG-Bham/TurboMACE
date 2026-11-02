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
CXX=${CXX_HOST:-g++}   # system g++: these tools link libSynapse only, not the conda toolchain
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
    gcc -shared -Wl,--no-undefined -o "$OUT/lib$name.so" "$OUT/$name.o" -lpthread
}
glue tm_e1 "$SRC/e1_glue.cpp" -DAXPY_ELF_PATH="\"$OUT/e1_axpy.o\""
glue tm_bench "$SRC/tm_bench_glue.cpp"

for prog in e0_smoke e1_custom e2_bandwidth run_node; do
    $CXX -O2 -std=c++17 -Wall -I"$SYN_INC" "$SRC/$prog.cpp" -L"$SYN_LIB" -Wl,-rpath,"$SYN_LIB" -lSynapse -ldl \
        -o "$OUT/$prog"
done
echo "built into $OUT"
