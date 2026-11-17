#!/bin/bash
# CMAKE_CXX_COMPILER_LAUNCHER for the 512-bit experiment (#315): in compile commands of the x86-64-v4 module only,
# replace -mprefer-vector-width=256 by 512 (W512_PREFER=1) and add -DTM_SIMD_BYTES=64 (W512_SIMD=1) except in
# polar_gemm.cpp (it asserts 4 doubles per vector). Every other command runs unchanged.
v4=0; polar=0
for a in "$@"; do case "$a" in -march=x86-64-v4) v4=1;; *polar_gemm*) polar=1;; esac; done
[ $v4 = 1 ] || exec "$@"
args=()
for a in "$@"; do
  if [ "$a" = -mprefer-vector-width=256 ]; then
    [ "${W512_PREFER:-0}" = 1 ] && args+=(-mprefer-vector-width=512) || args+=("$a")
    [ "${W512_SIMD:-0}" = 1 ] && [ $polar = 0 ] && args+=(-DTM_SIMD_BYTES=64)
  else args+=("$a"); fi
done
exec "${args[@]}"
