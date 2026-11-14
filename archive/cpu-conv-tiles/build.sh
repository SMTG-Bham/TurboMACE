#!/bin/bash
# #316: build the stand-alone conv benchmark with the flags of the engine's v4 extension (build/cpu/build.ninja),
# fp64 and fp32, into $D/bin. Sourced by the job scripts after env.sh.
set -o pipefail
P=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
W=$P/wt/cpu-316-edge-tiles
D=$P/scratch/2026-11/cpu-wave1/cpu-316-edge-tiles
SRC=$W/archive/cpu-conv-tiles
CXX=/rds/bear-apps/2024a/EL8-ice/software/GCCcore/13.3.0/bin/g++
V4="-O3 -DNDEBUG -std=gnu++20 -fPIC -fvisibility=hidden -fno-stack-protector -Os -O3 -Wall -Wno-unknown-pragmas -march=x86-64-v4 -mprefer-vector-width=256 -ffunction-sections -fdata-sections -fopenmp"
V3="-O3 -DNDEBUG -std=gnu++20 -fPIC -fvisibility=hidden -fno-stack-protector -Os -O3 -Wall -Wno-unknown-pragmas -march=x86-64-v3 -mprefer-vector-width=256 -ffunction-sections -fdata-sections -fopenmp"
mkdir -p $D/bin
$CXX --version | head -1
t0=$(date +%s)
$CXX $V4 $SRC/conv_tiles_bench.cpp -o $D/bin/bench_v4_fp64 || exit 1
$CXX $V4 -DTM_CPU_F32 $SRC/conv_tiles_bench.cpp -o $D/bin/bench_v4_fp32 || exit 1
$CXX $V3 $SRC/conv_tiles_bench.cpp -o $D/bin/bench_v3_fp64 || exit 1
$CXX $V3 -DTM_CPU_F32 $SRC/conv_tiles_bench.cpp -o $D/bin/bench_v3_fp32 || exit 1
echo "built 4 binaries in $(( $(date +%s) - t0 )) s"
# kernels with vector moves to or from the stack (spilled registers): count, and the kernel's vector instructions
for b in bench_v4_fp64 bench_v4_fp32 bench_v3_fp64 bench_v3_fp32; do
  echo "## $b: tile kernels with stack vector moves (moves / vector instructions; none listed = none spill)"
  objdump -d --no-show-raw-insn -C $D/bin/$b | awk '
    /^[0-9a-f]+ <.*>:$/ { fn = $0; sub(/^[0-9a-f]+ </, "", fn); sub(/>:$/, "", fn) }
    /ymm|zmm/ { t[fn]++; if ($0 ~ /\(%rsp\)|\(%rbp\)/) c[fn]++ }
    END { for (f in t) if (f ~ /tile_instr|tile_send/ && c[f] > 0) printf "%5d %6d  %s\n", c[f], t[f], f }' | sort -k3 | cut -c1-110
done
