#!/usr/bin/env bash
# Build one copy of the native runtime probe per gfx target. Never runs a kernel.
set -euo pipefail
if (( $# < 3 )); then
    echo 'usage: bash build_tools/hip_image_probes.sh OUTPUT GFX1 GFX2 [GFX...]' >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
out=$1
shift
rocm=${ROCM_PATH:-/opt/rocm}
tools="$rocm/llvm/bin"
mkdir -p "$out"
for target in "$@"; do
    if [[ ! "$target" =~ ^gfx[0-9][0-9a-f]+$ ]]; then
        echo "expected a concrete gfx target, got $target" >&2
        exit 2
    fi
    file="$out/probe-$target"
    # One translation unit per executable. Keep its device symbol names independent of the output directory.
    # The probes travel with the wheel. Resolve the site HIP runtime at execution, never via a builder path.
    "$tools/clang++" -std=c++17 -O2 -fno-rtlib-add-rpath "-cuid=tm_probe_$target" \
        --rocm-path="$rocm" --hip-path="$rocm" \
        --hip-device-lib-path="$rocm/amdgcn/bitcode" --offload-arch="$target" \
        -I"$root/cpp/include" -I"$root/cpp/src/hip" "-DTM_HIP_TARGETS=\"$target\"" \
        "$root/tests/native/hip_image_probe.hip" -o "$file"
    dynamic=$("$tools/llvm-readelf" -d "$file")
    if [[ "$dynamic" == *"(RPATH)"* || "$dynamic" == *"(RUNPATH)"* ]]; then
        echo "unexpected runtime search path in $file" >&2
        exit 1
    fi
    "$tools/llvm-objcopy" --dump-section ".hip_fatbin=$file.fatbin" "$file" /dev/null
    "$tools/clang-offload-bundler" --type=o --list --input="$file.fatbin" > "$file.targets"
    images=$(grep '^hip' "$file.targets")
    if [[ "$images" != "hipv4-amdgcn-amd-amdhsa--$target" ]]; then
        echo "expected exactly one $target image, got $images" >&2
        exit 1
    fi
done
