#!/bin/bash
# cibuildwheel's repair step for the Linux wheels (pyproject.toml, [tool.cibuildwheel.linux]):
#   build_tools/wheel_repair_linux.sh <wheel> <dest_dir> <project>
# The wheel was built with CUDA 13 (_core_cuda13). This adds _core_cuda12, the same module built with the CUDA 12
# toolkit, so the wheel runs on the GPU beside either a CUDA 12 or a CUDA 13 PyTorch (turbomace/_core_loader.py
# picks the one whose libraries load), then runs auditwheel. The NVIDIA libraries and the driver are not bundled:
# they come from PyTorch's packages (or a toolkit on the library path) and the host.
set -euo pipefail
wheel=$1
dest=$2
project=$3
cuda12=${TM_WHEEL_CUDA12_ROOT:-/usr/local/cuda-12.8}
work=$(mktemp -d)
build12=${TM_WHEEL_CUDA12_BUILD:-$project/build/cibw-linux-cuda12}  # kept across CPythons: CUDA objects are reused

if [ -x "$cuda12/bin/nvcc" ]; then
  python -m pip install -q nanobind wheel cmake
  env -u CUDACXX -u CUDAToolkit_ROOT -u CMAKE_ARGS cmake -S "$project" -B "$build12" -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)" \
    -DPython_INCLUDE_DIR="$(python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')" \
    -DPython_SOABI="$(python -c 'import sysconfig; print(sysconfig.get_config_var("SOABI"))')" \
    -DCMAKE_CUDA_COMPILER="$cuda12/bin/nvcc" -DCUDAToolkit_ROOT="$cuda12" -DTURBOMACE_CUDA=ON \
    -DTURBOMACE_CUDA_MODULE=ON -DTURBOMACE_CUDA_MODULE_NAME=_core_cuda12 \
    "-DCMAKE_CUDA_ARCHITECTURES=${TM_WHEEL_CUDA_ARCHITECTURES:-80-real;86-real;89-real;90}" > "$work/configure.log" ||
    { cat "$work/configure.log"; exit 1; }
  cmake --build "$build12" --target _core_cuda12 -j "$(nproc)"
  python -m wheel unpack -d "$work/unpacked" "$wheel"
  pkg=$(echo "$work"/unpacked/*/turbomace)
  cp "$build12/_core_cuda12$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')" "$pkg/"
  mkdir -p "$work/packed"
  python -m wheel pack -d "$work/packed" "$work"/unpacked/*
  wheel=$(echo "$work"/packed/*.whl)
else
  echo "wheel_repair_linux.sh: no CUDA 12 toolkit at $cuda12; the wheel keeps its CUDA 13 module only" >&2
fi

excludes=()
for lib in libcuda.so.1 libcudart.so.12 libcublas.so.12 libcublasLt.so.12 libcufft.so.11 libnvrtc.so.12 \
           libcudart.so.13 libcublas.so.13 libcublasLt.so.13 libcufft.so.12 libnvrtc.so.13; do
  excludes+=(--exclude "$lib")
done
auditwheel repair -w "$dest" "${excludes[@]}" "$wheel"
rm -rf "$work"
