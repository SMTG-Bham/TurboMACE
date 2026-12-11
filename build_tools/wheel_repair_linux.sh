#!/bin/bash
# cibuildwheel's repair step for the Linux wheels (pyproject.toml and packaging/turbomace-cuda12/pyproject.toml):
#   build_tools/wheel_repair_linux.sh <wheel> <dest_dir>
# auditwheel without bundling the NVIDIA libraries or the driver: the CUDA module loads them from PyTorch's
# packages (or a toolkit on the library path) and the host (turbomace/_core_loader.py).
set -euo pipefail
excludes=()
for lib in libcuda.so.1 libcudart.so.12 libcublas.so.12 libcublasLt.so.12 libcufft.so.11 libnvrtc.so.12 \
           libcudart.so.13 libcublas.so.13 libcublasLt.so.13 libcufft.so.12 libnvrtc.so.13; do
  excludes+=(--exclude "$lib")
done
auditwheel repair -w "$2" "${excludes[@]}" "$1"
