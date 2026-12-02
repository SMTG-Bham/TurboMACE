#!/bin/bash
# Symmetrix-XL 0.2.0 (#369), layered on the BEAR torch like sx012.sh: venvs/sx020-src, the v0.2.0 tag built with the
# package's own build tool (CPU backend and CUDA sm80 backend against the site CUDA 12.6; the LAMMPS executable
# sxl/install-cuda-sm80-020 comes from the same tag). The PyPI wheels (venvs/sx020: symmetrix-xl 0.2.0 +
# symmetrix-xl-cuda12-sm80 0.2.0) install, but every CUDA evaluation fails there with "Failed to load function:
# nvrtcCreateProgram: .../nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so.12.9: undefined symbol" (jobs 63575295,
# 63578815); SX020_VENV=venvs/sx020 selects that environment again. The source build fails the same way while the
# pip package nvidia-cuda-nvrtc-cu12 (12.9, pulled in as a dependency) is installed, so it was removed from
# venvs/sx020-src: NVRTC then comes from the site CUDA 12.6 the backend was compiled against (job 63585359). The CUDA backend is selected explicitly:
# without SYMMETRIX_BACKEND the frontend falls back to its CPU backend when it does not match a visible device.
# Override with SYMMETRIX_BACKEND=cpu on a CPU node (model export).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source $HERE/scripts/cluster/envs/_activate.sh ${SX020_VENV:-venvs/sx020-src}
export SYMMETRIX_BACKEND=${SYMMETRIX_BACKEND:-cuda12-sm80}
# The JIT cache must not sit under a group-writable ancestor (the project dir) and needs renameat2, so it lives in
# the job's node-local /tmp (sticky), never in $HOME; compiled once per job.
export SYMMETRIX_JIT_CACHE=${SYMMETRIX_JIT_CACHE:-/tmp/$USER-sxjit020-${SLURM_JOB_ID:-nojob}}
mkdir -p -m 700 "$SYMMETRIX_JIT_CACHE"
cd $HERE; exec "$@"
