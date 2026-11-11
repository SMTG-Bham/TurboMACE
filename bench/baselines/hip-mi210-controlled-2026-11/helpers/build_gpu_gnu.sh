#!/bin/bash
set -eo pipefail
module load PrgEnv-gnu craype-x86-milan craype-accel-amd-gfx90a rocm/6.3.4 pytorch/2.9.1-gpu
task_root=/work/e05/e05/ogs353/turbomace-hip-20261111
source "$task_root/hip-env/bin/activate"
set -u
cd "$task_root/checkout"
export XDG_CACHE_HOME="$task_root/cache"
export PIP_CACHE_DIR="$task_root/cache/pip"
export MPLCONFIGDIR="$task_root/cache/matplotlib"
export CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL=8
export CXXFLAGS="-I${CRAY_LIBSCI_PREFIX_DIR}/include"
test -f "${CRAY_LIBSCI_PREFIX_DIR}/lib/libsci_gnu_mp.so"
export TURBOMACE_CUDA=OFF TURBOMACE_HIP=ON
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
mkdir -p build/hip-validation "$MPLCONFIGDIR"
python -m pip install --no-index --find-links "$task_root/wheels" \
    -r "$task_root/wheels/missing-requirements.txt"
python -m pip install --no-index --no-build-isolation --no-deps -v -e . \
    -Cbuild-dir=build/hip-archer2-gnu \
    -Ccmake.define.BLAS_LIBRARIES="${CRAY_LIBSCI_PREFIX_DIR}/lib/libsci_gnu_mp.so" \
    -Ccmake.define.CMAKE_HIP_COMPILER="$(command -v amdclang++)" \
    -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a \
    -Ccmake.define.TURBOMACE_DISPERSION=OFF \
    -Ccmake.define.TURBOMACE_LAMMPS_LIB=OFF \
    -Ccmake.define.TURBOMACE_ISA_VARIANTS=OFF
python -m pytest -q -ra tests/backends/hip/test_hip_runtime.py -m hip
python scripts/hip/validate.py --output "build/hip-validation/${SLURM_JOB_ID}-gnu"
