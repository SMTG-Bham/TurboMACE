#!/bin/bash
# Keep every cache of the benchmark environments in the project directory, not in $HOME: pip, Triton, torch
# extensions (OpenEquivariance JIT), TorchInductor, the CUDA JIT cache, Symmetrix JIT artifacts, matplotlib, and
# anything else that follows XDG_CACHE_HOME. Sourced by the other scripts in this directory.
TM_PROJECT=${TM_PROJECT:-/rds/projects/s/scanlodo-sse-workflows/TurboMACE}
_tmc=$TM_PROJECT/cache
export XDG_CACHE_HOME=$_tmc/xdg PIP_CACHE_DIR=$_tmc/pip TRITON_CACHE_DIR=$_tmc/triton TORCH_EXTENSIONS_DIR=$_tmc/torch_extensions \
       TORCHINDUCTOR_CACHE_DIR=$_tmc/inductor CUDA_CACHE_PATH=$_tmc/nv MPLCONFIGDIR=$_tmc/matplotlib \
       CUPY_CACHE_DIR=$_tmc/cupy NUMBA_CACHE_DIR=$_tmc/numba
mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
         "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" 2>/dev/null
unset _tmc
# OpenMP threads: BlueBEAR jobs start with OMP_NUM_THREADS=1, which made the spline table build single-threaded
# (about 7 s of TurboMACE's first call). Use every core the job was given (TM_OMP_THREADS overrides); benchmark
# records keep the value in provenance.omp_num_threads.
export OMP_NUM_THREADS=${TM_OMP_THREADS:-${SLURM_CPUS_PER_TASK:-${OMP_NUM_THREADS:-1}}}
