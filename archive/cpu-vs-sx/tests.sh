#!/bin/bash
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; T=$R/tiling/build
CORES=$(bash $T/core_slice.sh 16 48)
cd $1; OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= taskset -c $CORES bash $T/wt_run_cpu.sh $1 python -m pytest -q -W ignore -x -m "not cuda and not slow" tests/test_conv_fuse.py tests/test_engine_cpu.py tests/test_cpu_exact_radial.py tests/test_cpu_fp32.py tests/test_cpu_halo.py tests/test_cpu_owned_graph.py tests/test_cpu_plan.py tests/test_cpu_symcon.py tests/test_ase.py tests/test_att.py 2>&1 | tail -15
