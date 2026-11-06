"""Shared CUDA/JIT arithmetic and by-value argument layout checks."""

from support.process_helpers import run_native_test


def test_shared_cuda_layout_and_arithmetic(tmp_path):
    run_native_test(tmp_path, "cuda_math_test.cpp", flags=("-O2", "-Wall", "-Wextra", "-Werror"),
                    includes=("cpp/src/cuda",))
