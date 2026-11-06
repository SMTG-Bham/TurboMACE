"""Device-buffer failure invariants, tested without a CUDA toolkit or GPU."""

from support.process_helpers import run_native_test


def test_cuda_buffer_allocation_failure_and_overflow(tmp_path):
    run_native_test(tmp_path, "cuda_buffer_test.cpp", flags=("-Wall", "-Wextra", "-Werror"),
                    includes=("tests/native", "cpp/src/cuda"))
