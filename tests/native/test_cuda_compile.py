"""NVRTC source compilation and failure cleanup without a CUDA toolkit."""

from support.process_helpers import DL_LIBS, run_native_test


def test_nvrtc_compilation_and_cleanup(tmp_path):
    run_native_test(tmp_path, "cuda_compile_test.cpp", flags=("-Wall", "-Wextra", "-Werror"),
                    includes=("tests/native", "cpp/src/cuda", "cpp/include"), libs=DL_LIBS)
