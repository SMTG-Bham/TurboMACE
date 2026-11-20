"""Host parsing of the polar long-range parameters (polar_common.hpp), shared by the CPU and CUDA ops."""

from support.process_helpers import run_native_test


def test_polar_parameter_parser(tmp_path):
    run_native_test(tmp_path, "polar_params_test.cpp",
                    flags=("-O0", "-Wall", "-Wextra", "-Werror"), includes=("cpp/src",))
