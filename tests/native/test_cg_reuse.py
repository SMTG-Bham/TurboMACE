from support.process_helpers import run_native_test


def test_cuda_cg_reuse_guards(tmp_path):
    run_native_test(tmp_path, "cg_reuse_test.cpp",
                    flags=("-O2", "-Wall", "-Wextra", "-Werror"), includes=("cpp/src",))


def test_cuda_lean_forward_program(tmp_path):
    run_native_test(tmp_path, "conv_lean_test.cpp",
                    flags=("-O2", "-Wall", "-Wextra", "-Werror"), includes=("cpp/src",))
