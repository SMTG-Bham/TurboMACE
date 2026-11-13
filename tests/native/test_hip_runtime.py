"""Runtime-discovery error paths, using explicit host-only HIP stand-ins."""

from support.process_helpers import run_native_test


def test_hip_runtime_discovery(tmp_path):
    run_native_test(tmp_path, "hip_runtime_test.cpp", flags=("-Wall", "-Wextra", "-Werror"),
                    includes=("tests/native/hip_stub", "cpp/src/hip", "cpp/include"))
