"""HIP ownership and subgroup arithmetic with host stand-ins, not GPU execution."""

import pytest

from support.process_helpers import run_native_test


@pytest.mark.parametrize("source", ["hip_buffer_test.cpp", "hip_resources_test.cpp", "hip_subgroup_test.cpp",
                                    "hip_host_engine_test.cpp", "hip_memory_test.cpp", "hip_resident_test.cpp"])
def test_hip_native_contracts(tmp_path, source):
    run_native_test(tmp_path, source, flags=("-Wall", "-Wextra", "-Werror", "-pthread"),
                    includes=("tests/native/hip_stub", "cpp/src/hip"))
