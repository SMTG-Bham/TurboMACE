"""HIP ownership, subgroup arithmetic and runtime-discovery error paths with host stand-ins, not GPU execution."""

import pytest

from support.process_helpers import run_native_test


@pytest.mark.parametrize("source", ["hip_buffer_test.cpp", "hip_linear_profile_test.cpp", "hip_linear_test.cpp", "hip_resources_test.cpp", "hip_subgroup_test.cpp",
                                    "hip_conv_sender_test.cpp", "hip_conv_buffer_test.cpp", "hip_conv_locations_test.cpp",
                                    "hip_conv_reverse_test.cpp",
                                    "hip_dispersion_profile_test.cpp", "hip_host_engine_test.cpp", "hip_memory_test.cpp", "hip_resident_test.cpp"])
def test_hip_native_contracts(tmp_path, source):
    run_native_test(tmp_path, source, flags=("-Wall", "-Wextra", "-Werror", "-pthread"),
                    includes=("tests/native/hip_stub", "cpp/src/hip", "cpp/include"))


@pytest.mark.parametrize("source", ["hip_runtime_test.cpp", "hip_image_probe_test.cpp"])
def test_hip_runtime_discovery(tmp_path, source):
    run_native_test(tmp_path, source, flags=("-Wall", "-Wextra", "-Werror"),
                    includes=("tests/native/hip_stub", "cpp/src/hip", "cpp/include"))


def test_hip_lammps_boundary(tmp_path):
    run_native_test(tmp_path, "hip_lammps_test.cpp", flags=("-Wall", "-Wextra", "-Werror", "-pthread"),
                    includes=("tests/native/hip_stub", "cpp/src/hip", "cpp/bindings", "cpp/include"))
