"""Host schedules shared by native backends, without requiring GPU hardware."""

from support.process_helpers import run_native_test


def test_packed_convolution_schedule(tmp_path):
    run_native_test(tmp_path, "conv_schedule_test.cpp",
                    flags=("-O2", "-Wall", "-Wextra", "-Werror"), includes=("cpp/src",))


def test_lifetime_arena_placement(tmp_path):
    run_native_test(tmp_path, "arena_plan_test.cpp",
                    flags=("-O2", "-Wall", "-Wextra", "-Werror"), includes=("cpp/src",))


def test_present_elements_across_graph_ranges(tmp_path):
    run_native_test(tmp_path, "graph_metadata_test.cpp",
                    flags=("-O2", "-Wall", "-Wextra", "-Werror"), includes=("cpp/src",))


def test_aligned_allocator(tmp_path):
    run_native_test(tmp_path, "aligned_alloc_test.cpp",
                    flags=("-O1", "-Wall", "-Wextra", "-Werror"), includes=("cpp/include",))
