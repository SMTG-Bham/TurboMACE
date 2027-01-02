"""Host code shared by native backends, without requiring GPU hardware: schedules, the arena and aligned
allocator, graph metadata and the parallel graph build, halo scheduling (transport is covered by the halo parity
tests), the CPU engine's threads and the polar long-range parameter parser (polar_common.hpp, shared by the CPU and CUDA ops)."""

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


def test_parallel_graph_build_matches_serial(tmp_path):
    """The same arrays and errors as the serial build at several thread counts."""
    run_native_test(tmp_path, "graph_build_test.cpp",
                    flags=("-O2", "-Wall", "-Wextra", "-DTURBOMACE_OPENMP"), openmp=True,
                    includes=("cpp/include", "cpp/src"), sources=("cpp/src/common/graph.cpp",), timeout=120)


def test_sender_value_exchange_boundaries(tmp_path):
    run_native_test(tmp_path, "halo_schedule_test.cpp",
                    flags=("-O2", "-Wall", "-Wextra", "-Werror"), includes=("cpp/src", "cpp/include"))


def test_thread_tuner(tmp_path):
    """Finds the fastest number of threads from made-up times."""
    run_native_test(tmp_path, "thread_tuner_test.cpp",
                    flags=("-O2", "-Wall", "-Wextra", "-Werror"), includes=("cpp/include",))


def test_thread_team(tmp_path):
    """The loops of a CPU call share one set of waiting threads."""
    run_native_test(tmp_path, "thread_team_test.cpp", flags=("-O2", "-Wall", "-Wextra", "-DTURBOMACE_OPENMP"),
                    openmp=True, includes=("cpp/include",), timeout=120)


def test_thread_pool(tmp_path):
    """Keeps one number of threads for a program that goes back and forth, and separates threads on one core."""
    run_native_test(tmp_path, "thread_pool_test.cpp", flags=("-O2", "-Wall", "-Wextra", "-DTURBOMACE_OPENMP"),
                    openmp=True, includes=("cpp/include",))


def test_polar_parameter_parser(tmp_path):
    run_native_test(tmp_path, "polar_params_test.cpp",
                    flags=("-O0", "-Wall", "-Wextra", "-Werror"), includes=("cpp/src",))
