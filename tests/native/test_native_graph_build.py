"""The parallel host graph build (#299): the same arrays and errors as the serial build at several thread counts."""

from support.process_helpers import run_native_test


def test_parallel_graph_build_matches_serial(tmp_path):
    run_native_test(tmp_path, "graph_build_test.cpp",
                    flags=("-O2", "-Wall", "-Wextra", "-DTURBOMACE_OPENMP"), openmp=True,
                    includes=("cpp/include", "cpp/src"), sources=("cpp/src/common/graph.cpp",), timeout=120)
