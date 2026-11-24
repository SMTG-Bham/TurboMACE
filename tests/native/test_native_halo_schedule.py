"""Backend-independent halo scheduling; transport is covered by halo parity tests."""

from support.process_helpers import run_native_test


def test_sender_value_exchange_boundaries(tmp_path):
    run_native_test(tmp_path, "halo_schedule_test.cpp",
                    flags=("-O2", "-Wall", "-Wextra", "-Werror"), includes=("cpp/src", "cpp/include"))
