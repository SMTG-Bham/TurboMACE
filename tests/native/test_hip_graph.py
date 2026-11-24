"""Private HIP graph state-machine tests with host stand-ins; no GPU acceptance."""
import sys
import os
import subprocess
import pytest
from support.process_helpers import run_native_test

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="HIP preparation currently targets Linux")


def test_hip_graph_capture_ownership_and_recovery(tmp_path):
    run_native_test(tmp_path, "hip_graph_test.cpp", flags=("-Wall", "-Wextra", "-Werror"),
                    includes=("tests/native/hip_stub", "cpp/src/hip"))
    binary = tmp_path / "hip_graph_test"
    for opt_in in (None, "0", "1", "2"):
        for graph in (None, "0", "1"):
            env = os.environ.copy()
            for name, value in (("TM_HIP_EXPERIMENTAL_GRAPH", opt_in), ("TM_GRAPH", graph)):
                env.pop(name, None)
                if value is not None:
                    env[name] = value
            expected = opt_in == "1" and graph != "0"
            result = subprocess.run([str(binary), str(int(expected))], env=env, capture_output=True, text=True, timeout=10)
            assert result.returncode == 0, result.stdout + result.stderr
