"""Optional compiler/module ownership with host stand-ins; no GPU acceptance."""
import sys
import pytest
from support.process_helpers import run_native_test

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="optional HIP runtime preparation currently requires Linux")


def test_hip_rtc_resource_contracts(tmp_path):
    run_native_test(tmp_path, "hip_rtc_test.cpp", flags=("-Wall", "-Wextra", "-Werror", "-pthread", "-ldl"),
                    includes=("tests/native/hip_stub", "cpp/src/hip"))
