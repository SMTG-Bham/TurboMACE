"""Optional compiler/module ownership with host stand-ins; no GPU acceptance."""
import os
import sys
import shutil
import subprocess
from pathlib import Path
import pytest
from support.process_helpers import run_native_test

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="optional HIP runtime preparation currently requires Linux")


def test_hip_rtc_resource_contracts(tmp_path):
    run_native_test(tmp_path, "hip_rtc_test.cpp", flags=("-Wall", "-Wextra", "-Werror", "-pthread", "-ldl"),
                    includes=("tests/native/hip_stub", "cpp/src/hip"))


def test_hip_rtc_provider_identity(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        pytest.skip("a C++ compiler is required")
    root = Path(__file__).resolve().parents[2]
    source = root / "tests/native/hip_rtc_identity_provider.cpp"
    flags = [compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror",
             f"-I{root / 'tests/native/hip_stub'}", f"-I{root / 'cpp/src/hip'}"]
    comgr, runtime, provider, unrelated = (tmp_path / name for name in
                                           ("libtest_comgr.so", "libtest_runtime.so", "libtest_rtc.so",
                                            "libtest_unrelated.so"))
    commands = [
        [*flags, "-shared", "-fPIC", "-DTEST_COMGR", str(source), "-o", str(comgr)],
        [*flags, "-shared", "-fPIC", "-DTEST_RUNTIME", str(source), "-o", str(runtime)],
        [*flags, "-shared", "-fPIC", "-DTEST_UNRELATED", str(source), "-o", str(unrelated)],
        [*flags, "-shared", "-fPIC", str(source), str(comgr), "-o", str(provider)],
        [*flags, str(root / "tests/native/hip_rtc_identity_test.cpp"), "-ldl",
         "-o", str(tmp_path / "identity")],
        [str(tmp_path / "identity"), str(provider), str(runtime), str(tmp_path / "input"), str(unrelated)],
    ]
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
