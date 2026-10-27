"""Device-buffer failure invariants, tested without a CUDA toolkit or GPU."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_cuda_buffer_allocation_failure_and_overflow(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is required for the native buffer ownership test")
    root = Path(__file__).resolve().parents[1]
    native = root / "tests" / "native"
    executable = tmp_path / "cuda_buffer_test"
    compiled = subprocess.run(
        [compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{native}",
         f"-I{root / 'cpp' / 'src' / 'cuda'}", str(native / "cuda_buffer_test.cpp"),
         "-o", str(executable)],
        capture_output=True, text=True, timeout=60,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    checked = subprocess.run([str(executable)], capture_output=True, text=True, timeout=10)
    assert checked.returncode == 0, checked.stdout + checked.stderr
