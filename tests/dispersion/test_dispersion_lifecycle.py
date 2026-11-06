"""Failure cleanup of the shared D3/D4 CUDA context, with injected runtime calls."""

import os
from pathlib import Path
import shutil

import pytest

from support.process_helpers import run_native_test


def test_context_stream_order_and_failure_cleanup(tmp_path):
    nvcc = shutil.which("nvcc")
    roots = [Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))]
    if nvcc:
        roots.insert(0, Path(nvcc).resolve().parents[1])
    include = next((root / "include" for root in roots if (root / "include/cuda_runtime.h").exists()), None)
    if include is None:
        pytest.skip("CUDA headers required; no GPU or CUDA runtime library is used")
    run_native_test(tmp_path, "dispersion_lifecycle_test.cpp", flags=("-Wall", "-Wextra", "-Werror", "-pthread"),
                    includes=(str(include), "cpp/dispersion/include", "cpp/dispersion/src/cuda"))
