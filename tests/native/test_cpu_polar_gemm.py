"""Packed double reductions: row/channel tails, transpose, beta=0 and scratch release; with OpenMP, the row groups
of the packed path give the same bits at any thread count (#505)."""

import pytest

from support.process_helpers import run_native_test
from turbomace import _isa


@pytest.mark.parametrize("openmp", [False, True])
@pytest.mark.parametrize("isa", ["base", "v3"])
def test_polar_gemm(tmp_path, isa, openmp):
    flags = ["-O3"]
    if isa == "v3":
        if not _isa._supported("v3", _isa._cpu_flags()):
            pytest.skip("AVX2/FMA CPU required")
        flags += ["-march=x86-64-v3", "-mprefer-vector-width=256"]
    run_native_test(tmp_path, "cpu_polar_gemm_test.cpp", flags=flags,
                    includes=("cpp/include", "cpp/src/cpu"), sources=("cpp/src/cpu/polar_gemm.cpp",), openmp=openmp)
