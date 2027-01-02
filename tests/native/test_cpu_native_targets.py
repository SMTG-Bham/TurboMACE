"""Check the CPU targets CMake generates, without compiling TurboMACE."""

import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_native_cpu_libraries_and_portable_lammps(tmp_path):
    if sys.platform != "linux" or platform.machine() != "x86_64":
        pytest.skip("checks -march flags for Linux x86-64")
    if not all(shutil.which(tool) for tool in ("cmake", "ninja", "c++")):
        pytest.skip("needs CMake, Ninja and a C++ compiler")
    pytest.importorskip("nanobind")
    version = subprocess.check_output(["cmake", "--version"], text=True).split()[2]
    if tuple(map(int, version.split(".")[:2])) < (3, 24):
        pytest.skip("needs CMake 3.24 or newer")
    # Ignore any -march from the outer build. Configure only. No BLAS code is built or linked by this test.
    subprocess.run([
        "cmake", "-S", str(ROOT), "-B", str(tmp_path), "-G", "Ninja",
        f"-DPython_EXECUTABLE={sys.executable}", "-DBLAS_LIBRARIES=blas", "-DTM_HAVE_CBLAS_H=ON",
        "-DTURBOMACE_CUDA=OFF", "-DTURBOMACE_HIP=OFF", "-DTURBOMACE_OPENMP=OFF",
        "-DTURBOMACE_LAMMPS_LIB=ON", "-DTURBOMACE_NATIVE=ON", "-DTURBOMACE_DISPERSION=ON",
    ], check=True, timeout=90, env={**os.environ, "CXXFLAGS": ""})

    def check(target, native):
        commands = subprocess.check_output(["ninja", "-t", "commands", target], cwd=tmp_path,
                                           text=True, timeout=30)
        for part in ("/src/mesh/", "/dispersion/src/host/", "/src/fourier_d3/"):
            units = [shlex.split(s) for s in commands.splitlines() if " -c " in s and part in s]
            assert units, (target, part)
            for unit in units:
                assert "-fno-fast-math" in unit
                assert ("-march=native" in unit) == native, (target, unit)

    check("_core", True)
    check("turbomace_lammps", False)
