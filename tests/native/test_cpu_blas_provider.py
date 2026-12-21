"""Exercise the CPU engine load guard with ELF providers, including split GEMMs."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_cpu_blas_provider(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if sys.platform != "linux" or compiler is None:
        pytest.skip("requires Linux ELF and a C++ compiler")

    def build(*args):
        subprocess.run([compiler, "-std=c++20", "-fPIC", "-ffunction-sections", "-fdata-sections",
                        f"-I{tmp_path}", f"-I{ROOT / 'cpp/include'}", *args], cwd=tmp_path,
                       check=True, timeout=90)

    # No numerical BLAS needed. A LibSci basename must be distinguished from SciPy's OpenBLAS.
    (tmp_path / "cblas.h").write_text("""
enum { CblasRowMajor, CblasTrans, CblasNoTrans };
extern "C" void cblas_dgemm(...);
extern "C" void cblas_sgemm(...);
""")
    for name, symbols in [("libscipy_openblas.so", "ds"), ("libsci_gnu_mp.so.1", "d"), ("libsci_gnu.so", "s")]:
        (tmp_path / "stub.cpp").write_text(''.join(f'extern "C" void cblas_{s}gemm(...) {{}}\n' for s in symbols))
        build("-shared", "stub.cpp", "-o", name)

    (tmp_path / "probe.cpp").write_text("""
#include "turbomace/engine.hpp"
#include <cstdio>
int main() {
  try {
    turbomace::Engine engine(3, 1, 0, 5.0);
  } catch (const std::runtime_error& e) {
    std::puts(e.what());
    return 1;
  }
}
""")
    build("-c", ROOT / "cpp/src/common/engine.cpp", "probe.cpp")
    # Exercise the Linux AArch64 guard on x86 too. Keep the engine and linker native.
    for emulate in ([False] if platform.machine() == "aarch64" else [False, True]):
        build(*(["-D__aarch64__"] if emulate else []), ROOT / "cpp/src/cpu/blas.cpp",
              "engine.o", "probe.o", "-pie", "-Wl,--gc-sections", tmp_path / "libscipy_openblas.so",
              "-ldl", "-pthread", "-o", "probe")
        for preload, symbol in [("libsci_gnu_mp.so.1", "cblas_dgemm"), ("libsci_gnu.so", "cblas_sgemm"),
                                ("libscipy_openblas.so:libsci_gnu_mp.so.1", None)]:
            paths = ":".join(str(tmp_path / name) for name in preload.split(":"))
            result = subprocess.run([tmp_path / "probe"], capture_output=True, text=True, timeout=10,
                                    env=dict(os.environ, LD_PRELOAD=paths, TM_BLAS_SCOPE="0"))
            if symbol and (emulate or platform.machine() == "aarch64"):
                assert result.returncode == 1, result.stderr
                for part in (symbol, paths, "OpenBLAS", "LD_PRELOAD"):
                    assert part in result.stdout
            else:
                assert result.returncode == 0, result.stdout + result.stderr
