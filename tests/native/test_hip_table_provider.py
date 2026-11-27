"""Resolve the actual table-builder DGEMM address against stand-in providers.

No HIP runtime or numerical BLAS is involved; cold numerical concurrency is
covered by the two-device inference test and trained-model hardware runs.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("provider", ["libsci_gnu_mp", "libscipy_openblas", "static"])
def test_hip_table_provider_detection(tmp_path, provider):
    compiler = shutil.which(os.environ.get("CXX", "g++"))  # a system g++ may predate C++20
    if sys.platform != "linux" or compiler is None:
        pytest.skip("requires Linux and g++ for ELF provider resolution")
    # Only the symbol address is used. A prototype suffices without BLAS headers.
    (tmp_path / "cblas.h").write_text('extern "C" void cblas_dgemm();\n')
    stub = tmp_path / "provider.cpp"
    stub.write_text('extern "C" void cblas_dgemm() {}\n')
    probe = tmp_path / "probe.cpp"
    source = (ROOT / "cpp/src/cpu/radial_prepare.cpp").as_posix()
    probe.write_text(f'#include "{source}"\n'
                     f'int main() {{ return turbomace::libsci_host_tables() != '
                     f'{str(provider == "libsci_gnu_mp").lower()}; }}\n')

    def run(command):
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr

    link = [str(stub)]
    if provider != "static":
        library = tmp_path / f"{provider}.so"
        run([compiler, "-shared", "-fPIC", str(stub), "-o", str(library)])
        link = [str(library), f"-Wl,-rpath,{tmp_path}"]
    binary = tmp_path / "probe"
    # a position-independent executable, as the library the engine ships in: in a non-PIE executable (the default
    # of compilers built without --enable-default-pie, such as EasyBuild's GCC) &cblas_dgemm is the executable's
    # own PLT entry, so dladdr names the executable rather than the provider
    run([compiler, "-std=c++20", "-O2", "-fPIE", "-pie", "-ffunction-sections", "-fdata-sections",
         "-DTM_HIP_HOST_TABLES", f"-I{tmp_path}", f"-I{ROOT / 'cpp/include'}",
         str(probe), "-Wl,--gc-sections", *link, "-ldl", "-pthread", "-o", str(binary)])
    run([str(binary)])
