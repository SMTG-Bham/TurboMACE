"""Cold production table builds with an overlap-detecting LibSci stand-in."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]

MOCK = r'''
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <set>
#include <thread>
std::atomic<int> active{0}, peak{0};
std::mutex mutex;
std::set<std::thread::id> threads;
extern "C" void mock_reset() { peak = 0; threads.clear(); }
extern "C" int mock_peak() { return peak; }
extern "C" int mock_threads() { return int(threads.size()); }
extern "C" void cblas_dgemm(int64_t m, int64_t n, int64_t k, const double* a, int64_t lda,
                            const double* b, int64_t ldb, double* c, int64_t ldc) {
  const int count = ++active;
  { std::lock_guard<std::mutex> lock(mutex);
    threads.insert(std::this_thread::get_id());
    if (count > peak) peak = count;
  }
  std::this_thread::sleep_for(std::chrono::microseconds(20));
  for (int64_t i = 0; i < m; ++i)
    for (int64_t j = 0; j < n; ++j) {
      double sum = 0;
      for (int64_t q = 0; q < k; ++q) sum += a[i * lda + q] * b[q * ldb + j];
      c[i * ldc + j] = sum;
    }
  --active;
}
'''


def test_cold_libsci_tables_serialize_engines_and_openmp(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "g++"))  # a system g++ may predate C++20
    if sys.platform != "linux" or compiler is None:
        pytest.skip("requires Linux and g++ with OpenMP")

    def run(command):
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr

    source = tmp_path / "mock.cpp"
    source.write_text(MOCK)
    library = tmp_path / "libsci_gnu_mp.so"
    run([compiler, "-std=c++20", "-shared", "-fPIC", str(source), "-pthread", "-o", str(library)])
    (tmp_path / "cblas.h").write_text('extern "C" void cblas_dgemm();\n')
    # The unguarded build proves this workload exercises actual overlapping GEMMs.
    for guarded in (False, True):
        binary = tmp_path / f"tables-{guarded}"
        # position independent, as the shipped library: in a non-PIE executable (EasyBuild's GCC default) the
        # provider check's &cblas_dgemm is the executable's PLT entry and the LibSci stand-in goes undetected
        run([compiler, "-std=c++20", "-O2", "-fPIE", "-pie", "-pthread", "-fopenmp", "-DTM_RADIAL_TABLE_OPENMP",
             *(["-DTM_HIP_HOST_TABLES"] if guarded else []),
             f"-I{tmp_path}", f"-I{ROOT / 'cpp/include'}", f"-I{ROOT / 'cpp/src/cpu'}",
             str(ROOT / "tests/native/hip_table_concurrency_test.cpp"),
             str(ROOT / "cpp/src/cpu/radial_prepare.cpp"), str(library),
             f"-Wl,-rpath,{tmp_path}", "-ldl", "-o", str(binary)])
        run([str(binary), *(["guarded"] if guarded else [])])
