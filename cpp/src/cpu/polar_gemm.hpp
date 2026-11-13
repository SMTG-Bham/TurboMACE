#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace turbomace::blas {
// Optional packed double weights for the fp32 polar precision islands. Each instance owns
// one immutable matrix. Its two orientations are packed once, independently of the batch
// size. Portable builds and small channel counts use ordinary gemm_rows.
struct PolarGemm {
  struct Entry {
    int64_t cols = -1, inner = -1, stride = -1;
    const double* source = nullptr;
    std::vector<double> data;
  };
  std::array<Entry, 2> packed;
  size_t workspace_bytes() const {
    size_t bytes = 0;
    for (const auto& e : packed) bytes += e.data.capacity() * sizeof(double);
    return bytes;
  }
  void release_workspace() { packed = {}; }
  void run(bool trans, int64_t m, int64_t n, int64_t k, const double* a, int64_t lda,
           const double* b, int64_t ldb, double beta, double* c, int64_t ldc);
};
}  // namespace turbomace::blas
