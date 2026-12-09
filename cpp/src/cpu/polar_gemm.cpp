#include <algorithm>
#include <cstdlib>
#include <string>

#include "turbomace/env.hpp"
#include "turbomace/parallel.hpp"
#include "polar_gemm.hpp"
#include "simd.hpp"

namespace turbomace::blas {
namespace {
#if defined(__AVX2__)
// Three rows x sixteen output channels: twelve accumulator registers, three broadcasts
// and one weight vector fit AVX2's sixteen registers. Every reduction stays in double.
template <int Rows>
void polar_tile(int64_t k, const double* a, int64_t lda, const double* b,
                double beta, double* c, int64_t ldc, int64_t cols) {
  using V = simd::Vec<double>::v;
  static_assert(simd::Vec<double>::W == 4);
  V acc[Rows][4]{};
  for (int64_t p = 0; p < k; ++p) {
    V av[Rows];
    for (int r = 0; r < Rows; ++r) {
      const double x = a[r * lda + p];
      av[r] = V{x, x, x, x};
    }
    for (int j = 0; j < 4; ++j) {
      const V w = simd::load(b + p * 16 + j * 4);
      for (int r = 0; r < Rows; ++r) acc[r][j] += av[r] * w;
    }
  }
  for (int r = 0; r < Rows; ++r)
    for (int j = 0; j * 4 < cols; ++j) {
      double* out = c + r * ldc + j * 4;
      if (j * 4 + 4 <= cols) {
        V v = acc[r][j];
        if (beta != 0) v += beta * simd::load(out);
        simd::store(out, v);
      } else {
        for (int t = 0; j * 4 + t < cols; ++t)
          out[t] = acc[r][j][t] + (beta == 0 ? 0.0 : beta * out[t]);
      }
    }
}
#endif
}  // namespace

void PolarGemm::run(bool trans, int64_t m, int64_t n, int64_t k, const double* a, int64_t lda,
                    const double* b, int64_t ldb, double beta, double* c, int64_t ldc) {
#if defined(__AVX2__)
  static const bool enabled = env_on("TM_POLAR_PACK");
  // For larger serial products BLAS is at least as fast, without retaining packed weights.
  // Short molecular batches and column-parallel work benefit from the compact tile layout.
  if (enabled && (tm_max_threads() > 1 || m <= 9) && m >= 2 && n >= 64 && k >= 64) {
    auto& e = packed[trans ? 1 : 0];
    const int64_t blocks = (n + 15) / 16;
    if (e.cols != n || e.inner != k || e.source != b || e.stride != ldb) {
      e.data.assign(size_t(blocks * k * 16), 0.0);
      for (int64_t j = 0; j < n; ++j)
        for (int64_t p = 0; p < k; ++p)
          e.data[size_t((j / 16) * k * 16 + p * 16 + j % 16)] = trans ? b[j * ldb + p] : b[p * ldb + j];
      e.cols = n; e.inner = k; e.stride = ldb; e.source = b;
    }
    // Tasks: a column block and a group of whole 3-row tiles, about two per thread (column blocks alone give too
    // few tasks, 8 for 128 columns, and on 16 threads the packed path would be slower than OpenBLAS's row split).
    // Every row sits in the same tile shape as with one group: the same bits. TM_POLAR_ROWS=0: one group.
    static const bool row_groups = env_on("TM_POLAR_ROWS");
    const int64_t tiles = (m + 2) / 3;
    const int64_t groups = row_groups ? std::max<int64_t>(1, std::min<int64_t>(
                                            tiles, (2 * int64_t(tm_max_threads()) + blocks - 1) / blocks))
                                      : 1;
    const int64_t per = (tiles + groups - 1) / groups * 3;  // rows per group
    TM_PARALLEL_FOR
    for (int64_t t = 0; t < blocks * groups; ++t) {
      const int64_t j = t % blocks, i0 = t / blocks * per, i1 = std::min(m, i0 + per);
      const double* weights = e.data.data() + j * k * 16;
      const int64_t cols = std::min<int64_t>(16, n - j * 16);
      for (int64_t i = i0; i < i1; i += 3) {
        const double* input = a + i * lda;
        double* output = c + i * ldc + j * 16;
        if (m - i >= 3) polar_tile<3>(k, input, lda, weights, beta, output, ldc, cols);
        else if (m - i == 2) polar_tile<2>(k, input, lda, weights, beta, output, ldc, cols);
        else polar_tile<1>(k, input, lda, weights, beta, output, ldc, cols);
      }
    }
    return;
  }
#endif
  gemm_rows(trans, m, n, k, 1.0, a, lda, b, ldb, beta, c, ldc);
}

}  // namespace turbomace::blas
