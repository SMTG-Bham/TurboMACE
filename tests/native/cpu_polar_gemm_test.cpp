#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "polar_gemm.hpp"

// Independent scalar BLAS fallback, so this test needs no particular BLAS provider.
namespace turbomace::blas {
void gemm_rows(bool trans, int64_t m, int64_t n, int64_t k, double alpha, const double* a,
               int64_t lda, const double* b, int64_t ldb, double beta, double* c, int64_t ldc) {
  for (int64_t i = 0; i < m; ++i)
    for (int64_t j = 0; j < n; ++j) {
      double sum = 0;
      for (int64_t p = 0; p < k; ++p) sum += a[i * lda + p] * (trans ? b[j * ldb + p] : b[p * ldb + j]);
      c[i * ldc + j] = alpha * sum + (beta == 0 ? 0 : beta * c[i * ldc + j]);
    }
}
}  // namespace turbomace::blas

int main() {
  std::mt19937 rng(333);
  std::uniform_real_distribution<double> dist(-1, 1);
#ifdef _OPENMP
  omp_set_num_threads(4);  // the packed path for every row count, in row groups
#endif
  turbomace::blas::PolarGemm mix;
  for (bool trans : {false, true})
    for (int m : {1, 2, 3, 4, 7, 65, 129})
      for (int n : {1, 64, 65, 79}) {
        const int k = 67, lda = k + 3, ldb = (trans ? k : n) + 5, ldc = n + 7;
        std::vector<double> a(m * lda), b((trans ? n : k) * ldb), c(m * ldc), ref(m * n);
        for (auto& x : a) x = dist(rng);
        for (auto& x : b) x = dist(rng);
        for (double beta : {0.0, 1.0, -0.25}) {
          std::fill(c.begin(), c.end(), 12345.0);  // padding must not be written
          for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
              c[i * ldc + j] = beta == 0 ? std::numeric_limits<double>::quiet_NaN() : dist(rng);
              long double sum = beta == 0 ? 0 : beta * c[i * ldc + j];
              for (int p = 0; p < k; ++p)
                sum += static_cast<long double>(a[i * lda + p]) * (trans ? b[j * ldb + p] : b[p * ldb + j]);
              ref[i * n + j] = double(sum);
            }
          // A previous shape/direction may be cached; repeated calls reuse the same weights.
          const std::vector<double> c0 = c;
          mix.run(trans, m, n, k, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
          for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j)
              assert(std::abs(c[i * ldc + j] - ref[i * n + j]) < 1e-12);
            for (int j = n; j < ldc; ++j) assert(c[i * ldc + j] == 12345.0);
          }
#ifdef _OPENMP
          // #505: the packed path splits rows into groups of whole tiles by thread count; same bits at any count
          // (one thread takes the packed path only up to 9 rows)
          if (m >= 2 && (m <= 9 || omp_get_max_threads() > 1))
            for (int nt : {2, 3, 16}) {
              const int saved = omp_get_max_threads();
              omp_set_num_threads(nt);
              std::vector<double> c2 = c0;
              mix.run(trans, m, n, k, a.data(), lda, b.data(), ldb, beta, c2.data(), ldc);
              omp_set_num_threads(saved);
              assert(std::memcmp(c2.data(), c.data(), c.size() * sizeof(double)) == 0);
            }
#endif
        }
#ifdef __AVX2__
        if (m >= 2 && m <= 9 && n >= 64) assert(mix.workspace_bytes() > 0);
#endif
        mix.release_workspace();
        assert(mix.workspace_bytes() == 0);
      }
}
