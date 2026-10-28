// BLAS wrappers shared by the float64 and float32 CPU engines (compiled once).
#include "turbomace/parallel.hpp"

#ifdef TURBOMACE_ACCELERATE
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

namespace turbomace::blas {

namespace {
template <class T>
inline void scale_c(int64_t m, int64_t n, T beta, T* C, int64_t ldc) {
  if (beta != T(1))
    for (int64_t i = 0; i < m; ++i)
      for (int64_t j = 0; j < n; ++j) C[i * ldc + j] *= beta;
}
}  // namespace

void gemm(bool tA, bool tB, int64_t m, int64_t n, int64_t k, double alpha, const double* A,
          int64_t lda, const double* B, int64_t ldb, double beta, double* C, int64_t ldc) {
  if (m == 0 || n == 0) return;
  if (k == 0) return scale_c(m, n, beta, C, ldc);
  cblas_dgemm(CblasRowMajor, tA ? CblasTrans : CblasNoTrans, tB ? CblasTrans : CblasNoTrans,
              int(m), int(n), int(k), alpha, A, int(lda), B, int(ldb), beta, C, int(ldc));
}

void gemm(bool tA, bool tB, int64_t m, int64_t n, int64_t k, double alpha, const float* A,
          int64_t lda, const float* B, int64_t ldb, double beta, float* C, int64_t ldc) {
  if (m == 0 || n == 0) return;
  if (k == 0) return scale_c(m, n, float(beta), C, ldc);
  cblas_sgemm(CblasRowMajor, tA ? CblasTrans : CblasNoTrans, tB ? CblasTrans : CblasNoTrans,
              int(m), int(n), int(k), float(alpha), A, int(lda), B, int(ldb), float(beta), C,
              int(ldc));
}

}  // namespace turbomace::blas
