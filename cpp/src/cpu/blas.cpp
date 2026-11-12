// BLAS wrappers shared by the float64 and float32 CPU engines (compiled once).
#include <algorithm>

#include "turbomace/parallel.hpp"

#ifdef TURBOMACE_ACCELERATE
#include <Accelerate/Accelerate.h>
#else
// Some system cblas.h files (RHEL's /usr/include/cblas.h) have no extern "C" guard: without this the
// calls get C++ names and the module fails to import (undefined symbol _Z11cblas_dgemm...).
extern "C" {
#include <cblas.h>
}
#endif

extern "C" void openblas_set_num_threads(int) __attribute__((weak));

namespace turbomace::blas {

namespace {
template <class T>
inline void scale_c(int64_t m, int64_t n, T beta, T* C, int64_t ldc) {
  if (beta == T(0))  // BLAS semantics: C is not read (it may be uninitialised)
    for (int64_t i = 0; i < m; ++i)
      for (int64_t j = 0; j < n; ++j) C[i * ldc + j] = T(0);
  else if (beta != T(1))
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

namespace {
template <class T>
void rows_impl(bool tB, int64_t m, int64_t n, int64_t k, double alpha, const T* A, int64_t lda,
               const T* B, int64_t ldb, double beta, T* C, int64_t ldc) {
  // our own threads do the splitting; keep OpenBLAS from spawning a second layer of threads
  static const bool once = [] {
    if (openblas_set_num_threads) openblas_set_num_threads(1);
    return true;
  }();
  (void)once;
  const int64_t nchunk = std::min<int64_t>(tm_max_threads(), m / 64);
  if (nchunk <= 1) return gemm(false, tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
  TM_PARALLEL_FOR
  for (int64_t c = 0; c < nchunk; ++c) {
    const int64_t r0 = m * c / nchunk, r1 = m * (c + 1) / nchunk;
    gemm(false, tB, r1 - r0, n, k, alpha, A + r0 * lda, lda, B, ldb, beta, C + r0 * ldc, ldc);
  }
}
}  // namespace

void gemm_rows(bool tB, int64_t m, int64_t n, int64_t k, double alpha, const double* A, int64_t lda,
               const double* B, int64_t ldb, double beta, double* C, int64_t ldc) {
  rows_impl(tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void gemm_rows(bool tB, int64_t m, int64_t n, int64_t k, double alpha, const float* A, int64_t lda,
               const float* B, int64_t ldb, double beta, float* C, int64_t ldc) {
  rows_impl(tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

}  // namespace turbomace::blas
