#pragma once
// Thin threading/BLAS layer for the CPU backend.
#include <cstdint>

#ifdef TURBOMACE_OPENMP
#include <omp.h>
#define TM_PRAGMA(x) _Pragma(#x)
#define TM_PARALLEL_FOR TM_PRAGMA(omp parallel for schedule(static))
#define TM_PARALLEL_FOR_DYN TM_PRAGMA(omp parallel for schedule(dynamic, 16))
inline int tm_thread_id() { return omp_get_thread_num(); }
inline int tm_max_threads() { return omp_get_max_threads(); }
#else
#define TM_PARALLEL_FOR
#define TM_PARALLEL_FOR_DYN
inline int tm_thread_id() { return 0; }
inline int tm_max_threads() { return 1; }
#endif

namespace turbomace::blas {
// Row-major C[m,n] (+)= alpha * op(A)[m,k] * op(B)[k,n]
void gemm(bool transA, bool transB, int64_t m, int64_t n, int64_t k, double alpha,
          const double* A, int64_t lda, const double* B, int64_t ldb, double beta, double* C,
          int64_t ldc);
void gemm(bool transA, bool transB, int64_t m, int64_t n, int64_t k, double alpha,
          const float* A, int64_t lda, const float* B, int64_t ldb, double beta, float* C,
          int64_t ldc);
// Same as gemm for a non-transposed A, but the rows of A and C are split across the OpenMP threads
// (the BLAS itself is kept single-threaded: it is called from inside our own parallelism).
void gemm_rows(bool transB, int64_t m, int64_t n, int64_t k, double alpha, const double* A,
               int64_t lda, const double* B, int64_t ldb, double beta, double* C, int64_t ldc);
void gemm_rows(bool transB, int64_t m, int64_t n, int64_t k, double alpha, const float* A,
               int64_t lda, const float* B, int64_t ldb, double beta, float* C, int64_t ldc);
}  // namespace turbomace::blas
