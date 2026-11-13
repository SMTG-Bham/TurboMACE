// Host-only hipBLAS contract stand-in; it does not perform matrix multiplication.
#pragma once

#include <hip/hip_runtime.h>

enum hipblasStatus_t { HIPBLAS_STATUS_SUCCESS, HIPBLAS_STATUS_ALLOC_FAILED, HIPBLAS_STATUS_INVALID_VALUE };
enum hipblasPointerMode_t { HIPBLAS_POINTER_MODE_HOST, HIPBLAS_POINTER_MODE_DEVICE };
enum hipblasAtomicsMode_t { HIPBLAS_ATOMICS_NOT_ALLOWED, HIPBLAS_ATOMICS_ALLOWED };
enum hipblasOperation_t { HIPBLAS_OP_N, HIPBLAS_OP_T };
struct TestBlasHandle {
  int device;
  hipStream_t stream = nullptr;
  hipblasPointerMode_t pointer_mode = HIPBLAS_POINTER_MODE_DEVICE;
  hipblasAtomicsMode_t atomics_mode = HIPBLAS_ATOMICS_ALLOWED;
};
using hipblasHandle_t = TestBlasHandle*;

namespace hip_test {
inline std::unordered_map<hipblasHandle_t, int> handles;
inline size_t blas_creates = 0, blas_destroys = 0;
inline std::string fail_blas_operation;
inline hipblasStatus_t blas_failure = HIPBLAS_STATUS_INVALID_VALUE;
inline const void* last_A = nullptr;
inline const void* last_B = nullptr;
inline void* last_C = nullptr;
inline double last_alpha = 0, last_beta = 0;
inline int last_m = 0, last_n = 0, last_k = 0, last_lda = 0, last_ldb = 0, last_ldc = 0;
inline hipblasOperation_t last_a = HIPBLAS_OP_N, last_b = HIPBLAS_OP_N;
inline size_t gemm_scalar_bytes = 0;
inline hipblasStatus_t maybe_fail_blas(const char* operation) {
  if (fail_blas_operation != operation) return HIPBLAS_STATUS_SUCCESS;
  fail_blas_operation.clear();
  return blas_failure;
}
inline void inject_blas(const char* operation, hipblasStatus_t result = HIPBLAS_STATUS_INVALID_VALUE) {
  fail_blas_operation = operation;
  blas_failure = result;
}
inline void check_handle(hipblasHandle_t handle) {
  assert(handles.at(handle) == current_device);
}
}  // namespace hip_test

inline hipblasStatus_t hipblasCreate(hipblasHandle_t* handle) {
  if (const auto result = hip_test::maybe_fail_blas("hipblasCreate"); result != HIPBLAS_STATUS_SUCCESS) return result;
  *handle = new TestBlasHandle{hip_test::current_device};
  hip_test::handles.emplace(*handle, hip_test::current_device);
  ++hip_test::blas_creates;
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasDestroy(hipblasHandle_t handle) {
  hip_test::check_handle(handle);
  assert(!handle->stream || hip_test::streams.count(handle->stream));
  hip_test::handles.erase(handle);
  delete handle;
  ++hip_test::blas_destroys;
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasSetStream(hipblasHandle_t handle, hipStream_t stream) {
  hip_test::check_handle(handle);
  if (const auto result = hip_test::maybe_fail_blas("hipblasSetStream"); result != HIPBLAS_STATUS_SUCCESS) return result;
  assert(hip_test::streams.at(stream) == hip_test::current_device);
  handle->stream = stream;
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasSetPointerMode(hipblasHandle_t handle, hipblasPointerMode_t mode) {
  hip_test::check_handle(handle);
  if (const auto result = hip_test::maybe_fail_blas("hipblasSetPointerMode"); result != HIPBLAS_STATUS_SUCCESS) return result;
  handle->pointer_mode = mode;
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasSetAtomicsMode(hipblasHandle_t handle, hipblasAtomicsMode_t mode) {
  hip_test::check_handle(handle);
  if (const auto result = hip_test::maybe_fail_blas("hipblasSetAtomicsMode"); result != HIPBLAS_STATUS_SUCCESS) return result;
  handle->atomics_mode = mode;
  return HIPBLAS_STATUS_SUCCESS;
}
template <class T>
inline hipblasStatus_t test_gemm(hipblasHandle_t handle, hipblasOperation_t a, hipblasOperation_t b,
                                int m, int n, int k, const T* alpha, const T* A, int lda,
                                const T* B, int ldb, const T* beta, T* C, int ldc) {
  hip_test::check_handle(handle);
  assert(handle->pointer_mode == HIPBLAS_POINTER_MODE_HOST);
  assert(handle->atomics_mode == HIPBLAS_ATOMICS_NOT_ALLOWED);
  hip_test::last_A = A; hip_test::last_B = B; hip_test::last_C = C;
  hip_test::last_alpha = *alpha; hip_test::last_beta = *beta;
  hip_test::last_m = m; hip_test::last_n = n; hip_test::last_k = k;
  hip_test::last_lda = lda; hip_test::last_ldb = ldb; hip_test::last_ldc = ldc;
  hip_test::last_a = a; hip_test::last_b = b;
  hip_test::gemm_scalar_bytes = sizeof(T);
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasDgemm(hipblasHandle_t h, hipblasOperation_t a, hipblasOperation_t b,
                                   int m, int n, int k, const double* alpha, const double* A, int lda,
                                   const double* B, int ldb, const double* beta, double* C, int ldc) {
  return test_gemm(h, a, b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
inline hipblasStatus_t hipblasSgemm(hipblasHandle_t h, hipblasOperation_t a, hipblasOperation_t b,
                                   int m, int n, int k, const float* alpha, const float* A, int lda,
                                   const float* B, int ldb, const float* beta, float* C, int ldc) {
  return test_gemm(h, a, b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
