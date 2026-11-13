#pragma once

#include "hip_buffer.hpp"

#include <hipblas/hipblas.h>

namespace turbomace::hip_detail {

inline void check_blas(hipblasStatus_t result, const char* operation) {
  if (result == HIPBLAS_STATUS_SUCCESS) return;
  const std::string message = std::string("hipBLAS error from ") + operation + ": " + std::to_string(int(result));
  if (result == HIPBLAS_STATUS_ALLOC_FAILED) throw OutOfMemory(message);
  throw RuntimeError(message);
}

class Stream {
 public:
  hipStream_t handle = nullptr;
  const int device;

  explicit Stream(int owner) : device(owner) {
    DeviceGuard guard(device);
    check_hip(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking), "hipStreamCreateWithFlags");
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  ~Stream() noexcept {
    if (!handle) return;
    try {
      DeviceGuard guard(device);
      (void)hipStreamDestroy(handle);
    } catch (...) { /* Do not destroy a stream under the wrong device after a runtime failure. */ }
  }
};

// The owning engine declares Stream before BlasHandle, so the handle is destroyed first.
class BlasHandle {
 public:
  hipblasHandle_t handle = nullptr;
  const int device;

  explicit BlasHandle(const Stream& stream) : device(stream.device) {
    DeviceGuard guard(device);
    check_blas(hipblasCreate(&handle), "hipblasCreate");
    try {
      check_blas(hipblasSetStream(handle, stream.handle), "hipblasSetStream");
      check_blas(hipblasSetPointerMode(handle, HIPBLAS_POINTER_MODE_HOST), "hipblasSetPointerMode");
      // rocBLAS permits atomics by default; make the deterministic baseline explicit.
      check_blas(hipblasSetAtomicsMode(handle, HIPBLAS_ATOMICS_NOT_ALLOWED), "hipblasSetAtomicsMode");
    } catch (...) {
      (void)hipblasDestroy(handle);
      handle = nullptr;
      throw;
    }
  }
  BlasHandle(const BlasHandle&) = delete;
  BlasHandle& operator=(const BlasHandle&) = delete;
  ~BlasHandle() noexcept {
    if (!handle) return;
    try {
      DeviceGuard guard(device);
      (void)hipblasDestroy(handle);
    } catch (...) { /* Runtime teardown must not throw from destruction. */ }
  }
};

// Same column-major contract as the existing CUDA tm_gemm overloads. The caller selects
// the handle's device for the whole evaluation; no device query is added to each GEMM.
inline hipblasStatus_t gemm(hipblasHandle_t handle, hipblasOperation_t a, hipblasOperation_t b,
                            int m, int n, int k, const double* alpha, const double* A, int lda,
                            const double* B, int ldb, const double* beta, double* C, int ldc) {
  return hipblasDgemm(handle, a, b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
inline hipblasStatus_t gemm(hipblasHandle_t handle, hipblasOperation_t a, hipblasOperation_t b,
                            int m, int n, int k, const float* alpha, const float* A, int lda,
                            const float* B, int ldb, const float* beta, float* C, int ldc) {
  return hipblasSgemm(handle, a, b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

}  // namespace turbomace::hip_detail
