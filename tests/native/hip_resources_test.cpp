#include "hip_resources.hpp"

#include <cassert>
#include <type_traits>

using namespace turbomace::hip_detail;

template <class Exception, class Function>
void expect_error(Function function) {
  bool caught = false;
  try { function(); } catch (const Exception&) { caught = true; }
  assert(caught);
}

template <class T>
void check_gemm(const BlasHandle& handle) {
  const T alpha = T(2), beta = T(0);
  const T A[] = {1, 2}, B[] = {3, 4};
  T C[] = {0, 0};
  DeviceGuard guard(handle.device);
  check_blas(gemm(handle.handle, HIPBLAS_OP_T, HIPBLAS_OP_N, 3, 5, 7,
                  &alpha, A, 11, B, 13, &beta, C, 17), "gemm");
  assert(hip_test::last_A == A && hip_test::last_B == B && hip_test::last_C == C);
  assert(hip_test::last_alpha == 2 && hip_test::last_beta == 0);
  assert(hip_test::last_a == HIPBLAS_OP_T && hip_test::last_b == HIPBLAS_OP_N);
  assert(hip_test::last_m == 3 && hip_test::last_n == 5 && hip_test::last_k == 7);
  assert(hip_test::last_lda == 11 && hip_test::last_ldb == 13 && hip_test::last_ldc == 17);
  assert(hip_test::gemm_scalar_bytes == sizeof(T));
}

int main() {
  static_assert(!std::is_copy_constructible_v<Stream> && !std::is_copy_constructible_v<BlasHandle>);
  hip_test::current_device = 2;
  {
    Stream stream(1);
    assert(hip_test::current_device == 2);
    {
      BlasHandle handle(stream);
      assert(hip_test::current_device == 2 && handle.device == 1);
      assert(handle.handle->stream == stream.handle);
      assert(handle.handle->pointer_mode == HIPBLAS_POINTER_MODE_HOST);
      assert(handle.handle->atomics_mode == HIPBLAS_ATOMICS_NOT_ALLOWED);
      check_gemm<float>(handle);
      check_gemm<double>(handle);
      assert(hip_test::current_device == 2);
      hip_test::current_device = 0;
    }
    assert(hip_test::handles.empty() && hip_test::current_device == 0);
  }
  assert(hip_test::streams.empty() && hip_test::current_device == 0);
  assert(hip_test::stream_creates == hip_test::stream_destroys);
  assert(hip_test::blas_creates == hip_test::blas_destroys);

  for (const char* operation : {"hipblasSetStream", "hipblasSetPointerMode", "hipblasSetAtomicsMode"}) {
    Stream stream(1);
    hip_test::inject_blas(operation);
    expect_error<RuntimeError>([&] { BlasHandle handle(stream); });
    assert(hip_test::handles.empty() && hip_test::current_device == 0);
  }
  {
    Stream stream(1);
    hip_test::inject_blas("hipblasCreate", HIPBLAS_STATUS_ALLOC_FAILED);
    expect_error<OutOfMemory>([&] { BlasHandle handle(stream); });
    assert(hip_test::handles.empty() && hip_test::current_device == 0);
  }
  hip_test::inject("hipStreamCreateWithFlags", hipErrorOutOfMemory);
  expect_error<OutOfMemory>([] { Stream stream(1); });
  assert(hip_test::streams.empty() && hip_test::current_device == 0);
  hip_test::inject("hipSetDevice");
  expect_error<RuntimeError>([] { Stream stream(1); });
  assert(hip_test::streams.empty() && hip_test::current_device == 0);
  {
    DeviceGuard outer(1);
    { DeviceGuard inner(3); assert(hip_test::current_device == 3); }
    assert(hip_test::current_device == 1);
  }
  assert(hip_test::current_device == 0);
  expect_error<std::invalid_argument>([] { Stream stream(-1); });
  assert(hip_test::stream_creates == hip_test::stream_destroys);
  assert(hip_test::blas_creates == hip_test::blas_destroys);
}
