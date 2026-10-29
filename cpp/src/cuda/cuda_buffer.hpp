#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace turbomace::cuda_detail {

inline void check_buffer_cuda(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    // A failed call also records itself as the runtime's last error; clear it so the next successful
    // call's cudaGetLastError() check does not report this (non-sticky) failure again.
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("CUDA error from ") + operation + ": " +
                             cudaGetErrorString(result));
  }
}

template <class T>
struct DeviceBuffer {
  T* p = nullptr;
  size_t n = 0;
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : p(other.p), n(other.n) {
    other.p = nullptr;
    other.n = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    std::swap(p, other.p);
    std::swap(n, other.n);
    return *this;
  }
  ~DeviceBuffer() {
    if (p) cudaFree(p);
  }
  void ensure(size_t m) {  // grow-only
    if (m <= n) return;
    const size_t max_elements = std::numeric_limits<size_t>::max() / sizeof(T);
    if (m > max_elements || m / 4 > max_elements - m)
      throw std::overflow_error("CUDA buffer allocation size exceeds size_t");
    const size_t cap = m + m / 4;
    // Release before allocating to keep growth from requiring both buffers in VRAM. The buffer gives
    // up the pointer first: if cudaFree fails the buffer is already empty, so the destructor cannot
    // free the same pointer a second time.
    T* old = std::exchange(p, nullptr);
    n = 0;
    if (old) check_buffer_cuda(cudaFree(old), "cudaFree");
    // Failed allocation must leave an empty buffer, including on a smaller retry.
    void* allocation = nullptr;
    check_buffer_cuda(cudaMalloc(&allocation, cap * sizeof(T)), "cudaMalloc");
    p = static_cast<T*>(allocation);
    n = cap;
  }
  void upload(const T* src, size_t m) {
    ensure(m);
    if (m) check_buffer_cuda(cudaMemcpy(p, src, m * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
  }
  template <class V>
  void upload(const std::vector<V>& values) {
    std::vector<T> converted(values.begin(), values.end());
    upload(converted.data(), converted.size());
  }
};

}  // namespace turbomace::cuda_detail
