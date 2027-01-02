#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace turbomace::cuda_detail {

// A failed CUDA runtime or cuBLAS call. The engine rolls its state back on every failure; only a lost context
// (ContextLost, or CUDA still failing after the rollback) makes it unusable.
struct RuntimeError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// A failed device allocation. It is not sticky, so the engine resets its cached state and stays usable
// (relax/md and torch-sim back off to smaller batches) instead of failing closed.
struct OutOfMemory : RuntimeError {
  using RuntimeError::RuntimeError;
};
// A sticky error: the CUDA context of the whole process is lost (every later CUDA call returns the same error) and
// only a new process recovers. cudaDeviceReset would destroy every allocation of the process, the caller's too.
struct ContextLost : RuntimeError {
  using RuntimeError::RuntimeError;
};

// The errors that leave the process's CUDA context unusable ("the process must be terminated and relaunched" in
// driver_types.h): kernel faults, ECC/NVLink failures, a terminated MPS client. Numeric, so that codes newer than the
// toolkit in use (226 contained, 721 tensor memory leak) need no #if.
inline bool is_sticky(cudaError_t code) noexcept {
  switch (int(code)) {
    case 214:  // cudaErrorECCUncorrectable
    case 220:  // cudaErrorNvlinkUncorrectable
    case 226:  // cudaErrorContained
    case 700:  // cudaErrorIllegalAddress
    case 702:  // cudaErrorLaunchTimeout
    case 709:  // cudaErrorContextIsDestroyed
    case 710:  // cudaErrorAssert
    case 714:  // cudaErrorHardwareStackError
    case 715:  // cudaErrorIllegalInstruction
    case 716:  // cudaErrorMisalignedAddress
    case 717:  // cudaErrorInvalidAddressSpace
    case 718:  // cudaErrorInvalidPc
    case 719:  // cudaErrorLaunchFailure
    case 721:  // cudaErrorTensorMemoryLeak
    case 810:  // cudaErrorMpsClientTerminated
    case 911:  // cudaErrorExternalDevice
      return true;
    default:
      return false;
  }
}

[[noreturn]] inline void throw_cuda_error(cudaError_t result, const std::string& message) {
  // A failed call also records itself as the runtime's last error; clear it so the next successful
  // call's cudaGetLastError() check does not report this (non-sticky) failure again.
  (void)cudaGetLastError();
  if (result == cudaErrorMemoryAllocation) throw OutOfMemory(message);
  if (is_sticky(result)) throw ContextLost(message);
  throw RuntimeError(message);
}

inline void check_buffer_cuda(cudaError_t result, const char* operation) {
  if (result != cudaSuccess)
    throw_cuda_error(result, std::string("CUDA error from ") + operation + ": " + cudaGetErrorString(result));
}

// The process-wide allocator of the engines' device buffers: cudaMalloc/cudaFree unless set, e.g. to PyTorch's
// caching allocator (turbomace.set_cuda_allocator), so the engine and torch share one pool. alloc returns nullptr when
// it cannot allocate (reported as out of memory). A buffer frees its block with the free function that was set when it
// was allocated, so the allocator can change between calls; it synchronizes the device first, as cudaFree does, so
// the block can be handed out again at once.
struct DeviceAllocator {
  void* (*alloc)(size_t bytes) = nullptr;
  void (*free)(void* p) = nullptr;
};
inline DeviceAllocator& device_allocator() {
  static DeviceAllocator a;
  return a;
}

template <class T>
struct DeviceBuffer {
  T* p = nullptr;
  size_t n = 0;
  void (*ext_free)(void*) = nullptr;  // the block came from device_allocator(): its free function (else cudaFree)
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : p(other.p), n(other.n), ext_free(other.ext_free) {
    other.p = nullptr;
    other.n = 0;
    other.ext_free = nullptr;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    std::swap(p, other.p);
    std::swap(n, other.n);
    std::swap(ext_free, other.ext_free);
    return *this;
  }
  ~DeviceBuffer() {
    if (!p) return;
    if (ext_free) {
      cudaDeviceSynchronize();
      ext_free(p);
    } else {
      cudaFree(p);
    }
  }
  void ensure(size_t m) {  // grow-only
    if (m <= n) return;
    const size_t max_elements = std::numeric_limits<size_t>::max() / sizeof(T);
    if (m > max_elements || m / 4 > max_elements - m)
      throw std::overflow_error("CUDA buffer allocation size exceeds size_t");
    // 25% headroom for growth, at most 512 KiB up to 16 MiB and about 3% above: a large buffer would otherwise carry
    // much slack for nothing (neighbour counts drift by far less than 3% between rebuilds)
    const size_t cap = m + std::max(m / 32, std::min(m / 4, (size_t(1) << 19) / sizeof(T)));
    // Release before allocating to keep growth from requiring both buffers in VRAM. The buffer gives
    // up the pointer first: if cudaFree fails the buffer is already empty, so the destructor cannot
    // free the same pointer a second time.
    give_back();
    // Failed allocation must leave an empty buffer, including on a smaller retry.
    p = static_cast<T*>(take(cap * sizeof(T)));
    n = cap;
  }
  void ensure_exact(size_t m) {  // grow-only like ensure, but to exactly m elements (no headroom)
    if (m <= n) return;
    if (m > std::numeric_limits<size_t>::max() / sizeof(T))
      throw std::overflow_error("CUDA buffer allocation size exceeds size_t");
    give_back();
    p = static_cast<T*>(take(m * sizeof(T)));
    n = m;
  }
  // Free the block (the buffer gives up the pointer first: if the free fails, the destructor cannot free it again).
  void give_back() {
    T* old = std::exchange(p, nullptr);
    n = 0;
    void (*f)(void*) = std::exchange(ext_free, nullptr);
    if (!old) return;
    if (f) {
      check_buffer_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
      f(old);
    } else {
      check_buffer_cuda(cudaFree(old), "cudaFree");
    }
  }
  void* take(size_t bytes) {
    const DeviceAllocator a = device_allocator();
    if (a.alloc && a.free) {
      void* q = a.alloc(bytes);
      if (!q)
        throw OutOfMemory("CUDA error from the device allocator: out of memory allocating " + std::to_string(bytes) +
                          " bytes");
      ext_free = a.free;
      return q;
    }
    void* allocation = nullptr;
    check_buffer_cuda(cudaMalloc(&allocation, bytes), "cudaMalloc");
    return allocation;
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
