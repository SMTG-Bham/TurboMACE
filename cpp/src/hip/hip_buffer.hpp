#pragma once

#include <hip/hip_runtime.h>
#include "hip_errors.hpp"
#include "hip_memory.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace turbomace::hip_detail {

// The kernel-fault errors after which the context is lost, as cuda_detail::is_sticky (HIP keeps CUDA's numbers for
// them: 214 ECC, 700 illegal address, 702 launch timeout, 709 context destroyed, 710 assert, 719 launch failure).
inline bool is_sticky(hipError_t result) noexcept {
  switch (int(result)) {
    case 214:
    case 700:
    case 702:
    case 709:
    case 710:
    case 719:
      return true;
    default:
      return false;
  }
}

[[noreturn]] inline void throw_hip_error(hipError_t result, const std::string& message) {
  (void)hipGetLastError();
  if (result == hipErrorOutOfMemory) throw OutOfMemory(message);
  if (is_sticky(result)) throw ContextLost(message);
  throw RuntimeError(message);
}

inline void check_hip(hipError_t result, const char* operation) {
  if (result == hipSuccess) return;
  // Do not leave a non-sticky allocation failure behind as the next launch's error.
  (void)hipGetLastError();
  const std::string message = std::string("HIP error from ") + operation + ": " + hipGetErrorString(result);
  if (result == hipErrorOutOfMemory) throw OutOfMemory(message);
  if (is_sticky(result)) throw ContextLost(message);
  throw RuntimeError(message);
}

// A native call may run while PyTorch (or another engine) has a different device selected.
// Keep device selection local to that call and restore it even when the call throws.
class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    if (device < 0) throw std::invalid_argument("HIP device index must be nonnegative");
    check_hip(hipGetDevice(&previous_), "hipGetDevice");
    if (device != previous_) {
      check_hip(hipSetDevice(device), "hipSetDevice");
      changed_ = true;
    }
  }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;
  ~DeviceGuard() noexcept {
    if (changed_) (void)hipSetDevice(previous_);
  }

 private:
  int previous_ = -1;
  bool changed_ = false;
};

template <class T>
struct DeviceBuffer {
  T* p = nullptr;
  size_t n = 0;
  int device = -1;

  DeviceBuffer() = default;
  explicit DeviceBuffer(int owner) : device(owner) {
    if (owner < 0) throw std::invalid_argument("HIP device index must be nonnegative");
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept { swap(other); }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    swap(other);
    return *this;
  }
  ~DeviceBuffer() noexcept {
    try { release(); } catch (...) { /* Runtime teardown must not throw from destruction. */ }
  }

  void swap(DeviceBuffer& other) noexcept {
    std::swap(p, other.p);
    std::swap(n, other.n);
    std::swap(device, other.device);
  }
  size_t bytes() const noexcept { return n * sizeof(T); }

  void ensure(size_t count) {
    if (count <= n) return;
    const size_t maximum = std::numeric_limits<size_t>::max() / sizeof(T);
    if (count > maximum) throw std::overflow_error("HIP buffer allocation size exceeds size_t");
    // Match CUDA's grow-only capacity policy: 25% slack, at most 512 KiB up to 16 MiB and 1/32 above.
    const size_t extra = std::max(count / 32, std::min(count / 4, (size_t(1) << 19) / sizeof(T)));
    if (extra > maximum - count) throw std::overflow_error("HIP buffer allocation size exceeds size_t");
    allocate(count + extra);
  }
  void ensure_exact(size_t count) {
    if (count <= n) return;
    if (count > std::numeric_limits<size_t>::max() / sizeof(T))
      throw std::overflow_error("HIP buffer allocation size exceeds size_t");
    allocate(count);
  }
  void release() {
    if (!p) { n = 0; return; }
    DeviceGuard guard(device);
    // Once on the owning device, relinquish ownership before the fallible free so
    // cleanup cannot free twice. A failed device switch leaves ownership intact.
    T* old = std::exchange(p, nullptr);
    const size_t old_bytes = n * sizeof(T);
    n = 0;
    check_hip(hipFree(old), "hipFree");
    memory_detail::freed(device, old_bytes);
  }
  void upload(const T* source, size_t count) {
    if (count && !source) throw std::invalid_argument("HIP upload source must not be null");
    ensure(count);
    if (!count) return;
    DeviceGuard guard(device);
    check_hip(hipMemcpy(p, source, count * sizeof(T), hipMemcpyHostToDevice), "hipMemcpy");
  }
  template <class V>
  void upload(const std::vector<V>& values) {
    const std::vector<T> converted(values.begin(), values.end());
    upload(converted.data(), converted.size());
  }
  void download(T* destination, size_t count) const {
    if (count > n) throw std::out_of_range("HIP download exceeds buffer capacity");
    if (!count) return;
    if (!destination) throw std::invalid_argument("HIP download destination must not be null");
    DeviceGuard guard(device);
    check_hip(hipMemcpy(destination, p, count * sizeof(T), hipMemcpyDeviceToHost), "hipMemcpy");
  }

 private:
  void allocate(size_t capacity) {
    if (device < 0) check_hip(hipGetDevice(&device), "hipGetDevice");
    DeviceGuard guard(device);
    // Any host allocation needed by accounting must happen before acquiring a
    // device allocation or relinquishing the current buffer.
    memory_detail::prepare(device);
    // Free before growing: a large graph must not temporarily need both capacities.
    T* old = std::exchange(p, nullptr);
    const size_t old_bytes = n * sizeof(T);
    n = 0;
    if (old) {
      check_hip(hipFree(old), "hipFree");
      memory_detail::freed(device, old_bytes);
    }
    void* allocation = nullptr;
    check_hip(hipMalloc(&allocation, capacity * sizeof(T)), "hipMalloc");
    p = static_cast<T*>(allocation);
    n = capacity;
    memory_detail::allocated(device, capacity * sizeof(T));
  }
};

}  // namespace turbomace::hip_detail
