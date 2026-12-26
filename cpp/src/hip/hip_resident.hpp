#pragma once

// HIP-only pointer and stream boundary. No NVIDIA helpers or implicit host staging.
#include "hip_resources.hpp"
#include <mutex>
#include <vector>

namespace turbomace::hip_detail {

struct DeviceSpan {
  uintptr_t pointer;
  size_t bytes;
};

inline DeviceSpan device_span(uintptr_t pointer, size_t bytes, size_t alignment, int device) {
  if (!bytes) return {pointer, 0};
  if (!pointer || pointer % alignment || bytes > UINTPTR_MAX - pointer)
    throw std::invalid_argument("HIP device pointer is null, misaligned or overflows");
  hipPointerAttribute_t attributes{};
  // HIP >= 6 uses .type (ROCm 6.3 is the qualified baseline).
  check_hip(hipPointerGetAttributes(&attributes, reinterpret_cast<void*>(pointer)), "hipPointerGetAttributes");
  if (attributes.type != hipMemoryTypeDevice || attributes.isManaged || attributes.device != device)
    throw std::invalid_argument("HIP pointer must name device memory on the engine's device");
  hipDeviceptr_t base = nullptr;
  size_t capacity = 0;
  check_hip(hipMemGetAddressRange(&base, &capacity, reinterpret_cast<hipDeviceptr_t>(pointer)),
            "hipMemGetAddressRange");
  const uintptr_t start = reinterpret_cast<uintptr_t>(base);
  if (pointer < start || pointer - start > capacity || bytes > capacity - (pointer - start))
    throw std::invalid_argument("HIP pointer range exceeds its device allocation");
  return {pointer, bytes};
}

inline bool overlaps(DeviceSpan a, DeviceSpan b) {
  return a.bytes && b.bytes && a.pointer < b.pointer + b.bytes && b.pointer < a.pointer + a.bytes;
}

class ResidentState {
 public:
  const int device;
  std::mutex mutex;
  hipEvent_t completion = nullptr;
  hipStream_t last_stream = nullptr;
  bool pending = false;
  bool unrecorded = false;

  explicit ResidentState(int owner) : device(owner) {}
  using Lock = std::unique_lock<std::mutex>;
  Lock lock() {
    Lock result(mutex, std::try_to_lock);
    if (!result.owns_lock()) throw std::runtime_error("one HIP engine does not support concurrent calls");
    return result;
  }
  hipStream_t caller(uintptr_t pointer) {
    auto stream = reinterpret_cast<hipStream_t>(pointer);
    hipDevice_t owner = -1;
    check_hip(hipStreamGetDevice(stream, &owner), "hipStreamGetDevice");
    if (owner != device) throw std::invalid_argument("HIP stream belongs to another device");
    return stream;
  }
  void wait(hipStream_t stream) {
    // Allocate before callers can queue engine or embedding work.
    if (!completion) check_hip(hipEventCreateWithFlags(&completion, hipEventDisableTiming), "hipEventCreateWithFlags");
    if (unrecorded) finish();
    if (pending && stream != last_stream)
      check_hip(hipStreamWaitEvent(stream, completion, 0), "hipStreamWaitEvent");
  }
  // The new stream is already ordered after the previous submission by wait().
  // Until an event is recorded or the stream drains, the old event cannot
  // establish completion, including when work throws part-way through queuing.
  void mark_unrecorded(hipStream_t stream) {
    last_stream = stream;
    pending = true;
    unrecorded = true;
  }
  void drain_failed(hipStream_t stream) {
    mark_unrecorded(stream);
    finish();  // failure keeps the stream pending for the next wait or finish
  }
  void drain_before_release(hipStream_t stream) {
    // Stack vectors and caller arrays cannot wait for the next engine call.
    // Give a transient cleanup failure one retry before unwinding the caller.
    try {
      drain_failed(stream);
    } catch (const ContextLost&) {
      throw;
    } catch (const RuntimeError&) {
      finish();
    }
  }
  void record(hipStream_t stream) {
    mark_unrecorded(stream);
    try {
      if (!completion) check_hip(hipEventCreateWithFlags(&completion, hipEventDisableTiming), "hipEventCreateWithFlags");
      check_hip(hipEventRecord(completion, stream), "hipEventRecord");
      unrecorded = false;
    } catch (...) {
      // Never fall back to an older event when recording the new submission failed.
      finish();
      throw;
    }
  }
  void finish() {
    if (pending) {
      if (unrecorded) check_hip(hipStreamSynchronize(last_stream), "hipStreamSynchronize unrecorded submission");
      else check_hip(hipEventSynchronize(completion), "hipEventSynchronize");
    }
    pending = false;
    unrecorded = false;
  }
  ~ResidentState() noexcept {
    try {
      DeviceGuard guard(device);
      try {
        finish();
      } catch (...) {
        // A transient synchronisation failure must not skip event destruction.
        // Retry the same boundary once while the owner and buffers are live.
        if (unrecorded) (void)hipStreamSynchronize(last_stream);
        else if (completion) (void)hipEventSynchronize(completion);
      }
      if (completion) (void)hipEventDestroy(completion);
    } catch (...) { /* Runtime teardown must not throw. */ }
  }
};

}  // namespace turbomace::hip_detail
