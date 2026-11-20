#pragma once

#include <atomic>

namespace turbomace::hip_detail {

// Lifecycle compatibility for the shared generic engine. This shim owns no
// compiler/cache/worker/module or submit method: retained NVIDIA compilation
// calls fail at compile time. Experimental native HIPRTC add owns separate,
// explicitly opt-in resources and does not change this default lifecycle.
class NvrtcPrefetch {
 public:
  static NvrtcPrefetch& get() {
    static NvrtcPrefetch disabled;
    return disabled;
  }
  static constexpr int threads() { return 0; }
  static const void*& current_owner() {
    thread_local const void* owner = nullptr;
    return owner;
  }
  static std::atomic<int>& live_engines() {
    static std::atomic<int> count{0};
    return count;
  }
  void drop(const void*) noexcept {}
  void drain() noexcept {}
  void flush() noexcept {}
};

}  // namespace turbomace::hip_detail
