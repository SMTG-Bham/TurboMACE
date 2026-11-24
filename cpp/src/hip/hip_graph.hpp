#pragma once

#include "hip_buffer.hpp"

#include <array>
#include <cstdlib>
#include <cstdint>
#include <utility>

namespace turbomace::hip_detail {

inline bool experimental_graph_enabled() {
  static const bool enabled = [] {
    const char* opt_in = std::getenv("TM_HIP_EXPERIMENTAL_GRAPH");
    const char* graph = std::getenv("TM_GRAPH");
    return opt_in && std::string(opt_in) == "1" && !(graph && std::string(graph) == "0");
  }();
  return enabled;
}

// Experimental staged engine replay, used only by the explicit HIP opt-in.
// Generic execution does not create graph resources or use automatic thresholds.
// The key must identify every shape, schedule and device address captured by
// enqueue(stream). That callback may enqueue device work only; its stream/BLAS
// bindings must be restored by its own scope guard on both success and failure.
class GraphReplay {
 public:
  using Key = std::array<uint64_t, 17>;  // 9 canonical CUDA key fields, 7 staging addresses, epoch
  enum class Result { EagerDisabled, EagerWarmup, EagerFallback, Captured, Updated, Reinstantiated, Replayed };

  explicit GraphReplay(int device, bool enabled = false) : device_(device), enabled_(enabled) {
    if (device < 0) throw std::invalid_argument("HIP graph device index must be nonnegative");
  }
  GraphReplay(const GraphReplay&) = delete;
  GraphReplay& operator=(const GraphReplay&) = delete;
  ~GraphReplay() noexcept { release(); }

  // Call before releasing/changing captured storage. Merely retaining the old
  // executable for a later update never makes it eligible for another launch.
  void invalidate() {
    valid_ = warm_ = blocked_ = false;
    if (callback_active_) { invalidated_callback_ = true; return; }
    if (!stream_) return;
    DeviceGuard owner(device_);
    checked_runtime(hipStreamSynchronize(stream_), "hipStreamSynchronize(graph invalidation)");
  }

  bool poisoned() const noexcept { return poisoned_; }
  bool ready() const noexcept { return valid_ && !poisoned_; }
  bool callback_active() const noexcept { return callback_active_; }

  template <class Enqueue>
  Result run(const Key& key, hipStream_t user, Enqueue&& enqueue) {
    if (!enabled_) { enqueue(user); return Result::EagerDisabled; }
    if (poisoned_) throw RuntimeError("HIP graph state is unusable after a runtime failure");
    // This check is outside every recoverable preparation path: a previous
    // generic launch failure must not become a successful optional fallback.
    check_hip(hipPeekAtLastError(), "preexisting HIP error before graph replay");
    DeviceGuard owner(device_);
    if (valid_ && key == key_) {
      launch(user);
      return Result::Replayed;
    }
    valid_ = false;
    if (!warm_ || key != warm_key_) {
      blocked_ = false;
      invalidated_callback_ = false;
      invoke(enqueue, user);  // Warm BLAS/plans/allocations before attempting capture.
      if (!invalidated_callback_) { warm_key_ = key; warm_ = true; }
      return Result::EagerWarmup;
    }
    if (blocked_) { invoke(enqueue,user); return Result::EagerFallback; }
    try {
      resources();
    } catch (const RuntimeError&) {
      blocked_ = true;
      invoke(enqueue,user);  // Resource creation has enqueued no device work.
      return Result::EagerFallback;
    }
    checked_runtime(hipEventRecord(in_, user), "hipEventRecord(graph input)");
    checked_runtime(hipStreamWaitEvent(stream_, in_, 0), "hipStreamWaitEvent(graph input)");
    hipGraph_t graph = nullptr;
    struct GraphOwner {
      hipGraph_t& handle;
      ~GraphOwner() { if (handle) (void)hipGraphDestroy(handle); }
    } graph_owner{graph};
    const auto begin = hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed);
    if (begin != hipSuccess) return fallback(user, enqueue);
    try {
      invalidated_callback_ = false;
      invoke(enqueue, stream_);
    } catch (const RuntimeError&) {
      return fallback(user, enqueue);
    } catch (...) {
      if (!recover_capture()) {
        poisoned_ = true;
        throw RuntimeError("HIP graph capture cleanup failed; eager retry is unsafe");
      }
      throw;
    }
    if (invalidated_callback_) return fallback(user, enqueue);
    if (hipStreamEndCapture(stream_, &graph) != hipSuccess || !graph)
      return fallback(user, enqueue);

    bool updated = false;
    if (exec_) {
      hipGraphNode_t error_node = nullptr;
      hipGraphExecUpdateResult result = hipGraphExecUpdateError;
      const auto status = hipGraphExecUpdate(exec_, graph, &error_node, &result);
      updated = status == hipSuccess && result == hipGraphExecUpdateSuccess;
      if (!updated) (void)hipGetLastError();
    }
    Result outcome = updated ? Result::Updated : Result::Captured;
    if (!updated) {
      hipGraphExec_t replacement = nullptr;
      const auto status = hipGraphInstantiate(&replacement, graph, nullptr, nullptr, 0);
      if (status != hipSuccess || !replacement) {
        if (replacement) (void)hipGraphExecDestroy(replacement);
        return fallback(user, enqueue);
      }
      // An old executable can still have queued work. Keep its storage alive
      // until that work finishes, including on a failed topology update.
      const auto drained = hipStreamSynchronize(stream_);
      if (drained != hipSuccess) {
        (void)hipGraphExecDestroy(replacement);
        checked_runtime(drained, "hipStreamSynchronize(graph replacement)");
      }
      if (exec_) {
        outcome = Result::Reinstantiated;
        const auto destroyed = hipGraphExecDestroy(exec_);
        if (destroyed != hipSuccess) {
          (void)hipGraphExecDestroy(replacement);
          checked_runtime(destroyed, "hipGraphExecDestroy(graph replacement)");
        }
      }
      exec_ = replacement;
    }
    key_ = key;
    valid_ = true;
    launch(user);  // No eager rerun after this point: launch may have partly run.
    return outcome;
  }

 private:
  const int device_;
  const bool enabled_;
  hipStream_t stream_ = nullptr;
  hipEvent_t in_ = nullptr, out_ = nullptr;
  hipGraphExec_t exec_ = nullptr;
  Key key_{}, warm_key_{};
  bool valid_ = false, warm_ = false, blocked_ = false, poisoned_ = false;
  bool callback_active_ = false, invalidated_callback_ = false;

  template <class Enqueue>
  void invoke(Enqueue& enqueue, hipStream_t stream) {
    struct Scope {
      bool& active;
      explicit Scope(bool& value) : active(value) { active = true; }
      ~Scope() { active = false; }
    } scope(callback_active_);
    enqueue(stream);
  }

  void checked_runtime(hipError_t status, const char* operation) {
    if (status != hipSuccess) { poisoned_ = true; valid_ = false; }
    check_hip(status, operation);
  }

  void resources() {
    if (stream_) return;
    hipStream_t stream = nullptr;
    hipEvent_t in = nullptr, out = nullptr;
    try {
      check_hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreateWithFlags(graph)");
      check_hip(hipEventCreateWithFlags(&in, hipEventDisableTiming), "hipEventCreateWithFlags(graph input)");
      check_hip(hipEventCreateWithFlags(&out, hipEventDisableTiming), "hipEventCreateWithFlags(graph output)");
    } catch (...) {
      if (out) (void)hipEventDestroy(out);
      if (in) (void)hipEventDestroy(in);
      if (stream) (void)hipStreamDestroy(stream);
      throw;
    }
    stream_ = stream; in_ = in; out_ = out;
  }

  // Query only our owned stream before ending capture. A failed/invalidated
  // end can already have ended it; a second unconditional EndCapture is wrong.
  bool recover_capture() noexcept {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream_, &status) != hipSuccess) return false;
    if (status != hipStreamCaptureStatusNone) {
      hipGraph_t abandoned = nullptr;
      (void)hipStreamEndCapture(stream_, &abandoned);
      if (abandoned) (void)hipGraphDestroy(abandoned);
      if (hipStreamIsCapturing(stream_, &status) != hipSuccess || status != hipStreamCaptureStatusNone)
        return false;
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) return false;
    return true;
  }

  template <class Enqueue>
  Result fallback(hipStream_t user, Enqueue& enqueue) {
    valid_ = false;
    blocked_ = true;
    if (!recover_capture()) {
      poisoned_ = true;
      throw RuntimeError("HIP graph capture cleanup failed; eager retry is unsafe");
    }
    (void)hipGetLastError();  // Clear only the failure from this rejected capture.
    invoke(enqueue, user);
    return Result::EagerFallback;
  }

  void launch(hipStream_t user) {
    checked_runtime(hipEventRecord(in_, user), "hipEventRecord(graph replay input)");
    checked_runtime(hipStreamWaitEvent(stream_, in_, 0), "hipStreamWaitEvent(graph replay input)");
    checked_runtime(hipGraphLaunch(exec_, stream_), "hipGraphLaunch");
    checked_runtime(hipEventRecord(out_, stream_), "hipEventRecord(graph replay output)");
    checked_runtime(hipStreamWaitEvent(user, out_, 0), "hipStreamWaitEvent(graph replay output)");
  }

  void release() noexcept {
    if (!stream_) return;
    try {
      DeviceGuard owner(device_);
      // Fail closed rather than free resources on an unknown/capturing stream
      // or under the wrong device after runtime teardown has failed.
      if (!recover_capture()) return;
      if (exec_) (void)hipGraphExecDestroy(exec_);
      if (out_) (void)hipEventDestroy(out_);
      if (in_) (void)hipEventDestroy(in_);
      (void)hipStreamDestroy(stream_);
    } catch (...) { /* Destruction after a runtime failure must not throw. */ }
  }
};

}  // namespace turbomace::hip_detail
