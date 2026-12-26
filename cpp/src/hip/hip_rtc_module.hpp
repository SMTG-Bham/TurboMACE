#pragma once
#include "hip_rtc.hpp"
#include "hip_resident.hpp"

#include <functional>
#include <map>
#include <mutex>

namespace turbomace::hip_detail::rtc {

struct DriverApi {
  decltype(&hipModuleLoadData) load = nullptr;
  decltype(&hipModuleUnload) unload = nullptr;
  decltype(&hipModuleGetFunction) function = nullptr;
  decltype(&hipModuleLaunchKernel) launch = nullptr;
  bool complete() const { return load && unload && function && launch; }
  static DriverApi native() { return {hipModuleLoadData, hipModuleUnload, hipModuleGetFunction, hipModuleLaunchKernel}; }
};

class Module {
 public:
  const int device;
  explicit Module(int owner, DriverApi driver = DriverApi::native())
      : device(owner), api_(driver), submitted_(owner) {
    if (owner < 0 || !api_.complete()) throw std::invalid_argument("invalid HIP module owner/API");
  }
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;
  ~Module() noexcept { try { reset(); } catch (...) { /* Never unload code still in flight after a failed drain. */ } }

  void load(const CodeObject& object) {
    auto lock = submitted_.lock();
    DeviceGuard guard(device);
    reset_locked();
    validate_object(object.bytes);
    hipDeviceProp_t properties{};
    check_hip(hipGetDeviceProperties(&properties, device), "hipGetDeviceProperties module");
    int runtime = 0;
    check_hip(hipRuntimeGetVersion(&runtime), "hipRuntimeGetVersion module");
    if (object.identity.target != properties.gcnArchName || object.identity.runtime_abi != runtime ||
        (object.identity.precision != "fp64" && object.identity.precision != "fp32"))
      throw std::invalid_argument("HIP code object target/precision/runtime identity mismatch");
    hipModule_t candidate = nullptr;
    const auto result = api_.load(&candidate, object.bytes.data());
    if (result != hipSuccess) {
      // Retain a partially published handle until cleanup actually succeeds.
      if (candidate) { handle_ = candidate; reset_locked(); }
      check_hip(result, "hipModuleLoadData");
    }
    if (!candidate) throw RuntimeError("HIP module loader returned a null module");
    handle_ = candidate;
    usable_ = true;
  }
  bool loaded() const { auto lock = submitted_.lock(); return usable_ && handle_; }

  // A partitioned operation must resolve every function before its first
  // write. An additive partial sum cannot be replayed through the fallback.
  void resolve(const std::string& entry) {
    auto lock = submitted_.lock();
    DeviceGuard guard(device);
    if (!usable_ || !handle_ || entry.empty() || entry.find('\0') != std::string::npos)
      throw std::invalid_argument("HIP lookup requires a loaded entry");
    resolve_locked(entry);
  }

  void launch(const std::string& entry, unsigned gx, unsigned gy, unsigned gz,
              unsigned bx, unsigned by, unsigned bz, unsigned shared_bytes,
              void** arguments, hipStream_t stream) {
    auto lock = submitted_.lock();
    DeviceGuard guard(device);
    if (!usable_ || !handle_ || entry.empty() || entry.find('\0') != std::string::npos ||
        !gx || !gy || !gz || !bx || !by || !bz)
      throw std::invalid_argument("HIP launch requires a loaded entry and positive dimensions");
    stream = submitted_.caller(reinterpret_cast<uintptr_t>(stream));
    const auto function = resolve_locked(entry);
    submitted_.wait(stream);  // Allocate completion event before any launch.
    submitted_.last_stream = stream;
    submitted_.pending = submitted_.unrecorded = true;
    try {
      check_hip(api_.launch(function, gx, gy, gz, bx, by, bz, shared_bytes, stream, arguments, nullptr),
                "hipModuleLaunchKernel");
      submitted_.record(stream);
    } catch (...) {
      submitted_.finish();  // A failed launch/record may have queued work on this actual stream.
      throw;
    }
  }
  void synchronize() {
    auto lock = submitted_.lock();
    DeviceGuard guard(device);
    submitted_.finish();
  }
  void reset() {
    auto lock = submitted_.lock();
    DeviceGuard guard(device);
    reset_locked();
  }

 private:
  DriverApi api_;
  hipModule_t handle_ = nullptr;
  bool usable_ = false;
  std::map<std::string, hipFunction_t> functions_;
  mutable ResidentState submitted_;
  hipFunction_t resolve_locked(const std::string& entry) {
    auto found = functions_.find(entry);
    if (found == functions_.end()) {
      hipFunction_t function = nullptr;
      check_hip(api_.function(&function, handle_, entry.c_str()), "hipModuleGetFunction");
      if (!function) throw RuntimeError("HIP loader returned a null function");
      found = functions_.emplace(entry, function).first;
    }
    return found->second;
  }
  void reset_locked() {
    usable_ = false;
    functions_.clear();
    submitted_.finish();
    if (handle_) check_hip(api_.unload(handle_), "hipModuleUnload");
    handle_ = nullptr;
  }
};

// This explicit seam does not enable JIT in the engine. Preparation failure
// selects the caller's existing generic implementation; report at most once per
// fallback owner even with concurrent failures. Generic errors still propagate.
class Fallback {
 public:
  explicit Fallback(std::function<void(const std::string&)> report) : report_(std::move(report)) {}
  template <class Prepare, class Generic>
  bool prepare_or_generic(Prepare&& prepare, Generic&& generic) {
    std::string diagnostic;
    try {
      prepare();
      return true;
    } catch (const std::exception& error) {
      diagnostic = error.what();
    }
    std::call_once(notice_, [&] {
      try { if (report_) report_(diagnostic); } catch (...) { /* Logging cannot disable generic recovery. */ }
    });
    generic();
    return false;
  }
 private:
  std::once_flag notice_;
  std::function<void(const std::string&)> report_;
};

}  // namespace turbomace::hip_detail::rtc
