#pragma once
// Experimental generated node-add integration. Explicitly opt-in; no graphs.
#include "hip_rtc_identity.hpp"
#include "hip_rtc_prepare.hpp"
#include <future>
#include <limits>
#include <map>
#include <mutex>

namespace turbomace::hip_detail::rtc {

inline bool add_enabled() {
  const char* enabled = std::getenv("TM_HIP_RTC_ADD");
  const char* jit = std::getenv("TM_JIT");
  return enabled && std::string(enabled) == "1" && (!jit || std::string(jit) != "0");
}

inline void check_prior_error() {
  // HIP's last error belongs to the caller thread. Check before even a device
  // guard/lookup can clear an earlier generic-kernel failure on older runtimes.
  // This boundary is outside optional recovery: prior work is not ours to hide.
  check_hip(hipGetLastError(), "HIPRTC add prior HIP error");
}

class AddContext {
 public:
  std::shared_ptr<CompilerLibrary> compiler;
  cache::ProviderSnapshot providers;
  cache::Store store;
  std::string target;
  int runtime = 0;
  std::atomic<int64_t> preparations{0}, cache_hits{0}, launches{0}, fallbacks{0}, memory_hits{0};
  // Inject pinned resources for host fault contracts; native callers use the
  // provider-resolving constructor below.
  AddContext(std::shared_ptr<CompilerLibrary> owner, cache::Fingerprints identities,
             cache::Store cache, std::string architecture, int abi, size_t code_budget = size_t(32) << 20)
      : compiler(std::move(owner)), store(std::move(cache)), target(std::move(architecture)), runtime(abi),
        code_budget_(code_budget) {
    identities.validate(); providers.fingerprints = std::move(identities);
  }
  explicit AddContext(int device) : store(cache_root()) {
    const char* path = std::getenv("TM_HIP_RTC_LIBRARY");
    if (!path || !*path) throw std::invalid_argument("TM_HIP_RTC_LIBRARY requires an absolute HIPRTC provider path");
    compiler = CompilerLibrary::open(path);
    DeviceGuard guard(device);
    hipDeviceProp_t properties{};
    check_hip(hipGetDeviceProperties(&properties, device), "HIPRTC add device properties");
    target = properties.gcnArchName;
    check_hip(hipRuntimeGetVersion(&runtime), "HIPRTC add runtime version");
    providers = cache::provider_snapshot(compiler, reinterpret_cast<void*>(&hipRuntimeGetVersion));
  }
  using Object = std::shared_ptr<const cache::Prepared>;
  // One producer per admitted complete request key, even with disk caching off.
  // No worker/raw owner pointer is retained. Synchronous callers keep their
  // context alive, and PreparedAdd owns it through the module's last drain.
  Object prepare(const Request& request, const Object& stale = {}) {
    if (!compiler) throw std::invalid_argument("HIPRTC compiler is unavailable");
    int major = 0, minor = 0;
    check(*compiler, compiler->api.version(&major, &minor), "add cache compiler version");
    const auto key = cache::key(request, major, minor, providers.fingerprints).hex();
    std::shared_future<Object> future;
    std::shared_ptr<std::promise<Object>> producer;
    bool retained_entry = false;
    {
      std::lock_guard lock(mutex_);
      auto found = objects_.find(key);
      // Concurrent stale-driver rejections invalidate only the exact object
      // they observed, never a replacement already compiling or published.
      if (stale && found != objects_.end() &&
          found->second.future.wait_for(std::chrono::seconds(0)) == std::future_status::ready &&
          found->second.future.get() == stale) {
        retained_bytes_ -= found->second.bytes;
        objects_.erase(found); found = objects_.end();
      }
      if (found != objects_.end()) {
        future = found->second.future; ++memory_hits;
      } else {
        producer = std::make_shared<std::promise<Object>>();
        future = producer->get_future().share();
        if (objects_.size() < maximum_entries) {
          objects_.emplace(key, Entry{future, 0}); retained_entry = true;
        }
      }
    }
    if (!producer) return future.get();
    std::exception_ptr failure;
    bool memoize_failure = false;
    try {
      auto object = std::make_shared<const cache::Prepared>(
          cache::compile_cached(compiler, request, providers.fingerprints, store, bool(stale)));
      if (retained_entry) {
        std::lock_guard lock(mutex_);
        const size_t bytes = object->object.bytes.size();
        if (bytes <= code_budget_ - retained_bytes_) {
          objects_.at(key).bytes = bytes; retained_bytes_ += bytes;
        } else objects_.erase(key); // Result still belongs to the current waiters.
      }
      producer->set_value(std::move(object));
    } catch (const std::bad_alloc&) {
      // Pressure is transient: preserve its type and allow a later retry.
      failure = std::current_exception();
    } catch (const OutOfMemory&) {
      failure = std::current_exception();
    } catch (const std::exception& error) {
      // Bound failed-entry diagnostics as well as entry count. All waiters see
      // the same failure, without recompiling every add in a broken model.
      // Diagnostic allocation can itself fail. Capture that pressure explicitly
      // instead of abandoning the promise and memoizing a broken future.
      try {
        throw std::runtime_error(std::string("HIPRTC add preparation failed: ") +
            std::string(error.what(), std::min(std::strlen(error.what()), size_t(4096))));
      } catch (const std::bad_alloc&) {
        failure = std::current_exception();
      } catch (const OutOfMemory&) {
        failure = std::current_exception();
      } catch (...) {
        failure = std::current_exception(); memoize_failure = true;
      }
    } catch (...) {
      failure = std::current_exception();
    }
    if (failure) {
      if (retained_entry && !memoize_failure) {
        std::lock_guard lock(mutex_); objects_.erase(key);
      }
      producer->set_exception(failure);
    }
    return future.get();
  }
  size_t retained_code_bytes() const { std::lock_guard lock(mutex_); return retained_bytes_; }
 private:
  struct Entry { std::shared_future<Object> future; size_t bytes; };
  static constexpr size_t maximum_entries = 1024;
  mutable std::mutex mutex_;
  std::map<std::string, Entry> objects_;
  size_t code_budget_ = size_t(32) << 20, retained_bytes_ = 0;
  static std::filesystem::path cache_root() {
    const char* path = std::getenv("TM_HIP_RTC_CACHE");
    if (!path || !*path) return {}; // Explicit preparation without persistent storage.
    const std::filesystem::path root(path);
    if (!root.is_absolute()) throw std::invalid_argument("TM_HIP_RTC_CACHE must be absolute");
    return root;
  }
};

inline Request add_request(int64_t width, bool fp32, const std::string& target, int runtime) {
  if (width <= 0 || width > (int64_t(1) << 30)) throw std::invalid_argument("invalid HIPRTC add feature width");
  const std::string scalar = fp32 ? "float" : "double";
  return {"extern \"C\" __global__ void tm_add(long long nodes, const " + scalar + "* a, const " + scalar +
          "* b, " + scalar + "* output) {\n"
          " const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
          " if (i < nodes * " + std::to_string(width) + "LL) output[i] = a[i] + b[i];\n}\n",
          "turbomace_add_w" + std::to_string(width) + ".hip", target, fp32 ? "fp32" : "fp64", {}, runtime};
}

class PreparedAdd {
 public:
  PreparedAdd(std::shared_ptr<AddContext> context, int device, int64_t width, bool fp32)
      : context_(context), module_(device), width_(width), scalar_bytes_(fp32 ? 4 : 8) {
    if (!context_) throw std::invalid_argument("HIPRTC add context is unavailable");
    const auto request = add_request(width, fp32, context_->target, context_->runtime);
    auto prepared = context_->prepare(request);
    try { module_.load(prepared->object); }
    catch (const OutOfMemory&) { throw; }
    catch (const std::exception&) {
      if (!prepared->from_cache) throw;
      module_.reset(); // A failed cleanup must not trigger recompilation.
      prepared = context_->prepare(request, prepared);
      module_.load(prepared->object); // Refresh exactly once.
    }
    ++context_->preparations;
    context_->cache_hits += prepared->from_cache;
  }
  // False means the caller must run its existing output-overwriting generic
  // add. Any failed cleanup or unusable stream propagates instead of fallback.
  bool launch(int64_t nodes, const void* a, const void* b, void* output, hipStream_t stream,
              std::string& diagnostic) {
    if (!usable_) return false;
    check_prior_error();
    if (nodes < 0 || nodes > std::numeric_limits<int64_t>::max() / width_)
      throw std::overflow_error("HIPRTC add size overflow");
    const int64_t count = nodes * width_;
    if (!count) return true;
    if (uint64_t(count) > std::numeric_limits<size_t>::max() / scalar_bytes_)
      throw std::overflow_error("HIPRTC add byte size overflow");
    const size_t bytes = size_t(count) * scalar_bytes_;
    auto overlap = [bytes](const void* left, const void* right) {
      const auto x = reinterpret_cast<uintptr_t>(left), y = reinterpret_cast<uintptr_t>(right);
      return x <= y ? y - x < bytes : x - y < bytes;
    };
    // A failed in-place kernel could damage its input before generic recovery.
    if (overlap(output, a) || overlap(output, b)) return false;
    const uint64_t blocks = (uint64_t(count) + 255) / 256;
    if (blocks > std::numeric_limits<unsigned>::max()) return false;
    DeviceGuard guard(module_.device);
    hipDevice_t owner = -1;
    check_hip(hipStreamGetDevice(stream, &owner), "HIPRTC add caller stream");
    if (owner != module_.device) throw std::invalid_argument("HIPRTC add stream belongs to another device");
    void* arguments[] = {&nodes, &a, &b, &output};
    try {
      module_.launch("tm_add", unsigned(blocks), 1, 1, 256, 1, 1, 0, arguments, stream);
      ++context_->launches;
      return true;
    } catch (const std::exception& error) {
      diagnostic = error.what();
      module_.reset(); // Must succeed before selecting generic work.
      check_hip(hipStreamSynchronize(stream), "HIPRTC add fallback stream drain");
      usable_ = false;
      ++context_->fallbacks;
      return false;
    }
  }
 private:
  std::shared_ptr<AddContext> context_;
  Module module_;
  int64_t width_;
  size_t scalar_bytes_;
  bool usable_ = true;
};

} // namespace turbomace::hip_detail::rtc
