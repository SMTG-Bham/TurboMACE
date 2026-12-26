#pragma once
// Shared, opt-in HIPRTC code preparation and bounded in-memory cache.
#include "hip_rtc_identity.hpp"
#include "hip_rtc_prepare.hpp"
#include <future>
#include <limits>
#include <map>
#include <mutex>

namespace turbomace::hip_detail::rtc {

inline void check_prior_error() {
  // HIP's last error belongs to the caller thread. Check before even a device
  // guard/lookup can clear an earlier generic-kernel failure on older runtimes.
  // This boundary is outside optional recovery: prior work is not ours to hide.
  check_hip(hipGetLastError(), "HIPRTC prior HIP error");
}

class ProgramContext {
 public:
  std::shared_ptr<CompilerLibrary> compiler;
  cache::ProviderSnapshot providers;
  cache::Store store;
  std::string target;
  int runtime = 0;
  std::atomic<int64_t> preparations{0}, cache_hits{0}, launches{0}, fallbacks{0}, memory_hits{0};
  // Inject pinned resources for host fault contracts; native callers use the
  // provider-resolving constructor below.
  ProgramContext(std::shared_ptr<CompilerLibrary> owner, cache::Fingerprints identities,
             cache::Store cache, std::string architecture, int abi, size_t code_budget = size_t(32) << 20)
      : compiler(std::move(owner)), store(std::move(cache)), target(std::move(architecture)), runtime(abi),
        code_budget_(code_budget) {
    identities.validate(); providers.fingerprints = std::move(identities);
  }
  explicit ProgramContext(int device) : store(cache_root()) {
    const char* path = std::getenv("TM_HIP_RTC_LIBRARY");
    if (!path || !*path) throw std::invalid_argument("TM_HIP_RTC_LIBRARY requires an absolute HIPRTC provider path");
    compiler = CompilerLibrary::open(path);
    DeviceGuard guard(device);
    hipDeviceProp_t properties{};
    check_hip(hipGetDeviceProperties(&properties, device), "HIPRTC device properties");
    target = properties.gcnArchName;
    check_hip(hipRuntimeGetVersion(&runtime), "HIPRTC runtime version");
    providers = cache::provider_snapshot(compiler, reinterpret_cast<void*>(&hipRuntimeGetVersion));
  }
  using Object = std::shared_ptr<const cache::Prepared>;
  // One producer per admitted complete request key, even with disk caching off.
  // No worker/raw owner pointer is retained. Synchronous callers keep their
  // context alive, and PreparedAdd owns it through the module's last drain.
  Object prepare(const Request& request, const Object& stale = {}) {
    if (!compiler) throw std::invalid_argument("HIPRTC compiler is unavailable");
    int major = 0, minor = 0;
    check(*compiler, compiler->api.version(&major, &minor), "cache compiler version");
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
        throw std::runtime_error(std::string("HIPRTC preparation failed: ") +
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

inline bool enabled(const char* option) {
  const char* value = std::getenv(option);
  const char* jit = std::getenv("TM_JIT");
  return value && std::string(value) == "1" && (!jit || std::string(jit) != "0");
}

// Only refresh a rejected disk image. Do not turn memory pressure or a
// failed module drain into another compilation.
inline void load_program(ProgramContext& context, Module& module, const Request& request,
                         const std::string& entry = {}) {
  auto prepared = context.prepare(request);
  auto load = [&] {
    module.load(prepared->object);
    if (!entry.empty()) module.resolve(entry);
  };
  try { load(); }
  catch (const ContextLost&) { throw; }
  catch (const OutOfMemory&) { throw; }
  catch (const std::bad_alloc&) { throw; }
  catch (const std::exception&) {
    if (!prepared->from_cache) throw;
    module.reset();
    prepared = context.prepare(request, prepared);
    load();
  }
  ++context.preparations;
  context.cache_hits += prepared->from_cache;
}

}  // namespace turbomace::hip_detail::rtc
