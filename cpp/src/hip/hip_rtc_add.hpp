#pragma once
// Experimental generated node-add integration. Explicitly opt-in; no graphs.
#include "hip_rtc_identity.hpp"
#include "hip_rtc_prepare.hpp"
#include <limits>

namespace turbomace::hip_detail::rtc {

inline bool add_enabled() {
  const char* enabled = std::getenv("TM_HIP_RTC_ADD");
  const char* jit = std::getenv("TM_JIT");
  return enabled && std::string(enabled) == "1" && (!jit || std::string(jit) != "0");
}

class AddContext {
 public:
  std::shared_ptr<CompilerLibrary> compiler;
  cache::ProviderSnapshot providers;
  cache::Store store;
  std::string target;
  int runtime = 0;
  int64_t preparations = 0, cache_hits = 0, launches = 0, fallbacks = 0;
  // Inject pinned resources for host fault contracts; native callers use the
  // provider-resolving constructor below.
  AddContext(std::shared_ptr<CompilerLibrary> owner, cache::Fingerprints identities,
             cache::Store cache, std::string architecture, int abi)
      : compiler(std::move(owner)), store(std::move(cache)), target(std::move(architecture)), runtime(abi) {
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
 private:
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
  PreparedAdd(AddContext& context, int device, int64_t width, bool fp32)
      : context_(context), module_(device), width_(width), scalar_bytes_(fp32 ? 4 : 8) {
    const auto prepared = prepare_cached(context.compiler, add_request(width, fp32, context.target, context.runtime),
                                         context.providers.fingerprints, context.store, module_);
    ++context.preparations;
    context.cache_hits += prepared.cache_hit;
  }
  // False means the caller must run its existing output-overwriting generic
  // add. Any failed cleanup or unusable stream propagates instead of fallback.
  bool launch(int64_t nodes, const void* a, const void* b, void* output, hipStream_t stream,
              std::string& diagnostic) {
    if (!usable_) return false;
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
      ++context_.launches;
      return true;
    } catch (const std::exception& error) {
      diagnostic = error.what();
      module_.reset(); // Must succeed before selecting generic work.
      check_hip(hipStreamSynchronize(stream), "HIPRTC add fallback stream drain");
      usable_ = false;
      ++context_.fallbacks;
      return false;
    }
  }
 private:
  AddContext& context_;
  Module module_;
  int64_t width_;
  size_t scalar_bytes_;
  bool usable_ = true;
};

} // namespace turbomace::hip_detail::rtc
