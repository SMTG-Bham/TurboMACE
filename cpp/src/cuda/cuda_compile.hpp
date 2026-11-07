#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "cuda_kernel_cache.hpp"
#include "cuda_resources.hpp"
#include "turbomace/env.hpp"

namespace turbomace::cuda_detail {

struct NvrtcHeader {
  const char* name;
  const char* source;
};

// The NVRTC options of every TurboMACE program (part of the cache key).
struct NvrtcOptions {
  const char* v[3];
  explicit NvrtcOptions(const std::string& architecture) : v{architecture.c_str(), "--std=c++17", "-default-device"} {}
  static constexpr int n = 3;
};

inline kernel_cache::Key nvrtc_cache_key(const std::string& source, const char* name, const std::string& architecture,
                                         const NvrtcHeader* header) {
  const NvrtcOptions opt(architecture);
  return kernel_cache::make_key(source, name, header ? &header->name : nullptr, header ? &header->source : nullptr,
                                header ? 1 : 0, opt.v, NvrtcOptions::n);
}

// Process-wide counters of the cubin cache (read by tests through _core._kernel_cache_stats).
enum KernelCacheCounter { kc_hits, kc_compiles, kc_stores, kc_reloads, kc_count };
inline std::atomic<long>& kernel_cache_counter(int i) {
  static std::atomic<long> c[kc_count];
  return c[i];
}

// Compile `source` to a cubin for `architecture`, through the on-disk cache (cuda_kernel_cache.hpp). `cached`
// (optional) tells whether the cubin came from the cache; a caller whose cuModuleLoadData rejects a cached cubin
// calls again with `refresh` (skip the cache read, compile and overwrite the entry).
//
// Compilation is independent of the calling thread's CUDA context. In
// particular, Symcon compiles parts concurrently and loads all resulting
// modules later on the engine thread, only after every part has succeeded.
inline bool compile_nvrtc(const std::string& source, const char* name, const std::string& architecture,
                          std::vector<char>& cubin, const char* diagnostic_name,
                          const NvrtcHeader* header = nullptr, bool* cached = nullptr, bool refresh = false) {
  const auto t0 = std::chrono::steady_clock::now();
  const bool profile = env_flag("TM_PROFILE");
  auto report = [&](const char* how) {
    if (profile)
      fprintf(stderr, "nvrtc %-18s %9.3f ms  %s (%zu bytes of source)\n", diagnostic_name,
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), how,
              source.size());
  };
  if (cached) *cached = false;
  const kernel_cache::Key key = nvrtc_cache_key(source, name, architecture, header);
  if (!refresh && kernel_cache::load(key, cubin)) {
    kernel_cache_counter(kc_hits)++;
    if (cached) *cached = true;
    report("cache hit");
    return true;
  }
  const NvrtcOptions opt(architecture);
  NvrtcProgram program;
  if (nvrtcCreateProgram(&program.handle, source.c_str(), name, header ? 1 : 0,
                         header ? &header->source : nullptr, header ? &header->name : nullptr) != NVRTC_SUCCESS)
    return false;
  if (nvrtcCompileProgram(program, NvrtcOptions::n, opt.v) != NVRTC_SUCCESS) {
    size_t size = 0;
    nvrtcGetProgramLogSize(program, &size);
    std::string log(size, '\0');
    nvrtcGetProgramLog(program, log.data());
    fprintf(stderr, "turbomace: NVRTC %s failed (using the generic kernel):\n%s\n", diagnostic_name, log.c_str());
    return false;
  }
  size_t size = 0;
  nvrtcGetCUBINSize(program, &size);
  cubin.resize(size);
  nvrtcGetCUBIN(program, cubin.data());
  kernel_cache_counter(kc_compiles)++;
  if (kernel_cache::store(key, cubin)) kernel_cache_counter(kc_stores)++;
  report(refresh ? "compiled (cached cubin did not load)" : "compiled");
  return true;
}

// Compile (or fetch) and load: `load(cubin)` loads the module and its functions and returns true when they are
// ready. A cached cubin that does not load is recompiled once and its cache entry overwritten.
template <class Load>
bool compile_and_load(const std::string& source, const char* name, const std::string& architecture,
                      const char* diagnostic_name, const NvrtcHeader* header, Load&& load) {
  std::vector<char> cubin;
  bool cached = false;
  if (!compile_nvrtc(source, name, architecture, cubin, diagnostic_name, header, &cached)) return false;
  if (load(cubin)) return true;
  if (!cached) return false;
  kernel_cache_counter(kc_reloads)++;
  kernel_cache::debug("cached cubin did not load, recompiling", diagnostic_name);
  return compile_nvrtc(source, name, architecture, cubin, diagnostic_name, header, nullptr, true) && load(cubin);
}

}  // namespace turbomace::cuda_detail
