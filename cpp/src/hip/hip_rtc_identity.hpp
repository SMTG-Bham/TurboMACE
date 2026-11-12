#pragma once
// Linux-only, optional preparation identity. Never included by the generic engine.
#include "hip_rtc_cache.hpp"
#include <link.h>
#include <exception>
#include <set>

namespace turbomace::hip_detail::rtc::cache {

inline std::filesystem::path symbol_provider(void* symbol) {
  Dl_info information{};
  if (!symbol || !dladdr(symbol, &information) || !information.dli_fname)
    throw std::runtime_error("cannot identify loaded HIP provider symbol");
  return std::filesystem::canonical(information.dli_fname);
}

struct ProviderFile { std::string path, sha256; };
struct ProviderSnapshot {
  Fingerprints fingerprints;
  std::string compiler, comgr, runtime, build;
  std::vector<ProviderFile> files;
};

// Conservative process closure: hash every file-backed loaded ELF, including the
// executable and loader. Extra entries pin compiler inputs outside DSOs (for
// example separately installed device libraries or a build provenance report).
// Snapshot once during preparation, never in an inference hot path. Callers must
// supply every non-DSO compiler input; this is not a filesystem sandbox.
inline ProviderSnapshot provider_snapshot(const std::shared_ptr<CompilerLibrary>& compiler,
                                         void* runtime_symbol,
                                         const std::vector<std::filesystem::path>& extra_inputs = {}) {
  if (!compiler) throw std::invalid_argument("HIPRTC compiler is unavailable");
  ProviderSnapshot result;
  result.compiler = symbol_provider(reinterpret_cast<void*>(compiler->api.compile)).string();
  if (result.compiler != compiler->provider)
    throw std::invalid_argument("HIPRTC compile symbol does not belong to the pinned provider");
  result.comgr = symbol_provider(compiler->symbol("amd_comgr_get_version")).string();
  result.runtime = symbol_provider(runtime_symbol).string();
  result.build = std::filesystem::canonical("/proc/self/exe").string();
  struct Loaded {
    std::set<std::filesystem::path> paths;
    std::exception_ptr failure;
  } loaded;
  // Exceptions must not cross the C loader callback. The VDSO is kernel-owned,
  // has no file payload, and is not a compiler input.
  dl_iterate_phdr([](dl_phdr_info* info, size_t, void* context) {
    auto& state = *static_cast<Loaded*>(context);
    try {
      const std::string name = info->dlpi_name ? info->dlpi_name : "";
      if (name.empty()) state.paths.insert(std::filesystem::canonical("/proc/self/exe"));
      else if (name != "linux-vdso.so.1") state.paths.insert(std::filesystem::canonical(name));
      return 0;
    } catch (...) { state.failure = std::current_exception(); return 1; }
  }, &loaded);
  if (loaded.failure) std::rethrow_exception(loaded.failure);
  for (const auto& input : extra_inputs) {
    if (!input.is_absolute()) throw std::invalid_argument("HIP identity input must be absolute");
    loaded.paths.insert(std::filesystem::canonical(input));
  }
  for (const auto& required : {result.compiler, result.comgr, result.runtime, result.build})
    if (!loaded.paths.count(required)) throw std::invalid_argument("HIP provider is absent from loaded ELF closure");
  Sha256 dependencies;
  dependencies.field("turbomace-loaded-hip-providers-v1");
  for (const auto& path : loaded.paths) {
    ProviderFile file{path.string(), file_digest(path)};
    dependencies.field(file.path); dependencies.field(file.sha256);
    result.files.push_back(std::move(file));
  }
  Key digest; dependencies.finish(digest.bytes);
  result.fingerprints = {file_digest(result.compiler), digest.hex(), file_digest(result.runtime)};
  return result;
}

// Provider must remain loaded throughout snapshot creation. This helper owns an
// explicit runtime provider for GPU-free probes; the engine instead passes its
// already linked hipRuntimeGetVersion symbol to provider_snapshot directly.
class RuntimeProvider {
 public:
  explicit RuntimeProvider(const std::filesystem::path& path) {
    if (!path.is_absolute()) throw std::invalid_argument("HIP runtime provider must be absolute");
    const auto canonical = std::filesystem::canonical(path);
    handle_ = dlopen(canonical.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_) throw std::runtime_error("cannot load pinned HIP runtime provider");
    try {
      symbol_ = dlsym(handle_, "hipRuntimeGetVersion");
      if (symbol_provider(symbol_) != canonical)
        throw std::invalid_argument("HIP runtime symbol does not belong to the pinned provider");
    } catch (...) { dlclose(handle_); handle_ = nullptr; throw; }
  }
  RuntimeProvider(const RuntimeProvider&) = delete;
  RuntimeProvider& operator=(const RuntimeProvider&) = delete;
  ~RuntimeProvider() { if (handle_) dlclose(handle_); }
  void* symbol() const { return symbol_; }
 private:
  void* handle_ = nullptr;
  void* symbol_ = nullptr;
};

} // namespace turbomace::hip_detail::rtc::cache
