#pragma once
// Linux-only, optional preparation identity. Never included by the generic engine.
#include "hip_rtc_cache.hpp"
#include <link.h>
#include <sys/stat.h>
#include <exception>
#include <map>
#include <mutex>
#include <set>

namespace turbomace::hip_detail::rtc::cache {

// Process-wide digest memo for loaded ELF files. A loaded library is hashed once
// per process while its device, inode, size, modification and change times stay
// the same; any of them changing rehashes it. Explicit extra inputs never use it.
inline std::string loaded_file_digest(const std::filesystem::path& path) {
  struct Seen { dev_t device; ino_t inode; off_t size; timespec modified, changed; std::string digest; };
  static std::mutex mutex;
  static std::map<std::string, Seen> seen;
  auto same = [](const Seen& entry, const struct stat& now) {
    return entry.device == now.st_dev && entry.inode == now.st_ino && entry.size == now.st_size &&
           entry.modified.tv_sec == now.st_mtim.tv_sec && entry.modified.tv_nsec == now.st_mtim.tv_nsec &&
           entry.changed.tv_sec == now.st_ctim.tv_sec && entry.changed.tv_nsec == now.st_ctim.tv_nsec;
  };
  struct stat before{};
  if (::stat(path.c_str(), &before) != 0)
    throw std::runtime_error("cannot fingerprint HIP compiler dependency: " + path.string());
  {
    std::lock_guard lock(mutex);
    const auto found = seen.find(path.string());
    if (found != seen.end() && same(found->second, before)) return found->second.digest;
  }
  auto digest = file_digest(path);
  struct stat after{};
  if (::stat(path.c_str(), &after) == 0) {
    Seen entry{before.st_dev, before.st_ino, before.st_size, before.st_mtim, before.st_ctim, digest};
    if (same(entry, after)) {  // not modified while hashing
      std::lock_guard lock(mutex);
      seen[path.string()] = std::move(entry);
    }
  }
  return digest;
}

// One loaded ELF object: its canonical file, the names it may be needed by, and
// the DT_NEEDED entries of its dynamic section.
struct LoadedObject { std::filesystem::path path; std::vector<std::string> names, needed; };

inline std::vector<LoadedObject> loaded_objects() {
  struct State { std::vector<LoadedObject> objects; std::exception_ptr failure; } state;
  // Exceptions must not cross the C loader callback. The VDSO is kernel-owned,
  // has no file payload, and is not a compiler input.
  dl_iterate_phdr([](dl_phdr_info* info, size_t, void* context) {
    auto& state = *static_cast<State*>(context);
    try {
      const std::string name = info->dlpi_name ? info->dlpi_name : "";
      if (name == "linux-vdso.so.1") return 0;
      LoadedObject object;
      object.path = std::filesystem::canonical(name.empty() ? "/proc/self/exe" : name);
      if (!name.empty()) {
        object.names.push_back(name);
        object.names.push_back(std::filesystem::path(name).filename().string());
      }
      object.names.push_back(object.path.string());
      object.names.push_back(object.path.filename().string());
      for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
        if (info->dlpi_phdr[i].p_type != PT_DYNAMIC) continue;
        const auto* dynamic = reinterpret_cast<const ElfW(Dyn)*>(info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
        uintptr_t strings = 0;
        std::vector<uintptr_t> needed;
        uintptr_t soname = 0;
        bool has_soname = false;
        for (const auto* entry = dynamic; entry->d_tag != DT_NULL; ++entry) {
          if (entry->d_tag == DT_STRTAB) strings = entry->d_un.d_ptr;
          else if (entry->d_tag == DT_NEEDED) needed.push_back(entry->d_un.d_val);
          else if (entry->d_tag == DT_SONAME) { soname = entry->d_un.d_val; has_soname = true; }
        }
        // glibc relocates DT_STRTAB in place on most targets; otherwise it is an offset.
        if (strings && strings < info->dlpi_addr) strings += info->dlpi_addr;
        if (!strings) break;
        for (const auto offset : needed) object.needed.emplace_back(reinterpret_cast<const char*>(strings + offset));
        if (has_soname) object.names.emplace_back(reinterpret_cast<const char*>(strings + soname));
      }
      state.objects.push_back(std::move(object));
      return 0;
    } catch (...) { state.failure = std::current_exception(); return 1; }
  }, &state);
  if (state.failure) std::rethrow_exception(state.failure);
  return state.objects;
}

// The DT_NEEDED closure of the seed files among the loaded objects. If a needed
// name cannot be matched to a loaded object, every loaded object is returned
// (the earlier conservative process closure) instead of guessing.
inline std::set<std::filesystem::path> needed_closure(const std::vector<LoadedObject>& objects,
                                                      const std::vector<std::filesystem::path>& seeds) {
  std::map<std::string, const LoadedObject*> by_name;
  std::map<std::filesystem::path, const LoadedObject*> by_path;
  for (const auto& object : objects) {
    by_path.emplace(object.path, &object);
    for (const auto& name : object.names) by_name.emplace(name, &object);
  }
  std::set<std::filesystem::path> closure;
  std::vector<const LoadedObject*> pending;
  for (const auto& seed : seeds) {
    const auto found = by_path.find(seed);
    if (found == by_path.end()) continue;  // the caller reports missing providers
    if (closure.insert(seed).second) pending.push_back(found->second);
  }
  while (!pending.empty()) {
    const auto* object = pending.back();
    pending.pop_back();
    for (const auto& name : object->needed) {
      auto found = by_name.find(name);
      if (found == by_name.end()) found = by_name.find(std::filesystem::path(name).filename().string());
      if (found == by_name.end()) {
        std::set<std::filesystem::path> everything;
        for (const auto& loaded : objects) everything.insert(loaded.path);
        return everything;
      }
      if (closure.insert(found->second->path).second) pending.push_back(found->second);
    }
  }
  return closure;
}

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

// Provider closure: the HIPRTC provider, the COMGR it resolved, the HIP runtime
// and the executable, plus every loaded library they need (DT_NEEDED, transitively),
// including the loader. Unrelated libraries loaded by the host application (for
// example PyTorch's ROCm math libraries) are not compiler inputs and are excluded.
// Extra entries pin compiler inputs outside this closure: separately installed
// device libraries, a build provenance report, or a library the compiler opens
// lazily with dlopen. Snapshot once during preparation, never in an inference hot
// path. Loaded files are hashed once per process (loaded_file_digest). Callers must
// supply every other compiler input; this is not a filesystem sandbox.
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
  auto paths = needed_closure(loaded_objects(), {result.compiler, result.comgr, result.runtime, result.build});
  for (const auto& required : {result.compiler, result.comgr, result.runtime, result.build})
    if (!paths.count(required)) throw std::invalid_argument("HIP provider is absent from loaded ELF closure");
  std::set<std::filesystem::path> extras;
  for (const auto& input : extra_inputs) {
    if (!input.is_absolute()) throw std::invalid_argument("HIP identity input must be absolute");
    extras.insert(std::filesystem::canonical(input));
  }
  Sha256 dependencies;
  dependencies.field("turbomace-loaded-hip-providers-v2");
  std::set<std::filesystem::path> all = paths;
  all.insert(extras.begin(), extras.end());
  for (const auto& path : all) {
    // An extra input is always rehashed: it is small and may be edited between snapshots.
    ProviderFile file{path.string(), paths.count(path) && !extras.count(path) ? loaded_file_digest(path) : file_digest(path)};
    dependencies.field(file.path); dependencies.field(file.sha256);
    result.files.push_back(std::move(file));
  }
  Key digest; dependencies.finish(digest.bytes);
  result.fingerprints = {loaded_file_digest(result.compiler), digest.hex(), loaded_file_digest(result.runtime)};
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
