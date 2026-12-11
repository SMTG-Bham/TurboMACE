#pragma once
// libnvrtc as an optional run-time dependency: the CUDA backend calls NVRTC only through the entry points
// here, loaded with dlopen on first use. Without the library the JIT kernels are not compiled and the engine runs its
// generic kernels (as with TM_JIT=0), with one notice on standard error.
//
// TM_NVRTC_LIBRARY: the library to load instead (a path, or a name the loader searches; its own entry points); "0" or
// "none": none (tests and A/B of the fallback). Default: libnvrtc.so.<CUDA major> (an already loaded copy, e.g.
// PyTorch's, is reused by its soname), then libnvrtc.so, loaded into the global scope and bound as a link would be.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE  // RTLD_DEFAULT
#endif
#include <cuda.h>  // CUDA_VERSION: here, not left to the includer (nvrtc_api() is inline, and one copy is linked)
#include <dlfcn.h>
#include <nvrtc.h>

#ifndef CUDA_VERSION
#error "cuda_nvrtc.hpp needs CUDA_VERSION (cuda.h) for the versioned libnvrtc name"
#endif

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace turbomace::cuda_detail {

struct NvrtcApi {
  decltype(&nvrtcVersion) version = nullptr;
  decltype(&nvrtcCreateProgram) create = nullptr;
  decltype(&nvrtcDestroyProgram) destroy = nullptr;
  decltype(&nvrtcCompileProgram) compile = nullptr;
  decltype(&nvrtcGetProgramLogSize) log_size = nullptr;
  decltype(&nvrtcGetProgramLog) log = nullptr;
  decltype(&nvrtcGetCUBINSize) cubin_size = nullptr;
  decltype(&nvrtcGetCUBIN) cubin = nullptr;
  std::string provider;  // the library the entry points came from
  bool complete() const {
    return version && create && destroy && compile && log_size && log && cubin_size && cubin;
  }
};

// Entry points to use instead of loading a library (native tests, which stub only what they call); set before the
// first nvrtc_api() call.
inline const NvrtcApi*& nvrtc_api_override() {
  static const NvrtcApi* api = nullptr;
  return api;
}

inline std::vector<std::string> nvrtc_library_candidates() {
  const char* v = std::getenv("TM_NVRTC_LIBRARY");
  if (v && *v) {
    const std::string s(v);
    if (s == "0" || s == "none") return {};
    return {s};
  }
  // The versioned name first: the pip packages (nvidia/cu13/lib) ship only libnvrtc.so.<major>, which
  // turbomace._core_loader preloads by path, and the loader finds that copy by this soname.
  return {"libnvrtc.so." + std::to_string(CUDA_VERSION / 1000), "libnvrtc.so"};
}

// The loaded entry points, or nullptr when no complete libnvrtc could be loaded. Loaded once per process and never
// unloaded (compiles may still run on prefetch threads while the process exits).
inline const NvrtcApi* nvrtc_api() {
  static NvrtcApi api;
  static const NvrtcApi* const loaded = []() -> const NvrtcApi* {  // (a magic static: loaded once, thread-safe)
    if (const NvrtcApi* o = nvrtc_api_override()) return o;      // (as given: a test stubs only what it calls)
    std::string why;
    const char* env = std::getenv("TM_NVRTC_LIBRARY");
    const bool named = env && *env;  // a library the user named: its own entry points, nothing else
    for (const std::string& name : nvrtc_library_candidates()) {
      // The default library is loaded as linking it did (fault injection and other LD_PRELOAD interposers
      // still see the calls): global scope, entry points looked up there first, then in the library itself.
      void* h = dlopen(name.c_str(), RTLD_NOW | (named ? RTLD_LOCAL : RTLD_GLOBAL));
      if (!h) {
        const char* e = dlerror();
        why += (why.empty() ? "" : "; ") + (e ? std::string(e) : name);
        continue;
      }
      NvrtcApi a;
#define TM_NVRTC_BIND(field, symbol)                                                              \
  {                                                                                               \
    void* f_ = named ? nullptr : dlsym(RTLD_DEFAULT, #symbol);                                    \
    a.field = reinterpret_cast<decltype(a.field)>(f_ ? f_ : dlsym(h, #symbol));                  \
  }
      TM_NVRTC_BIND(version, nvrtcVersion);
      TM_NVRTC_BIND(create, nvrtcCreateProgram);
      TM_NVRTC_BIND(destroy, nvrtcDestroyProgram);
      TM_NVRTC_BIND(compile, nvrtcCompileProgram);
      TM_NVRTC_BIND(log_size, nvrtcGetProgramLogSize);
      TM_NVRTC_BIND(log, nvrtcGetProgramLog);
      TM_NVRTC_BIND(cubin_size, nvrtcGetCUBINSize);
      TM_NVRTC_BIND(cubin, nvrtcGetCUBIN);
#undef TM_NVRTC_BIND
      if (!a.complete()) {
        why += (why.empty() ? "" : "; ") + name + " lacks NVRTC entry points";
        dlclose(h);
        continue;
      }
      a.provider = name;
      api = a;
      return &api;
    }
    if (!(named && (std::string(env) == "0" || std::string(env) == "none")))
      fprintf(stderr, "turbomace: libnvrtc could not be loaded (%s): the CUDA engine uses its generic kernels "
                      "(set TM_NVRTC_LIBRARY to the library's path to use the JIT kernels)\n",
              why.empty() ? "no candidate" : why.c_str());
    return nullptr;
  }();
  return loaded;
}

}  // namespace turbomace::cuda_detail
