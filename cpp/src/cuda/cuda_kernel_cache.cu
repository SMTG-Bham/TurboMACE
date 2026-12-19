// On-disk NVRTC cubin cache: the test hooks declared in turbomace/cuda_engine.hpp (compiled once, no f32 twin); the
// process-wide device allocator and libnvrtc.
#include <cstring>

#include "cuda_buffer.hpp"
#include "cuda_compile.hpp"
#include "turbomace/cuda_engine.hpp"

namespace turbomace {

std::string cuda_kernel_cache_dir() { return cuda_detail::kernel_cache::directory(); }

std::string cuda_kernel_cache_key(const std::string& source, const std::string& name, const std::string& architecture,
                                  const std::string& header_name, const std::string& header_source,
                                  const std::vector<std::string>& extra_options) {
  const cuda_detail::NvrtcHeader header{header_name.c_str(), header_source.c_str()};
  const cuda_detail::NvrtcHeader* h = header_name.empty() ? nullptr : &header;
  if (extra_options.empty()) return cuda_detail::nvrtc_cache_key(source, name.c_str(), architecture, h).hex();
  const cuda_detail::NvrtcOptions base(architecture);
  std::vector<const char*> opts(base.v, base.v + cuda_detail::NvrtcOptions::n);
  for (const auto& o : extra_options) opts.push_back(o.c_str());
  return cuda_detail::kernel_cache::make_key(source, name.c_str(), h ? &h->name : nullptr, h ? &h->source : nullptr,
                                             h ? 1 : 0, opts.data(), int(opts.size()))
      .hex();
}

void cuda_nvrtc_drain() { cuda_detail::NvrtcPrefetch::get().drain(); }

void cuda_set_device_allocator(void* (*alloc)(size_t), void (*free)(void*)) {
  cuda_detail::device_allocator() = alloc && free ? cuda_detail::DeviceAllocator{alloc, free} : cuda_detail::DeviceAllocator{};
}

std::string cuda_nvrtc_library() {
  const cuda_detail::NvrtcApi* api = cuda_detail::nvrtc_api();
  if (!api) return std::string();
#if defined(TM_KERNEL_CACHE_POSIX)
  // the file that provides the entry points, as the helper's job names it (cuda_nvrtc_helper.hpp): the name it was
  // opened by (a soname) can resolve to another copy in another process, through that process's library path
  Dl_info info;
  if (dladdr(reinterpret_cast<const void*>(api->version), &info) && info.dli_fname && std::strchr(info.dli_fname, '/'))
    return info.dli_fname;
#endif
  return api->provider;
}

std::map<std::string, long> cuda_kernel_cache_stats() {
  using namespace cuda_detail;
  return {{"hits", kernel_cache_counter(kc_hits).load()},
          {"compiles", kernel_cache_counter(kc_compiles).load()},
          {"stores", kernel_cache_counter(kc_stores).load()},
          {"reloads", kernel_cache_counter(kc_reloads).load()},
          {"helpers", kernel_cache_counter(kc_helpers).load()}};
}

}  // namespace turbomace
