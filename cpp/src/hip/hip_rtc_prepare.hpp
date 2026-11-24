#pragma once
#include "hip_rtc_cache.hpp"
#include "hip_rtc_module.hpp"

namespace turbomace::hip_detail::rtc {
struct Preparation {bool cache_hit=false, refreshed=false, stored=false;};
// Refresh exactly once when a validated cached object is rejected by the driver.
// Allocation pressure is not evidence of a stale object and does not recompile.
inline Preparation prepare_cached(const std::shared_ptr<CompilerLibrary>& compiler,const Request& request,
                                  const cache::Fingerprints& fingerprints,const cache::Store& store,Module& module) {
  auto prepared=cache::compile_cached(compiler,request,fingerprints,store);
  Preparation result{prepared.from_cache,false,prepared.stored};
  try {module.load(prepared.object);}
  catch(const OutOfMemory&){throw;}
  catch(const std::exception&){
    if(!prepared.from_cache)throw;
    // A failed drain/unload must propagate; never publish a new module while
    // old code could still be in flight on the caller stream.
    module.reset();
    prepared=cache::compile_cached(compiler,request,fingerprints,store,true);
    result.refreshed=true;result.stored=prepared.stored;
    module.load(prepared.object);
  }
  return result;
}
// To select generic code, pass a fallback callback that first calls module.reset()
// (checked drain). If cleanup fails, propagate rather than launch generic work.
} // namespace turbomace::hip_detail::rtc
