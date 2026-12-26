#pragma once
#include "hip_rtc_context.hpp"

namespace turbomace::hip_detail::rtc {

// One context per engine and operation family. Sibling layers can share
// compiled images but have their own loaded modules and completion events.
struct Family {
  std::shared_ptr<ProgramContext> context;
  bool tried = false;
  int64_t fallbacks = 0;

  template <class Engine, class Prepare>
  void prepare(Engine& engine, const char* family, Prepare&& build) {
    check_prior_error();
    try {
      if (!tried) {
        tried = true;
        context = std::make_shared<ProgramContext>(engine.device);
      }
      if (context) build(*context);
      else ++fallbacks;
    } catch (const ContextLost&) {
      throw;
    } catch (const OutOfMemory&) {
      throw;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception& error) {
      if (++fallbacks == 1)
        engine.notify(std::string("experimental HIPRTC ") + family + " uses generic fallback. " + error.what());
    }
  }

  void report(std::map<std::string, int64_t>& m, const std::string& prefix) const {
    m[prefix + "_preparations"] = context ? context->preparations.load() : 0;
    m[prefix + "_cache_hits"] = context ? context->cache_hits.load() : 0;
    m[prefix + "_memory_hits"] = context ? context->memory_hits.load() : 0;
    m[prefix + "_launches"] = context ? context->launches.load() : 0;
    m[prefix + "_fallbacks"] = fallbacks;
    m[prefix + "_retained_code_bytes"] = context ? int64_t(context->retained_code_bytes()) : 0;
  }
};

// Resolve *all* parts before committing to a schedule. After the first
// submission, launch errors propagate. A later part might already have
// accumulated gradients into an input shared with another operation.
class PreparedKernel {
 public:
  PreparedKernel(ProgramContext& context, int device, Request request, std::string entry)
      : module_(device), entry_(std::move(entry)) {
    load_program(context, module_, request, entry_);
  }

  void launch(ProgramContext& context, unsigned blocks, unsigned threads, void** args, hipStream_t stream,
              unsigned shared = 0, unsigned gy = 1) {
    module_.launch(entry_, blocks, gy, 1, threads, 1, 1, shared, args, stream);
    ++context.launches;
  }

 private:
  Module module_;
  std::string entry_;
};

}  // namespace turbomace::hip_detail::rtc
