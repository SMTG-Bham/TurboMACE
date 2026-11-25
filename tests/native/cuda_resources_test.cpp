#include "cuda_resources.hpp"

#include <cassert>
#include <stdexcept>
#include <vector>

namespace {
int context_a, context_b, image, program_token;
CUcontext current = &context_a;
std::vector<CUcontext> stack;
int loads = 0, unloads = 0, programs_destroyed = 0;
}

CUresult cuModuleLoadData(CUmodule* out, const void*) { *out = &image; ++loads; return CUDA_SUCCESS; }
CUresult cuModuleUnload(CUmodule module) {
  assert(module == &image && current == &context_a);
  ++unloads;
  return CUDA_SUCCESS;
}
CUresult cuCtxGetCurrent(CUcontext* out) { *out = current; return CUDA_SUCCESS; }
CUresult cuCtxPushCurrent(CUcontext context) { stack.push_back(current); current = context; return CUDA_SUCCESS; }
CUresult cuCtxPopCurrent(CUcontext* out) {
  *out = current;
  current = stack.back();
  stack.pop_back();
  return CUDA_SUCCESS;
}
nvrtcResult nvrtcDestroyProgram(nvrtcProgram* p) {
  assert(*p == &program_token);
  *p = nullptr;
  ++programs_destroyed;
  return 0;
}

int main() {
  using namespace turbomace::cuda_detail;
  NvrtcApi api;  // the entry points the engine would load with dlopen (cuda_nvrtc.hpp)
  api.destroy = nvrtcDestroyProgram;
  nvrtc_api_override() = &api;
  try {
    NvrtcProgram program;
    program.handle = &program_token;
    DriverModule module;
    assert(module.load(&image) == CUDA_SUCCESS);
    // Simulate allocation failure while constructing a cubin/log or after module loading.
    current = &context_b;
    throw std::bad_alloc();
  } catch (const std::bad_alloc&) {}
  assert(loads == 1 && unloads == 1 && programs_destroyed == 1);
  assert(current == &context_b && stack.empty());
  {
    current = &context_a;
    DriverModule module;
    assert(module.load(&image) == CUDA_SUCCESS);
    module.reset();  // partial function lookup failure falls back and releases immediately
    module.reset();
  }
  assert(loads == 2 && unloads == 2);
  { NvrtcProgram empty_program; DriverModule empty_module; }
  assert(unloads == 2 && programs_destroyed == 1);
}
