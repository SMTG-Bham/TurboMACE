#pragma once

#include <cuda.h>
#include <nvrtc.h>

#include "cuda_nvrtc.hpp"

namespace turbomace::cuda_detail {

// NVRTC can be interrupted by host allocations (for logs, generated source or cubins).
struct NvrtcProgram {
  nvrtcProgram handle = nullptr;
  NvrtcProgram() = default;
  NvrtcProgram(const NvrtcProgram&) = delete;
  NvrtcProgram& operator=(const NvrtcProgram&) = delete;
  ~NvrtcProgram() {
    if (const NvrtcApi* api = handle ? nvrtc_api() : nullptr) api->destroy(&handle);
  }
  operator nvrtcProgram() const { return handle; }
};

struct DriverModule {
  CUmodule handle = nullptr;
  CUcontext context = nullptr;
  DriverModule() = default;
  DriverModule(const DriverModule&) = delete;
  DriverModule& operator=(const DriverModule&) = delete;
  ~DriverModule() { reset(); }
  operator CUmodule() const { return handle; }
  CUresult load(const void* image) {
    reset();
    const CUresult result = cuModuleLoadData(&handle, image);
    if (result == CUDA_SUCCESS) cuCtxGetCurrent(&context);
    return result;
  }
  void reset() noexcept {
    if (!handle) return;
    // Module ownership follows its context, even if the caller switched devices.
    const bool pushed = context && cuCtxPushCurrent(context) == CUDA_SUCCESS;
    cuModuleUnload(handle);
    if (pushed) {
      CUcontext previous = nullptr;
      cuCtxPopCurrent(&previous);
    }
    handle = nullptr;
    context = nullptr;
  }
};

}  // namespace turbomace::cuda_detail
