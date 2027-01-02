#pragma once

#include <atomic>
#include <cstdio>

#include "cuda_buffer.hpp"

namespace turbomace::cuda_detail {

inline std::string nvrtc_architecture(int device) {
  int major = 0, minor = 0;
  check_buffer_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute");
  check_buffer_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "cudaDeviceGetAttribute");
  if (major * 10 + minor < 75)
    throw std::invalid_argument("TurboMACE CUDA requires compute capability 7.5 or newer");
  return "--gpu-architecture=sm_" + std::to_string(major * 10 + minor);
}

// A newer GPU can JIT a compute_75 PTX image. The device capability alone
// cannot tell whether the selected linear kernels have Ampere instructions.
// Skip the driver query for builds containing only SM80+ virtual targets.
template <class Kernel>
inline bool ampere_image(Kernel kernel) {
#if defined(__CUDA_ARCH_LIST__)
  constexpr int targets[] = {__CUDA_ARCH_LIST__};
  if constexpr (targets[0] >= 800) return true;  // nvcc orders the list by capability
#endif
  cudaFuncAttributes attr{};
  check_buffer_cuda(cudaFuncGetAttributes(&attr, kernel), "cudaFuncGetAttributes");
  if (attr.ptxVersion >= 80) return true;
  static std::atomic<bool> told{false};
  if (!told.exchange(true))
    std::fprintf(stderr, "turbomace: this build has GPU code for compute capability 7.5 only, so linear layers use cuBLAS "
                         "and take longer. Set CMAKE_CUDA_ARCHITECTURES for this card, e.g. 80 for an A100 or 100 for a "
                         "B200, and build again.\n");
  return false;
}

}  // namespace turbomace::cuda_detail
