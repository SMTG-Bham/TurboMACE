#pragma once

#include <cstdint>

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define TM_HIP_HOST_DEVICE __host__ __device__
#else
#define TM_HIP_HOST_DEVICE
#endif

namespace turbomace::hip_detail {

// CUDA graph ordering is based on logical groups of 32, independently of physical wave size.
// These arithmetic helpers do not imply subgroup synchronization.
inline constexpr unsigned logical_width = 32;
using LaneMask = std::uint64_t;

TM_HIP_HOST_DEVICE constexpr bool supported_wave(unsigned physical_width) {
  return physical_width == 32 || physical_width == 64;
}
TM_HIP_HOST_DEVICE constexpr unsigned logical_lane(unsigned thread) { return thread % logical_width; }
TM_HIP_HOST_DEVICE constexpr unsigned logical_group(unsigned thread) { return thread / logical_width; }
TM_HIP_HOST_DEVICE constexpr LaneMask logical_mask(unsigned thread, unsigned physical_width) {
  // An unsupported width returns no active lanes; dispatch must reject it before launching.
  return supported_wave(physical_width)
             ? LaneMask{0xffffffff} << ((thread % physical_width) / logical_width * logical_width)
             : LaneMask{0};
}

#if defined(__HIP__) || defined(__HIPCC__)
namespace subgroup {

// Every lane read by a shuffle must be active at this instruction. The generic
// kernels use complete, converged logical groups; these functions are register
// exchanges, not shared-memory barriers. Width=32 isolates the two halves of a
// physical wave64. Never pass a physical-wave mask to a logical-32 operation.
// HIP language extensions document width-bounded shuffles for float/double and
// integer types: https://rocm.docs.amd.com/projects/HIP/en/docs-6.4.1/how-to/hip_cpp_language_extensions.html
template <class T>
__device__ __forceinline__ T shuffle_down32(T value, unsigned delta) {
  return __shfl_down(value, delta, logical_width);
}
template <class T>
__device__ __forceinline__ T shuffle_up32(T value, unsigned delta) {
  return __shfl_up(value, delta, logical_width);
}
template <class T>
__device__ __forceinline__ T shuffle_xor32(T value, int lane_mask) {
  // Callers use 1, 2, 4, 8 or 16: masks >=32 would cross a logical group.
  return __shfl_xor(value, lane_mask, logical_width);
}
template <class T>
__device__ __forceinline__ T shuffle32(T value, int source_lane) {
  return __shfl(value, source_lane, logical_width);
}
__device__ __forceinline__ std::uint32_t ballot32(int predicate) {
  const unsigned physical_lane = unsigned(threadIdx.x) % unsigned(warpSize);
  return std::uint32_t(__ballot(predicate) >> ((physical_lane / logical_width) * logical_width));
}

}  // namespace subgroup
#endif

}  // namespace turbomace::hip_detail

#undef TM_HIP_HOST_DEVICE
