#pragma once
#include "hip_rtc.hpp"

// Generated probe uses the same logical32 partition on physical wave32 and
// wave64. It is a preparation/resource smoke, not model-inference acceptance.
inline turbomace::hip_detail::rtc::Request rtc_probe(std::string target, std::string precision, int runtime) {
  using namespace turbomace::hip_detail::rtc;
  Header helper{"tm_probe.h", R"(
#if TM_HIP_FP32
using Scalar = float;
#else
using Scalar = double;
#endif
__device__ __forceinline__ Scalar sum32(Scalar value) {
  for (int offset = 16; offset; offset >>= 1) value += __shfl_down(value, offset, 32);
  return value;
}
)"};
  return {R"(
#include "tm_probe.h"
extern "C" __global__ void tm_rtc_probe(Scalar* output) {
  unsigned row = threadIdx.x;
  Scalar value = sum32(Scalar(row + 1));
  if ((row & 31) == 0) output[row / 32] = value;
}
)", "turbomace_rtc_probe.hip", std::move(target), std::move(precision), {std::move(helper)}, runtime};
}
