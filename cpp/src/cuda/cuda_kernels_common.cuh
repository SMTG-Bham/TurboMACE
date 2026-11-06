// Device helpers used by kernels in more than one of the CUDA engine's translation units (see
// cuda_engine_impl.cuh). They are __forceinline__ and compiled into each file that uses them, so no relocatable
// device code is needed.

#pragma once

#include "cuda_engine_impl.cuh"

namespace turbomace {
namespace TM_NS {

// image shift of edge ue: float64 vectors, or (ishifts != nullptr) integer image indices times the cell of
// the receiver's system (#31)
__device__ __forceinline__ double edge_shift(const double* __restrict__ shifts, const int32_t* __restrict__ ishifts,
                                             const double* __restrict__ cells, const int32_t* __restrict__ gsys,
                                             int32_t rint, int64_t ue, int k) {
  if (!ishifts) return shifts[3 * ue + k];
  const double* c = cells + 9 * int64_t(gsys[rint]);
  return double(ishifts[3 * ue]) * c[k] + double(ishifts[3 * ue + 1]) * c[3 + k] +
         double(ishifts[3 * ue + 2]) * c[6 + k];
}

// shift of internal edge e from engine-owned image indices (int8 or int32, internal order), same arithmetic
// as edge_shift (#32)
__device__ __forceinline__ double own_shift(const uint8_t* __restrict__ isp, const int8_t* __restrict__ is8,
                                            const int32_t* __restrict__ is32, const double* __restrict__ cells,
                                            const int32_t* __restrict__ gsys, int32_t rint, int64_t e, int k) {
  const double* c = cells + 9 * int64_t(gsys[rint]);
  double i0, i1, i2;
  if (isp) {
    const int code = isp[e];
    i0 = double(code / 9 - 1);
    i1 = double((code / 3) % 3 - 1);
    i2 = double(code % 3 - 1);
  } else {
    i0 = is8 ? double(is8[3 * e]) : double(is32[3 * e]);
    i1 = is8 ? double(is8[3 * e + 1]) : double(is32[3 * e + 1]);
    i2 = is8 ? double(is8[3 * e + 2]) : double(is32[3 * e + 2]);
  }
  return i0 * c[k] + i1 * c[3 + k] + i2 * c[6 + k];
}
// unit vector of edge e exactly as k_geom forms it (v * (1 / len))
__device__ __forceinline__ void edge_unit(const double* __restrict__ vec, const double* __restrict__ r, int64_t e,
                                          double u[3]) {
  const double inv = 1.0 / r[e];
  for (int k = 0; k < 3; ++k) u[k] = vec[3 * e + k] * inv;
}

__device__ __forceinline__ fp d_act(int fn, fp x) {
  switch (fn) {
    case 1: return x / (1.0 + exp(-x));
    case 2: return tanh(x);
    case 3: return fabs(x);
    case 4: return 1.0 / (1.0 + exp(-x));
    default: return x;
  }
}
__device__ __forceinline__ fp d_dact(int fn, fp x) {
  switch (fn) {
    case 1: {
      const fp s = 1.0 / (1.0 + exp(-x));
      return s * (1.0 + x * (1.0 - s));
    }
    case 2: {
      const fp t = tanh(x);
      return 1.0 - t * t;
    }
    case 3: return x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0);
    case 4: {
      const fp s = 1.0 / (1.0 + exp(-x));
      return s * (1.0 - s);
    }
    default: return 1.0;
  }
}

}  // namespace TM_NS
}  // namespace turbomace
