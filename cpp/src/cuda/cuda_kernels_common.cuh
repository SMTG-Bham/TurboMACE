// Device helpers used by kernels in more than one of the CUDA engine's translation units (see
// cuda_engine_impl.cuh). They are __forceinline__ and compiled into each file that uses them, so no relocatable
// device code is needed.

#pragma once

#include <type_traits>

#include "cuda_engine_impl.cuh"

namespace turbomace {
namespace TM_NS {

// image shift of edge ue: float64 vectors, or (ishifts != nullptr) integer image indices times the cell of
// the receiver's system
__device__ __forceinline__ double edge_shift(const double* __restrict__ shifts, const int32_t* __restrict__ ishifts,
                                             const double* __restrict__ cells, const int32_t* __restrict__ gsys,
                                             int32_t rint, int64_t ue, int k) {
  if (!ishifts) return shifts[3 * ue + k];
  const double* c = cells + 9 * int64_t(gsys[rint]);
  return double(ishifts[3 * ue]) * c[k] + double(ishifts[3 * ue + 1]) * c[3 + k] +
         double(ishifts[3 * ue + 2]) * c[6 + k];
}

// shift of internal edge e from engine-owned image indices (int8 or int32, internal order), same arithmetic
// as edge_shift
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

// Real spherical harmonics with the maximum degree a compile-time constant: the generated `sph::eval` loops over a
// runtime L and indexes its power tables and output with it, which puts them in local memory (the per-edge geometry
// kernels were bound by that traffic). `sph_fixed_L` calls `f(std::integral_constant<int, L>)` for L in 0..kMaxL; the
// bodies are the same expressions, so the values are those of the runtime-L code.
template <class F>
__device__ __forceinline__ void sph_fixed_L(int L, F&& f) {
  switch (L) {
    case 0: f(std::integral_constant<int, 0>()); break;
    case 1: f(std::integral_constant<int, 1>()); break;
    case 2: f(std::integral_constant<int, 2>()); break;
    case 3: f(std::integral_constant<int, 3>()); break;
    case 4: f(std::integral_constant<int, 4>()); break;
    case 5: f(std::integral_constant<int, 5>()); break;
    default: f(std::integral_constant<int, 6>()); break;
  }
}
// sph_fixed_L with the degree fixed at compile time when LF >= 0 (#746): an edge kernel instantiated for a degree
// (sph_launch_L) is compiled, and its registers sized, for that degree only; with the runtime dispatch every such kernel
// is sized for degree kMaxL (the dE/dvec kernels at 255 registers with spills for degree 3). Same expressions, so the
// same values. LF < 0: the runtime dispatch.
template <int LF, class F>
__device__ __forceinline__ void sph_at_L(int L, F&& f) {
  if constexpr (LF >= 0) {
    (void)L;
    f(std::integral_constant<int, LF>());
  } else {
    sph_fixed_L(L, f);
  }
}
// host side: f(std::integral_constant<int, 3>()) for degree 3 (the foundation models), else (other degrees, or
// TM_SPH_FIXL=0) f(std::integral_constant<int, -1>()), the runtime dispatch. The same source in another kernel may be
// compiled to other FMA contractions: degree 3 gives the runtime dispatch's bits in every kernel (tested); degree 2's
// k_dvec_vir did not, so the other degrees keep the runtime dispatch.
template <class F>
inline void sph_launch_L(int L, F&& f) {
  static const bool on = env_on("TM_SPH_FIXL");
  if (on && L == 3) {
    f(std::integral_constant<int, 3>());
    return;
  }
  f(std::integral_constant<int, -1>());
}
template <class T> struct SphVec;
template <> struct SphVec<float> {
  using V = float4;
  static constexpr int W = 4;
  __device__ static V make(const double* y) { return make_float4(float(y[0]), float(y[1]), float(y[2]), float(y[3])); }
  __device__ static void split(V v, float* o) {
    o[0] = v.x;
    o[1] = v.y;
    o[2] = v.z;
    o[3] = v.w;
  }
};
template <> struct SphVec<double> {
  using V = double2;
  static constexpr int W = 2;
  __device__ static V make(const double* y) { return make_double2(y[0], y[1]); }
  __device__ static void split(V v, double* o) {
    o[0] = v.x;
    o[1] = v.y;
  }
};
// Y[k] = fp(harmonic k of the unit vector u) for k < nY (nY == (L + 1)^2)
template <int LF = -1>
__device__ __forceinline__ void sph_store(int L, int nY, const double u[3], fp* __restrict__ Y) {
  sph_at_L<LF>(L, [&](auto lc) {
    constexpr int LL = decltype(lc)::value, NY = (LL + 1) * (LL + 1);
    double Yl[NY];
    sph::eval<double>(LL, u[0], u[1], u[2], Yl);
    using SV = SphVec<fp>;
    if constexpr (NY % SV::W == 0) {
      if (nY == NY && (reinterpret_cast<uintptr_t>(Y) & 15) == 0) {  // whole 16-byte stores (one row per thread)
        typename SV::V* Yv = reinterpret_cast<typename SV::V*>(Y);
#pragma unroll
        for (int k = 0; k < NY / SV::W; ++k) Yv[k] = SV::make(Yl + SV::W * k);
        return;
      }
    }
#pragma unroll
    for (int k = 0; k < NY; ++k)
      if (k < nY) Y[k] = fp(Yl[k]);
  });
}
// sph_store for a whole warp, degree LF (>= 0) fixed and nY == (LF + 1)^2 (TM_GEOM_STAGE): each live lane puts its
// row in shared memory, then the warp writes its rows' span of Y (rows e - lane ...) with consecutive lanes on
// consecutive values, instead of one 16-byte row slice per lane per store. The same values; rows of lanes that are not
// live are not written. Every thread of the block calls it (no thread returned before: a block barrier).
constexpr int kGeomThreads = 128;
template <int LF>
__device__ __forceinline__ void sph_store_warp(bool live, const double u[3], fp* __restrict__ Y, int64_t e) {
  constexpr int NY = (LF + 1) * (LF + 1), S = NY + 1;  // (an odd row stride: fewer bank conflicts)
  __shared__ fp sY[kGeomThreads / 32][32 * S];
  const int lane = int(threadIdx.x & 31);
  fp* w = sY[threadIdx.x >> 5];
  if (live) {
    double Yl[NY];
    sph::eval<double>(LF, u[0], u[1], u[2], Yl);
#pragma unroll
    for (int k = 0; k < NY; ++k) w[lane * S + k] = fp(Yl[k]);
  }
  const unsigned m = __ballot_sync(0xffffffffu, live);
  __syncthreads();
  fp* dst = Y + (e - lane) * NY;
#pragma unroll
  for (int j = lane; j < 32 * NY; j += 32) {
    const int row = j / NY;
    if ((m >> row) & 1u) dst[j] = w[row * S + (j - row * NY)];
  }
}
// out += sum_k gY[k] * dY_k/dvec (the angular part of dE/dvec) for the unit vector u of an edge of length 1 / inv_r
template <int LF = -1>
__device__ __forceinline__ void sph_dvec(int L, int nY, const double u[3], double inv_r, const fp* __restrict__ gY,
                                         double out[3]) {
  sph_at_L<LF>(L, [&](auto lc) {
    constexpr int LL = decltype(lc)::value, NY = (LL + 1) * (LL + 1);
    double Yb[NY], G[3 * NY];
    sph::eval_grad<double>(LL, u[0], u[1], u[2], inv_r, Yb, G);
    using SV = SphVec<fp>;
    if constexpr (NY % SV::W == 0) {  // a whole row: 16-byte loads (the same values, so the same sums)
      if (nY == NY && (reinterpret_cast<uintptr_t>(gY) & 15) == 0) {
        fp g[NY];
        const typename SV::V* gv = reinterpret_cast<const typename SV::V*>(gY);
#pragma unroll
        for (int k = 0; k < NY / SV::W; ++k) SV::split(gv[k], g + SV::W * k);
#pragma unroll
        for (int k = 0; k < NY; ++k) {
          const double w = g[k];
          out[0] += w * G[3 * k];
          out[1] += w * G[3 * k + 1];
          out[2] += w * G[3 * k + 2];
        }
        return;
      }
    }
#pragma unroll
    for (int k = 0; k < NY; ++k)
      if (k < nY) {
        const double w = gY[k];
        out[0] += w * G[3 * k];
        out[1] += w * G[3 * k + 1];
        out[2] += w * G[3 * k + 2];
      }
  });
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
