// The functions of a pair's terms in double and in single precision.
#pragma once

#include <cuda_runtime.h>

#include "views.cuh"

namespace vanderfast::cuda {

// In single precision, for positive normal numbers: the GPU's instructions without the scaling of denormal numbers that
// the functions of CUDA put around them.
__device__ __forceinline__ double inverse_root(double x) { return rsqrt(x); }
__device__ __forceinline__ float inverse_root(float x) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return rsqrtf(x);
#endif
}

// x^p within a few units of 1e-7 times the logarithm of the result.
__device__ __forceinline__ float approximate_power(float x, float p) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
  float log, y;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(log) : "f"(x));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(log * p));
  return y;
#else
  return exp2f(log2f(x) * p);
#endif
}

__device__ __forceinline__ double reciprocal(double x) { return 1.0 / x; }

// Within a unit in the last place.
__device__ __forceinline__ float reciprocal(float x) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return 1.0f / x;
#endif
}

// 1 / sqrt(x) and 1 / x for positive normal numbers far from the ends of the range, within a few units in the last place.
// In double precision the GPU's approximation and the step of third order with which the functions of CUDA correct it, but
// without their branch for all other numbers, so that several can be evaluated side by side.
__device__ __forceinline__ float quick_inverse_root(float x) { return inverse_root(x); }
__device__ __forceinline__ float quick_reciprocal(float x) { return reciprocal(x); }
__device__ __forceinline__ double quick_inverse_root(double x) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
  double y;
  asm("rsqrt.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
  const double h = fma(x, -(y * y), 1.0);
  return fma(y * h, fma(h, 0.375, 0.5), y);
#else
  return inverse_root(x);
#endif
}
__device__ __forceinline__ double quick_reciprocal(double x) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
  double y;
  asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
  const double h = fma(x, -y, 1.0);
  return fma(y, fma(h, h, h), y);
#else
  return reciprocal(x);
#endif
}

__device__ __forceinline__ double exponential(double x) { return exp(x); }
__device__ __forceinline__ float exponential(float x) { return expf(x); }

// kKcn times the radius of the counting function of a pair.
__device__ __forceinline__ double counting_radius(const ModelView& m, int pair, double) { return math::kKcn * m.pair[pair].rc_cn; }
__device__ __forceinline__ float counting_radius(const ModelView& m, int pair, float) { return m.single[pair].x; }

// The constants of a pair for rational damping.
template <class Real>
struct Damping {
  Real s6, s8, r0_6, r0_8;  // s8 times the ratio of C8 to C6
};

__device__ __forceinline__ Damping<double> damping(const ModelView& m, int pair, double) {
  const PairConst& pc = m.pair[pair];
  return {m.s6, m.s8 * pc.kappa, pc.r0_6, pc.r0_8};
}
__device__ __forceinline__ Damping<float> damping(const ModelView& m, int pair, float) {
  const float4 pc = m.single[pair];
  return {static_cast<float>(m.s6), pc.y, pc.z, pc.w};
}

// The pair term with rational damping at C6 = -1 and ``g``, its derivative with the distance divided by the distance.
template <class Real>
__device__ __forceinline__ Real rational_pair(const Damping<Real>& c, Real r2, Real& g) {
  // one division for both terms: t6 = 1 / (r^6 + r0^6) and t8 = 1 / (r^8 + r0^8)
  const Real r4 = r2 * r2;
  const Real a = fma(r4, r2, c.r0_6);
  const Real b = fma(r4, r4, c.r0_8);
  const Real both = reciprocal(a * b);
  const Real t6 = both * b;
  const Real t8 = both * a;
  const Real e8 = c.s8 * t8;
  g = Real{-2} * r4 * (Real{3} * c.s6 * t6 * t6 + Real{4} * e8 * (r2 * t8));
  return fma(c.s6, t6, e8);
}

// Weights of ``M`` references, up to 16 bytes in a load.
template <int M>
__device__ __forceinline__ void load_references(const double* from, double* value) {
  for (int a = 0; a + 1 < M; a += 2) {
    const double2 v = *reinterpret_cast<const double2*>(from + a);
    value[a] = v.x;
    value[a + 1] = v.y;
  }
  if constexpr (M % 2 != 0) value[M - 1] = from[M - 1];
}

template <int M>
__device__ __forceinline__ void load_references(const float* from, float* value) {
  int a = 0;
  for (; a + 2 < M; a += 4) {
    const float4 v = *reinterpret_cast<const float4*>(from + a);
    value[a] = v.x;
    value[a + 1] = v.y;
    value[a + 2] = v.z;
    if (a + 3 < M) value[a + 3] = v.w;
  }
  if (a + 2 == M) {
    const float2 v = *reinterpret_cast<const float2*>(from + a);
    value[a] = v.x;
    value[a + 1] = v.y;
  } else if (a + 1 == M) {
    value[a] = from[a];
  }
}

}  // namespace vanderfast::cuda
