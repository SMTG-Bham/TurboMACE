#pragma once
// Portable explicit SIMD (GCC/Clang vector extensions) for the CPU kernels whose inner loops the
// auto-vectoriser cannot handle (fused reductions). 32-byte vectors: 8 floats or 4 doubles. Targets
// without 256-bit registers lower them to narrower instructions.
#include <cstdint>

#ifndef TM_SIMD_BYTES
#define TM_SIMD_BYTES 32
#endif

namespace turbomace::simd {

template <class T>
struct Vec;
template <>
struct Vec<float> {
  typedef float v __attribute__((vector_size(TM_SIMD_BYTES)));
  typedef float vu __attribute__((vector_size(TM_SIMD_BYTES), aligned(4), may_alias));
  static constexpr int W = TM_SIMD_BYTES / 4;
};
template <>
struct Vec<double> {
  typedef double v __attribute__((vector_size(TM_SIMD_BYTES)));
  typedef double vu __attribute__((vector_size(TM_SIMD_BYTES), aligned(8), may_alias));
  static constexpr int W = TM_SIMD_BYTES / 8;
};

template <class T>
inline typename Vec<T>::v load(const T* p) {
  return *reinterpret_cast<const typename Vec<T>::vu*>(p);
}
template <class T>
inline void store(T* p, typename Vec<T>::v x) {
  *reinterpret_cast<typename Vec<T>::vu*>(p) = x;
}
template <class T>
inline typename Vec<T>::v splat(T x) {
  typename Vec<T>::v r;
  for (int i = 0; i < Vec<T>::W; ++i) r[i] = x;
  return r;
}
template <class T>
inline typename Vec<T>::v zero() {
  return splat<T>(T(0));
}
// fixed-order horizontal sum (deterministic)
template <class T>
inline T hsum(typename Vec<T>::v x) {
  // pairwise tree over lanes: fixed order for a given vector width
  constexpr int W = Vec<T>::W;
  T t[W];
  for (int i = 0; i < W; ++i) t[i] = x[i];
  for (int n = W / 2; n >= 1; n /= 2)
    for (int i = 0; i < n; ++i) t[i] += t[i + n];
  return t[0];
}

}  // namespace turbomace::simd
