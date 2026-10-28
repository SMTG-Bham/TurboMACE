#pragma once
// Portable explicit SIMD (GCC/Clang vector extensions) for the CPU kernels whose inner loops the
// auto-vectoriser cannot handle (fused reductions). 32-byte vectors: 8 floats or 4 doubles. Targets
// without 256-bit registers lower them to narrower instructions.
#include <cstdint>

namespace turbomace::simd {

template <class T>
struct Vec;
template <>
struct Vec<float> {
  typedef float v __attribute__((vector_size(32)));
  typedef float vu __attribute__((vector_size(32), aligned(4), may_alias));
  static constexpr int W = 8;
};
template <>
struct Vec<double> {
  typedef double v __attribute__((vector_size(32)));
  typedef double vu __attribute__((vector_size(32), aligned(8), may_alias));
  static constexpr int W = 4;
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
  if constexpr (Vec<T>::W == 8) return ((x[0] + x[4]) + (x[1] + x[5])) + ((x[2] + x[6]) + (x[3] + x[7]));
  else return (x[0] + x[2]) + (x[1] + x[3]);
}

}  // namespace turbomace::simd
