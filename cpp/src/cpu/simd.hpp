#pragma once
// Portable explicit SIMD (GCC/Clang vector extensions) for the CPU kernels whose inner loops the
// auto-vectoriser cannot handle (fused reductions). TM_SIMD_BYTES-byte vectors:
//   x86-64: 32 bytes (8 floats or 4 doubles), the AVX width; the baseline module (SSE2) lowers them to pairs of
//     16-byte registers.
//   every other architecture: 16 bytes (4 floats or 2 doubles), the width of the vector registers of arm64
//     (NEON; SVE machines such as Grace also have 128-bit vectors). GCC keeps wider generic vectors that a target
//     has no register for in stack slots: on arm64 its 32-byte kernels copied every accumulator through the
//     stack (recv_block<1, 7>: 193 instructions per 8 channels at 32 bytes, 60 at 16, the same arithmetic).
// The default depends on the architecture only, never on ISA flags such as -mavx, so every file of a module
// (C++, CUDA host, Objective-C++) gets the same width. The kernels below and in the *_host.hpp headers have the
// same names at every width, so two widths in one module would be merged by the linker and give wrong results:
// set another width only for the whole build (CMake -DTURBOMACE_SIMD_BYTES=N, which defines it for every
// language), never through one language's flags.
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>

#ifndef TM_SIMD_BYTES
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define TM_SIMD_BYTES 32
#else
#define TM_SIMD_BYTES 16
#endif
#endif
static_assert(TM_SIMD_BYTES == 16 || TM_SIMD_BYTES == 32, "TM_SIMD_BYTES: 16 or 32");
#if defined(__FMA__) && defined(__AVX__)
#include <immintrin.h>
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
// a * b + c as one explicit step, for paths that must give the same bits. x86 builds with FMA: always fused (one
// rounding), whatever GCC would contract; GCC 15 fused two such paths differently (in t0 x0 + t1 x1 it may fuse either
// product). x86 base: two roundings. Other targets: the plain expression, which Clang's default contraction
// (-ffp-contract=on, arm64) fuses in every call alike.
template <class T>
__attribute__((always_inline)) inline T madd(T a, T b, T c) {
#if defined(__FMA__)
  return std::fma(a, b, c);
#else
  return a * b + c;
#endif
}
// the same for a vector (16, 32 or 64 bytes of float or double)
template <class V>
__attribute__((always_inline)) inline V vmadd(V a, V b, V c) {
#if defined(__FMA__) && defined(__AVX__)
  using E = std::remove_cv_t<std::remove_reference_t<decltype(a[0])>>;
  if constexpr (sizeof(V) == 16 && sizeof(E) == 8) {
    return (V)_mm_fmadd_pd((__m128d)a, (__m128d)b, (__m128d)c);
  } else if constexpr (sizeof(V) == 16) {
    return (V)_mm_fmadd_ps((__m128)a, (__m128)b, (__m128)c);
  } else if constexpr (sizeof(V) == 32 && sizeof(E) == 8) {
    return (V)_mm256_fmadd_pd((__m256d)a, (__m256d)b, (__m256d)c);
  } else if constexpr (sizeof(V) == 32) {
    return (V)_mm256_fmadd_ps((__m256)a, (__m256)b, (__m256)c);
#if defined(__AVX512F__)
  } else if constexpr (sizeof(V) == 64 && sizeof(E) == 8) {
    return (V)_mm512_fmadd_pd((__m512d)a, (__m512d)b, (__m512d)c);
  } else if constexpr (sizeof(V) == 64) {
    return (V)_mm512_fmadd_ps((__m512)a, (__m512)b, (__m512)c);
#endif
  } else {
    V r;
    for (int i = 0; i < int(sizeof(V) / sizeof(E)); ++i) r[i] = std::fma(a[i], b[i], c[i]);
    return r;
  }
#else
  return a * b + c;
#endif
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

// ---------------------------------------------------------------- exp and activations
// Whole-vector exp, sigmoid, SiLU and tanh, each activation returning its value and derivative from one
// exponential, for the activation loops of the CPU ops (act_eval in ops_common.hpp). Plain IEEE operations only
// (no -ffast-math, no approximate reciprocals), so the code is the same in the base, v3 and v4 builds up to FMA
// contraction.
//   exp(t): t = n ln2 + r with n = round(t / ln2), |r| <= ln2 / 2 (Cody-Waite: ln2 split into a short head,
//   whose product with n is exact, and a tail); expm1(r) from its Taylor polynomial, degree 13 in fp64 and 7 in
//   fp32 (truncation error below 0.1 ulp); then 2^n applied as two exact powers of two, so that overflow gives
//   +inf. Results that would be subnormal (t < lo = log of the smallest normal number, -708.39 in fp64, -87.33
//   in fp32) are flushed to 0: subnormal operands and results cost x86 cores a microcode assist each (subnormal
//   SiLU outputs fed to the next SGEMM can make fp32 calls much slower); the C library's fp32 1 / (1 + exp(-x))
//   is 0 from x = -88.7 on as well (exp overflows).
//   sigmoid / SiLU use e = exp(-|x|) in (0, 1] only: s(x) = (x >= 0 ? 1 : e) / (1 + e) and
//   1 - s(x) = s(-x) = (x >= 0 ? e : 1) / (1 + e), so neither the value nor the derivative s (1 + x s(-x)) /
//   s s(-x) cancels. tanh |x| = -expm1(-2|x|) / (2 + expm1(-2|x|)) and tanh' = 4 exp(-2|x|) / (2 + expm1)^2,
//   both from the same reduction (no cancellation near 0 or for large |x|), with the sign of x copied back.
// Error against correctly rounded values (tests/backends/cpu/test_cpu_activations.py, dense ranges, both
// precisions, every ISA build): exp 1.0 ulp, values within 4 ulp and derivatives within 6 ulp (SiLU's derivative
// in ulp of the sum of the magnitudes of its terms, where it changes sign), wherever e^-|x| is normal; below
// that sigmoid(x), SiLU(x) and their derivatives are 0 (absolute error below (1 + |x|) times the smallest normal
// number). NaN propagates to value and derivative; +-inf give the limits act_f gives (SiLU(-inf) is NaN in
// both).
// The functions are templates on the lane type, so translation units that include this header without using
// them (CUDA, HIP and Metal host code) never instantiate them.
template <class T>
struct VMath;
template <>
struct VMath<double> {
  typedef uint64_t vu __attribute__((vector_size(TM_SIMD_BYTES)));
  static constexpr int deg = 13, mbits = 52, bias = 1023;
  static constexpr double log2e = 0x1.71547652b82fep0, magic = 0x1.8p52;  // magic: 1.5 * 2^52 rounds to integers
  static constexpr double ln2_hi = 0x1.62e42feep-1, ln2_lo = 0x1.a39ef35793c76p-33;
  // exp(lo) is just above the smallest normal number, exp(hi) overflows
  static constexpr double lo = -708.39, hi = 710.0;
  // 1 / k! for k = 0..deg
  static constexpr double c[deg + 1] = {1.0,
                                        1.0,
                                        1.0 / 2.0,
                                        1.0 / 6.0,
                                        1.0 / 24.0,
                                        1.0 / 120.0,
                                        1.0 / 720.0,
                                        1.0 / 5040.0,
                                        1.0 / 40320.0,
                                        1.0 / 362880.0,
                                        1.0 / 3628800.0,
                                        1.0 / 39916800.0,
                                        1.0 / 479001600.0,
                                        1.0 / 6227020800.0};
};
template <>
struct VMath<float> {
  typedef uint32_t vu __attribute__((vector_size(TM_SIMD_BYTES)));
  static constexpr int deg = 7, mbits = 23, bias = 127;
  static constexpr float log2e = 0x1.715476p0f, magic = 0x1.8p23f;
  static constexpr float ln2_hi = 0x1.63p-1f, ln2_lo = -2.12194440e-4f;  // 0.693359375 + ln2_lo = ln2
  static constexpr float lo = -87.33f, hi = 89.0f;
  static constexpr float c[deg + 1] = {1.0f,       1.0f,         1.0f / 2.0f,   1.0f / 6.0f,
                                       1.0f / 24.0f, 1.0f / 120.0f, 1.0f / 720.0f, 1.0f / 5040.0f};
};

// m ? a : b lane by lane, m a comparison result (all bits set or clear per lane)
template <class T, class M>
inline typename Vec<T>::v vselect(M m, typename Vec<T>::v a, typename Vec<T>::v b) {
  typedef typename VMath<T>::vu vu;
  return (typename Vec<T>::v)(((vu)m & (vu)a) | (~(vu)m & (vu)b));
}
template <class T>
inline typename Vec<T>::v vabs(typename Vec<T>::v x) {
  typedef typename VMath<T>::vu vu;
  return (typename Vec<T>::v)((vu)x & ~(vu)splat<T>(T(-0.0)));
}
// exp(t) = (1 + q) s1 s2 and expm1(t) = q s1 s2 + (s1 s2 - 1), with q = expm1(r) and s1 s2 = 2^n
template <class T>
inline void exp_parts(typename Vec<T>::v t, typename Vec<T>::v& q, typename Vec<T>::v& s1,
                      typename Vec<T>::v& s2) {
  typedef VMath<T> M;
  typedef typename Vec<T>::v v;
  typedef typename M::vu vu;
  t = vselect<T>(t < splat<T>(M::lo), splat<T>(M::lo), t);  // NaN compares false and stays NaN
  t = vselect<T>(t > splat<T>(M::hi), splat<T>(M::hi), t);
  const v kf = t * splat<T>(M::log2e) + splat<T>(M::magic);  // magic + n
  const v nf = kf - splat<T>(M::magic);
  const v r = (t - nf * splat<T>(M::ln2_hi)) - nf * splat<T>(M::ln2_lo);
  v p = splat<T>(M::c[M::deg]);
  for (int k = M::deg - 1; k >= 2; --k) p = p * r + splat<T>(M::c[k]);
  q = r + (r * r) * p;
  // n + 2048 > 0 as an unsigned integer (no arithmetic shift: SSE2 has none for 64-bit lanes); split n into
  // floor(n / 2) and the rest, each within the normal exponent range
  const vu nu = (vu)kf - (vu)splat<T>(M::magic) + 2048u;
  const vu h1 = nu >> 1, h2 = nu - h1;  // floor(n / 2) + 1024, n - floor(n / 2) + 1024
  s1 = (v)(((h1 + unsigned(M::bias)) - 1024u) << M::mbits);
  s2 = (v)(((h2 + unsigned(M::bias)) - 1024u) << M::mbits);
}
template <class T>
inline typename Vec<T>::v vexp(typename Vec<T>::v t) {
  typename Vec<T>::v q, s1, s2;
  exp_parts<T>(t, q, s1, s2);
  // below lo: 0 (NaN compares false and stays NaN)
  return vselect<T>(t < splat<T>(VMath<T>::lo), splat<T>(T(0)), ((splat<T>(T(1)) + q) * s1) * s2);
}
// sp = sigmoid(x), sn = sigmoid(-x) = 1 - sigmoid(x)
template <class T>
inline void sigmoid_pair(typename Vec<T>::v x, typename Vec<T>::v& sp, typename Vec<T>::v& sn) {
  typedef typename Vec<T>::v v;
  const v one = splat<T>(T(1));
  const v e = vexp<T>(-vabs<T>(x));
  const v rd = one / (one + e);
  const auto pos = x >= splat<T>(T(0));  // false for NaN: sp = e rd = NaN
  sp = vselect<T>(pos, one, e) * rd;
  sn = vselect<T>(pos, e, one) * rd;
}
template <class T>
inline void sigmoid_vd(typename Vec<T>::v x, typename Vec<T>::v& f, typename Vec<T>::v& df) {
  typename Vec<T>::v sp, sn;
  sigmoid_pair<T>(x, sp, sn);
  f = sp;
  df = sp * sn;
}
template <class T>
inline void silu_vd(typename Vec<T>::v x, typename Vec<T>::v& f, typename Vec<T>::v& df) {
  typename Vec<T>::v sp, sn;
  sigmoid_pair<T>(x, sp, sn);
  f = x * sp;
  df = sp * (splat<T>(T(1)) + x * sn);
}
template <class T>
inline void tanh_vd(typename Vec<T>::v x, typename Vec<T>::v& f, typename Vec<T>::v& df) {
  typedef typename Vec<T>::v v;
  typedef typename VMath<T>::vu vu;
  const v one = splat<T>(T(1)), ax = vabs<T>(x);
  v q, s1, s2;
  const v t = -(ax + ax);
  exp_parts<T>(t, q, s1, s2);
  const auto under = t < splat<T>(VMath<T>::lo);  // exp(t) flushed to 0, expm1(t) = -1
  const v e2 = vselect<T>(under, splat<T>(T(0)), ((one + q) * s1) * s2);    // exp(-2|x|)
  const v em = vselect<T>(under, -one, (q * s1) * s2 + (s1 * s2 - one));  // expm1(-2|x|)
  const v rd = one / (splat<T>(T(2)) + em);
  const v th = vabs<T>(-em * rd);
  const vu sg = (vu)splat<T>(T(-0.0));
  f = (v)((vu)th | ((vu)x & sg));
  df = (splat<T>(T(4)) * e2) * (rd * rd);
}

}  // namespace turbomace::simd
