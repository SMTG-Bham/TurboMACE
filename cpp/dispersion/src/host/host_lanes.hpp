// Vectors of doubles for the host's D3 loops: those of the host kernels (host_simd.hpp), or 64-byte ones in the AVX-512
// module. These loops are divisions and long products over runs of sites, so the wider vectors pay there.
#pragma once

#include <cstddef>
#include <cstdint>

#include "host_simd.hpp"

namespace vanderfast {

#if defined(__AVX512F__) && defined(__AVX512DQ__) && TM_SIMD_BYTES == 32
struct Lanes {
  using V = __m512d;
  using M = __mmask8;
  static constexpr std::size_t W = 8;
  static V splat(double x) { return _mm512_set1_pd(x); }
  static V load(const double* p) { return _mm512_loadu_pd(p); }
  static void store(double* p, V x) { _mm512_storeu_pd(p, x); }
  static V sqrt(V x) { return _mm512_sqrt_pd(x); }
  static V fma(V a, V b, V c) { return _mm512_fmadd_pd(a, b, c); }
  // exp(x) = 2^(k / 16) exp(r) for x < 700 within five units in the last place: the 16 powers from a table, and a
  // polynomial of the sixth degree as |r| < 0.022.
  static V exp(V x) {
    x = _mm512_max_pd(x, splat(-700.0));
    const V shifted = fma(x, splat(23.083120654223414), splat(0x1.8p52));  // the whole number in its low bits
    const V k = shifted - splat(0x1.8p52);
    const V r = _mm512_fnmadd_pd(k, splat(1.90821492927058781614e-10 / 16.0),
                                 _mm512_fnmadd_pd(k, splat(6.93147180369123816490e-01 / 16.0), x));
    const V r2 = r * r;
    const V high = fma(fma(splat(1.0 / 720.0), r, splat(1.0 / 120.0)), r2, fma(splat(1.0 / 24.0), r, splat(1.0 / 6.0)));
    const V p = fma(high, r2 * r, fma(r2, splat(0.5), r));
    const __m512i bits = _mm512_castpd_si512(shifted);
    const V part = _mm512_permutex2var_pd(_mm512_loadu_pd(powers), bits, _mm512_loadu_pd(powers + 8));
    const V scale = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(part),
                                                         _mm512_slli_epi64(_mm512_srli_epi64(bits, 4), 52)));
    return fma(scale, p, scale);
  }
  // 1 / x and 1 / sqrt(x) within two units in the last place, for normal x: the estimates of the processor (2^-14) with
  // one step of fourth order, in a third of the time of a division.
  static V inverse(V x) {
    const V y = _mm512_rcp14_pd(x);
    const V e = _mm512_fnmadd_pd(x, y, splat(1.0));
    const V once = fma(y, e, y);
    return fma(once, e * e, once);
  }
  static V inverse_sqrt(V x) {
    const V y = _mm512_rsqrt14_pd(x);
    const V h = _mm512_fnmadd_pd(x * y, y, splat(1.0));
    return fma(y * h, fma(fma(h, splat(5.0 / 16.0), splat(3.0 / 8.0)), h, splat(0.5)), y);
  }
  static M first(std::size_t lanes) { return static_cast<M>((1u << lanes) - 1u); }  // at most W
  static M except(M a, M b) { return static_cast<M>(a & ~b); }
  static M less(V a, V b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
  static M at_most(V a, V b) { return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); }
  static M both(M a, M b) { return a & b; }
  static V min(V a, V b) { return _mm512_min_pd(a, b); }
  static V max(V a, V b) { return _mm512_max_pd(a, b); }
  static V where(M m, V x) { return _mm512_maskz_mov_pd(m, x); }
  static bool any(M m) { return m != 0; }
  static int count(M m) { return __builtin_popcount(m); }
  static hsimd::vd half(V x) {
    return (hsimd::vd)_mm256_add_pd(_mm512_castpd512_pd256(x), _mm512_extractf64x4_pd(x, 1));
  }

  alignas(64) static constexpr double powers[16] = {  // 2^(k / 16)
      1.0, 1.0442737824274138, 1.0905077326652577, 1.1387886347566916,
      1.189207115002721, 1.241857812073484, 1.2968395546510096, 1.3542555469368927,
      1.4142135623730951, 1.4768261459394993, 1.5422108254079407, 1.6104903319492543,
      1.681792830507429, 1.7562521603732995, 1.8340080864093424, 1.9152065613971474};
};
#else
struct Lanes {
  using V = hsimd::vd;
  using M = hsimd::vu;
  static constexpr std::size_t W = hsimd::W;
  static V splat(double x) { return hsimd::splat(x); }
  static V load(const double* p) { return hsimd::load(p); }
  static void store(double* p, V x) { hsimd::store(p, x); }
  static V sqrt(V x) { return hsimd::vsqrt(x); }
  static V fma(V a, V b, V c) { return hsimd::sv::vmadd(a, b, c); }
  static V exp(V x) { return hsimd::sv::vexp<double>(x); }
  static V inverse(V x) { return splat(1.0) / x; }
  static V inverse_sqrt(V x) { return splat(1.0) / sqrt(x); }
  static M first(std::size_t lanes) {
    M m;
    for (std::size_t l = 0; l < W; ++l) m[l] = l < lanes ? ~std::uint64_t{0} : 0;
    return m;
  }
  static M less(V a, V b) { return (M)(a < b); }
  static M at_most(V a, V b) { return (M)(a <= b); }
  static M both(M a, M b) { return a & b; }
  static M except(M a, M b) { return a & ~b; }
  static V min(V a, V b) { return a < b ? a : b; }
  static V max(V a, V b) { return a > b ? a : b; }
  static V where(M m, V x) { return (V)(m & (M)x); }
  static bool any(M m) { return hsimd::lane_bits(m) != 0; }
  static int count(M m) { return __builtin_popcount(hsimd::lane_bits(m)); }
  static hsimd::vd half(V x) { return x; }
};
#endif

inline double lane_sum(Lanes::V x) { return hsimd::hsum(Lanes::half(x)); }

}  // namespace vanderfast
