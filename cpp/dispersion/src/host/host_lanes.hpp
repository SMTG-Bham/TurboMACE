// Vectors of doubles for the host's D3 loops: those of the host kernels (host_simd.hpp), or 64-byte ones in the AVX-512
// module. These loops are divisions and long products over runs of sites, so the wider vectors pay there.
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "host_simd.hpp"

namespace vanderfast {

#if defined(__AVX512F__) && defined(__AVX512DQ__) && TM_SIMD_BYTES == 32
struct Lanes {
  using T = double;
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
  // About x^(-1/6), within 4%: a sixth of the bits of a number is about a sixth of its logarithm.
  static V sixth_root_seed(V x) {
    const V bits = _mm512_cvtepi64_pd(_mm512_castpd_si512(x));
    return _mm512_castsi512_pd(_mm512_cvtpd_epi64(fma(bits, splat(-1.0 / 6.0), splat(5374779105882532864.0))));
  }
  // Polynomials of ``Terms`` coefficients, each a row of sixteen in ``table``, in steps of x: of 1/2 around its multiples
  // for 0 <= x < 7.75, and of a quarter of each power of two for 2 <= u < 32, from their lower ends.
  template <int Terms>
  static V near_polynomial(V x, const double* table) {
    const V shifted = x + splat(0x1.8p51);
    return polynomial<Terms>(x - (shifted - splat(0x1.8p51)), _mm512_castpd_si512(shifted), table);
  }
  template <int Terms>
  static V far_polynomial(V u, const double* table) {
    const __m512i bits = _mm512_castpd_si512(u);
    const V low = _mm512_castsi512_pd(_mm512_and_si512(bits, _mm512_set1_epi64(-(1ll << 50))));
    return polynomial<Terms>(u - low, _mm512_srli_epi64(bits, 50), table);
  }
  template <int Terms>
  static V polynomial(V x, __m512i step, const double* table) {
    const auto row = [&](int c) {
      return _mm512_permutex2var_pd(_mm512_load_pd(table + 16 * c), step, _mm512_load_pd(table + 16 * c + 8));
    };
    V p = row(Terms - 1);
    for (int c = Terms - 2; c >= 0; --c) p = fma(p, x, row(c));
    return p;
  }
  static M first(std::size_t lanes) { return static_cast<M>((1u << lanes) - 1u); }  // at most W
  static V pick(M m, V a, V b) { return _mm512_mask_blend_pd(m, b, a); }  // a where m, else b
  static M except(M a, M b) { return static_cast<M>(a & ~b); }
  static M less(V a, V b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
  static M at_most(V a, V b) { return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); }
  static M both(M a, M b) { return a & b; }
  static V min(V a, V b) { return _mm512_min_pd(a, b); }
  static V max(V a, V b) { return _mm512_max_pd(a, b); }
  static V where(M m, V x) { return _mm512_maskz_mov_pd(m, x); }
  static bool any(M m) { return m != 0; }
  static unsigned bits(M m) { return m; }
  static int count(M m) { return __builtin_popcount(m); }
  static double sum(V x) { return hsimd::hsum(half(x)); }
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
  using T = double;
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
#if defined(__AVX2__) && defined(__FMA__)
  // Within two units in the last place for x in the range of single precision: the estimate of the processor (2^-11)
  // with one step of fifth order, in half of the time of a square root and a division.
  static V inverse_sqrt(V x) {
    const V y = (V)_mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps((__m256d)x)));
    const V h = fma(-(x * y), y, splat(1.0));
    const V high = fma(splat(35.0 / 128.0), h, splat(5.0 / 16.0)), low = fma(splat(3.0 / 8.0), h, splat(0.5));
    return fma(y * h, fma(high, h * h, low), y);
  }
#else
  static V inverse_sqrt(V x) { return splat(1.0) / sqrt(x); }
#endif
  static V sixth_root_seed(V x) {  // the same with the upper halves of the bits, as numbers from 2^52 on
    const M high = ((M)x >> 32) | (M)splat(0x1p52);
    const V seed = fma((V)high, splat(-1.0 / 6.0), splat(0x1p52 * (7.0 / 6.0) + 1251413279.0));
    return (V)((M)seed << 32);
  }
  template <int Terms>
  static V near_polynomial(V x, const double* table) {
    const V shifted = x + splat(0x1.8p51);
    return polynomial<Terms>(x - (shifted - splat(0x1.8p51)), (M)shifted, table);
  }
  template <int Terms>
  static V far_polynomial(V u, const double* table) {
    const M bits = (M)u;
    return polynomial<Terms>(u - (V)((bits >> 50) << 50), bits >> 50, table);
  }
  template <int Terms>
  static V polynomial(V x, M step, const double* table) {
    step &= 15;
    const auto row = [&](int c) {
#if defined(__AVX2__)
      return (V)_mm256_i64gather_pd(table + 16 * c, (__m256i)step, 8);
#else
      V value;
      for (std::size_t l = 0; l < W; ++l) value[l] = table[static_cast<std::size_t>(16 * c) + step[l]];
      return value;
#endif
    };
    V p = row(Terms - 1);
    for (int c = Terms - 2; c >= 0; --c) p = fma(p, x, row(c));
    return p;
  }
  static V pick(M m, V a, V b) { return (V)((m & (M)a) | (~m & (M)b)); }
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
  static unsigned bits(M m) { return static_cast<unsigned>(hsimd::lane_bits(m)); }
  static int count(M m) { return __builtin_popcount(bits(m)); }
  static double sum(V x) { return hsimd::hsum(x); }
  static hsimd::vd half(V x) { return x; }
};
#endif

inline double lane_sum(Lanes::V x) { return Lanes::sum(x); }

// The same for floats, twice as many of them. Reciprocals, inverse square roots and sixth roots are within two units in
// the last place.
#if defined(__AVX512F__) && defined(__AVX512DQ__) && TM_SIMD_BYTES == 32
struct SingleLanes {
  using T = float;
  using V = __m512;
  using M = __mmask16;
  static constexpr std::size_t W = 16;
  static V splat(double x) { return _mm512_set1_ps(static_cast<float>(x)); }
  static V load(const float* p) { return _mm512_loadu_ps(p); }
  static void store(float* p, V x) { _mm512_storeu_ps(p, x); }
  static V fma(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }
  static V inverse(V x) {
    const V y = _mm512_rcp14_ps(x);
    return fma(y, _mm512_fnmadd_ps(x, y, splat(1.0)), y);
  }
  static V inverse_sqrt(V x) {
    const V y = _mm512_rsqrt14_ps(x);
    return fma(y * splat(0.5), _mm512_fnmadd_ps(x * y, y, splat(1.0)), y);
  }
  static V sixth_root_seed(V x) {  // the scheme of Lanes
    const V bits = _mm512_cvtepi32_ps(_mm512_castps_si512(x));
    return _mm512_castsi512_ps(_mm512_cvtps_epi32(fma(bits, splat(-1.0 / 6.0), splat(1242414667.0))));
  }
  static M first(std::size_t lanes) { return static_cast<M>((1u << lanes) - 1u); }  // at most W
  static V pick(M m, V a, V b) { return _mm512_mask_blend_ps(m, b, a); }
  static M except(M a, M b) { return static_cast<M>(a & ~b); }
  static M at_most(V a, V b) { return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ); }
  static M both(M a, M b) { return a & b; }
  static V where(M m, V x) { return _mm512_maskz_mov_ps(m, x); }
  static int count(M m) { return __builtin_popcount(m); }
  static double sum(V x) {
    return lane_sum(_mm512_cvtps_pd(_mm512_castps512_ps256(x)) + _mm512_cvtps_pd(_mm512_extractf32x8_ps(x, 1)));
  }
};
#else
struct SingleLanes {
  using T = float;
  using V = hsimd::sv::Vec<float>::v;
  typedef std::int32_t M __attribute__((vector_size(TM_SIMD_BYTES)));
  static constexpr std::size_t W = hsimd::sv::Vec<float>::W;
  static V splat(double x) { return hsimd::sv::splat<float>(static_cast<float>(x)); }
  static V load(const float* p) { return hsimd::sv::load<float>(p); }
  static void store(float* p, V x) { hsimd::sv::store<float>(p, x); }
  static V fma(V a, V b, V c) { return hsimd::sv::vmadd(a, b, c); }
#if defined(__AVX2__) && defined(__FMA__)
  static V inverse(V x) {
    const V y = (V)_mm256_rcp_ps((__m256)x), e = fma(-x, y, splat(1.0));
    return fma(y, fma(e, e, e), y);
  }
  static V inverse_sqrt(V x) {
    const V y = (V)_mm256_rsqrt_ps((__m256)x), h = fma(-(x * y), y, splat(1.0));
    return fma(y * h, fma(h, splat(3.0 / 8.0), splat(0.5)), y);
  }
#else
  static V inverse(V x) { return splat(1.0) / x; }
  static V inverse_sqrt(V x) {
    V y;
    for (std::size_t l = 0; l < W; ++l) y[l] = 1.0f / std::sqrt(x[l]);
    return y;
  }
#endif
  static V sixth_root_seed(V x) {
    const V bits = __builtin_convertvector((M)x, V);
    return (V)__builtin_convertvector(fma(bits, splat(-1.0 / 6.0), splat(1242414667.0)), M);
  }
  static M first(std::size_t lanes) {
    M m;
    for (std::size_t l = 0; l < W; ++l) m[l] = l < lanes ? -1 : 0;
    return m;
  }
  static V pick(M m, V a, V b) { return (V)((m & (M)a) | (~m & (M)b)); }
  static M except(M a, M b) { return a & ~b; }
  static M at_most(V a, V b) { return (M)(a <= b); }
  static M both(M a, M b) { return a & b; }
  static V where(M m, V x) { return (V)(m & (M)x); }
  static int count(M m) {
#if defined(__AVX__) && TM_SIMD_BYTES == 32
    return __builtin_popcount(static_cast<unsigned>(_mm256_movemask_ps((__m256)m)));
#else
    int lanes = 0;
    for (std::size_t l = 0; l < W; ++l) lanes -= m[l];
    return lanes;
#endif
  }
  static double sum(V x) {
    double total = 0.0;
    for (std::size_t l = 0; l < W; ++l) total += static_cast<double>(x[l]);
    return total;
  }
};
#endif

// x^(-1/6) within two units in the last place, for normal x > 0: two steps of the series of (1 - e)^(-1/6), where
// e = 1 - x t^6 is the error of t^-6.
template <class L>
inline typename L::V inverse_sixth_root(typename L::V x) {
  using V = typename L::V;
  const auto c = [](double value) { return L::splat(value); };
  const auto error = [&](V t) {
    const V t2 = t * t;
    return L::fma(-(x * t2), t2 * t2, c(1.0));
  };
  V t = L::sixth_root_seed(x);
  V e = error(t);
  V series = L::fma(e, c(1729.0 / 31104.0), c(91.0 / 1296.0));
  series = L::fma(L::fma(series, e, c(7.0 / 72.0)), e, c(1.0 / 6.0));
  t = L::fma(t * e, series, t);
  e = error(t);
  if constexpr (sizeof(typename L::T) == 4) return L::fma(t * e, c(1.0 / 6.0), t);
  return L::fma(t * e, L::fma(L::fma(e, c(91.0 / 1296.0), c(7.0 / 72.0)), e, c(1.0 / 6.0)), t);
}

// f(M) with M references at least, which the loops over them are unrolled for.
template <class F>
void with_references(int nref, F&& f) {
  switch (nref) {
    case 1: f(std::integral_constant<int, 1>{}); break;
    case 2: f(std::integral_constant<int, 2>{}); break;
    case 3: f(std::integral_constant<int, 3>{}); break;
    case 4: f(std::integral_constant<int, 4>{}); break;
    case 5: f(std::integral_constant<int, 5>{}); break;
    case 6: f(std::integral_constant<int, 6>{}); break;
    case 7: f(std::integral_constant<int, 7>{}); break;
    default: f(std::integral_constant<int, 8>{}); break;
  }
}

}  // namespace vanderfast
