// Whole-vector helpers of the host ATM kernel, on the vectors of the CPU engine (cpp/src/cpu/simd.hpp:
// GCC/Clang vector extensions; 32 bytes, 4 doubles, on x86, where the baseline module lowers them to narrower
// instructions; 16 bytes, 2 doubles, on other architectures). The host dispersion library is float64 only and is
// built once per CPU module (baseline, x86-64-v3, x86-64-v4 with 256-bit vectors preferred), so everything here is
// compiled for the three instruction sets from one source.
//
// simd.hpp has no square root, fused multiply-add or cube root. The first two are correctly rounded IEEE
// operations, so the vector forms return the bits of std::sqrt and std::fma lane by lane; the cube root is
// documented at vcbrt.
#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>

#if defined(__SSE2__)
#include <immintrin.h>
#endif

#include "../../../src/cpu/simd.hpp"

namespace vanderfast::hsimd {

namespace sv = turbomace::simd;

typedef sv::Vec<double>::v vd;
typedef sv::VMath<double>::vu vu;  // 64-bit unsigned lanes
constexpr int W = sv::Vec<double>::W;

inline vd splat(double x) { return sv::splat<double>(x); }
inline vd load(const double* p) { return sv::load<double>(p); }
inline void store(double* p, vd x) { sv::store<double>(p, x); }
inline double hsum(vd x) { return sv::hsum<double>(x); }
template <class M>
inline vd select(M m, vd a, vd b) {
  return sv::vselect<double>(m, a, b);
}
inline vd vabs(vd x) { return sv::vabs<double>(x); }

// (r0, r1, r2, r3) <- the transpose of the 4 x 4 block whose rows they are: r0 gets lane 0 of each row, and
// so on. Turns four records of four doubles into one vector per field. Only with 256-bit registers: without
// them the compiler lowers these shuffles to element copies through memory (the gather of the ATM kernel was
// 6.7 times slower that way in the baseline build than copying the fields one by one, as the fallback does).
#if TM_SIMD_BYTES == 32 && defined(__AVX__)
#define VF_HOST_TRANSPOSE 1
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12)
#define VF_SHUFFLE4(a, b, i0, i1, i2, i3) __builtin_shufflevector(a, b, i0, i1, i2, i3)
#else
#define VF_SHUFFLE4(a, b, i0, i1, i2, i3) __builtin_shuffle(a, b, (::vanderfast::hsimd::vu){i0, i1, i2, i3})
#endif
inline void transpose(vd& r0, vd& r1, vd& r2, vd& r3) {
  const vd t0 = VF_SHUFFLE4(r0, r1, 0, 4, 2, 6);
  const vd t1 = VF_SHUFFLE4(r0, r1, 1, 5, 3, 7);
  const vd t2 = VF_SHUFFLE4(r2, r3, 0, 4, 2, 6);
  const vd t3 = VF_SHUFFLE4(r2, r3, 1, 5, 3, 7);
  r0 = VF_SHUFFLE4(t0, t2, 0, 1, 4, 5);
  r1 = VF_SHUFFLE4(t1, t3, 0, 1, 4, 5);
  r2 = VF_SHUFFLE4(t0, t2, 2, 3, 6, 7);
  r3 = VF_SHUFFLE4(t1, t3, 2, 3, 6, 7);
}
#undef VF_SHUFFLE4
#else
#define VF_HOST_TRANSPOSE 0
#endif

// Records of four doubles at ``rows[0..W)`` to one array per field: out0[l] = rows[l][0], ..., for the W
// lanes of one vector (``out3`` may be null).
inline void fields_of_rows(const double* const* rows, double* out0, double* out1, double* out2, double* out3) {
#if VF_HOST_TRANSPOSE
  vd r0 = load(rows[0]), r1 = load(rows[1]), r2 = load(rows[2]), r3 = load(rows[3]);
  transpose(r0, r1, r2, r3);
  store(out0, r0);
  store(out1, r1);
  store(out2, r2);
  if (out3 != nullptr) store(out3, r3);
#else
  for (int l = 0; l < W; ++l) {
    out0[l] = rows[l][0];
    out1[l] = rows[l][1];
    out2[l] = rows[l][2];
    if (out3 != nullptr) out3[l] = rows[l][3];
  }
#endif
}

// True when every lane of a comparison result is set.
template <class M>
inline bool all_lanes(M mask) {
#if defined(__AVX__) && TM_SIMD_BYTES == 32
  return _mm256_movemask_pd((__m256d)mask) == 0xf;
#else
  bool all = true;
  for (int l = 0; l < W; ++l) all = all && mask[l] != 0;
  return all;
#endif
}

// The lanes of a comparison result as bits (lane l -> bit l).
template <class M>
inline unsigned lane_bits(M mask) {
#if defined(__AVX__) && TM_SIMD_BYTES == 32
  return static_cast<unsigned>(_mm256_movemask_pd((__m256d)mask));
#else
  unsigned bits = 0;
  for (int l = 0; l < W; ++l) bits |= static_cast<unsigned>(mask[l] & 1) << l;
  return bits;
#endif
}

// Records of four doubles at ``base + 4 idx[l]``: record idx[l] += (a[l], b[l], c[l], d[l]) for the lanes
// l < ``lanes``, one lane after the other in lane order (two lanes may name the same record, as the periodic
// images of one atom do). With 256-bit registers the four vectors are transposed and each lane's update is
// one vector load, add and store; the additions are the scalar ones, so every entry gets the same bits as
// four separate scalar updates in the same order. ``base`` is 32-byte aligned.
inline void add_lanes_to_records(vd a, vd b, vd c, vd d, const std::int32_t* idx, int lanes, double* base) {
#if VF_HOST_TRANSPOSE
  transpose(a, b, c, d);
  const vd rows[4] = {a, b, c, d};
  for (int l = 0; l < lanes; ++l) {
    double* r = base + 4 * static_cast<std::size_t>(idx[l]);
    store(r, load(r) + rows[l]);
  }
#else
  for (int l = 0; l < lanes; ++l) {
    double* r = base + 4 * static_cast<std::size_t>(idx[l]);
    r[0] += a[l];
    r[1] += b[l];
    r[2] += c[l];
    r[3] += d[l];
  }
#endif
}

#if defined(__AVX2__) && TM_SIMD_BYTES == 32
// For each 4-bit lane mask: the permutation that moves the selected lanes to the front, in lane order, as
// 32-bit halves of the 64-bit lanes (vpermd) and as bytes of four 32-bit integers (pshufb).
struct PackTable {
  std::int32_t perm[16][8];
  std::uint8_t bytes[16][16];
  constexpr PackTable() : perm{}, bytes{} {
    for (int bits = 0; bits < 16; ++bits) {
      int n = 0;
      for (int l = 0; l < 4; ++l) {
        if (((bits >> l) & 1) == 0) continue;
        perm[bits][2 * n] = 2 * l;
        perm[bits][2 * n + 1] = 2 * l + 1;
        for (int b = 0; b < 4; ++b) bytes[bits][4 * n + b] = static_cast<std::uint8_t>(4 * l + b);
        n += 1;
      }
      for (; n < 4; ++n) {
        perm[bits][2 * n] = 0;
        perm[bits][2 * n + 1] = 1;
        for (int b = 0; b < 4; ++b) bytes[bits][4 * n + b] = static_cast<std::uint8_t>(b);
      }
    }
  }
};
constexpr PackTable kPackTable{};
#endif

// Append the lanes selected by ``mask`` (a comparison result) to two lists at ``count``, in lane order:
// the lane numbers ``first + lane`` to ``index`` and the lanes of ``value`` to ``values``. Returns the new
// count. Whole vectors are written, so both lists need W free entries beyond the count; what lies beyond the
// returned count is unspecified.
template <class M>
inline std::size_t append_selected(M mask, std::int32_t first, vd value, std::int32_t* index, double* values,
                                   std::size_t count) {
#if defined(__AVX2__) && TM_SIMD_BYTES == 32
  const int bits = _mm256_movemask_pd((__m256d)mask);
  const __m256i perm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kPackTable.perm[bits]));
  const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_castpd_si256((__m256d)value), perm);
  _mm256_storeu_pd(values + count, _mm256_castsi256_pd(packed));
  const __m128i numbers = _mm_add_epi32(_mm_set1_epi32(first), _mm_setr_epi32(0, 1, 2, 3));
  const __m128i shuffle = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kPackTable.bytes[bits]));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(index + count), _mm_shuffle_epi8(numbers, shuffle));
  return count + static_cast<std::size_t>(__builtin_popcount(static_cast<unsigned>(bits)));
#else
  for (int l = 0; l < W; ++l) {
    index[count] = first + l;
    values[count] = value[l];
    count += static_cast<std::size_t>(mask[l] & 1);
  }
  return count;
#endif
}

// Hardware fused multiply-add available to this translation unit.
#if defined(__FMA__) || defined(__aarch64__)
#define VF_HOST_FMA 1
#else
#define VF_HOST_FMA 0
#endif

// The value of ``x`` as an opaque operand: the compiler cannot see that it is a product, so it cannot fuse it
// into a following addition (no fused multiply-add is formed across this point; the value is unchanged).
// Without hardware FMA nothing is fused and this is a no-op.
template <class T>
inline T opaque(T x) {
#if VF_HOST_FMA && defined(__GNUC__)
#if defined(__AVX__)
  __asm__("" : "+x"(x));
#else
  __asm__("" : "+m"(x));
#endif
#endif
  return x;
}

// sqrt lane by lane (correctly rounded: the same bits as std::sqrt).
inline vd vsqrt(vd x) {
#if defined(__AVX__) && TM_SIMD_BYTES == 32
  return (vd)_mm256_sqrt_pd((__m256d)x);
#elif defined(__SSE2__)
  double t[W];
  store(t, x);
  for (int l = 0; l < W; l += 2) _mm_storeu_pd(t + l, _mm_sqrt_pd(_mm_loadu_pd(t + l)));
  return load(t);
#else
  vd r;
  for (int l = 0; l < W; ++l) r[l] = std::sqrt(x[l]);
  return r;
#endif
}

// fma(a, b, c) lane by lane (correctly rounded: the same bits as std::fma). Without hardware FMA this
// calls the C library per lane, as the scalar code does.
inline vd vfma(vd a, vd b, vd c) {
#if defined(__FMA__) && defined(__AVX__) && TM_SIMD_BYTES == 32
  return (vd)_mm256_fmadd_pd((__m256d)a, (__m256d)b, (__m256d)c);
#else
  vd r;
  for (int l = 0; l < W; ++l) r[l] = std::fma(a[l], b[l], c[l]);
  return r;
#endif
}

// p + e = a b exactly (p the rounded product): one FMA, or Dekker's product with Veltkamp's split where
// there is none. The split needs |a|, |b| < 2^996; vcbrt calls it on values in [1, 4].
inline void two_prod(vd a, vd b, vd& p, vd& e) {
  p = a * b;
#if VF_HOST_FMA
  e = vfma(a, b, -p);
#else
  const vd split = splat(134217729.0);  // 2^27 + 1
  const vd ta = a * split, tb = b * split;
  const vd ah = ta - (ta - a), bh = tb - (tb - b);
  const vd al = a - ah, bl = b - bh;
  e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
#endif
}

// Cube root of positive, finite, normal lanes.
//   x = m 2^(eb - 1023) with m in [1, 2) and biased exponent eb = 3 q + r, r in {0, 1, 2}:
//   cbrt(x) = cbrt(z) 2^(q - 341) with z = m 2^r in [1, 8) (1023 = 3 * 341).
//   y ~ z^(-1/3): the cubic through the Chebyshev nodes of m^(-1/3) on [1, 2] (relative error below 4e-4)
//   times 2^(-r/3), then two Newton steps y <- y (4 - z y^3) / 3, which need no division and take a
//   relative error e to 2 e^2 (3e-7, 2e-13). The seed and two steps instead of a line and three keep the
//   chain of dependent operations short: the loop that calls this is bound by that chain's latency.
//   c = z y^2 ~ cbrt(z), and one Newton step on c^3 = z with y^2 / 3 for 1 / (3 c^2):
//   c <- c - (c^3 - z) y^2 / 3. The residual c^3 - z is formed from exact products (two_prod), so the step
//   leaves an error of about 1e-24 before the final rounding: the result is the correctly rounded cube root
//   except within about 1e-8 ulp of a rounding boundary (measured against 80-bit cbrtl in
//   tests/dispersion/test_dispersion_cpu_paths.py: at most 0.5 ulp in the base, v3 and v4 builds).
// Plain IEEE operations only; q comes from the exponent bits through exact float arithmetic (no 64-bit
// integer division or conversion, which SSE2 and AVX2 lack).
//
// The work is split in two stages: vcbrt_start up to the Newton steps (z, y and the power-of-two
// scale) and vcbrt_finish (the correction and the scaling). vcbrt_normal is the one after the other, the same
// operations in the same order, so a loop over many values may run the stages in separate passes: each pass
// then has a shorter chain of dependent operations, and more of its iterations fit in the processor's
// scheduler at once. The results are the same bits.
inline void vcbrt_start(vd x, vd& z_out, vd& y_out, vd& scale_out) {
  const vu bits = (vu)x;
  const vu eb = bits >> 52;
  const vd m = (vd)((bits & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL);
  const vd two52 = splat(0x1p52), magic = splat(0x1.8p52), third = splat(1.0 / 3.0), one = splat(1.0);
  const vd ef = (vd)(eb | (vu)two52) - two52;  // eb as a double, exact
  // floor(eb / 3) = round((eb - 1) / 3): the fraction is 0, 1/3 or 2/3, never a tie
  const vd qk = (ef - one) * third + magic;
  const vd qf = qk - magic;
  const vd rem = ef - splat(3.0) * qf;
  const vu qi = (vu)qk - (vu)magic;
  const auto r1 = rem > splat(0.5), r2 = rem > splat(1.5);
  const vd z = m * select(r2, splat(4.0), select(r1, splat(2.0), one));
  const vd k = select(r2, splat(0.6299605249474366), select(r1, splat(0.7937005259840998), one));
  const vd t = (m + m) - splat(3.0);  // [-1, 1)
  vd y = ((splat(0.8733682) - splat(0.0970029) * t) + (t * t) * (splat(0.0232496) - splat(0.0060792) * t)) * k;
  const vd z3 = z * third, four_thirds = splat(4.0 / 3.0);
  for (int step = 0; step < 2; ++step) y = y * (four_thirds - z3 * (y * y * y));
  z_out = z;
  y_out = y;
  scale_out = (vd)((qi + 682u) << 52);
}

inline vd vcbrt_finish(vd z, vd y, vd scale) {
  const vd third = splat(1.0 / 3.0);
  const vd y2 = y * y;
  vd c = z * y2;
  vd c2, lo, p, pe;
  two_prod(c, c, c2, lo);
  two_prod(c2, c, p, pe);
  const vd residual = (p - z) + (pe + lo * c);
  c = c - residual * (y2 * third);
  return c * scale;
}

inline vd vcbrt_normal(vd x) {
  vd z, y, scale;
  vcbrt_start(x, z, y, scale);
  return vcbrt_finish(z, y, scale);
}

// True when every lane is a positive or negative normal number (the lanes vcbrt_normal takes).
inline bool all_normal(vd x) {
  const vd ax = vabs(x);
  return all_lanes((ax >= splat(DBL_MIN)) & (ax <= splat(DBL_MAX)));
}

// The sign of ``x`` on a non-negative ``magnitude`` (as vcbrt sets it).
inline vd with_sign_of(vd magnitude, vd x) { return (vd)((vu)magnitude | ((vu)x & (vu)splat(-0.0))); }

// Cube root lane by lane; zero, subnormal, infinite and NaN lanes take std::cbrt.
inline vd vcbrt(vd x) {
  const vd ax = vabs(x);
  if (!all_lanes((ax >= splat(DBL_MIN)) & (ax <= splat(DBL_MAX)))) {
    vd r;
    for (int l = 0; l < W; ++l) r[l] = std::cbrt(x[l]);
    return r;
  }
  const vu sign = (vu)x & (vu)splat(-0.0);
  return (vd)((vu)vcbrt_normal(ax) | sign);
}

}  // namespace vanderfast::hsimd
