#pragma once

// Shared by nvcc and NVRTC. CUDA supplies the vector types and device builtins;
// this header has no host-library or runtime filesystem dependency.
namespace turbomace::cuda_detail {

#if !defined(__HIPCC__)
// One unsigned atomic sum per sender component. The signed value uses 36
// fractional bits. Each edge contributes at most once to a given component.
// Bound the contribution using all graph slots (including skin) so the check
// is independent of the order of the atomics and needs no degree reduction.
struct Fixed32 {
  unsigned long long* sums;
  float bound;

  __host__ __device__ static constexpr float limit(long long slots) {
    // Leave one guard bit for rounding. Even if every edge goes to one
    // sender, the sum of absolute quantised contributions fits in int64.
    float bound = 0x1p26f;  // 2^(62 - 36)
    for (long long n = slots - 1; n > 0; n >>= 1) bound *= 0.5f;
    return bound;
  }
  __device__ __forceinline__ void add(long long i, int* bad, float x) const {
    // A saturating conversion could hide two cancelling outliers. Check
    // each value before converting, including NaN and both infinities.
    if (!(x > -bound && x < bound)) {
      atomicOr(bad, 1);
      return;
    }
    atomicAdd(sums + i, static_cast<unsigned long long>(__float2ll_rn(x * 0x1p36f)));
  }
  __device__ __forceinline__ static float value(unsigned long long sum) {
    return static_cast<float>(static_cast<long long>(sum)) * 0x1p-36f;
  }
};
#endif

// Interval location remains float64; coefficients and the polynomial use the
// feature precision. These objects are also passed by value to JIT kernels.
template <class Real, int Segments>
struct DeviceSpline {
  const Real* table = nullptr;
  const int* pair_table = nullptr;
  long long n_int = 0, n_out = 0;
  int n_el = 0;
  double r_cut = 0, seg_len = 0, inv_seg_len = 0;
  long long seg_start[Segments + 1];
  int seg_n[Segments];
  double seg_inv_h[Segments];
  const double2* pseg = nullptr;  // [ordered pair][segment]: {inv_h, packed int32 start/n}
  double pseg_len = 0, inv_pseg_len = 0;
  int nsp = 0;
  // fp64 row layout: column c's (a, b) at row[c * cstride], its (c, d) at row[c * cstride + cdoff]. Interleaved
  // [n_out][4]: cstride 4, cdoff 2; planes [2][n_out][2] (TM_SPLINE_PLANES, W3): cstride 2, cdoff 2 * n_out, so a
  // warp's 16-byte loads of 32 columns are each one contiguous 512-byte span. fp32 keeps [n_out][4] (one float4).
  int cstride = 4;
  long long cdoff = 2;
  // mixed precision (#746, TM_MX_H16=1; CConv::mx16_build): a compact copy of the fp32 table for the NVRTC conv
  // kernels generated for it, about each interval's midpoint s = t - 1/2. Row q at mxt + q * stride: [n_out] float2
  // (a, b), [n_out] fp16 pairs (c, d) scaled by a power of two per row, the row's unscale at [3 n_out]. null: none.
  const float* mxt = nullptr;

  // Quintic B-spline rows (cstride 1; common/bspline_grid.hpp): a row holds one coefficient per column in fp64, and
  // in fp32 the coefficients and, from cdoff on, their differences to the next row. The interval of row q reads the
  // six rows q ... q + 5 (fp32: the differences of five and one coefficient). Rows are 4 * n_out reals apart, so
  // locate finds them as for the cubic tables. Generated programs fix the kind of table with TM_BSPLINE_ROWS.
#if defined(TM_BSPLINE_ROWS)
  __host__ __device__ static constexpr bool bspline() { return TM_BSPLINE_ROWS; }
#elif defined(__HIPCC__)
  __host__ __device__ static constexpr bool bspline() { return false; }
#else
  __host__ __device__ bool bspline() const { return cstride == 1; }
#endif
  // Every sum of products below names its fused operations. The compiler may fuse a * b + c * d in two ways and picks
  // one by the surrounding code, so kernels that read the same rows would differ in the last bit.
  __device__ __forceinline__ static Real madd(Real a, Real b, Real c) {
    if constexpr (sizeof(Real) == sizeof(float))
      return fmaf(a, b, c);
    else
      return fma(a, b, c);
  }
  __device__ __forceinline__ static Real poly(Real t, double c0, double c1, double c2, double c3, double c4, double c5) {
    return madd(t, madd(t, madd(t, madd(t, madd(t, Real(c5), Real(c4)), Real(c3)), Real(c2)), Real(c1)), Real(c0));
  }
  // the rows' factors at t for the value (w) and, times 1 / h, for the derivative (d)
  __device__ __forceinline__ static void bspline_value(Real t, Real* w) {
    const Real u = Real(1) - t, s = Real(1. / 120), t2 = t * t, u2 = u * u;
    if constexpr (sizeof(Real) == sizeof(float)) {
      w[0] = -s * (u2 * u2 * u);
      w[1] = -s * poly(t, 27, -55, 30, 10, -15, 4);
      w[2] = s * poly(t, 27, 55, 30, -10, -15, 6);
      w[3] = s * poly(t, 1, 5, 10, 10, 5, -4);
      w[4] = s * (t2 * t2 * t);
      w[5] = Real(1);
    } else {
      w[0] = s * (u2 * u2 * u);
      w[1] = s * poly(t, 26, -50, 20, 20, -20, 5);
      w[2] = s * madd(t2, madd(t2, madd(t, Real(-10), Real(30)), Real(-60)), Real(66));
      w[3] = s * poly(t, 26, 50, 20, -20, -20, 10);
      w[4] = s * poly(t, 1, 5, 10, 10, 5, -5);
      w[5] = s * (t2 * t2 * t);
    }
  }
  __device__ __forceinline__ static void bspline_slope(Real t, Real* d) {
    const Real u = Real(1) - t, s = Real(1. / 24), t2 = t * t, u2 = u * u;
    const Real p1 = madd(t, madd(t, madd(t, madd(t, Real(-4), Real(12)), Real(-6)), Real(-12)), Real(11));
    const Real p2 = madd(t, madd(t, madd(t, madd(t, Real(6), Real(-12)), Real(-6)), Real(12)), Real(11));
    const Real p3 = madd(t, madd(t, madd(t, madd(t, Real(-4), Real(4)), Real(6)), Real(4)), Real(1));
    if constexpr (sizeof(Real) == sizeof(float)) {
      d[0] = s * (u2 * u2);
      d[1] = s * p1;
      d[2] = s * p2;
      d[3] = s * p3;
      d[4] = s * (t2 * t2);
      d[5] = Real(0);
    } else {
      d[0] = -s * (u2 * u2);
      d[1] = s * madd(u2, u2, -p1);
      d[2] = s * (p1 - p2);
      d[3] = s * (p2 - p3);
      d[4] = s * madd(-t2, t2, p3);
      d[5] = s * (t2 * t2);
    }
  }
  // the six numbers the factors apply to
  __device__ __forceinline__ void bspline_rows(const Real* row, long long c, Real* z) const {
    const long long st = 4 * n_out;
    if constexpr (sizeof(Real) == sizeof(float)) {
      const Real* p = row + cdoff;
      z[5] = (row + 2 * st)[c];
      z[0] = p[c];
      z[1] = (p + st)[c];
      z[2] = (p + 2 * st)[c];
      z[3] = (p + 3 * st)[c];
      z[4] = (p + 4 * st)[c];
    } else {
      z[0] = row[c];
      z[1] = (row + st)[c];
      z[2] = (row + 2 * st)[c];
      z[3] = (row + 3 * st)[c];
      z[4] = (row + 4 * st)[c];
      z[5] = (row + 5 * st)[c];
    }
  }
  // Sum of the products, the largest terms last. fp32 values: the coefficient z[5] plus the differences' terms
  __device__ __forceinline__ static Real bspline_dot(const Real* z, const Real* w) {
    if constexpr (sizeof(Real) == sizeof(float))
      return z[5] + madd(w[2], z[2], madd(w[1], z[1], madd(w[3], z[3], madd(w[0], z[0], w[4] * z[4]))));
    else
      return madd(w[2], z[2], madd(w[3], z[3], madd(w[1], z[1], madd(w[4], z[4], madd(w[0], z[0], w[5] * z[5])))));
  }
  __device__ __forceinline__ static Real bspline_dslope(const Real* z, const Real* d) {
    if constexpr (sizeof(Real) == sizeof(float))
      return madd(d[2], z[2], madd(d[1], z[1], madd(d[3], z[3], madd(d[0], z[0], d[4] * z[4]))));
    else
      return madd(d[2], z[2], madd(d[3], z[3], madd(d[1], z[1], madd(d[4], z[4], madd(d[0], z[0], d[5] * z[5])))));
  }
  // column c at the factors w (and d: the derivative in t)
  __device__ __forceinline__ Real bspline_at(const Real* row, const Real* w, long long c) const {
    Real z[6];
    bspline_rows(row, c, z);
    return bspline_dot(z, w);
  }
  __device__ __forceinline__ void bspline_both(const Real* row, const Real* w, const Real* d, long long c, Real& v,
                                               Real& dv) const {
    Real z[6];
    bspline_rows(row, c, z);
    v = bspline_dot(z, w);
    dv = bspline_dslope(z, d);
  }

  // For one of the two checked, disjoint angular ranges, drop either
  // one or both doubles per angular column from the second plane.
  // Scalar columns always keep all four original doubles.
  int short_lo = 0, short_hi = 0;
  __host__ __device__ static int record_bytes(int lo) {
    return lo == 513 ? 16 : (lo == 512 ? 24 : 0);
  }
  __host__ __device__ static int saved(int lo, int hi) {
    return (hi - lo) * (record_bytes(lo) == 16 ? 2 : 1);
  }
  __host__ __device__ bool paired_layout() const {
    return cstride == 2 && cdoff == 2 * n_out + saved(short_lo, short_hi) / 2;
  }
#if !defined(__HIPCC__)
  // A 16-byte record is the pair a, b. The lowest 17 bits of a are the upper bits of the float d, and the lowest 25 bits
  // of b those of c. They stay in a and b, whose other bits the builder rounds with them in place.
  __device__ __forceinline__ static float2 low_cd(const double2& ab) {
    return make_float2(__uint_as_float(unsigned(__double2loint(ab.y)) << 7),
                       __uint_as_float(unsigned(__double2loint(ab.x)) << 15));
  }
  __device__ __forceinline__ double2 pair_ab(const Real* row, long long col) const {
#if !defined(TM_FULL_CD) && !defined(TM_COMPACT_CD)
    if (record_bytes(short_lo) == 16 && col >= short_lo && col < short_hi) return reinterpret_cast<const double2*>(row)[col];
#endif
#if defined(TM_COMPACT_CD) || defined(TM_FULL_CD)
    return reinterpret_cast<const double2*>(row)[col];
#else
    return *reinterpret_cast<const double2*>(row + col * cstride);
#endif
  }
  __device__ __forceinline__ double2 pair_cd(const Real* row, long long col) const {
#if !defined(TM_FULL_CD)
#if !defined(TM_COMPACT_CD)
    if (col >= short_lo && col < short_hi)
#endif
    {
#if !defined(TM_COMPACT_CD) || TM_COMPACT_CD == 16
#if !defined(TM_COMPACT_CD)
      if (record_bytes(short_lo) == 16)
#endif
      {
        const float2 z = low_cd(reinterpret_cast<const double2*>(row)[col]);
        return make_double2(z.x, z.y);
      }
#endif
      const auto z = *reinterpret_cast<const float2*>(row + cdoff + short_lo + col);
      return make_double2(z.x, z.y);
    }
#endif
#if defined(TM_FULL_CD)
    return reinterpret_cast<const double2*>(row)[n_out + col];
#else
    const int adjust = col >= short_hi ? saved(short_lo, short_hi) : 0;
    return *reinterpret_cast<const double2*>(row + col * cstride + cdoff - adjust);
#endif
  }
#if defined(TM_COMPACT_CD)
  // The same polynomial with c + td in fp32, where it has a smaller error than the stored c: fewer fp64 operations
  __device__ __forceinline__ void short_row(const Real* row, long long col, double2& ab, float2& cd) const {
    ab = reinterpret_cast<const double2*>(row)[col];
#if TM_COMPACT_CD == 16
    cd = low_cd(ab);
#else
    cd = *reinterpret_cast<const float2*>(row + cdoff + short_lo + col);
#endif
  }
  // f: t in fp32
  __device__ __forceinline__ double short_value(const Real* row, long long col, double t, float f) const {
    double2 ab;
    float2 cd;
    short_row(row, col, ab, cd);
    return ab.x + t * (ab.y + t * double(cd.x + f * cd.y));
  }
  // and the slope in t, b + 2t (c + 3t/2 d)
  __device__ __forceinline__ void short_both(const Real* row, long long col, double t, float f, double& w, double& dw) const {
    double2 ab;
    float2 cd;
    short_row(row, col, ab, cd);
    w = ab.x + t * (ab.y + t * double(cd.x + f * cd.y));
    dw = ab.y + (t + t) * double(cd.x + 1.5f * f * cd.y);
  }
#endif
#endif

  // q: the row's index in the table (row = table + q * 4 * n_out)
  __device__ __forceinline__ bool locate_q(int s, int t, double r, long long& q, Real& tt, Real& ih) const {
    if (r >= r_cut) return false;
    if (pseg) {
      int sg = int(r * inv_pseg_len);
      if (sg >= nsp) sg = nsp - 1;
      const double2 rec = __ldg(pseg + (s * n_el + t) * nsp + sg);
      const double inv_h = rec.x;
      const int2 sn = *reinterpret_cast<const int2*>(&rec.y);
      const double x = (r - sg * pseg_len) * inv_h;
      long long i = (long long)x;
      if (i >= sn.y) i = sn.y - 1;
      tt = Real(x - double(i));
      ih = Real(inv_h);
      q = (long long)sn.x + i;
      return true;
    }
    const int tab = pair_table[s * n_el + t];
    int sg = int(r * inv_seg_len);
    if (sg >= Segments) sg = Segments - 1;
    const double x = (r - sg * seg_len) * seg_inv_h[sg];
    long long i = (long long)x;
    if (i >= seg_n[sg]) i = seg_n[sg] - 1;
    tt = Real(x - double(i));
    ih = Real(seg_inv_h[sg]);
    q = (long long)((unsigned long long)tab * n_int + seg_start[sg] + i);
    return true;
  }
  __device__ __forceinline__ bool locate(int s, int t, double r, const Real*& row, Real& tt, Real& ih) const {
    long long q = 0;
    if (!locate_q(s, t, r, q, tt, ih)) return false;
    row = table + q * 4 * n_out;
    return true;
  }
  template <bool Packed = true>
  __device__ __forceinline__ void coef(const Real* row, long long c, Real& a, Real& b, Real& cc, Real& d) const {
    if constexpr (sizeof(Real) == sizeof(float)) {
      const float4 v = reinterpret_cast<const float4*>(row)[c];
      a = v.x; b = v.y; cc = v.z; d = v.w;
    } else {
#if !defined(TM_FULL_CD) && !defined(__HIPCC__)
      if constexpr (Packed) {
        const double2 v0 = pair_ab(row, c);
        const double2 v1 = pair_cd(row, c);
        a = v0.x; b = v0.y; cc = v1.x; d = v1.y;
        return;
      }
#endif
      const double2 v0 = *reinterpret_cast<const double2*>(row + c * cstride);
      const double2 v1 = *reinterpret_cast<const double2*>(row + c * cstride + cdoff);
      a = v0.x; b = v0.y; cc = v1.x; d = v1.y;
    }
  }
  template <bool Packed = true>
  __device__ __forceinline__ Real val(const Real* row, Real t, long long c) const {
    if (bspline()) {
      Real w[6];
      bspline_value(t, w);
      return bspline_at(row, w, c);
    }
    Real a, b, cc, d;
    coef<Packed>(row, c, a, b, cc, d);
    return a + t * (b + t * (cc + t * d));
  }
  template <bool Packed = true>
  __device__ __forceinline__ Real der(const Real* row, Real t, Real ih, long long c) const {
    if (bspline()) {
      Real w[6], z[6];
      bspline_slope(t, w);
      bspline_rows(row, c, z);
      return bspline_dslope(z, w) * ih;
    }
    Real a, b, cc, d;
    coef<Packed>(row, c, a, b, cc, d);
    (void)a;
    return (b + t * (2 * cc + 3 * t * d)) * ih;
  }
};

template <class Real>
struct DeviceWeights {
  const Real* Wm = nullptr;
  Real* gWm = nullptr;
  const Real* dWm = nullptr;
  long long wstride = 0;
  long long ovw = 0;
};

// Receiver n's edges are [begin[n], end[n]). In an ordinary list end is begin + 1. Where the geometry pass moved each
// row's inactive skin edges to its back, end is a separate array and the rest of the row is not read.
struct RowRange {
  const long long* begin = nullptr;
  const long long* end = nullptr;
};

template <class Index>
__device__ __forceinline__ Index csr_row(const Index* __restrict__ row_ptr, Index n, Index e) {
  Index lo = 0, hi = n - 1;
  while (lo < hi) {
    const Index mid = (lo + hi + 1) >> 1;
    if (row_ptr[mid] <= e) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// BEGIN generated by scripts/codegen_sph_dvec.py -- do not edit
// dE/dvec of one edge from dE/dY (g[k], k in [1, (L+1)^2); g[0] is not read: Y_00 is constant) and dE/dr
// (gr), for its unit vector (x, y, z) and 1 / r: out = (grad Q(u) - (u . grad Q(u)) u) / r + gr u with
// Q(v) = sum_k g_k P_k(v), P_k the polynomial of Y_k (sph_harm_gen.hpp's coefficients). The same quantity as
// sum_k g_k eval_grad's G_k + gr u, with other roundings.
// R: the arithmetic's type (double; float in the fp32 receivers, where double needs too many registers).
template <int L, class R, class T>
__device__ __forceinline__ void sph_dvec_g(R x, R y, R z, R inv_r, const T* g, R gr, R out[3]) {
  R gx = 0, gy = 0, gz = 0;
  [[maybe_unused]] const R m100 = x;
  [[maybe_unused]] const R m010 = y;
  [[maybe_unused]] const R m001 = z;
  [[maybe_unused]] const R m200 = m100 * x;
  [[maybe_unused]] const R m110 = m010 * x;
  [[maybe_unused]] const R m101 = m001 * x;
  [[maybe_unused]] const R m020 = m010 * y;
  [[maybe_unused]] const R m011 = m001 * y;
  [[maybe_unused]] const R m002 = m001 * z;
  [[maybe_unused]] const R m300 = m200 * x;
  [[maybe_unused]] const R m210 = m110 * x;
  [[maybe_unused]] const R m201 = m101 * x;
  [[maybe_unused]] const R m120 = m020 * x;
  [[maybe_unused]] const R m111 = m011 * x;
  [[maybe_unused]] const R m102 = m002 * x;
  [[maybe_unused]] const R m030 = m020 * y;
  [[maybe_unused]] const R m021 = m011 * y;
  [[maybe_unused]] const R m012 = m002 * y;
  [[maybe_unused]] const R m003 = m002 * z;
  [[maybe_unused]] const R m400 = m300 * x;
  [[maybe_unused]] const R m310 = m210 * x;
  [[maybe_unused]] const R m301 = m201 * x;
  [[maybe_unused]] const R m220 = m120 * x;
  [[maybe_unused]] const R m211 = m111 * x;
  [[maybe_unused]] const R m202 = m102 * x;
  [[maybe_unused]] const R m130 = m030 * x;
  [[maybe_unused]] const R m121 = m021 * x;
  [[maybe_unused]] const R m112 = m012 * x;
  [[maybe_unused]] const R m103 = m003 * x;
  [[maybe_unused]] const R m040 = m030 * y;
  [[maybe_unused]] const R m031 = m021 * y;
  [[maybe_unused]] const R m022 = m012 * y;
  [[maybe_unused]] const R m013 = m003 * y;
  [[maybe_unused]] const R m004 = m003 * z;
  [[maybe_unused]] const R m500 = m400 * x;
  [[maybe_unused]] const R m410 = m310 * x;
  [[maybe_unused]] const R m401 = m301 * x;
  [[maybe_unused]] const R m320 = m220 * x;
  [[maybe_unused]] const R m311 = m211 * x;
  [[maybe_unused]] const R m302 = m202 * x;
  [[maybe_unused]] const R m230 = m130 * x;
  [[maybe_unused]] const R m221 = m121 * x;
  [[maybe_unused]] const R m212 = m112 * x;
  [[maybe_unused]] const R m203 = m103 * x;
  [[maybe_unused]] const R m140 = m040 * x;
  [[maybe_unused]] const R m131 = m031 * x;
  [[maybe_unused]] const R m122 = m022 * x;
  [[maybe_unused]] const R m113 = m013 * x;
  [[maybe_unused]] const R m104 = m004 * x;
  [[maybe_unused]] const R m050 = m040 * y;
  [[maybe_unused]] const R m041 = m031 * y;
  [[maybe_unused]] const R m032 = m022 * y;
  [[maybe_unused]] const R m023 = m013 * y;
  [[maybe_unused]] const R m014 = m004 * y;
  [[maybe_unused]] const R m005 = m004 * z;
  if constexpr (L >= 1) {
    const R A100 = R(1.7320508075688772) * R(g[1]);
    const R A010 = R(1.7320508075688772) * R(g[2]);
    const R A001 = R(1.7320508075688772) * R(g[3]);
    gx += A100;
    gy += A010;
    gz += A001;
  }
  if constexpr (L >= 2) {
    const R A200 = -R(1.118033988749895) * R(g[6]) - R(1.9364916731037085) * R(g[8]);
    const R A110 = R(3.872983346207417) * R(g[5]);
    const R A101 = R(3.872983346207417) * R(g[4]);
    const R A020 = R(2.23606797749979) * R(g[6]);
    const R A011 = R(3.872983346207417) * R(g[7]);
    const R A002 = -R(1.118033988749895) * R(g[6]) + R(1.9364916731037085) * R(g[8]);
    gx += R(2) * A200 * m100 + A110 * m010 + A101 * m001;
    gy += A110 * m100 + R(2) * A020 * m010 + A011 * m001;
    gz += A101 * m100 + A011 * m010 + R(2) * A002 * m001;
  }
  if constexpr (L >= 3) {
    const R A300 = -R(2.091650066335189) * R(g[9]) - R(1.620185174601965) * R(g[11]);
    const R A210 = -R(3.968626966596886) * R(g[12]) - R(5.123475382979799) * R(g[14]);
    const R A201 = -R(1.620185174601965) * R(g[13]) - R(6.274950199005566) * R(g[15]);
    const R A120 = R(6.48074069840786) * R(g[11]);
    const R A111 = R(10.246950765959598) * R(g[10]);
    const R A102 = R(6.274950199005566) * R(g[9]) - R(1.620185174601965) * R(g[11]);
    const R A030 = R(2.6457513110645907) * R(g[12]);
    const R A021 = R(6.48074069840786) * R(g[13]);
    const R A012 = -R(3.968626966596886) * R(g[12]) + R(5.123475382979799) * R(g[14]);
    const R A003 = -R(1.620185174601965) * R(g[13]) + R(2.091650066335189) * R(g[15]);
    gx += R(3) * A300 * m200 + R(2) * A210 * m110 + R(2) * A201 * m101 + A120 * m020 + A111 * m011 + A102 * m002;
    gy += A210 * m200 + R(2) * A120 * m110 + A111 * m101 + R(3) * A030 * m020 + R(2) * A021 * m011 + A012 * m002;
    gz += A201 * m200 + A111 * m110 + R(2) * A102 * m101 + A021 * m020 + R(2) * A012 * m011 + R(3) * A003 * m002;
  }
  if constexpr (L >= 4) {
    const R A400 = R(1.125) * R(g[20]) + R(1.6770509831248424) * R(g[22]) + R(2.218529918662356) * R(g[24]);
    const R A310 = -R(6.274950199005566) * R(g[17]) - R(7.115124735378854) * R(g[19]);
    const R A301 = -R(8.874119674649425) * R(g[16]) - R(3.3541019662496847) * R(g[18]);
    const R A220 = -R(9.0) * R(g[20]) - R(10.062305898749054) * R(g[22]);
    const R A211 = -R(7.115124735378854) * R(g[21]) - R(18.8248505970167) * R(g[23]);
    const R A202 = R(2.25) * R(g[20]) - R(13.311179511974137) * R(g[24]);
    const R A130 = R(9.486832980505138) * R(g[19]);
    const R A121 = R(20.12461179749811) * R(g[18]);
    const R A112 = R(18.8248505970167) * R(g[17]) - R(7.115124735378854) * R(g[19]);
    const R A103 = R(8.874119674649425) * R(g[16]) - R(3.3541019662496847) * R(g[18]);
    const R A040 = R(3.0) * R(g[20]);
    const R A031 = R(9.486832980505138) * R(g[21]);
    const R A022 = -R(9.0) * R(g[20]) + R(10.062305898749054) * R(g[22]);
    const R A013 = -R(7.115124735378854) * R(g[21]) + R(6.274950199005566) * R(g[23]);
    const R A004 = R(1.125) * R(g[20]) - R(1.6770509831248424) * R(g[22]) + R(2.218529918662356) * R(g[24]);
    gx += R(4) * A400 * m300 + R(3) * A310 * m210 + R(3) * A301 * m201 + R(2) * A220 * m120 + R(2) * A211 * m111 + R(2) * A202 * m102 + A130 * m030 + A121 * m021 + A112 * m012 + A103 * m003;
    gy += A310 * m300 + R(2) * A220 * m210 + A211 * m201 + R(3) * A130 * m120 + R(2) * A121 * m111 + A112 * m102 + R(4) * A040 * m030 + R(3) * A031 * m021 + R(2) * A022 * m012 + A013 * m003;
    gz += A301 * m300 + A211 * m210 + R(2) * A202 * m201 + A121 * m120 + R(2) * A112 * m111 + R(3) * A103 * m102 + A031 * m030 + R(2) * A022 * m021 + R(3) * A013 * m012 + R(4) * A004 * m003;
  }
  if constexpr (L >= 5) {
    const R A500 = R(2.3268138086232857) * R(g[25]) + R(1.734304615688951) * R(g[27]) + R(1.6056540723331412) * R(g[29]);
    const R A410 = R(6.218671481916375) * R(g[30]) + R(8.496322733983215) * R(g[32]) + R(7.358031326380718) * R(g[34]);
    const R A401 = R(1.6056540723331412) * R(g[31]) + R(5.202913847066853) * R(g[33]) + R(11.634069043116428) * R(g[35]);
    const R A320 = -R(13.874436925511608) * R(g[27]) - R(19.267848867997692) * R(g[29]);
    const R A311 = -R(29.432125305522874) * R(g[26]) - R(16.99264546796643) * R(g[28]);
    const R A302 = -R(23.268138086232856) * R(g[25]) - R(3.468609231377902) * R(g[27]) + R(3.2113081446662823) * R(g[29]);
    const R A230 = -R(16.583123951777) * R(g[30]) - R(16.99264546796643) * R(g[32]);
    const R A221 = -R(19.267848867997692) * R(g[31]) - R(41.62331077653482) * R(g[33]);
    const R A212 = R(12.43734296383275) * R(g[30]) - R(44.14818795828431) * R(g[34]);
    const R A203 = R(3.2113081446662823) * R(g[31]) + R(3.468609231377902) * R(g[33]) - R(23.268138086232856) * R(g[35]);
    const R A140 = R(12.84523257866513) * R(g[29]);
    const R A131 = R(33.98529093593286) * R(g[28]);
    const R A122 = R(41.62331077653482) * R(g[27]) - R(19.267848867997692) * R(g[29]);
    const R A113 = R(29.432125305522874) * R(g[26]) - R(16.99264546796643) * R(g[28]);
    const R A104 = R(11.634069043116428) * R(g[25]) - R(5.202913847066853) * R(g[27]) + R(1.6056540723331412) * R(g[29]);
    const R A050 = R(3.3166247903554) * R(g[30]);
    const R A041 = R(12.84523257866513) * R(g[31]);
    const R A032 = -R(16.583123951777) * R(g[30]) + R(16.99264546796643) * R(g[32]);
    const R A023 = -R(19.267848867997692) * R(g[31]) + R(13.874436925511608) * R(g[33]);
    const R A014 = R(6.218671481916375) * R(g[30]) - R(8.496322733983215) * R(g[32]) + R(7.358031326380718) * R(g[34]);
    const R A005 = R(1.6056540723331412) * R(g[31]) - R(1.734304615688951) * R(g[33]) + R(2.3268138086232857) * R(g[35]);
    gx += R(5) * A500 * m400 + R(4) * A410 * m310 + R(4) * A401 * m301 + R(3) * A320 * m220 + R(3) * A311 * m211 + R(3) * A302 * m202 + R(2) * A230 * m130 + R(2) * A221 * m121 + R(2) * A212 * m112 + R(2) * A203 * m103 + A140 * m040 + A131 * m031 + A122 * m022 + A113 * m013 + A104 * m004;
    gy += A410 * m400 + R(2) * A320 * m310 + A311 * m301 + R(3) * A230 * m220 + R(2) * A221 * m211 + A212 * m202 + R(4) * A140 * m130 + R(3) * A131 * m121 + R(2) * A122 * m112 + A113 * m103 + R(5) * A050 * m040 + R(4) * A041 * m031 + R(3) * A032 * m022 + R(2) * A023 * m013 + A014 * m004;
    gz += A401 * m400 + A311 * m310 + R(2) * A302 * m301 + A221 * m220 + R(2) * A212 * m211 + R(3) * A203 * m202 + A131 * m130 + R(2) * A122 * m121 + R(3) * A113 * m112 + R(4) * A104 * m103 + A041 * m040 + R(2) * A032 * m031 + R(3) * A023 * m022 + R(4) * A014 * m013 + R(5) * A005 * m004;
  }
  if constexpr (L >= 6) {
    const R A600 = -R(1.1267347735824966) * R(g[42]) - R(1.6327938097016415) * R(g[44]) - R(1.7886360026567731) * R(g[46]) - R(2.4218245962496954) * R(g[48]);
    const R A510 = R(8.38944649544891) * R(g[37]) + R(9.79676285820985) * R(g[39]) + R(10.32669477616144) * R(g[41]);
    const R A501 = R(14.530947577498171) * R(g[36]) + R(7.1545440106270926) * R(g[38]) + R(3.265587619403283) * R(g[40]);
    const R A420 = R(20.28122592448494) * R(g[42]) + R(26.124700955226263) * R(g[44]) + R(17.88636002656773) * R(g[46]);
    const R A411 = R(10.32669477616144) * R(g[43]) + R(29.390288574629544) * R(g[45]) + R(41.94723247724455) * R(g[47]);
    const R A402 = -R(3.38020432074749) * R(g[42]) - R(1.6327938097016415) * R(g[44]) + R(8.943180013283865) * R(g[46]) + R(36.327368943745434) * R(g[48]);
    const R A330 = -R(26.124700955226263) * R(g[39]) - R(41.30677910464576) * R(g[41]);
    const R A321 = -R(71.54544010627092) * R(g[38]) - R(52.24940191045253) * R(g[40]);
    const R A312 = -R(83.8944649544891) * R(g[37]) - R(19.5935257164197) * R(g[39]) + R(20.65338955232288) * R(g[41]);
    const R A303 = -R(48.43649192499391) * R(g[36]) + R(6.531175238806566) * R(g[40]);
    const R A240 = -R(27.04163456597992) * R(g[42]) - R(26.124700955226263) * R(g[44]);
    const R A231 = -R(41.30677910464576) * R(g[43]) - R(78.3741028656788) * R(g[45]);
    const R A222 = R(40.56245184896988) * R(g[42]) - R(107.31816015940639) * R(g[46]);
    const R A213 = R(20.65338955232288) * R(g[43]) + R(19.5935257164197) * R(g[45]) - R(83.8944649544891) * R(g[47]);
    const R A204 = -R(3.38020432074749) * R(g[42]) + R(1.6327938097016415) * R(g[44]) + R(8.943180013283865) * R(g[46]) - R(36.327368943745434) * R(g[48]);
    const R A150 = R(16.522711641858304) * R(g[41]);
    const R A141 = R(52.24940191045253) * R(g[40]);
    const R A132 = R(78.3741028656788) * R(g[39]) - R(41.30677910464576) * R(g[41]);
    const R A123 = R(71.54544010627092) * R(g[38]) - R(52.24940191045253) * R(g[40]);
    const R A114 = R(41.94723247724455) * R(g[37]) - R(29.390288574629544) * R(g[39]) + R(10.32669477616144) * R(g[41]);
    const R A105 = R(14.530947577498171) * R(g[36]) - R(7.1545440106270926) * R(g[38]) + R(3.265587619403283) * R(g[40]);
    const R A060 = R(3.605551275463989) * R(g[42]);
    const R A051 = R(16.522711641858304) * R(g[43]);
    const R A042 = -R(27.04163456597992) * R(g[42]) + R(26.124700955226263) * R(g[44]);
    const R A033 = -R(41.30677910464576) * R(g[43]) + R(26.124700955226263) * R(g[45]);
    const R A024 = R(20.28122592448494) * R(g[42]) - R(26.124700955226263) * R(g[44]) + R(17.88636002656773) * R(g[46]);
    const R A015 = R(10.32669477616144) * R(g[43]) - R(9.79676285820985) * R(g[45]) + R(8.38944649544891) * R(g[47]);
    const R A006 = -R(1.1267347735824966) * R(g[42]) + R(1.6327938097016415) * R(g[44]) - R(1.7886360026567731) * R(g[46]) + R(2.4218245962496954) * R(g[48]);
    gx += R(6) * A600 * m500 + R(5) * A510 * m410 + R(5) * A501 * m401 + R(4) * A420 * m320 + R(4) * A411 * m311 + R(4) * A402 * m302 + R(3) * A330 * m230 + R(3) * A321 * m221 + R(3) * A312 * m212 + R(3) * A303 * m203 + R(2) * A240 * m140 + R(2) * A231 * m131 + R(2) * A222 * m122 + R(2) * A213 * m113 + R(2) * A204 * m104 + A150 * m050 + A141 * m041 + A132 * m032 + A123 * m023 + A114 * m014 + A105 * m005;
    gy += A510 * m500 + R(2) * A420 * m410 + A411 * m401 + R(3) * A330 * m320 + R(2) * A321 * m311 + A312 * m302 + R(4) * A240 * m230 + R(3) * A231 * m221 + R(2) * A222 * m212 + A213 * m203 + R(5) * A150 * m140 + R(4) * A141 * m131 + R(3) * A132 * m122 + R(2) * A123 * m113 + A114 * m104 + R(6) * A060 * m050 + R(5) * A051 * m041 + R(4) * A042 * m032 + R(3) * A033 * m023 + R(2) * A024 * m014 + A015 * m005;
    gz += A501 * m500 + A411 * m410 + R(2) * A402 * m401 + A321 * m320 + R(2) * A312 * m311 + R(3) * A303 * m302 + A231 * m230 + R(2) * A222 * m221 + R(3) * A213 * m212 + R(4) * A204 * m203 + A141 * m140 + R(2) * A132 * m131 + R(3) * A123 * m122 + R(4) * A114 * m113 + R(5) * A105 * m104 + A051 * m050 + R(2) * A042 * m041 + R(3) * A033 * m032 + R(4) * A024 * m023 + R(5) * A015 * m014 + R(6) * A006 * m005;
  }
  const R s = x * gx + y * gy + z * gz;
  out[0] = (gx - s * x) * inv_r + gr * x;
  out[1] = (gy - s * y) * inv_r + gr * y;
  out[2] = (gz - s * z) * inv_r + gr * z;
}
// Each harmonic's dY_k/dvec for the unit vector (x, y, z) and 1 / r: D[3 k + c], k in [1, (L+1)^2), with row 0
// the unit vector itself (dr/dvec), so that sum_k g_k D_k with g_0 = dE/dr is the edge's dE/dvec.
template <int L, class R, class T>
__device__ __forceinline__ void sph_dY(R x, R y, R z, R inv_r, T* D) {
  D[0] = T(x);
  D[1] = T(y);
  D[2] = T(z);
  [[maybe_unused]] const R m100 = x;
  [[maybe_unused]] const R m010 = y;
  [[maybe_unused]] const R m001 = z;
  [[maybe_unused]] const R m200 = m100 * x;
  [[maybe_unused]] const R m110 = m010 * x;
  [[maybe_unused]] const R m101 = m001 * x;
  [[maybe_unused]] const R m020 = m010 * y;
  [[maybe_unused]] const R m011 = m001 * y;
  [[maybe_unused]] const R m002 = m001 * z;
  [[maybe_unused]] const R m300 = m200 * x;
  [[maybe_unused]] const R m210 = m110 * x;
  [[maybe_unused]] const R m201 = m101 * x;
  [[maybe_unused]] const R m120 = m020 * x;
  [[maybe_unused]] const R m111 = m011 * x;
  [[maybe_unused]] const R m102 = m002 * x;
  [[maybe_unused]] const R m030 = m020 * y;
  [[maybe_unused]] const R m021 = m011 * y;
  [[maybe_unused]] const R m012 = m002 * y;
  [[maybe_unused]] const R m003 = m002 * z;
  [[maybe_unused]] const R m400 = m300 * x;
  [[maybe_unused]] const R m310 = m210 * x;
  [[maybe_unused]] const R m301 = m201 * x;
  [[maybe_unused]] const R m220 = m120 * x;
  [[maybe_unused]] const R m211 = m111 * x;
  [[maybe_unused]] const R m202 = m102 * x;
  [[maybe_unused]] const R m130 = m030 * x;
  [[maybe_unused]] const R m121 = m021 * x;
  [[maybe_unused]] const R m112 = m012 * x;
  [[maybe_unused]] const R m103 = m003 * x;
  [[maybe_unused]] const R m040 = m030 * y;
  [[maybe_unused]] const R m031 = m021 * y;
  [[maybe_unused]] const R m022 = m012 * y;
  [[maybe_unused]] const R m013 = m003 * y;
  [[maybe_unused]] const R m004 = m003 * z;
  [[maybe_unused]] const R m500 = m400 * x;
  [[maybe_unused]] const R m410 = m310 * x;
  [[maybe_unused]] const R m401 = m301 * x;
  [[maybe_unused]] const R m320 = m220 * x;
  [[maybe_unused]] const R m311 = m211 * x;
  [[maybe_unused]] const R m302 = m202 * x;
  [[maybe_unused]] const R m230 = m130 * x;
  [[maybe_unused]] const R m221 = m121 * x;
  [[maybe_unused]] const R m212 = m112 * x;
  [[maybe_unused]] const R m203 = m103 * x;
  [[maybe_unused]] const R m140 = m040 * x;
  [[maybe_unused]] const R m131 = m031 * x;
  [[maybe_unused]] const R m122 = m022 * x;
  [[maybe_unused]] const R m113 = m013 * x;
  [[maybe_unused]] const R m104 = m004 * x;
  [[maybe_unused]] const R m050 = m040 * y;
  [[maybe_unused]] const R m041 = m031 * y;
  [[maybe_unused]] const R m032 = m022 * y;
  [[maybe_unused]] const R m023 = m013 * y;
  [[maybe_unused]] const R m014 = m004 * y;
  [[maybe_unused]] const R m005 = m004 * z;
  if constexpr (L >= 1) {
    {
      const R gx = R(1.7320508075688772), gy = R(0), gz = R(0);
      const R s = x * gx + y * gy + z * gz;
      D[3] = T((gx - s * x) * inv_r);
      D[4] = T((gy - s * y) * inv_r);
      D[5] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(0), gy = R(1.7320508075688772), gz = R(0);
      const R s = x * gx + y * gy + z * gz;
      D[6] = T((gx - s * x) * inv_r);
      D[7] = T((gy - s * y) * inv_r);
      D[8] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(0), gy = R(0), gz = R(1.7320508075688772);
      const R s = x * gx + y * gy + z * gz;
      D[9] = T((gx - s * x) * inv_r);
      D[10] = T((gy - s * y) * inv_r);
      D[11] = T((gz - s * z) * inv_r);
    }
  }
  if constexpr (L >= 2) {
    {
      const R gx = R(3.872983346207417) * m001, gy = R(0), gz = R(3.872983346207417) * m100;
      const R s = x * gx + y * gy + z * gz;
      D[12] = T((gx - s * x) * inv_r);
      D[13] = T((gy - s * y) * inv_r);
      D[14] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(3.872983346207417) * m010, gy = R(3.872983346207417) * m100, gz = R(0);
      const R s = x * gx + y * gy + z * gz;
      D[15] = T((gx - s * x) * inv_r);
      D[16] = T((gy - s * y) * inv_r);
      D[17] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(2.23606797749979) * m100, gy = R(4.47213595499958) * m010, gz = -R(2.23606797749979) * m001;
      const R s = x * gx + y * gy + z * gz;
      D[18] = T((gx - s * x) * inv_r);
      D[19] = T((gy - s * y) * inv_r);
      D[20] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(0), gy = R(3.872983346207417) * m001, gz = R(3.872983346207417) * m010;
      const R s = x * gx + y * gy + z * gz;
      D[21] = T((gx - s * x) * inv_r);
      D[22] = T((gy - s * y) * inv_r);
      D[23] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(3.872983346207417) * m100, gy = R(0), gz = R(3.872983346207417) * m001;
      const R s = x * gx + y * gy + z * gz;
      D[24] = T((gx - s * x) * inv_r);
      D[25] = T((gy - s * y) * inv_r);
      D[26] = T((gz - s * z) * inv_r);
    }
  }
  if constexpr (L >= 3) {
    {
      const R gx = -R(6.274950199005566) * m200 + R(6.274950199005566) * m002, gy = R(0), gz = R(12.549900398011133) * m101;
      const R s = x * gx + y * gy + z * gz;
      D[27] = T((gx - s * x) * inv_r);
      D[28] = T((gy - s * y) * inv_r);
      D[29] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(10.246950765959598) * m011, gy = R(10.246950765959598) * m101, gz = R(10.246950765959598) * m110;
      const R s = x * gx + y * gy + z * gz;
      D[30] = T((gx - s * x) * inv_r);
      D[31] = T((gy - s * y) * inv_r);
      D[32] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(4.860555523805895) * m200 + R(6.48074069840786) * m020 - R(1.620185174601965) * m002, gy = R(12.96148139681572) * m110, gz = -R(3.24037034920393) * m101;
      const R s = x * gx + y * gy + z * gz;
      D[33] = T((gx - s * x) * inv_r);
      D[34] = T((gy - s * y) * inv_r);
      D[35] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(7.937253933193772) * m110, gy = -R(3.968626966596886) * m200 + R(7.937253933193772) * m020 - R(3.968626966596886) * m002, gz = -R(7.937253933193772) * m011;
      const R s = x * gx + y * gy + z * gz;
      D[36] = T((gx - s * x) * inv_r);
      D[37] = T((gy - s * y) * inv_r);
      D[38] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(3.24037034920393) * m101, gy = R(12.96148139681572) * m011, gz = -R(1.620185174601965) * m200 + R(6.48074069840786) * m020 - R(4.860555523805895) * m002;
      const R s = x * gx + y * gy + z * gz;
      D[39] = T((gx - s * x) * inv_r);
      D[40] = T((gy - s * y) * inv_r);
      D[41] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(10.246950765959598) * m110, gy = -R(5.123475382979799) * m200 + R(5.123475382979799) * m002, gz = R(10.246950765959598) * m011;
      const R s = x * gx + y * gy + z * gz;
      D[42] = T((gx - s * x) * inv_r);
      D[43] = T((gy - s * y) * inv_r);
      D[44] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(12.549900398011133) * m101, gy = R(0), gz = -R(6.274950199005566) * m200 + R(6.274950199005566) * m002;
      const R s = x * gx + y * gy + z * gz;
      D[45] = T((gx - s * x) * inv_r);
      D[46] = T((gy - s * y) * inv_r);
      D[47] = T((gz - s * z) * inv_r);
    }
  }
  if constexpr (L >= 4) {
    {
      const R gx = -R(26.622359023948274) * m201 + R(8.874119674649425) * m003, gy = R(0), gz = -R(8.874119674649425) * m300 + R(26.622359023948274) * m102;
      const R s = x * gx + y * gy + z * gz;
      D[48] = T((gx - s * x) * inv_r);
      D[49] = T((gy - s * y) * inv_r);
      D[50] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(18.8248505970167) * m210 + R(18.8248505970167) * m012, gy = -R(6.274950199005566) * m300 + R(18.8248505970167) * m102, gz = R(37.6497011940334) * m111;
      const R s = x * gx + y * gy + z * gz;
      D[51] = T((gx - s * x) * inv_r);
      D[52] = T((gy - s * y) * inv_r);
      D[53] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(10.062305898749054) * m201 + R(20.12461179749811) * m021 - R(3.3541019662496847) * m003, gy = R(40.24922359499622) * m111, gz = -R(3.3541019662496847) * m300 + R(20.12461179749811) * m120 - R(10.062305898749054) * m102;
      const R s = x * gx + y * gy + z * gz;
      D[54] = T((gx - s * x) * inv_r);
      D[55] = T((gy - s * y) * inv_r);
      D[56] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(21.34537420613656) * m210 + R(9.486832980505138) * m030 - R(7.115124735378854) * m012, gy = -R(7.115124735378854) * m300 + R(28.460498941515414) * m120 - R(7.115124735378854) * m102, gz = -R(14.230249470757707) * m111;
      const R s = x * gx + y * gy + z * gz;
      D[57] = T((gx - s * x) * inv_r);
      D[58] = T((gy - s * y) * inv_r);
      D[59] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(4.5) * m300 - R(18.0) * m120 + R(4.5) * m102, gy = -R(18.0) * m210 + R(12.0) * m030 - R(18.0) * m012, gz = R(4.5) * m201 - R(18.0) * m021 + R(4.5) * m003;
      const R s = x * gx + y * gy + z * gz;
      D[60] = T((gx - s * x) * inv_r);
      D[61] = T((gy - s * y) * inv_r);
      D[62] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(14.230249470757707) * m111, gy = -R(7.115124735378854) * m201 + R(28.460498941515414) * m021 - R(7.115124735378854) * m003, gz = -R(7.115124735378854) * m210 + R(9.486832980505138) * m030 - R(21.34537420613656) * m012;
      const R s = x * gx + y * gy + z * gz;
      D[63] = T((gx - s * x) * inv_r);
      D[64] = T((gy - s * y) * inv_r);
      D[65] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(6.708203932499369) * m300 - R(20.12461179749811) * m120, gy = -R(20.12461179749811) * m210 + R(20.12461179749811) * m012, gz = R(20.12461179749811) * m021 - R(6.708203932499369) * m003;
      const R s = x * gx + y * gy + z * gz;
      D[66] = T((gx - s * x) * inv_r);
      D[67] = T((gy - s * y) * inv_r);
      D[68] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(37.6497011940334) * m111, gy = -R(18.8248505970167) * m201 + R(6.274950199005566) * m003, gz = -R(18.8248505970167) * m210 + R(18.8248505970167) * m012;
      const R s = x * gx + y * gy + z * gz;
      D[69] = T((gx - s * x) * inv_r);
      D[70] = T((gy - s * y) * inv_r);
      D[71] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(8.874119674649425) * m300 - R(26.622359023948274) * m102, gy = R(0), gz = -R(26.622359023948274) * m201 + R(8.874119674649425) * m003;
      const R s = x * gx + y * gy + z * gz;
      D[72] = T((gx - s * x) * inv_r);
      D[73] = T((gy - s * y) * inv_r);
      D[74] = T((gz - s * z) * inv_r);
    }
  }
  if constexpr (L >= 5) {
    {
      const R gx = R(11.634069043116428) * m400 - R(69.80441425869857) * m202 + R(11.634069043116428) * m004, gy = R(0), gz = -R(46.53627617246571) * m301 + R(46.53627617246571) * m103;
      const R s = x * gx + y * gy + z * gz;
      D[75] = T((gx - s * x) * inv_r);
      D[76] = T((gy - s * y) * inv_r);
      D[77] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(88.29637591656862) * m211 + R(29.432125305522874) * m013, gy = -R(29.432125305522874) * m301 + R(29.432125305522874) * m103, gz = -R(29.432125305522874) * m310 + R(88.29637591656862) * m112;
      const R s = x * gx + y * gy + z * gz;
      D[78] = T((gx - s * x) * inv_r);
      D[79] = T((gy - s * y) * inv_r);
      D[80] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(8.671523078444755) * m400 - R(41.62331077653482) * m220 - R(10.405827694133706) * m202 + R(41.62331077653482) * m022 - R(5.202913847066853) * m004, gy = -R(27.748873851023216) * m310 + R(83.24662155306964) * m112, gz = -R(6.937218462755804) * m301 + R(83.24662155306964) * m121 - R(20.81165538826741) * m103;
      const R s = x * gx + y * gy + z * gz;
      D[81] = T((gx - s * x) * inv_r);
      D[82] = T((gy - s * y) * inv_r);
      D[83] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(50.97793640389929) * m211 + R(33.98529093593286) * m031 - R(16.99264546796643) * m013, gy = -R(16.99264546796643) * m301 + R(101.95587280779858) * m121 - R(16.99264546796643) * m103, gz = -R(16.99264546796643) * m310 + R(33.98529093593286) * m130 - R(50.97793640389929) * m112;
      const R s = x * gx + y * gy + z * gz;
      D[84] = T((gx - s * x) * inv_r);
      D[85] = T((gy - s * y) * inv_r);
      D[86] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(8.028270361665706) * m400 - R(57.80354660399308) * m220 + R(9.633924433998846) * m202 + R(12.84523257866513) * m040 - R(19.267848867997692) * m022 + R(1.6056540723331412) * m004, gy = -R(38.535697735995385) * m310 + R(51.38093031466052) * m130 - R(38.535697735995385) * m112, gz = R(6.422616289332565) * m301 - R(38.535697735995385) * m121 + R(6.422616289332565) * m103;
      const R s = x * gx + y * gy + z * gz;
      D[87] = T((gx - s * x) * inv_r);
      D[88] = T((gy - s * y) * inv_r);
      D[89] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(24.8746859276655) * m310 - R(33.166247903554) * m130 + R(24.8746859276655) * m112, gy = R(6.218671481916375) * m400 - R(49.749371855331006) * m220 + R(12.43734296383275) * m202 + R(16.583123951776997) * m040 - R(49.749371855331006) * m022 + R(6.218671481916375) * m004, gz = R(24.8746859276655) * m211 - R(33.166247903554) * m031 + R(24.8746859276655) * m013;
      const R s = x * gx + y * gy + z * gz;
      D[90] = T((gx - s * x) * inv_r);
      D[91] = T((gy - s * y) * inv_r);
      D[92] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(6.422616289332565) * m301 - R(38.535697735995385) * m121 + R(6.422616289332565) * m103, gy = -R(38.535697735995385) * m211 + R(51.38093031466052) * m031 - R(38.535697735995385) * m013, gz = R(1.6056540723331412) * m400 - R(19.267848867997692) * m220 + R(9.633924433998846) * m202 + R(12.84523257866513) * m040 - R(57.80354660399308) * m022 + R(8.028270361665706) * m004;
      const R s = x * gx + y * gy + z * gz;
      D[93] = T((gx - s * x) * inv_r);
      D[94] = T((gy - s * y) * inv_r);
      D[95] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(33.98529093593286) * m310 - R(33.98529093593286) * m130, gy = R(8.496322733983215) * m400 - R(50.97793640389929) * m220 + R(50.97793640389929) * m022 - R(8.496322733983215) * m004, gz = R(33.98529093593286) * m031 - R(33.98529093593286) * m013;
      const R s = x * gx + y * gy + z * gz;
      D[96] = T((gx - s * x) * inv_r);
      D[97] = T((gy - s * y) * inv_r);
      D[98] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(20.81165538826741) * m301 - R(83.24662155306964) * m121 + R(6.937218462755804) * m103, gy = -R(83.24662155306964) * m211 + R(27.748873851023216) * m013, gz = R(5.202913847066853) * m400 - R(41.62331077653482) * m220 + R(10.405827694133706) * m202 + R(41.62331077653482) * m022 - R(8.671523078444755) * m004;
      const R s = x * gx + y * gy + z * gz;
      D[99] = T((gx - s * x) * inv_r);
      D[100] = T((gy - s * y) * inv_r);
      D[101] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(29.432125305522874) * m310 - R(88.29637591656862) * m112, gy = R(7.358031326380718) * m400 - R(44.14818795828431) * m202 + R(7.358031326380718) * m004, gz = -R(88.29637591656862) * m211 + R(29.432125305522874) * m013;
      const R s = x * gx + y * gy + z * gz;
      D[102] = T((gx - s * x) * inv_r);
      D[103] = T((gy - s * y) * inv_r);
      D[104] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(46.53627617246571) * m301 - R(46.53627617246571) * m103, gy = R(0), gz = R(11.634069043116428) * m400 - R(69.80441425869857) * m202 + R(11.634069043116428) * m004;
      const R s = x * gx + y * gy + z * gz;
      D[105] = T((gx - s * x) * inv_r);
      D[106] = T((gy - s * y) * inv_r);
      D[107] = T((gz - s * z) * inv_r);
    }
  }
  if constexpr (L >= 6) {
    {
      const R gx = R(72.65473788749085) * m401 - R(145.30947577498173) * m203 + R(14.530947577498171) * m005, gy = R(0), gz = R(14.530947577498171) * m500 - R(145.30947577498173) * m302 + R(72.65473788749085) * m104;
      const R s = x * gx + y * gy + z * gz;
      D[108] = T((gx - s * x) * inv_r);
      D[109] = T((gy - s * y) * inv_r);
      D[110] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(41.94723247724455) * m410 - R(251.6833948634673) * m212 + R(41.94723247724455) * m014, gy = R(8.38944649544891) * m500 - R(83.8944649544891) * m302 + R(41.94723247724455) * m104, gz = -R(167.7889299089782) * m311 + R(167.7889299089782) * m113;
      const R s = x * gx + y * gy + z * gz;
      D[111] = T((gx - s * x) * inv_r);
      D[112] = T((gy - s * y) * inv_r);
      D[113] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(35.772720053135465) * m401 - R(214.63632031881275) * m221 + R(71.54544010627092) * m023 - R(7.1545440106270926) * m005, gy = -R(143.09088021254183) * m311 + R(143.09088021254183) * m113, gz = R(7.1545440106270926) * m500 - R(71.54544010627092) * m320 + R(214.63632031881275) * m122 - R(35.772720053135465) * m104;
      const R s = x * gx + y * gy + z * gz;
      D[114] = T((gx - s * x) * inv_r);
      D[115] = T((gy - s * y) * inv_r);
      D[116] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(48.98381429104924) * m410 - R(78.3741028656788) * m230 - R(58.780577149259095) * m212 + R(78.3741028656788) * m032 - R(29.390288574629544) * m014, gy = R(9.79676285820985) * m500 - R(78.3741028656788) * m320 - R(19.5935257164197) * m302 + R(235.12230859703638) * m122 - R(29.390288574629544) * m104, gz = -R(39.1870514328394) * m311 + R(156.7482057313576) * m131 - R(117.56115429851818) * m113;
      const R s = x * gx + y * gy + z * gz;
      D[117] = T((gx - s * x) * inv_r);
      D[118] = T((gy - s * y) * inv_r);
      D[119] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(16.327938097016414) * m401 - R(156.7482057313576) * m221 + R(19.5935257164197) * m203 + R(52.24940191045253) * m041 - R(52.24940191045253) * m023 + R(3.265587619403283) * m005, gy = -R(104.49880382090505) * m311 + R(208.9976076418101) * m131 - R(104.49880382090505) * m113, gz = R(3.265587619403283) * m500 - R(52.24940191045253) * m320 + R(19.5935257164197) * m302 + R(52.24940191045253) * m140 - R(156.7482057313576) * m122 + R(16.327938097016414) * m104;
      const R s = x * gx + y * gy + z * gz;
      D[120] = T((gx - s * x) * inv_r);
      D[121] = T((gy - s * y) * inv_r);
      D[122] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(51.6334738808072) * m410 - R(123.9203373139373) * m230 + R(61.96016865696865) * m212 + R(16.522711641858304) * m050 - R(41.30677910464576) * m032 + R(10.32669477616144) * m014, gy = R(10.32669477616144) * m500 - R(123.9203373139373) * m320 + R(20.65338955232288) * m302 + R(82.61355820929153) * m140 - R(123.9203373139373) * m122 + R(10.32669477616144) * m104, gz = R(41.30677910464576) * m311 - R(82.61355820929153) * m131 + R(41.30677910464576) * m113;
      const R s = x * gx + y * gy + z * gz;
      D[123] = T((gx - s * x) * inv_r);
      D[124] = T((gy - s * y) * inv_r);
      D[125] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(6.76040864149498) * m500 + R(81.12490369793976) * m320 - R(13.52081728298996) * m302 - R(54.08326913195984) * m140 + R(81.12490369793976) * m122 - R(6.76040864149498) * m104, gy = R(40.56245184896988) * m410 - R(108.16653826391968) * m230 + R(81.12490369793976) * m212 + R(21.633307652783934) * m050 - R(108.16653826391968) * m032 + R(40.56245184896988) * m014, gz = -R(6.76040864149498) * m401 + R(81.12490369793976) * m221 - R(13.52081728298996) * m203 - R(54.08326913195984) * m041 + R(81.12490369793976) * m023 - R(6.76040864149498) * m005;
      const R s = x * gx + y * gy + z * gz;
      D[126] = T((gx - s * x) * inv_r);
      D[127] = T((gy - s * y) * inv_r);
      D[128] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(41.30677910464576) * m311 - R(82.61355820929153) * m131 + R(41.30677910464576) * m113, gy = R(10.32669477616144) * m401 - R(123.9203373139373) * m221 + R(20.65338955232288) * m203 + R(82.61355820929153) * m041 - R(123.9203373139373) * m023 + R(10.32669477616144) * m005, gz = R(10.32669477616144) * m410 - R(41.30677910464576) * m230 + R(61.96016865696865) * m212 + R(16.522711641858304) * m050 - R(123.9203373139373) * m032 + R(51.6334738808072) * m014;
      const R s = x * gx + y * gy + z * gz;
      D[129] = T((gx - s * x) * inv_r);
      D[130] = T((gy - s * y) * inv_r);
      D[131] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(9.79676285820985) * m500 + R(104.49880382090505) * m320 - R(6.531175238806566) * m302 - R(52.24940191045253) * m140 + R(3.265587619403283) * m104, gy = R(52.24940191045253) * m410 - R(104.49880382090505) * m230 + R(104.49880382090505) * m032 - R(52.24940191045253) * m014, gz = -R(3.265587619403283) * m401 + R(6.531175238806566) * m203 + R(52.24940191045253) * m041 - R(104.49880382090505) * m023 + R(9.79676285820985) * m005;
      const R s = x * gx + y * gy + z * gz;
      D[132] = T((gx - s * x) * inv_r);
      D[133] = T((gy - s * y) * inv_r);
      D[134] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(117.56115429851818) * m311 - R(156.7482057313576) * m131 + R(39.1870514328394) * m113, gy = R(29.390288574629544) * m401 - R(235.12230859703638) * m221 + R(19.5935257164197) * m203 + R(78.3741028656788) * m023 - R(9.79676285820985) * m005, gz = R(29.390288574629544) * m410 - R(78.3741028656788) * m230 + R(58.780577149259095) * m212 + R(78.3741028656788) * m032 - R(48.98381429104924) * m014;
      const R s = x * gx + y * gy + z * gz;
      D[135] = T((gx - s * x) * inv_r);
      D[136] = T((gy - s * y) * inv_r);
      D[137] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(10.73181601594064) * m500 + R(71.54544010627092) * m320 + R(35.77272005313546) * m302 - R(214.63632031881278) * m122 + R(17.88636002656773) * m104, gy = R(35.77272005313546) * m410 - R(214.63632031881278) * m212 + R(35.77272005313546) * m014, gz = R(17.88636002656773) * m401 - R(214.63632031881278) * m221 + R(35.77272005313546) * m203 + R(71.54544010627092) * m023 - R(10.73181601594064) * m005;
      const R s = x * gx + y * gy + z * gz;
      D[138] = T((gx - s * x) * inv_r);
      D[139] = T((gy - s * y) * inv_r);
      D[140] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = R(167.7889299089782) * m311 - R(167.7889299089782) * m113, gy = R(41.94723247724455) * m401 - R(83.8944649544891) * m203 + R(8.38944649544891) * m005, gz = R(41.94723247724455) * m410 - R(251.6833948634673) * m212 + R(41.94723247724455) * m014;
      const R s = x * gx + y * gy + z * gz;
      D[141] = T((gx - s * x) * inv_r);
      D[142] = T((gy - s * y) * inv_r);
      D[143] = T((gz - s * z) * inv_r);
    }
    {
      const R gx = -R(14.530947577498171) * m500 + R(145.30947577498173) * m302 - R(72.65473788749087) * m104, gy = R(0), gz = R(72.65473788749087) * m401 - R(145.30947577498173) * m203 + R(14.530947577498171) * m005;
      const R s = x * gx + y * gy + z * gz;
      D[144] = T((gx - s * x) * inv_r);
      D[145] = T((gy - s * y) * inv_r);
      D[146] = T((gz - s * z) * inv_r);
    }
  }
}
// END generated by scripts/codegen_sph_dvec.py

}  // namespace turbomace::cuda_detail
