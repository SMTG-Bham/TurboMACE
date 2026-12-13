#pragma once

// Shared by nvcc and NVRTC. CUDA supplies the vector types and device builtins;
// this header has no host-library or runtime filesystem dependency.
namespace turbomace::cuda_detail {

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
  // fp32, mixed precision (#746, CConv::mx_h16): the cubic about each interval's midpoint, s = t - 1/2 (its (c, d)
  // terms then weigh at most 1/4 and 1/8): row q holds [n_out] (a, b) float pairs, then [n_out] (c, d) fp16 pairs
  // scaled per row by the power of two that puts the row's largest in [2^14, 2^15), then the row's unscale of those
  // bits read as a float's low bits (2^(112 - shift)) at [3 n_out] (the rest unused). 0: [n_out][4] floats about t = 0.
  int h16 = 0;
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
  __device__ __forceinline__ void coef(const Real* row, long long c, Real& a, Real& b, Real& cc, Real& d) const {
    if constexpr (sizeof(Real) == sizeof(float)) {
      // the NVRTC conv kernels know the layout when generated (TM_SPLINE_H16 or TM_SPLINE_F4); others test h16
#if defined(TM_SPLINE_H16)
      constexpr bool hl = true;
#elif defined(TM_SPLINE_F4)
      constexpr bool hl = false;
#else
      const bool hl = h16 != 0;
#endif
      if (hl) {  // (the midpoint form back to t = 0)
        float am, bm, cm, dm;
        h16_mid(row, c, am, bm, cm, dm);
        cm *= h16_u(row);
        dm *= h16_u(row);
        d = dm;
        cc = cm - Real(1.5) * dm;
        b = bm - cm + Real(0.75) * dm;
        a = am - Real(0.5) * bm + Real(0.25) * cm - Real(0.125) * dm;
      } else {
        const float4 v = reinterpret_cast<const float4*>(row)[c];
        a = v.x; b = v.y; cc = v.z; d = v.w;
      }
    } else {
      const double2 v0 = *reinterpret_cast<const double2*>(row + c * cstride);
      const double2 v1 = *reinterpret_cast<const double2*>(row + c * cstride + cdoff);
      a = v0.x; b = v0.y; cc = v1.x; d = v1.y;
    }
  }
  // mixed precision's fp16 rows (h16): the midpoint coefficients, (c, d) still scaled (times h16_u for their values;
  // fp16 to float: sign, exponent and mantissa shifted into place, rebiased by that multiply)
  __device__ __forceinline__ void h16_mid(const Real* row, long long c, float& a, float& b, float& cs, float& ds) const {
    const float2 ab = reinterpret_cast<const float2*>(row)[c];
    const unsigned h = reinterpret_cast<const unsigned*>(row + 2 * n_out)[c];
    a = ab.x;
    b = ab.y;
    cs = __uint_as_float(((h & 0x8000u) << 16) | ((h & 0x7fffu) << 13));
    ds = __uint_as_float((h & 0x80000000u) | ((h >> 3) & 0x0fffe000u));
  }
  __device__ __forceinline__ float h16_u(const Real* row) const { return float(row[3 * n_out]); }
  __device__ __forceinline__ bool h16_rows() const {
    if constexpr (sizeof(Real) != sizeof(float)) return false;
#if defined(TM_SPLINE_H16)
    return true;
#elif defined(TM_SPLINE_F4)
    return false;
#else
    return h16 != 0;
#endif
  }
  __device__ __forceinline__ Real val(const Real* row, Real t, long long c) const {
    if (h16_rows()) {
      float a, b, cs, ds;
      h16_mid(row, c, a, b, cs, ds);
      const float s = float(t) - 0.5f;
      return Real(a + s * (b + s * h16_u(row) * (cs + s * ds)));
    }
    Real a, b, cc, d;
    coef(row, c, a, b, cc, d);
    return a + t * (b + t * (cc + t * d));
  }
  __device__ __forceinline__ Real der(const Real* row, Real t, Real ih, long long c) const {
    if (h16_rows()) {
      float a, b, cs, ds;
      h16_mid(row, c, a, b, cs, ds);
      (void)a;
      const float s = float(t) - 0.5f;
      return Real((b + s * h16_u(row) * (2 * cs + 3 * s * ds)) * float(ih));
    }
    Real a, b, cc, d;
    coef(row, c, a, b, cc, d);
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

}  // namespace turbomace::cuda_detail
