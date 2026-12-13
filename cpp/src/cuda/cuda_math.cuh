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
  // mixed precision (#746, TM_MX_H16=1; CConv::mx16_build): a compact copy of the fp32 table for the NVRTC conv
  // kernels generated for it, about each interval's midpoint s = t - 1/2. Row q at mxt + q * stride: [n_out] float2
  // (a, b), [n_out] fp16 pairs (c, d) scaled by a power of two per row, the row's unscale at [3 n_out]. null: none.
  const float* mxt = nullptr;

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
      const float4 v = reinterpret_cast<const float4*>(row)[c];
      a = v.x; b = v.y; cc = v.z; d = v.w;
    } else {
      const double2 v0 = *reinterpret_cast<const double2*>(row + c * cstride);
      const double2 v1 = *reinterpret_cast<const double2*>(row + c * cstride + cdoff);
      a = v0.x; b = v0.y; cc = v1.x; d = v1.y;
    }
  }
  __device__ __forceinline__ Real val(const Real* row, Real t, long long c) const {
    Real a, b, cc, d;
    coef(row, c, a, b, cc, d);
    return a + t * (b + t * (cc + t * d));
  }
  __device__ __forceinline__ Real der(const Real* row, Real t, Real ih, long long c) const {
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
