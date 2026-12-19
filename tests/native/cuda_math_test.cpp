#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#define __host__
#define __device__
#define __forceinline__ inline
struct alignas(16) double2 { double x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
inline double2 make_double2(double x, double y) { return {x, y}; }
inline double __hiloint2double(unsigned hi, unsigned lo) {
  const uint64_t bits = (uint64_t(hi) << 32) | lo;
  double value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}
inline float __uint_as_float(unsigned bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}
inline double2 __ldg(const double2* p) { return *p; }
#include "cuda_math.cuh"

namespace {
// Independent ABI reference for the objects passed by value to NVRTC kernels.
// Include both interleaved and planar spline coefficient addressing fields.
template <class Real>
struct SplineLayoutReference {
  const Real* table;
  const int32_t* pair_table;
  int64_t n_int, n_out;
  int n_el;
  double r_cut, seg_len, inv_seg_len;
  int64_t seg_start[33];
  int32_t seg_n[32];
  double seg_inv_h[32];
  const double2* pseg;
  double pseg_len, inv_pseg_len;
  int nsp;
  int cstride;      // fp64 plane layout (TM_SPLINE_PLANES), f94f9e6
  long long cdoff;
  const float* mxt;  // mixed-precision compact fp16 conv table (TM_MX_H16), #746
  int short_lo, short_hi;  // compact fp64 angular range
};
template <class Real>
struct PreviousWeightsLayout {
  const Real* Wm;
  Real* gWm;
  const Real* dWm;
  int64_t wstride, ovw;
};

template <class Real>
void check() {
  using Spline = turbomace::cuda_detail::DeviceSpline<Real, 32>;
  using Old = SplineLayoutReference<Real>;
  static_assert(std::is_standard_layout_v<Spline> && sizeof(Spline) == sizeof(Old) && alignof(Spline) == alignof(Old));
#define SAME_FIELD(field) static_assert(offsetof(Spline, field) == offsetof(Old, field))
  SAME_FIELD(table); SAME_FIELD(pair_table); SAME_FIELD(n_int); SAME_FIELD(n_out); SAME_FIELD(n_el);
  SAME_FIELD(r_cut); SAME_FIELD(seg_len); SAME_FIELD(inv_seg_len); SAME_FIELD(seg_start); SAME_FIELD(seg_n);
  SAME_FIELD(seg_inv_h); SAME_FIELD(pseg); SAME_FIELD(pseg_len); SAME_FIELD(inv_pseg_len); SAME_FIELD(nsp);
  SAME_FIELD(cstride); SAME_FIELD(cdoff); SAME_FIELD(mxt);
  SAME_FIELD(short_lo); SAME_FIELD(short_hi);
#undef SAME_FIELD
  using Weights = turbomace::cuda_detail::DeviceWeights<Real>;
  using OldWeights = PreviousWeightsLayout<Real>;
  static_assert(sizeof(Weights) == sizeof(OldWeights) && alignof(Weights) == alignof(OldWeights));
#define SAME_FIELD(field) static_assert(offsetof(Weights, field) == offsetof(OldWeights, field))
  SAME_FIELD(Wm); SAME_FIELD(gWm); SAME_FIELD(dWm); SAME_FIELD(wstride); SAME_FIELD(ovw);
#undef SAME_FIELD
  alignas(16) const Real coefficients[]{1, 2, 3, 4, 5, 6, 7, 8};
  const Spline spline{};
  assert(spline.val(coefficients, Real(0.5), 0) == Real(3.25));
  assert(spline.der(coefficients, Real(0.5), Real(2), 0) == Real(16));
  assert(spline.val(coefficients, Real(0.5), 1) == Real(10.75));
  if constexpr (std::is_same_v<Real, double>) {
    // TM_SPLINE_PLANES stores all (a, b) pairs before the (c, d) pairs.
    alignas(16) const Real planes[]{1, 2, 5, 6, 3, 4, 7, 8};
    Spline planar{};
    planar.cstride = 2;
    planar.cdoff = 4;
    planar.n_out = 2;
    assert(planar.paired_layout());
    assert(Spline::saved(512, 516) == 4);
    assert(Spline::saved(513, 517) == 8);
    for (int c = 0; c < 2; ++c) {
      assert(planar.val(planes, Real(0.5), c) == spline.val(coefficients, Real(0.5), c));
      assert(planar.der(planes, Real(0.5), Real(2), c) == spline.der(coefficients, Real(0.5), Real(2), c));
    }
  }
}
template <class Index>
void check_rows() {
  const Index rows[]{0, 2, 2, 5};
  for (Index e = 0; e < 5; ++e)
    assert(turbomace::cuda_detail::csr_row(rows, Index(3), e) == (e < 2 ? Index(0) : Index(2)));
}
}  // namespace

int main() {
  check<float>();
  check<double>();
  check_rows<int64_t>();
  check_rows<long long>();
}
