#include <cassert>
#include <algorithm>
#include <cmath>
#include <random>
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
inline float2 make_float2(float x, float y) { return {x, y}; }
inline int __double2loint(double x) {
  uint64_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return int(unsigned(bits));
}
inline float __uint_as_float(unsigned bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}
inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned shift) {
  return unsigned((uint64_t(hi) << 32 | lo) >> (shift & 31));
}
inline double2 __ldg(const double2* p) { return *p; }
inline long long __float2ll_rn(float f) { return std::llrint(f); }
inline void atomicOr(int* flag, int bit) { *flag |= bit; }
inline void atomicAdd(unsigned long long* p, unsigned long long v) { *p += v; }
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
    // A 16-byte record: c and d (here 0.75 and -0.375) in the low bits of b and a.
    alignas(16) Real records[2 * 516] = {};
    Spline short_rows{};
    short_rows.cstride = 2;
    short_rows.short_lo = 513;
    short_rows.short_hi = 515;
    short_rows.n_out = 516;
    short_rows.cdoff = 2 * 516 + Spline::saved(513, 515) / 2;
    assert(short_rows.paired_layout());
    const uint64_t a = 0x3ff0000000000000u | (0xbec00000u >> 15), b = 0xc000000000000000u | (0x3f400000u >> 7);
    std::memcpy(records + 2 * 514, &a, sizeof(a));
    std::memcpy(records + 2 * 514 + 1, &b, sizeof(b));
    const double2 ab = short_rows.pair_ab(records, 514);
    const float2 cd = Spline::low_cd(ab);
    assert(std::memcmp(&ab.x, &a, sizeof(a)) == 0 && std::memcmp(&ab.y, &b, sizeof(b)) == 0);
    assert(cd.x == 0.75f && cd.y == -0.375f);
  }
}
template <class Index>
void check_rows() {
  const Index rows[]{0, 2, 2, 5};
  for (Index e = 0; e < 5; ++e)
    assert(turbomace::cuda_detail::csr_row(rows, Index(3), e) == (e < 2 ? Index(0) : Index(2)));
}
}  // namespace

void test_fixed32() {
  using turbomace::cuda_detail::Fixed32;
  static_assert(std::is_standard_layout_v<Fixed32> && std::is_trivially_copyable_v<Fixed32>);
  static_assert(offsetof(Fixed32, bound) == sizeof(void*));
  constexpr float limit = Fixed32::limit(1 << 22);
  static_assert(limit == 16.0f && Fixed32::limit((1 << 22) + 1) == 8.0f);
  static_assert(Fixed32::limit(1) == 0x1p26f && Fixed32::limit(0) == Fixed32::limit(1));
  static_assert(Fixed32::limit(INT64_MAX) == 0x1p-37f);
  std::mt19937 rng(252);
  float terms[] = {1.f, 0x1p-26f, -1.f, -0x1p-36f, 0x1p-37f, -3.f * 0x1p-37f};
  for (int rep = 0; rep < 100; ++rep) {
    std::shuffle(std::begin(terms), std::end(terms), rng);
    unsigned long long total = 0;
    int bad = 0;
    for (float x : terms) Fixed32{&total, limit}.add(0, &bad, x);
    assert(!bad && Fixed32::value(total) == 0x1p-26f - 3.f * 0x1p-36f);
  }
  for (const float x : {limit, -limit, INFINITY, -INFINITY, NAN}) {
    unsigned long long total = 0;
    int bad = 0;
    Fixed32{&total, limit}.add(0, &bad, x);
    Fixed32{&total, limit}.add(0, &bad, -x);
    assert(bad && total == 0);
  }
  for (const float sign : {-1.f, 1.f}) {
    unsigned long long total = 0;
    int bad = 0;
    const float x = std::nextafter(sign * limit, 0.f);
    Fixed32{&total, limit}.add(0, &bad, x);
    assert(!bad && Fixed32::value(total) == x);
    assert(Fixed32::value(total * (1 << 22)) == x * (1 << 22));
  }
}

// The word of a half-size forward row: 20 bits of the slope in units of the row's largest, 12 of the curvature.
void test_pack_tail() {
  using namespace turbomace::cuda_detail;
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> unit(-1, 1);
  for (int i = 0; i < 20000; ++i) {
    const double slope = i < 4 ? (i & 1 ? 1 : -1) : unit(rng), curvature = i < 4 ? (i & 2 ? 1 : -1) : unit(rng);
    const float x = float(0.5 * unit(rng)), sb = 0.02f, sc = 3e-5f;
    const unsigned ic = unsigned(std::clamp(std::floor((curvature + 1) * 2048 + 0.5), 0., 4095.));
    const unsigned ib = unsigned(std::clamp(std::floor(((slope + 1) * 4194304 - (ic >> 9)) / 8 + 0.5), 0., 1048575.));
    const float kb = x * (2.f * sb), kc = x * x * (4096.f * sc);
    const double want = x * double(sb) * slope + x * double(x) * double(sc) * (double(ic) / 2048 - 1);
    const double got = pack_tail(ib << 12 | ic, kb, kc, pack_offset(kb, kc));
    assert(std::fabs(got - want) < 2e-8);
    assert(std::fabs(double(ic) / 2048 - 1 - curvature) <= 1. / 2048);
  }
}

int main() {
  test_fixed32();
  test_pack_tail();
  check<float>();
  check<double>();
  check_rows<int64_t>();
  check_rows<long long>();
}
