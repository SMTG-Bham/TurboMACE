#include "host_image_sums.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../common/d3_math.hpp"
#include "host_simd.hpp"

namespace vanderfast {

namespace {

using hsimd::vd;
using hsimd::splat;

// The vectors of the sums: those of the host kernels, or 64-byte ones in the AVX-512 module (the loops are divisions
// and long products over at least some ten images, so the wider ones pay there).
#if defined(__AVX512F__) && defined(__AVX512DQ__) && TM_SIMD_BYTES == 32
struct Lanes {
  using V = __m512d;
  static constexpr std::size_t W = 8;
  static V splat(double x) { return _mm512_set1_pd(x); }
  static V load(const double* p) { return _mm512_loadu_pd(p); }
  static void store(double* p, V x) { _mm512_storeu_pd(p, x); }
  static V sqrt(V x) { return _mm512_sqrt_pd(x); }
  static V exp(V x) {  // the polynomial of vexp; no lane is NaN or overflows here (x <= kKcn)
    using M = hsimd::sv::VMath<double>;
    x = _mm512_max_pd(x, splat(M::lo));
    const V n = _mm512_roundscale_pd(x * splat(M::log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const V r = (x - n * splat(M::ln2_hi)) - n * splat(M::ln2_lo);
    V p = splat(M::c[M::deg]);
    for (int k = M::deg - 1; k >= 0; --k) p = p * r + splat(M::c[k]);
    return _mm512_scalef_pd(p, n);
  }
  static __mmask8 less(V a, V b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
  static __mmask8 at_most(V a, V b) { return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); }
  static V where(__mmask8 m, V x) { return _mm512_maskz_mov_pd(m, x); }
  static bool any(__mmask8 m) { return m != 0; }
  static vd half(V x) { return (vd)_mm256_add_pd(_mm512_castpd512_pd256(x), _mm512_extractf64x4_pd(x, 1)); }
};
#else
struct Lanes {
  using V = vd;
  static constexpr std::size_t W = hsimd::W;
  static V splat(double x) { return hsimd::splat(x); }
  static V load(const double* p) { return hsimd::load(p); }
  static void store(double* p, V x) { hsimd::store(p, x); }
  static V sqrt(V x) { return hsimd::vsqrt(x); }
  static V exp(V x) { return hsimd::sv::vexp<double>(x); }
  static auto less(V a, V b) { return a < b; }
  static auto at_most(V a, V b) { return a <= b; }
  template <class M>
  static V where(M m, V x) {
    return (V)((hsimd::vu)m & (hsimd::vu)x);
  }
  template <class M>
  static bool any(M m) {
    return hsimd::lane_bits(m) != 0;
  }
  static vd half(V x) { return x; }
};
#endif

template <class L>
struct Moments {
  using V = typename L::V;
  V s, x, y, z, xx, yy, zz, yz, xz, xy;
  Moments() { s = x = y = z = xx = yy = zz = yz = xz = xy = L::splat(0.0); }
  template <bool Virial>
  void add(V g, V dx, V dy, V dz) {
    const V gx = g * dx, gy = g * dy, gz = g * dz;
    x += gx;
    y += gy;
    z += gz;
    if constexpr (Virial) {
      xx += gx * dx;
      yy += gy * dy;
      zz += gz * dz;
      yz += gy * dz;
      xz += gx * dz;
      xy += gx * dy;
    }
  }
};

// The lane sums of four vectors of four lanes, (lane 0 + lane 1) + (lane 2 + lane 3).
inline void lane_sums(vd a, vd b, vd c, vd d, double* out) {
#if VF_HOST_TRANSPOSE
  hsimd::transpose(a, b, c, d);
  hsimd::store(out, (a + b) + (c + d));
#else
  const vd v[4] = {a, b, c, d};
  for (int k = 0; k < 4; ++k) out[k] = hsimd::hsum(v[k]);
#endif
}

// The displacements x_j - x_i (i = 0..j, row j) folded into the cell, each periodic fractional coordinate within 1/2,
// and the part of a pair's prefix of the table that depends on them. ``x`` and ``out`` hold a stride of values per
// component, with room for a whole vector at the end.
template <class L>
void fold_row(const double* x, std::size_t stride, std::size_t j, const ImageTable& table, double* out) {
  using V = typename L::V;
  const V whole = L::splat(0x1.8p52), scale = L::splat(table.per_length());  // x + 1.5 2^52 rounds x to an integer
  V m[9], h[9], xj[3];
  for (std::size_t k = 0; k < 9; ++k) {
    m[k] = L::splat(table.inverse()[k]);
    h[k] = L::splat(table.basis()[k]);
  }
  for (std::size_t c = 0; c < 3; ++c) xj[c] = L::splat(x[c * stride + j]);
  for (std::size_t i = 0; i <= j; i += L::W) {
    V d[3], n[3];
    for (std::size_t c = 0; c < 3; ++c) d[c] = xj[c] - L::load(x + c * stride + i);
    for (std::size_t k = 0; k < 3; ++k) n[k] = (d[0] * m[k] + d[1] * m[3 + k] + d[2] * m[6 + k] + whole) - whole;
    V b2 = L::splat(0.0);
    for (std::size_t c = 0; c < 3; ++c) {
      const V b = d[c] - (n[0] * h[c] + n[1] * h[3 + c] + n[2] * h[6 + c]);
      L::store(out + c * stride + i, b);
      b2 += b * b;
    }
    L::store(out + 3 * stride + i, scale * L::sqrt(b2));
  }
}

struct Pair {
  double b[3];
  std::size_t first, last_cn, last_pair;  // of the table
  double rc, r0_6, r0_8, s6, s8;
  double cn_cutoff2, disp2_cutoff2;
};

// The sums of one pair; true if two sites coincide.
template <class L, bool Derivatives, bool Virial>
bool pair_sums(const Pair& p, const double* tx, const double* ty, const double* tz, double* s, double* f, double* vectors,
               double* tensors) {
  using V = typename L::V;
  const V bx = L::splat(p.b[0]), by = L::splat(p.b[1]), bz = L::splat(p.b[2]), one = L::splat(1.0);
  bool coincident = false;
  Moments<L> cn, pair;
  {  // counting function cf = 1 / (1 + exp(-k (rc / r - 1)))
    const V k = L::splat(math::kKcn), krc = L::splat(math::kKcn * p.rc);
    const V cutoff2 = L::splat(p.cn_cutoff2), exclusion2 = L::splat(math::kCnExclusionR2);
    for (std::size_t t = p.first; t < p.last_cn; t += L::W) {
      const V dx = bx + L::load(tx + t), dy = by + L::load(ty + t), dz = bz + L::load(tz + t);
      const V r2 = dx * dx + dy * dy + dz * dz;
      if (L::any(L::less(r2, exclusion2))) coincident = true;
      const auto in = L::at_most(r2, cutoff2);
      const V u = one / (r2 * L::sqrt(r2));  // 1 / r^3
      const V e = L::exp(k - krc * (u * r2)), cf = one / (one + e);
      cn.s += L::where(in, cf);
      if constexpr (Derivatives) cn.template add<Virial>(L::where(in, -((cf * cf) * e) * (krc * u)), dx, dy, dz);
    }
  }
  {
    const V r0_6 = L::splat(p.r0_6), r0_8 = L::splat(p.r0_8), s6 = L::splat(p.s6), s8 = L::splat(p.s8);
    const V c6 = L::splat(-6.0 * p.s6), c8 = L::splat(-8.0 * p.s8), cutoff2 = L::splat(p.disp2_cutoff2);
    for (std::size_t t = p.first; t < p.last_pair; t += L::W) {
      const V dx = bx + L::load(tx + t), dy = by + L::load(ty + t), dz = bz + L::load(tz + t);
      const V r2 = dx * dx + dy * dy + dz * dz;
      const auto in = L::at_most(r2, cutoff2);
      const V r4 = r2 * r2;
      const V d6 = r4 * r2 + r0_6, d8 = r4 * r4 + r0_8;
      const V q = one / (d6 * d8);  // both reciprocals from one division
      const V t6 = d8 * q, t8 = d6 * q;
      pair.s += L::where(in, s6 * t6 + s8 * t8);
      if constexpr (Derivatives) {
        pair.template add<Virial>(L::where(in, r4 * (c6 * (t6 * t6) + (c8 * r2) * (t8 * t8))), dx, dy, dz);
      }
    }
  }
  const auto h = [](V x) { return L::half(x); };
  double a[4], b[4];
  lane_sums(h(cn.s), h(cn.x), h(cn.y), h(cn.z), a);
  lane_sums(h(pair.s), h(pair.x), h(pair.y), h(pair.z), b);
  *s = a[0];
  *f = b[0];
  if constexpr (Derivatives) {
    for (int k = 0; k < 3; ++k) {
      vectors[k] = a[1 + k];
      vectors[3 + k] = b[1 + k];
    }
  }
  if constexpr (Virial) {
    lane_sums(h(cn.xx), h(cn.yy), h(cn.zz), h(cn.yz), tensors);
    lane_sums(h(cn.xz), h(cn.xy), h(pair.xx), h(pair.yy), tensors + 4);
    lane_sums(h(pair.zz), h(pair.yz), h(pair.xz), h(pair.xy), tensors + 8);
  }
  return coincident;
}

using Kernel = bool (*)(const Pair&, const double*, const double*, const double*, double*, double*, double*, double*);

template <class L>
Kernel kernel_for(bool derivatives, bool virial) {
  static_assert(L::W <= ImageTable::kPad, "whole vectors may read past the last image");
  return !derivatives ? pair_sums<L, false, false> : virial ? pair_sums<L, true, true> : pair_sums<L, true, false>;
}

}  // namespace

bool HostImageSums::prepare(const Lattice& lattice, std::size_t n, double cutoff) {
  if (n >= (std::size_t{1} << 20) || 20 * sizeof(double) * first(n) > kMaxBytes) return false;
  if (!table_.update(lattice, cutoff) || !table_.worthwhile(cutoff)) return false;
  table_.place();
  return true;
}

bool HostImageSums::run(const double* x, const std::vector<int>& species, const ImageSumParameters& p,
                        bool derivatives, bool virial) {
  const std::size_t n = species.size();
  s_.resize(first(n));
  f_.resize(first(n));
  vectors_.resize(derivatives ? 6 * first(n) : 0);
  tensors_.resize(virial ? 12 * first(n) : 0);
  const Kernel kernel = kernel_for<Lanes>(derivatives, virial);
  const std::size_t stride = n + ImageTable::kPad;
  positions_.assign(3 * stride, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t c = 0; c < 3; ++c) positions_[c * stride + i] = x[3 * i + c];
  const double cn_steps = std::sqrt(p.cn_cutoff2) * table_.per_length();
  const double pair_steps = std::sqrt(p.disp2_cutoff2) * table_.per_length();
  bool coincident = false;
#pragma omp parallel reduction(|| : coincident)
  {
    std::vector<double> folded(4 * stride);
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t jj = static_cast<std::int64_t>(n) - 1; jj >= 0; --jj) {  // the longest rows first
      const auto j = static_cast<std::size_t>(jj);
      fold_row<Lanes>(positions_.data(), stride, j, table_, folded.data());
      for (std::size_t i = 0; i <= j; ++i) {
        const PairConstants& pc = p.pair[species[i] * p.n_species + species[j]];
        const double steps = folded[3 * stride + i];
        const Pair a{{folded[i], folded[stride + i], folded[2 * stride + i]},
                     i == j ? std::size_t{1} : 0,  // an atom is not its own neighbour
                     table_.after(cn_steps + steps), table_.after(pair_steps + steps),
                     pc.rc_cn, pc.r0_6, pc.r0_8, p.s6, p.s8 * pc.kappa, p.cn_cutoff2, p.disp2_cutoff2};
        const std::size_t k = first(j) + i;
        if (kernel(a, table_.x.data(), table_.y.data(), table_.z.data(), s_.data() + k, f_.data() + k,
                   vectors_.data() + (derivatives ? 6 * k : 0), tensors_.data() + (virial ? 12 * k : 0))) {
          coincident = true;
        }
      }
    }
  }
  return coincident;
}

}  // namespace vanderfast
