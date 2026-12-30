#include "host_image_sums.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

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
  static __mmask8 both(__mmask8 a, __mmask8 b) { return a & b; }
  static V min(V a, V b) { return _mm512_min_pd(a, b); }
  static V max(V a, V b) { return _mm512_max_pd(a, b); }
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
  static M both(M a, M b) {
    return a & b;
  }
  static V min(V a, V b) { return a < b ? a : b; }
  static V max(V a, V b) { return a > b ? a : b; }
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
  // s, x .. z and xx .. xy summed over the lanes; ``out`` has room for 12.
  template <bool Virial>
  void store(double* out) const {
    const vd none = hsimd::splat(0.0);
    lane_sums(L::half(s), L::half(x), L::half(y), L::half(z), out);
    if constexpr (Virial) {
      lane_sums(L::half(xx), L::half(yy), L::half(zz), L::half(yz), out + 4);
      lane_sums(L::half(xz), L::half(xy), none, none, out + 8);
    }
  }
};

// The displacements b = x_j - x_i (i = 0..j, row j) folded into the cell, each periodic fractional coordinate within
// 1/2, the number of their bin in the table of images and their level in it. ``x`` and ``out`` hold a stride of values
// per component, with room for a whole vector at the end.
template <class L>
void fold_row(const double* x, std::size_t stride, std::size_t j, const ImageTable& table, double* out) {
  using V = typename L::V;
  const V whole = L::splat(0x1.8p52);  // x + 1.5 2^52 rounds x to an integer
  const V scale = L::splat(table.levels_per_length()), half = L::splat(0.5), one = L::splat(1.0);
  V m[9], h[9], xj[3], bins[3], inverse_bins[3], last[3];
  for (std::size_t k = 0; k < 9; ++k) {
    m[k] = L::splat(table.inverse()[k]);
    h[k] = L::splat(table.basis()[k]);
  }
  for (std::size_t c = 0; c < 3; ++c) {
    xj[c] = L::splat(x[c * stride + j]);
    bins[c] = L::splat(table.bins()[c]);
    inverse_bins[c] = L::splat(1.0 / table.bins()[c]);
    last[c] = L::splat(table.bins()[c] - 1.0);
  }
  for (std::size_t i = 0; i <= j; i += L::W) {
    V d[3], n[3], a[3], e[3];
    for (std::size_t c = 0; c < 3; ++c) d[c] = xj[c] - L::load(x + c * stride + i);
    for (std::size_t k = 0; k < 3; ++k) {
      const V f = d[0] * m[k] + d[1] * m[3 + k] + d[2] * m[6 + k];
      n[k] = (f + whole) - whole;
      const V g = (f - n[k] + half) * bins[k];                              // 0 .. bins
      a[k] = L::min(L::max((g - half + whole) - whole, L::splat(0.0)), last[k]);  // its bin
      e[k] = (g - a[k] - half) * inverse_bins[k];                           // from the centre of the bin
    }
    V r2 = L::splat(0.0);
    for (std::size_t c = 0; c < 3; ++c) {
      L::store(out + c * stride + i, d[c] - (n[0] * h[c] + n[1] * h[3 + c] + n[2] * h[6 + c]));
      const V v = e[0] * h[c] + e[1] * h[3 + c] + e[2] * h[6 + c];
      r2 += v * v;
    }
    L::store(out + 3 * stride + i, (a[0] * bins[1] + a[1]) * bins[2] + a[2]);
    L::store(out + 4 * stride + i, L::min(scale * L::sqrt(r2) + one, L::splat(ImageTable::kLevels)));
  }
}

template <class L, bool Self>
auto within(typename L::V r2, typename L::V cutoff2) {
  if constexpr (Self) return L::both(L::at_most(r2, cutoff2), L::less(L::splat(0.0), r2));
  else return L::at_most(r2, cutoff2);
}

// Translations of one pair: whole vectors of them, up to ``last``.
struct Images {
  const double *x, *y, *z;
  std::size_t last;
};

// The sums over the images of one pair, in the order of Moments. ``Self``: an atom with its own images, but not with
// itself.
//
// S, V and P, of the counting function cf = 1 / (1 + exp(-k (rc / r - 1))). True if two sites coincide.
template <class L, bool Derivatives, bool Virial, bool Self>
bool count_images(const double* b, const Images& images, double rc, double cutoff, double* out) {
  using V = typename L::V;
  const V bx = L::splat(b[0]), by = L::splat(b[1]), bz = L::splat(b[2]), one = L::splat(1.0);
  const V k = L::splat(math::kKcn), krc = L::splat(math::kKcn * rc);
  const V cutoff2 = L::splat(cutoff), exclusion2 = L::splat(math::kCnExclusionR2);
  bool coincident = false;
  Moments<L> sum;
  for (std::size_t t = 0; t < images.last; t += L::W) {
    const V dx = bx + L::load(images.x + t), dy = by + L::load(images.y + t), dz = bz + L::load(images.z + t);
    const V r2 = dx * dx + dy * dy + dz * dz;
    if constexpr (!Self) {
      if (L::any(L::less(r2, exclusion2))) coincident = true;
    }
    const auto in = within<L, Self>(r2, cutoff2);
    const V u = one / (r2 * L::sqrt(r2));  // 1 / r^3
    const V e = L::exp(k - krc * (u * r2)), cf = one / (one + e);
    sum.s += L::where(in, cf);
    if constexpr (Derivatives) sum.template add<Virial>(L::where(in, -((cf * cf) * e) * (krc * u)), dx, dy, dz);
  }
  sum.template store<Virial>(out);
  return coincident;
}

// F, G and Q, of the damped terms.
template <class L, bool Derivatives, bool Virial, bool Self>
void damp_images(const double* b, const Images& images, double r0_6, double r0_8, double s6, double s8, double cutoff,
                 double* out) {
  using V = typename L::V;
  const V bx = L::splat(b[0]), by = L::splat(b[1]), bz = L::splat(b[2]), one = L::splat(1.0);
  const V v0_6 = L::splat(r0_6), v0_8 = L::splat(r0_8), v6 = L::splat(s6), v8 = L::splat(s8);
  const V c6 = L::splat(-6.0 * s6), c8 = L::splat(-8.0 * s8), cutoff2 = L::splat(cutoff);
  Moments<L> sum;
  for (std::size_t t = 0; t < images.last; t += L::W) {
    const V dx = bx + L::load(images.x + t), dy = by + L::load(images.y + t), dz = bz + L::load(images.z + t);
    const V r2 = dx * dx + dy * dy + dz * dz;
    const auto in = within<L, Self>(r2, cutoff2);
    const V r4 = r2 * r2;
    const V d6 = r4 * r2 + v0_6, d8 = r4 * r4 + v0_8;
    const V q = one / (d6 * d8);  // both reciprocals from one division
    const V t6 = d8 * q, t8 = d6 * q;
    sum.s += L::where(in, v6 * t6 + v8 * t8);
    if constexpr (Derivatives) {
      sum.template add<Virial>(L::where(in, r4 * (c6 * (t6 * t6) + (c8 * r2) * (t8 * t8))), dx, dy, dz);
    }
  }
  sum.template store<Virial>(out);
}

// out[0 .. size) += the sum of what row(j, a) adds to a[0 .. size) for every j < n, where each thread takes its own
// row = make_row(). The rows are taken in a fixed number of parts with a sum each, so the result does not depend on the
// number of threads.
template <class MakeRow>
void accumulate(std::size_t n, std::size_t size, std::vector<double>& sums, double* out, MakeRow&& make_row) {
  const std::size_t parts = std::min<std::size_t>(32, n);
  const auto bound = [&](std::size_t q) {  // about the same number of pairs in each part
    return q == parts ? n
                      : static_cast<std::size_t>(static_cast<double>(n) *
                                                 std::sqrt(static_cast<double>(q) / static_cast<double>(parts)));
  };
  sums.assign(parts * size, 0.0);
#pragma omp parallel
  {
    auto row = make_row();
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t k = static_cast<std::int64_t>(parts) - 1; k >= 0; --k) {
      const auto part = static_cast<std::size_t>(k);
      for (std::size_t j = bound(part); j < bound(part + 1); ++j) row(j, sums.data() + part * size);
    }
#pragma omp for schedule(static)
    for (std::int64_t kk = 0; kk < static_cast<std::int64_t>(size); ++kk) {
      const auto k = static_cast<std::size_t>(kk);
      for (std::size_t part = 0; part < parts; ++part) out[k] += sums[part * size + k];
    }
  }
}

template <class F>
void select(bool derivatives, bool virial, F&& f) {
  if (virial) f(std::true_type{}, std::true_type{});
  else if (derivatives) f(std::true_type{}, std::false_type{});
  else f(std::false_type{}, std::false_type{});
}

}  // namespace

bool HostImageSums::prepare(const Lattice& lattice, std::size_t n, double cn_cutoff, double disp2_cutoff) {
  static_assert(ImageTable::kPad % Lanes::W == 0, "the lists of images are padded to whole vectors");
  if (n >= (std::size_t{1} << 20) || 3 * sizeof(double) * first(n) > kMaxBytes) return false;
  if (!table_.update(lattice, cn_cutoff, disp2_cutoff) || !table_.worthwhile()) return false;
  table_.place();
  return true;
}

bool HostImageSums::count(const double* x, const std::vector<int>& species, const ImageSumParameters& p,
                          bool derivatives, bool virial, double* cn) {
  const std::size_t n = species.size(), stride = n + ImageTable::kPad;
  positions_.assign(3 * stride, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t c = 0; c < 3; ++c) positions_[c * stride + i] = x[3 * i + c];
  vectors_.resize(derivatives ? 3 * first(n) : 0);
  const std::size_t size = n + (virial ? 6 * n : 0) + 1;  // S and P by atom, and whether two sites coincide
  std::vector<double>& total = counts_;
  total.assign(size, 0.0);
  select(derivatives, virial, [&](auto with_derivatives, auto with_virial) {
    constexpr bool D = decltype(with_derivatives)::value, W = decltype(with_virial)::value;
    accumulate(n, size, parts_, total.data(), [&] {
      return [&, folded = std::vector<double>(5 * stride)](std::size_t j, double* out) mutable {
        fold_row<Lanes>(positions_.data(), stride, j, table_, folded.data());
        for (std::size_t i = 0; i <= j; ++i) {
          const ImageTable::Bin& bin = table_.bin(static_cast<std::size_t>(folded[3 * stride + i]));
          const auto last = static_cast<std::size_t>(bin.inner[static_cast<std::size_t>(folded[4 * stride + i])]);
          const Images images{table_.x.data() + bin.first, table_.y.data() + bin.first, table_.z.data() + bin.first, last};
          const double b[3] = {folded[i], folded[stride + i], folded[2 * stride + i]};
          const double rc = p.pair[species[i] * p.n_species + species[j]].rc_cn;
          double sum[12];
          if (i == j) {
            count_images<Lanes, D, W, true>(b, images, rc, p.cn_cutoff2, sum);
          } else if (count_images<Lanes, D, W, false>(b, images, rc, p.cn_cutoff2, sum)) {
            out[size - 1] = 1.0;
          }
          out[j] += sum[0];
          if (i != j) out[i] += sum[0];
          if constexpr (D) std::copy(sum + 1, sum + 4, vectors_.data() + 3 * (first(j) + i));
          if constexpr (W) {
            // The virial takes (dE/dCN_i + dE/dCN_j) P for a pair, and half of it for an atom with itself.
            double *pi = out + n + 6 * i, *pj = out + n + 6 * j;
            for (std::size_t c = 0; c < 6; ++c) pj[c] += sum[4 + c];
            if (i != j) {
              for (std::size_t c = 0; c < 6; ++c) pi[c] += sum[4 + c];
            }
          }
        }
      };
    });
  });
  std::copy(total.begin(), total.begin() + static_cast<std::ptrdiff_t>(n), cn);
  return total[size - 1] != 0.0;
}

void HostImageSums::add_pair_term(const std::vector<int>& species, const ImageSumParameters& p,
                                  const ContractedWeights& c, bool derivatives, bool virial, double* energy,
                                  double* dedcn, double* gradient, double* tensor) {
  const std::size_t n = species.size(), stride = n + ImageTable::kPad;
  const auto dot = [&](const double* contracted, std::size_t i, std::size_t j) {  // U_i^(s_j) . w_j
    const auto s = static_cast<std::size_t>(species[j]);
    const double* u = contracted + (i * static_cast<std::size_t>(p.n_species) + s) * c.pad;
    const double* w = c.w + j * c.pad;
    double sum = 0.0;
    for (int k = 0; k < c.nref[s]; ++k) sum += u[k] * w[k];
    return sum;
  };
  const std::size_t size = 5 * n + 6;  // energy, dE/dCN and gradient by atom, and the virial
  std::vector<double>& total = totals_;
  total.assign(size, 0.0);
  select(derivatives, virial, [&](auto with_derivatives, auto with_virial) {
    constexpr bool D = decltype(with_derivatives)::value, W = decltype(with_virial)::value;
    accumulate(n, size, parts_, total.data(), [&] {
      return [&, folded = std::vector<double>(5 * stride)](std::size_t j, double* out) mutable {
        fold_row<Lanes>(positions_.data(), stride, j, table_, folded.data());
        for (std::size_t i = 0; i <= j; ++i) {
          const ImageTable::Bin& bin = table_.bin(static_cast<std::size_t>(folded[3 * stride + i]));
          const auto last = static_cast<std::size_t>(bin.outer[static_cast<std::size_t>(folded[4 * stride + i])]);
          const Images images{table_.x.data() + bin.first, table_.y.data() + bin.first, table_.z.data() + bin.first, last};
          const double b[3] = {folded[i], folded[stride + i], folded[2 * stride + i]};
          const PairConstants& pc = p.pair[species[i] * p.n_species + species[j]];
          double sum[12];
          (i == j ? damp_images<Lanes, D, W, true> : damp_images<Lanes, D, W, false>)(
              b, images, pc.r0_6, pc.r0_8, p.s6, p.s8 * pc.kappa, p.disp2_cutoff2, sum);
          const double c6 = dot(c.u, i, j);
          double *oi = out + 5 * i, *oj = out + 5 * j;
          const double half = 0.5 * c6 * sum[0];
          oj[0] -= half;
          if (i != j) oi[0] -= half;
          if constexpr (D) {
            oj[1] -= dot(c.du, j, i) * sum[0];
            if (i != j) {
              oi[1] -= dot(c.du, i, j) * sum[0];
              for (std::size_t k = 0; k < 3; ++k) {
                const double f = c6 * sum[1 + k];
                oi[2 + k] += f;
                oj[2 + k] -= f;
              }
            }
          }
          if constexpr (W) {
            const double weight = i == j ? 0.5 * c6 : c6;
            for (std::size_t k = 0; k < 6; ++k) out[5 * n + k] -= weight * sum[4 + k];
          }
        }
      };
    });
  });
  for (std::size_t i = 0; i < n; ++i) {
    energy[i] += total[5 * i];
    if (!derivatives) continue;
    dedcn[i] += total[5 * i + 1];
    for (std::size_t k = 0; k < 3; ++k) gradient[3 * i + k] += total[5 * i + 2 + k];
  }
  if (virial) {
    for (std::size_t k = 0; k < 6; ++k) tensor[k] += total[5 * n + k];
  }
}

void HostImageSums::add_counting_term(std::size_t n, const double* dedcn, bool virial, double* gradient, double* tensor) {
  accumulate(n, 3 * n, parts_, gradient, [&] {
    return [&](std::size_t j, double* out) {
      const double* vectors = vectors_.data() + 3 * first(j);
      for (std::size_t i = 0; i < j; ++i) {
        const double g = dedcn[i] + dedcn[j];
        for (std::size_t k = 0; k < 3; ++k) {
          const double f = g * vectors[3 * i + k];
          out[3 * i + k] -= f;
          out[3 * j + k] += f;
        }
      }
    };
  });
  if (!virial) return;
  const double* tensors = counts_.data() + n;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < 6; ++k) tensor[k] += dedcn[i] * tensors[6 * i + k];
}

}  // namespace vanderfast
