#include "host_image_sums.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "../common/d3_math.hpp"
#include "host_lanes.hpp"

namespace vanderfast {

namespace {

using hsimd::vd;
using hsimd::splat;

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

// The displacements b = x_j - x_i (i = first .. end - 1) folded into the cell, each periodic fractional coordinate
// within 1/2, the number of their bin in the table of images and their level in it. ``x`` and ``out`` hold a stride of
// values per component, with room for a whole vector at the end.
template <class L>
void fold_row(const double* x, std::size_t stride, std::size_t j, std::size_t first, std::size_t end,
              const ImageTable& table, double* out) {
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
  for (std::size_t i = first; i < end; i += L::W) {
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
    const V u = L::inverse_sqrt(r2), part = krc * u;
    const V e = L::exp(k - part), cf = L::inverse(one + e);
    sum.s += L::where(in, cf);
    if constexpr (Derivatives) sum.template add<Virial>(L::where(in, -((cf * cf) * e) * (part * (u * u))), dx, dy, dz);
  }
  sum.template store<Virial>(out);
  return coincident;
}

// F, G and Q, of the damped terms.
template <class L, bool Derivatives, bool Virial, bool Self>
void damp_images(const double* b, const Images& images, double r0_6, double r0_8, double s6, double s8, double cutoff,
                 double* out) {
  using V = typename L::V;
  const V bx = L::splat(b[0]), by = L::splat(b[1]), bz = L::splat(b[2]);
  const V v0_6 = L::splat(r0_6), v0_8 = L::splat(r0_8), v6 = L::splat(s6), v8 = L::splat(s8);
  const V c6 = L::splat(-6.0 * s6), c8 = L::splat(-8.0 * s8), cutoff2 = L::splat(cutoff);
  Moments<L> sum;
  for (std::size_t t = 0; t < images.last; t += L::W) {
    const V dx = bx + L::load(images.x + t), dy = by + L::load(images.y + t), dz = bz + L::load(images.z + t);
    const V r2 = dx * dx + dy * dy + dz * dz;
    const auto in = within<L, Self>(r2, cutoff2);
    const V r4 = r2 * r2;
    const V d6 = r4 * r2 + v0_6, d8 = r4 * r4 + v0_8;
    const V q = L::inverse(d6 * d8);  // both reciprocals from one
    const V t6 = d8 * q, t8 = d6 * q;
    sum.s += L::where(in, v6 * t6 + v8 * t8);
    if constexpr (Derivatives) {
      sum.template add<Virial>(L::where(in, r4 * (c6 * (t6 * t6) + (c8 * r2) * (t8 * t8))), dx, dy, dz);
    }
  }
  sum.template store<Virial>(out);
}

// The pairs i <= j of atoms in tiles of two blocks of atoms, which the threads take one by one. Each tile has sums of
// its own, for the atoms of its two blocks only, and they are added in a fixed order: the result does not depend on the
// number of threads.
//   out[per_atom k ..] of each atom k and extra_out[0 .. extra) += what add(tile, of_i, of_j, extras) adds for the
// pairs of the tile, where of_i and of_j point to the sums of its first atoms i0 and j0 (the same ones for a block with
// itself) and each thread takes its own add = make_add().
struct Tile {
  std::size_t index, i0, i1, j0, j1;  // the pairs i0 <= i < i1 and j0 <= j < j1 with i <= j
};

constexpr std::size_t kMaxBlocks = 32;
std::size_t blocks_of(std::size_t n) { return std::min(kMaxBlocks, (n + 3) / 4); }
std::size_t widest_block(std::size_t n) { return (n + blocks_of(n) - 1) / blocks_of(n); }
std::size_t tile_of(std::size_t a, std::size_t b) { return b * (b + 1) / 2 + a; }  // the blocks a <= b

template <class MakeAdd>
void accumulate(std::size_t n, std::size_t per_atom, std::size_t extra, std::vector<double>& sums, double* out,
                double* extra_out, MakeAdd&& make_add) {
  const std::size_t blocks = blocks_of(n), widest = widest_block(n);
  const auto bound = [&](std::size_t b) { return b * n / blocks; };
  const std::size_t room = 2 * widest * per_atom + extra + 8;  // no cache line holds sums of two tiles
  const std::size_t tiles = tile_of(0, blocks);
  if (sums.size() < tiles * room) sums.resize(tiles * room);
  const auto of_first = [&](std::size_t t) { return sums.data() + t * room + extra; };
  const auto of_second = [&](std::size_t t) { return of_first(t) + widest * per_atom; };
  std::array<std::array<double, 6>, kMaxBlocks> extras{};
#pragma omp parallel
  {
    auto add_tile = make_add();
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t k = static_cast<std::int64_t>(tiles) - 1; k >= 0; --k) {
      const auto t = static_cast<std::size_t>(k);
      std::size_t b = 0;
      while (tile_of(0, b + 1) <= t) ++b;
      const std::size_t a = t - tile_of(0, b);
      std::fill_n(sums.data() + t * room, room, 0.0);
      add_tile(Tile{t, bound(a), bound(a + 1), bound(b), bound(b + 1)}, of_first(t),
               a == b ? of_first(t) : of_second(t), sums.data() + t * room);
    }
#pragma omp for schedule(static)
    for (std::int64_t kk = 0; kk < static_cast<std::int64_t>(blocks); ++kk) {
      const auto k = static_cast<std::size_t>(kk);
      const std::size_t values = (bound(k + 1) - bound(k)) * per_atom;
      double* to = out + bound(k) * per_atom;
      const auto add = [&](const double* from) {
        for (std::size_t v = 0; v < values; ++v) to[v] += from[v];
      };
      for (std::size_t a = 0; a < k; ++a) add(of_second(tile_of(a, k)));
      for (std::size_t b = k; b < blocks; ++b) add(of_first(tile_of(k, b)));
      for (std::size_t a = 0; a <= k; ++a)
        for (std::size_t e = 0; e < extra; ++e) extras[k][e] += sums[tile_of(a, k) * room + e];
    }
  }
  for (std::size_t k = 0; k < blocks; ++k)
    for (std::size_t e = 0; e < extra; ++e) extra_out[e] += extras[k][e];
}

template <class F>
void select(bool derivatives, bool virial, F&& f) {
  if (virial) f(std::true_type{}, std::true_type{});
  else if (derivatives) f(std::true_type{}, std::false_type{});
  else f(std::false_type{}, std::false_type{});
}

}  // namespace

std::size_t HostImageSums::few_atoms() noexcept { return Lanes::W >= 8 ? 900 : 1600; }

bool HostImageSums::prepare(const Lattice& lattice, std::size_t n, double cn_cutoff, double disp2_cutoff) {
  static_assert(ImageTable::kPad % Lanes::W == 0, "the lists of images are padded to whole vectors");
  if (n >= (std::size_t{1} << 20) || 3 * sizeof(double) * first(n) > kMaxBytes) return false;
  if (!table_.update(lattice, cn_cutoff, disp2_cutoff) || !table_.worthwhile()) return false;
  table_.place();
  return true;
}

void HostImageSums::place(const double* x, std::size_t n) {
  const std::size_t stride = n + ImageTable::kPad;
  positions_.assign(3 * stride, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t c = 0; c < 3; ++c) positions_[c * stride + i] = x[3 * i + c];
}

bool HostImageSums::count(const double* x, const std::vector<int>& species, const ImageSumParameters& p,
                          bool derivatives, bool virial, double* cn) {
  const std::size_t n = species.size(), stride = n + ImageTable::kPad;
  place(x, n);
  const std::size_t widest = widest_block(n);
  vectors_.resize(derivatives ? 3 * widest * widest * tile_of(0, blocks_of(n)) : 0);
  const std::size_t per_atom = virial ? 7 : 1;  // S and P
  double coincident = 0.0;
  std::vector<double>& total = counts_;
  total.assign(per_atom * n, 0.0);
  select(derivatives, virial, [&](auto with_derivatives, auto with_virial) {
    constexpr bool D = decltype(with_derivatives)::value, W = decltype(with_virial)::value;
    accumulate(n, per_atom, 1, tiles_, total.data(), &coincident, [&] {
      return [&, folded = std::vector<double>(5 * stride)](const Tile& tile, double* of_i, double* of_j,
                                                           double* same) mutable {
        for (std::size_t j = tile.j0; j < tile.j1; ++j) {
          const std::size_t end = std::min(tile.i1, j + 1);
          fold_row<Lanes>(positions_.data(), stride, j, tile.i0, end, table_, folded.data());
          double* oj = of_j + per_atom * (j - tile.j0);
          double* vectors = vectors_.data() + 3 * widest * (widest * tile.index + j - tile.j0);
          for (std::size_t i = tile.i0; i < end; ++i) {
            const ImageTable::Bin& bin = table_.bin(static_cast<std::size_t>(folded[3 * stride + i]));
            const auto last = static_cast<std::size_t>(bin.inner[static_cast<std::size_t>(folded[4 * stride + i])]);
            const Images images{table_.x.data() + bin.first, table_.y.data() + bin.first, table_.z.data() + bin.first,
                                last};
            const double b[3] = {folded[i], folded[stride + i], folded[2 * stride + i]};
            const double rc = p.pair[species[i] * p.n_species + species[j]].rc_cn;
            double sum[12];
            if (i == j) {
              count_images<Lanes, D, W, true>(b, images, rc, p.cn_cutoff2, sum);
            } else if (count_images<Lanes, D, W, false>(b, images, rc, p.cn_cutoff2, sum)) {
              *same = 1.0;
            }
            double* oi = of_i + per_atom * (i - tile.i0);
            oj[0] += sum[0];
            if (i != j) oi[0] += sum[0];
            if constexpr (D) std::copy(sum + 1, sum + 4, vectors + 3 * (i - tile.i0));
            if constexpr (W) {
              // The virial takes (dE/dCN_i + dE/dCN_j) P for a pair, and half of it for an atom with itself.
              for (std::size_t c = 0; c < 6; ++c) oj[1 + c] += sum[4 + c];
              if (i != j) {
                for (std::size_t c = 0; c < 6; ++c) oi[1 + c] += sum[4 + c];
              }
            }
          }
        }
      };
    });
  });
  for (std::size_t i = 0; i < n; ++i) cn[i] = total[per_atom * i];
  return coincident != 0.0;
}

void HostImageSums::add_pair_term(const std::vector<int>& species, const ImageSumParameters& p,
                                  const ContractedWeights& c, bool derivatives, bool virial, double* energy,
                                  double* dedcn, double* dedq, double* gradient, double* tensor) {
  const std::size_t n = species.size(), stride = n + ImageTable::kPad;
  const auto dot = [&](const double* contracted, std::size_t i, std::size_t j) {  // U_i^(s_j) . w_j
    const auto s = static_cast<std::size_t>(species[j]);
    const double* u = contracted + (i * static_cast<std::size_t>(p.n_species) + s) * c.pad;
    const double* w = c.w + j * c.pad;
    double sum = 0.0;
    for (int k = 0; k < c.nref[s]; ++k) sum += u[k] * w[k];
    return sum;
  };
  constexpr std::size_t kPerAtom = 6;  // energy, dE/dCN, gradient and dE/dq
  const bool charged = derivatives && c.duq != nullptr;
  std::vector<double>& total = totals_;
  total.assign(kPerAtom * n, 0.0);
  double whole[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};  // the virial
  select(derivatives, virial, [&](auto with_derivatives, auto with_virial) {
    constexpr bool D = decltype(with_derivatives)::value, W = decltype(with_virial)::value;
    accumulate(n, kPerAtom, 6, tiles_, total.data(), whole, [&] {
      return [&, folded = std::vector<double>(5 * stride)](const Tile& tile, double* of_i, double* of_j,
                                                           double* of_all) mutable {
        for (std::size_t j = tile.j0; j < tile.j1; ++j) {
          const std::size_t end = std::min(tile.i1, j + 1);
          fold_row<Lanes>(positions_.data(), stride, j, tile.i0, end, table_, folded.data());
          for (std::size_t i = tile.i0; i < end; ++i) {
            const ImageTable::Bin& bin = table_.bin(static_cast<std::size_t>(folded[3 * stride + i]));
            const auto last = static_cast<std::size_t>(bin.outer[static_cast<std::size_t>(folded[4 * stride + i])]);
            const Images images{table_.x.data() + bin.first, table_.y.data() + bin.first, table_.z.data() + bin.first,
                                last};
            const double b[3] = {folded[i], folded[stride + i], folded[2 * stride + i]};
            const PairConstants& pc = p.pair[species[i] * p.n_species + species[j]];
            double sum[12];
            (i == j ? damp_images<Lanes, D, W, true> : damp_images<Lanes, D, W, false>)(
                b, images, pc.r0_6, pc.r0_8, p.s6, p.s8 * pc.kappa, p.disp2_cutoff2, sum);
            const double c6 = dot(c.u, i, j);
            double *oi = of_i + kPerAtom * (i - tile.i0), *oj = of_j + kPerAtom * (j - tile.j0);
            const double half = 0.5 * c6 * sum[0];
            oj[0] -= half;
            if (i != j) oi[0] -= half;
            if constexpr (D) {
              oj[1] -= dot(c.du, j, i) * sum[0];
              if (charged) {
                oj[5] -= dot(c.duq, j, i) * sum[0];
                if (i != j) oi[5] -= dot(c.duq, i, j) * sum[0];
              }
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
              for (std::size_t k = 0; k < 6; ++k) of_all[k] -= weight * sum[4 + k];
            }
          }
        }
      };
    });
  });
  for (std::size_t i = 0; i < n; ++i) {
    energy[i] += total[kPerAtom * i];
    if (!derivatives) continue;
    dedcn[i] += total[kPerAtom * i + 1];
    if (charged) dedq[i] += total[kPerAtom * i + 5];
    for (std::size_t k = 0; k < 3; ++k) gradient[3 * i + k] += total[kPerAtom * i + 2 + k];
  }
  if (virial) {
    for (std::size_t k = 0; k < 6; ++k) tensor[k] += whole[k];
  }
}

void HostImageSums::add_counting_term(std::size_t n, const double* dedcn, bool virial, double* gradient, double* tensor) {
  const std::size_t widest = widest_block(n);
  accumulate(n, 3, 0, tiles_, gradient, nullptr, [&] {
    return [&](const Tile& tile, double* of_i, double* of_j, double*) {
      for (std::size_t j = tile.j0; j < tile.j1; ++j) {
        const double* vectors = vectors_.data() + 3 * widest * (widest * tile.index + j - tile.j0);
        double sum[3] = {0.0, 0.0, 0.0};
        for (std::size_t i = tile.i0; i < std::min(tile.i1, j); ++i) {
          const double g = dedcn[i] + dedcn[j];
          for (std::size_t k = 0; k < 3; ++k) {
            const double f = g * vectors[3 * (i - tile.i0) + k];
            of_i[3 * (i - tile.i0) + k] -= f;
            sum[k] += f;
          }
        }
        for (std::size_t k = 0; k < 3; ++k) of_j[3 * (j - tile.j0) + k] += sum[k];
      }
    };
  });
  if (!virial) return;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < 6; ++k) tensor[k] += dedcn[i] * counts_[7 * i + 1 + k];
}

}  // namespace vanderfast
