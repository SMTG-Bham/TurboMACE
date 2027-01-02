#include "host_charge_sums.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "host_error_function.hpp"

namespace vanderfast {

namespace {

using V = Lanes::V;
using M = Lanes::M;
constexpr std::size_t W = Lanes::W;
constexpr double kSplit = ErrorFunctionTables::kSplit, kShift = ErrorFunctionTables::kShift;
constexpr double kEnd = ErrorFunctionTables::kEnd;
constexpr int kNear = ErrorFunctionTables::kNear, kFar = ErrorFunctionTables::kFar;
constexpr double kTwoPi = 6.283185307179586;
constexpr double kClose2 = DBL_EPSILON;  // squared distance (bohr^2) of images at the same place, which are left out
constexpr double kTie = 0.01;            // bohr^2, as multicharge

inline V negative(V x) { return Lanes::splat(0.0) - x; }

// s F(x), where ``full`` is s / sqrt(x) (or the same with the derivatives), for the lanes ``in``.
inline V screened(V x, V s, V full, M in, const double* near, const double* far) {
  const M low = Lanes::less(x, Lanes::splat(kSplit));
  V result = full;
  if (Lanes::any(Lanes::except(Lanes::both(in, Lanes::at_most(x, Lanes::splat(kEnd))), low))) {
    const M end = Lanes::at_most(x, Lanes::splat(kEnd));
    const V missing = Lanes::far_polynomial<kFar>(Lanes::min(x, Lanes::splat(kEnd)) - Lanes::splat(kShift), far);
    result = result - s * Lanes::where(end, missing);
  }
  if (Lanes::any(Lanes::both(in, low))) {
    result = Lanes::pick(low, s * Lanes::near_polynomial<kNear>(x, near), result);
  }
  return result;
}

}  // namespace

// The pairs of a tile, or a part of them, before their sums.
struct HostChargeSums::Tile {
  static constexpr std::size_t kHold = 1024, kRoom = kHold + 27 * W + W;
  std::vector<double> x, y, z, gamma, out, weight, rows, columns, charge;
  std::vector<std::int32_t> slot;  // place in the tile, row * block + column
  std::vector<V> phi;              // for each translation, the sum of the pairs' terms
  double tensor[6];                // of the parts that are not in ``phi``
  std::size_t held = 0, block = 0;
  Tile(std::size_t block_size, std::size_t species, std::size_t translations)
      : x(kRoom), y(kRoom), z(kRoom), gamma(kRoom), out(block_size * block_size), weight(block_size * (block_size + W)),
        rows(3 * block_size), columns(3 * block_size), charge(species * (block_size + W)), slot(kRoom),
        phi(translations), block(block_size) {}
};

void HostChargeSums::build(const EwaldSetup* setup, const std::array<double, 9>& cell, const std::vector<double>& rad) {
  n_species_ = rad.size();
  gamma_.resize(n_species_ * n_species_);
  for (std::size_t s = 0; s < n_species_; ++s) {
    for (std::size_t t = 0; t < n_species_; ++t) {
      gamma_[s * n_species_ + t] = 1.0 / std::sqrt(rad[s] * rad[s] + rad[t] * rad[t]);
    }
  }
  periodic_ = setup != nullptr;
  trans_.assign(4, 0.0);
  recip_.clear();
  steps_.clear();
  largest_step_ = 0;
  alpha_ = 0.0;
  limit_ = DBL_MAX;
  if (!periodic_) return;
  const EwaldSetup& e = *setup;
  alpha_ = e.alpha;
  const bool converged = e.mode == EwaldMode::Converged;
  limit_ = converged ? e.real_cutoff : DBL_MAX;
  tie_ = converged ? -1.0 : kTie;
  cell_ = cell;
  const std::size_t T = e.n_trans();
  std::vector<std::array<double, 4>> trans(T);
  for (std::size_t k = 0; k < T; ++k) {
    const double* t = e.dtrans.data() + 3 * k;
    trans[k] = {t[0], t[1], t[2], std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2])};
  }
  std::stable_sort(trans.begin(), trans.end(), [](const auto& a, const auto& b) { return a[3] < b[3]; });
  trans_.resize(4 * T);
  for (std::size_t k = 0; k < T; ++k) std::copy(trans[k].begin(), trans[k].end(), trans_.begin() + static_cast<std::ptrdiff_t>(4 * k));
  nearest_.clear();
  for (int i = -1; i <= 1; ++i) {
    for (int j = -1; j <= 1; ++j) {
      for (int k = -1; k <= 1; ++k) {
        double t[3];
        for (std::size_t c = 0; c < 3; ++c) t[c] = i * cell[c] + j * cell[3 + c] + k * cell[6 + c];
        nearest_.insert(nearest_.end(), {t[0], t[1], t[2], t[0] * t[0] + t[1] * t[1] + t[2] * t[2]});
      }
    }
  }
  // Of each reciprocal vector and its opposite one is taken, with twice the weight.
  const double volume = cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
                        cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
                        cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]);
  for (std::size_t k = 0; k < 3; ++k) {
    const double *a = cell.data() + 3 * ((k + 1) % 3), *b = cell.data() + 3 * ((k + 2) % 3);
    for (std::size_t c = 0; c < 3; ++c) {
      back_[3 * k + c] = kTwoPi * (a[(c + 1) % 3] * b[(c + 2) % 3] - a[(c + 2) % 3] * b[(c + 1) % 3]) / volume;
    }
  }
  const double scale = 2.0 * 2.0 * kTwoPi / e.volume, alpha2 = e.alpha * e.alpha;
  for (std::size_t k = 0; k < e.n_recip(); ++k) {
    const double* g = e.rtrans.data() + 3 * k;
    std::array<int, 3> step;
    for (std::size_t c = 0; c < 3; ++c) {
      const double* a = cell.data() + 3 * c;
      step[c] = static_cast<int>(std::lround((g[0] * a[0] + g[1] * a[1] + g[2] * a[2]) / kTwoPi));
      largest_step_ = std::max(largest_step_, std::abs(step[c]));
    }
    if (step < std::array<int, 3>{0, 0, 0}) continue;
    const double g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    const double term = scale * std::exp(-0.25 * g2 / alpha2) / g2, strain = 2.0 / g2 + 0.5 / alpha2;
    steps_.push_back(step);
    recip_.insert(recip_.end(), {g[0], g[1], g[2], term, term * (strain * g[0] * g[0] - 1.0),
                                 term * (strain * g[1] * g[1] - 1.0), term * (strain * g[2] * g[2] - 1.0),
                                 term * strain * g[1] * g[2], term * strain * g[0] * g[2], term * strain * g[0] * g[1]});
  }
}

void HostChargeSums::prepare(const double* x, const std::vector<int>& species) {
  n_ = species.size();
  species_ = species;
  // Small systems have many tiles for the threads, and large ones little to add up.
  block_ = n_ <= 640 ? 16 : n_ <= 1280 ? 32 : 64;
  const std::size_t room = blocks() * block_;
  sites_.assign(6 * room, 0.0);
  const std::size_t G = steps_.size();
  factors_.resize(blocks() * 2 * G * block_);
#pragma omp parallel for schedule(static)
  for (std::int64_t bb = 0; bb < static_cast<std::int64_t>(blocks()); ++bb) {
    const std::size_t first = static_cast<std::size_t>(bb) * block_, count = std::min(block_, n_ - first);
    for (std::size_t k = 0; k < count; ++k) {
      const double* p = x + 3 * (first + k);
      for (std::size_t c = 0; c < 3; ++c) {
        sites_[c * room + first + k] = p[c];
        const double* a = cell_.data() + 3 * c;
        sites_[(3 + c) * room + first + k] = 2.0 * (p[0] * a[0] + p[1] * a[1] + p[2] * a[2]);
      }
    }
    if (G == 0) continue;
    // exp(i h b.x) for the steps h = 0 .. of each of the three reciprocal vectors b, and the products of three of them
    const auto levels = static_cast<std::size_t>(largest_step_) + 1;
    std::vector<double> wave(3 * levels * 2 * block_, 0.0);
    const auto at = [&](std::size_t c, std::size_t h, std::size_t part) {
      return wave.data() + ((c * levels + h) * 2 + part) * block_;
    };
    for (std::size_t c = 0; c < 3; ++c) {
      const double* b = back_.data() + 3 * c;
      for (std::size_t k = 0; k < count; ++k) {
        const double* p = x + 3 * (first + k);
        const double phase = p[0] * b[0] + p[1] * b[1] + p[2] * b[2];
        at(c, 0, 0)[k] = 1.0;
        at(c, 1, 0)[k] = std::cos(phase);
        at(c, 1, 1)[k] = std::sin(phase);
      }
      for (std::size_t h = 2; h < levels; ++h) {
        const std::size_t half = h / 2, rest = h - half;
        const double *ac = at(c, half, 0), *as = at(c, half, 1), *bc = at(c, rest, 0), *bs = at(c, rest, 1);
        double *cosine = at(c, h, 0), *sine = at(c, h, 1);
        for (std::size_t k = 0; k < block_; ++k) {
          cosine[k] = ac[k] * bc[k] - as[k] * bs[k];
          sine[k] = ac[k] * bs[k] + as[k] * bc[k];
        }
      }
    }
    double* out = factors_.data() + static_cast<std::size_t>(bb) * 2 * G * block_;
    for (std::size_t g = 0; g < G; ++g) {
      const std::array<int, 3>& step = steps_[g];
      const double *wc[3], *ws[3];
      double sign[3];
      for (std::size_t c = 0; c < 3; ++c) {
        wc[c] = at(c, static_cast<std::size_t>(std::abs(step[c])), 0);
        ws[c] = at(c, static_cast<std::size_t>(std::abs(step[c])), 1);
        sign[c] = step[c] < 0 ? -1.0 : 1.0;
      }
      double *cosine = out + 2 * g * block_, *sine = cosine + block_;
      for (std::size_t k = 0; k < block_; ++k) {
        const double s0 = sign[0] * ws[0][k], s1 = sign[1] * ws[1][k], s2 = sign[2] * ws[2][k];
        const double c01 = wc[0][k] * wc[1][k] - s0 * s1, s01 = wc[0][k] * s1 + s0 * wc[1][k];
        cosine[k] = c01 * wc[2][k] - s01 * s2;
        sine[k] = c01 * s2 + s01 * wc[2][k];
      }
    }
  }
}

// The sums over the translations for the pairs held in the tile.
template <bool Deriv, bool Periodic>
void HostChargeSums::flush(Tile& tile) const {
  const ErrorFunctionTables& t = ErrorFunctionTables::get();
  const double *near = t.near[Deriv ? 1 : 0][0], *far = t.far[Deriv ? 1 : 0][0];
  const std::size_t T = trans_.size() / 4;
  const double a2 = alpha_ * alpha_;
  const V alpha2 = Lanes::splat(a2), scale_a = Lanes::splat(Deriv ? 2.0 * alpha_ * a2 : alpha_);
  const V end = Lanes::splat(kEnd), none = Lanes::splat(0.0), split = Lanes::splat(kSplit);
  for (std::size_t e = tile.held; e % W != 0; ++e) {  // pairs beyond every reach
    tile.x[e] = tile.x[e - 1];
    tile.y[e] = tile.y[e - 1];
    tile.z[e] = tile.z[e - 1];
    tile.gamma[e] = tile.gamma[e - 1];
  }
  for (std::size_t e = 0; e < tile.held; e += W) {
    const std::size_t lanes = std::min(W, tile.held - e);
    const V x = Lanes::load(&tile.x[e]), y = Lanes::load(&tile.y[e]), z = Lanes::load(&tile.z[e]);
    const V gamma = Lanes::load(&tile.gamma[e]), gamma2 = gamma * gamma;
    const V scale_g = Deriv ? (gamma + gamma) * gamma2 : gamma;
    V limit2 = Lanes::splat(DBL_MAX);
    double farthest = DBL_MAX;
    if constexpr (Periodic) {
      // erf(x) is one from x^2 = kEnd on, so a term ends where both are
      const V reach = Lanes::min(Lanes::sqrt(end * Lanes::inverse(Lanes::min(alpha2, gamma2))), Lanes::splat(limit_));
      limit2 = reach * reach;
      double ends[W];
      Lanes::store(ends, reach + Lanes::sqrt(Lanes::fma(x, x, Lanes::fma(y, y, z * z))));
      farthest = *std::max_element(ends, ends + lanes);
    }
    V weight = none;
    if constexpr (Deriv) {
      double lane[W] = {};
      for (std::size_t l = 0; l < lanes; ++l) lane[l] = tile.weight[static_cast<std::size_t>(tile.slot[e + l])];
      weight = Lanes::load(lane);
    }
    V sum = none, sx = none, sy = none, sz = none;
    for (std::size_t k = 0; k < T; ++k) {
      const double* tr = trans_.data() + 4 * k;
      if (tr[3] > farthest) break;
      const V tx = Lanes::splat(tr[0]), ty = Lanes::splat(tr[1]), tz = Lanes::splat(tr[2]);
      const V dx = x + tx, dy = y + ty, dz = z + tz;
      const V r2 = Lanes::fma(dx, dx, Lanes::fma(dy, dy, dz * dz));
      M in = Lanes::both(Lanes::at_most(r2, limit2), Lanes::at_most(Lanes::splat(kClose2), r2));
      if (!Lanes::any(in)) continue;
      const V ga = alpha2 * r2, gg = gamma2 * r2;
      V term;
      if (Periodic && !Lanes::any(Lanes::both(in, Lanes::less(ga, split))) &&
          !Lanes::any(Lanes::both(in, Lanes::less(gg, end)))) {
        term = scale_a * Lanes::far_polynomial<kFar>(ga - Lanes::splat(kShift), far);
      } else {
        const V back = Lanes::inverse_sqrt(r2);
        const V full = Deriv ? negative(back * back * back) : back;
        term = screened(gg, scale_g, full, in, near, far);
        if constexpr (Periodic) term = term - screened(ga, scale_a, full, in, near, far);
      }
      term = Lanes::where(in, term);
      if constexpr (Deriv) {
        term = term * weight;
        sx = Lanes::fma(term, tx, sx);
        sy = Lanes::fma(term, ty, sy);
        sz = Lanes::fma(term, tz, sz);
        tile.phi[k] += term;
      }
      sum = sum + term;
    }
    if constexpr (!Deriv) {
      double lane[W];
      Lanes::store(lane, sum);
      for (std::size_t l = 0; l < lanes; ++l) tile.out[static_cast<std::size_t>(tile.slot[e + l])] += lane[l];
    } else {
      // sum_T f (v + T) and sum_T f (v + T)(v + T), the latter without T T
      const V gx = Lanes::fma(sum, x, sx), gy = Lanes::fma(sum, y, sy), gz = Lanes::fma(sum, z, sz);
      const V part[6] = {Lanes::fma(x, gx, sx * x), Lanes::fma(y, gy, sy * y), Lanes::fma(z, gz, sz * z),
                         Lanes::fma(y, gz, sy * z), Lanes::fma(x, gz, sx * z), Lanes::fma(x, gy, sx * y)};
      for (int c = 0; c < 6; ++c) tile.tensor[c] += lane_sum(part[c]);
      double ox[W], oy[W], oz[W];
      Lanes::store(ox, gx);
      Lanes::store(oy, gy);
      Lanes::store(oz, gz);
      const std::size_t B = tile.block;
      for (std::size_t l = 0; l < lanes; ++l) {
        const auto place = static_cast<std::size_t>(tile.slot[e + l]);
        double *row = tile.rows.data() + 3 * (place / B), *column = tile.columns.data() + 3 * (place % B);
        row[0] -= ox[l];
        row[1] -= oy[l];
        row[2] -= oz[l];
        column[0] += ox[l];
        column[1] += oy[l];
        column[2] += oz[l];
      }
    }
  }
  tile.held = 0;
}

// The pairs of a tile, each at its nearest image, or at all of them where several are about as near.
template <bool Deriv>
void HostChargeSums::real(std::size_t row_block, std::size_t column_block, const double* q, const double* nu,
                          Tile& tile) const {
  const std::size_t room = blocks() * block_, B = block_;
  const std::size_t i0 = row_block * B, i1 = std::min(n_, i0 + B), j0 = column_block * B, j1 = std::min(n_, j0 + B);
  const double *xs = sites_.data(), *ys = xs + room, *zs = ys + room;
  const double *as = zs + room, *bs = as + room, *cs = bs + room;
  for (std::size_t s = 0; s < n_species_; ++s) {
    double* row = tile.charge.data() + s * (B + W);
    for (std::size_t j = j0; j < j1; ++j) row[j - j0] = gamma_[s * n_species_ + static_cast<std::size_t>(species_[j])];
  }
  const std::size_t translations = periodic_ ? nearest_.size() / 4 : 1;
  for (std::size_t i = i0; i < i1; ++i) {
    const double* gamma = tile.charge.data() + static_cast<std::size_t>(species_[i]) * (B + W);
    const std::size_t last = std::min(j1, i);
    for (std::size_t j = j0; j < last; j += W) {
      const unsigned inside = last - j >= W ? (1u << W) - 1u : (1u << (last - j)) - 1u;
      const std::size_t slot = (i - i0) * B + (j - j0);
      double vx[W], vy[W], vz[W];
      Lanes::store(vx, Lanes::load(xs + j) - Lanes::splat(xs[i]));
      Lanes::store(vy, Lanes::load(ys + j) - Lanes::splat(ys[i]));
      Lanes::store(vz, Lanes::load(zs + j) - Lanes::splat(zs[i]));
      const auto hold = [&](unsigned lanes, const double* t) {
        for (; lanes != 0; lanes &= lanes - 1) {
          const auto l = static_cast<std::size_t>(__builtin_ctz(lanes));
          const std::size_t e = tile.held++;
          tile.x[e] = vx[l] + t[0];
          tile.y[e] = vy[l] + t[1];
          tile.z[e] = vz[l] + t[2];
          tile.gamma[e] = gamma[j - j0 + l];
          tile.slot[e] = static_cast<std::int32_t>(slot + l);
        }
      };
      V share = Lanes::splat(1.0);
      if (!periodic_) {
        const double origin[3] = {0.0, 0.0, 0.0};
        hold(inside, origin);
      } else {
        // |x_i - x_j - t|^2 without |x_i - x_j|^2, for the 27 sums t of the cell vectors
        const V da = Lanes::splat(as[i]) - Lanes::load(as + j), db = Lanes::splat(bs[i]) - Lanes::load(bs + j);
        const V dc = Lanes::splat(cs[i]) - Lanes::load(cs + j);
        V distance[27], least = Lanes::splat(DBL_MAX);
        std::size_t k = 0;
        for (V p : {negative(da), Lanes::splat(0.0), da}) {
          for (V r : {p - db, p, p + db}) {
            for (V s : {r - dc, r, r + dc}) {
              distance[k] = Lanes::splat(nearest_[4 * k + 3]) - s;
              least = Lanes::min(least, distance[k]);
              ++k;
            }
          }
        }
        if (tie_ >= 0.0) {
          const V bound = least + Lanes::splat(tie_);
          V count = Lanes::splat(0.0);
          for (k = 0; k < translations; ++k) {
            const M near = Lanes::at_most(distance[k], bound);
            const unsigned lanes = Lanes::bits(near) & inside;
            if (lanes == 0) continue;
            count = count + Lanes::where(near, Lanes::splat(1.0));
            hold(lanes, nearest_.data() + 4 * k);
          }
          share = Lanes::splat(1.0) / count;
        } else {
          unsigned left = inside;
          for (k = 0; k < translations && left != 0; ++k) {
            const unsigned lanes = Lanes::bits(Lanes::at_most(distance[k], least)) & left;
            left &= ~lanes;
            if (lanes != 0) hold(lanes, nearest_.data() + 4 * k);
          }
        }
      }
      if constexpr (Deriv) {
        double lane[W];
        Lanes::store(lane, share);
        for (std::size_t l = 0; l < W && j + l < last; ++l) {
          tile.weight[slot + l] = -lane[l] * (nu[i] * q[j + l] + nu[j + l] * q[i]);
        }
      } else {
        double lane[W];
        Lanes::store(lane, share);
        for (std::size_t l = 0; l < W && j + l < last; ++l) tile.weight[slot + l] = lane[l];
      }
      if (tile.held >= Tile::kHold) periodic_ ? flush<Deriv, true>(tile) : flush<Deriv, false>(tile);
    }
  }
  periodic_ ? flush<Deriv, true>(tile) : flush<Deriv, false>(tile);
}

// The reciprocal sums of the pairs of a tile: a product of two matrices, [row][2 G] and [2 G][column].
void HostChargeSums::reciprocal(std::size_t row_block, std::size_t column_block, double* out) const {
  const std::size_t G = steps_.size(), B = block_;
  const std::size_t rows = std::min(B, n_ - row_block * B), columns = std::min(B, n_ - column_block * B);
  const double* left = factors_.data() + row_block * 2 * G * B;
  const double* right = factors_.data() + column_block * 2 * G * B;
  constexpr std::size_t R = 4, C = 2;
  for (std::size_t i = 0; i < rows; i += R) {  // both blocks have room for whole vectors and groups of rows
    for (std::size_t j = 0; j < columns; j += C * W) {
      V sum[R][C];
      for (auto& row : sum) row[0] = row[1] = Lanes::splat(0.0);
      for (std::size_t g = 0; g < G; ++g) {
        const double weight = recip_[10 * g + 3];
        for (std::size_t part = 0; part < 2; ++part) {
          const double *a = left + (2 * g + part) * B + i, *b = right + (2 * g + part) * B + j;
          const V w = Lanes::splat(weight), b0 = w * Lanes::load(b), b1 = w * Lanes::load(b + W);
          for (std::size_t r = 0; r < R; ++r) {
            const V factor = Lanes::splat(a[r]);
            sum[r][0] = Lanes::fma(factor, b0, sum[r][0]);
            sum[r][1] = Lanes::fma(factor, b1, sum[r][1]);
          }
        }
      }
      for (std::size_t r = 0; r < R; ++r) {
        double* to = out + (i + r) * B + j;
        Lanes::store(to, Lanes::load(to) + sum[r][0]);
        Lanes::store(to + W, Lanes::load(to + W) + sum[r][1]);
      }
    }
  }
}

void HostChargeSums::matrix(const Row& row) const {
  const std::size_t nb = blocks(), B = block_;
#pragma omp parallel
  {
    Tile tile(B, n_species_, 0);
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t k = 0; k < static_cast<std::int64_t>(nb * (nb + 1) / 2); ++k) {
      std::size_t I = 0;
      while ((I + 1) * (I + 2) / 2 <= static_cast<std::size_t>(k)) ++I;
      const std::size_t J = static_cast<std::size_t>(k) - I * (I + 1) / 2;
      std::fill(tile.out.begin(), tile.out.end(), 0.0);
      real<false>(I, J, nullptr, nullptr, tile);
      const std::size_t i1 = std::min(n_, (I + 1) * B);
      if (periodic_) {
        for (std::size_t i = I * B; i < i1; ++i) {
          const std::size_t at = (i - I * B) * B, count = std::min(std::min(n_, (J + 1) * B), i) - std::min(J * B, i);
          for (std::size_t j = 0; j < count; ++j) tile.out[at + j] *= tile.weight[at + j];
        }
        reciprocal(I, J, tile.out.data());
      }
      for (std::size_t i = I * B; i < i1; ++i) {
        const std::size_t last = std::min(std::min(n_, (J + 1) * B), i);
        if (last > J * B) row(i, J * B, tile.out.data() + (i - I * B) * B, last - J * B);
      }
    }
  }
}

void HostChargeSums::reverse(const double* q, const double* nu, double* gradient, double virial[6]) {
  const std::size_t nb = blocks(), B = block_, T = trans_.size() / 4;
  // For each tile the gradients of its rows and its columns, and its virial.
  const std::size_t size = 6 * B + 8, count = nb * (nb + 1) / 2;
  tiles_.resize(count * size);
#pragma omp parallel
  {
    Tile tile(B, n_species_, T);
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t k = 0; k < static_cast<std::int64_t>(count); ++k) {
      std::size_t I = 0;
      while ((I + 1) * (I + 2) / 2 <= static_cast<std::size_t>(k)) ++I;
      const std::size_t J = static_cast<std::size_t>(k) - I * (I + 1) / 2;
      std::fill(tile.rows.begin(), tile.rows.end(), 0.0);
      std::fill(tile.columns.begin(), tile.columns.end(), 0.0);
      std::fill(tile.phi.begin(), tile.phi.end(), Lanes::splat(0.0));
      std::fill(tile.tensor, tile.tensor + 6, 0.0);
      real<true>(I, J, q, nu, tile);
      for (std::size_t t = 0; t < T; ++t) {
        const double f = lane_sum(tile.phi[t]);
        const double* tr = trans_.data() + 4 * t;
        tile.tensor[0] += f * tr[0] * tr[0];
        tile.tensor[1] += f * tr[1] * tr[1];
        tile.tensor[2] += f * tr[2] * tr[2];
        tile.tensor[3] += f * tr[1] * tr[2];
        tile.tensor[4] += f * tr[0] * tr[2];
        tile.tensor[5] += f * tr[0] * tr[1];
      }
      double* out = tiles_.data() + static_cast<std::size_t>(k) * size;
      std::copy(tile.rows.begin(), tile.rows.end(), out);
      std::copy(tile.columns.begin(), tile.columns.end(), out + 3 * B);
      std::copy(tile.tensor, tile.tensor + 6, out + 6 * B);
    }
#pragma omp for schedule(static)
    for (std::int64_t bb = 0; bb < static_cast<std::int64_t>(nb); ++bb) {
      const auto b = static_cast<std::size_t>(bb);
      double sum[3 * 64] = {};
      const auto add = [&](const double* part) {
        for (std::size_t k = 0; k < 3 * B; ++k) sum[k] += part[k];
      };
      for (std::size_t J = 0; J <= b; ++J) add(tiles_.data() + (b * (b + 1) / 2 + J) * size);
      for (std::size_t I = b; I < nb; ++I) add(tiles_.data() + (I * (I + 1) / 2 + b) * size + 3 * B);
      for (std::size_t k = 0; k < 3 * std::min(B, n_ - b * B); ++k) gradient[3 * b * B + k] += sum[k];
    }
  }
  for (std::size_t k = 0; k < count; ++k) {
    for (std::size_t c = 0; c < 6; ++c) virial[c] += tiles_[k * size + 6 * B + c];
  }
  if (periodic_) reciprocal_reverse(q, nu, gradient, virial);
}

// The reciprocal part of reverse(). With S_q = sum_a q_a exp(i G x_a), the sum over all pairs of
// (nu_a q_b + nu_b q_a) cos(G (x_b - x_a)) is the real part of S_nu conj(S_q) less the terms of each atom with itself.
void HostChargeSums::reciprocal_reverse(const double* q, const double* nu, double* gradient, double virial[6]) const {
  const std::size_t G = steps_.size(), B = block_, nb = blocks();
  std::vector<double> part(nb * 4 * G, 0.0), total(4 * G, 0.0);  // [4][G] cos and sin sums with q, then with nu
  double own = 0.0;
  for (std::size_t a = 0; a < n_; ++a) own += nu[a] * q[a];
#pragma omp parallel
  {
#pragma omp for schedule(static)
    for (std::int64_t bb = 0; bb < static_cast<std::int64_t>(nb); ++bb) {
      const auto b = static_cast<std::size_t>(bb);
      const std::size_t count = std::min(B, n_ - b * B);
      const double* f = factors_.data() + b * 2 * G * B;
      double* out = part.data() + b * 4 * G;
      for (std::size_t g = 0; g < G; ++g) {
        const double *c = f + 2 * g * B, *s = c + B;
        double sums[4] = {0.0, 0.0, 0.0, 0.0};
        for (std::size_t k = 0; k < count; ++k) {
          sums[0] += q[b * B + k] * c[k];
          sums[1] += q[b * B + k] * s[k];
          sums[2] += nu[b * B + k] * c[k];
          sums[3] += nu[b * B + k] * s[k];
        }
        for (std::size_t p = 0; p < 4; ++p) out[p * G + g] = sums[p];
      }
    }
#pragma omp single
    for (std::size_t b = 0; b < nb; ++b) {
      for (std::size_t k = 0; k < 4 * G; ++k) total[k] += part[b * 4 * G + k];
    }
#pragma omp for schedule(static)
    for (std::int64_t bb = 0; bb < static_cast<std::int64_t>(nb); ++bb) {
      const auto b = static_cast<std::size_t>(bb);
      const std::size_t count = std::min(B, n_ - b * B);
      const double* f = factors_.data() + b * 2 * G * B;
      double sum[3][64] = {};
      for (std::size_t g = 0; g < G; ++g) {
        const double *c = f + 2 * g * B, *s = c + B, *r = recip_.data() + 10 * g;
        const double cq = total[g], sq = total[G + g], cn = total[2 * G + g], sn = total[3 * G + g];
        for (std::size_t k = 0; k < count; ++k) {
          const double slope = nu[b * B + k] * (c[k] * sq - s[k] * cq) + q[b * B + k] * (c[k] * sn - s[k] * cn);
          const double term = -r[3] * slope;
          sum[0][k] += term * r[0];
          sum[1][k] += term * r[1];
          sum[2][k] += term * r[2];
        }
      }
      for (std::size_t k = 0; k < count; ++k) {
        for (std::size_t c = 0; c < 3; ++c) gradient[3 * (b * B + k) + c] += sum[c][k];
      }
    }
  }
  for (std::size_t g = 0; g < G; ++g) {
    const double pairs = total[g] * total[2 * G + g] + total[G + g] * total[3 * G + g] - own;
    for (std::size_t c = 0; c < 6; ++c) virial[c] -= pairs * recip_[10 * g + 4 + c];
  }
}

}  // namespace vanderfast
