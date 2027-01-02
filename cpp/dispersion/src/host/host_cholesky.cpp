#include "host_cholesky.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "host_lanes.hpp"

namespace vanderfast {

namespace {

using V = Lanes::V;
constexpr std::size_t W = Lanes::W, kTile = 2 * W;  // columns of a tile
constexpr std::size_t B = PackedCholesky::kBlock;
constexpr std::size_t kRows = W == 8 ? 8 : 4;  // that the product takes at once
static_assert(B % kTile == 0 && kTile % kRows == 0);

// The rows of a block of at most B rows that end at its own columns: D = L' L, in place, from the last row.
bool factor_block(double* d, std::size_t stride, std::size_t rows, double* inverse) {
  for (std::size_t k = rows; k-- > 0;) {
    double* top = d + k * stride;
    if (!(top[k] > 0.0) || !std::isfinite(top[k])) return false;
    inverse[k] = 1.0 / std::sqrt(top[k]);
    for (std::size_t c = 0; c <= k; ++c) top[c] *= inverse[k];
    for (std::size_t r = 0; r < k; ++r) {
      const double factor = top[r];
      double* row = d + r * stride;
      for (std::size_t c = 0; c <= r; ++c) row[c] -= factor * top[c];
    }
  }
  return true;
}

// The columns of a tile left of a block: L_b = D'^-1 A_b, also into ``panel`` [rows][kTile].
void solve_tile(const double* d, std::size_t stride, std::size_t rows, const double* inverse, double* a, double* panel) {
  for (std::size_t k = 0; k < rows; ++k) std::copy_n(a + k * stride, kTile, panel + k * kTile);
  for (std::size_t k = rows; k-- > 0;) {
    double* top = panel + k * kTile;
    const V scale = Lanes::splat(inverse[k]);
    const V left = Lanes::load(top) * scale, right = Lanes::load(top + W) * scale;
    Lanes::store(top, left);
    Lanes::store(top + W, right);
    for (std::size_t r = 0; r < k; ++r) {
      const V factor = Lanes::splat(-d[k * stride + r]);
      double* row = panel + r * kTile;
      Lanes::store(row, Lanes::fma(factor, left, Lanes::load(row)));
      Lanes::store(row + W, Lanes::fma(factor, right, Lanes::load(row + W)));
    }
  }
  for (std::size_t k = 0; k < rows; ++k) std::copy_n(panel + k * kTile, kTile, a + k * stride);
}

// A -= L_b' L_b for kRows rows, which ``of_rows`` [rows][kTile] holds from its column ``first``, and a tile of columns.
void subtract_product(const double* of_rows, std::size_t first, const double* of_columns, std::size_t rows, double* a,
                      std::size_t stride) {
  V sum[kRows][2];
  for (auto& s : sum) s[0] = s[1] = Lanes::splat(0.0);
  for (std::size_t k = 0; k < rows; ++k) {
    const V left = Lanes::load(of_columns + k * kTile), right = Lanes::load(of_columns + k * kTile + W);
    for (std::size_t r = 0; r < kRows; ++r) {
      const V factor = Lanes::splat(of_rows[k * kTile + first + r]);
      sum[r][0] = Lanes::fma(factor, left, sum[r][0]);
      sum[r][1] = Lanes::fma(factor, right, sum[r][1]);
    }
  }
  for (std::size_t r = 0; r < kRows; ++r) {
    double* row = a + r * stride;
    Lanes::store(row, Lanes::load(row) - sum[r][0]);
    Lanes::store(row + W, Lanes::load(row + W) - sum[r][1]);
  }
}

}  // namespace

std::size_t PackedCholesky::bytes(std::size_t n) {
  const std::size_t blocks = n / B + (n % B != 0);
  if (blocks > (std::size_t{1} << 24)) return SIZE_MAX;
  return B * B * (blocks * (blocks + 1) / 2 + blocks) * sizeof(double);
}

void PackedCholesky::resize(std::size_t n) {
  if (n == n_ && memory_) return;
  n_ = n;
  const std::size_t blocks = (n + B - 1) / B, entries = B * B * (blocks * (blocks + 1) / 2);
  memory_.reset();
  memory_.reset(new double[entries + B * B * blocks + 8]);
  const auto at = reinterpret_cast<std::uintptr_t>(memory_.get());
  values_ = memory_.get() + (64 - at % 64) % 64 / sizeof(double);
  panel_ = values_ + entries;
  inverse_.resize(n);
}

bool PackedCholesky::factor_and_solve(double* x) {
  bool definite = true;
  const auto blocks = static_cast<std::int64_t>((n_ + B - 1) / B);
  for (std::size_t i = 0; i < n_; ++i) std::fill(row(i) + i + 1, row(i) + (i / B + 1) * B, 0.0);  // only to be defined
#pragma omp parallel if (n_ > 320)
  for (std::int64_t b = blocks; b-- > 0;) {
    const std::size_t begin = static_cast<std::size_t>(b) * B, rows = std::min(B, n_ - begin), stride = begin + B;
    double* block = row(begin);
#pragma omp single
    definite = factor_block(block + begin, stride, rows, inverse_.data() + begin);
    if (!definite || b == 0) break;
#pragma omp for schedule(static)
    for (std::int64_t t = 0; t < static_cast<std::int64_t>(begin / kTile); ++t) {
      const std::size_t column = static_cast<std::size_t>(t) * kTile;
      solve_tile(block + begin, stride, rows, inverse_.data() + begin, block + column, panel_ + column * B);
    }
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t t = static_cast<std::int64_t>(begin / kTile) - 1; t >= 0; --t) {
      const std::size_t first = static_cast<std::size_t>(t) * kTile;
      const double* of_rows = panel_ + first * B;
      for (std::size_t r = 0; r < kTile; r += kRows) {
        double* a = row(first + r);
        for (std::size_t column = 0; column <= first; column += kTile) {
          subtract_product(of_rows, r, panel_ + column * B, rows, a + column, (first / B + 1) * B);
        }
      }
    }
  }
  if (!definite) return false;
  ones_.assign(n_, 1.0);
  sweep<2>({x, ones_.data()});
  total_ = 0.0;
  for (double value : ones_) {
    // A can be nearly singular even though the bordered system is well conditioned.
    // A response above 2^10 already costs over 2e-13 per ulp for a unit potential.
    // Check each entry: errors of opposite sign can leave the total charge exact.
    if (!(std::abs(value) <= 1024.0)) return false;
    total_ += value;
  }
  if (!(total_ > 0.0)) return false;
  project(x);
  return true;
}

// L' L x = b for K right sides in place. Parallel work is split into fixed parts of whole vectors.
template <std::size_t K>
void PackedCholesky::sweep(const std::array<double*, K>& x) const {
  constexpr std::size_t kColumns = 128, kGroup = 4;  // of a part, and rows at once
  const auto blocks = static_cast<std::int64_t>((n_ + B - 1) / B);
#pragma omp parallel if (n_ > 768)
  {
    for (std::int64_t b = blocks; b-- > 0;) {  // L' y = b
      const std::size_t begin = static_cast<std::size_t>(b) * B, rows = std::min(B, n_ - begin);
      const double* block = row(begin);
      const std::size_t stride = begin + B;
#pragma omp single
      for (std::size_t r = rows; r-- > 0;) {
        const double* of_row = block + r * stride + begin;
        for (double* of : x) {
          const double value = of[begin + r] *= inverse_[begin + r];
          for (std::size_t c = 0; c < r; ++c) of[begin + c] -= value * of_row[c];
        }
      }
#pragma omp for schedule(static)
      for (std::int64_t part = 0; part < static_cast<std::int64_t>((begin + kColumns - 1) / kColumns); ++part) {
        const std::size_t first = static_cast<std::size_t>(part) * kColumns, last = std::min(first + kColumns, begin);
        for (std::size_t r = 0; r + kGroup <= rows; r += kGroup) {
          const double* of_rows = block + r * stride;
          for (double* of : x) {
            V factor[kGroup];
            for (std::size_t k = 0; k < kGroup; ++k) factor[k] = Lanes::splat(-of[begin + r + k]);
            for (std::size_t c = first; c < last; c += W) {
              V value = Lanes::load(of + c);
              for (std::size_t k = 0; k < kGroup; ++k) {
                value = Lanes::fma(factor[k], Lanes::load(of_rows + k * stride + c), value);
              }
              Lanes::store(of + c, value);
            }
          }
        }
        for (std::size_t r = rows / kGroup * kGroup; r < rows; ++r) {
          for (double* of : x) {
            const V factor = Lanes::splat(-of[begin + r]);
            for (std::size_t c = first; c < last; c += W) {
              Lanes::store(of + c, Lanes::fma(factor, Lanes::load(block + r * stride + c), Lanes::load(of + c)));
            }
          }
        }
      }
    }
    for (std::int64_t b = 0; b < blocks; ++b) {  // L x = y
      const std::size_t begin = static_cast<std::size_t>(b) * B, rows = std::min(B, n_ - begin);
      const double* block = row(begin);
      const std::size_t stride = begin + B;
#pragma omp for schedule(static)
      for (std::int64_t group = 0; group < static_cast<std::int64_t>((rows + kGroup - 1) / kGroup); ++group) {
        const std::size_t first = static_cast<std::size_t>(group) * kGroup, count = std::min(kGroup, rows - first);
        V sum[K][kGroup][2];
        for (auto& side : sum) {
          for (auto& of_row : side) of_row[0] = of_row[1] = Lanes::splat(0.0);
        }
        const auto add = [&](std::size_t many) {
          for (std::size_t c = 0; c < begin; c += 2 * W) {
            for (std::size_t k = 0; k < many; ++k) {
              const double* at = block + (first + k) * stride + c;
              const V left = Lanes::load(at), right = Lanes::load(at + W);
              for (std::size_t s = 0; s < K; ++s) {
                sum[s][k][0] = Lanes::fma(left, Lanes::load(x[s] + c), sum[s][k][0]);
                sum[s][k][1] = Lanes::fma(right, Lanes::load(x[s] + c + W), sum[s][k][1]);
              }
            }
          }
        };
        if (count == kGroup) add(kGroup);
        else add(count);
        for (std::size_t s = 0; s < K; ++s) {
          for (std::size_t k = 0; k < count; ++k) x[s][begin + first + k] -= lane_sum(sum[s][k][0] + sum[s][k][1]);
        }
      }
#pragma omp single
      for (std::size_t r = 0; r < rows; ++r) {
        const double* of_row = block + r * stride + begin;
        for (double* of : x) {
          double rest = of[begin + r];
          for (std::size_t c = 0; c < r; ++c) rest -= of_row[c] * of[begin + c];
          of[begin + r] = rest * inverse_[begin + r];
        }
      }
    }
  }
}

void PackedCholesky::solve(double* x) const {
  sweep<1>({x});
  project(x);
}

void PackedCholesky::project(double* x) const {
  const double charge = x[n_];
  double sum = 0.0;
  for (std::size_t i = 0; i < n_; ++i) sum += x[i];
  const double shift = (sum - charge) / total_;
  for (std::size_t i = 0; i < n_; ++i) x[i] -= shift * ones_[i];
  x[n_] = shift;
}

}  // namespace vanderfast
