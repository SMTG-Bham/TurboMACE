// The sums over periodic images of the D3 pair term and the coordination numbers, per unordered atom pair, without
// neighbour lists.
//
// The C6 coefficient of a pair i <= j and its CN derivatives do not depend on the image, so with d = x_j + T - x_i
// the geometry enters the energy, forces and virial only through
//   S = sum_T cf(r)              F = sum_T f(r)
//   V = sum_T cf'(r) / r d       G = sum_T f'(r) / r d
//   P = sum_T cf'(r) / r d d^T   Q = sum_T f'(r) / r d d^T
// with cf the counting function (r up to the CN cutoff) and f the rational damping s6 / (r^6 + r0^6) + s8 kappa /
// (r^8 + r0^8) (r up to the pair cutoff). One pass over the images gives all of them; the coordination numbers, the
// C6 coefficients and dE/dCN follow from sums over atoms j. Compared with loops over directed neighbour rows, each
// pair of sites is visited once instead of twice, in one pass instead of three (coordination numbers, pair term,
// their derivative), the translations are read in order from one table (ImageTable), and nothing is rebuilt.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../core/image_table.hpp"
#include "../core/pair_constants.hpp"

namespace vanderfast {

struct ImageSumParameters {
  const PairConstants* pair;  // [S * S]
  int n_species;
  double s6, s8;
  double cn_cutoff2, disp2_cutoff2;
};

class HostImageSums {
 public:
  static constexpr std::size_t kMaxBytes = std::size_t{256} << 20;  // of the tables; larger systems use the lists

  // Whether the sums can stand in for the lists of ``n`` atoms in this cell; brings the table of images up to date.
  bool prepare(const Lattice& lattice, std::size_t n, double cutoff);

  // Form the sums at the positions ``x`` (bohr). True if two distinct sites coincide.
  bool run(const double* x, const std::vector<int>& species, const ImageSumParameters& p, bool derivatives, bool virial);

  // The sums of the pairs i <= j, for i = 0..j.
  const double* counts(std::size_t j) const noexcept { return s_.data() + first(j); }              // S
  const double* damped(std::size_t j) const noexcept { return f_.data() + first(j); }              // F
  const double* vectors(std::size_t j) const noexcept { return vectors_.data() + 6 * first(j); }   // V, G
  const double* tensors(std::size_t j) const noexcept { return tensors_.data() + 12 * first(j); }  // P, Q (xx yy zz yz xz xy)
  std::size_t images() const noexcept { return table_.size(); }

  // out[0 .. width * n) += the sum of what row(j, a) adds to a[0 .. width * n) for every j < n. The rows are taken in
  // a fixed number of parts with a sum each, so the result does not depend on the number of threads.
  template <class Row>
  void accumulate(std::size_t n, std::size_t width, double* out, Row&& row) {
    const std::size_t parts = std::min<std::size_t>(32, n), size = width * n;
    parts_.assign(parts * size, 0.0);
#pragma omp parallel
    {
#pragma omp for schedule(dynamic, 1)
      for (std::int64_t k = static_cast<std::int64_t>(parts) - 1; k >= 0; --k) {
        const auto part = static_cast<std::size_t>(k);  // about the same number of pairs in each
        const auto bound = [&](std::size_t q) {
          return static_cast<std::size_t>(static_cast<double>(n) * std::sqrt(static_cast<double>(q) / static_cast<double>(parts)));
        };
        const std::size_t end = part + 1 == parts ? n : bound(part + 1);
        for (std::size_t j = bound(part); j < end; ++j) row(j, parts_.data() + part * size);
      }
#pragma omp for schedule(static)
      for (std::int64_t kk = 0; kk < static_cast<std::int64_t>(size); ++kk) {
        const auto k = static_cast<std::size_t>(kk);
        for (std::size_t part = 0; part < parts; ++part) out[k] += parts_[part * size + k];
      }
    }
  }

 private:
  static std::size_t first(std::size_t j) noexcept { return j * (j + 1) / 2; }

  ImageTable table_;
  std::vector<double> positions_, s_, f_, vectors_, tensors_, parts_;
};

}  // namespace vanderfast
