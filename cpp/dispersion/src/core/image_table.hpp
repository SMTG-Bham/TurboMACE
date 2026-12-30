// The lattice translations of the pair-by-image sums (host/host_image_sums.cpp).
//
// The sums run over unordered atom pairs i <= j and, for each, over the translations T that can bring j within the
// cutoff of i. With the displacement b = x_j - x_i folded into the cell (each periodic fractional coordinate within
// 1/2), |b + T| <= c needs |T| <= c + |b|, so with the translations ordered by length a pair takes a prefix of one
// table. The table replaces the neighbour lists of these terms: it depends on the cell alone.
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "lattice.hpp"

namespace vanderfast {

class ImageTable {
 public:
  static constexpr std::size_t kPad = 8;                 // spare entries, far outside every cutoff, for whole vectors
  static constexpr double kFar = 1.0e10;                 // their coordinates
  static constexpr std::size_t kMaxImages = 1u << 16;    // of a table; a thinner cell needs the lists

  // Bring the table to ``lattice``: the integer translations are kept while the cell deforms by less than the margin
  // they were collected with. False: more than kMaxImages would be needed.
  bool update(const Lattice& lattice, double cutoff);

  std::size_t size() const noexcept { return shift_.size() / 3; }
  // Whether the mean number of images of a pair within ``cutoff`` is large enough for sums over them.
  bool worthwhile(double cutoff) const noexcept { return after(cutoff * per_length()) >= 4; }
  // The entries a pair at the folded distance ``b`` needs for ``cutoff`` are a prefix: after((cutoff + b) * per_length()).
  double per_length() const noexcept { return stretch_ * kSteps / radius_; }
  std::size_t after(double steps) const noexcept {
    return count_[steps < kSteps ? static_cast<std::size_t>(steps) + 1 : std::size_t{kSteps}];
  }
  // Fractional coordinates are x inverse() and count only along the periodic directions.
  const std::array<double, 9>& basis() const noexcept { return basis_; }
  const std::array<double, 9>& inverse() const noexcept { return inverse_; }

  // Cartesian translations (bohr), size() entries and kPad spare ones. Entry 0 is zero.
  std::vector<double> x, y, z;

 private:
  std::vector<int> shift_;       // [3 n], by increasing length in the cell they were collected for
  static constexpr int kSteps = 1024;
  std::vector<std::size_t> count_;  // [kSteps + 1] translations no longer than k / kSteps of radius_, there
  std::array<double, 9> basis_{}, inverse_{}, reference_basis_{};  // inverse_: zero columns for open directions
  std::array<bool, 3> pbc_{};
  double radius_ = -1.0;         // the table is complete up to this length in the reference cell
  double stretch_ = 1.0;         // |T_reference| <= stretch_ |T|
};

}  // namespace vanderfast
