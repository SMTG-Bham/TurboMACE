// The lattice translations of the pair-by-image sums (host/host_image_sums.cpp, batch.cu).
//
// The sums run over unordered atom pairs i <= j and, for each, over the translations T that bring j within a cutoff of
// i. The displacement b = x_j - x_i is folded into the cell (each periodic fractional coordinate within 1/2), and the
// folded cell is divided into bins of a few angstrom. With m the centre of the bin of b, |b + T| <= c needs
// |m + T| <= c + |b - m|, so each bin has its own list of translations, ordered by |m + T|, of which a pair takes a
// prefix. The lists replace the neighbour lists of these terms: they depend on the cell alone.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "lattice.hpp"

namespace vanderfast {

class ImageTable {
 public:
  static constexpr std::size_t kPad = 8;               // lists start at multiples of this, for whole vectors, ...
  static constexpr double kFar = 1.0e10;               // ... and end with coordinates far outside every cutoff
  static constexpr std::size_t kMaxImages = 1u << 16;  // different translations; a thinner cell needs neighbour lists
  static constexpr int kLevels = 16;                   // steps of the distance from the centre of a bin
  static constexpr int kMaxBins = 512;

  // Bring the table to ``lattice`` for two cutoffs: the integer translations are kept while the cell deforms by less
  // than the margin they were collected with, and version() counts the collections. False: more than kMaxImages would be
  // needed. Fewer bins (``max_bins``, the same in every call) mean shorter lists in all, but more images for a pair.
  bool update(const Lattice& lattice, double inner, double outer, int max_bins = kMaxBins);
  // Fill x, y and z for the cell of the last update.
  void place();

  // Whether the mean number of images of a pair within the outer cutoff is large enough for sums over them.
  bool worthwhile() const noexcept { return images_ >= 4.0; }
  double mean_images() const noexcept { return images_; }
  std::size_t size() const noexcept { return shift_.size() / 3; }

  // Fractional coordinates are x inverse() and count only along the periodic directions.
  const std::array<double, 9>& basis() const noexcept { return basis_; }
  const std::array<double, 9>& inverse() const noexcept { return inverse_; }
  // Bins along each cell vector. Bin (a, b, c) is number (a bins[1] + b) bins[2] + c.
  const std::array<int, 3>& bins() const noexcept { return bins_; }
  // A pair at the distance d from the centre of its bin has the level min(floor(d levels_per_length()) + 1, kLevels).
  double levels_per_length() const noexcept { return kLevels / half_; }

  struct Bin {
    std::size_t first;                        // of its translations in x, y and z
    std::array<int, kLevels + 1> inner, outer;  // how many of them a pair needs for each cutoff, by its level
  };
  const Bin& bin(std::size_t k) const noexcept { return bin_[k]; }
  std::size_t bin_count() const noexcept { return bin_.size(); }

  // The lists of all bins, one after the other: entry k is the translation 3 entries()[k] .. of shifts(), -1 for padding.
  const std::vector<std::int32_t>& entries() const noexcept { return entry_; }
  const std::vector<int>& shifts() const noexcept { return shift_; }
  long long version() const noexcept { return version_; }

  // Cartesian translations (bohr), bin by bin.
  std::vector<double> x, y, z;

 private:
  void collect(const Lattice& lattice, const std::vector<double>& places, int max_bins);

  std::vector<int> shift_;             // [3 n] the different translations
  std::vector<Bin> bin_;
  std::vector<std::int32_t> entry_;    // the translation of each entry of x, y and z; -1 for the spare ones
  std::array<int, 3> bins_{1, 1, 1};
  std::array<double, 9> basis_{}, inverse_{}, reference_basis_{};  // inverse_: zero columns for open directions
  std::array<bool, 3> pbc_{};
  double inner_ = -1.0, outer_ = -1.0;  // cutoffs of the table; negative: none yet
  double half_ = 1.0;                   // no point of a bin is further from its centre
  double images_ = 0.0;
  long long version_ = 0;
  bool placed_ = false;  // x, y and z belong to basis_
};

}  // namespace vanderfast
