#include "image_table.hpp"

#include <algorithm>
#include <cmath>

#include "neighbor_reuse.hpp"

namespace vanderfast {

namespace {

constexpr double kMargin = 1.02;          // the lists allow for lengths that shrink by this factor as the cell moves
constexpr double kGuard = 1.0 + 1.0e-12;  // rounding of the lengths compared with the cutoffs
constexpr double kEdge = 6.6;             // bohr: about the size of a bin

// Half the longest diagonal of the parallelepiped spanned by the periodic cell vectors, each divided by ``parts``.
double half_diagonal(const Lattice& lattice, const std::array<int, 3>& parts) {
  double largest = 0.0;
  for (int signs = 0; signs < 4; ++signs) {  // the overall sign does not matter
    double v[3] = {0.0, 0.0, 0.0};
    for (std::size_t k = 0; k < 3; ++k) {
      if (!lattice.pbc[k]) continue;
      const double f = (k < 2 && ((signs >> k) & 1) ? -0.5 : 0.5) / parts[k];
      for (std::size_t c = 0; c < 3; ++c) v[c] += f * lattice.basis[3 * k + c];
    }
    largest = std::max(largest, v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  }
  return std::sqrt(largest);
}

std::array<int, 3> choose_bins(const Lattice& lattice, int max_bins) {
  double edge = kEdge;
  for (;;) {
    std::array<int, 3> bins{1, 1, 1};
    double total = 1.0;
    for (std::size_t k = 0; k < 3; ++k) {
      if (!lattice.pbc[k]) continue;
      const double n = std::max(1.0, std::round(lattice.spacing[k] / edge));
      total *= n;
      bins[k] = static_cast<int>(std::min(n, static_cast<double>(max_bins)));
    }
    if (total <= max_bins) return bins;
    edge *= 1.1;
  }
}

}  // namespace

bool ImageTable::update(const Lattice& lattice, double inner, double outer, int max_bins) {
  const bool known = pbc_ == lattice.pbc && inner_ == inner && outer_ == outer;
  if (known && basis_ == lattice.basis) return true;
  bool keep = known;
  if (known) {  // lengths in the cell the lists were collected for: T_reference = T F^-1, with F the deformation since
    const AffineDeformation back = affine_deformation(lattice.inverse, reference_basis_);
    keep = (1.0 + strain_bound(back)) * kGuard <= kMargin;
  }
  if (!keep) {
    outer_ = -1.0;
    const double radius = kMargin * (std::max(inner, outer) + half_diagonal(lattice, {1, 1, 1}));
    int range[3];
    double candidates = 1.0;
    for (std::size_t k = 0; k < 3; ++k) {
      const double r = lattice.pbc[k] ? std::floor(radius / lattice.spacing[k]) : 0.0;
      candidates *= 2.0 * r + 1.0;
      if (!(candidates < 4.0 * static_cast<double>(kMaxImages))) return false;
      range[k] = static_cast<int>(r);
    }
    shift_.clear();
    std::vector<double> places;
    for (int a = -range[0]; a <= range[0]; ++a)
      for (int b = -range[1]; b <= range[1]; ++b)
        for (int c = -range[2]; c <= range[2]; ++c) {
          double v[3];
          for (std::size_t k = 0; k < 3; ++k) {
            v[k] = a * lattice.basis[k] + b * lattice.basis[3 + k] + c * lattice.basis[6 + k];
          }
          if (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] > radius * radius) continue;
          shift_.insert(shift_.end(), {a, b, c});
          places.insert(places.end(), {v[0], v[1], v[2]});
        }
    if (size() > kMaxImages) return false;
    inner_ = inner;
    outer_ = outer;
    pbc_ = lattice.pbc;
    collect(lattice, places, max_bins);
    reference_basis_ = lattice.basis;
  }
  placed_ = false;
  basis_ = lattice.basis;
  inverse_ = lattice.inverse;
  for (std::size_t k = 0; k < 9; ++k)
    if (!lattice.pbc[k % 3]) inverse_[k] = 0.0;
  return true;
}

void ImageTable::place() {
  if (placed_) return;
  const std::size_t n = entry_.size();
  for (std::vector<double>* v : {&x, &y, &z}) v->assign(n, kFar);
  for (std::size_t t = 0; t < n; ++t) {
    if (entry_[t] < 0) continue;
    const int* shift = shift_.data() + 3 * entry_[t];
    const double a = shift[0], b = shift[1], c = shift[2];
    x[t] = a * basis_[0] + b * basis_[3] + c * basis_[6];
    y[t] = a * basis_[1] + b * basis_[4] + c * basis_[7];
    z[t] = a * basis_[2] + b * basis_[5] + c * basis_[8];
  }
  placed_ = true;
}

void ImageTable::collect(const Lattice& lattice, const std::vector<double>& places, int max_bins) {
  ++version_;
  bins_ = choose_bins(lattice, max_bins);
  half_ = std::max(kMargin * half_diagonal(lattice, bins_), 1.0e-6);
  // A pair of level l is at most l half_ / kLevels from the centre of its bin. The distances |m + T| up to which it
  // needs translations, for both cutoffs, squared and in increasing order, are the limits of the classes of the lists.
  constexpr int kLimits = 2 * (kLevels + 1);
  std::array<double, kLimits> limits;
  const auto limit = [&](double cutoff, int level) {
    const double r = kMargin * (cutoff + half_ * level / kLevels) * kGuard;
    return r * r;
  };
  for (int l = 0; l <= kLevels; ++l) {
    limits[static_cast<std::size_t>(l)] = limit(inner_, l);
    limits[static_cast<std::size_t>(kLevels + 1 + l)] = limit(outer_, l);
  }
  std::sort(limits.begin(), limits.end());

  const std::size_t candidates = size();
  std::vector<int> klass(candidates);
  bin_.clear();
  entry_.clear();
  double images = 0.0;
  for (int a = 0; a < bins_[0]; ++a)
    for (int b = 0; b < bins_[1]; ++b)
      for (int c = 0; c < bins_[2]; ++c) {
        const double f[3] = {(a + 0.5) / bins_[0] - 0.5, (b + 0.5) / bins_[1] - 0.5, (c + 0.5) / bins_[2] - 0.5};
        double m[3] = {0.0, 0.0, 0.0};
        for (std::size_t k = 0; k < 3; ++k)
          for (std::size_t d = 0; d < 3; ++d) m[d] += (lattice.pbc[k] ? f[k] : 0.0) * lattice.basis[3 * k + d];
        std::array<int, kLimits + 1> count{};
        for (std::size_t t = 0; t < candidates; ++t) {
          const double u = m[0] + places[3 * t], v = m[1] + places[3 * t + 1], w = m[2] + places[3 * t + 2];
          const double r2 = u * u + v * v + w * w;
          klass[t] = r2 > limits.back() ? kLimits
                                        : static_cast<int>(std::lower_bound(limits.begin(), limits.end(), r2) - limits.begin());
          count[static_cast<std::size_t>(klass[t])] += 1;
        }
        std::array<int, kLimits + 1> start{};  // of each class; the last one is left out
        for (std::size_t k = 0; k < kLimits; ++k) start[k + 1] = start[k] + count[k];
        const int total = start[kLimits];
        Bin bin;
        bin.first = entry_.size();
        for (int l = 0; l <= kLevels; ++l) {
          const auto needed = [&](double cutoff) {
            return start[static_cast<std::size_t>(std::upper_bound(limits.begin(), limits.end(), limit(cutoff, l)) - limits.begin())];
          };
          bin.inner[static_cast<std::size_t>(l)] = needed(inner_);
          bin.outer[static_cast<std::size_t>(l)] = needed(outer_);
        }
        images += bin.outer[kLevels / 2];
        entry_.resize(bin.first + (static_cast<std::size_t>(total) + kPad - 1) / kPad * kPad, -1);
        for (std::size_t t = 0; t < candidates; ++t) {
          if (klass[t] == kLimits) continue;
          entry_[bin.first + static_cast<std::size_t>(start[static_cast<std::size_t>(klass[t])]++)] = static_cast<std::int32_t>(t);
        }
        bin_.push_back(bin);
      }
  images_ = images / static_cast<double>(bin_.size());
}

}  // namespace vanderfast
