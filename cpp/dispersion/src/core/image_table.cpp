#include "image_table.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "neighbor_reuse.hpp"

namespace vanderfast {

namespace {

// Largest length of a vector folded into the cell: half the longest diagonal of the periodic directions.
double folded_length(const Lattice& lattice) {
  double largest = 0.0;
  for (int signs = 0; signs < 4; ++signs) {  // the overall sign does not matter
    double v[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < 3; ++k) {
      if (!lattice.pbc[static_cast<std::size_t>(k)]) continue;
      const double f = k < 2 && ((signs >> k) & 1) ? -0.5 : 0.5;
      for (int c = 0; c < 3; ++c) v[c] += f * lattice.basis[static_cast<std::size_t>(3 * k + c)];
    }
    largest = std::max(largest, v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  }
  return std::sqrt(largest);
}

constexpr double kMargin = 1.03;   // the reference table reaches this much further, for a cell that moves
constexpr double kGuard = 1.0 + 1.0e-12;  // rounding of the lengths compared with the cutoff

}  // namespace

bool ImageTable::update(const Lattice& lattice, double cutoff) {
  const bool same_axes = radius_ >= 0.0 && pbc_ == lattice.pbc;
  if (same_axes && basis_ == lattice.basis && cutoff + folded_length(lattice) <= radius_ / stretch_) return true;
  const double reach = cutoff + folded_length(lattice);
  stretch_ = kGuard;
  if (same_axes) {  // T_reference = T F^-1, with F the deformation from the reference cell to this one
    const AffineDeformation back = affine_deformation(lattice.inverse, reference_basis_);
    stretch_ = (1.0 + strain_bound(back)) * kGuard;
  }
  if (!same_axes || stretch_ * reach > radius_) {
    radius_ = -1.0;
    const double radius = kMargin * reach;
    int range[3];
    double images = 1.0;
    for (int k = 0; k < 3; ++k) {
      const auto i = static_cast<std::size_t>(k);
      const double r = lattice.pbc[i] ? std::floor(radius / lattice.spacing[i]) : 0.0;
      images *= 2.0 * r + 1.0;
      if (!(images < 4.0 * static_cast<double>(kMaxImages))) return false;
      range[k] = static_cast<int>(r);
    }
    std::vector<int> found;
    std::vector<double> length;
    for (int a = -range[0]; a <= range[0]; ++a)
      for (int b = -range[1]; b <= range[1]; ++b)
        for (int c = -range[2]; c <= range[2]; ++c) {
          double v2 = 0.0;
          for (int k = 0; k < 3; ++k) {
            const auto i = static_cast<std::size_t>(k);
            const double v = a * lattice.basis[i] + b * lattice.basis[3 + i] + c * lattice.basis[6 + i];
            v2 += v * v;
          }
          if (v2 > radius * radius) continue;
          found.insert(found.end(), {a, b, c});
          length.push_back(std::sqrt(v2));
        }
    if (length.size() > kMaxImages) return false;
    std::vector<std::size_t> order(length.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t p, std::size_t q) { return length[p] < length[q]; });
    shift_.resize(found.size());
    for (std::size_t t = 0; t < order.size(); ++t)
      for (std::size_t k = 0; k < 3; ++k) shift_[3 * t + k] = found[3 * order[t] + k];
    std::sort(length.begin(), length.end());
    count_.resize(kSteps + 1);
    for (int k = 0; k <= kSteps; ++k)
      count_[static_cast<std::size_t>(k)] = static_cast<std::size_t>(
          std::upper_bound(length.begin(), length.end(), radius * k / kSteps) - length.begin());
    count_[kSteps] = length.size();
    reference_basis_ = lattice.basis;
    pbc_ = lattice.pbc;
    radius_ = radius;
    stretch_ = kGuard;
    ++version_;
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
  const std::size_t n = size();
  for (std::vector<double>* v : {&x, &y, &z}) v->assign(n + kPad, kFar);
  for (std::size_t t = 0; t < n; ++t) {
    const double a = shift_[3 * t], b = shift_[3 * t + 1], c = shift_[3 * t + 2];
    x[t] = a * basis_[0] + b * basis_[3] + c * basis_[6];
    y[t] = a * basis_[1] + b * basis_[4] + c * basis_[7];
    z[t] = a * basis_[2] + b * basis_[5] + c * basis_[8];
  }
  placed_ = true;
}

}  // namespace vanderfast
