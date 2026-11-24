#include "neighbor_reuse.hpp"

#include <algorithm>
#include <cmath>

namespace vanderfast {

RadiusBands make_radius_bands(const std::array<double, kNeighborViews>& radius) {
  std::vector<double> distinct;
  for (double r : radius) {
    if (r > 0.0) distinct.push_back(r * r);
  }
  std::sort(distinct.begin(), distinct.end());
  distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  RadiusBands bands;
  bands.n = static_cast<int>(distinct.size());
  for (int b = 0; b < bands.n; ++b) bands.radius2[b] = distinct[static_cast<std::size_t>(b)];
  for (int v = 0; v < kNeighborViews; ++v) {
    const double r = radius[static_cast<std::size_t>(v)];
    bands.view_band[v] = r > 0.0 ? static_cast<int>(std::lower_bound(distinct.begin(), distinct.end(), r * r) -
                                                    distinct.begin())
                                 : -1;
  }
  return bands;
}

AffineDeformation affine_deformation(const std::array<double, 9>& reference_inverse,
                                     const std::array<double, 9>& basis) {
  AffineDeformation out{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        out.value[3 * i + j] += reference_inverse[static_cast<std::size_t>(3 * i + k)] *
                                basis[static_cast<std::size_t>(3 * k + j)];
  return out;
}

double strain_bound(const AffineDeformation& map) {
  double norm2 = 0;
  for (int i = 0; i < 9; ++i) {
    const double d = map.value[i] - (i % 4 == 0 ? 1.0 : 0.0);
    norm2 += d * d;
  }
  return std::sqrt(norm2);
}

bool neighbor_rebuild_needed(bool valid, const std::vector<double>& reference_positions,
                             const std::array<bool, 3>& reference_pbc,
                             const std::array<double, kNeighborViews>& reference_radius,
                             const std::array<double, 9>& reference_inverse, const Geometry& geometry,
                             const Lattice& lattice, const std::array<double, kNeighborViews>& radius,
                             double skin) {
  if (!valid || reference_positions.size() != 3 * geometry.n_atoms || reference_pbc != geometry.pbc ||
      reference_radius != radius || !(skin > 0.0)) {
    return true;
  }
  for (int k = 0; k < 3; ++k) {
    if (geometry.pbc[static_cast<std::size_t>(k)] && skin >= 2.0 * lattice.spacing[static_cast<std::size_t>(k)]) {
      return true;
    }
  }
  const AffineDeformation t = affine_deformation(reference_inverse, lattice.basis);
  const double eps = strain_bound(t);
  double max_d2 = 0.0;
  for (std::size_t i = 0; i < 3 * geometry.n_atoms; i += 3) {
    double d2 = 0;
    for (int c = 0; c < 3; ++c) {
      const double reference = reference_positions[i] * t.value[c] + reference_positions[i + 1] * t.value[3 + c] +
                                reference_positions[i + 2] * t.value[6 + c];
      const double d = geometry.positions[i + static_cast<std::size_t>(c)] - reference;
      d2 += d * d;
    }
    if (!std::isfinite(d2)) return true;
    max_d2 = std::max(max_d2, d2);
  }
  const double rmax = std::max({radius[0], radius[1], radius[2]});
  return !(2 * std::sqrt(max_d2) + eps * rmax < skin);
}

}  // namespace vanderfast
