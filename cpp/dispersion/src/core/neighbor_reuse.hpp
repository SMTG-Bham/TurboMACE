// Neighbour-list reuse rule and radius bands shared by the host and CUDA dispersion contexts.
// The graph builders themselves stay separate (host Cartesian grid, CUDA fractional bins).
#pragma once

#include <array>
#include <vector>

#include "lattice.hpp"

namespace vanderfast {

constexpr int kNeighborViews = 3;  // CN, pair, ATM

// Nested radius bands. Each row stores band 0 first, then band 1, ...; a view is the prefix of
// bands up to and including ``view_band[v]``.
struct RadiusBands {
  int n = 0;
  double radius2[kNeighborViews] = {0.0, 0.0, 0.0};
  int view_band[kNeighborViews] = {-1, -1, -1};  // -1: view inactive
};

// Bands from per-view radii (bohr); non-positive radii disable a view.
RadiusBands make_radius_bands(const std::array<double, kNeighborViews>& radius);

// The affine map from the cell a list was built for to the current one (row-vector convention):
// reference inverse times the current basis.
struct AffineDeformation {
  double value[9];
};

AffineDeformation affine_deformation(const std::array<double, 9>& reference_inverse,
                                     const std::array<double, 9>& basis);

// Frobenius norm of (map - I), which bounds the spectral norm of the strain.
double strain_bound(const AffineDeformation& map);

// The reuse rule: a list built for ``reference_positions`` (bohr), ``reference_pbc``,
// ``reference_radius`` and the basis inverse ``reference_inverse`` must be rebuilt for ``geometry``
// unless it is valid, the atom count, periodicity and radii are unchanged, the skin is positive and
// below twice every periodic plane spacing (so a lattice-vector wrap of an atom is detected), and
// 2u + eps R < skin, with u the largest displacement from the affinely deformed reference positions,
// eps the strain bound and R the largest radius.
bool neighbor_rebuild_needed(bool valid, const std::vector<double>& reference_positions,
                             const std::array<bool, 3>& reference_pbc,
                             const std::array<double, kNeighborViews>& reference_radius,
                             const std::array<double, 9>& reference_inverse, const Geometry& geometry,
                             const Lattice& lattice, const std::array<double, kNeighborViews>& radius,
                             double skin);

}  // namespace vanderfast
