#include "pencil_grid.hpp"

#include <algorithm>
#include <cmath>

#include "../common/pencils.hpp"

namespace vanderfast {

namespace {

// Atoms in a cube as wide as a pencil. Narrower pencils leave out more of the sites beyond the cutoff, and wider ones are
// fewer to look at and lie closer together in memory. Measured on a B200 and an A100: 3.3 takes 5% less time than 1.5.
constexpr double kAtomsPerWidth = 3.3;
constexpr double kLengthOfBin = 0.25;  // along the pencil, in units of its width
constexpr double kMostBins = 1 << 24;  // and four for each atom: atoms far apart in space get wider pencils

double dot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

}  // namespace

bool make_pencil_grid(const Lattice& lattice, const double* lo, const double* hi, std::size_t n_atoms, double cutoff,
                      PencilGrid& grid) {
  grid = {};
  double spacing[3], length[3], origin[3];
  for (int k = 0; k < 3; ++k) {
    const auto c = static_cast<std::size_t>(k);
    const bool periodic = lattice.pbc[c];
    // an open direction gets a margin, so that no atom is on the far edge
    const double extent = periodic ? 1.0 : std::max(hi[k] - lo[k], 1.0) * (1.0 + 1e-9);
    length[k] = extent;
    spacing[k] = lattice.spacing[c] * extent;
    origin[k] = periodic ? 0.0 : lo[k];
  }
  int order[3] = {0, 1, 2};  // u, v, w: pencils along the longest direction, so that few sites need another image
  const int w = static_cast<int>(std::max_element(spacing, spacing + 3) - spacing);
  std::swap(order[w], order[2]);
  double volume = 1.0;
  for (int k = 0; k < 3; ++k) {
    const int from = order[k];
    grid.periodic[k] = lattice.pbc[static_cast<std::size_t>(from)] ? 1 : 0;
    for (int c = 0; c < 3; ++c) {
      grid.box[3 * k + c] = lattice.basis[static_cast<std::size_t>(3 * from + c)] * length[from];
      grid.inverse[3 * c + k] = lattice.inverse[static_cast<std::size_t>(3 * c + from)] / length[from];
    }
    grid.origin[k] = origin[from] / length[from];
  }
  {
    const double* b = grid.box;
    volume = std::fabs(b[0] * (b[4] * b[8] - b[5] * b[7]) - b[1] * (b[3] * b[8] - b[5] * b[6]) +
                       b[2] * (b[3] * b[7] - b[4] * b[6]));
  }
  const double n = static_cast<double>(std::max<std::size_t>(n_atoms, 1));
  const double width = std::max(std::min(std::cbrt(kAtomsPerWidth * volume / n), cutoff),
                                std::cbrt(volume / (kLengthOfBin * (kMostBins + 4.0 * n))));
  const double wanted[3] = {width, width, kLengthOfBin * width};
  const double reach = pencil_reach(cutoff);
  for (int k = 0; k < 3; ++k) {
    const double across = spacing[order[k]];
    grid.bins[k] = static_cast<int>(std::clamp(std::round(across / wanted[k]), 1.0, 1048576.0));
    const double away = grid.periodic[k] ? std::floor(reach / across) + 1.0 : 0.0;
    if (away > 10000.0) return false;
    grid.images[k] = static_cast<int>(away);
  }
  if (grid.n_images() > 65535 || grid.n_bins() > (1LL << 30)) return false;

  const double* box_w = grid.box + 6;
  const double length_w = std::sqrt(dot(box_w, box_w));
  double farthest = reach;  // of the sites that a kernel looks at, and more
  for (int k = 0; k < 3; ++k) {
    const double* row = grid.box + 3 * k;
    farthest += 3.0 * std::sqrt(dot(row, row)) / grid.bins[k];
  }
  grid.unit = std::exp2(std::ceil(std::log2(farthest)) - 31.0);
  grid.per_bohr = 1.0 / grid.unit;
  double edge[2][3], along[2];
  for (int k = 0; k < 2; ++k) {
    for (int c = 0; c < 3; ++c) edge[k][c] = grid.box[3 * k + c] / grid.bins[k];
    along[k] = dot(edge[k], box_w) / length_w;
    for (int c = 0; c < 3; ++c) edge[k][c] -= along[k] * box_w[c] / length_w;
  }
  const double uu = dot(edge[0], edge[0]), vv = dot(edge[1], edge[1]);
  double uv = dot(edge[0], edge[1]);
  if (std::fabs(uv) < 1e-7 * std::sqrt(uu * vv)) uv = 0.0;  // a rectangle but for the rounding
  grid.uu = static_cast<float>(uu);
  grid.uv = static_cast<float>(uv);
  grid.vv = static_cast<float>(vv);
  grid.radius = static_cast<float>(0.5 * std::sqrt(uu + vv + 2.0 * std::fabs(uv)) * (1.0 + 1e-6));
  grid.along_u = static_cast<float>(along[0]);
  grid.along_v = static_cast<float>(along[1]);
  grid.slack = static_cast<float>(0.5 * (std::fabs(along[0]) + std::fabs(along[1])) * (1.0 + 1e-6));
  grid.per_u = static_cast<float>(grid.bins[0] / spacing[order[0]]);
  grid.per_v = static_cast<float>(grid.bins[1] / spacing[order[1]]);
  grid.per_w = static_cast<float>(grid.bins[2] / length_w);
  grid.rise_w = static_cast<float>(grid.bins[2] / spacing[order[2]]);
  double largest = 0.0;
  for (int k = 0; k < 3; ++k) {
    const double* row = grid.box + 3 * k;
    largest += (1 + grid.images[k]) * std::sqrt(dot(row, row));
  }
  grid.rounding = 0.75 * std::exp2(std::ceil(std::log2(largest)));
  return true;
}

}  // namespace vanderfast
