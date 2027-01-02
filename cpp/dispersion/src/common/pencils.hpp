// A grid of bins in which every pencil, the bins with the same two first indices, is one run of sorted atoms.
//
// The sites within a cutoff of an atom are then a few hundred runs, which a kernel finds from the geometry alone. Shared
// by the kernels (src/cuda/k_pencils.cu) and the host, which makes the grid (src/core/pencil_grid.cpp).
#pragma once

#include <cmath>

#include "d3_math.hpp"

namespace vanderfast {

struct PencilGrid {
  // Rows: the box along u, v and w, in bohr. A periodic direction has its lattice vector, and an open one a vector at
  // right angles to the other two that is as long as the atoms need.
  double box[9] = {};
  double inverse[9] = {};  // x inverse: the fractions along u, v and w
  double origin[3] = {};   // the lower end of the box along them, zero where it is periodic
  double rounding = 0;     // see on_grid
  double unit = 0, per_bohr = 0;  // of whole_units, and its inverse
  int periodic[3] = {};
  int bins[3] = {1, 1, 1};
  int images[3] = {};        // the boxes at most this far away hold every site within the cutoffs
  // The cross-section of a pencil is a parallelogram with the edges u and v of a bin, seen along w.
  float uu = 0, uv = 0, vv = 0;  // products of its edges
  float radius = 0;              // from its centre to the farthest corner
  float along_u = 0, along_v = 0;  // what the bin's edges extend along w, in bohr
  float slack = 0;               // half of what the cross-section extends along w
  float per_u = 0, per_v = 0, per_w = 0;  // bins per bohr, between the planes of u and of v, and along w
  float rise_w = 0;              // bins per bohr between the planes of w
  long long n_bins() const { return static_cast<long long>(bins[0]) * bins[1] * bins[2]; }
  long long n_images() const { return (2LL * images[0] + 1) * (2 * images[1] + 1) * (2 * images[2] + 1); }
};

// The bins are found in single precision, so they get this much more than the cutoff. Every site is still compared with
// the cutoff in double precision.
VF_HD float pencil_reach(double cutoff) { return static_cast<float>(cutoff * (1.0 + 1.0e-5) + 1.0e-3); }

// The range [lo, hi] along w, in bins from the atom, of the sites within ``reach`` in the pencil whose axis is ``a`` bins
// of u and ``b`` bins of v away. False if there is none.
VF_HD bool pencil_chord(const PencilGrid& g, float reach, float a, float b, float& lo, float& hi) {
  float across;  // from the atom to the cross-section, or less
  if (g.uv == 0.0f) {
    const float past_u = fabsf(a) - 0.5f, past_v = fabsf(b) - 0.5f;
    across = sqrtf((past_u > 0.0f ? past_u * past_u * g.uu : 0.0f) + (past_v > 0.0f ? past_v * past_v * g.vv : 0.0f));
  } else {
    const float middle2 = a * a * g.uu + 2.0f * a * b * g.uv + b * b * g.vv;
    across = sqrtf(middle2 > 0.0f ? middle2 : 0.0f) - g.radius;
  }
  if (across > reach) return false;
  const float rest = reach * reach - across * across;
  const float half = across > 0.0f ? sqrtf(rest > 0.0f ? rest : 0.0f) : reach;
  const float middle = a * g.along_u + b * g.along_v;
  lo = (-half - middle - g.slack) * g.per_w;
  hi = (half - middle + g.slack) * g.per_w;
  return true;
}

// The coordinate rounded to a multiple of 2^-53 of a power of two that no coordinate exceeds. Differences of atoms and
// images are then exact, so both ends of a pair see the same distance and agree on whether it is within a cutoff. The
// rounding is that of the largest coordinate.
VF_HD double on_grid(const PencilGrid& g, double x) { return (x + g.rounding) - g.rounding; }

// A coordinate as a multiple of the grid's ``unit``, a power of two, for the pairs in single precision. The atoms within reach of each
// other are less than 2^31 units apart, so the difference of two coordinates is exact although 32 bits hold neither.
VF_HD unsigned whole_units(const PencilGrid& g, double x) {
#if defined(__CUDA_ARCH__)
  return static_cast<unsigned>(::llrint(x * g.per_bohr));
#else
  return static_cast<unsigned>(std::llrint(x * g.per_bohr));
#endif
}

// A position relative to the lower corner of the box, and moved into it along the periodic directions. ``boxes`` are
// the boxes that it was away.
VF_HD math::Vec3 into_box(const PencilGrid& g, math::Vec3 x, double* boxes) {
  for (int k = 0; k < 3; ++k) {
    const double f = x.x * g.inverse[k] + x.y * g.inverse[3 + k] + x.z * g.inverse[6 + k];
    boxes[k] = g.periodic[k] ? floor(f) : g.origin[k];
  }
  const double* h = g.box;
  const double a = -boxes[0], b = -boxes[1], c = -boxes[2];
  return {on_grid(g, math::fused(a, h[0], math::fused(b, h[3], math::fused(c, h[6], x.x)))),
          on_grid(g, math::fused(a, h[1], math::fused(b, h[4], math::fused(c, h[7], x.y)))),
          on_grid(g, math::fused(a, h[2], math::fused(b, h[5], math::fused(c, h[8], x.z))))};
}

// Where a position in the box is, in units of bins.
VF_HD void bin_coordinates(const PencilGrid& g, math::Vec3 x, double* along) {
  for (int k = 0; k < 3; ++k) {
    along[k] = (x.x * g.inverse[k] + x.y * g.inverse[3 + k] + x.z * g.inverse[6 + k]) * g.bins[k];
  }
}

VF_HD int pencil_bin(const PencilGrid& g, const double* along) {
  int bin[3];
  for (int k = 0; k < 3; ++k) {
    bin[k] = along[k] >= g.bins[k] ? g.bins[k] - 1 : along[k] > 0.0 ? static_cast<int>(along[k]) : 0;
  }
  return (bin[0] * g.bins[1] + bin[1]) * g.bins[2] + bin[2];
}

VF_HD math::Vec3 box_vector(const PencilGrid& g, int a, int b, int c) {
  const math::Vec3 t = math::site_displacement({0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, a, b, c, g.box);
  return {on_grid(g, t.x), on_grid(g, t.y), on_grid(g, t.z)};
}

VF_HD int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

}  // namespace vanderfast
