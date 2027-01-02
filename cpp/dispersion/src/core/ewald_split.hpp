// The Coulomb matrix of upstream_ewald without storing it: near pairs and waves (structure factors).
//
// Upstream's element of two atoms i != j, at the nearest image v of r_j - r_i, is
//
//   A_ij = sum_T [erf(g |v + T|) - erf(a |v + T|)] / |v + T| + sum_G e_a(G) cos(G.v),
//   e_x(G) = 4 pi / (V G^2) exp(-G^2 / 4 x^2),
//
// with the 124 vectors G of indices -2..2. The sum over T has converged to rounding in cells that are not much longer in one
// direction than in another (upstream_tail bounds the rest); the sum over G has not, so that the result depends on a = alpha.
// Any other split beta gives the same numbers if it keeps alpha and these vectors:
//
//   A_ij = sum_{|v + T| < rc} [erfc(beta r) - erfc(g r)] / r + sum_{G != 0} w(G) cos(G.v) + c0,
//   w(G) = e_beta(G) - [G is none of the 124] e_alpha(G),   c0 = pi / V (1 / alpha^2 - 1 / beta^2).
//
// converged_ewald leaves out no vector, so that w(G) = e_beta(G), and no image.
//
// The waves are kept as columns (n1, n2) of n3 = centre -+ m. With the phases f of the column's centre and m t of its steps,
// the sums over atoms of q (cos f, sin f) x (cos m t, sin m t) hold both vectors of a pair. Half of the vectors are enough.
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "ewald.hpp"

namespace vanderfast {

constexpr int kWaveUnits = 32;     // longest run of steps, 2 m each, of one job
constexpr int kWaveJobUnits = 128;  // units of all column pairs of one job
constexpr int kWaveJobPairs = 16;

// Two columns and a run of m = first .. first + 2 units - 1 of both. Slot(unit, k, column) = base + 4 unit + 2 k + column
// holds m = first + 2 unit + k.
struct WavePair {
  int n1[2], n2[2], centre[2];
  int first;
  int units;
  int base;
  int lone = 0;  // 1: the second column has no weights
};

// Consecutive column pairs of equally many units.
struct WaveJob {
  int pair;
  int pairs;
};

struct EwaldSplit {
  double beta = 0.0;
  double cutoff = 0.0;    // rc
  double constant = 0.0;  // c0
  std::array<std::array<double, 3>, 3> axis{};  // phase of step 1 along each axis: 2 pi axis[k].r
  std::array<int, 3> steps{};                   // largest |step| along each axis
  std::vector<WavePair> pairs;
  std::vector<WaveJob> jobs;
  std::vector<double> weight;  // [slots * 2] 2 (w(+m) + w(-m)) and 2 (w(+m) - w(-m))
  std::vector<double> stress;  // [slots * 2] 2 w(+m) gfac and 2 w(-m) gfac (d/dstrain: w gfac G G^T - w)
  double weight_sum = 0.0;     // of w(G) over all G != 0
  std::array<double, 6> strain_sum{};  // its strain derivative: xx, yy, zz, yz, xz, xy
  std::size_t waves = 0;       // of the half space
  std::size_t slots() const noexcept { return weight.size() / 2; }
};

// beta rc = ``reach`` and G_max = 2 beta ``wave_reach`` leave out about erfc(reach) and exp(-wave_reach^2).
EwaldSplit split_ewald(const EwaldSetup& setup, const std::array<double, 9>& cell, double cutoff, double reach,
                       double wave_reach);

// The longest waves of a split as a second one, ``coarse``, with the same weights. In the space of their cosines and sines B,
// with the weights W, the inverse of diag(1 / m) + B W B^T is m - m B S^-1 B^T m with S = W^-1 + B^T m B.
struct CoarseWaves {
  int size = 0;             // 2 per wave: cos, sin
  std::vector<int> index;   // [slots * 2] wave of each side of a slot of ``coarse``, or -1
  std::vector<float> lower;  // [size * size] inverse of the Cholesky factor of S, by rows
};

// ``sums`` are the four sums of every slot of ``fine`` over m, whose waves reach at least twice as far, and ``total`` is the sum
// of m itself. An S that is not positive definite gives size 0.
CoarseWaves factor_coarse(const EwaldSplit& coarse, const EwaldSplit& fine, const float* sums, double total);

// Bound of the real-space terms that upstream's 125 translations leave out, for any pair at its nearest image.
double upstream_tail(const std::array<double, 9>& cell, double alpha);

}  // namespace vanderfast
