#pragma once
// SHAKE and RATTLE for one group of connected bonds, for the CPU loop and the CUDA kernel (see bonds.hpp).
//
// The correction of an atom is a sum of its bonds' multipliers times the bond vectors r, so a group is solved in its bond
// vectors alone: multiplier l changes the vector s_k by W_kl lam_l r_l with W = C diag(w) C^T, where row k of C is +1 at
// atom i of bond k and -1 at atom j. All bonds are solved together. A group whose system is singular or whose solution
// misses the tolerance starts again with sweeps over its bonds (Ryckaert et al. 1977; Andersen 1983).
#include <cmath>
#include <cstdint>

#include "turbomace/bonds.hpp"
#include "turbomace/math/hd.hpp"

namespace turbomace::bonds {

constexpr int kMaxBonds = 8;
constexpr int kNewtonSteps = 4;
constexpr int kCheckEvery = 4;  // sweeps between two checks

struct Group {
  int m;
  double w[kMaxBonds][kMaxBonds];  // W
  double r[kMaxBonds][3];          // the directions of the correction
  double s[kMaxBonds][3];          // what is corrected
  double d2[kMaxBonds];
  double lam[kMaxBonds];
  // working memory
  double q[kMaxBonds][kMaxBonds];
  double start[kMaxBonds][3];
  double b[kMaxBonds];
};

TM_HD inline double dot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// The larger of two values, or NaN if either is.
TM_HD inline double worst(double a, double b) { return a != a || a > b ? a : b; }

// Add dl to the multiplier of bond l.
TM_HD inline void move(Group& g, int l, double dl) {
  g.lam[l] += dl;
  for (int k = 0; k < g.m; ++k)
    for (int c = 0; c < 3; ++c) g.s[k][c] += g.w[k][l] * dl * g.r[l][c];
}

// Solve sum_l W_kl (a_k . r_l) lam_l = b_k (b in g) by elimination with row pivoting and apply the multipliers. A bond between two
// fixed atoms has no equation. False if the matrix is singular.
TM_HD inline bool solve(Group& g, const double (*a)[3]) {
  auto& q = g.q;
  auto& b = g.b;
  const int m = g.m;
  for (int k = 0; k < m; ++k)
    for (int l = 0; l < m; ++l) q[k][l] = g.w[k][l] * dot(a[k], g.r[l]) + (k == l && !(g.w[k][k] > 0) ? 1.0 : 0.0);
  for (int c = 0; c < m; ++c) {
    int p = c;
    for (int i = c + 1; i < m; ++i)
      if (std::fabs(q[i][c]) > std::fabs(q[p][c])) p = i;
    if (!(std::fabs(q[p][c]) > 0)) return false;
    if (p != c) {
      for (int k = c; k < m; ++k) {
        const double t = q[c][k];
        q[c][k] = q[p][k];
        q[p][k] = t;
      }
      const double t = b[c];
      b[c] = b[p];
      b[p] = t;
    }
    for (int i = c + 1; i < m; ++i) {
      const double f = q[i][c] / q[c][c];
      for (int k = c + 1; k < m; ++k) q[i][k] -= f * q[c][k];
      b[i] -= f * b[c];
    }
  }
  for (int k = m - 1; k >= 0; --k) {
    for (int l = k + 1; l < m; ++l) b[k] -= q[k][l] * b[l];
    b[k] /= q[k][k];
  }
  for (int l = 0; l < m; ++l) move(g, l, b[l]);
  return true;
}

// The largest relative error of the lengths |s_k|.
TM_HD inline double length_error(const Group& g) {
  double top = 0.0;
  for (int k = 0; k < g.m; ++k) top = worst(std::fabs(g.d2[k] - dot(g.s[k], g.s[k])) / (2 * g.d2[k]), top);
  return top;
}

// The largest |s_k . r_k| / |r_k|.
TM_HD inline double parallel_part(const Group& g) {
  double top = 0.0;
  for (int k = 0; k < g.m; ++k)
    if (g.w[k][k] > 0) top = worst(std::fabs(dot(g.s[k], g.r[k])) / std::sqrt(dot(g.r[k], g.r[k])), top);
  return top;
}

TM_HD inline void restart(Group& g) {
  for (int k = 0; k < g.m; ++k) {
    g.lam[k] = 0.0;
    for (int c = 0; c < 3; ++c) g.s[k][c] = g.start[k][c];
  }
}

// The multipliers that put every |s_k|^2 at d2_k. Returns 0, or the error left if it is above the tolerance.
TM_HD inline double shake(Group& g, double tolerance, int64_t maxiter) {
  for (int k = 0; k < g.m; ++k)
    for (int c = 0; c < 3; ++c) g.start[k][c] = g.s[k][c];
  bool solved = true;
  for (int step = 0; step < kNewtonSteps && step < maxiter && solved; ++step) {
    for (int k = 0; k < g.m; ++k) g.b[k] = 0.5 * (g.d2[k] - dot(g.s[k], g.s[k]));
    solved = solve(g, g.s);
  }
  double error = length_error(g);
  if (solved && error <= tolerance) return 0.0;
  restart(g);
  for (int64_t it = 1; it <= maxiter; ++it) {
    for (int k = 0; k < g.m; ++k) {
      const double den = 2 * dot(g.s[k], g.r[k]) * g.w[k][k];
      if (std::fabs(den) > 1e-300) move(g, k, (g.d2[k] - dot(g.s[k], g.s[k])) / den);
    }
    if (it % kCheckEvery != 0 && it != maxiter) continue;
    error = length_error(g);
    if (error <= tolerance) return 0.0;
  }
  return error;
}

// The multipliers that make every s_k . r_k zero. The tolerance is relative to |r_k| speed.
TM_HD inline double rattle(Group& g, double speed, double tolerance, int64_t maxiter) {
  for (int k = 0; k < g.m; ++k) {
    g.b[k] = -dot(g.r[k], g.s[k]);
    for (int c = 0; c < 3; ++c) g.start[k][c] = g.s[k][c];
  }
  const double limit = tolerance * speed;
  const bool solved = solve(g, g.r);
  double error = parallel_part(g);
  if (solved && error <= limit) return 0.0;
  restart(g);
  for (int64_t it = 1; it <= maxiter; ++it) {
    for (int k = 0; k < g.m; ++k) {
      const double den = dot(g.r[k], g.r[k]) * g.w[k][k];
      if (den > 1e-300) move(g, k, -dot(g.s[k], g.r[k]) / den);
    }
    if (it % kCheckEvery != 0 && it != maxiter) continue;
    error = parallel_part(g);
    if (error <= limit) return 0.0;
  }
  return error / speed;
}

// Correct u at the atoms of one group, solved in g. Groups share no atom. Returns 0, or the residual if it misses the
// tolerance.
TM_HD inline double correct_group(const BondArgs& a, BondField field, int64_t group, const double* x, double* u, double h,
                                  Group& g) {
  const auto* first = reinterpret_cast<const int64_t*>(a.first) + group;
  const auto* pair = reinterpret_cast<const int64_t*>(a.pair) + 2 * first[0];
  const auto* image = reinterpret_cast<const double*>(a.image) + 3 * first[0];
  const auto* d2 = reinterpret_cast<const double*>(a.d2) + first[0];
  const auto* system = reinterpret_cast<const int64_t*>(a.system) + first[0];
  const auto* weight = reinterpret_cast<const double*>(a.weight);
  const auto* cells = reinterpret_cast<const double*>(a.cell);
  const bool lengths = field == BondField::positions || field == BondField::drift;
  g.m = int(first[1] - first[0]);
  double fastest = 0.0;
  for (int k = 0; k < g.m; ++k) {
    const int64_t i = pair[2 * k], j = pair[2 * k + 1];
    const double wi = weight[i], wj = weight[j], *cell = cells + 9 * system[k], *n = image + 3 * k;
    const double fi = field == BondField::forces ? wi : 1.0, fj = field == BondField::forces ? wj : 1.0;
    double ui[3], uj[3];
    for (int c = 0; c < 3; ++c) {
      const double shift = n[0] * cell[c] + n[1] * cell[3 + c] + n[2] * cell[6 + c];
      g.r[k][c] = x[3 * i + c] - x[3 * j + c] + shift;
      ui[c] = fi * u[3 * i + c];
      uj[c] = fj * u[3 * j + c];
      const double du = ui[c] - uj[c];
      g.s[k][c] = field == BondField::positions ? du + shift : field == BondField::drift ? g.r[k][c] + h * du : du;
    }
    fastest = worst(worst(dot(ui, ui), dot(uj, uj)), fastest);
    g.d2[k] = d2[k];
    g.lam[k] = 0.0;
    for (int l = 0; l < g.m; ++l) {
      const int64_t p = pair[2 * l], q = pair[2 * l + 1];
      g.w[k][l] = wi * (int(i == p) - int(i == q)) - wj * (int(j == p) - int(j == q));
    }
  }
  const double speed = std::sqrt(fastest);
  const double missed = lengths ? shake(g, a.tolerance, a.maxiter)
                                : rattle(g, speed > 1e-300 ? speed : 1e-300, a.tolerance, a.maxiter);
  for (int k = 0; k < g.m; ++k) {
    const int64_t i = pair[2 * k], j = pair[2 * k + 1];
    double wi = weight[i], wj = weight[j];
    if (field == BondField::forces) {  // f = m u: the same impulse on both atoms
      wi = wi > 0 ? 1.0 : 0.0;
      wj = wj > 0 ? 1.0 : 0.0;
    }
    const double lam = field == BondField::drift ? g.lam[k] / h : g.lam[k];
    for (int c = 0; c < 3; ++c) {
      u[3 * i + c] += wi * lam * g.r[k][c];
      u[3 * j + c] -= wj * lam * g.r[k][c];
    }
  }
  return missed;
}

}  // namespace turbomace::bonds
