#pragma once
// The step of band.hpp, for the CPU loop and the CUDA kernels. An image is handled by a team of threads: Team::size
// threads with the numbers Team::id, and Team::sum and Team::worst leave the sum and the largest value of the team on
// every thread.
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "turbomace/band.hpp"
#include "turbomace/math/hd.hpp"

namespace turbomace::band {

// a maximum that keeps NaN
TM_HD inline double worst(double a, double b) { return a != a || a > b ? a : b; }

template <class T>
TM_HD inline T* ptr(uintptr_t p) {
  return reinterpret_cast<T*>(p);
}

TM_HD inline double dot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// The minimum image of d. Returns whether it is certain, which it is not for two images at the same distance.
TM_HD inline bool nearest(const BandStepArgs& a, double* d) {
  if (dot(d, d) < a.radius * a.radius) return true;
  double trial[3] = {d[0], d[1], d[2]}, shift[3] = {0, 0, 0};
  for (int j = 0; j < 3; ++j) {
    const double* g = a.reciprocal;
    const double z = std::rint(d[0] * g[j] + d[1] * g[3 + j] + d[2] * g[6 + j]);
    for (int k = 0; k < 3; ++k) {
      trial[k] -= z * a.cell[3 * j + k];
      shift[k] += std::fabs(z * a.cell[3 * j + k]);
    }
  }
  const auto top = [](const double* v) { return worst(worst(std::fabs(v[0]), std::fabs(v[1])), std::fabs(v[2])); };
  const double slack = 64 * DBL_EPSILON * (top(d) + top(shift) + a.radius), limit = a.radius - slack;
  for (int k = 0; k < 3; ++k) d[k] = trial[k];
  if (limit > 0 && dot(trial, trial) < limit * limit) return true;
  // Farther than half the shortest translation: try the cells around it, enough for a Minkowski-reduced cell. Two
  // combinations can be the same translation only where the cell is open (a zero vector), which is left out.
  double best = DBL_MAX, second = DBL_MAX;
  for (int c = 0; c < 27; ++c) {
    const int z[3] = {c % 3 - 1, c / 3 % 3 - 1, c / 9 - 1};
    double v[3] = {trial[0], trial[1], trial[2]};
    bool skip = false;
    for (int j = 0; j < 3; ++j) {
      const double* row = a.cell + 3 * j;
      skip = skip || (z[j] != 0 && dot(row, row) == 0);
      for (int k = 0; k < 3; ++k) v[k] += z[j] * row[k];
    }
    const double length = dot(v, v);
    if (skip || !(length < second)) continue;
    if (length < best) {
      second = best;
      best = length;
      for (int k = 0; k < 3; ++k) d[k] = v[k];
    } else {
      second = length;
    }
  }
  return best < DBL_MAX && std::sqrt(second) - std::sqrt(best) > 4 * slack;
}

// The displacements from atom i of image s to the next image and from the one before, both towards the end of the band.
TM_HD inline int segments(const BandStepArgs& a, int64_t s, int64_t i, double* before, double* after) {
  const double* x = ptr<const double>(a.x) + 3 * a.atoms * s;
  const double* p = s ? x - 3 * a.atoms : ptr<const double>(a.first);
  const double* q = s + 1 < a.images ? x + 3 * a.atoms : ptr<const double>(a.last);
  for (int k = 0; k < 3; ++k) {
    before[k] = x[3 * i + k] - p[3 * i + k];
    after[k] = q[3 * i + k] - x[3 * i + k];
  }
  return int(!nearest(a, before)) + int(!nearest(a, after));
}

// Anderson mixing: the newest pair of changes of the positions and forces, and its products with the other pairs.
// w: y.y, s.y and s.s of the new pair in [3, 6), then y.y_j, y_j.f and s_j.f of every stored pair j.
template <class Team>
TM_HD inline void pair(const BandStepArgs& a, int64_t image, const Team& team, double* w) {
  const double* state = ptr<const double>(a.state);
  const int64_t n = a.atoms, row = n * image, size = 3 * a.images * n;
  const int slot = int(state[2]);
  const double *x = ptr<const double>(a.x), *f = ptr<const double>(a.f);
  const double *x0 = ptr<const double>(a.x_last), *f0 = ptr<const double>(a.f_last);
  double *ds = ptr<double>(a.ds), *df = ptr<double>(a.df);
  double *s = ds + slot * size, *y = df + slot * size;
  double part[3] = {0, 0, 0};
  for (int64_t i = row + team.id; i < row + n; i += Team::size) {
    for (int64_t k = 3 * i; k < 3 * i + 3; ++k) {
      s[k] = x[k] - x0[k];
      y[k] = f[k] - f0[k];
    }
    part[0] += dot(y + 3 * i, y + 3 * i);
    part[1] += dot(s + 3 * i, y + 3 * i);
    part[2] += dot(s + 3 * i, s + 3 * i);
  }
  team.sum(part, 3);  // (waits for the new pair, which every thread reads next)
  if (team.id == 0)
    for (int k = 0; k < 3; ++k) w[3 + k] = part[k];
  for (int j = 0; j < int(a.pairs); ++j) {
    const double *sj = ds + j * size, *yj = df + j * size;
    for (int k = 0; k < 3; ++k) part[k] = 0;
    for (int64_t i = row + team.id; i < row + n; i += Team::size) {
      part[0] += dot(y + 3 * i, yj + 3 * i);
      part[1] += dot(yj + 3 * i, f + 3 * i);
      part[2] += dot(sj + 3 * i, f + 3 * i);
    }
    team.sum(part, 3);
    if (team.id == 0)
      for (int k = 0; k < 3; ++k) w[6 + 3 * j + k] = part[k];
  }
}

// The force on image s: turbomace.neb._local_forces.
template <class Team>
TM_HD inline void project(const BandStepArgs& a, int64_t s, const Team& team) {
  const double* e = ptr<const double>(a.energy);
  const int64_t S = a.images, n = a.atoms;
  const double rise0 = e[s] - (s ? e[s - 1] : a.e_first), rise1 = (s + 1 < S ? e[s + 1] : a.e_last) - e[s];
  const double hi = rise0 > rise1 ? rise0 : rise1, lo = rise0 > rise1 ? rise1 : rise0;
  const double forward = lo > 0 ? 1.0 : hi > 0 ? hi : 0.0, backward = hi < 0 ? 1.0 : lo < 0 ? -lo : 0.0;
  // Only the last maximum can reach the end of this loop. If a previous
  // image ties it, leave the choice to the host's NumPy argsort, as in ASE.
  bool climbs = a.climb, tied = false;
  for (int64_t j = 0; climbs && j < S; ++j) {
    tied = tied || (j < s && e[j] == e[s]);
    climbs = j <= s ? e[j] <= e[s] : e[j] < e[s];
  }

  const auto* fixed = ptr<const unsigned char>(a.fixed);
  const double* F = ptr<const double>(a.forces) + 3 * n * s;
  const auto force = [&](int64_t i, double* f) {
    const bool held = fixed && fixed[n * s + i];
    for (int k = 0; k < 3; ++k) f[k] = held ? 0.0 : F[3 * i + k];
  };
  double sum[5] = {0, 0, 0, 0, 0};  // |before|^2, |after|^2, |t|^2, F.t, uncertain distances
  double before[3], after[3], f[3], t[3];
  for (int64_t i = team.id; i < n; i += Team::size) {
    sum[4] += segments(a, s, i, before, after);
    force(i, f);
    for (int k = 0; k < 3; ++k) t[k] = forward * after[k] + backward * before[k];
    sum[0] += dot(before, before);
    sum[1] += dot(after, after);
    sum[2] += dot(t, t);
    sum[3] += dot(f, t);
  }
  team.sum(sum, 5);
  const double* springs = ptr<const double>(a.springs);
  const double length = std::sqrt(sum[2]), per = length != 0 ? 1.0 / length : 0.0, along = sum[3] * per;
  const double spring = springs[s + 1] * std::sqrt(sum[1]) - springs[s] * std::sqrt(sum[0]);
  const double correction = (climbs ? -2 * along : spring - along) * per;

  double* out = ptr<double>(a.f) + 3 * n * s;
  const double* v = ptr<const double>(a.v) + 3 * n * s;
  double part[3] = {0, 0, 0}, largest = 0;  // f.f, v.f, v.v
  for (int64_t i = team.id; i < n; i += Team::size) {
    segments(a, s, i, before, after);
    force(i, f);
    for (int k = 0; k < 3; ++k) out[3 * i + k] = f[k] += correction * (forward * after[k] + backward * before[k]);
    const double ff = dot(f, f);
    part[0] += ff;
    part[1] += dot(v + 3 * i, f);
    part[2] += dot(v + 3 * i, v + 3 * i);
    largest = worst(largest, ff);
  }
  team.sum(part, 3);
  largest = team.worst(largest);
  double* w = ptr<double>(a.scratch) + (6 + 3 * a.pairs) * s;
  if (team.id == 0) {
    w[0] = part[0];
    w[1] = largest;
    w[2] = sum[4] + int(climbs && tied);
    w[3] = part[1];
    w[4] = part[2];
  }
  if (a.pairs) pair(a, s, team, w);
}

// The sum over the images of value k of their scratch rows
TM_HD inline double total(const BandStepArgs& a, int k) {
  const volatile double* w = ptr<const volatile double>(a.scratch);
  double sum = 0;
  for (int64_t i = 0; i < a.images; ++i) sum += w[(6 + 3 * a.pairs) * i + k];
  return sum;
}

TM_HD inline double largest(const BandStepArgs& a, int k) {
  const volatile double* w = ptr<const volatile double>(a.scratch);
  double v = 0;
  for (int64_t i = 0; i < a.images; ++i) v = worst(v, w[(6 + 3 * a.pairs) * i + k]);
  return v;
}

// FIRE's step size and mixing (ase.optimize.FIRE.step) for the whole band.
// state: dt, a, the downhill steps, whether it has started; then the step v <- v s[4] + f s[5], x <- x + v s[6].
TM_HD inline void fire(const BandStepArgs& a, double ff) {
  const double vf = total(a, 3), vv = total(a, 4);
  double *s = ptr<double>(a.state), keep = 0, pull = 0;
  if (s[3] == 0) {
    s[0] = a.dt;
    s[1] = a.a;
    s[3] = 1;
  } else if (vf > 0) {
    keep = 1 - s[1];
    pull = s[1] / std::sqrt(ff) * std::sqrt(vv);
    if (s[2] > double(a.n_min)) {
      s[0] = s[0] * a.finc < a.dtmax ? s[0] * a.finc : a.dtmax;
      s[1] *= a.fa;
    }
    s[2] += 1;
  } else {
    s[1] = a.astart;
    s[0] *= a.fdec;
    s[2] = 0;
  }
  pull += s[0];
  const double length = s[0] * std::sqrt(keep * keep * vv + 2 * keep * pull * vf + pull * pull * ff);
  s[4] = keep;
  s[5] = pull;
  s[6] = length > a.maxstep ? s[0] * (a.maxstep / length) : s[0];
}

// Gaussian elimination with row pivots of the n rows of m, whose last column becomes the solution
TM_HD inline bool solve(double (*m)[kBandMaxPairs + 1], int n) {
  for (int c = 0; c < n; ++c) {
    int p = c;
    for (int r = c + 1; r < n; ++r)
      if (std::fabs(m[r][c]) > std::fabs(m[p][c])) p = r;
    if (!(std::fabs(m[p][c]) > 0)) return false;
    for (int k = c; k <= n; ++k) {
      const double t = m[c][k];
      m[c][k] = m[p][k];
      m[p][k] = t;
    }
    for (int r = c + 1; r < n; ++r) {
      const double t = m[r][c] / m[c][c];
      for (int k = c; k <= n; ++k) m[r][k] -= t * m[c][k];
    }
  }
  for (int c = n - 1; c >= 0; --c) {
    for (int k = c + 1; k < n; ++k) m[c][n] -= m[c][k] * m[k][n];
    m[c][n] /= m[c][c];
  }
  return true;
}

// The coefficients of Anderson mixing (turbomace.neb.Anderson._advance and _mix).
// state: whether it has started, the stored pairs, the slot of the next one and f.f of the last step; the step as in
// fire(), this step's scale and the last climbing image; from 12 on y_i.y_j of the slots and the coefficient of each.
TM_HD inline void anderson(const BandStepArgs& a, double ff, double (*system)[kBandMaxPairs + 1]) {
  const int m = int(a.pairs);
  double *s = ptr<double>(a.state), *gram = s + 12, *c = gram + m * m;
  const double* e = ptr<const double>(a.energy);
  double peak = -1;
  for (int64_t i = 0; a.climb && i < a.images; ++i)
    if (peak < 0 || !(e[i] < e[int64_t(peak)])) peak = double(i);
  double scale = a.scale;
  int count = int(s[1]);
  if (s[0] != 0) {
    const int slot = int(s[2]);
    const double yy = total(a, 3), sy = total(a, 4), ss = total(a, 5);
    if (yy > 0 && sy < 0) {
      const double fit = -sy / yy;
      scale = fit < 0.01 * a.scale ? 0.01 * a.scale : fit > 2.5 * a.scale ? 2.5 * a.scale : fit;
    }
    if (peak != s[8] || ff > 4 * s[3] || yy <= 1e-26 || ss <= 1e-26) {
      count = 0;
    } else {
      count = count < m ? count + 1 : m;
      s[2] = (slot + 1) % m;
      for (int j = 0; j < m; ++j) gram[m * slot + j] = gram[m * j + slot] = total(a, 6 + 3 * j);
    }
  }
  for (int j = 0; j < m; ++j) c[j] = 0;
  if (count) {
    const int first = int(s[2]) - count + m;  // the oldest pair's slot, modulo m
    double trace = 0, power = ff;
    for (int i = 0; i < count; ++i) {
      const int r = (first + i) % m;
      trace += gram[m * r + r];
      for (int j = 0; j < count; ++j) system[i][j] = gram[m * r + (first + j) % m];
      system[i][count] = -total(a, 7 + 3 * r);
    }
    for (int i = 0; i < count; ++i) system[i][i] += 1e-4 * trace / count;
    const bool solved = solve(system, count);
    double along = 0;
    for (int i = 0; i < count; ++i) {
      const int r = (first + i) % m;
      power += system[i][count] * total(a, 7 + 3 * r);
      along += system[i][count] * total(a, 8 + 3 * r);
    }
    power = along + scale * power;
    if (solved && power > 0 && power <= DBL_MAX)
      for (int i = 0; i < count; ++i) c[(first + i) % m] = system[i][count];
    else
      count = 0;
  }
  s[0] = 1;
  s[1] = count;
  s[3] = ff;
  s[7] = scale;
  s[8] = peak;
}

// After every image: the largest force and the step for the whole band
TM_HD inline void mix(const BandStepArgs& a, double (*system)[kBandMaxPairs + 1]) {
  double* status = ptr<double>(a.status);
  status[0] = std::sqrt(largest(a, 1));
  status[2] = total(a, 2);
  if (a.pairs) anderson(a, total(a, 0), system);
  else fire(a, total(a, 0));
}

// The step of Anderson mixing before its limit, in v
template <class Team>
TM_HD inline void combine(const BandStepArgs& a, int64_t image, const Team& team) {
  const int m = int(a.pairs);
  const int64_t size = 3 * a.images * a.atoms;
  const double *state = ptr<const double>(a.state), *c = state + 12 + m * m;
  const double *x = ptr<const double>(a.x), *f = ptr<const double>(a.f);
  const double *ds = ptr<const double>(a.ds), *df = ptr<const double>(a.df);
  double *v = ptr<double>(a.v), top = 0;
  for (int64_t i = a.atoms * image + team.id; i < a.atoms * (image + 1); i += Team::size) {
    for (int64_t k = 3 * i; k < 3 * i + 3; ++k) {
      double s = 0, g = f[k];
      for (int j = 0; j < m; ++j)
        if (c[j] != 0) {
          s += c[j] * ds[j * size + k];
          g += c[j] * df[j * size + k];
        }
      v[k] = s + state[7] * g;
      ptr<double>(a.x_last)[k] = x[k];
      ptr<double>(a.f_last)[k] = f[k];
    }
    top = worst(top, dot(v + 3 * i, v + 3 * i));
  }
  top = team.worst(top);
  if (team.id == 0) ptr<double>(a.scratch)[(6 + 3 * a.pairs) * image] = top;
}

TM_HD inline void limit(const BandStepArgs& a) {
  double* s = ptr<double>(a.state);
  const double longest = std::sqrt(largest(a, 0));
  s[4] = 1;
  s[5] = 0;
  s[6] = longest > a.maxstep ? a.maxstep / longest : 1;
}

template <class Team>
TM_HD inline void move(const BandStepArgs& a, int64_t s, const Team& team) {
  const double* state = ptr<const double>(a.state);
  const double keep = state[4], pull = state[5], step = state[6];
  const auto* fixed = ptr<const unsigned char>(a.fixed);
  const double *x = ptr<const double>(a.x), *f = ptr<const double>(a.f), *anchor = ptr<const double>(a.anchor);
  double *v = ptr<double>(a.v), *x_new = ptr<double>(a.x_new), largest = 0;
  for (int64_t i = a.atoms * s + team.id; i < a.atoms * (s + 1); i += Team::size) {
    const bool held = fixed && fixed[i];
    double d[3];
    for (int k = 0; k < 3; ++k) {
      const double u = v[3 * i + k] = keep * v[3 * i + k] + pull * f[3 * i + k];
      const double y = x_new[3 * i + k] = held ? x[3 * i + k] : x[3 * i + k] + step * u;
      d[k] = y - anchor[3 * i + k];
    }
    largest = worst(largest, dot(d, d));
  }
  largest = team.worst(largest);
  if (team.id == 0) ptr<double>(a.scratch)[(6 + 3 * a.pairs) * s] = largest;
}

TM_HD inline void finish(const BandStepArgs& a) { ptr<double>(a.status)[1] = 2 * std::sqrt(largest(a, 0)); }

}  // namespace turbomace::band
