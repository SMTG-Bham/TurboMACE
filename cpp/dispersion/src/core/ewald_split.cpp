#include "ewald_split.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "vanderfast/error.hpp"

namespace vanderfast {

namespace {

constexpr double kPi = 3.141592653589793;

using V = std::array<double, 3>;

V cross(const V& a, const V& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot(const V& a, const V& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V row(const std::array<double, 9>& cell, std::size_t k) { return {cell[3 * k], cell[3 * k + 1], cell[3 * k + 2]}; }

struct Column {
  int n1, n2, centre, last;  // m = 0 .. last
};

}  // namespace

EwaldSplit split_ewald(const EwaldSetup& setup, const std::array<double, 9>& cell, double cutoff, double reach,
                       double wave_reach) {
  EwaldSplit out;
  out.cutoff = cutoff;
  out.beta = reach / cutoff;
  const double a2 = setup.alpha * setup.alpha, b2 = out.beta * out.beta;
  out.constant = kPi / setup.volume * (1.0 / a2 - 1.0 / b2);
  const V r0 = row(cell, 0), r1 = row(cell, 1), r2 = row(cell, 2);
  const double volume = dot(r0, cross(r1, r2));
  out.axis = {cross(r1, r2), cross(r2, r0), cross(r0, r1)};
  for (V& a : out.axis) {
    for (double& c : a) c /= volume;
  }
  V g[3];
  for (std::size_t k = 0; k < 3; ++k) g[k] = {2 * kPi * out.axis[k][0], 2 * kPi * out.axis[k][1], 2 * kPi * out.axis[k][2]};
  const double top = 2.0 * out.beta * wave_reach;
  const double top2 = top * top;
  // |n_k| <= G_max |a_k| / 2 pi
  const int n1_last = static_cast<int>(top * std::sqrt(dot(r0, r0)) / (2 * kPi));
  const int n2_last = static_cast<int>(top * std::sqrt(dot(r1, r1)) / (2 * kPi));
  const double g33 = dot(g[2], g[2]);
  std::vector<Column> columns;
  for (int n1 = 0; n1 <= n1_last; ++n1) {
    for (int n2 = n1 == 0 ? 0 : -n2_last; n2 <= n2_last; ++n2) {
      const V p{n1 * g[0][0] + n2 * g[1][0], n1 * g[0][1] + n2 * g[1][1], n1 * g[0][2] + n2 * g[1][2]};
      const double middle = -dot(p, g[2]) / g33;
      const double rest = top2 - dot(p, p) + middle * middle * g33;
      if (rest < 0.0) continue;
      const int centre = static_cast<int>(std::lround(middle));
      const int last = static_cast<int>(std::floor(std::sqrt(rest / g33) + std::fabs(middle - centre)));
      columns.push_back({n1, n2, centre, last});
    }
  }
  std::stable_sort(columns.begin(), columns.end(), [](const Column& a, const Column& b) { return a.last > b.last; });
  const std::size_t n_columns = columns.size();
  if (n_columns % 2 != 0) columns.push_back({0, 0, 0, 0});

  // Columns are in order of their lengths, so the first of a pair is the longer one. Runs of equally many units share jobs.
  for (std::size_t c = 0; c < columns.size(); c += 2) {
    const int units = columns[c].last / 2 + 1;
    for (int u = 0; u < units; u += kWaveUnits) {
      const Column &one = columns[c], &two = columns[c + 1];
      const bool lone = c + 1 == n_columns;
      out.pairs.push_back({{one.n1, two.n1}, {one.n2, two.n2}, {one.centre, two.centre}, 2 * u, std::min(kWaveUnits, units - u), 0,
                           lone ? 1 : 0});
    }
  }
  std::stable_sort(out.pairs.begin(), out.pairs.end(), [](const WavePair& a, const WavePair& b) { return a.units > b.units; });
  int base = 0;
  for (std::size_t p = 0; p < out.pairs.size(); ++p) {
    WavePair& pair = out.pairs[p];
    pair.base = base;
    base += 4 * pair.units;
    const bool join = p > 0 && out.pairs[p - 1].units == pair.units && out.jobs.back().pairs < kWaveJobPairs &&
                      (out.jobs.back().pairs + 1) * pair.units <= kWaveJobUnits;
    if (join) {
      out.jobs.back().pairs += 1;
    } else {
      out.jobs.push_back({static_cast<int>(p), 1});
    }
  }
  out.weight.assign(2 * static_cast<std::size_t>(base), 0.0);
  out.stress.assign(2 * static_cast<std::size_t>(base), 0.0);
  const double fac = 4 * kPi / setup.volume;
  for (const WavePair& pair : out.pairs) {
    for (int column = 0; column < (pair.lone != 0 ? 1 : 2); ++column) {
      const int n1 = pair.n1[column], n2 = pair.n2[column];
      for (int m = pair.first; m < pair.first + 2 * pair.units; ++m) {
        double w[2] = {0.0, 0.0}, s[2] = {0.0, 0.0};
        for (int side = 0; side < 2; ++side) {
          const int n3 = pair.centre[column] + (side == 0 ? m : -m);
          if (side == 1 && (m == 0 || (n1 == 0 && n2 == 0))) continue;
          if (n1 == 0 && n2 == 0 && n3 == 0) continue;
          const V v{n1 * g[0][0] + n2 * g[1][0] + n3 * g[2][0], n1 * g[0][1] + n2 * g[1][1] + n3 * g[2][1],
                    n1 * g[0][2] + n2 * g[1][2] + n3 * g[2][2]};
          const double v2 = dot(v, v);
          if (v2 > top2) continue;
          const double eb = fac * std::exp(-0.25 * v2 / b2) / v2;
          const bool inside = std::max({std::abs(n1), std::abs(n2), std::abs(n3)}) <= 2;
          const double ea = inside ? 0.0 : fac * std::exp(-0.25 * v2 / a2) / v2;
          w[side] = 2.0 * (eb - ea);
          s[side] = 2.0 * (eb * (2.0 / v2 + 0.5 / b2) - ea * (2.0 / v2 + 0.5 / a2));
          out.weight_sum += w[side];
          const double voigt[6] = {v[0] * v[0], v[1] * v[1], v[2] * v[2], v[1] * v[2], v[0] * v[2], v[0] * v[1]};
          for (std::size_t c = 0; c < 6; ++c) out.strain_sum[c] += s[side] * voigt[c] - (c < 3 ? w[side] : 0.0);
          out.waves += 1;
          const int step[3] = {n1, std::abs(n2), std::max(std::abs(pair.centre[column]), m)};
          for (std::size_t k = 0; k < 3; ++k) out.steps[k] = std::max(out.steps[k], step[k]);
        }
        const int unit = (m - pair.first) / 2, k = (m - pair.first) % 2;
        const std::size_t slot = static_cast<std::size_t>(pair.base + 4 * unit + 2 * k + column);
        out.weight[2 * slot] = w[0] + w[1];
        out.weight[2 * slot + 1] = w[0] - w[1];
        out.stress[2 * slot] = s[0];
        out.stress[2 * slot + 1] = s[1];
      }
    }
  }
  // Every step that a run touches is in the tables.
  for (const WavePair& pair : out.pairs) out.steps[2] = std::max(out.steps[2], pair.first + 2 * pair.units - 1);
  for (const Column& c : columns) {
    out.steps[0] = std::max(out.steps[0], c.n1);
    out.steps[1] = std::max(out.steps[1], std::abs(c.n2));
    out.steps[2] = std::max(out.steps[2], std::abs(c.centre));
  }
  return out;
}

double upstream_tail(const std::array<double, 9>& cell, double alpha) {
  const V a[3] = {row(cell, 0), row(cell, 1), row(cell, 2)};
  auto lattice = [&](int i, int j, int k) {
    return V{i * a[0][0] + j * a[1][0] + k * a[2][0], i * a[0][1] + j * a[1][1] + k * a[2][1],
             i * a[0][2] + j * a[1][2] + k * a[2][2]};
  };
  // The nearest image of a pair lies in the half spaces v.t <= |t|^2 / 2 of the 26 neighbouring lattice vectors, so the image
  // T of it is at least (T.t - |t|^2 / 2) / |t| away.
  double total = 0.0;
  constexpr int last = 4;
  for (int i = -last; i <= last; ++i) {
    for (int j = -last; j <= last; ++j) {
      for (int k = -last; k <= last; ++k) {
        if (std::max({std::abs(i), std::abs(j), std::abs(k)}) <= 2) continue;
        const V image = lattice(i, j, k);
        double distance = 1e-3;
        for (int l = -1; l <= 1; ++l) {
          for (int m = -1; m <= 1; ++m) {
            for (int n = -1; n <= 1; ++n) {
              if (l == 0 && m == 0 && n == 0) continue;
              const V t = lattice(l, m, n);
              const double t2 = dot(t, t);
              distance = std::max(distance, (dot(image, t) - 0.5 * t2) / std::sqrt(t2));
            }
          }
        }
        total += std::erfc(alpha * distance) / distance;
      }
    }
  }
  return total;
}

}  // namespace vanderfast
