#pragma once
// Radial tables as quintic B-splines: the grid search and the coefficients, shared by the host and the CUDA builder.
//
// The cubic tables store four power-basis coefficients per interval and column, and the quintic tables six, although
// neighbouring intervals describe one smooth function. On a uniform grid the same function is a combination of
// B-splines, and an interval's polynomial is fixed by the six coefficients c[i..i+5] around it, five of which the next
// interval uses too. So a table keeps one number per interval and column in fp64, and reads six. In fp32 the
// derivative needs the differences D[i] = c[i+1] - c[i], formed in fp64: two numbers per interval and column.
//
// Grids: every segment of the per-pair grids (nsp segments of length SL) gets its own number of intervals m, as for
// the cubic tables, but one spline needs one spacing. The segments of a table are therefore grouped into runs of
// equal m. A run of M intervals is a complete spline of its own, M + 5 coefficients, that takes the function's exact
// values at its knots and the exact derivative at both ends: across runs the table is C1, as the cubic tables are at
// every knot, and inside a run C4. A segment's rows are found with the same record {1 / h, first row, m} as before.
//
// The coefficients of a run are a fixed linear map (it depends on M alone) of the M + 5 data
//   f(x_0) ... f(x_M), f at the middle of the first interval, f at the middle of the last, h f'(x_0), h f'(x_M)
// (M = 1: f and h f' at the one middle), see solve_map. Both builders apply it as a matrix product.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

// The weights are templates for device code and for vectors of the host. nvcc refuses vectors in functions marked for the
// device, and lets the device call constexpr ones (--expt-relaxed-constexpr).
#if defined(__CUDACC__)
#define TM_BSPLINE_FN constexpr
#elif defined(__HIPCC__)
#define TM_BSPLINE_FN __host__ __device__ inline
#else
#define TM_BSPLINE_FN inline
#endif

namespace turbomace::bspline {

constexpr int kDegree = 5;
constexpr int kOrder = 6;             // coefficients of an interval
constexpr int64_t kMaxRun = 256;      // intervals of a run (a longer stretch of equal segments is split)
constexpr int32_t kMaxPerSeg = 1024;  // intervals of a segment

// The tolerances to build the tables for, in order of preference. An fp64 table is held to a tenth of spline_tol, which
// takes 1.45 times the rows (the error falls as h^6) and is still several times smaller than a cubic table at
// spline_tol: a weak tail near the cutoff repeats an error that is small on the scale of its column over a shell of
// neighbours, so energies gain an order of magnitude. An fp32 table is held to half of it, 1.14 times the rows, which
// leaves room for the rounding of the stored numbers at the default of 1e-7. If that exceeds the memory budget or an
// interval cap, spline_tol itself.
inline std::vector<double> targets(double tol, bool store_float) { return {(store_float ? 0.5 : 0.1) * tol, tol}; }

constexpr double k120 = 1. / 120, k24 = 1. / 24;
// The six B-splines at t in [0, 1] of an interval, and their t derivatives. T: double, or a vector of doubles
template <class T>
TM_BSPLINE_FN void weights(const T& t, T* b) {
  const T u = 1 - t, t2 = t * t, u2 = u * u;
  b[0] = u2 * u2 * u * k120;
  b[1] = (26 + t * (-50 + t * (20 + t * (20 + t * (-20 + t * 5))))) * k120;
  b[2] = (66 + t2 * (-60 + t2 * (30 - 10 * t))) * k120;
  b[3] = (26 + t * (50 + t * (20 + t * (-20 + t * (-20 + t * 10))))) * k120;
  b[4] = (1 + t * (5 + t * (10 + t * (10 + t * (5 - t * 5))))) * k120;
  b[5] = t2 * t2 * t * k120;
}
// The derivative as a combination of the differences D[0..4]: the quartic B-splines
template <class T>
TM_BSPLINE_FN void slope_weights(const T& t, T* q) {
  const T u = 1 - t, t2 = t * t, u2 = u * u;
  q[0] = u2 * u2 * k24;
  q[1] = (11 + t * (-12 + t * (-6 + t * (12 - 4 * t)))) * k24;
  q[2] = (11 + t * (12 + t * (-6 + t * (-12 + 6 * t)))) * k24;
  q[3] = (1 + t * (4 + t * (6 + t * (4 - 4 * t)))) * k24;
  q[4] = t2 * t2 * k24;
}
template <class T>
TM_BSPLINE_FN void derivative_weights(const T& t, T* b) {
  T q[5];
  slope_weights(t, q);
  b[0] = -q[0];
  for (int k = 1; k < 5; ++k) b[k] = q[k - 1] - q[k];
  b[5] = q[4];
}
// The value as c[2] + sum_k w[k] D[k]
template <class T>
TM_BSPLINE_FN void value_weights(const T& t, T* w) {
  T b[6];
  weights(t, b);
  w[0] = -b[0];
  w[1] = -(b[0] + b[1]);
  w[2] = b[3] + b[4] + b[5];
  w[3] = b[4] + b[5];
  w[4] = b[5];
}

// A run of a table: segments [s0, s1) of pair pi, m intervals each. rows() coefficients.
struct Run {
  int64_t pi = 0;
  int s0 = 0, s1 = 0;
  int32_t m = 1;
  int64_t row0 = 0;  // the run's first row in the table (final grids only)
  int64_t intervals() const { return int64_t(s1 - s0) * m; }
  int64_t rows() const { return intervals() + kDegree; }
};

// The map from a run's data to its coefficients, [M + 5][M + 5] row-major: the inverse of the interpolation conditions
inline std::vector<double> solve_map(int64_t M) {
  const int64_t n = M + kDegree;
  std::vector<double> A(size_t(n * n), 0.0), X(size_t(n * n), 0.0);
  auto a = [&](int64_t i, int64_t j) -> double& { return A[size_t(i * n + j)]; };
  double b[6];
  for (int64_t k = 0; k < M; ++k) {
    weights(0.0, b);
    for (int j = 0; j < 6; ++j) a(k, k + j) = b[j];
  }
  weights(1.0, b);
  for (int j = 0; j < 6; ++j) a(M, M - 1 + j) = b[j];
  weights(0.5, b);
  for (int j = 0; j < 6; ++j) a(M + 1, j) = b[j];
  if (M == 1) derivative_weights(0.5, b);
  for (int j = 0; j < 6; ++j) a(M + 2, M - 1 + j) = b[j];
  derivative_weights(0.0, b);
  for (int j = 0; j < 6; ++j) a(M + 3, j) = b[j];
  derivative_weights(1.0, b);
  for (int j = 0; j < 6; ++j) a(M + 4, M - 1 + j) = b[j];
  for (int64_t i = 0; i < n; ++i) X[size_t(i * n + i)] = 1;
  for (int64_t c = 0; c < n; ++c) {  // Gauss-Jordan with partial pivoting; the conditions are nonsingular
    int64_t p = c;
    for (int64_t i = c + 1; i < n; ++i)
      if (std::abs(a(i, c)) > std::abs(a(p, c))) p = i;
    if (p != c) {
      std::swap_ranges(&A[size_t(c * n)], &A[size_t(c * n)] + n, &A[size_t(p * n)]);
      std::swap_ranges(&X[size_t(c * n)], &X[size_t(c * n)] + n, &X[size_t(p * n)]);
    }
    const double inv = 1 / a(c, c);
    if (!std::isfinite(inv)) throw std::logic_error("radial B-spline: singular interpolation conditions");
    for (int64_t j = c; j < n; ++j) A[size_t(c * n + j)] *= inv;
    for (int64_t j = 0; j < n; ++j) X[size_t(c * n + j)] *= inv;
    for (int64_t i = 0; i < n; ++i) {
      if (i == c) continue;
      const double f = a(i, c);
      if (f == 0) continue;
      const double *Ac = &A[size_t(c * n)], *Xc = &X[size_t(c * n)];
      double *Ai = &A[size_t(i * n)], *Xi = &X[size_t(i * n)];
      for (int64_t j = c; j < n; ++j) Ai[j] -= f * Ac[j];
      for (int64_t j = 0; j < n; ++j) Xi[j] -= f * Xc[j];
    }
  }
  return X;
}

// Where a run's data are taken: distances relative to its start in units of h, values first, then the two derivatives
inline std::vector<double> data_points(int64_t M) {
  std::vector<double> x;
  for (int64_t k = 0; k <= M; ++k) x.push_back(double(k));
  x.push_back(0.5);
  x.push_back(double(M) - 0.5);
  x.push_back(0);
  x.push_back(double(M));
  return x;
}
// data row k is a derivative (times h), not a value
inline bool data_is_slope(int64_t M, int64_t k) { return k >= M + 3 || (M == 1 && k == M + 2); }

// Test points of a segment with m intervals: (interval, t). The errors of the spline and of its derivative follow the
// Bernoulli polynomials B_6(t) - B_6 and B_5(t), largest at t = 1/2 and near 0.24 and 0.76.
inline std::vector<std::pair<int32_t, double>> test_points(int32_t m) {
  std::vector<std::pair<int32_t, double>> p;
  constexpr int32_t kSample = 32;
  const int32_t stride = std::max<int32_t>(1, m / kSample);
  for (int32_t k = 0; k < m; k = k == m - 1 ? m : std::min(k + stride, m - 1)) {
    if (m <= 2) p.push_back({k, 0.09});
    p.push_back({k, 0.24});
    p.push_back({k, 0.5});
    p.push_back({k, 0.76});
    if (m <= 2) p.push_back({k, 0.91});
  }
  return p;
}

// The interval counts tried for a segment
inline int32_t next_count(int32_t m) {
  if (m < 8) return m + 1;
  int32_t p = 8;
  while (p * 2 <= m) p *= 2;
  return m + p / 4;
}

// The most rows that a run of a pair with NS segments takes: its data and the test points of all its segments
inline int64_t most_run_rows(int NS) {
  int64_t most = 0;
  for (int32_t m = 1; m <= kMaxPerSeg; m = next_count(m))
    most = std::max(most, std::clamp<int64_t>(kMaxRun / m, 1, NS) * (m + int64_t(test_points(m).size())) + kDegree);
  return most;
}

// The interval count tried after an error e (above tol) with m intervals. The error falls as m^-6 for values and as m^-5
// for slopes once the grid resolves the function, and more slowly before, so counts below 0.9 m (e / tol)^(1 / 5.5) are
// skipped. above: the same count follows from every error between it and e.
inline int32_t next_after(int32_t m, double e, double tol, double& above) {
  int32_t n = next_count(m);
  above = tol;
  while (n < kMaxPerSeg) {
    const double least = tol * std::pow(n / (0.9 * m), 5.5);
    if (!(e > least)) break;
    above = std::max(tol, least);
    n = next_count(n);
  }
  return n;
}

// Group one pair's segments into runs: every segment gets at least the intervals it needs, a run costs kDegree extra
// rows, and the total is the smallest possible. need[s] = 0: segment s is not stored (it ends a run).
inline void group_runs(int64_t pi, const int32_t* need, int NS, std::vector<Run>& out) {
  constexpr int64_t kInf = int64_t(1) << 60;
  std::vector<int64_t> best(size_t(NS + 1), kInf);
  std::vector<std::pair<int, int32_t>> from(size_t(NS + 1), {-1, 0});
  best[0] = 0;
  for (int i = 0; i < NS; ++i) {
    if (best[size_t(i)] >= kInf) continue;
    if (!need[i]) {
      if (best[size_t(i)] < best[size_t(i + 1)]) {
        best[size_t(i + 1)] = best[size_t(i)];
        from[size_t(i + 1)] = {i, 0};
      }
      continue;
    }
    int32_t m = 0;
    for (int j = i + 1; j <= NS && need[j - 1]; ++j) {
      m = std::max(m, need[j - 1]);
      const int64_t M = int64_t(j - i) * m;
      if (M > kMaxRun && j > i + 1) break;
      const int64_t v = best[size_t(i)] + M + kDegree;
      if (v < best[size_t(j)]) {
        best[size_t(j)] = v;
        from[size_t(j)] = {i, m};
      }
    }
  }
  const size_t first = out.size();
  for (int j = NS; j > 0;) {
    const auto [i, m] = from[size_t(j)];
    if (m) {
      Run r;
      r.pi = pi;
      r.s0 = i;
      r.s1 = j;
      r.m = m;
      out.push_back(r);
    }
    j = i;
  }
  std::reverse(out.begin() + int64_t(first), out.end());
}

// The largest error of a segment relative to the column scale, its column, and the same error before that division
struct SegmentError {
  double e = 0, raw = 0;
  int32_t col = 0;
};
// An error above the tolerance, and the smallest relative error that leads to the same next step
struct Miss {
  double raw;
  int32_t col;
  double above;
};

// The grids of P pairs on NS segments. err(runs, e): the largest error of each segment of each run, e[k] for the k-th
// segment in the order of the runs. used[P * NS]: segments to store (empty: all); checked(s): the accuracy of segment s
// matters (its distances reach spline_rmin). Returns the final runs with their rows assigned, or none when a segment
// would need more than kMaxPerSeg intervals; misses[pi]: every error above the tolerance on the way. err must give a run
// the same errors whichever other runs it comes with.
template <class Err, class Checked>
std::vector<Run> choose_grids(int64_t P, int NS, double tol, const std::vector<uint8_t>& used, Checked&& checked,
                              Err&& err, std::vector<std::vector<Miss>>& misses) {
  std::vector<int32_t> need(size_t(P * NS), 0);
  std::vector<uint8_t> open(size_t(P * NS), 0);
  for (int64_t gs = 0; gs < P * NS; ++gs) {
    if (!used.empty() && !used[size_t(gs)]) continue;
    need[size_t(gs)] = 1;
    open[size_t(gs)] = checked(int(gs % NS));
  }
  std::vector<SegmentError> e;
  misses.assign(size_t(P), {});
  std::vector<Run> runs;
  std::vector<int32_t> next(size_t(P * NS), 1);  // the interval count an open segment tries next
  // one spacing after another on the segments that still miss the tolerance, each stretch of them as one spline
  for (int32_t m = 1; m <= kMaxPerSeg; m = next_count(m)) {
    runs.clear();
    for (int64_t pi = 0; pi < P; ++pi)
      for (int s = 0; s < NS;) {
        if (!open[size_t(pi * NS + s)] || next[size_t(pi * NS + s)] != m) {
          ++s;
          continue;
        }
        const int most = int(std::max<int64_t>(1, kMaxRun / m));
        int j = s + 1;
        while (j < NS && j - s < most && open[size_t(pi * NS + j)] && next[size_t(pi * NS + j)] == m) ++j;
        Run r;
        r.pi = pi;
        r.s0 = s;
        r.s1 = j;
        r.m = m;
        runs.push_back(r);
        s = j;
      }
    if (runs.empty()) continue;
    err(runs, e);
    size_t k = 0;
    for (const Run& r : runs)
      for (int s = r.s0; s < r.s1; ++s, ++k) {
        const size_t gs = size_t(r.pi * NS + s);
        need[gs] = m;
        if (e[k].e <= tol) {
          open[gs] = 0;
          continue;
        }
        if (!std::isfinite(e[k].e)) throw std::runtime_error("radial B-spline: nonfinite radial function");
        double above = tol;
        next[gs] = next_after(m, e[k].e, tol, above);
        misses[size_t(r.pi)].push_back({e[k].raw, e[k].col, above});
      }
  }
  if (std::any_of(open.begin(), open.end(), [](uint8_t o) { return o != 0; })) return {};
  // the runs of the tables; a segment that misses the tolerance in its final run gets more intervals
  std::vector<uint8_t> stale(size_t(P), 1);
  std::vector<std::vector<Run>> of(static_cast<size_t>(P));
  for (int round = 0;; ++round) {
    runs.clear();
    for (int64_t pi = 0; pi < P; ++pi) {
      if (!stale[size_t(pi)]) continue;
      std::vector<Run> last = std::move(of[size_t(pi)]);
      of[size_t(pi)].clear();
      group_runs(pi, &need[size_t(pi * NS)], NS, of[size_t(pi)]);
      // a run of the round before passed, or its segments would need more intervals now
      for (const Run& r : of[size_t(pi)])
        if (std::none_of(last.begin(), last.end(),
                         [&](const Run& q) { return q.s0 == r.s0 && q.s1 == r.s1 && q.m == r.m; }))
          runs.push_back(r);
    }
    if (runs.empty()) break;
    err(runs, e);
    std::fill(stale.begin(), stale.end(), uint8_t(0));
    size_t k = 0;
    for (const Run& r : runs)
      for (int s = r.s0; s < r.s1; ++s, ++k) {
        if (!checked(s) || e[k].e <= tol) continue;
        misses[size_t(r.pi)].push_back({e[k].raw, e[k].col, tol});
        int32_t& n = need[size_t(r.pi * NS + s)];
        n = next_count(std::max(n, r.m));
        if (n > kMaxPerSeg) return {};
        stale[size_t(r.pi)] = 1;
      }
    if (round == 15 && std::any_of(stale.begin(), stale.end(), [](uint8_t o) { return o != 0; })) return {};
  }
  runs.clear();
  int64_t row = 0;
  for (int64_t pi = 0; pi < P; ++pi) {
    for (Run r : of[size_t(pi)]) {
      r.row0 = row;
      row += r.rows();
      runs.push_back(r);
    }
  }
  return runs;
}

// What a build leaves for the next one: the grid of every pair, and what it depended on.
struct PairTable {
  std::pair<int64_t, int64_t> key;  // RadialOp::assign_pairs
  std::vector<Run> runs;            // row0 in the table
  std::vector<Miss> misses;         // of the search
  std::vector<double> columns;      // the pair's largest |R| per column
  std::vector<double> stored;       // the largest error of its stored rows per column
  int64_t from = -1;                // the pair of the previous build with the same rows
  int64_t row0() const { return runs.front().row0; }
  int64_t rows() const { return runs.back().row0 + runs.back().rows() - row0(); }
};
struct Build {
  double tol = 0, rmin = 0;
  int NS = 0;
  int64_t n_out = 0, pitch = 0, stride = 0;
  std::vector<PairTable> pairs;
  bool like(const Build& b) const {
    return tol == b.tol && rmin == b.rmin && NS == b.NS && n_out == b.n_out && pitch == b.pitch && stride == b.stride;
  }
};

// The scale that errors are relative to: each column's largest |R| over the pairs, at least 1e-6 of the largest
inline std::vector<double> column_scale(const std::vector<PairTable>& pairs, int64_t n_out) {
  std::vector<double> scale(size_t(n_out), 0.0);
  for (const PairTable& t : pairs)
    for (size_t c = 0; c < scale.size(); ++c) scale[c] = std::max(scale[c], t.columns[c]);
  double most = 0;
  for (double v : scale) most = std::max(most, v);
  for (double& v : scale) v = std::max(v, 1e-6 * most);
  return scale;
}

// The grids of a build. now holds its settings, before the previous build. columns(list, now.pairs) gives the column
// maxima of the pairs in list, err(runs, scale, e) the errors with that column scale, runs with the pairs' numbers.
// A pair keeps its rows (from) when every decision of its search stays the same. Where no column's scale has become
// smaller, an error within the tolerance stays within it, and a miss is checked in the column that caused it: its
// error may fall, but not so far that another interval count would follow. Without some of the elements a scale can
// become smaller, and every pair is searched again: a build records its misses, not the errors that were in tolerance.
// The result is therefore the one of a build from nothing. False when a segment needs too many intervals.
template <class Columns, class Err, class Checked>
bool plan(Build& now, const Build& before, const std::vector<std::pair<int64_t, int64_t>>& keys, Columns&& columns,
          Checked&& checked, Err&& err, std::vector<double>& scale) {
  const size_t P = keys.size();
  now.pairs.assign(P, {});
  std::map<std::pair<int64_t, int64_t>, int64_t> have;
  if (now.like(before))
    for (size_t k = 0; k < before.pairs.size(); ++k) have[before.pairs[k].key] = int64_t(k);
  std::vector<int64_t> list;
  for (size_t k = 0; k < P; ++k) {
    PairTable& t = now.pairs[k];
    t.key = keys[k];
    const auto it = have.find(keys[k]);
    if (it == have.end()) {
      list.push_back(int64_t(k));
      continue;
    }
    t.from = it->second;
    t.columns = before.pairs[size_t(t.from)].columns;
  }
  if (!list.empty()) columns(list, now.pairs);
  scale = column_scale(now.pairs, now.n_out);
  bool keep = !have.empty();
  if (keep) {
    const std::vector<double> old = column_scale(before.pairs, now.n_out);
    for (size_t c = 0; c < scale.size(); ++c) keep = keep && scale[c] >= old[c];
  }
  list.clear();
  for (size_t k = 0; k < P; ++k) {
    PairTable& t = now.pairs[k];
    if (t.from >= 0) {
      const PairTable& old = before.pairs[size_t(t.from)];
      if (keep && std::all_of(old.misses.begin(), old.misses.end(),
                              [&](const Miss& m) { return m.raw / scale[size_t(m.col)] > m.above; })) {
        t.runs = old.runs;
        t.misses = old.misses;
        t.stored = old.stored;
        continue;
      }
      t.from = -1;
    }
    list.push_back(int64_t(k));
  }
  if (!list.empty()) {
    std::vector<std::vector<Miss>> misses;
    std::vector<Run> renamed;
    const std::vector<Run> runs = choose_grids(
        int64_t(list.size()), now.NS, now.tol, {}, checked,
        [&](const std::vector<Run>& r, std::vector<SegmentError>& e) {
          renamed = r;
          for (Run& q : renamed) q.pi = list[size_t(q.pi)];
          err(renamed, scale, e);
        },
        misses);
    if (runs.empty()) return false;
    for (const Run& r : runs) now.pairs[size_t(list[size_t(r.pi)])].runs.push_back(r);
    for (size_t k = 0; k < list.size(); ++k) now.pairs[size_t(list[k])].misses = std::move(misses[k]);
  }
  int64_t row = 0;
  for (size_t k = 0; k < P; ++k)
    for (Run& r : now.pairs[k].runs) {
      r.pi = int64_t(k);
      r.row0 = row;
      row += r.rows();
    }
  return true;
}

// The largest error of the stored tables relative to the column scale
inline double stored_error(const Build& b, const std::vector<double>& scale) {
  double e = 0;
  for (const PairTable& t : b.pairs)
    for (size_t c = 0; c < scale.size(); ++c) e = std::max(e, t.stored[c] / scale[c]);
  return e;
}

// solve_map by interval count, computed once per count
struct Maps {
  std::map<int64_t, std::vector<double>> of;
  const std::vector<double>& get(int64_t M) {
    auto it = of.find(M);
    if (it == of.end()) it = of.emplace(M, solve_map(M)).first;
    return it->second;
  }
};

}  // namespace turbomace::bspline
