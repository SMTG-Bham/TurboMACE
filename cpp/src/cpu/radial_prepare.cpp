// Host spline preparation is compiled by the C++ compiler, including in HIP builds.
// Keep OpenMP out of HIP translation units when the host compiler uses a different runtime.
#include "radial_host.hpp"

#include <array>
#include <atomic>
#include <map>
#include <string>

#ifdef __linux__
#include <sys/mman.h>  // madvise: the old rows of an incremental rebuild go back page by page
#endif

#ifdef TM_HIP_HOST_TABLES
#include <cblas.h>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#endif

namespace turbomace {

#ifdef TM_HIP_HOST_TABLES
namespace {
// LibSci 25.09's overlapping host DGEMMs fault with private, valid buffers.
// Guard only cold HIP table evaluation, across both engines and OMP workers.
// Inspect the resolved symbol, not BLA_VENDOR or an unrelated loaded library.
// Static/unknown providers and other backends keep their existing path.
bool libsci_host_tables() {
  static const bool required = [] {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void*>(&cblas_dgemm), &info) || !info.dli_fname) return false;
    const char* slash = std::strrchr(info.dli_fname, '/');
    const char* name = slash ? slash + 1 : info.dli_fname;
    return std::strncmp(name, "libsci", 6) == 0 && (name[6] == '_' || name[6] == '.');
  }();
  return required;
}
std::mutex libsci_table_mutex;
}  // namespace
#endif

TM_PREC_BEGIN

namespace {
// worst[c] = max(worst[c], |v - y[c]|, 0.1 |dv - d[c]|) over the columns, where (v, dv) = poly(c) is a cubic's value and
// derivative. The derivative counts over a length of 0.1 A. False when a difference is not finite: the sum of its
// products with zero is then NaN, which a maximum would lose.
template <class Poly>
inline bool add_errors(int64_t n, const double* __restrict y, const double* __restrict d, double* __restrict worst,
                       const Poly poly) {
  double odd = 0;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp simd reduction(+ : odd)
#endif
  for (int64_t c = 0; c < n; ++c) {
    double v, dv;
    poly(c, v, dv);
    const double e1 = std::abs(v - y[c]), e2 = std::abs(0.1 * (dv - d[c]));
    odd += 0 * (e1 + e2);
    const double e = e1 > e2 ? e1 : e2;
    worst[c] = worst[c] > e ? worst[c] : e;
  }
  return odd == 0;
}
}  // namespace

void RadialOp::assign_pairs(const std::vector<int32_t>& pres, std::vector<std::pair<int, int>>& pairs,
                            std::vector<std::pair<int64_t, int64_t>>& keys) {
  pairs.clear();
  keys.clear();
  pair_table.assign(size_t(n_el) * n_el, -1);
  if (pair_dependent) {  // ordered (sender, receiver) pairs
    for (size_t i = 0; i < pres.size(); ++i)
      for (size_t j = 0; j < pres.size(); ++j) {
        pair_table[pres[i] * n_el + pres[j]] = int32_t(pairs.size());
        pairs.push_back({pres[i], pres[j]});
        keys.push_back({pres[i], pres[j]});
      }
  } else if (transform == TRANSFORM_NONE) {
    pairs.push_back({pres.empty() ? 0 : pres[0], pres.empty() ? 0 : pres[0]});
    keys.push_back({0, -2});
    std::fill(pair_table.begin(), pair_table.end(), 0);
  } else {
    const std::vector<int32_t> source = pair_source(n_el);
    for (size_t i = 0; i < pres.size(); ++i)
      for (size_t j = i; j < pres.size(); ++j) {
        const int32_t from = source[size_t(pres[i]) * n_el + pres[j]];
        const int a = from / n_el, b = from % n_el;
        int32_t id = pair_table[size_t(from)];
        if (id < 0) {
          id = int32_t(pairs.size());
          pairs.push_back({a, b});
          keys.push_back({a, b});
          pair_table[size_t(from)] = pair_table[size_t(b) * n_el + a] = id;
        }
        pair_table[pres[i] * n_el + pres[j]] = id;
        pair_table[pres[j] * n_el + pres[i]] = id;  // symmetric transform
      }
  }
}

void RadialOp::prepare_tables(int n_elements, const Options& opt, const std::vector<int32_t>& present,
                             double& last_err, bool store_float, bool pair_grid, bool incremental, bool hi_float,
                             bool pack_rows, const Graph* reach, bool quintic, bool stop_over_budget) {
  partial_grid = false;
  // hi_float (the packed fp64 CPU table): C and D are rounded to float, A and B stay double; the grid search
  // and the stored-table error include that rounding
  hi_float = hi_float && !store_float && !quintic;
  hi_float_used = false;
  // pack_rows: the fill writes the packed rows (RadialOp::packed) itself, so the double table never exists
  const bool fill_packed = std::is_same_v<real, double> && pack_rows && hi_float;
  const bool fill_floats = store_float && bool(float_buffer);  // the rows go to the caller's float buffer
  struct {
    int n_elements;
    const Options& opt;
    const std::vector<int32_t>& present;
  } eng{n_elements, opt, present};
  n_el = eng.n_elements;
  use_spline = eng.opt.spline;
  fallback_notice.clear();
  accuracy_notice.clear();
  storage_notice.clear();
  if (!use_spline) {
    table_cache.valid = false;
    return;
  }
  std::vector<std::pair<int, int>> pairs;
  std::vector<std::pair<int64_t, int64_t>> keys;  // identity of each table, for the reuse of an earlier build
  assign_pairs(eng.present, pairs, keys);
  const int64_t P = int64_t(pairs.size());
  // the quintic needs few intervals, so a single table also gains from the finer per-pair segments
  per_pair = pair_grid && (P > 1 || quintic);
  const int nk = quintic ? 6 : 4;  // coefficients per column and interval
  const bool fine_steps = per_pair && env_on("TM_GRID_STEPS");
  const int64_t NG = per_pair ? P : 1;  // grids: one per table, or one shared
  // TM_PROFILE: phase times of the table build on stderr (model load / first call setup cost)
  const bool prof = turbomace::env_flag("TM_PROFILE");
  using clk = std::chrono::steady_clock;
  const auto t_start = clk::now();
  if (prof) turbomace::prof_mark("spline tables begin");
  auto ms_since = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
  seg_len = cut_rmax / kSeg;
  inv_seg_len = 1 / seg_len;
  nsp = per_pair ? pair_segments() : kSeg;
  const int NS = nsp;                    // segments of the grids being built
  const double SL = cut_rmax / NS;
  pseg_len = SL;
  inv_pseg_len = 1 / SL;
  const int32_t n_start = per_pair ? std::max(1, 4 * kSeg / NS) : 4;  // the shared grid's spacing
  // column scale: max |R| over the physical range, per column
  std::vector<double> colmax(n_out, double(0));
  const double rmin = eng.opt.spline_rmin;
  // The table build evaluates the MLP in batches (exact_rows, GEMMs per layer) instead of one
  // distance at a time. TM_TABLE_BATCH=0 keeps the per-distance evaluation (A/B).
  static const bool batched = env_on("TM_TABLE_BATCH");
  // value and d/dr of n distances for pair (s, t): rows of Y/D [n, n_out]
  auto eval_rows = [&](int64_t n, const double* rr, int s, int t, double* Y, double* D, RexBuf<double>& buf) {
    if (batched) {
#ifdef TM_HIP_HOST_TABLES
      std::unique_lock<std::mutex> lock(libsci_table_mutex, std::defer_lock);
      if (libsci_host_tables()) lock.lock();
#endif
      const int32_t ps = s, pt = t;
      exact_rows<double>(n, rr, &ps, &pt, 0, Y, n_out, D, n_out, buf);
    } else {
      for (int64_t i = 0; i < n; ++i) exact(rr[i], s, t, Y + i * n_out, D ? D + i * n_out : nullptr);
    }
  };
  auto knot_r = [&](double r) { return std::min<double>(std::max<double>(r, 1e-4), cut_rmax * (1 - 1e-12)); };
  // Reuse of the earlier build (TM_TABLE_INCR=0 disables): the tables of pairs the engine already had keep
  // their grids and rows when everything the search reads is the same. A pair's grid depends only on its own MLP
  // values and on the column scale colmax, so a larger element set changes it only through colmax.
  static const bool incr_env = env_on("TM_TABLE_INCR");
  const bool want_incr = incremental && incr_env && per_pair;
  std::vector<int64_t> old_of(size_t(P), -1);  // index of the table's entry in table_cache, or -1: build it
  // the cached rows are still held, in the form this build writes (packed rows, or the table)
  const bool rows_held =
      table_cache.packed == fill_packed && table_cache.floats == fill_floats &&
      (fill_floats ? float_rows != nullptr
       : fill_packed ? packed_stride == packed_row_bytes(n_out) && packed_rows == table_cache.rows && table.empty()
                   : packed_stride == 0 && int64_t(table.size()) == table_cache.rows * nk * n_out);
  if (want_incr && table_cache.valid && table_cache.store_float == store_float && table_cache.hi_float == hi_float &&
      table_cache.tol == eng.opt.spline_tol && table_cache.rmin == rmin && table_cache.NS == NS &&
      table_cache.fine_steps == fine_steps && table_cache.quintic == quintic &&
      table_cache.n_out == n_out && rows_held) {
    std::map<std::pair<int64_t, int64_t>, int64_t> have;
    for (size_t e = 0; e < table_cache.entries.size(); ++e)
      have[{table_cache.entries[e].a, table_cache.entries[e].b}] = int64_t(e);
    for (int64_t pi = 0; pi < P; ++pi) {
      const auto it = have.find(keys[size_t(pi)]);
      if (it != have.end()) old_of[size_t(pi)] = it->second;
    }
  }
  // raw column maxima of |R| per table over 600 radii (reused tables: from the cache), then the column scale
  std::vector<std::vector<double>> pair_cm;
  pair_cm.resize(size_t(P));
  std::vector<int64_t> need_cm;
  for (int64_t pi = 0; pi < P; ++pi) {
    if (old_of[size_t(pi)] >= 0) pair_cm[size_t(pi)] = table_cache.entries[size_t(old_of[size_t(pi)])].cm;
    else need_cm.push_back(pi);
  }
  blas_serial();
  {
    // tables in parallel (element-pair-dependent models have many)
    const int64_t n_need = int64_t(need_cm.size());
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel if (n_need > 1)
#endif
    {
      std::vector<double> rr(600), Y(size_t(600 * n_out));
      RexBuf<double> buf;
      for (int k = 0; k < 600; ++k) rr[size_t(k)] = rmin + (cut_rmax - rmin) * (k + 0.5) / 600;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp for schedule(dynamic, 1)
#endif
      for (int64_t q = 0; q < n_need; ++q) {
        const int64_t pi = need_cm[size_t(q)];
        std::vector<double> cm(size_t(n_out), 0.0);
        eval_rows(600, rr.data(), pairs[size_t(pi)].first, pairs[size_t(pi)].second, Y.data(), nullptr, buf);
        for (int k = 0; k < 600; ++k)
          for (int64_t c = 0; c < n_out; ++c) cm[size_t(c)] = std::max(cm[size_t(c)], std::abs(Y[size_t(k * n_out + c)]));
        pair_cm[size_t(pi)] = std::move(cm);
      }
    }
    for (int64_t pi = 0; pi < P; ++pi)
      for (int64_t c = 0; c < n_out; ++c) colmax[size_t(c)] = std::max(colmax[size_t(c)], pair_cm[size_t(pi)][size_t(c)]);
    double gmax = 0;
    for (double v : colmax) gmax = std::max(gmax, v);
    for (double& v : colmax) v = std::max(v, 1e-6 * gmax);  // ignore all-but-zero columns
  }
  // The column scale enters a grid only through the error quotient err = max_c M_c / colmax_c, so a larger scale can
  // only lower the error of every level. A reused segment keeps its grid if the levels that failed before still fail
  // (their smallest recorded error exceeds tol * rho, rho = the largest growth of a column scale; err' >= err / rho),
  // and if it was not capped. Other segments, and tables whose scale shrank somewhere, are searched again.
  double rho = 1;
  if (std::any_of(old_of.begin(), old_of.end(), [](int64_t o) { return o >= 0; })) {
    bool grown = true;
    for (int64_t c = 0; c < n_out; ++c) {
      const double was = table_cache.colmax[size_t(c)];
      if (!(was > 0) || !(colmax[size_t(c)] >= was)) { grown = false; break; }
      rho = std::max(rho, colmax[size_t(c)] / was);
    }
    if (!grown || !std::isfinite(rho)) std::fill(old_of.begin(), old_of.end(), int64_t(-1));
  }
  const double fail_limit = eng.opt.spline_tol * rho * (1 + 1e-9);
  std::vector<uint8_t> build(size_t(NG * NS), 1);  // does segment gs need its search and fill?
  for (int64_t pi = 0; pi < P; ++pi) {
    if (old_of[size_t(pi)] < 0) continue;
    const auto& en = table_cache.entries[size_t(old_of[size_t(pi)])];
    bool capped_any = false;
    for (int sgi = 0; sgi < NS; ++sgi) capped_any = capped_any || en.capped[size_t(sgi)];
    if (capped_any) { old_of[size_t(pi)] = -1; continue; }  // its notice reads the errors of the old scale
    for (int sgi = 0; sgi < NS; ++sgi)
      build[size_t(pi * NS + sgi)] = !en.nseg[size_t(sgi)] || !(en.fail_min[size_t(sgi)] > fail_limit);
  }
  const int64_t n_reused = std::count_if(old_of.begin(), old_of.end(), [](int64_t o) { return o >= 0; });
  auto is_new = [&](int64_t gs) { return build[size_t(gs)] != 0; };
  // choose intervals per segment: smallest power of two meeting the tolerance
  // at quarter/mid/three-quarter points, for every pair. Midpoints alone miss
  // the leading derivative error of a cubic Hermite interpolant.
  const double t_colmax = prof ? ms_since(t_start) : 0;
  const auto t_search0 = clk::now();
  std::vector<int32_t> nseg(NG * NS, n_start);
  std::vector<int> capped(NG * NS, 0);
  double err_all = 0;
  std::vector<double> gerr(size_t(NG * NS), 0.0);
  // smallest error among the levels (and fine-step trials) that failed, per segment: the reuse bound above
  std::vector<double> fail_min(size_t(NG * NS), std::numeric_limits<double>::infinity());
  std::vector<uint8_t> covered;
  if (reach && want_incr && fill_packed && reach->E && std::isfinite(inv_pseg_len)) {
    // Occupancy is relative to the actual table ID, so pairs sharing a
    // transform share the union of their segments, in either edge order.
    std::vector<uint8_t> occupied(size_t(P * NS), 0);
    bool valid = true;
    for (int64_t e = 0; e < reach->E; ++e) {
      const double r = reach->r[e];
      if (r > cut_rmax + 0.30) continue;
      const int tab = pair_table[reach->species[reach->sender[e]] * n_el + reach->species[reach->receiver[e]]];
      if (tab < 0) { valid = false; break; }
      occupied[size_t(tab) * NS + int(std::min(double(NS - 1), r * inv_pseg_len))] = 1;
    }
    // Allow a 0.30 A margin plus a bin for endpoints. This is a sizing
    // heuristic only. Every evaluation still verifies all current distances.
    const int pad = 1 + int(std::min(double(NS), std::ceil(0.30 * inv_pseg_len)));
    if (valid && pad < NS) {
      covered.assign(occupied.size(), 0);
      for (int64_t pi = 0; pi < P; ++pi) {
        auto start = covered.begin() + pi * NS;
        // Reuse only tables accepted by the full-grid scale and identity
        // checks above. Keep their coverage when adding new segments.
        if (old_of[size_t(pi)] >= 0) {
          const auto& old = table_cache.entries[size_t(old_of[size_t(pi)])];
          for (int s = 0; s < NS; ++s) start[s] = old.nseg[size_t(s)] > 0;
        }
        for (int s = 0; s < NS; ++s)
          if (occupied[size_t(pi * NS + s)])
            std::fill(start + std::max(0, s - pad), start + std::min(NS, s + pad + 1), 1);
      }
      const int64_t count = std::count(covered.begin(), covered.end(), uint8_t(1));
      partial_grid = count > 0 && count * 8 < 7 * P * NS;
      if (partial_grid && env_flag("TM_DEBUG"))
        fprintf(stderr, "%s: reachable segments %lld/%lld\n", label(), (long long)count, (long long)(P * NS));
    }
  }
  if (partial_grid) {
    // Zero intervals means no row is allocated. Both lookup paths reject
    // this sentinel. No uninitialized placeholder can become a coefficient.
    for (size_t gs = 0; gs < covered.size(); ++gs)
      if (!covered[gs]) {
        build[gs] = 0;
        nseg[gs] = 0;
      }
  }
  for (int64_t pi = 0; pi < P; ++pi) {  // clean segments of reused tables keep their grids
    if (old_of[size_t(pi)] < 0) continue;
    const auto& en = table_cache.entries[size_t(old_of[size_t(pi)])];
    for (int sgi = 0; sgi < NS; ++sgi) {
      if (build[size_t(pi * NS + sgi)]) continue;
      nseg[size_t(pi * NS + sgi)] = en.nseg[size_t(sgi)];
      fail_min[size_t(pi * NS + sgi)] = en.fail_min[size_t(sgi)] / (rho * (1 + 1e-12));  // a bound at the new scale
    }
  }
  // test points of an interval. Quintic: near the extrema of the leading value (0.21, 0.79) and derivative (0.08,
  // 0.92) errors, which vanish or are small at the cubic's points.
  static constexpr double kTs3[3] = {0.25, 0.5, 0.75};
  static constexpr double kTs5[4] = {0.1, 0.2, 0.8, 0.9};
  const double* const kTs = quintic ? kTs5 : kTs3;
  const int nt = quintic ? 4 : 3;   // test points per interval
  const int nkn = quintic ? 3 : 2;  // radii per interval its polynomial is built from
  // sampled interpolation error of segment sgi (of NS, length SL) with n intervals for one element pair
  struct SearchScratch {
    RexBuf<double> buf;
    std::vector<double> rr, Y, D;
    std::vector<int> ks;
  };
  // Grid probe (#790; TM_GRID_PROBE=0 disables): one sampled point over the tolerance fails a trial grid, so a trial of
  // 8 to 2048 intervals first measures only its first and last sampled intervals (the same points and checks), and
  // returns that error when it exceeds 1.02 x the tolerance; otherwise it measures the whole sample as before, those
  // two included. The margin covers the rounding of the MLP rows evaluated in a different batch, so a probe rejects
  // only trials the whole sample would reject too: the grids, errors and tables are the same. The probe's error is a
  // lower bound on the trial's, so the failed-level bound kept for incremental rebuilds (fail_min) can only get
  // smaller, which rebuilds a segment where it might otherwise have been kept.
  static const bool probe = env_on("TM_GRID_PROBE");
  std::atomic<int64_t> rows_searched{0};
  auto sampled_err = [&](int sgi, int32_t n, const std::pair<int, int>& pr, SearchScratch& sc, const int* ks,
                         int64_t m) {
    const double a = sgi * SL;
    const double hh = SL / n;
    double err = 0;
    // rows per sampled interval: its knots (clamped; quintic: and the midpoint), then the test points
    const int64_t nr = nkn + nt, rows = nr * m;
    if (prof) rows_searched += rows;
    sc.rr.resize(size_t(rows));
    sc.Y.resize(size_t(rows * n_out));
    sc.D.resize(size_t(rows * n_out));
    for (int64_t q = 0; q < m; ++q) {
      const double r0 = a + ks[q] * hh;
      sc.rr[size_t(nr * q)] = knot_r(r0);
      sc.rr[size_t(nr * q + 1)] = knot_r(r0 + hh);
      if (quintic) sc.rr[size_t(nr * q + 2)] = knot_r(r0 + 0.5 * hh);
      for (int j = 0; j < nt; ++j) sc.rr[size_t(nr * q + nkn + j)] = r0 + kTs[j] * hh;
    }
    eval_rows(rows, sc.rr.data(), pr.first, pr.second, sc.Y.data(), sc.D.data(), sc.buf);
    for (int64_t q = 0; q < m; ++q) {
      const double r0 = a + ks[q] * hh;
      const double* y0 = &sc.Y[size_t(nr * q * n_out)];
      const double* d0 = &sc.D[size_t(nr * q * n_out)];
      const double* y1 = y0 + n_out;
      const double* d1 = d0 + n_out;
      for (int j = 0; j < nt; ++j) {
        const double t = kTs[j];
        if (r0 + t * hh < rmin) continue;
        const double* ye = y0 + (nkn + j) * n_out;
        const double* de = d0 + (nkn + j) * n_out;
        if (quintic) {
          const double *ym = y1 + n_out, *dm = d1 + n_out;
          for (int64_t c = 0; c < n_out; ++c) {
            double a5[6];
            quintic_coefs(y0[c], ym[c], y1[c], hh * d0[c], hh * dm[c], hh * d1[c], a5);
            err = std::max(err, scaled_error(quintic_val(a5, 1, t) - ye[c], colmax[c]));
            err = std::max(err, scaled_error(0.1 * (quintic_der(a5, 1, t) / hh - de[c]), colmax[c]));
          }
          continue;
        }
        // Value error and derivative error over a 0.1 A length scale.
        for (int64_t c = 0; c < n_out; ++c) {
          const double A = y0[c], m1 = hh * d1[c];
          double B = hh * d0[c];
          double C = 3 * (y1[c] - A) - 2 * B - m1, Dd = 2 * (A - y1[c]) + B + m1;
          if (hi_float) {  // the packed table's float C, D: the grid must meet the tolerance with them
            C = double(float(C));
            Dd = double(float(Dd));
          }
          const double v = A + t * (B + t * (C + t * Dd));
          const double dv = (B + t * (2 * C + 3 * t * Dd)) / hh;
          err = std::max(err, scaled_error(v - ye[c], colmax[c]));
          err = std::max(err, scaled_error(0.1 * (dv - de[c]), colmax[c]));
        }
      }
    }
    return err;
  };
  auto seg_err = [&](int sgi, int32_t n, const std::pair<int, int>& pr, SearchScratch& sc) {
    const double a = sgi * SL;
    const double hh = SL / n;
    const int stride = std::max(1, n / 64);
    auto& ks = sc.ks;
    ks.clear();
    for (int k = 0; k < n; k = k == n - 1 ? n : std::min(k + stride, n - 1))
      if (a + k * hh + hh >= rmin) ks.push_back(k);
    const int64_t m = int64_t(ks.size());
    if (probe && n >= 8 && n < 4096 && m > 2) {
      const int ends[2] = {ks.front(), ks.back()};
      const double e = sampled_err(sgi, n, pr, sc, ends, 2);
      if (e > 1.02 * eng.opt.spline_tol) return e;
    }
    return sampled_err(sgi, n, pr, sc, ks.data(), m);
  };
  // grid gi covers the pairs [pairs_lo(gi), pairs_hi(gi)): its own pair (per-pair grids) or all of them (shared)
  auto pairs_lo = [&](int64_t gi) { return per_pair ? gi : int64_t(0); };
  auto pairs_hi = [&](int64_t gi) { return per_pair ? gi + 1 : P; };
  // TM_TABLE_LEVEL=0 (A/B): one task per (grid, segment) walks its powers of two over its pairs in order.
  // Default: level-synchronous, one task per (active grid-segment, pair) at each power, a segment stops once
  // all its pairs meet the tolerance. Same evaluations and the same maxima, so the same tables.
  static const bool by_level = env_on("TM_TABLE_LEVEL");
  const int64_t row_bytes_all = nk * n_out * int64_t(store_float ? sizeof(float) : sizeof(real));
  auto drop_tables = [&] {  // over the budget: the caller uses the exact MLP (or another table)
    use_spline = false;
    table_cache.valid = false;
    table.clear();
    drop_packed();
  };
  blas_serial();
  // Search by neighbours (TM_GRID_NEIGHBOUR=0: by level, below), where each grid serves one pair. The interval counts
  // that a segment can take rise in small steps, and its error falls with each, so its grid is the first count that
  // meets the tolerance: it is found when one count passes and the count before it fails. Neighbouring segments need
  // about the same count. A segment therefore starts from its neighbour's and tests it together with the count before
  // it, which usually ends its search. A count that fails predicts the next from its error, which falls as the third
  // power of the spacing or faster. The rows of a trial share the knots of its adjacent intervals, and all of a
  // segment's trials go through the network in one batch.
  static const bool by_neighbour = env_on("TM_GRID_NEIGHBOUR");
  const bool neighbours = by_neighbour && !quintic && (per_pair || P == 1);
  if (neighbours) {
    std::vector<int32_t> counts;  // the counts a segment can take: powers of two, and with fine_steps 5/8, 3/4 and 7/8
    for (int32_t n = n_start; n <= 4096; n *= 2) {
      if (fine_steps && n >= 8 && n > n_start)
        for (const int32_t m : {5 * n / 8, 3 * n / 4, 7 * n / 8}) counts.push_back(m);
      counts.push_back(n);
    }
    const int last = int(counts.size()) - 1;
    const auto count_from = [&](double n) {  // the first of the counts that is at least n
      return std::min(last, int(std::lower_bound(counts.begin(), counts.end(), n) - counts.begin()));
    };
    struct Trial {
      int at = 0;          // the index of its count
      bool whole = false;  // the whole sample, else only its first and last interval: enough to fail, not to pass
      double err = 0;
      std::vector<int> ks;       // the sampled intervals
      std::vector<int64_t> row;  // of each: its left knot (the right one follows it), then its first test point
    };
    struct Scratch {
      RexBuf<double> buf;
      std::vector<double> rr, Y, D, worst;
      Trial trials[2];
    };
    const auto set_trial = [&](Trial& t, int sgi, int at, bool whole) {
      const double a = sgi * SL;
      const int32_t n = counts[size_t(at)];
      const double hh = SL / n;
      const int stride = std::max(1, n / 64);
      t.at = at;
      t.ks.clear();
      for (int k = 0; k < n; k = k == n - 1 ? n : std::min(k + stride, n - 1))
        if (a + k * hh + hh >= rmin) t.ks.push_back(k);
      t.whole = whole || t.ks.size() <= 2;
      if (!t.whole) t.ks = {t.ks.front(), t.ks.back()};
    };
    // the largest sampled error of each trial, as sampled_err
    const auto run_trials = [&](Scratch& sc, int nt_, int sgi, const std::pair<int, int>& pr) {
      const double a = sgi * SL;
      sc.rr.clear();
      for (int i = 0; i < nt_; ++i) {
        Trial& t = sc.trials[i];
        const double hh = SL / counts[size_t(t.at)];
        t.row.clear();
        for (size_t q = 0; q < t.ks.size(); ++q) {
          const int k = t.ks[q];
          if (!q || t.ks[q - 1] + 1 != k) sc.rr.push_back(knot_r(a + k * hh));
          t.row.push_back(int64_t(sc.rr.size()) - 1);
          sc.rr.push_back(knot_r(a + (k + 1) * hh));
        }
        for (size_t q = 0; q < t.ks.size(); ++q) {
          t.row.push_back(int64_t(sc.rr.size()));
          for (int j = 0; j < 3; ++j) sc.rr.push_back(a + t.ks[q] * hh + kTs3[j] * hh);
        }
      }
      const int64_t rows = int64_t(sc.rr.size());
      if (prof) rows_searched += rows;
      if (int64_t(sc.Y.size()) < rows * n_out) {
        sc.Y.resize(size_t(rows * n_out));
        sc.D.resize(size_t(rows * n_out));
      }
      eval_rows(rows, sc.rr.data(), pr.first, pr.second, sc.Y.data(), sc.D.data(), sc.buf);
      for (int i = 0; i < nt_; ++i) {
        Trial& t = sc.trials[i];
        const double hh = SL / counts[size_t(t.at)], ih = 1 / hh;
        sc.worst.assign(size_t(n_out), 0.0);  // per column: the largest difference, infinite when not finite
        const size_t m = t.ks.size();
        for (size_t q = 0; q < m; ++q)
          for (int j = 0; j < 3; ++j) {
            const double x = kTs3[j];
            if (a + t.ks[q] * hh + x * hh < rmin) continue;
            const double* const y0 = &sc.Y[size_t(t.row[q] * n_out)];
            const double* const d0 = &sc.D[size_t(t.row[q] * n_out)];
            const double* const ye = &sc.Y[size_t((t.row[m + q] + j) * n_out)];
            const double* const de = &sc.D[size_t((t.row[m + q] + j) * n_out)];
            const int64_t nc = n_out;
            const auto measure = [&](auto packed_cd) {  // the packed table's float C, D, or double ones
              return add_errors(nc, ye, de, sc.worst.data(), [=](int64_t c, double& v, double& dv) {
                const double A = y0[c], y1 = y0[nc + c], B = hh * d0[c], m1 = hh * d0[nc + c];
                double C = 3 * (y1 - A) - 2 * B - m1, Dd = 2 * (A - y1) + B + m1;
                if constexpr (decltype(packed_cd)::value) {
                  C = double(float(C));
                  Dd = double(float(Dd));
                }
                v = A + x * (B + x * (C + x * Dd));
                dv = (B + x * (2 * C + 3 * x * Dd)) * ih;
              });
            };
            if (!(hi_float ? measure(std::true_type{}) : measure(std::false_type{})))
              sc.worst[0] = std::numeric_limits<double>::infinity();
          }
        t.err = 0;
        for (int64_t c = 0; c < n_out; ++c) t.err = std::max(t.err, scaled_error(sc.worst[size_t(c)], colmax[size_t(c)]));
      }
    };
    constexpr int kRun = 16;  // segments per task: their first starts without a neighbour
    const int64_t n_runs = NG * ((NS + kRun - 1) / kRun);
    const double tol = eng.opt.spline_tol;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel if (n_runs > 1)
#endif
    {
      Scratch sc;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp for schedule(dynamic, 1)
#endif
      for (int64_t run = 0; run < n_runs; ++run) {
        const int64_t gi = run / ((NS + kRun - 1) / kRun);
        const int first = int(run % ((NS + kRun - 1) / kRun)) * kRun;
        int start = count_from(std::max(n_start, 4));
        for (int sgi = first; sgi < std::min(NS, first + kRun); ++sgi) {
          const int64_t gs = gi * NS + sgi;
          if (sgi * SL + SL <= rmin || !is_new(gs)) continue;
          int failed = -1, passed = last + 1;  // counts up to `failed` fail, `passed` meets the tolerance
          double err = 0;
          Trial* const t = sc.trials;
          set_trial(t[0], sgi, start, true);
          while (true) {
            int nt_ = 1;
            if (t[0].at - 1 > failed) set_trial(t[nt_++], sgi, t[0].at - 1, false);
            run_trials(sc, nt_, sgi, pairs[size_t(gi)]);
            const int at = t[0].at;
            const double e = t[0].err;
            const bool below = nt_ > 1 && t[1].err > (t[1].whole ? 1 : 1.02) * tol;  // the count before fails
            if (below) {
              failed = std::max(failed, t[1].at);
              fail_min[size_t(gs)] = std::min(fail_min[size_t(gs)], t[1].err);
            }
            if (e <= tol || !std::isfinite(e)) {
              passed = at;
              err = e;
              if (nt_ > 1 && !below && t[1].whole && std::isfinite(t[1].err)) {  // it passes too
                passed = t[1].at;
                err = t[1].err;
              }
              if (!std::isfinite(e) || passed - 1 <= failed) break;
              set_trial(t[0], sgi, passed - 1, true);
              continue;
            }
            failed = std::max(failed, at);
            fail_min[size_t(gs)] = std::min(fail_min[size_t(gs)], e);
            if (at == last || passed - 1 <= failed) {
              if (at == last) err = e;
              break;
            }
            // (a count that failed below one that passed: only the counts between them remain)
            const int next = count_from(std::min(4096.0, counts[size_t(at)] * std::cbrt(e / tol)));
            set_trial(t[0], sgi, std::min(std::max(next, at + 1), passed - 1), true);
          }
          const int at = std::min(passed, last);
          nseg[size_t(gs)] = counts[size_t(at)];
          capped[size_t(gs)] = passed > last;
          gerr[size_t(gs)] = err;
          start = at;
        }
      }
    }
  } else if (by_level) {
    std::vector<int32_t> cur(size_t(NG * NS), n_start);
    std::vector<int64_t> active;
    for (int64_t gs = 0; gs < NG * NS; ++gs)
      if (!((gs % NS) * SL + SL <= rmin) && is_new(gs)) active.push_back(gs);
    std::vector<int64_t> task_off;
    std::vector<double> terr;
    while (!active.empty()) {
      const int64_t na = int64_t(active.size());
      task_off.assign(size_t(na + 1), 0);
      for (int64_t ia = 0; ia < na; ++ia) {
        const int64_t gi = active[size_t(ia)] / NS;
        task_off[size_t(ia + 1)] = task_off[size_t(ia)] + pairs_hi(gi) - pairs_lo(gi);
      }
      const int64_t n_tasks = task_off[size_t(na)];
      terr.assign(size_t(n_tasks), 0.0);
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel if (n_tasks > 1)
#endif
      {
        SearchScratch sc;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t task = 0; task < n_tasks; ++task) {
          const int64_t ia = std::upper_bound(task_off.begin(), task_off.end(), task) - task_off.begin() - 1;
          const int64_t gs = active[size_t(ia)], gi = gs / NS;
          terr[size_t(task)] = seg_err(int(gs % NS), cur[size_t(gs)],
                                       pairs[size_t(pairs_lo(gi) + task - task_off[size_t(ia)])], sc);
        }
      }
      std::vector<int64_t> next;
      for (int64_t ia = 0; ia < na; ++ia) {
        const int64_t gs = active[size_t(ia)];
        double err = 0;
        for (int64_t q = task_off[size_t(ia)]; q < task_off[size_t(ia + 1)]; ++q) err = std::max(err, terr[size_t(q)]);
        if (err <= eng.opt.spline_tol || !std::isfinite(err) || cur[size_t(gs)] >= 4096) {
          nseg[size_t(gs)] = cur[size_t(gs)];
          capped[size_t(gs)] = err > eng.opt.spline_tol;
          gerr[size_t(gs)] = err;
        } else {
          fail_min[size_t(gs)] = std::min(fail_min[size_t(gs)], err);
          cur[size_t(gs)] *= 2;
          next.push_back(gs);
        }
      }
      active.swap(next);
      if (stop_over_budget && !active.empty()) {
        // every segment ends with at least 5/8 of the power of two it has reached (the smallest fine step)
        int64_t least = 0;
        for (int64_t gs = 0; gs < NG * NS; ++gs)
          if (nseg[size_t(gs)]) least += 5 * int64_t(std::max(nseg[size_t(gs)], cur[size_t(gs)])) / 8;
        if ((per_pair ? least : P * least) * row_bytes_all > eng.opt.spline_mem_budget) return drop_tables();
      }
    }
  } else {
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t gs = 0; gs < NG * NS; ++gs) {
      const int64_t gi = gs / NS;
      if ((gs % NS) * SL + SL <= rmin || !is_new(gs)) continue;
      SearchScratch sc;
      int32_t n = n_start;
      double err = 0;
      for (; n <= 4096; n *= 2) {
        err = 0;
        for (int64_t pi = pairs_lo(gi); pi < pairs_hi(gi); ++pi)
          err = std::max(err, seg_err(int(gs % NS), n, pairs[size_t(pi)], sc));
        if (err <= eng.opt.spline_tol || !std::isfinite(err)) break;
        fail_min[size_t(gs)] = std::min(fail_min[size_t(gs)], err);
      }
      nseg[size_t(gs)] = std::min<int32_t>(n, 4096);
      capped[size_t(gs)] = err > eng.opt.spline_tol;
      gerr[size_t(gs)] = err;
    }
  }
  // per-pair grids (TM_GRID_STEPS=0 disables): try 5/8, 3/4 and 7/8 of the power of two that met the
  // tolerance (the cubic Hermite error falls as h^4, so the first power of two often overshoots)
  if (fine_steps && !neighbours) {
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t gs = 0; gs < NG * NS; ++gs) {
      const int32_t n = nseg[size_t(gs)];
      const double err = gerr[size_t(gs)];
      if (!(std::isfinite(err) && n >= (quintic ? 4 : 8) && n <= 4096 && err <= eng.opt.spline_tol)) continue;
      if ((gs % NS) * SL + SL <= rmin || !is_new(gs)) continue;
      SearchScratch sc;
      for (int m : {5 * n / 8, 3 * n / 4, 7 * n / 8}) {
        if (m <= n / 2) continue;  // n = 4 (quintic): 2 has failed
        const double e = seg_err(int(gs % NS), m, pairs[size_t(gs / NS)], sc);
        if (std::isfinite(e) && e <= eng.opt.spline_tol) {
          nseg[size_t(gs)] = m;
          gerr[size_t(gs)] = e;
          break;
        }
        if (std::isfinite(e)) fail_min[size_t(gs)] = std::min(fail_min[size_t(gs)], e);
      }
    }
  }
  // The column scale can hide interpolation errors in weak Bessel tails, and a shell near the cutoff repeats such an
  // error many times in the energy and stress. Like the CUDA builder (cuda_table_device.cuh), try a finer grid in the
  // coarse segments of a shared fp64 table if the additional rows fit the budget and 1% of the table (#1076).
  if (std::is_same_v<real, double> && !store_float && !quintic && P == 1 && !pair_dependent &&
      basis == BASIS_BESSEL && transform == TRANSFORM_NONE && apply_cutoff && eng.opt.spline_tol == 1e-7) {
    constexpr int32_t kFloor = 16;
    std::vector<int> coarse;
    int64_t rows = 0, extra = 0;
    for (int s = 0; s < NS; ++s) {
      rows += nseg[size_t(s)];
      if (nseg[size_t(s)] >= kFloor || (s + 1) * SL <= rmin) continue;
      coarse.push_back(s);
      extra += kFloor - nseg[size_t(s)];
    }
    if (extra <= rows / 100 && (rows + extra) * row_bytes_all <= eng.opt.spline_mem_budget) {
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
      for (int64_t i = 0; i < int64_t(coarse.size()); ++i) {
        const int s = coarse[size_t(i)];
        SearchScratch sc;
        const double e = seg_err(s, kFloor, pairs[0], sc);
        if (!(e <= eng.opt.spline_tol && e < gerr[size_t(s)])) continue;
        nseg[size_t(s)] = kFloor;
        gerr[size_t(s)] = e;
      }
    }
  }
  for (double e : gerr) err_all = std::max(err_all, e);
  if (!std::isfinite(err_all))
    throw std::runtime_error("radial spline preparation encountered nonfinite values or derivatives");
  if (n_reused > 0 && std::any_of(capped.begin(), capped.end(), [](int c) { return c != 0; })) {
    // the notice of a capped segment quotes the errors of all segments at the new scale: build everything (with the
    // same float C, D request as the full build)
    table_cache.valid = false;
    return prepare_tables(n_elements, opt, present, last_err, store_float, pair_grid, incremental, hi_float,
                          pack_rows, nullptr, quintic, stop_over_budget);
  }
  const double t_search = prof ? ms_since(t_search0) : 0;
  n_int = 0;
  pseg_start.assign(per_pair ? P * (NS + 1) : 0, 0);
  pseg_n.assign(per_pair ? P * NS : 0, 0);
  pseg_inv_h.assign(per_pair ? P * NS : 0, 0);
  if (per_pair) {  // the shared-grid fields are unused (zero)
    std::fill(seg_start, seg_start + kSeg + 1, int64_t(0));
    std::fill(seg_n, seg_n + kSeg, int32_t(0));
    std::fill(seg_inv_h, seg_inv_h + kSeg, 0.0);
    for (int64_t pi = 0; pi < P; ++pi) {
      for (int sgi = 0; sgi < NS; ++sgi) {
        pseg_start[pi * (NS + 1) + sgi] = n_int;
        pseg_n[pi * NS + sgi] = nseg[pi * NS + sgi];
        pseg_inv_h[pi * NS + sgi] = double(nseg[pi * NS + sgi]) / SL;
        n_int += nseg[pi * NS + sgi];
      }
      pseg_start[pi * (NS + 1) + NS] = n_int;
    }
    if (n_int >= (int64_t(1) << 31)) throw std::runtime_error("radial spline: too many per-pair rows");
    pseg_rec.assign(size_t(n_el) * n_el * NS, PairSeg{0.0, 0, 1});
    for (int64_t st = 0; st < int64_t(n_el) * n_el; ++st) {
      const int32_t tab = pair_table[size_t(st)];
      if (tab < 0) continue;
      for (int sgi = 0; sgi < NS; ++sgi)
        pseg_rec[size_t(st * NS + sgi)] = PairSeg{pseg_inv_h[tab * NS + sgi],
                                                  int32_t(pseg_start[tab * (NS + 1) + sgi]),
                                                  pseg_n[tab * NS + sgi]};
    }
    if (env_flag("TM_DEBUG"))
      for (int64_t pi = 0; pi < P; ++pi) {
        fprintf(stderr, "radial grid %d-%d:", pairs[pi].first, pairs[pi].second);
        for (int sgi = 0; sgi < NS; ++sgi) fprintf(stderr, " %d", pseg_n[pi * NS + sgi]);
        fprintf(stderr, "\n");
      }
  } else {
    for (int sgi = 0; sgi < kSeg; ++sgi) {
      seg_start[sgi] = n_int;
      seg_n[sgi] = nseg[sgi];
      seg_inv_h[sgi] = double(nseg[sgi]) / seg_len;
      n_int += nseg[sgi];
    }
    seg_start[kSeg] = n_int;
  }
  const int64_t rows_all = per_pair ? n_int : P * n_int;  // rows of all tables
  const int64_t bytes = rows_all * row_bytes_all;
  if (bytes > eng.opt.spline_mem_budget) {
    drop_tables();
    if (stop_over_budget) return;
    fallback_notice = over_budget(P, bytes, eng.opt.spline_mem_budget, store_float);
    return;
  }
  const auto t_fill0 = clk::now();
  static const bool par_alloc = env_on("TM_TABLE_PAR");
  table_cache.valid = false;  // the table is replaced below; the entries stay readable until the new cache is stored
  // the rows of the earlier build (reused below), in the form this build writes (rows_held)
  decltype(table) old_table;
  decltype(packed) old_packed;
  if (n_reused > 0) {
    if (fill_packed) old_packed.swap(packed);
    else old_table.swap(table);
  }
  table.clear();
  table.shrink_to_fit();
  drop_packed();
  // every entry is written by the fill tasks below: rows of the table [nk][n_out], or packed rows (fill_packed)
  const size_t row_bytes = fill_packed ? size_t(packed_row_bytes(n_out))
                                       : size_t(nk * n_out) * (fill_floats ? sizeof(float) : sizeof(real));
  float* floats = nullptr;
  if (fill_floats) {
    floats = float_buffer(rows_all * nk * n_out);
  } else if (fill_packed) {
    packed_stride = packed_row_bytes(n_out);
    packed_rows = rows_all;
    packed.resize(size_t(rows_all) * row_bytes);
    if (!par_alloc) std::fill(packed.begin(), packed.end(), static_cast<unsigned char>(0));
  } else {
    table.resize(size_t(rows_all * nk * n_out));
    if (!par_alloc) std::fill(table.begin(), table.end(), real(0));
  }
  unsigned char* const rows_base = fill_floats   ? reinterpret_cast<unsigned char*>(floats)
                                   : fill_packed ? packed.data()
                                                 : reinterpret_cast<unsigned char*>(table.data());
  // Stored-table error: the fill tasks record per column the largest |difference| they measure (infinite when it is
  // not finite), per (table, segment) slot when reused tables must keep theirs, else in one slot; the quotient by the
  // column scale is taken at the end (the maximum of the quotients is the quotient of the maximum, so the value is the
  // same as measuring every sample against the scale; it is what lets a later build rescale the old tables' error).
  const size_t n_slots = want_incr ? size_t(P) * size_t(NS) : 1;
  std::vector<double> seg_sc(n_slots * size_t(n_out), 0.0);
  auto slot_of = [&](int64_t pi, int sgi) { return want_incr ? size_t(pi) * size_t(NS) + size_t(sgi) : size_t(0); };
  if (n_reused > 0) {  // clean segments of reused tables: rows to their place in the new layout, and their error
    const unsigned char* const old_base =
        fill_floats   ? reinterpret_cast<const unsigned char*>(float_rows)
        : fill_packed ? old_packed.data()
                      : reinterpret_cast<const unsigned char*>(old_table.data());
    std::vector<int64_t> old_seg0(size_t(P) * size_t(NS), 0);  // first old row of the segment
    for (int64_t pi = 0; pi < P; ++pi) {
      if (old_of[size_t(pi)] < 0) continue;
      const auto& en = table_cache.entries[size_t(old_of[size_t(pi)])];
      int64_t row = en.row0;
      for (int sgi = 0; sgi < NS; ++sgi) {
        old_seg0[size_t(pi * NS + sgi)] = row;
        row += en.nseg[size_t(sgi)];
      }
    }
    // the kept segments in the order of their old rows
    std::vector<int64_t> kept;
    for (int64_t gs = 0; gs < int64_t(P) * NS; ++gs)
      if (old_of[size_t(gs / NS)] >= 0 && !build[size_t(gs)] && nseg[size_t(gs)]) kept.push_back(gs);
    std::sort(kept.begin(), kept.end(), [&](int64_t x, int64_t y) { return old_seg0[size_t(x)] < old_seg0[size_t(y)]; });
    // Release of the old rows (TM_TABLE_RELEASE=0: the old rows stay resident until all are copied).
    // The segments are copied in groups of about kGroup bytes of old rows, in the order of the old rows, and after
    // each group the whole pages of old rows below the next kept segment go back to the system (MADV_DONTNEED; Linux
    // only, and only for old tables of at least kGroup bytes, which the allocator maps by themselves). So the old and
    // the new rows are never resident together: the peak is about the larger of the two tables, not their sum.
    constexpr size_t kGroup = size_t(64) << 20;
#ifdef __linux__
    const size_t old_bytes = fill_packed ? old_packed.size() : old_table.size() * sizeof(real);
    static const bool release_env = env_on("TM_TABLE_RELEASE");
    const bool release = release_env && old_bytes >= kGroup;
    const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE)), old_addr = reinterpret_cast<uintptr_t>(old_base);
    uintptr_t returned = (old_addr + page - 1) / page * page;  // the old pages below this address are returned
#endif
    // a group's copies in pieces of at most kPiece bytes (one segment can hold tens of MB), so all threads copy
    constexpr size_t kPiece = size_t(1) << 20;
    struct Piece {
      size_t dst, src, n;
      int64_t gs;  // the segment, whose stored-table error is copied with its first piece (else -1)
    };
    std::vector<Piece> pieces;
    for (size_t g0 = 0; g0 < kept.size();) {
      size_t g1 = g0 + 1;  // the group [g0, g1): at least one segment, at most about kGroup bytes of old rows
      const size_t start = size_t(old_seg0[size_t(kept[g0])]) * row_bytes;
      while (g1 < kept.size() && size_t(old_seg0[size_t(kept[g1])]) * row_bytes < start + kGroup) ++g1;
      pieces.clear();
      for (size_t q = g0; q < g1; ++q) {
        const int64_t gs = kept[q];
        const int64_t pi = gs / NS;
        const int sgi = int(gs % NS);
        const size_t n = size_t(table_cache.entries[size_t(old_of[size_t(pi)])].nseg[size_t(sgi)]) * row_bytes;
        const size_t d = size_t(pseg_start[size_t(pi * (NS + 1) + sgi)]) * row_bytes;
        const size_t s = size_t(old_seg0[size_t(gs)]) * row_bytes;
        for (size_t o = 0; o < n; o += kPiece) pieces.push_back({d + o, s + o, std::min(kPiece, n - o), o ? -1 : gs});
      }
      const int64_t n_pieces = int64_t(pieces.size());
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) if (n_pieces > 1)
#endif
      for (int64_t q = 0; q < n_pieces; ++q) {
        const Piece& pc = pieces[size_t(q)];
        std::memcpy(rows_base + pc.dst, old_base + pc.src, pc.n);
        if (pc.gs < 0) continue;
        const int64_t pi = pc.gs / NS;
        const int sgi = int(pc.gs % NS);
        const auto& en = table_cache.entries[size_t(old_of[size_t(pi)])];
        std::memcpy(seg_sc.data() + slot_of(pi, sgi) * size_t(n_out), en.seg_sc.data() + size_t(sgi) * size_t(n_out),
                    size_t(n_out) * sizeof(double));
      }
#ifdef __linux__
      if (release) {  // the old rows below the next kept segment are never read again: their whole pages go back
        const size_t upto = g1 < kept.size() ? size_t(old_seg0[size_t(kept[g1])]) * row_bytes : old_bytes;
        const uintptr_t hi = (old_addr + upto) / page * page;
        if (hi > returned) {
          madvise(reinterpret_cast<void*>(returned), size_t(hi - returned), MADV_DONTNEED);
          returned = hi;
        }
      }
#endif
      g0 = g1;
    }
    decltype(table)().swap(old_table);
    decltype(packed)().swap(old_packed);
  }
  double t_mlp = 0;
  // table pi's segment layout: first row and interval count of segment sgi
  auto seg_row0 = [&](int64_t pi, int sgi) { return per_pair ? pseg_start[pi * (NS + 1) + sgi] : pi * n_int + seg_start[sgi]; };
  auto seg_cnt = [&](int64_t pi, int sgi) -> int64_t { return per_pair ? pseg_n[pi * NS + sgi] : seg_n[sgi]; };
  // One task per (pair, segment, block of kFill intervals): the block's nl + 1 knots are evaluated in one batch
  // (a knot shared by two blocks is evaluated by both), plus the quarter/midpoints of the sampled intervals (up to
  // 65 per segment).
  static constexpr int64_t kFill = 128;
  struct FillTask {
    int64_t pi, l0;
    int sgi;
  };
  std::vector<FillTask> tasks;
  for (int64_t pi = 0; pi < P; ++pi)
    for (int sgi = 0; sgi < NS; ++sgi) {
      if (per_pair && !build[size_t(pi * NS + sgi)]) continue;  // copied above
      for (int64_t l0 = 0; l0 < seg_cnt(pi, sgi); l0 += kFill) tasks.push_back({pi, l0, sgi});
    }
  const int64_t n_tasks = int64_t(tasks.size());
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel reduction(+ : t_mlp)
#endif
  {
  RexBuf<double> buf;
  std::vector<double> sc, rr, Y, D, te;
  std::vector<int64_t> tl;
  // fill_packed, fill_floats: the row before it is packed or interleaved
  std::vector<real> rowbuf(fill_packed || fill_floats ? size_t(nk * n_out) : 0);
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp for schedule(dynamic, 1)
#endif
  for (int64_t task = 0; task < n_tasks; ++task) {
    sc.assign(size_t(n_out), 0.0);  // this task's per-column maxima of the measured differences
    const int64_t pi = tasks[size_t(task)].pi, l0 = tasks[size_t(task)].l0;
    const int sgi = tasks[size_t(task)].sgi;
    const int s = pairs[size_t(pi)].first, t = pairs[size_t(pi)].second;
    const int64_t ns = seg_cnt(pi, sgi);
    const double hh = SL / ns;
    {
      const int64_t nl = std::min(kFill, ns - l0);
      const int64_t nrow = nl + 1 + (quintic ? nl : 0);  // the knots, then the quintic's midpoints
      rr.resize(size_t(nrow));
      for (int64_t k = 0; k <= nl; ++k) {
        const int64_t local = l0 + k;
        // as before: an interval's left end is r0, its right end r0 + hh
        const double r0 = sgi * SL + (local < ns ? local : local - 1) * hh;
        rr[size_t(k)] = knot_r(local < ns ? r0 : r0 + hh);
      }
      for (int64_t k = nl + 1; k < nrow; ++k) rr[size_t(k)] = knot_r(sgi * SL + (l0 + (k - nl - 1) + 0.5) * hh);
      // sampled test points of this block
      tl.clear();
      te.clear();
      const int64_t stride = std::max<int64_t>(1, ns / 64);
      for (int64_t k = 0; k < nl; ++k) {
        const int64_t local = l0 + k;
        if (local % stride == 0 || local == ns - 1) {
          const double r0 = sgi * SL + local * hh;
          for (int j = 0; j < nt; ++j) {
            const double r = r0 + kTs[j] * hh;
            if (r < rmin || r >= cut_rmax) continue;
            tl.push_back(k * nt + j);
            te.push_back(r);
          }
        }
      }
      // the test points in one batch with the knots: a product with few rows spends most of its time on the weights
      const auto t_m0 = clk::now();
      rr.insert(rr.end(), te.begin(), te.end());
      if (Y.size() < rr.size() * size_t(n_out)) {
        Y.resize(rr.size() * size_t(n_out));
        D.resize(rr.size() * size_t(n_out));
      }
      eval_rows(int64_t(rr.size()), rr.data(), s, t, Y.data(), D.data(), buf);
      const double *const Ye = Y.data() + nrow * n_out, *const De = D.data() + nrow * n_out;
      if (prof) t_mlp += ms_since(t_m0);
      size_t ti = 0;
      for (int64_t k = 0; k < nl; ++k) {
        const int64_t local = l0 + k, i = seg_row0(pi, sgi) + local;
        const double r0 = sgi * SL + local * hh;
        const double* y0 = &Y[size_t(k * n_out)];
        const double* d0 = &D[size_t(k * n_out)];
        const double* y1 = y0 + n_out;
        const double* d1 = d0 + n_out;
        real* dst = fill_packed || fill_floats ? rowbuf.data() : table.data() + size_t(i) * nk * n_out;
        if (quintic) {
          const double* ym = &Y[size_t((nl + 1 + k) * n_out)];
          const double* dm = &D[size_t((nl + 1 + k) * n_out)];
          for (int64_t c = 0; c < n_out; ++c) {
            double cf[6];
            quintic_coefs(y0[c], ym[c], y1[c], hh * d0[c], hh * dm[c], hh * d1[c], cf);
            for (int q = 0; q < 6; ++q) dst[q * n_out + c] = store_float ? real(float(cf[q])) : real(cf[q]);
          }
        }
        real *const __restrict c0 = dst, *const __restrict c1 = dst + n_out;
        real *const __restrict c2 = dst + 2 * n_out, *const __restrict c3 = dst + 3 * n_out;
        const bool short_cd = store_float || hi_float;
        for (int64_t c = 0; c < (quintic ? 0 : n_out); ++c) {
          const double A = y0[c], m0 = hh * d0[c], B = y1[c], m1 = hh * d1[c];
          const double C = 3 * (B - A) - 2 * m0 - m1, Dd = 2 * (A - B) + m0 + m1;
          c0[c] = store_float ? real(float(A)) : real(A);
          c1[c] = store_float ? real(float(m0)) : real(m0);
          c2[c] = short_cd ? real(float(C)) : real(C);
          c3[c] = short_cd ? real(float(Dd)) : real(Dd);
        }
        // Measure the stored polynomial in double arithmetic, independently of
        // backend evaluation roundoff. Check both sides of every physical knot,
        // plus quarter/midpoints in up to 65 intervals per segment. This is a
        // sampled radial error, not a global bound or an energy/force tolerance.
        auto measure = [&](double tq, const double* y, const double* d) {
          const double r = r0 + tq * hh;
          if (r < rmin || r >= cut_rmax) return;
          const real* const cf = dst;
          const int64_t nc = n_out;
          const double ih = 1 / hh;
          const bool finite =
              quintic ? add_errors(nc, y, d, sc.data(),
                                   [=](int64_t c, double& v, double& dv) {
                                     v = quintic_val(cf + c, nc, tq);
                                     dv = quintic_der(cf + c, nc, tq) * ih;
                                   })
                      : add_errors(nc, y, d, sc.data(), [=](int64_t c, double& v, double& dv) {
                          const double A = cf[c], B = cf[nc + c], C = cf[2 * nc + c], Dd = cf[3 * nc + c];
                          v = A + tq * (B + tq * (C + tq * Dd));
                          dv = (B + tq * (2 * C + 3 * tq * Dd)) * ih;
                        });
          if (!finite) sc[0] = std::numeric_limits<double>::infinity();
        };
        measure(0, y0, d0);
        measure(1, y1, d1);
        for (; ti < tl.size() && tl[ti] / nt == k; ++ti)
          measure(kTs[tl[ti] % nt], &Ye[ti * size_t(n_out)], &De[ti * size_t(n_out)]);
        if (fill_packed) pack_row(dst, n_out, int64_t(row_bytes), rows_base + size_t(i) * row_bytes);
        if (fill_floats) {
          float* row = floats + i * nk * n_out;
          for (int64_t c = 0; c < n_out; ++c)
            for (int q = 0; q < nk; ++q) row[nk * c + q] = float(dst[q * n_out + c]);
        }
      }
    }
    double* slot = seg_sc.data() + slot_of(pi, sgi) * size_t(n_out);
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp critical(tm_table_sc)
#endif
    for (int64_t c = 0; c < n_out; ++c) slot[c] = std::max(slot[c], sc[size_t(c)]);
  }
  }
  // the stored-table error: the largest column maximum over its scale (as scaled_error)
  double stored_err = 0;
  for (size_t k = 0; k < n_slots; ++k)
    for (int64_t c = 0; c < n_out; ++c)
      stored_err = std::max(stored_err, scaled_error(seg_sc[k * size_t(n_out) + size_t(c)], colmax[size_t(c)]));
  if (prof) turbomace::prof_mark("spline tables end");
  if (prof) {
    int64_t redone = 0;  // segments of reused tables searched and filled again (the grid might have changed)
    for (int64_t pi = 0; pi < P; ++pi)
      if (old_of[size_t(pi)] >= 0)
        for (int sgi = 0; sgi < NS; ++sgi) redone += build[size_t(pi * NS + sgi)];
    fprintf(stderr, "spline tables: %lld pair(s) (%lld reused, %lld segments redone), %lld intervals, %lld columns: "
            "colmax %.1f ms, search %.1f ms (%lld MLP rows%s), fill %.1f ms (MLP %.1f thread-ms)\n", (long long)P,
            (long long)n_reused, (long long)redone, (long long)n_int, (long long)n_out, t_colmax, t_search,
            (long long)rows_searched.load(), probe ? ", probed" : "", ms_since(t_fill0), t_mlp);
  }
  if (!std::isfinite(stored_err))
    throw std::runtime_error("radial spline storage produced nonfinite values or derivatives");
  if (hi_float && stored_err > eng.opt.spline_tol) {
    // with float C and D the stored table misses the tolerance (a capped segment, or a tolerance near the float
    // floor): rebuild in double (the CPU then reads the 32-byte rows, as with TM_SPLINE_PACK=0)
    char buf[512];
    snprintf(buf, sizeof buf,
             "radial spline: the packed fp64 table (float32 t^2 and t^3 coefficients) has a stored-table sampled "
             "error %.3g above spline_tol %.3g; using float64 coefficients, which is slower (6-7%% per call on "
             "MACE-OMAT-0 medium). Raise spline_tol to keep the packed table, or set TM_SPLINE_PACK=0 to always use "
             "float64 coefficients.",
             stored_err, eng.opt.spline_tol);
    pack_notice = buf;
    table_cache.valid = false;
    return prepare_tables(n_elements, opt, present, last_err, store_float, pair_grid, incremental, false);
  }
  hi_float_used = hi_float;
  if (want_incr) {  // keep what a later build for more elements can reuse
    TableCache nc;
    nc.valid = true;
    nc.store_float = store_float;
    nc.hi_float = hi_float;
    nc.fine_steps = fine_steps;
    nc.quintic = quintic;
    nc.tol = eng.opt.spline_tol;
    nc.rmin = rmin;
    nc.NS = NS;
    nc.n_out = n_out;
    nc.packed = fill_packed;
    nc.floats = fill_floats;
    nc.rows = rows_all;
    nc.colmax = colmax;
    nc.entries.resize(size_t(P));
    for (int64_t pi = 0; pi < P; ++pi) {
      auto& en = nc.entries[size_t(pi)];
      en.a = keys[size_t(pi)].first;
      en.b = keys[size_t(pi)].second;
      en.nseg.assign(nseg.begin() + pi * NS, nseg.begin() + (pi + 1) * NS);
      en.capped.resize(size_t(NS));
      for (int sgi = 0; sgi < NS; ++sgi) en.capped[size_t(sgi)] = capped[size_t(pi * NS + sgi)] != 0;
      en.fail_min.assign(fail_min.begin() + pi * NS, fail_min.begin() + (pi + 1) * NS);
      en.cm = std::move(pair_cm[size_t(pi)]);
      en.seg_sc.assign(seg_sc.begin() + size_t(pi) * size_t(NS) * size_t(n_out),
                       seg_sc.begin() + size_t(pi + 1) * size_t(NS) * size_t(n_out));
      en.row0 = pseg_start[size_t(pi * (NS + 1))];
      en.rows = pseg_start[size_t(pi * (NS + 1) + NS)] - en.row0;
    }
    table_cache = std::move(nc);
  }
  float_rows = floats;
  last_err = std::max(last_err, stored_err);
  int capped_count = 0;  // segments capped in any table
  for (int sgi = 0; sgi < NS; ++sgi) {
    bool c = false;
    for (int64_t gi = 0; gi < NG; ++gi) c = c || capped[gi * NS + sgi];
    capped_count += c;
  }
  if (capped_count) {
    char buf[512];
    snprintf(buf, sizeof buf,
             "radial spline interpolation tolerance %.3g was not met in %d segment(s) at the "
             "4096-interval cap (interpolation estimate %.3g; stored-table sampled error %.3g). "
             "The capped tables remain in use; relax spline_tol or use exact radial mode on CPU.",
             eng.opt.spline_tol, capped_count, err_all, stored_err);
    accuracy_notice = buf;
  }
  if (stored_err > eng.opt.spline_tol) storage_notice = storage_error(stored_err, eng.opt.spline_tol, store_float);
  if (env_flag("TM_TABLE_HASH")) {  // FNV-1a of the table and its index arrays, for bit-for-bit A/B of two builds
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* p, size_t n) {
      const unsigned char* b = static_cast<const unsigned char*>(p);
      for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    };
    if (fill_packed) {  // the bytes of the rows as `table` would hold them (the hash of TM_TABLE_PACK_FILL=0)
      std::vector<real> row(size_t(4 * n_out));
      for (int64_t q = 0; q < rows_all; ++q) {
        unpack_row(packed.data() + size_t(q) * row_bytes, n_out, row.data());
        mix(row.data(), row.size() * sizeof(real));
      }
    } else if (fill_floats) {  // likewise
      std::vector<real> row(size_t(nk * n_out));
      for (int64_t q = 0; q < rows_all; ++q) {
        const float* f = floats + q * nk * n_out;
        for (int64_t c = 0; c < n_out; ++c)
          for (int k = 0; k < nk; ++k) row[size_t(k * n_out + c)] = real(f[nk * c + k]);
        mix(row.data(), row.size() * sizeof(real));
      }
    } else {
      mix(table.data(), table.size() * sizeof(real));
    }
    mix(pair_table.data(), pair_table.size() * sizeof(int32_t));
    mix(pseg_start.data(), pseg_start.size() * sizeof(int64_t));
    mix(pseg_n.data(), pseg_n.size() * sizeof(int32_t));
    mix(&stored_err, sizeof stored_err);
    fprintf(stderr, "TABLE_HASH %016llx rows %lld tables %lld err %.17g\n", (unsigned long long)h,
            (long long)rows_all, (long long)P, stored_err);
  }
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "%s: %lld pair tables x %.0f intervals%s x %lld cols, err %.2e, %.1f MB\n", label(),
            (long long)P, double(rows_all) / double(P), per_pair ? " (mean, per-pair grids)" : "",
            (long long)n_out, stored_err, bytes / 1048576.0);
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "%s: table base %p (mod 64 = %d), row stride %lld bytes%s\n", label(), (void*)rows_base,
            int(reinterpret_cast<uintptr_t>(rows_base) % 64), (long long)row_bytes, fill_packed ? " (packed)" : "");
}

// TM_TABLE_HASH for B-spline tables: FNV-1a of the table and its index arrays, as prepare_tables prints for cubic ones
void RadialOp::print_table_hash(double stored_err, int64_t rows, int64_t tables) const {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&h](const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  };
  mix(table.data(), table.size() * sizeof(real));
  mix(pair_table.data(), pair_table.size() * sizeof(int32_t));
  mix(pseg_start.data(), pseg_start.size() * sizeof(int64_t));
  mix(pseg_n.data(), pseg_n.size() * sizeof(int32_t));
  mix(&stored_err, sizeof stored_err);
  fprintf(stderr, "TABLE_HASH %016llx rows %lld tables %lld err %.17g\n", (unsigned long long)h, (long long)rows,
          (long long)tables, stored_err);
}

std::string RadialOp::over_budget(int64_t tables, int64_t bytes, int64_t budget, bool store_float) const {
  char buf[512];
  snprintf(buf, sizeof buf,
           "the %lld spline table(s) need %.0f MB, above the spline memory budget of %.0f MB: "
           "falling back to the exact radial MLP, which is slower (%s; it keeps the input of the network's "
           "last layer and its r derivative for every edge, %.1f KB per edge for this radial function). Use "
           "fewer distinct elements, raise spline_tol, or raise the budget "
           "with model.engine.set_options(True, spline_tol, budget_in_bytes).",
           (long long)tables, bytes / 1048576.0, budget / 1048576.0, kExactCostCpu,
           2.0 * double(rex_stored_width()) * double(store_float ? sizeof(float) : sizeof(real)) / 1024.0);
  return buf;
}

std::string RadialOp::storage_error(double err, double tol, bool store_float) {
  char buf[512];
  snprintf(buf, sizeof buf,
           "radial spline stored-table sampled error %.3g exceeds spline_tol %.3g with %s "
           "coefficients. The tables remain in use; coefficient rounding is included in this "
           "diagnostic but does not drive grid refinement. Use exact radial mode on CPU%s.",
           err, tol, store_float ? "float32" : "float64",
           store_float ? " or FP64 coefficients for a lower rounding floor" : "");
  return buf;
}

void RadialOp::set_bspline_grid(const std::vector<bspline::Run>& runs, int64_t P, int NS, int64_t pitch,
                                int64_t stride) {
  const double SL = cut_rmax / NS;
  const int64_t rows_all = runs.back().row0 + runs.back().rows();
  use_spline = bspl = true;
  bs_pitch = pitch;
  bs_stride = stride;
  partial_grid = false;
  fallback_notice.clear();
  accuracy_notice.clear();
  storage_notice.clear();
  table_cache.valid = false;
  hi_float_used = false;
  per_pair = true;
  nsp = NS;
  pseg_len = SL;
  inv_pseg_len = 1 / SL;
  seg_len = cut_rmax / kSeg;
  inv_seg_len = 1 / seg_len;
  std::fill(seg_start, seg_start + kSeg + 1, int64_t(0));
  std::fill(seg_n, seg_n + kSeg, int32_t(0));
  std::fill(seg_inv_h, seg_inv_h + kSeg, 0.0);
  n_int = rows_all;
  pseg_start.assign(size_t(P * (NS + 1)), rows_all);
  pseg_n.assign(size_t(P * NS), 0);
  pseg_inv_h.assign(size_t(P * NS), 0);
  for (const bspline::Run& r : runs)
    for (int s = r.s0; s < r.s1; ++s) {
      pseg_start[size_t(r.pi * (NS + 1) + s)] = r.row0 + int64_t(s - r.s0) * r.m;
      pseg_n[size_t(r.pi * NS + s)] = r.m;
      pseg_inv_h[size_t(r.pi * NS + s)] = double(r.m) / SL;
    }
  pseg_rec.assign(size_t(n_el) * n_el * NS, PairSeg{0.0, 0, 1});
  for (int64_t st = 0; st < int64_t(n_el) * n_el; ++st) {
    const int32_t tab = pair_table[size_t(st)];
    if (tab < 0) continue;
    for (int s = 0; s < NS; ++s)
      pseg_rec[size_t(st * NS + s)] = PairSeg{pseg_inv_h[size_t(tab * NS + s)],
                                              int32_t(pseg_start[size_t(tab * (NS + 1) + s)]), pseg_n[size_t(tab * NS + s)]};
  }
}

// The quintic B-spline tables (RadialOp::bspl): the same pairs, column scale and error measure as prepare_tables, the
// grids and coefficients of ../common/bspline_grid.hpp.
bool RadialOp::prepare_bspline(int n_elements, const Options& opt, const std::vector<int32_t>& present,
                               double& last_err, bool store_float, int64_t align) {
  for (double tol : bspline::targets(opt.spline_tol, store_float))
    if (build_bspline(n_elements, opt, tol, present, last_err, store_float, align)) return true;
  return false;
}

bool RadialOp::build_bspline(int n_elements, const Options& opt, double tol, const std::vector<int32_t>& present,
                             double& last_err, bool store_float, int64_t align) {
  const bspline::Build before = std::move(bs_build);
  std::decay_t<decltype(table)> old;
  if (bspl) old.swap(table);
  drop_bspline();
  if (!opt.spline || present.empty() || n_out <= 0) return false;
  const bool prof = turbomace::env_flag("TM_PROFILE");
  using clk = std::chrono::steady_clock;
  const auto t_start = clk::now();
  auto ms_since = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
  if (prof) turbomace::prof_mark("B-spline tables begin");
  n_el = n_elements;
  std::vector<std::pair<int, int>> pairs;
  std::vector<std::pair<int64_t, int64_t>> keys;
  assign_pairs(present, pairs, keys);
  const int64_t P = int64_t(pairs.size());
  const int NS = pair_segments();
  const double SL = cut_rmax / NS, rmin = opt.spline_rmin;
  // layout: 64-byte aligned rows
  if (align <= 0) align = store_float ? 16 : 8;
  const int64_t pitch = (n_out + align - 1) / align * align, stride = store_float ? 2 * pitch : pitch;
  blas_serial();
  auto eval_rows = [&](int64_t n, const double* rr, int64_t pi, double* Y, double* D, RexBuf<double>& buf) {
#ifdef TM_HIP_HOST_TABLES
    std::unique_lock<std::mutex> lock(libsci_table_mutex, std::defer_lock);
    if (libsci_host_tables()) lock.lock();
#endif
    const int32_t ps = pairs[size_t(pi)].first, pt = pairs[size_t(pi)].second;
    exact_rows<double>(n, rr, &ps, &pt, 0, Y, n_out, D, n_out, buf);
  };
  auto knot_r = [&](double r) { return std::min<double>(std::max<double>(r, 1e-4), cut_rmax * (1 - 1e-12)); };
  // column maxima over 600 radii, as prepare_tables
  auto columns = [&](const std::vector<int64_t>& list, std::vector<bspline::PairTable>& tables) {
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel if (list.size() > 1)
#endif
    {
      std::vector<double> rr(600), Y(size_t(600 * n_out));
      RexBuf<double> buf;
      for (int k = 0; k < 600; ++k) rr[size_t(k)] = rmin + (cut_rmax - rmin) * (k + 0.5) / 600;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp for schedule(dynamic, 1)
#endif
      for (int64_t q = 0; q < int64_t(list.size()); ++q) {
        const int64_t pi = list[size_t(q)];
        std::vector<double>& cm = tables[size_t(pi)].columns;
        cm.assign(size_t(n_out), 0.0);
        eval_rows(600, rr.data(), pi, Y.data(), nullptr, buf);
        for (int k = 0; k < 600; ++k)
          for (int64_t c = 0; c < n_out; ++c)
            cm[size_t(c)] = std::max(cm[size_t(c)], std::abs(Y[size_t(k * n_out + c)]));
      }
    }
  };
  bspline::Maps maps;
  struct Scratch {
    RexBuf<double> buf;
    std::vector<double> rr, Y, D, X, C, worst;
    std::vector<std::pair<int64_t, double>> at;  // test points: (interval of the run, t)
  };
  // A run's coefficients in fp64, C [M + 5][n_out], and the exact rows of its test points, Y and D from row M + 5 on
  auto solve_run = [&](const bspline::Run& r, const std::vector<double>& map, Scratch& sc) {
    const int64_t M = r.intervals(), n = r.rows();
    const double a = r.s0 * SL, h = SL / r.m;
    sc.at.clear();
    const auto points = bspline::test_points(r.m);
    for (int s = r.s0; s < r.s1; ++s)
      for (const auto& [k, t] : points) sc.at.push_back({int64_t(s - r.s0) * r.m + k, t});
    const std::vector<double> x = bspline::data_points(M);
    const int64_t rows = n + int64_t(sc.at.size());
    sc.rr.resize(size_t(rows));
    sc.Y.resize(size_t(rows * n_out));
    sc.D.resize(size_t(rows * n_out));
    sc.X.resize(size_t(n * n_out));
    sc.C.resize(size_t(n * n_out));
    for (int64_t k = 0; k < n; ++k) sc.rr[size_t(k)] = knot_r(a + x[size_t(k)] * h);
    for (size_t q = 0; q < sc.at.size(); ++q) sc.rr[size_t(n) + q] = a + (double(sc.at[q].first) + sc.at[q].second) * h;
    eval_rows(rows, sc.rr.data(), r.pi, sc.Y.data(), sc.D.data(), sc.buf);
    for (int64_t k = 0; k < n; ++k) {
      const bool slope = bspline::data_is_slope(M, k);
      const double* from = (slope ? sc.D.data() : sc.Y.data()) + k * n_out;
      double* to = sc.X.data() + k * n_out;
      const double f = slope ? h : 1;
      for (int64_t c = 0; c < n_out; ++c) to[c] = f * from[c];
    }
    blas::gemm(false, false, n, n_out, n, 1.0, map.data(), n, sc.X.data(), n_out, 0.0, sc.C.data(), n_out);
  };
  // The errors of a run at its test points from spline_rmin on, the largest of each column in sc.worst: segment(s) is
  // called after the points of each segment s. rows(k) gives the six rows an interval k of the run reads: coefficients,
  // or with diff five rows of differences and the third row of coefficients.
  auto run_error = [&](const bspline::Run& r, Scratch& sc, bool diff, auto&& rows, auto&& segment) {
    const double ih = double(r.m) / SL;
    sc.worst.assign(size_t(n_out), 0.0);
    for (size_t q = 0; q < sc.at.size(); ++q) {
      const int64_t s = sc.at[q].first / r.m;
      const size_t row = size_t(r.rows()) + q;
      if (!(sc.rr[row] < rmin)) {
        const double t = sc.at[q].second;
        double w[6] = {}, d[6] = {};
        if (diff) {
          bspline::value_weights(t, w);
          bspline::slope_weights(t, d);
          w[5] = 1;
        } else {
          bspline::weights(t, w);
          bspline::derivative_weights(t, d);
        }
        for (double& v : d) v *= ih;
        const auto z = rows(sc.at[q].first);
        const auto *z0 = z[0], *z1 = z[1], *z2 = z[2], *z3 = z[3], *z4 = z[4], *z5 = z[5];
        const bool finite = add_errors(n_out, sc.Y.data() + row * size_t(n_out), sc.D.data() + row * size_t(n_out),
                                       sc.worst.data(), [=](int64_t c, double& v, double& dv) {
          v = w[0] * z0[c] + w[1] * z1[c] + w[2] * z2[c] + w[3] * z3[c] + w[4] * z4[c] + w[5] * z5[c];
          dv = d[0] * z0[c] + d[1] * z1[c] + d[2] * z2[c] + d[3] * z3[c] + d[4] * z4[c] + d[5] * z5[c];
        });
        if (!finite) sc.worst[0] = std::numeric_limits<double>::infinity();
      }
      if (q + 1 == sc.at.size() || sc.at[q + 1].first / r.m != s) segment(s);
    }
  };
  auto checked = [&](int s) { return (s + 1) * SL > rmin; };
  std::atomic<int64_t> rows_searched{0};
  auto run_errors = [&](const std::vector<bspline::Run>& runs, const std::vector<double>& scale,
                        std::vector<bspline::SegmentError>& e) {
    std::vector<size_t> at(runs.size() + 1, 0);
    std::vector<const std::vector<double>*> map(runs.size());
    for (size_t k = 0; k < runs.size(); ++k) {
      at[k + 1] = at[k] + size_t(runs[k].s1 - runs[k].s0);
      map[k] = &maps.get(runs[k].intervals());
    }
    e.assign(at.back(), {});
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel if (runs.size() > 1)
#endif
    {
      Scratch sc;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp for schedule(dynamic, 1)
#endif
      for (int64_t k = 0; k < int64_t(runs.size()); ++k) {
        const bspline::Run& r = runs[size_t(k)];
        solve_run(r, *map[size_t(k)], sc);
        if (prof) rows_searched += int64_t(sc.rr.size());
        run_error(r, sc, false, [&](int64_t q) {
          std::array<const double*, 6> z;
          for (int j = 0; j < 6; ++j) z[size_t(j)] = sc.C.data() + (q + j) * n_out;
          return z;
        }, [&](int64_t s) {
          bspline::SegmentError& err = e[at[size_t(k)] + size_t(s)];
          for (int64_t c = 0; c < n_out; ++c) {
            const double v = sc.worst[size_t(c)] / scale[size_t(c)];
            if (v > err.e) err = {v, sc.worst[size_t(c)], int32_t(c)};
          }
          std::fill(sc.worst.begin(), sc.worst.end(), 0.0);
        });
      }
    }
  };
  bspline::Build now;
  now.tol = tol;
  now.rmin = rmin;
  now.NS = NS;
  now.n_out = n_out;
  now.pitch = pitch;
  now.stride = stride;
  std::vector<double> scale;
  if (!bspline::plan(now, !old.empty() && env_on("TM_TABLE_INCR") ? before : bspline::Build{}, keys, columns, checked,
                     run_errors, scale))
    return false;
  const double t_search = ms_since(t_start);
  std::vector<bspline::Run> runs;
  std::vector<int64_t> fresh;  // runs to fill
  int64_t reused = 0;
  for (const bspline::PairTable& t : now.pairs) {
    reused += t.from >= 0;
    for (const bspline::Run& r : t.runs) {
      if (t.from < 0) fresh.push_back(int64_t(runs.size()));
      runs.push_back(r);
    }
  }
  const int64_t rows_all = runs.back().row0 + runs.back().rows();
  if (rows_all >= (int64_t(1) << 31)) return false;
  if (const int64_t bytes = rows_all * stride * int64_t(store_float ? sizeof(float) : sizeof(real));
      bytes > opt.spline_mem_budget) {
    fallback_notice = over_budget(P, bytes, opt.spline_mem_budget, store_float);
    return false;
  }
  const auto t_fill0 = clk::now();
  set_bspline_grid(runs, P, NS, pitch, stride);
  table.resize(size_t(rows_all * stride));
  for (const bspline::PairTable& t : now.pairs)
    if (t.from >= 0)
      std::copy_n(old.data() + size_t(before.pairs[size_t(t.from)].row0() * stride), size_t(t.rows() * stride),
                  table.data() + size_t(t.row0() * stride));
  std::decay_t<decltype(old)>().swap(old);
  // The coefficients again, stored, and the sampled error of the stored numbers (their rounding included)
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel
#endif
  {
    Scratch sc;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp for schedule(dynamic, 1)
#endif
    for (int64_t k = 0; k < int64_t(fresh.size()); ++k) {
      const bspline::Run& r = runs[size_t(fresh[size_t(k)])];
      solve_run(r, maps.of.at(r.intervals()), sc);
      const int64_t n = r.rows();
      real* const rows = table.data() + size_t(r.row0) * size_t(stride);
      for (int64_t q = 0; q < n; ++q) {
        real* dst = rows + q * stride;
        const double* c0 = sc.C.data() + q * n_out;
        std::fill(dst, dst + stride, real(0));
        for (int64_t c = 0; c < n_out; ++c) dst[c] = store_float ? real(float(c0[c])) : real(c0[c]);
        if (store_float && q + 1 < n)
          for (int64_t c = 0; c < n_out; ++c) dst[pitch + c] = real(float(c0[n_out + c] - c0[c]));
      }
      run_error(r, sc, store_float, [&](int64_t q) {
        std::array<const real*, 6> z;
        const real* p = rows + q * stride;
        for (int j = 0; j < (store_float ? 5 : 6); ++j) z[size_t(j)] = p + j * stride + (store_float ? pitch : 0);
        if (store_float) z[5] = p + 2 * stride;
        return z;
      }, [](int64_t) {});
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp critical(tm_bspline_stored)
#endif
      {
        std::vector<double>& worst = now.pairs[size_t(r.pi)].stored;
        worst.resize(size_t(n_out), 0.0);
        for (int64_t c = 0; c < n_out; ++c) worst[size_t(c)] = std::max(worst[size_t(c)], sc.worst[size_t(c)]);
      }
    }
  }
  const double stored_err = bspline::stored_error(now, scale);
  if (!std::isfinite(stored_err))
    throw std::runtime_error("radial spline storage produced nonfinite values or derivatives");
  last_err = std::max(last_err, stored_err);
  if (stored_err > opt.spline_tol) storage_notice = storage_error(stored_err, opt.spline_tol, store_float);
  bs_build = std::move(now);
  if (prof) {
    turbomace::prof_mark("B-spline tables end");
    fprintf(stderr, "B-spline tables: %lld pair(s) (%lld reused, %lld built), %lld runs, %lld rows, %lld columns: "
            "search %.1f ms (%lld MLP rows), fill %.1f ms\n", (long long)P, (long long)reused, (long long)(P - reused),
            (long long)runs.size(), (long long)rows_all, (long long)n_out, t_search, (long long)rows_searched.load(),
            ms_since(t_fill0));
  }
  if (env_flag("TM_TABLE_HASH")) print_table_hash(stored_err, rows_all, P);
  if (env_flag("TM_DEBUG")) {
    for (int64_t pi = 0; pi < P; ++pi) {
      fprintf(stderr, "radial B-spline grid %d-%d:", pairs[size_t(pi)].first, pairs[size_t(pi)].second);
      for (const bspline::Run& r : bs_build.pairs[size_t(pi)].runs) fprintf(stderr, " %dx%d", r.s1 - r.s0, r.m);
      fprintf(stderr, "\n");
    }
    fprintf(stderr, "%s: %lld quintic B-spline tables x %.0f rows (mean) x %lld cols, err %.2e, %.1f MB\n", label(),
            (long long)P, double(rows_all) / double(P), (long long)n_out, stored_err,
            double(table.size() * (store_float ? sizeof(float) : sizeof(real))) / 1048576.0);
  }
  return true;
}

void RadialOp::xg_rows(int64_t n, const double* xs, double* out, double* dout, RexBuf<double>& buf) const {
  if (n <= 0) return;
  const int64_t nb = n_basis;
  buf.bv.resize(size_t(n * nb));
  buf.bd.resize(size_t(n * nb));
  for (int64_t i = 0; i < n; ++i) basis_eval(xs[i], buf.bv.data() + i * nb, buf.bd.data() + i * nb);
  buf.X.resize(size_t(2 * n * hidden_width));
  buf.Z.resize(size_t(2 * n * hidden_width));
  for (const Group& G : groups) {  // no element-pair inputs (xtable_eligible)
    int64_t w = nb;
    double* x = buf.X.data();
    double* z = buf.Z.data();
    std::memcpy(x, buf.bv.data(), size_t(n * nb) * sizeof(double));
    std::memcpy(x + n * nb, buf.bd.data(), size_t(n * nb) * sizeof(double));
    double* ov = out + G.col;
    double* od = dout + G.col;
    const size_t nl = G.layers.size();
    bool written = false;
    for (size_t j = 0; j < nl; ++j) {  // as exact_rows: values in rows [0, n), d/dx in rows [n, 2n)
      const Layer& L = G.layers[j];
      const int64_t wo = L.n_out;
      if (j + 1 == nl && wo == G.ncol) {
        blas::gemm(false, false, n, wo, w, 1.0, x, w, L.W.data(), wo, 0.0, ov, n_out);
        blas::gemm(false, false, n, wo, w, 1.0, x + n * w, w, L.W.data(), wo, 0.0, od, n_out);
        rex_layer<double>(L, n, ov, n_out, od, n_out);
        written = true;
      } else {
        blas::gemm(false, false, 2 * n, wo, w, 1.0, x, w, L.W.data(), wo, 0.0, z, wo);
        rex_layer<double>(L, n, z, wo, z + n * wo, wo);
        std::swap(x, z);
        w = wo;
      }
    }
    if (!written)
      for (int64_t i = 0; i < n; ++i)
        for (int64_t o = 0; o < G.ncol; ++o) {
          ov[i * n_out + o] = x[i * w + o];
          od[i * n_out + o] = x[(n + i) * w + o];
        }
    if (G.post == 1)  // tanh(x^2)
      for (int64_t i = 0; i < n; ++i)
        for (int64_t o = 0; o < G.ncol; ++o) {
          double& v = ov[i * n_out + o];
          double& dv = od[i * n_out + o];
          const double tt = std::tanh(v * v);
          dv = (1 - tt * tt) * 2 * v * dv;
          v = tt;
        }
  }
}

// One table of G in the transformed distance x for every element pair. The grid is chosen in x, segment by
// segment, against the error the table makes in R and dR/dr of the pairs: an error (eG, eG') of G at x is an error
// eG cut(r) of R and eG' x'(r) cut(r) + eG cut'(r) of dR/dr at every (pair, r) with x_st(r) = x. Per segment of x the
// search bounds these with the largest cut, |x'| cut and |cut'| over the pairs' distances r >= spline_rmin that fall
// in it, and applies the per-pair tables' criterion (value and 0.1 A x derivative error relative to each column's
// maximum of |R|, same column maxima). The stored table is then checked again in r, per pair, at 2048 other distances
// against the exact radial MLP; it is not kept when a segment is capped or that check exceeds 1.5 x the tolerance.
bool RadialOp::prepare_xtable(int n_elements, const Options& opt, const std::vector<int32_t>& present,
                              double& last_err, bool store_float, bool hi_float) {
  hi_float = hi_float && !store_float;
  // one pair per distinct transform: the transforms see the pair only through radii[s] + radii[t]
  std::vector<std::pair<int, int>> pairs;
  std::vector<double> sums;
  for (size_t i = 0; i < present.size(); ++i)
    for (size_t j = i; j < present.size(); ++j) {
      const double sum = radii[present[i]] + radii[present[j]];
      if (std::find(sums.begin(), sums.end(), sum) == sums.end()) {
        sums.push_back(sum);
        pairs.push_back({present[i], present[j]});
      }
    }
  const int64_t P = int64_t(pairs.size());
  if (P < 2) return false;  // one per-pair table serves every pair already, without the per-edge transform
  const bool prof = turbomace::env_flag("TM_PROFILE");
  using clk = std::chrono::steady_clock;
  const auto t_start = clk::now();
  auto ms_since = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
  if (prof) turbomace::prof_mark("spline x-table begin");
  const double rmin = opt.spline_rmin, tol = opt.spline_tol;
  const int NS = pair_segments();
  blas_serial();
  // x, x', cut and cut' of every pair on a fine grid of r over (0, r_max): the x range of the table, and per segment
  // of x the largest cut, |x'| cut and |cut'| over the distances r >= rmin that fall in it (a sample interval that
  // spans several segments counts for each of them)
  constexpr int kR = 16384;
  std::vector<double> rr(kR + 1), xs(size_t(P) * (kR + 1)), dxs(xs.size()), cs(kR + 1), dcs(kR + 1);
  for (int k = 0; k <= kR; ++k) {
    rr[size_t(k)] = std::min(1e-4 + (cut_rmax - 1e-4) * k / kR, cut_rmax * (1 - 1e-12));
    poly_cutoff(rr[size_t(k)], cut_rmax, cut_p, cs[size_t(k)], dcs[size_t(k)]);
  }
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int64_t p = 0; p < P; ++p)
    for (int k = 0; k <= kR; ++k)
      transformed(rr[size_t(k)], pairs[size_t(p)].first, pairs[size_t(p)].second, xs[size_t(p * (kR + 1) + k)],
                  dxs[size_t(p * (kR + 1) + k)]);
  double xlo = std::numeric_limits<double>::infinity(), xhi = -xlo;
  for (size_t i = 0; i < xs.size(); ++i) {
    if (!std::isfinite(xs[i]) || !std::isfinite(dxs[i])) return false;
    xlo = std::min(xlo, xs[i]);
    xhi = std::max(xhi, xs[i]);
  }
  if (!(xhi > xlo)) return false;
  const double margin = 1e-6 * (xhi - xlo);
  xlo -= margin;
  xhi += margin;
  const double SL = (xhi - xlo) / NS;
  std::vector<double> Wv(size_t(NS), 0.0), Wd(size_t(NS), 0.0), Wc(size_t(NS), 0.0);
  auto seg_of = [&](double x) { return std::min(NS - 1, std::max(0, int((x - xlo) / SL))); };
  for (int64_t p = 0; p < P; ++p)
    for (int k = 0; k < kR; ++k) {
      if (rr[size_t(k)] < rmin) continue;
      const size_t a = size_t(p * (kR + 1) + k);
      const double wv = std::max(cs[size_t(k)], cs[size_t(k + 1)]);
      const double wd = std::max(std::abs(dxs[a]) * cs[size_t(k)], std::abs(dxs[a + 1]) * cs[size_t(k + 1)]);
      const double wc = std::max(std::abs(dcs[size_t(k)]), std::abs(dcs[size_t(k + 1)]));
      int g0 = seg_of(xs[a]), g1 = seg_of(xs[a + 1]);
      if (g0 > g1) std::swap(g0, g1);
      for (int g = g0; g <= g1; ++g) {
        Wv[size_t(g)] = std::max(Wv[size_t(g)], wv);
        Wd[size_t(g)] = std::max(Wd[size_t(g)], wd);
        Wc[size_t(g)] = std::max(Wc[size_t(g)], wc);
      }
    }
  const double t_range = prof ? ms_since(t_start) : 0;
  // column scale: as the per-pair tables, the largest |R| of each column over 600 radii of every pair
  std::vector<double> colmax(size_t(n_out), 0.0);
  {
    std::vector<std::vector<double>> pcm(static_cast<size_t>(P));
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel if (P > 1)
#endif
    {
      std::vector<double> r6(600), Y(size_t(600 * n_out));
      RexBuf<double> buf;
      for (int k = 0; k < 600; ++k) r6[size_t(k)] = rmin + (cut_rmax - rmin) * (k + 0.5) / 600;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp for schedule(dynamic, 1)
#endif
      for (int64_t p = 0; p < P; ++p) {
        const int32_t ps = pairs[size_t(p)].first, pt = pairs[size_t(p)].second;
        exact_rows<double>(600, r6.data(), &ps, &pt, 0, Y.data(), n_out, nullptr, n_out, buf);
        std::vector<double> cm(size_t(n_out), 0.0);
        for (int k = 0; k < 600; ++k)
          for (int64_t c = 0; c < n_out; ++c) cm[size_t(c)] = std::max(cm[size_t(c)], std::abs(Y[size_t(k * n_out + c)]));
        pcm[size_t(p)] = std::move(cm);
      }
    }
    for (int64_t p = 0; p < P; ++p)
      for (int64_t c = 0; c < n_out; ++c) colmax[size_t(c)] = std::max(colmax[size_t(c)], pcm[size_t(p)][size_t(c)]);
    double gmax = 0;
    for (double v : colmax) gmax = std::max(gmax, v);
    for (double& v : colmax) v = std::max(v, 1e-6 * gmax);
  }
  // the error of G (value e, derivative de in x) at a point of segment g, in the per-pair tables' measure of R
  auto werr = [&](int g, double e, double de, double scale) {
    const double ae = std::abs(e), ad = std::abs(de);
    return std::max(scaled_error(ae * Wv[size_t(g)], scale),
                    scaled_error(0.1 * (ad * Wd[size_t(g)] + ae * Wc[size_t(g)]), scale));
  };
  static constexpr double kTs[3] = {0.25, 0.5, 0.75};
  struct Scratch {
    RexBuf<double> buf;
    std::vector<double> xx, Y, D;
    std::vector<int> ks;
  };
  // sampled interpolation error of segment g with n intervals (as the per-pair search: both knots and the quarter,
  // mid and three-quarter points of up to 65 intervals)
  auto seg_err = [&](int g, int32_t n, Scratch& sc) {
    if (Wv[size_t(g)] == 0 && Wd[size_t(g)] == 0 && Wc[size_t(g)] == 0) return 0.0;  // no distance >= rmin here
    const double a = xlo + g * SL, hh = SL / n;
    const int stride = std::max(1, n / 64);
    auto& ks = sc.ks;
    ks.clear();
    for (int k = 0; k < n; k = k == n - 1 ? n : std::min(k + stride, n - 1)) ks.push_back(k);
    const int64_t m = int64_t(ks.size()), rows = 5 * m;
    sc.xx.resize(size_t(rows));
    sc.Y.resize(size_t(rows * n_out));
    sc.D.resize(size_t(rows * n_out));
    for (int64_t q = 0; q < m; ++q) {
      const double x0 = a + ks[size_t(q)] * hh;
      sc.xx[size_t(5 * q)] = x0;
      sc.xx[size_t(5 * q + 1)] = x0 + hh;
      for (int j = 0; j < 3; ++j) sc.xx[size_t(5 * q + 2 + j)] = x0 + kTs[j] * hh;
    }
    xg_rows(rows, sc.xx.data(), sc.Y.data(), sc.D.data(), sc.buf);
    double err = 0;
    for (int64_t q = 0; q < m; ++q) {
      const double* y0 = &sc.Y[size_t(5 * q * n_out)];
      const double* d0 = &sc.D[size_t(5 * q * n_out)];
      const double* y1 = y0 + n_out;
      const double* d1 = d0 + n_out;
      for (int j = 0; j < 3; ++j) {
        const double t = kTs[j];
        const double* ye = y0 + (2 + j) * n_out;
        const double* de = d0 + (2 + j) * n_out;
        for (int64_t c = 0; c < n_out; ++c) {
          const double A = y0[c], m1 = hh * d1[c], B = hh * d0[c];
          double C = 3 * (y1[c] - A) - 2 * B - m1, Dd = 2 * (A - y1[c]) + B + m1;
          if (hi_float) {
            C = double(float(C));
            Dd = double(float(Dd));
          }
          const double v = A + t * (B + t * (C + t * Dd));
          const double dv = (B + t * (2 * C + 3 * t * Dd)) / hh;
          err = std::max(err, werr(g, v - ye[c], dv - de[c], colmax[size_t(c)]));
        }
      }
    }
    return err;
  };
  const auto t_search0 = clk::now();
  std::vector<int32_t> nseg(size_t(NS), 1);
  std::vector<double> gerr(size_t(NS), 0.0);
  const bool fine_steps = env_on("TM_GRID_STEPS");
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int g = 0; g < NS; ++g) {
    Scratch sc;
    int32_t n = 1;
    double err = 0;
    for (; n <= 4096; n *= 2) {
      err = seg_err(g, n, sc);
      if (err <= tol || !std::isfinite(err)) break;
    }
    n = std::min<int32_t>(n, 4096);  // capped: the stored error below exceeds tol, so the x-table is not kept
    if (fine_steps && std::isfinite(err) && n >= 8 && err <= tol)  // 5/8, 3/4, 7/8 of the power of two
      for (int m : {5 * n / 8, 3 * n / 4, 7 * n / 8}) {
        const double e = seg_err(g, m, sc);
        if (std::isfinite(e) && e <= tol) {
          n = m;
          err = e;
          break;
        }
      }
    nseg[size_t(g)] = n;
    gerr[size_t(g)] = err;
  }
  for (double e : gerr)  // a segment that misses tol at the 4096-interval cap: the per-pair tables
    if (!std::isfinite(e) || e > tol) return false;
  const double t_search = prof ? ms_since(t_search0) : 0;
  int64_t rows_all = 0;
  for (int g = 0; g < NS; ++g) rows_all += nseg[size_t(g)];
  const int64_t bytes = rows_all * 4 * n_out * int64_t(store_float ? sizeof(float) : sizeof(real));
  if (bytes > opt.spline_mem_budget) return false;  // the caller keeps the per-pair tables or their exact fallback
  // layout: the per-pair fields with one table
  n_el = n_elements;
  use_spline = true;
  fallback_notice.clear();
  accuracy_notice.clear();
  storage_notice.clear();
  table_cache.valid = false;
  pair_table.assign(size_t(n_el) * n_el, -1);
  for (int32_t s : present)
    for (int32_t t : present) pair_table[size_t(s) * n_el + t] = 0;
  per_pair = true;
  nsp = NS;
  pseg_len = SL;
  inv_pseg_len = 1 / SL;
  seg_len = cut_rmax / kSeg;
  inv_seg_len = 1 / seg_len;
  std::fill(seg_start, seg_start + kSeg + 1, int64_t(0));
  std::fill(seg_n, seg_n + kSeg, int32_t(0));
  std::fill(seg_inv_h, seg_inv_h + kSeg, 0.0);
  pseg_start.assign(size_t(NS + 1), 0);
  pseg_n.assign(size_t(NS), 0);
  pseg_inv_h.assign(size_t(NS), 0.0);
  pseg_rec.clear();
  n_int = 0;
  for (int g = 0; g < NS; ++g) {
    pseg_start[size_t(g)] = n_int;
    pseg_n[size_t(g)] = nseg[size_t(g)];
    pseg_inv_h[size_t(g)] = double(nseg[size_t(g)]) / SL;
    n_int += nseg[size_t(g)];
  }
  pseg_start[size_t(NS)] = n_int;
  xt0 = xlo;
  const auto t_fill0 = clk::now();
  table.clear();
  table.shrink_to_fit();
  drop_packed();  // packed rows of an earlier per-pair build: prepare() packs this table afterwards
  table.resize(size_t(rows_all * 4 * n_out));
  // fill: one task per (segment, block of up to 128 intervals); the stored polynomial is measured as in the search
  // (both knots and the sampled quarter/midpoints), in the same weighted measure
  constexpr int64_t kFill = 128;
  std::vector<std::pair<int, int64_t>> tasks;
  for (int g = 0; g < NS; ++g)
    for (int64_t l0 = 0; l0 < nseg[size_t(g)]; l0 += kFill) tasks.push_back({g, l0});
  double stored_w = 0;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) reduction(max : stored_w)
#endif
  for (int64_t task = 0; task < int64_t(tasks.size()); ++task) {
    const int g = tasks[size_t(task)].first;
    const int64_t l0 = tasks[size_t(task)].second, ns = nseg[size_t(g)], nl = std::min(kFill, ns - l0);
    const double hh = SL / ns, a = xlo + g * SL;
    RexBuf<double> buf;
    std::vector<double> xx(size_t(nl + 1)), Y(size_t((nl + 1) * n_out)), D(Y.size()), te, Ye, De;
    std::vector<int64_t> tl;
    for (int64_t k = 0; k <= nl; ++k) xx[size_t(k)] = a + (l0 + k) * hh;
    xg_rows(nl + 1, xx.data(), Y.data(), D.data(), buf);
    const int64_t stride = std::max<int64_t>(1, ns / 64);
    for (int64_t k = 0; k < nl; ++k)
      if ((l0 + k) % stride == 0 || l0 + k == ns - 1)
        for (int j = 0; j < 3; ++j) {
          tl.push_back(k * 3 + j);
          te.push_back(a + (l0 + k + kTs[j]) * hh);
        }
    Ye.resize(te.size() * size_t(n_out));
    De.resize(te.size() * size_t(n_out));
    xg_rows(int64_t(te.size()), te.data(), Ye.data(), De.data(), buf);
    const bool measured = !(Wv[size_t(g)] == 0 && Wd[size_t(g)] == 0 && Wc[size_t(g)] == 0);
    double err = 0;
    size_t ti = 0;
    for (int64_t k = 0; k < nl; ++k) {
      const double* y0 = &Y[size_t(k * n_out)];
      const double* d0 = &D[size_t(k * n_out)];
      const double* y1 = y0 + n_out;
      const double* d1 = d0 + n_out;
      real* dst = table.data() + size_t(pseg_start[size_t(g)] + l0 + k) * 4 * size_t(n_out);
      for (int64_t c = 0; c < n_out; ++c) {
        const double A = y0[c], m0 = hh * d0[c], B = y1[c], m1 = hh * d1[c];
        const double cf[4] = {A, m0, 3 * (B - A) - 2 * m0 - m1, 2 * (A - B) + m0 + m1};
        for (int q = 0; q < 4; ++q)
          dst[q * n_out + c] = store_float || (hi_float && q >= 2) ? real(float(cf[q])) : real(cf[q]);
      }
      auto measure = [&](double tq, const double* y, const double* d) {
        for (int64_t c = 0; c < n_out; ++c) {
          const double A = dst[c], B = dst[n_out + c], C = dst[2 * n_out + c], Dd = dst[3 * n_out + c];
          const double v = A + tq * (B + tq * (C + tq * Dd));
          const double dv = (B + tq * (2 * C + 3 * tq * Dd)) / hh;
          err = std::max(err, werr(g, v - y[c], dv - d[c], colmax[size_t(c)]));
        }
      };
      if (!measured) {
        for (; ti < tl.size() && tl[ti] / 3 == k; ++ti) {}
        continue;
      }
      measure(0, y0, d0);
      measure(1, y1, d1);
      for (; ti < tl.size() && tl[ti] / 3 == k; ++ti)
        measure(kTs[tl[ti] % 3], &Ye[ti * size_t(n_out)], &De[ti * size_t(n_out)]);
    }
    stored_w = std::max(stored_w, err);
  }
  const double t_fill = prof ? ms_since(t_fill0) : 0;
  // the stored table in r, per pair, against the exact radial MLP: the per-pair tables' measure at 2048 distances
  // in [rmin, r_max) of every pair
  const auto t_check0 = clk::now();
  constexpr int kV = 2048;
  std::vector<double> perr(size_t(P), 0.0);
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int64_t p = 0; p < P; ++p) {
    RexBuf<double> buf;
    std::vector<double> rv(kV), Y(size_t(kV * n_out)), D(Y.size());
    std::vector<double> ys(static_cast<size_t>(n_out)), ds(static_cast<size_t>(n_out));
    for (int k = 0; k < kV; ++k) rv[size_t(k)] = rmin + (cut_rmax - rmin) * (k + 0.5) / kV;
    const int32_t ps = pairs[size_t(p)].first, pt = pairs[size_t(p)].second;
    exact_rows<double>(kV, rv.data(), &ps, &pt, 0, Y.data(), n_out, D.data(), n_out, buf);
    double err = 0;
    for (int k = 0; k < kV; ++k) {
      xspline_eval<double>(ps, pt, rv[size_t(k)], 0, n_out, ys.data(), ds.data());
      for (int64_t c = 0; c < n_out; ++c) {
        err = std::max(err, scaled_error(ys[size_t(c)] - Y[size_t(k * n_out + c)], colmax[size_t(c)]));
        err = std::max(err, scaled_error(0.1 * (ds[size_t(c)] - D[size_t(k * n_out + c)]), colmax[size_t(c)]));
      }
    }
    perr[size_t(p)] = err;
  }
  double stored_r = 0;
  for (double e : perr) stored_r = std::max(stored_r, e);
  const double t_check = prof ? ms_since(t_check0) : 0;
  // The stored-table error is the one sampled in x (at the search's points, as the per-pair tables report theirs);
  // the check in r samples other points, so it lands at the tolerance's level from either side and serves as a
  // guard only.
  const double stored_err = stored_w;
  if (prof) {
    turbomace::prof_mark("spline x-table end");
    fprintf(stderr, "spline tables: x-table for %lld pair(s), %lld intervals, %lld columns: range %.1f ms, search %.1f "
            "ms, fill %.1f ms, check %.1f ms\n", (long long)P, (long long)rows_all, (long long)n_out, t_range,
            t_search, t_fill, t_check);
  }
  auto give_up = [&] {  // nothing of the x-table is kept
    xtab = false;
    use_spline = false;
    table.clear();
    table.shrink_to_fit();
    return false;
  };
  if (!std::isfinite(stored_err) || !std::isfinite(stored_r)) return give_up();
  if (hi_float && stored_err > tol) {  // float C and D miss the tolerance: the table in double, as the per-pair build
    char buf[512];
    snprintf(buf, sizeof buf,
             "radial spline: the packed fp64 table (float32 t^2 and t^3 coefficients) has a stored-table sampled "
             "error %.3g above spline_tol %.3g; using float64 coefficients, which is slower (6-7%% per call on "
             "MACE-OMAT-0 medium). Raise spline_tol to keep the packed table, or set TM_SPLINE_PACK=0 to always use "
             "float64 coefficients.",
             stored_err, tol);
    const bool ok = prepare_xtable(n_elements, opt, present, last_err, store_float, false);
    if (ok) pack_notice = buf;
    return ok;
  }
  if (stored_r > 1.5 * std::max(tol, stored_err)) {  // the error in r between the search's samples
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "%s: x-table error in r %.2e above 1.5 x max(spline_tol %.2e, sampled error %.2e): per-pair "
              "tables\n", label(), stored_r, tol, stored_err);
    return give_up();
  }
  // float32 coefficients (the rounding floor): kept, with the per-pair tables' notice
  if (stored_err > tol) storage_notice = storage_error(stored_err, tol, store_float);
  xtab = true;
  hi_float_used = hi_float;
  last_err = std::max(last_err, stored_err);
  if (env_flag("TM_TABLE_HASH")) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void* p, size_t n) {
      const unsigned char* b = static_cast<const unsigned char*>(p);
      for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    };
    mix(table.data(), table.size() * sizeof(real));
    mix(pseg_start.data(), pseg_start.size() * sizeof(int64_t));
    mix(&xt0, sizeof xt0);
    mix(&stored_err, sizeof stored_err);
    fprintf(stderr, "TABLE_HASH %016llx rows %lld tables 1 err %.17g\n", (unsigned long long)h, (long long)rows_all,
            stored_err);
  }
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "%s: 1 x-table for %lld pair transform(s) x %lld intervals x %lld cols, x in [%.4g, %.4g], "
            "err %.2e (sampled in x %.2e, in r %.2e), %.1f MB\n", label(), (long long)P, (long long)rows_all, (long long)n_out,
            xlo, xhi, stored_err, stored_w, stored_r, bytes / 1048576.0);
  return true;
}

TM_PREC_END

}  // namespace turbomace
