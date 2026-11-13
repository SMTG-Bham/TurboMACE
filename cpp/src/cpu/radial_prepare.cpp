// Host spline preparation is compiled by the C++ compiler, including in HIP builds.
// Keep OpenMP out of HIP translation units when the host compiler uses a different runtime.
#include "radial_host.hpp"

#ifdef TM_HIP_HOST_TABLES
#include <cblas.h>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#endif

namespace turbomace {

#ifdef TM_HIP_HOST_TABLES
namespace {
// LibSci 25.09's overlapping host DGEMMs faulted with private, valid buffers on
// ARCHER2. Guard only cold HIP table evaluation, across both engines and OMP
// workers. Inspect the resolved symbol, not BLA_VENDOR or an unrelated loaded
// library. Static/unknown providers and other backends keep their existing path.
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

void RadialOp::prepare_tables(int n_elements, const Options& opt, const std::vector<int32_t>& present,
                             double& last_err, bool store_float, bool pair_grid) {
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
  if (!use_spline) return;
  std::vector<std::pair<int, int>> pairs;
  pair_table.assign(size_t(n_el) * n_el, -1);
  const auto& pres = eng.present;
  if (pair_dependent) {  // ordered (sender, receiver) pairs
    for (size_t i = 0; i < pres.size(); ++i)
      for (size_t j = 0; j < pres.size(); ++j) {
        pair_table[pres[i] * n_el + pres[j]] = int32_t(pairs.size());
        pairs.push_back({pres[i], pres[j]});
      }
  } else if (transform == TRANSFORM_NONE) {
    pairs.push_back({pres.empty() ? 0 : pres[0], pres.empty() ? 0 : pres[0]});
    std::fill(pair_table.begin(), pair_table.end(), 0);
  } else {
    // The MLP sees the pair only through the transform, which depends on radii[s] + radii[t]: pairs
    // with the same sum (e.g. Zr and Hf, both 1.75 A) get bit-identical tables, so they share one
    // (TM_PAIR_DEDUP=0: one table per unordered pair, for A/B).
    const bool dedup = [] {
      const char* v = std::getenv("TM_PAIR_DEDUP");
      return !(v && std::string(v) == "0");
    }();
    std::vector<double> sums;
    for (size_t i = 0; i < pres.size(); ++i)
      for (size_t j = i; j < pres.size(); ++j) {
        const double sum = radii[pres[i]] + radii[pres[j]];
        int id = -1;
        if (dedup)
          for (size_t k = 0; k < sums.size(); ++k)
            if (sums[k] == sum) { id = int(k); break; }
        if (id < 0) {
          id = int(pairs.size());
          pairs.push_back({pres[i], pres[j]});
          sums.push_back(sum);
        }
        pair_table[pres[i] * n_el + pres[j]] = id;
        pair_table[pres[j] * n_el + pres[i]] = id;  // symmetric transform
      }
  }
  const int64_t P = int64_t(pairs.size());
  per_pair = pair_grid && P > 1;
  const bool fine_steps = per_pair && [] {
    const char* v = std::getenv("TM_GRID_STEPS");
    return !(v && std::string(v) == "0");
  }();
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
  // The table build evaluates the MLP in batches (exact_rows, GEMMs per layer; #23 follow-up) instead of one
  // distance at a time. TM_TABLE_BATCH=0 keeps the per-distance evaluation (A/B).
  static const bool batched = [] {
    const char* v = std::getenv("TM_TABLE_BATCH");
    return !(v && std::string(v) == "0");
  }();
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
  blas_serial();
  {
    // pairs in parallel (element-pair-dependent models have many), per-thread maxima merged at the end
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel if (P > 1)
#endif
    {
      std::vector<double> rr(600), Y(size_t(600 * n_out)), cm(size_t(n_out), 0.0);
      RexBuf<double> buf;
      for (int k = 0; k < 600; ++k) rr[size_t(k)] = rmin + (cut_rmax - rmin) * (k + 0.5) / 600;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp for schedule(dynamic, 1)
#endif
      for (int64_t pi = 0; pi < P; ++pi) {
        eval_rows(600, rr.data(), pairs[size_t(pi)].first, pairs[size_t(pi)].second, Y.data(), nullptr, buf);
        for (int k = 0; k < 600; ++k)
          for (int64_t c = 0; c < n_out; ++c) cm[size_t(c)] = std::max(cm[size_t(c)], std::abs(Y[size_t(k * n_out + c)]));
      }
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp critical
#endif
      for (int64_t c = 0; c < n_out; ++c) colmax[size_t(c)] = std::max(colmax[size_t(c)], cm[size_t(c)]);
    }
    double gmax = 0;
    for (double v : colmax) gmax = std::max(gmax, v);
    for (double& v : colmax) v = std::max(v, 1e-6 * gmax);  // ignore all-but-zero columns
  }
  // choose intervals per segment: smallest power of two meeting the tolerance
  // at quarter/mid/three-quarter points, for every pair. Midpoints alone miss
  // the leading derivative error of a cubic Hermite interpolant.
  const double t_colmax = prof ? ms_since(t_start) : 0;
  const auto t_search0 = clk::now();
  std::vector<int32_t> nseg(NG * NS, n_start);
  std::vector<int> capped(NG * NS, 0);
  double err_all = 0;
  static constexpr double kTs[3] = {0.25, 0.5, 0.75};
  // sampled interpolation error of segment sgi (of NS, length SL) with n intervals for one element pair
  struct SearchScratch {
    RexBuf<double> buf;
    std::vector<double> rr, Y, D;
    std::vector<int> ks;
  };
  auto seg_err = [&](int sgi, int32_t n, const std::pair<int, int>& pr, SearchScratch& sc) {
    const double a = sgi * SL;
    const double hh = SL / n;
    double err = 0;
    const int stride = std::max(1, n / 64);
    auto& ks = sc.ks;
    ks.clear();
    for (int k = 0; k < n; k = k == n - 1 ? n : std::min(k + stride, n - 1))
      if (a + k * hh + hh >= rmin) ks.push_back(k);
    // rows per sampled interval: its two knots (clamped), then the three test points
    const int64_t m = int64_t(ks.size()), rows = 5 * m;
    sc.rr.resize(size_t(rows));
    sc.Y.resize(size_t(rows * n_out));
    sc.D.resize(size_t(rows * n_out));
    for (int64_t q = 0; q < m; ++q) {
      const double r0 = a + ks[size_t(q)] * hh;
      sc.rr[size_t(5 * q)] = knot_r(r0);
      sc.rr[size_t(5 * q + 1)] = knot_r(r0 + hh);
      for (int j = 0; j < 3; ++j) sc.rr[size_t(5 * q + 2 + j)] = r0 + kTs[j] * hh;
    }
    eval_rows(rows, sc.rr.data(), pr.first, pr.second, sc.Y.data(), sc.D.data(), sc.buf);
    for (int64_t q = 0; q < m; ++q) {
      const double r0 = a + ks[size_t(q)] * hh;
      const double* y0 = &sc.Y[size_t(5 * q * n_out)];
      const double* d0 = &sc.D[size_t(5 * q * n_out)];
      const double* y1 = y0 + n_out;
      const double* d1 = d0 + n_out;
      for (int j = 0; j < 3; ++j) {
        const double t = kTs[j];
        if (r0 + t * hh < rmin) continue;
        const double* ye = y0 + (2 + j) * n_out;
        const double* de = d0 + (2 + j) * n_out;
        // Value error and derivative error over a 0.1 A length scale.
        for (int64_t c = 0; c < n_out; ++c) {
          const double A = y0[c], B = hh * d0[c], m1 = hh * d1[c];
          const double C = 3 * (y1[c] - A) - 2 * B - m1, Dd = 2 * (A - y1[c]) + B + m1;
          const double v = A + t * (B + t * (C + t * Dd));
          const double dv = (B + t * (2 * C + 3 * t * Dd)) / hh;
          err = std::max(err, scaled_error(v - ye[c], colmax[c]));
          err = std::max(err, scaled_error(0.1 * (dv - de[c]), colmax[c]));
        }
      }
    }
    return err;
  };
  // grid gi covers the pairs [pairs_lo(gi), pairs_hi(gi)): its own pair (per-pair grids) or all of them (shared)
  auto pairs_lo = [&](int64_t gi) { return per_pair ? gi : int64_t(0); };
  auto pairs_hi = [&](int64_t gi) { return per_pair ? gi + 1 : P; };
  // TM_TABLE_LEVEL=0 (A/B): one task per (grid, segment) walks its powers of two over its pairs in order.
  // Default: level-synchronous, one task per (active grid-segment, pair) at each power, a segment stops once
  // all its pairs meet the tolerance. Same evaluations and the same maxima, so the same tables.
  static const bool by_level = [] {
    const char* v = std::getenv("TM_TABLE_LEVEL");
    return !(v && std::string(v) == "0");
  }();
  std::vector<double> gerr(size_t(NG * NS), 0.0);
  blas_serial();
  if (by_level) {
    std::vector<int32_t> cur(size_t(NG * NS), n_start);
    std::vector<int64_t> active;
    for (int64_t gs = 0; gs < NG * NS; ++gs)
      if (!((gs % NS) * SL + SL <= rmin)) active.push_back(gs);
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
          cur[size_t(gs)] *= 2;
          next.push_back(gs);
        }
      }
      active.swap(next);
    }
  } else {
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t gs = 0; gs < NG * NS; ++gs) {
      const int64_t gi = gs / NS;
      if ((gs % NS) * SL + SL <= rmin) continue;
      SearchScratch sc;
      int32_t n = n_start;
      double err = 0;
      for (; n <= 4096; n *= 2) {
        err = 0;
        for (int64_t pi = pairs_lo(gi); pi < pairs_hi(gi); ++pi)
          err = std::max(err, seg_err(int(gs % NS), n, pairs[size_t(pi)], sc));
        if (err <= eng.opt.spline_tol || !std::isfinite(err)) break;
      }
      nseg[size_t(gs)] = std::min<int32_t>(n, 4096);
      capped[size_t(gs)] = err > eng.opt.spline_tol;
      gerr[size_t(gs)] = err;
    }
  }
  // per-pair grids (TM_GRID_STEPS=0 disables): try 5/8, 3/4 and 7/8 of the power of two that met the
  // tolerance (the cubic Hermite error falls as h^4, so the first power of two often overshoots)
  if (fine_steps) {
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t gs = 0; gs < NG * NS; ++gs) {
      const int32_t n = nseg[size_t(gs)];
      const double err = gerr[size_t(gs)];
      if (!(std::isfinite(err) && n >= 8 && n <= 4096 && err <= eng.opt.spline_tol)) continue;
      if ((gs % NS) * SL + SL <= rmin) continue;
      SearchScratch sc;
      for (int m : {5 * n / 8, 3 * n / 4, 7 * n / 8}) {
        const double e = seg_err(int(gs % NS), m, pairs[size_t(gs / NS)], sc);
        if (std::isfinite(e) && e <= eng.opt.spline_tol) {
          nseg[size_t(gs)] = m;
          gerr[size_t(gs)] = e;
          break;
        }
      }
    }
  }
  for (double e : gerr) err_all = std::max(err_all, e);
  if (!std::isfinite(err_all))
    throw std::runtime_error("radial spline preparation encountered nonfinite values or derivatives");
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
  const int64_t bytes = rows_all * 4 * n_out * int64_t(store_float ? sizeof(float) : sizeof(real));
  if (bytes > eng.opt.spline_mem_budget) {
    use_spline = false;  // fall back to the exact MLP
    table.clear();
    char buf[512];
    snprintf(buf, sizeof buf,
             "the %lld spline table(s) need %.0f MB, above the spline memory budget of %.0f MB: "
             "falling back to the exact radial MLP, which is slower (%s; it keeps the radial weights and "
             "their r derivatives of every edge, %.1f KB per edge for this radial function). Use fewer distinct "
             "elements, raise spline_tol, or raise the budget "
             "with model.engine.set_options(True, spline_tol, budget_in_bytes).",
             (long long)P, bytes / 1048576.0, eng.opt.spline_mem_budget / 1048576.0, kExactCostCpu,
             2.0 * double(n_out) * double(store_float ? sizeof(float) : sizeof(real)) / 1024.0);
    fallback_notice = buf;
    return;
  }
  const auto t_fill0 = clk::now();
  static const bool par_alloc = [] {
    const char* v = std::getenv("TM_TABLE_PAR");
    return !(v && std::string(v) == "0");
  }();
  table.clear();
  table.shrink_to_fit();
  table.resize(size_t(rows_all * 4 * n_out));  // every entry is written by the fill tasks below
  if (!par_alloc) std::fill(table.begin(), table.end(), real(0));
  double stored_err = 0, t_mlp = 0;
  // TM_TABLE_SIMD=0 (A/B): the stored-table error measured column by column through scaled_error. Default: one
  // vectorised pass per sample point when every column scale is positive and finite (same values).
  static const bool simd_env = [] {
    const char* v = std::getenv("TM_TABLE_SIMD");
    return !(v && std::string(v) == "0");
  }();
  const bool simd_measure = simd_env && std::all_of(colmax.begin(), colmax.end(), [](double v) {
    return v > 0 && v <= std::numeric_limits<double>::max();
  });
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
    for (int sgi = 0; sgi < NS; ++sgi)
      for (int64_t l0 = 0; l0 < seg_cnt(pi, sgi); l0 += kFill) tasks.push_back({pi, l0, sgi});
  const int64_t n_tasks = int64_t(tasks.size());
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) reduction(max : stored_err) reduction(+ : t_mlp)
#endif
  for (int64_t task = 0; task < n_tasks; ++task) {
    const int64_t pi = tasks[size_t(task)].pi, l0 = tasks[size_t(task)].l0;
    const int sgi = tasks[size_t(task)].sgi;
    const int s = pairs[size_t(pi)].first, t = pairs[size_t(pi)].second;
    const int64_t ns = seg_cnt(pi, sgi);
    const double hh = SL / ns;
    RexBuf<double> buf;
    std::vector<double> rr, Y, D, te, Ye, De;
    std::vector<int64_t> tl;
    {
      const int64_t nl = std::min(kFill, ns - l0);
      rr.resize(size_t(nl + 1));
      Y.resize(size_t((nl + 1) * n_out));
      D.resize(size_t((nl + 1) * n_out));
      for (int64_t k = 0; k <= nl; ++k) {
        const int64_t local = l0 + k;
        // as before: an interval's left end is r0, its right end r0 + hh
        const double r0 = sgi * SL + (local < ns ? local : local - 1) * hh;
        rr[size_t(k)] = knot_r(local < ns ? r0 : r0 + hh);
      }
      const auto t_m0 = clk::now();
      eval_rows(nl + 1, rr.data(), s, t, Y.data(), D.data(), buf);
      // sampled test points of this block
      tl.clear();
      te.clear();
      const int64_t stride = std::max<int64_t>(1, ns / 64);
      for (int64_t k = 0; k < nl; ++k) {
        const int64_t local = l0 + k;
        if (local % stride == 0 || local == ns - 1) {
          const double r0 = sgi * SL + local * hh;
          for (int j = 0; j < 3; ++j) {
            const double r = r0 + kTs[j] * hh;
            if (r < rmin || r >= cut_rmax) continue;
            tl.push_back(k * 3 + j);
            te.push_back(r);
          }
        }
      }
      Ye.resize(te.size() * size_t(n_out));
      De.resize(te.size() * size_t(n_out));
      eval_rows(int64_t(te.size()), te.data(), s, t, Ye.data(), De.data(), buf);
      if (prof) t_mlp += ms_since(t_m0);
      size_t ti = 0;
      for (int64_t k = 0; k < nl; ++k) {
        const int64_t local = l0 + k, i = seg_row0(pi, sgi) + local;
        const double r0 = sgi * SL + local * hh;
        const double* y0 = &Y[size_t(k * n_out)];
        const double* d0 = &D[size_t(k * n_out)];
        const double* y1 = y0 + n_out;
        const double* d1 = d0 + n_out;
        real* dst = table.data() + size_t(i) * 4 * n_out;
        for (int64_t c = 0; c < n_out; ++c) {
          const double A = y0[c], m0 = hh * d0[c], B = y1[c], m1 = hh * d1[c];
          const double cf[4] = {A, m0, 3 * (B - A) - 2 * m0 - m1, 2 * (A - B) + m0 + m1};
          for (int q = 0; q < 4; ++q) dst[q * n_out + c] = store_float ? real(float(cf[q])) : real(cf[q]);
        }
        // Measure the stored polynomial in double arithmetic, independently of
        // backend evaluation roundoff. Check both sides of every physical knot,
        // plus quarter/midpoints in up to 65 intervals per segment. This is a
        // sampled radial error, not a global bound or an energy/force tolerance.
        auto measure = [&](double tq, const double* y, const double* d) {
          const double r = r0 + tq * hh;
          if (r < rmin || r >= cut_rmax) return;
          if (simd_measure) {
            // the same quotients and maximum as scaled_error (positive finite scales), in one vectorised pass;
            // a nonfinite or overflowing quotient makes the error infinite, as there
            double mx = 0;
            int bad = 0;
#if defined(TURBOMACE_OPENMP) || defined(TM_RADIAL_TABLE_OPENMP)
#pragma omp simd reduction(max : mx) reduction(| : bad)
#endif
            for (int64_t c = 0; c < n_out; ++c) {
              const double A = dst[c], B = dst[n_out + c], C = dst[2 * n_out + c], Dd = dst[3 * n_out + c];
              const double v = A + tq * (B + tq * (C + tq * Dd));
              const double dv = (B + tq * (2 * C + 3 * tq * Dd)) / hh;
              const double e1 = std::abs(v - y[c]) / colmax[c], e2 = std::abs(0.1 * (dv - d[c])) / colmax[c];
              bad |= int(!(e1 <= std::numeric_limits<double>::max())) | int(!(e2 <= std::numeric_limits<double>::max()));
              mx = std::max(mx, std::max(e1, e2));
            }
            stored_err = bad ? std::numeric_limits<double>::infinity() : std::max(stored_err, mx);
            return;
          }
          for (int64_t c = 0; c < n_out; ++c) {
            const double A = dst[c], B = dst[n_out + c], C = dst[2 * n_out + c], Dd = dst[3 * n_out + c];
            const double v = A + tq * (B + tq * (C + tq * Dd));
            const double dv = (B + tq * (2 * C + 3 * tq * Dd)) / hh;
            stored_err = std::max(stored_err, scaled_error(v - y[c], colmax[c]));
            stored_err = std::max(stored_err, scaled_error(0.1 * (dv - d[c]), colmax[c]));
          }
        };
        measure(0, y0, d0);
        measure(1, y1, d1);
        for (; ti < tl.size() && tl[ti] / 3 == k; ++ti)
          measure(kTs[tl[ti] % 3], &Ye[ti * size_t(n_out)], &De[ti * size_t(n_out)]);
      }
    }
  }
  if (prof) turbomace::prof_mark("spline tables end");
  if (prof)
    fprintf(stderr, "spline tables: %lld pair(s), %lld intervals, %lld columns: colmax %.1f ms, search %.1f ms, "
            "fill %.1f ms (MLP %.1f thread-ms)\n", (long long)P, (long long)n_int, (long long)n_out, t_colmax,
            t_search, ms_since(t_fill0), t_mlp);
  if (!std::isfinite(stored_err))
    throw std::runtime_error("radial spline storage produced nonfinite values or derivatives");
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
  if (stored_err > eng.opt.spline_tol) {
    char buf[512];
    snprintf(buf, sizeof buf,
             "radial spline stored-table sampled error %.3g exceeds spline_tol %.3g with %s "
             "coefficients. The tables remain in use; coefficient rounding is included in this "
             "diagnostic but does not drive grid refinement. Use exact radial mode on CPU%s.",
             stored_err, eng.opt.spline_tol, store_float ? "float32" : "float64",
             store_float ? " or FP64 coefficients for a lower rounding floor" : "");
    storage_notice = buf;
  }
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "radial: %lld pair tables x %.0f intervals%s x %lld cols, err %.2e, %.1f MB\n",
            (long long)P, double(rows_all) / double(P), per_pair ? " (mean, per-pair grids)" : "",
            (long long)n_out, stored_err, bytes / 1048576.0);
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "radial: table base %p (mod 64 = %d), row stride %lld bytes\n",
            (void*)table.data(), int(reinterpret_cast<uintptr_t>(table.data()) % 64),
            (long long)(4 * n_out * int64_t(sizeof(real))));
}

TM_PREC_END

}  // namespace turbomace
