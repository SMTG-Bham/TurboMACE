// Quintic B-spline tables built on the GPU: the grid search of common/bspline_grid.hpp with the radial MLP (TbMlp),
// the coefficients and their errors on the device. Included by cuda_radial.cu after cuda_table_device.cuh, in its
// anonymous namespace. The host decides as in RadialOp::prepare_bspline, which stays the fallback; the two differ at
// rounding level, for the reasons given in cuda_table_device.cuh.

// A run of a batch. Its data are rows [row, row + n) of Y and D, its test points follow, and its coefficients are rows
// [coef, coef + n) of C.
struct TbRun {
  const double* map;  // [n][n], the run's data to its coefficients
  double h;
  int64_t row, coef, q;  // q: its first table row (fill only)
  int32_t n, slopes;  // data rows from slopes on are derivatives
};
struct TbRunRow {
  int32_t run, i;
};
__global__ void k_tb_run_coef(int64_t n_out, const TbRunRow* __restrict__ rows, const TbRun* __restrict__ runs,
                              const double* __restrict__ Y, const double* __restrict__ D, double* __restrict__ C) {
  const TbRunRow at = rows[blockIdx.x];
  const TbRun r = runs[at.run];
  const double* w = r.map + int64_t(at.i) * r.n;
  for (int64_t c = threadIdx.x; c < n_out; c += blockDim.x) {
    double v = 0, s = 0;
    for (int j = 0; j < r.slopes; ++j) v = fma(w[j], Y[(r.row + j) * n_out + c], v);
    for (int j = r.slopes; j < r.n; ++j) s = fma(w[j], D[(r.row + j) * n_out + c], s);
    C[(r.coef + at.i) * n_out + c] = v + r.h * s;
  }
}
// coefficients into the table: c, and in fp32 the differences from the next row (pitch columns further), both formed
// in fp64 and rounded once
template <class T>
__global__ void k_tb_run_store(int64_t n_out, int64_t pitch, int64_t stride, const TbRunRow* __restrict__ rows,
                               const TbRun* __restrict__ runs, const double* __restrict__ C, T* __restrict__ table) {
  const TbRunRow at = rows[blockIdx.x];
  const TbRun r = runs[at.run];
  const double* c0 = C + (r.coef + at.i) * n_out;
  T* dst = table + (r.q + at.i) * stride;
  for (int64_t c = threadIdx.x; c < pitch; c += blockDim.x) {
    const bool in = c < n_out;
    dst[c] = in ? T(c0[c]) : T(0);
    if (sizeof(T) == 4) dst[pitch + c] = in && at.i + 1 < r.n ? T(c0[n_out + c] - c0[c]) : T(0);
  }
}
struct TbRunTest {
  double t, ih;
  int64_t c, y;  // first of the interval's six rows (of C, or of the table), row of the exact values
  int32_t task;
};
// Errors of the test points, value and 0.1 A slope. Without a scale (the stored table): the largest of each column of
// terr[task][n_out]. With colmax: the largest over the columns relative to it, into terr[task], with the column in the
// low 16 bits of the double (tb_run_error; an error of its size keeps 10 digits, one that is not finite reads 1e300).
// pitch: 0 = coefficients in fp64, else the stored table.
template <class T>
__global__ void k_tb_run_err(int64_t n_out, int64_t pitch, int64_t stride, const TbRunTest* __restrict__ pt,
                             const double* __restrict__ Y, const double* __restrict__ D, const T* __restrict__ C,
                             const double* __restrict__ colmax, double* __restrict__ terr) {
  const TbRunTest p = pt[blockIdx.x];
  const T* row = C + p.c * stride;
  const double *y = Y + p.y * n_out, *d = D + p.y * n_out;
  double w[6], s[6], err = 0;
  int64_t col = 0;
  if (sizeof(T) == 4) {
    turbomace::bspline::value_weights(p.t, w);
    turbomace::bspline::slope_weights(p.t, s);
    w[5] = 1;
    s[5] = 0;
  } else {
    turbomace::bspline::weights(p.t, w);
    turbomace::bspline::derivative_weights(p.t, s);
  }
  for (int64_t c = threadIdx.x; c < n_out; c += blockDim.x) {
    double v = 0, dv = 0;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const double u = sizeof(T) == 8 ? row[k * stride + c] : k == 5 ? row[2 * stride + c] : row[k * stride + pitch + c];
      v += w[k] * u;
      dv += s[k] * u;
    }
    const double scale = colmax ? colmax[c] : 1.0;
    const double e = fmax(tb_scaled(v - y[c], scale), tb_scaled(0.1 * (dv * p.ih - d[c]), scale));
    if (!colmax) {
      double* a = terr + p.task * n_out + c;
      if (e > *a) tb_atomic_max(a, e);
    } else if (e > err) {
      err = e;
      col = c;
    }
  }
  if (!colmax) return;
  err = fmin(err, 1e300);
  tb_block_max(terr + p.task, __longlong_as_double((__double_as_longlong(err) & ~0xffffLL) | col));
}
static turbomace::bspline::SegmentError tb_run_error(double packed, const std::vector<double>& scale) {
  uint64_t bits;
  std::memcpy(&bits, &packed, sizeof bits);
  const int32_t col = int32_t(bits & 0xffff);
  bits &= ~uint64_t(0xffff);
  double e;
  std::memcpy(&e, &bits, sizeof e);
  if (e > 1e299) e = std::numeric_limits<double>::infinity();
  return {e, e * scale[size_t(col)], col};
}

// RadialOp::build_bspline on the device. prefix: values before the first row. old: the rows of the build recorded in
// h.bs_build (empty: none). False, with nothing kept, when the tables exceed the memory budget or a segment needs too
// many intervals.
template <class T>
bool build_bspline_device(CudaEngineImpl& E, RadialOp& h, double tol, double& last_err, DBuf<T>& table, DBuf<T> old,
                          int64_t line, int64_t prefix) {
  namespace bs = turbomace::bspline;
  const bs::Build before = old.p && env_on("TM_TABLE_INCR") ? std::move(h.bs_build) : bs::Build{};
  h.bs_build = {};
  const Options& opt = E.opt;
  if (!opt.spline || E.present.empty() || h.n_out <= 0 || h.n_out > 0x10000) return false;
  using clk = std::chrono::steady_clock;
  auto ms_since = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
  const auto t_start = clk::now();
  const bool prof = env_flag("TM_PROFILE");
  if (prof) prof_mark("B-spline tables begin (device)");
  const int64_t no = h.n_out;
  h.n_el = E.n_elements;
  std::vector<std::pair<int, int>> pairs;
  std::vector<std::pair<int64_t, int64_t>> keys;
  h.assign_pairs(E.present, pairs, keys);
  const int64_t P = int64_t(pairs.size());
  const int NS = RadialOp::pair_segments();
  const double r_max = h.cut_rmax, SL = r_max / NS, rmin = opt.spline_rmin;
  auto knot_r = [&](double r) { return std::min<double>(std::max<double>(r, 1e-4), r_max * (1 - 1e-12)); };
  const int64_t pitch = (no + line - 1) / line * line, stride = sizeof(T) == 4 ? 2 * pitch : pitch;

  TbMlp mlp(h);
  // A pair keeps its rows when another element is added, so they must not depend on the pairs built with it.
  mlp.rowwise = env_on("TM_TABLE_FIXED");
  // A batch holds whole runs with their test points, the coefficients of a third of its rows: mostly a quarter are data.
  constexpr int64_t kMostData = bs::kMaxPerSeg + bs::kDegree;
  static_assert(bs::kMaxRun <= bs::kMaxPerSeg);
  // The search may take the memory that the tables need after it, about 200 rows per pair. Beside the tables 32 MiB do,
  // as for cubic tables (try_build_tables_device), if the longest run fits.
  const int64_t run_rows = bs::most_run_rows(NS);
  const int64_t scratch = std::max<int64_t>(0, env_int("TM_TABLE_SCRATCH_MB", 0)) << 20;
  const int64_t fill_bytes = scratch ? scratch : int64_t(32) << 20;
  const int64_t table_bytes = P * 200 * stride * int64_t(sizeof(T));
  const int64_t search_bytes = scratch ? scratch : std::min(int64_t(128) << 20, fill_bytes + table_bytes);
  const int64_t fill_cap = std::min<int64_t>(mlp.batch_rows(no / 3, run_rows, fill_bytes), 1 << 18);
  int64_t cap = mlp.cap = std::min<int64_t>(mlp.batch_rows(no / 3, run_rows, search_bytes), 1 << 18);
  int64_t cap_coef = std::max(cap / 3, kMostData);
  mlp.reserve(cap);
  DBuf<double> dcolmax, coef, terr;
  coef.ensure_exact(size_t(cap_coef * no));
  bs::Maps maps;
  std::map<int64_t, DBuf<double>> dmaps;
  auto map_of = [&](int64_t M) {
    DBuf<double>& b = dmaps[M];
    if (!b.p) {
      const auto& m = maps.get(M);
      b.upload(m.data(), m.size());
    }
    return const_cast<const double*>(b.p);
  };
  DBuf<TbRun> druns;
  DBuf<TbRunRow> drows;
  DBuf<TbRunTest> dtests;
  druns.ensure_exact(size_t(cap / 6 + 1));
  drows.ensure_exact(size_t(cap_coef));
  dtests.ensure_exact(size_t(cap));
  int64_t rows_searched = 0;
  // The coefficients of these runs and their errors: with a scale the largest of each segment, e[segment]; without one
  // the coefficients go to the table, and the errors are those of the stored numbers, e[index of the pair][column].
  auto evaluate = [&](const std::vector<bs::Run>& runs, const std::vector<double>* scale, std::vector<double>& e) {
    const bool store = !scale;
    size_t tasks = 0;
    for (size_t k = 0; k < runs.size(); ++k)
      tasks += store ? size_t(k == 0 || runs[k].pi != runs[k - 1].pi) : size_t(runs[k].s1 - runs[k].s0);
    e.assign(tasks * size_t(store ? no : 1), 0.0);
    if (!tasks) return;
    if (scale) dcolmax.upload(scale->data(), scale->size());
    terr.ensure_exact(e.size());
    CK(cudaMemsetAsync(terr.p, 0, e.size() * sizeof(double), E.stream));
    std::vector<double> rr;
    std::vector<int32_t> ss, tt;
    std::vector<TbRun> br;
    std::vector<TbRunRow> bw;
    std::vector<TbRunTest> bt;
    auto flush = [&] {
      if (br.empty()) return;
      rows_searched += scale ? int64_t(rr.size()) : 0;
      mlp.eval(E, int64_t(rr.size()), rr.data(), ss.data(), tt.data());
      CK(cudaMemcpyAsync(druns.p, br.data(), br.size() * sizeof(TbRun), cudaMemcpyHostToDevice, E.stream));
      CK(cudaMemcpyAsync(drows.p, bw.data(), bw.size() * sizeof(TbRunRow), cudaMemcpyHostToDevice, E.stream));
      CK(cudaMemcpyAsync(dtests.p, bt.data(), bt.size() * sizeof(TbRunTest), cudaMemcpyHostToDevice, E.stream));
      k_tb_run_coef<<<unsigned(bw.size()), 256, 0, E.stream>>>(no, drows.p, druns.p, mlp.Y.p, mlp.D.p, coef.p);
      if (store)
        k_tb_run_store<T><<<unsigned(bw.size()), 256, 0, E.stream>>>(no, pitch, stride, drows.p, druns.p, coef.p,
                                                                      table.p + prefix);
      if (bt.empty()) {
      } else if (store) {
        k_tb_run_err<T><<<unsigned(bt.size()), 256, 0, E.stream>>>(no, pitch, stride, dtests.p, mlp.Y.p, mlp.D.p,
                                                                   table.p + prefix, nullptr, terr.p);
      } else {
        k_tb_run_err<double><<<unsigned(bt.size()), 256, 0, E.stream>>>(no, 0, no, dtests.p, mlp.Y.p, mlp.D.p,
                                                                        coef.p, dcolmax.p, terr.p);
      }
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(E.stream));  // the host rows are refilled next
      rr.clear();
      ss.clear();
      tt.clear();
      br.clear();
      bw.clear();
      bt.clear();
    };
    int32_t task = 0;
    for (size_t k = 0; k < runs.size(); ++k) {
      const bs::Run& r = runs[k];
      if (store && k && r.pi != runs[k - 1].pi) ++task;
      const int64_t M = r.intervals(), n = r.rows();
      const auto points = bs::test_points(r.m);
      const double a = r.s0 * SL, hh = SL / r.m;
      const int64_t all = n + int64_t(points.size()) * (r.s1 - r.s0);
      if (all > cap || n > cap_coef) throw std::logic_error("B-spline tables: a run does not fit in a batch");
      if (int64_t(rr.size()) + all > cap || int64_t(bw.size()) + n > cap_coef) flush();
      const int64_t row = int64_t(rr.size()), coef0 = int64_t(bw.size());
      const auto x = bs::data_points(M);
      auto push = [&](double at) {
        rr.push_back(at);
        ss.push_back(pairs[size_t(r.pi)].first);
        tt.push_back(pairs[size_t(r.pi)].second);
      };
      int32_t slopes = int32_t(n);
      while (slopes > 0 && bs::data_is_slope(M, slopes - 1)) --slopes;
      for (int64_t i = 0; i < n; ++i) {
        push(knot_r(a + x[size_t(i)] * hh));
        bw.push_back(TbRunRow{int32_t(br.size()), int32_t(i)});
      }
      br.push_back(TbRun{map_of(M), hh, row, coef0, r.row0, int32_t(n), slopes});
      for (int s = r.s0; s < r.s1; ++s) {
        for (const auto& [i, t] : points) {
          const int64_t q = int64_t(s - r.s0) * r.m + i;
          const double at = a + (double(q) + t) * hh;
          if (at < rmin) continue;
          bt.push_back(TbRunTest{t, double(r.m) / SL, (store ? r.row0 : coef0) + q, int64_t(rr.size()), task});
          push(at);
        }
        if (!store) ++task;
      }
    }
    flush();
    CK(cudaMemcpy(e.data(), terr.p, e.size() * sizeof(double), cudaMemcpyDeviceToHost));
  };
  bs::Build now;
  now.tol = tol;
  now.rmin = rmin;
  now.NS = NS;
  now.n_out = no;
  now.pitch = pitch;
  now.stride = stride;
  std::vector<double> scale, errors;
  const bool found = bs::plan(
      now, before, keys,
      [&](const std::vector<int64_t>& list, std::vector<bs::PairTable>& tables) {
        std::vector<std::pair<int, int>> some;
        for (int64_t pi : list) some.push_back(pairs[size_t(pi)]);
        const std::vector<double> cm = tb_pair_columns(E, mlp, some, rmin, r_max);
        for (size_t k = 0; k < list.size(); ++k)
          tables[size_t(list[k])].columns.assign(cm.begin() + int64_t(k) * no, cm.begin() + int64_t(k + 1) * no);
      },
      [&](int s) { return (s + 1) * SL > rmin; },
      [&](const std::vector<bs::Run>& r, const std::vector<double>& by, std::vector<bs::SegmentError>& e) {
        evaluate(r, &by, errors);
        e.clear();
        for (double v : errors) e.push_back(tb_run_error(v, by));
      },
      scale);
  if (!found) return false;
  const double t_search = ms_since(t_start);
  std::vector<bs::Run> runs, fresh;
  int64_t reused = 0;
  for (const bs::PairTable& t : now.pairs) {
    reused += t.from >= 0;
    runs.insert(runs.end(), t.runs.begin(), t.runs.end());
    if (t.from < 0) fresh.insert(fresh.end(), t.runs.begin(), t.runs.end());
  }
  const int64_t rows_all = runs.back().row0 + runs.back().rows(), values = prefix + rows_all * stride;
  if (rows_all >= (int64_t(1) << 31)) return false;
  if (values * int64_t(sizeof(T)) > opt.spline_mem_budget) {
    h.fallback_notice = h.over_budget(P, values * int64_t(sizeof(T)), opt.spline_mem_budget, sizeof(T) == 4);
    return false;
  }
  const auto t_fill = clk::now();
  decltype(h.table)().swap(h.table);
  if (!reused) old = DBuf<T>();
  if (cap != fill_cap) {
    cap = fill_cap;
    cap_coef = std::max(cap / 3, kMostData);
    mlp.resize(cap);
    coef = DBuf<double>();
    coef.ensure_exact(size_t(cap_coef * no));
  }
  table.ensure_exact(size_t(values));
  if (prefix) CK(cudaMemsetAsync(table.p, 0, size_t(prefix) * sizeof(T), E.stream));
  for (const bs::PairTable& t : now.pairs)
    if (t.from >= 0)
      CK(cudaMemcpyAsync(table.p + prefix + t.row0() * stride,
                         old.p + prefix + before.pairs[size_t(t.from)].row0() * stride,
                         size_t(t.rows() * stride) * sizeof(T), cudaMemcpyDeviceToDevice, E.stream));
  evaluate(fresh, nullptr, errors);
  CK(cudaStreamSynchronize(E.stream));
  size_t at = 0;
  for (bs::PairTable& t : now.pairs)
    if (t.from < 0) {
      t.stored.assign(errors.begin() + int64_t(at), errors.begin() + int64_t(at) + no);
      at += size_t(no);
    }
  const double stored_err = bs::stored_error(now, scale);
  if (!std::isfinite(stored_err)) {
    table = DBuf<T>();
    throw std::runtime_error("radial spline storage produced nonfinite values or derivatives");
  }
  h.set_bspline_grid(runs, P, NS, pitch, stride);
  h.bs_build = std::move(now);
  last_err = std::max(last_err, stored_err);
  if (stored_err > opt.spline_tol) h.storage_notice = RadialOp::storage_error(stored_err, opt.spline_tol, sizeof(T) == 4);
  if (prof) {
    prof_mark("B-spline tables end");
    fprintf(stderr, "B-spline tables (device): %lld pair(s) (%lld reused, %lld built), %lld runs, %lld rows, %lld "
            "columns: search %.1f ms (%lld MLP rows), fill %.1f ms\n", (long long)P, (long long)reused,
            (long long)(P - reused), (long long)runs.size(), (long long)rows_all, (long long)no, t_search,
            (long long)rows_searched, ms_since(t_fill));
  }
  if (env_flag("TM_TABLE_TRACE"))
    fprintf(stderr, "DEVICE_TABLE bspline rows %lld bytes %lld pairs %lld reused %lld err %.17g\n", (long long)rows_all,
            (long long)(table.n * sizeof(T)), (long long)P, (long long)reused, stored_err);
  if (env_flag("TM_TABLE_HASH")) {  // as try_build_tables_device: the rows without their padding
    cuda_detail::kernel_cache::Sha256 digest;
    digest.field("turbomace.cuda.bspline-table.v1");
    digest.field(h.pair_table.data(), h.pair_table.size() * sizeof(h.pair_table[0]));
    digest.field(h.pseg_n.data(), h.pseg_n.size() * sizeof(h.pseg_n[0]));
    std::vector<T> host(size_t(rows_all * stride));
    CK(cudaMemcpy(host.data(), table.p + prefix, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
    for (int64_t q = 0; q < rows_all; ++q)
      for (int64_t k = 0; k < stride; k += pitch) digest.update(host.data() + q * stride + k, size_t(no) * sizeof(T));
    cuda_detail::kernel_cache::Key result;
    digest.finish(result.digest);
    fprintf(stderr, "TABLE_HASH %s rows %lld tables %lld err %.17g\n", result.hex().c_str(), (long long)rows_all,
            (long long)P, stored_err);
  }
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "radial (device build): %lld quintic B-spline tables x %.0f rows (mean) x %lld cols, err %.2e, "
            "%.1f MB\n", (long long)P, double(rows_all) / double(P), (long long)no, stored_err,
            double(values * int64_t(sizeof(T))) / 1048576.0);
  return true;
}
