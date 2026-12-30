// Quintic B-spline tables built on the GPU: the grid search of common/bspline_grid.hpp with the radial MLP (TbMlp),
// the coefficients and their errors on the device. Included by cuda_radial.cu after cuda_table_device.cuh, in its
// anonymous namespace. The host decides as in RadialOp::prepare_bspline, which stays the fallback; the two differ at
// rounding level, for the reasons given in cuda_table_device.cuh.

// A run of a batch. Its data are rows [row, row + n) of Y and D, its test points follow, and its coefficients take
// the same rows of C.
struct TbRun {
  const double* map;  // [n][n], the run's data to its coefficients
  double h;
  int64_t row, q;     // q: its first table row (fill only)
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
    C[(r.row + at.i) * n_out + c] = v + r.h * s;
  }
}
// coefficients into the table: c, and in fp32 the differences from the next row (pitch columns further), both formed
// in fp64 and rounded once
template <class T>
__global__ void k_tb_run_store(int64_t n_out, int64_t pitch, int64_t stride, const TbRunRow* __restrict__ rows,
                               const TbRun* __restrict__ runs, const double* __restrict__ C, T* __restrict__ table) {
  const TbRunRow at = rows[blockIdx.x];
  const TbRun r = runs[at.run];
  const double* c0 = C + (r.row + at.i) * n_out;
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
// the largest error of a test point over the columns, value and 0.1 A slope relative to the column scale, into
// terr[task]. pitch: 0 = coefficients in fp64, else the stored table
template <class T>
__global__ void k_tb_run_err(int64_t n_out, int64_t pitch, int64_t stride, const TbRunTest* __restrict__ pt,
                             const double* __restrict__ Y, const double* __restrict__ D, const T* __restrict__ C,
                             const double* __restrict__ colmax, double* __restrict__ terr) {
  const TbRunTest p = pt[blockIdx.x];
  const T* row = C + p.c * stride;
  const double *y = Y + p.y * n_out, *d = D + p.y * n_out;
  double w[6], s[6], err = 0;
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
    err = fmax(err, tb_scaled(v - y[c], colmax[c]));
    err = fmax(err, tb_scaled(0.1 * (dv * p.ih - d[c]), colmax[c]));
  }
  tb_block_max(terr + p.task, err);
}

// RadialOp::prepare_bspline on the device. prefix: values before the first row. False, with nothing kept, when the
// tables exceed the memory budget or a segment needs too many intervals.
template <class T>
bool build_bspline_device(CudaEngineImpl& E, RadialOp& h, double& last_err, DBuf<T>& table, int64_t line, int64_t prefix) {
  namespace bs = turbomace::bspline;
  const Options& opt = E.opt;
  if (!opt.spline || E.present.empty() || h.n_out <= 0) return false;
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
  const double r_max = h.cut_rmax, SL = r_max / NS, rmin = opt.spline_rmin, tol = opt.spline_tol;
  auto knot_r = [&](double r) { return std::min<double>(std::max<double>(r, 1e-4), r_max * (1 - 1e-12)); };

  TbMlp mlp(h);
  const int64_t cap = mlp.cap;
  mlp.reserve(cap);
  std::vector<double> colmax;
  tb_column_scale(E, mlp, pairs, rmin, r_max, colmax);
  DBuf<double> dcolmax, spare, terr;
  dcolmax.upload(colmax.data(), colmax.size());
  // the coefficients replace the last activations of the MLP
  double* C = mlp.Z.p;
  if (2 * mlp.mw < no) {
    spare.ensure_exact(size_t(cap * no));
    C = spare.p;
  }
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
  drows.ensure_exact(size_t(cap));
  dtests.ensure_exact(size_t(cap));
  int64_t rows_searched = 0;
  const int64_t pitch = (no + line - 1) / line * line, stride = sizeof(T) == 4 ? 2 * pitch : pitch;
  // every run's coefficients and the largest error of each of its segments. With store the coefficients go to the
  // table, and the errors are those of the stored numbers.
  auto evaluate = [&](const std::vector<bs::Run>& runs, std::vector<double>& e, bool store) {
    size_t segments = 0;
    for (const bs::Run& r : runs) segments += size_t(r.s1 - r.s0);
    e.assign(segments, 0.0);
    if (!segments) return;
    terr.ensure_exact(segments);
    CK(cudaMemsetAsync(terr.p, 0, segments * sizeof(double), E.stream));
    std::vector<double> rr;
    std::vector<int32_t> ss, tt;
    std::vector<TbRun> br;
    std::vector<TbRunRow> bw;
    std::vector<TbRunTest> bt;
    auto flush = [&] {
      if (br.empty()) return;
      rows_searched += int64_t(rr.size());
      mlp.eval(E, int64_t(rr.size()), rr.data(), ss.data(), tt.data());
      CK(cudaMemcpyAsync(druns.p, br.data(), br.size() * sizeof(TbRun), cudaMemcpyHostToDevice, E.stream));
      CK(cudaMemcpyAsync(drows.p, bw.data(), bw.size() * sizeof(TbRunRow), cudaMemcpyHostToDevice, E.stream));
      CK(cudaMemcpyAsync(dtests.p, bt.data(), bt.size() * sizeof(TbRunTest), cudaMemcpyHostToDevice, E.stream));
      k_tb_run_coef<<<unsigned(bw.size()), 256, 0, E.stream>>>(no, drows.p, druns.p, mlp.Y.p, mlp.D.p, C);
      if (store)
        k_tb_run_store<T><<<unsigned(bw.size()), 256, 0, E.stream>>>(no, pitch, stride, drows.p, druns.p, C,
                                                                      table.p + prefix);
      if (bt.empty()) {
      } else if (store) {
        k_tb_run_err<T><<<unsigned(bt.size()), 256, 0, E.stream>>>(no, pitch, stride, dtests.p, mlp.Y.p, mlp.D.p,
                                                                   table.p + prefix, dcolmax.p, terr.p);
      } else {
        k_tb_run_err<double><<<unsigned(bt.size()), 256, 0, E.stream>>>(no, 0, no, dtests.p, mlp.Y.p, mlp.D.p, C,
                                                                        dcolmax.p, terr.p);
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
    for (const bs::Run& r : runs) {
      const int64_t M = r.intervals(), n = r.rows();
      const auto points = bs::test_points(r.m);
      const double a = r.s0 * SL, hh = SL / r.m;
      if (int64_t(rr.size()) + n + int64_t(points.size()) * (r.s1 - r.s0) > cap) flush();
      const int64_t row = int64_t(rr.size());
      const auto x = bs::data_points(M);
      auto push = [&](double at) {
        rr.push_back(at);
        ss.push_back(pairs[size_t(r.pi)].first);
        tt.push_back(pairs[size_t(r.pi)].second);
      };
      int32_t slopes = int32_t(n);
      while (slopes > 0 && bs::data_is_slope(M, slopes - 1)) --slopes;
      for (int64_t k = 0; k < n; ++k) {
        push(knot_r(a + x[size_t(k)] * hh));
        bw.push_back(TbRunRow{int32_t(br.size()), int32_t(k)});
      }
      br.push_back(TbRun{map_of(M), hh, row, r.row0, int32_t(n), slopes});
      for (int s = r.s0; s < r.s1; ++s, ++task)
        for (const auto& [k, t] : points) {
          const int64_t q = int64_t(s - r.s0) * r.m + k;
          const double at = a + (double(q) + t) * hh;
          if (at < rmin) continue;
          bt.push_back(TbRunTest{t, double(r.m) / SL, (store ? r.row0 : row) + q, int64_t(rr.size()), task});
          push(at);
        }
    }
    flush();
    CK(cudaMemcpy(e.data(), terr.p, segments * sizeof(double), cudaMemcpyDeviceToHost));
  };
  double grid_err = 0;
  std::vector<double> errors;
  const std::vector<bs::Run> runs = bs::choose_grids(
      P, NS, tol, {}, [&](int s) { return (s + 1) * SL > rmin; },
      [&](const std::vector<bs::Run>& r, std::vector<double>& e) { evaluate(r, e, false); }, grid_err);
  if (runs.empty()) return false;
  const double t_search = ms_since(t_start);
  const int64_t rows_all = runs.back().row0 + runs.back().rows(), values = prefix + rows_all * stride;
  if (rows_all >= (int64_t(1) << 31) || values * int64_t(sizeof(T)) > opt.spline_mem_budget) return false;
  const auto t_fill = clk::now();
  decltype(h.table)().swap(h.table);
  table.ensure_exact(size_t(values));
  if (prefix) CK(cudaMemsetAsync(table.p, 0, size_t(prefix) * sizeof(T), E.stream));
  evaluate(runs, errors, true);
  const double stored_err = errors.empty() ? 0.0 : *std::max_element(errors.begin(), errors.end());
  if (!std::isfinite(stored_err)) {
    table = DBuf<T>();
    throw std::runtime_error("radial spline storage produced nonfinite values or derivatives");
  }
  h.set_bspline_grid(runs, P, NS, pitch, stride);
  last_err = std::max(last_err, stored_err);
  if (stored_err > tol) h.storage_notice = RadialOp::storage_error(stored_err, tol, sizeof(T) == 4);
  if (prof) {
    prof_mark("B-spline tables end");
    fprintf(stderr, "B-spline tables (device): %lld pair(s), %lld runs, %lld rows, %lld columns: search %.1f ms "
            "(%lld MLP rows), fill %.1f ms\n", (long long)P, (long long)runs.size(), (long long)rows_all, (long long)no,
            t_search, (long long)rows_searched, ms_since(t_fill));
  }
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "radial (device build): %lld quintic B-spline tables x %.0f rows (mean) x %lld cols, err %.2e "
            "(grid %.2e), %.1f MB\n", (long long)P, double(rows_all) / double(P), (long long)no, stored_err, grid_err,
            double(values * int64_t(sizeof(T))) / 1048576.0);
  return true;
}
