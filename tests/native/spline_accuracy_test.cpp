#include "radial_host.hpp"
#ifndef TM_CPU_F32
#include "../../cpp/src/metal/metal_spline.hpp"
#endif

#include <cassert>
#include <fstream>
#include <iomanip>
#include <iostream>
#ifdef TM_RADIAL_TABLE_OPENMP
#include <omp.h>
#endif

// This harness links the production table builder without constructing a
// complete engine; only parameter lookup and BLAS helpers need local stubs.
namespace turbomace {
const std::vector<int64_t>& Params::ints(const std::string& k) const { return I.at(k); }
const std::vector<double>& Params::reals(const std::string& k) const { return F.at(k); }
// The batched radial evaluation calls the BLAS wrappers of cpu/blas.cpp; a naive row-major GEMM stands in here.
namespace blas {
template <class T>
static void naive(bool tA, bool tB, int64_t m, int64_t n, int64_t k, double alpha, const T* A, int64_t lda,
                  const T* B, int64_t ldb, double beta, T* C, int64_t ldc) {
  for (int64_t i = 0; i < m; ++i)
    for (int64_t j = 0; j < n; ++j) {
      T s = 0;
      for (int64_t q = 0; q < k; ++q) s += (tA ? A[q * lda + i] : A[i * lda + q]) * (tB ? B[j * ldb + q] : B[q * ldb + j]);
      C[i * ldc + j] = T(alpha) * s + (beta == 0 ? T(0) : T(beta) * C[i * ldc + j]);
    }
}
void gemm(bool tA, bool tB, int64_t m, int64_t n, int64_t k, double alpha, const double* A, int64_t lda,
          const double* B, int64_t ldb, double beta, double* C, int64_t ldc) {
  naive(tA, tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void gemm(bool tA, bool tB, int64_t m, int64_t n, int64_t k, double alpha, const float* A, int64_t lda,
          const float* B, int64_t ldb, double beta, float* C, int64_t ldc) {
  naive(tA, tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void gemm_rows(bool tB, int64_t m, int64_t n, int64_t k, double alpha, const double* A, int64_t lda,
               const double* B, int64_t ldb, double beta, double* C, int64_t ldc) {
  naive(false, tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void gemm_rows(bool tB, int64_t m, int64_t n, int64_t k, double alpha, const float* A, int64_t lda,
               const float* B, int64_t ldb, double beta, float* C, int64_t ldc) {
  naive(false, tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
}  // namespace blas
}

using namespace turbomace;
#ifdef TM_CPU_F32
using Radial = turbomace::f32::RadialOp;
using turbomace::f32::TRANSFORM_AGNESI;
#else
using Radial = turbomace::RadialOp;
#endif
std::string coefficient_dump_prefix;

Params parameters(double weight = 1.123456789) {
  Params p;
  p.I = {{"basis", {1}}, {"cutoff_p", {5}}, {"transform", {0}}, {"apply_cutoff", {0}},
         {"n_out", {1}}, {"groups", {1, 0, 0, 1, 0}}, {"acts", {-1}}, {"lflags", {0, 0}}};
  p.F = {{"basis_w", {1.25}}, {"gcoeff", {-0.7}}, {"cutoff_rmax", {4.5}},
         {"csts", {1}}, {"ln_eps", {0}}, {"g0_w0", {weight}}};
  p.shape["g0_w0"] = {1, 1};
  return p;
}

double scale_of(const Radial& radial) {
  double scale = 0, y;
  for (int k = 0; k < 600; ++k) {
    radial.exact(0.4 + (4.5 - 0.4) * (k + 0.5) / 600, 0, 0, &y, nullptr);
    scale = std::max(scale, std::abs(y));
  }
  return scale;
}

void check_storage_and_continuity(bool rounded_float) {
  Radial radial(parameters());
  Options opt;
  opt.spline_tol = 1e-12;
  double reported = 0;
  radial.prepare_tables(1, opt, {0}, reported, rounded_float);
  if (!coefficient_dump_prefix.empty()) {
    std::ofstream stream(coefficient_dump_prefix + (rounded_float ? "-float.bin" : "-double.bin"), std::ios::binary);
    stream.write(reinterpret_cast<const char*>(radial.table.data()),
                 std::streamsize(radial.table.size() * sizeof(radial.table[0])));
    assert(stream.good());
  }
  assert(radial.accuracy_notice.empty());
  const double scale = scale_of(radial);
  double observed = 0, jump_y = 0, jump_d = 0, runtime_y = 0, runtime_d = 0;
  for (int sg = 0; sg < Radial::kSeg; ++sg) {
    const double h = radial.seg_len / radial.seg_n[sg];
    for (int k = 0; k < radial.seg_n[sg]; ++k) {
      const int64_t i = radial.seg_start[sg] + k;
      const double r = sg * radial.seg_len + k * h;
      if (r < opt.spline_rmin) continue;
      double y, d;
      radial.exact(r, 0, 0, &y, &d);
      const auto* row = radial.table.data() + 4 * i;
      observed = std::max(observed, std::abs(double(row[0]) - y) / scale);
      observed = std::max(observed, 0.1 * std::abs(double(row[1]) / h - d) / scale);
      if (i == 0) continue;
      const auto* prev = row - 4;
      const double prev_h = k == 0 ? radial.seg_len / radial.seg_n[sg - 1] : h;
      const double left_y = double(prev[0]) + double(prev[1]) + double(prev[2]) + double(prev[3]);
      const double left_d = (double(prev[1]) + 2 * double(prev[2]) + 3 * double(prev[3])) / prev_h;
      jump_y = std::max(jump_y, std::abs(left_y - double(row[0])) / scale);
      jump_d = std::max(jump_d, std::abs(left_d - double(row[1]) / h) / scale);
      double yl, dl, yr, dr;
      radial.spline_eval(0, std::nextafter(r, 0.0), 0, 1, &yl, &dl);
      radial.spline_eval(0, std::nextafter(r, 4.5), 0, 1, &yr, &dr);
      runtime_y = std::max(runtime_y, std::abs(yl - yr) / scale);
      runtime_d = std::max(runtime_d, std::abs(dl - dr) / scale);
    }
  }
  assert(reported >= observed * (1 - 1e-6));
  assert(std::isfinite(reported));
  if (rounded_float) {
    // The report must include rounding of actual stored coefficients, even when
    // the ideal interpolation grid satisfies a much smaller requested tolerance.
    assert(observed > 1e-9);
    assert(reported > opt.spline_tol);
    assert(!radial.storage_notice.empty());
  } else {
    assert(jump_y < 2e-14);
    assert(jump_d < 2e-12);
    assert(runtime_y < 2e-13);
    assert(runtime_d < 2e-11);
    assert(reported <= opt.spline_tol);
    assert(radial.storage_notice.empty());
  }
  std::cout << (rounded_float ? "float" : "double") << " stored_error=" << reported
            << " observed_knot_error=" << observed << " value_jump=" << jump_y
            << " derivative_jump=" << jump_d << " runtime_value_jump=" << runtime_y
            << " runtime_derivative_jump=" << runtime_d << '\n';
}

void check_pair_grids(bool rounded_float) {
  auto p = parameters();
  p.I["transform"] = {TRANSFORM_AGNESI};
  p.F["t_q"] = {4};
  p.F["t_p"] = {1};
  p.F["t_a"] = {1};
  p.F["radii"] = {1, 1, 2};
  Radial radial(p);
  Options opt;
  double error = 0;
  radial.prepare_tables(3, opt, {0, 1, 2}, error, rounded_float, true);
  assert(radial.use_spline && radial.per_pair);
  assert(radial.pair_table[0] == radial.pair_table[1]);
  assert(radial.pair_table[0] == radial.pair_table[4]);
  assert(radial.pair_table[2] == radial.pair_table[5]);
  assert(*std::max_element(radial.pair_table.begin(), radial.pair_table.end()) == 2);
  assert(std::isfinite(error) && radial.fallback_notice.empty());
  if (!coefficient_dump_prefix.empty()) {
    std::ofstream stream(coefficient_dump_prefix + (rounded_float ? "-pairs-float.bin" : "-pairs-double.bin"),
                         std::ios::binary);
    auto dump = [&](const auto& values) {
      stream.write(reinterpret_cast<const char*>(values.data()),
                   std::streamsize(values.size() * sizeof(values[0])));
    };
    dump(radial.table);
    dump(radial.pair_table);
    dump(radial.pseg_start);
    dump(radial.pseg_n);
    dump(radial.pseg_inv_h);
    assert(stream.good());
  }
  std::cout << "pair grids " << (rounded_float ? "float" : "double") << " error=" << error
            << " rows=" << radial.n_int << '\n';
}

// The interval count a B-spline search tries after an error: at most one step past the count its power law asks for,
// and the same from every smaller error down to `above`, which reused grids rely on.
void check_bspline_steps() {
  namespace bs = turbomace::bspline;
  const double tol = 1e-8;
  for (int32_t m = 1; m < bs::kMaxPerSeg; m = bs::next_count(m))
    for (double e = 1.001 * tol; e < 1e4; e *= 1.7) {
      double above = 0, unused = 0;
      const int32_t n = bs::next_after(m, e, tol, above);
      assert(n > m && n <= bs::kMaxPerSeg && above >= tol && above < e);
      const double least = 0.9 * m * std::pow(e / tol, 1 / 5.5);
      assert(n == bs::next_count(m) || n <= std::max(1.25 * least, least + 1) * (1 + 1e-12));
      for (double x : {0.01, 0.5, 0.99}) assert(bs::next_after(m, above + x * (e - above), tol, unused) == n);
      if (above > tol) assert(bs::next_after(m, 0.999999 * above, tol, unused) < n);
      assert(bs::next_after(m, 2 * e, tol, unused) >= n);
    }
}

// The B-spline tables: the reported error, the jumps at the knots of a run and between runs, the size against cubic
// tables and the two tolerances of an fp64 build.
void check_bspline_table(bool rounded_float) {
  Radial radial(parameters()), cubic(parameters());
  Options opt;
  double reported = 0, unused = 0;
  assert(radial.prepare_bspline(1, opt, {0}, reported, rounded_float));
  assert(radial.bspl && radial.use_spline && radial.per_pair && radial.fallback_notice.empty());
  if (!coefficient_dump_prefix.empty()) {
    std::ofstream stream(coefficient_dump_prefix + (rounded_float ? "-bspline-float.bin" : "-bspline-double.bin"),
                         std::ios::binary);
    stream.write(reinterpret_cast<const char*>(radial.table.data()),
                 std::streamsize(radial.table.size() * sizeof(radial.table[0])));
    assert(stream.good());
  }
  cubic.prepare_tables(1, opt, {0}, unused, rounded_float, true);
  assert(3 * (rounded_float ? 2 : 1) * radial.n_int < 8 * cubic.n_int);  // numbers per column
  const double scale = scale_of(radial);
  double observed = 0, jump_y = 0, jump_d = 0;
  for (int s = 0; s < radial.nsp; ++s)
    for (int k = 0; k < radial.pseg_n[size_t(s)]; ++k) {
      const double r = (s + double(k) / radial.pseg_n[size_t(s)]) * radial.pseg_len;
      if (r < opt.spline_rmin) continue;
      double yl, dl, yr, dr, y, d;
      radial.bspline_eval(0, std::nextafter(r, 0.0), 0, 1, &yl, &dl);
      radial.bspline_eval(0, std::nextafter(r, 4.5), 0, 1, &yr, &dr);
      jump_y = std::max(jump_y, std::abs(yl - yr) / scale);
      jump_d = std::max(jump_d, std::abs(dl - dr) / scale);
      for (double t : {0.1, 0.37, 0.5, 0.81}) {
        const double x = r + t * radial.pseg_len / radial.pseg_n[size_t(s)];
        radial.exact(x, 0, 0, &y, &d);
        radial.bspline_eval(0, x, 0, 1, &yl, &dl);
        observed = std::max({observed, std::abs(yl - y) / scale, 0.1 * std::abs(dl - d) / scale});
      }
    }
  if (rounded_float) {
    assert(jump_y < 5e-7 && jump_d < 1e-5 && observed < 5e-7);
    assert(reported <= opt.spline_tol && radial.storage_notice.empty());
  } else {
    assert(jump_y < 2e-14 && jump_d < 2e-12);
    assert(reported <= 0.1 * opt.spline_tol && observed < 1.2 * reported);
    // over the budget by one byte: the table of spline_tol itself, and with no room for that none
    const int64_t bytes = int64_t(radial.table.size() * sizeof(double)), rows = radial.n_int;
    opt.spline_mem_budget = bytes - 1;
    Radial looser(parameters());
    double e = 0;
    assert(looser.prepare_bspline(1, opt, {0}, e, false));
    assert(looser.n_int < rows && e > 0.1 * opt.spline_tol && e <= opt.spline_tol);
    opt.spline_mem_budget = 1;
    assert(!looser.prepare_bspline(1, opt, {0}, e, false));
    assert(looser.fallback_notice.find("above the spline memory budget") != std::string::npos);
  }
  std::cout << "bspline " << (rounded_float ? "float" : "double") << " stored_error=" << reported
            << " observed_error=" << observed << " value_jump=" << jump_y << " derivative_jump=" << jump_d
            << " rows=" << radial.n_int << " cubic rows=" << cubic.n_int << '\n';
}

#ifndef TM_CPU_F32
// Exercise the production Metal selection and incremental float-row builder even without a GPU.
void check_metal_budgets() {
  using namespace metal_impl;
  constexpr int64_t GiB = int64_t(1) << 30;
  static_assert(quintic_limit(0) == GiB / 2 && quintic_limit(4 * GiB) == GiB / 2);
  static_assert(quintic_limit(8 * GiB) == GiB / 2 && quintic_limit(32 * GiB) == 2 * GiB);
  static_assert(quintic_limit(64 * GiB) == 4 * GiB && quintic_limit(128 * GiB) == 4 * GiB);
  auto p = parameters();
  p.I["transform"] = {TRANSFORM_AGNESI};
  p.F["t_q"] = {4};
  p.F["t_p"] = p.F["t_a"] = {1};
  p.F["radii"] = {1, 1.5, 2};
  Radial host(p);
  SplineChoice choice;
  Options opt;
  opt.spline_tol = 1e-10;  // make the tiny Gaussian need more than the minimum cubic grid
  std::vector<float> rows;
  auto build = [&](int64_t cubic, int64_t quintic, const char* force, bool want_five, int count = 3) {
    if (force) setenv("TM_METAL_QUINTIC", force, 1);
    else unsetenv("TM_METAL_QUINTIC");
    std::vector<float> next;
    host.float_buffer = [&](int64_t n) { next.resize(size_t(n)); return next.data(); };
    opt.spline_mem_budget = cubic;
    double err = 0;
    const std::vector<int32_t> present = count == 3 ? std::vector<int32_t>{0, 1, 2} : std::vector<int32_t>{0, 1};
    const bool five = choice.prepare(host, 3, present, opt, quintic, err);
    host.float_buffer = nullptr;
    assert(five == want_five);
    assert(host.table.capacity() == 0 && host.packed.capacity() == 0);
    assert(host.use_spline == !next.empty());
    if (host.use_spline) {
      assert(host.float_rows == next.data() && int64_t(next.size()) == host.n_int * (five ? 6 : 4));
    } else {
      assert(!host.float_rows && !host.table_cache.valid && host.table_cache.entries.empty());
    }
    rows.swap(next);
    return int64_t(rows.size() * sizeof(float));
  };
  const int64_t c = build(GiB, GiB, "0", false);
  const auto cubic = rows;
  const int64_t q = build(GiB, GiB, "1", true);
  const auto quintic = rows;
  assert(c > q && q > 0);
  build(c, c, nullptr, false);
  assert(rows == cubic);
  build(c - 1, c, nullptr, true);
  assert(rows == quintic);
  // Adding one element crosses the quintic limit even though the previous grid fits exactly.
  // Invalidate the reusable rows on fallback. Restoring the budget must reproduce a fresh build.
  const int64_t subset = build(0, q, nullptr, true, 2);
  assert(0 < subset && subset < q);
  build(0, subset, nullptr, true, 2);
  assert(build(0, subset, nullptr, false) == 0);
  build(0, q, nullptr, true);
  assert(rows == quintic);
  build(0, q, nullptr, true, 2);
  build(0, q, nullptr, true);
  assert(rows == quintic);
  assert(build(0, q - 1, nullptr, false) == 0);
  assert(build(0, 0, nullptr, false) == 0);
  assert(build(0, c, "0", false) == 0);
  build(0, c, "1", true);
  assert(rows == quintic);
  opt.spline = false;
  assert(build(c, c, "1", false) == 0);
  opt.spline = true;
  build(c, c, nullptr, false);
  assert(rows == cubic);
}

// The quintic tables (Metal): 200 points in every interval against the exact radial function, continuity at the
// interval ends, and fewer intervals than the cubic for the same tolerance.
void check_quintic_table(bool pairs) {
  auto p = parameters();
  if (pairs) {
    p.I["transform"] = {TRANSFORM_AGNESI};
    p.F["t_q"] = {4};
    p.F["t_p"] = {1};
    p.F["t_a"] = {1};
    p.F["radii"] = {1, 1, 2};
  }
  Options opt;
  opt.spline_tol = 1e-12;  // tight enough that most segments need several intervals
  const std::vector<int32_t> present = pairs ? std::vector<int32_t>{0, 1, 2} : std::vector<int32_t>{0};
  const int n_el = int(present.size());
  Radial quintic(p), cubic(p);
  double error = 0, cubic_error = 0;
  quintic.prepare_tables(n_el, opt, present, error, false, true, false, false, false, nullptr, true);
  cubic.prepare_tables(n_el, opt, present, cubic_error, false, true);
  assert(quintic.use_spline && quintic.per_pair && quintic.accuracy_notice.empty() && quintic.storage_notice.empty());
  assert(std::isfinite(error) && error <= opt.spline_tol);
  assert(int64_t(quintic.table.size()) == 6 * quintic.n_int);
  assert(quintic.n_int < cubic.n_int);
  const int NS = quintic.nsp;
  double scale = 0, worst = 0, jump_y = 0, jump_d = 0;
  for (int s = 0; s < n_el; ++s)
    for (int t = 0; t < n_el; ++t)
      for (int k = 0; k < 600; ++k) {
        double y;
        quintic.exact(0.4 + (4.5 - 0.4) * (k + 0.5) / 600, s, t, &y, nullptr);
        scale = std::max(scale, std::abs(y));
      }
  for (int s = 0; s < n_el; ++s)
    for (int t = 0; t < n_el; ++t) {
      double end_y = 0, end_d = 0;
      for (int sg = 0; sg < NS; ++sg) {
        const auto& q = quintic.pseg_rec[size_t((s * n_el + t) * NS + sg)];
        for (int k = 0; k < q.n; ++k) {
          const double* a = quintic.table.data() + 6 * int64_t(q.start + k);
          const double r0 = sg * quintic.pseg_len + k / q.inv_h;
          if (r0 > opt.spline_rmin + quintic.pseg_len) {
            jump_y = std::max(jump_y, std::abs(Radial::quintic_val(a, 1, 0) - end_y) / scale);
            jump_d = std::max(jump_d, std::abs(Radial::quintic_der(a, 1, 0) * q.inv_h - end_d) / scale);
          }
          end_y = Radial::quintic_val(a, 1, 1);
          end_d = Radial::quintic_der(a, 1, 1) * q.inv_h;
          for (int j = 0; j < 200; ++j) {
            const double x = (j + 0.5) / 200, r = r0 + x / q.inv_h;
            if (r < opt.spline_rmin || r >= 4.5) continue;
            double y, d;
            quintic.exact(r, s, t, &y, &d);
            worst = std::max(worst, std::abs(Radial::quintic_val(a, 1, x) - y) / scale);
            worst = std::max(worst, 0.1 * std::abs(Radial::quintic_der(a, 1, x) * q.inv_h - d) / scale);
          }
        }
      }
    }
  std::cout << "quintic " << (pairs ? "pairs" : "single") << " error=" << error << " dense_error=" << worst
            << " value_jump=" << jump_y << " derivative_jump=" << jump_d << " rows=" << quintic.n_int << " (cubic "
            << cubic.n_int << ")\n";
  assert(worst <= 1.1 * opt.spline_tol);  // the sampled points come within 5% of the leading error's extrema
  assert(jump_y < 1e-13 && jump_d < 1e-11);
}

// The packed fp64 CPU table: float C and D in the grid search, the stored table and the 24-byte rows.
void check_packed_table() {
  Options opt;  // the default spline_tol
  Radial radial(parameters());
  double reported = 0;
  radial.prepare_tables(1, opt, {0}, reported, false, false, false, true);
  assert(radial.hi_float_used && radial.pack_notice.empty() && radial.storage_notice.empty());
  assert(std::isfinite(reported) && reported <= opt.spline_tol);
  for (size_t q = 0; q < radial.table.size(); q += 4)  // C and D are float values, A and B are not all
    assert(double(float(radial.table[q + 2])) == radial.table[q + 2] && double(float(radial.table[q + 3])) == radial.table[q + 3]);
  const auto rounded = radial.table;
  // runtime values on both sides of every knot, read from the double rows of the rounded table
  const double scale = scale_of(radial);
  std::vector<double> knots, from_table;
  for (int sg = 0; sg < Radial::kSeg; ++sg) {
    const double h = radial.seg_len / radial.seg_n[sg];
    for (int k = 0; k < radial.seg_n[sg]; ++k) {
      const double r = sg * radial.seg_len + k * h;
      if (r < opt.spline_rmin || (sg == 0 && k == 0)) continue;
      knots.push_back(r);
    }
  }
  auto sample = [&](std::vector<double>& out) {
    out.clear();
    for (double r : knots)
      for (double x : {std::nextafter(r, 0.0), std::nextafter(r, 4.5)}) {
        double y, d;
        radial.spline_eval(0, x, 0, 1, &y, &d);
        out.push_back(y);
        out.push_back(d);
      }
  };
  sample(from_table);
  radial.build_packed();
  assert(radial.packed_stride == 64 && radial.table.empty());  // one column: 24 bytes, one 64-byte line
  std::vector<double> from_packed;
  sample(from_packed);
  assert(from_packed == from_table);  // the packed rows hold exactly the rounded table
  {  // the fill writes the same packed rows itself, without ever holding the double table
    Radial direct(parameters());
    double e3 = 0;
    direct.prepare_tables(1, opt, {0}, e3, false, false, false, true, true);
    assert(direct.hi_float_used && direct.table.empty() && e3 == reported);
    assert(direct.packed_stride == radial.packed_stride && direct.packed_rows == radial.packed_rows);
    assert(direct.packed == radial.packed);  // padding included
  }
  double jump_y = 0, jump_d = 0, err = 0;
  for (size_t k = 0; k < knots.size(); ++k) {
    jump_y = std::max(jump_y, std::abs(from_packed[4 * k] - from_packed[4 * k + 2]) / scale);
    jump_d = std::max(jump_d, std::abs(from_packed[4 * k + 1] - from_packed[4 * k + 3]) / scale);
    double y, d;
    radial.exact(knots[k], 0, 0, &y, &d);
    for (int side = 0; side < 2; ++side) {
      err = std::max(err, std::abs(from_packed[4 * k + 2 * side] - y) / scale);
      err = std::max(err, 0.1 * std::abs(from_packed[4 * k + 2 * side + 1] - d) / scale);
    }
  }
  // float C and D: the jumps at the knots stay far below the tolerance, the error on both sides within it
  assert(jump_y < 1e-9 && jump_d < 1e-8 && err <= opt.spline_tol);
  radial.unpack_table();  // lossless: the same rounded table back
  assert(radial.packed_stride == 0 && radial.table.size() == rounded.size());
  assert(std::equal(rounded.begin(), rounded.end(), radial.table.begin()));
  // a tolerance below the float floor: refused with a notice, and the double table of the plain build
  Options tight;
  tight.spline_tol = 1e-12;
  Radial refused(parameters()), plain(parameters());
  double e1 = 0, e2 = 0;
  refused.prepare_tables(1, tight, {0}, e1, false, false, false, true);
  plain.prepare_tables(1, tight, {0}, e2);
  assert(!refused.hi_float_used && refused.pack_notice.find("packed fp64 table") != std::string::npos);
  assert(e1 == e2 && refused.table.size() == plain.table.size());
  assert(std::equal(plain.table.begin(), plain.table.end(), refused.table.begin()));
  std::cout << "packed stored_error=" << reported << " knot_error=" << err << " value_jump=" << jump_y
            << " derivative_jump=" << jump_d << " rows=" << radial.n_int << '\n';
}
#endif

int main(int argc, char** argv) {
  if (argc == 2) coefficient_dump_prefix = argv[1];
#ifdef TM_RADIAL_TABLE_OPENMP
  // This target deliberately leaves TURBOMACE_OPENMP unset, matching GNU-host
  // HIP headers, while the out-of-line table implementation uses OpenMP.
  int workers = 0;
#pragma omp parallel reduction(+ : workers)
  ++workers;
  assert(workers == omp_get_max_threads());
#endif
  std::cout << std::setprecision(17);
#ifdef TM_CPU_F32
  static_assert(std::is_same_v<decltype(Radial::table)::value_type, float>);
#else
  static_assert(std::is_same_v<decltype(Radial::table)::value_type, double>);
  check_storage_and_continuity(false);
  check_pair_grids(false);
  check_packed_table();
  check_bspline_steps();
  check_bspline_table(false);
  check_quintic_table(false);
  check_quintic_table(true);
  check_metal_budgets();
#endif
  check_storage_and_continuity(true);
  check_pair_grids(true);
#ifdef TM_CPU_F32
  check_bspline_table(true);
#endif
  Radial capped(parameters());
  Options opt;
  opt.spline_tol = 1e-30;
  double error = 0;
  capped.prepare_tables(1, opt, {0}, error);
  assert(capped.use_spline);
  assert(capped.accuracy_notice.find("4096-interval cap") != std::string::npos);
  assert(error > opt.spline_tol && std::isfinite(error));
  assert(*std::max_element(capped.seg_n, capped.seg_n + Radial::kSeg) == 4096);
  std::cout << capped.accuracy_notice << '\n';
  Radial zero(parameters(0));
  error = 0;
  zero.prepare_tables(1, opt, {0}, error);
  assert(error == 0 && zero.accuracy_notice.empty() && zero.storage_notice.empty());
}
