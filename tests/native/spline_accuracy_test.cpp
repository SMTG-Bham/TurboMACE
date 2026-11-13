#include "radial_host.hpp"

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
#endif
  check_storage_and_continuity(true);
  check_pair_grids(true);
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
