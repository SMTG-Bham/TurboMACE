#include "radial_host.hpp"
#include <barrier>
#include <cassert>
#include <thread>
#include <omp.h>

extern "C" void cblas_dgemm(int64_t, int64_t, int64_t, const double*, int64_t,
                             const double*, int64_t, double*, int64_t);
extern "C" void mock_reset();
extern "C" int mock_peak();
extern "C" int mock_threads();

namespace turbomace {
const std::vector<int64_t>& Params::ints(const std::string& k) const { return I.at(k); }
const std::vector<double>& Params::reals(const std::string& k) const { return F.at(k); }
namespace blas {
void gemm(bool ta, bool tb, int64_t m, int64_t n, int64_t k, double alpha,
          const double* a, int64_t lda, const double* b, int64_t ldb, double beta,
          double* c, int64_t ldc) {
  assert(!ta && !tb && alpha == 1 && beta == 0);
  cblas_dgemm(m, n, k, a, lda, b, ldb, c, ldc);
}
void gemm_rows(bool, int64_t m, int64_t, int64_t, double, const double*, int64_t,
               const double*, int64_t, double, double*, int64_t) {
  assert(m == 0);  // prepare_tables initializes BLAS threading with an empty call.
}
}  // namespace blas
}  // namespace turbomace

turbomace::Params parameters() {
  turbomace::Params p;
  p.I = {{"basis", {1}}, {"cutoff_p", {5}}, {"transform", {1}}, {"apply_cutoff", {0}},
         {"n_out", {1}}, {"groups", {1, 0, 0, 1, 0}}, {"acts", {-1}}, {"lflags", {0, 0}}};
  p.F = {{"basis_w", {1.25}}, {"gcoeff", {-0.7}}, {"cutoff_rmax", {4.5}},
         {"csts", {1}}, {"ln_eps", {0}}, {"g0_w0", {1.123456789}},
         {"t_q", {4}}, {"t_p", {2}}, {"t_a", {1}}, {"radii", {1, 2}}};
  p.shape["g0_w0"] = {1, 1};
  return p;
}

int main(int argc, char**) {
  const bool guarded = argc == 2;
  omp_set_dynamic(0);
  omp_set_num_threads(1);
  turbomace::RadialOp reference(parameters());
  turbomace::Options opt;
  opt.spline_tol = 1e-7;
  double error = 0;
  reference.prepare_tables(2, opt, {0, 1}, error, false, true);
  assert(reference.use_spline && reference.fallback_notice.empty());
  assert(!reference.table.empty());
  mock_reset();
  std::barrier start(2);
  auto prepare = [&] {
    omp_set_num_threads(2);
    turbomace::RadialOp candidate(parameters());
    double got_error = 0;
    start.arrive_and_wait();
    candidate.prepare_tables(2, opt, {0, 1}, got_error, false, true);
    assert(candidate.table == reference.table);
    assert(candidate.pair_table == reference.pair_table);
    assert(candidate.pseg_start == reference.pseg_start);
    assert(candidate.pseg_n == reference.pseg_n);
    assert(candidate.pseg_inv_h == reference.pseg_inv_h);
    assert(got_error == error);
  };
  std::thread first(prepare), second(prepare);
  first.join();
  second.join();
  assert(mock_threads() == 4);  // Two independent engines, two OMP workers each.
  assert(guarded ? mock_peak() == 1 : mock_peak() > 1);
}
