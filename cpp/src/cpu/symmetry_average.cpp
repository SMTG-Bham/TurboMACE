// Averages over symmetry operations on the CPU (turbomace/symmetry_average.hpp). Compiled with -ffp-contract=off
// (CMakeLists.txt).
#include "turbomace/symmetry_average.hpp"

#include "turbomace/parallel.hpp"

namespace turbomace {

void symmetry_mean_host(const SymmetryArgs& a, SymmetryField field, uintptr_t x, uintptr_t u, uintptr_t mean) {
  const auto* from = reinterpret_cast<const double*>(x);
  auto *out = reinterpret_cast<double*>(u), *m = reinterpret_cast<double*>(mean);
  const bool many = a.n_atoms > 0 && symmetry::in<int64_t>(a.first)[a.n_atoms] >= 16384;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (many)
#endif
  for (int64_t k = 0; k < a.n_atoms; ++k) symmetry::mean_of_atom(a, field, k, from, out, m);
  (void)many;
  for (int64_t k = 0; k < a.n_atoms; ++k) symmetry::store_atom(a, field, k, from, out, m);
}

void symmetry_cells_host(const SymmetryArgs& a, uintptr_t g) {
  for (int64_t k = 0; k < a.n_systems; ++k) symmetry::mean_of_cell(a, k, reinterpret_cast<double*>(g));
}

}  // namespace turbomace
