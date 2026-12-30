// Fixed bond lengths on the CPU (turbomace/bonds.hpp). Compiled with -ffp-contract=off (CMakeLists.txt).
#include "turbomace/math/bond_group.hpp"
#include "turbomace/parallel.hpp"

namespace turbomace {

double bonds_host(const BondArgs& a, BondField field, uintptr_t x, uintptr_t u, double h) {
  const auto* pos = reinterpret_cast<const double*>(x);
  auto* out = reinterpret_cast<double*>(u);
  double missed = 0.0;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (a.n_groups >= 256)
#endif
  for (int64_t g = 0; g < a.n_groups; ++g) {
    bonds::Group group;
    const double e = bonds::correct_group(a, field, g, pos, out, h, group);
    if (e == 0.0) continue;
#ifdef TURBOMACE_OPENMP
#pragma omp critical(tm_bonds)
#endif
    missed = bonds::worst(e, missed);
  }
  return missed;
}

}  // namespace turbomace
