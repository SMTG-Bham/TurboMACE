// Fixed internal coordinates on the CPU (turbomace/internals.hpp). Compiled with -ffp-contract=off (CMakeLists.txt).
#include "turbomace/math/internal_group.hpp"
#include "turbomace/parallel.hpp"

namespace turbomace {
namespace {

// A team of one thread.
struct Solo {
  template <class F>
  void each(int n, F&& f) const {
    for (int k = 0; k < n; ++k) f(k);
  }
  double worst(double v) const { return v; }
};

}  // namespace

double internals_host(const InternalArgs& a, BondField field, uintptr_t x, uintptr_t u, double h) {
  const auto* pos = reinterpret_cast<const double*>(x);
  auto* out = reinterpret_cast<double*>(u);
  double missed = 0.0;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (a.n_groups >= 64)
#endif
  for (int64_t g = 0; g < a.n_groups; ++g) {
    internals::Direct direct;
    const Solo team;
    const double e = internals::Group(a, field, g, pos, out, h).correct(team, direct);
    if (e == 0.0) continue;
#ifdef TURBOMACE_OPENMP
#pragma omp critical(tm_internals)
#endif
    missed = bonds::worst(e, missed);
  }
  return missed;
}

}  // namespace turbomace
