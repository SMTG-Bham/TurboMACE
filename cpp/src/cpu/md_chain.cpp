// Nose-Hoover chains on the CPU (turbomace/md_chain.hpp). Compiled with -ffp-contract=off (CMakeLists.txt).
#include "turbomace/md_chain.hpp"

namespace turbomace::md_chain {

void half_steps(int64_t n_systems, int m, double* xi, double* p, const double* q, const double* ke2,
                const double* ndof, const double* kt, int steps, int n, const double* d, double* scale) {
  for (int64_t s = 0; s < n_systems; ++s)
    scale[s] = half_step(m, xi + s * m, p + s * m, q + s * m, ke2[s], ndof[s], kt[s], steps, n, d);
}

}  // namespace turbomace::md_chain
