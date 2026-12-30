// The barostats' 3x3 matrix functions on the CPU (turbomace/md_cell.hpp). Compiled with -ffp-contract=off (CMakeLists.txt).
#include "turbomace/md_cell.hpp"

namespace turbomace::md_cell {

void apply_all(int64_t n_systems, int op, const double* a, const double* b, double* out) {
  const int width = op == kDet ? 1 : 9;
  for (int64_t s = 0; s < n_systems; ++s) apply(op, a + 9 * s, b ? b + 9 * s : nullptr, out + width * s);
}

}  // namespace turbomace::md_cell
