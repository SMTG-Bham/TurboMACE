// CPU MD step arithmetic (turbomace/md_host.hpp). Compiled with -ffp-contract=off (CMakeLists.txt).
#include "turbomace/md_host.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace turbomace::md_host {

void kick(int64_t n, double* v, const double* f, const double* inv_mass, double h) {
  for (int64_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) v[3 * i + k] += f[3 * i + k] * inv_mass[i] * h;
}

void drift(int64_t n, double* x, const double* v, double h) {
  for (int64_t i = 0; i < 3 * n; ++i) x[i] += v[i] * h;
}

void ou(int64_t n, double* v, double c1, const double* sigma, const double* xi) {
  for (int64_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) v[3 * i + k] = v[3 * i + k] * c1 + xi[3 * i + k] * sigma[i];
}

void remove_com(int64_t n, double* v, const double* mass, const int64_t* system, int64_t n_systems,
                const double* total_mass, const double* mask, double* p) {
  std::fill(p, p + 3 * n_systems, 0.0);
  for (int64_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) p[3 * system[i] + k] += mass[i] * v[3 * i + k];
  for (int64_t s = 0; s < n_systems; ++s)
    for (int k = 0; k < 3; ++k) {
      if (mask) p[3 * s + k] *= mask[s];
      p[3 * s + k] /= total_mass[s];
    }
  for (int64_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) v[3 * i + k] -= p[3 * system[i] + k];
}

double max_norm(int64_t n, const double* a, const double* b) {
  double top = 0.0;
  bool nan = false;
  for (int64_t i = 0; i < n; ++i) {
    double d[3];
    for (int k = 0; k < 3; ++k) d[k] = b ? a[3 * i + k] - b[3 * i + k] : a[3 * i + k];
    const double d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    nan |= std::isnan(d2);
    top = d2 > top ? d2 : top;
  }
  return nan ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(top);
}

bool all_finite(int64_t n, const double* a) {
  bool ok = true;
  for (int64_t i = 0; i < n; ++i) ok &= std::isfinite(a[i]);
  return ok;
}

}  // namespace turbomace::md_host
