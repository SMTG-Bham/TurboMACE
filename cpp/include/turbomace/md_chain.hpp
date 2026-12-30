#pragma once

#include <cmath>
#include <cstdint>

// The half step of a Nose-Hoover chain (python/turbomace/md/_chain.py, half_step), one system at a time. The CPU loop
// and the CUDA kernel share it.
namespace turbomace::md_chain {
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
#define TM_CHAIN_INLINE __host__ __device__ inline
#else
#define TM_CHAIN_INLINE inline
#endif

// Highest Suzuki-Yoshida order (weights of one sub-step)
constexpr int kMaxWeights = 7;

// d[a] is the length of sub-step a (of n), repeated steps times. Updates the chain's positions xi[m] and momenta p[m]
// (masses q[m]) and returns the factor of the thermostatted momenta, whose kinetic energy is ke2 / 2 at the start.
TM_CHAIN_INLINE double half_step(int m, double* xi, double* p, const double* q, double ke2, double ndof, double kt,
                                 int steps, int n, const double* d) {
  double scale = 1.0;
  auto force = [&](int j) { return j ? p[j - 1] * p[j - 1] / q[j - 1] - kt : ke2 - ndof * kt; };
  // the friction of thermostat j + 1 around a half kick of thermostat j
  auto inner = [&](int j, double h) {
    const double s = exp(-0.25 * h * p[j + 1] / q[j + 1]);
    p[j] = p[j] * s * s + 0.5 * h * force(j) * s;
  };
  for (int step = 0; step < steps; ++step)
    for (int a = 0; a < n; ++a) {
      const double h = d[a];
      p[m - 1] += 0.5 * h * force(m - 1);
      for (int j = m - 2; j >= 0; --j) inner(j, h);
      for (int j = 0; j < m; ++j) xi[j] += h * p[j] / q[j];
      const double f = exp(-h * p[0] / q[0]);
      scale *= f;
      ke2 = ke2 * f * f;
      for (int j = 0; j < m - 1; ++j) inner(j, h);
      p[m - 1] += 0.5 * h * force(m - 1);
    }
  return scale;
}

// half_step for systems [0, n_systems): xi, p and q hold m values per system, the others one.
void half_steps(int64_t n_systems, int m, double* xi, double* p, const double* q, const double* ke2,
                const double* ndof, const double* kt, int steps, int n, const double* d, double* scale);

}  // namespace turbomace::md_chain
