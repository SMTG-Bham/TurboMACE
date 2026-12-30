// Ring-polymer propagation on the CPU (see turbomace/pimd_ring.hpp).
#include "turbomace/pimd_ring.hpp"

#include <algorithm>
#include <vector>

namespace turbomace::pimd_ring {
namespace {

constexpr int64_t kAtoms = 16;  // atoms per block of columns

// out[k] = sum_s m(k, s) in[s] over the n columns of a block, with m = C^T (to modes) or C (to beads). Every column is
// summed in the order of the beads, so an atom's values do not depend on the block it is in.
template <bool TO_MODES>
void product(const double* C, int64_t P, int64_t n, const double* in, double* out) {
  for (int64_t k = 0; k < P; ++k) {
    double* __restrict__ y = out + k * 3 * kAtoms;
    for (int64_t i = 0; i < n; ++i) y[i] = 0.0;
    for (int64_t s = 0; s < P; ++s) {
      const double m = TO_MODES ? C[s * P + k] : C[k * P + s];
      const double* __restrict__ x = in + s * 3 * kAtoms;
      for (int64_t i = 0; i < n; ++i) y[i] += m * x[i];
    }
  }
}

struct Block {
  const Args& g;
  int64_t a0, n;  // first atom, columns
  double *in, *q, *p, *f;
  int removed = 0;  // removals of the centre of mass's momentum

  double* row(double* x, int64_t k) const { return x + k * 3 * kAtoms; }
  const double* at(const double* x, int64_t k) const { return x + 3 * (k * g.atoms + a0); }

  void load(const double* x, double* out) const {
    for (int64_t k = 0; k < g.beads; ++k) std::copy_n(at(x, k), n, row(out, k));
  }
  void store(const double* in, double* x) const {
    for (int64_t k = 0; k < g.beads; ++k) std::copy_n(in + k * 3 * kAtoms, n, x + 3 * (k * g.atoms + a0));
  }

  void force_modes() {
    for (int64_t s = 0; s < g.beads; ++s) {
      const double* F = at(g.force, s);
      double* x = row(in, s);
      for (int64_t i = 0; i < n; ++i) x[i] = g.bias ? F[i] + g.bias[3 * a0 + i] : F[i];
    }
    product<true>(g.transform, g.beads, n, in, f);
  }
  void kick() {
    for (int64_t k = 0; k < g.beads; ++k) {
      double *P = row(p, k), *F = row(f, k);
      for (int64_t i = 0; i < n; ++i) P[i] += F[i] * g.half_dt;
    }
    constrain();
    if (g.parts != (kKick1 | kThermostat)) freeze();  // (else after the thermostat, whose heat has the kick in it)
  }
  // no momentum along fixed coordinates, and none of the centre of mass of a walker that keeps it
  void constrain() {
    for (int64_t k = 0; k < g.beads && g.free; ++k)
      for (int64_t i = 0; i < n; ++i) row(p, k)[i] *= g.free[3 * a0 + i];
    for (int64_t j = 0; j < n / 3 && g.com; ++j)
      for (int c = 0; c < 3; ++c) p[3 * j + c] -= g.along[a0 + j] * g.com[6 * g.walker[a0 + j] + 3 * removed + c];
    ++removed;
  }
  void freeze() {
    for (int64_t i = 0; i < n && g.frozen; ++i) p[i] -= g.frozen[3 * a0 + i] * p[i];
  }
  void drift() {
    for (int64_t k = 0; k < g.beads; ++k) {
      double *P = row(p, k), *Q = row(q, k);
      const double *a = g.a + k * g.atoms + a0, *b = g.b + k * g.atoms + a0, *c = g.c + k * g.atoms + a0;
      for (int64_t i = 0; i < n; ++i) {
        const double old = P[i];
        P[i] = a[i / 3] * old + b[i / 3] * Q[i];
        Q[i] = Q[i] * a[i / 3] + c[i / 3] * old;
      }
    }
  }
  double kinetic(int64_t j) const {
    double sum = 0.0;
    for (int64_t k = 0; k < g.beads; ++k) {
      const double* P = row(p, k) + 3 * j;
      sum += P[0] * P[0] + P[1] * P[1] + P[2] * P[2];
    }
    return sum * g.half_inv_mass[a0 + j];
  }
  void thermostat(int64_t tag) {
    for (int64_t j = 0; j < n / 3; ++j) g.heat[a0 + j] += kinetic(j);
    for (int64_t k = 0; k < g.beads; ++k)
      for (int64_t j = 0; j < n / 3; ++j) {
        double* P = row(p, k) + 3 * j;
        const int64_t i = k * g.atoms + a0 + j, key = g.keys[i] ^ tag;
        for (int c = 0; c < 3; ++c) P[c] = P[c] * g.damp[i] + normal(key, c) * g.kick[i];
      }
    constrain();
    for (int64_t j = 0; j < n / 3; ++j) g.heat[a0 + j] -= kinetic(j);
    freeze();
  }

  void run(int64_t tag) {
    if (g.parts == kForces) {
      force_modes();
      return store(f, g.mf);
    }
    const bool modes = g.mp, drifts = g.parts & (kDrift1 | kDrift2);
    if (modes) {
      load(g.mp, p);
      if (g.parts & (kKick1 | kKick2)) {
        if (drifts) {
          load(g.mf, f);
        } else {
          force_modes();
          store(f, g.mf);
        }
      }
      if (drifts) load(g.mq, q);
    } else {
      load(g.p, in);
      product<true>(g.transform, g.beads, n, in, p);
      if (g.parts & (kKick1 | kKick2)) force_modes();
      if (drifts) {
        load(g.q, in);
        product<true>(g.transform, g.beads, n, in, q);
      }
    }
    if (g.parts & kKick1) kick();
    if (g.parts & kDrift1) drift();
    if (g.parts & kThermostat) thermostat(tag);
    if (g.parts & kKick2) kick();
    if (g.parts & kDrift2) drift();
    if (drifts) {
      if (modes) store(q, g.mq);
      product<false>(g.transform, g.beads, n, q, in);
      for (int64_t k = 0; k < g.beads && g.free; ++k)
        for (int64_t i = 0; i < n; ++i) row(in, k)[i] = row(in, k)[i] * g.free[3 * a0 + i] + g.hold[3 * a0 + i];
      store(in, g.q);
    }
    if (modes) {
      store(p, g.mp);
    } else {
      product<false>(g.transform, g.beads, n, p, in);
      store(in, g.p);
    }
  }
};

}  // namespace

void step(const Args& g) {
  const int64_t tag = draw_tag(g.seed, g.counter), blocks = (g.atoms + kAtoms - 1) / kAtoms;
#pragma omp parallel if (g.beads * g.atoms >= 4096)
  {
    std::vector<double> work(size_t(4 * g.beads * 3 * kAtoms));
    const int64_t size = g.beads * 3 * kAtoms;
#pragma omp for schedule(static)
    for (int64_t i = 0; i < blocks; ++i) {
      const int64_t a0 = i * kAtoms, n = 3 * std::min(kAtoms, g.atoms - a0);
      Block{g, a0, n, work.data(), work.data() + size, work.data() + 2 * size, work.data() + 3 * size}.run(tag);
    }
  }
}

void com(const Args& g, double* out) {
  const int64_t tag = draw_tag(g.seed, g.counter);
#pragma omp parallel for schedule(static) if (g.beads * g.atoms >= 4096)
  for (int64_t i = 0; i < g.atoms; ++i) com_terms(g, tag, i, out + 6 * i);
}

}  // namespace turbomace::pimd_ring
