// Ring-polymer propagation as one kernel (see turbomace/pimd_ring.hpp).
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "turbomace/pimd_ring.hpp"
#include "cuda_buffer.hpp"

namespace turbomace::pimd_ring {
namespace {

constexpr int kThreads = 128;  // per block, unless one atom has more beads

// A thread holds one normal mode of one atom, and a block all modes of n atoms. The products with the transform read
// the beads (or modes) of the thread's atom from shared memory. Every sum runs over the beads in order, so an atom's
// values do not depend on the atoms beside it.
__global__ void k_ring(Args g, int64_t tag, int n) {
  extern __shared__ double shared[];
  const int P = int(g.beads), k = int(threadIdx.x) % P, j = int(threadIdx.x) / P;
  const int64_t a = int64_t(blockIdx.x) * n + j;
  const bool on = a < g.atoms;
  const int64_t i = k * g.atoms + a;  // this bead or mode of this atom
  double* const mine = shared + 3 * j * P;
  double* const kinetic = shared + 3 * n * P + 2 * j * P;

  // y = sum_s m(k, s) x_s, with x_s given by thread s and m = C^T (to modes) or C (to beads)
  auto product = [&](bool to_modes, const double* x, double* y) {
    for (int c = 0; c < 3; ++c) mine[3 * k + c] = x[c];
    __syncthreads();
    double t[3] = {0.0, 0.0, 0.0};
    for (int s = 0; s < P; ++s) {
      const double m = to_modes ? g.transform[s * P + k] : g.transform[k * P + s];
      for (int c = 0; c < 3; ++c) t[c] += m * mine[3 * s + c];
    }
    __syncthreads();
    for (int c = 0; c < 3; ++c) y[c] = t[c];
  };
  auto load = [&](const double* x, double* y) {
    for (int c = 0; c < 3; ++c) y[c] = on ? x[3 * i + c] : 0.0;
  };
  auto store = [&](const double* y, double* x) {
    for (int c = 0; c < 3 && on; ++c) x[3 * i + c] = y[c];
  };

  const bool modes = g.mp, drifts = g.parts & (kDrift1 | kDrift2);
  double q[3], p[3], f[3], x[3];
  auto force_modes = [&] {
    load(g.force, x);
    for (int c = 0; c < 3 && g.bias && on; ++c) x[c] += g.bias[3 * a + c];
    product(true, x, f);
  };
  if (g.parts == kForces) {
    force_modes();
    store(f, g.mf);
    return;
  }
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
    load(g.p, x);
    product(true, x, p);
    if (g.parts & (kKick1 | kKick2)) force_modes();
    if (drifts) {
      load(g.q, x);
      product(true, x, q);
    }
  }
  int removed = 0;  // removals of the centre of mass's momentum
  // no momentum along fixed coordinates, and none of the centre of mass of a walker that keeps it
  auto constrain = [&] {
    for (int c = 0; c < 3 && g.free && on; ++c) p[c] *= g.free[3 * a + c];
    for (int c = 0; c < 3 && g.com && on && k == 0; ++c) p[c] -= g.along[a] * g.com[6 * g.walker[a] + 3 * removed + c];
    ++removed;
  };
  auto freeze = [&] {
    for (int c = 0; c < 3 && g.frozen && on && k == 0; ++c) p[c] -= g.frozen[3 * a + c] * p[c];
  };
  auto kick = [&] {
    for (int c = 0; c < 3; ++c) p[c] += f[c] * g.half_dt;
    constrain();
    if (g.parts != (kKick1 | kThermostat)) freeze();  // (else after the thermostat, whose heat has the kick in it)
  };
  auto drift = [&] {
    if (!on) return;
    const double A = g.a[i], B = g.b[i], C = g.c[i];
    for (int c = 0; c < 3; ++c) {
      const double old = p[c];
      p[c] = A * old + B * q[c];
      q[c] = q[c] * A + C * old;
    }
  };
  if (g.parts & kKick1) kick();
  if (g.parts & kDrift1) drift();
  if (g.parts & kThermostat) {
    if (on) {
      const int64_t key = g.keys[i] ^ tag;
      const double damp = g.damp[i], amplitude = g.kick[i];
      kinetic[2 * k] = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
      for (int c = 0; c < 3; ++c) p[c] = p[c] * damp + normal(key, c) * amplitude;
      constrain();
      kinetic[2 * k + 1] = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
      freeze();
    }
    __syncthreads();
    if (on && k == 0) {
      double before = 0.0, after = 0.0;
      for (int s = 0; s < P; ++s) before += kinetic[2 * s], after += kinetic[2 * s + 1];
      g.heat[a] = g.heat[a] + before * g.half_inv_mass[a] - after * g.half_inv_mass[a];
    }
  }
  if (g.parts & kKick2) kick();
  if (g.parts & kDrift2) drift();
  if (drifts) {
    if (modes) store(q, g.mq);
    product(false, q, x);
    for (int c = 0; c < 3 && g.free && on; ++c) x[c] = x[c] * g.free[3 * a + c] + g.hold[3 * a + c];
    store(x, g.q);
  }
  if (modes) {
    store(p, g.mp);
  } else {
    product(false, p, x);
    store(x, g.p);
  }
}

__global__ void k_ring_com(Args g, int64_t tag, double* out) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < g.atoms; i += int64_t(gridDim.x) * blockDim.x)
    com_terms(g, tag, i, out + 6 * i);
}

void check(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) cuda_detail::throw_cuda_error(e, std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void cuda_step(const Args& g, uintptr_t stream) {
  if (g.beads < 1 || g.beads > kMaxBeads) throw std::invalid_argument("too many beads for the ring kernel");
  if (g.atoms <= 0) return;
  const int n = int(std::max<int64_t>(1, kThreads / g.beads)), threads = n * int(g.beads);
  const unsigned blocks = unsigned((g.atoms + n - 1) / n);
  k_ring<<<blocks, threads, size_t(5 * threads) * sizeof(double), reinterpret_cast<cudaStream_t>(stream)>>>(
      g, draw_tag(g.seed, g.counter), n);
  check("ring-polymer step");
}

void cuda_com(const Args& g, uintptr_t out, uintptr_t stream) {
  if (g.atoms <= 0) return;
  k_ring_com<<<unsigned((g.atoms + kThreads - 1) / kThreads), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      g, draw_tag(g.seed, g.counter), reinterpret_cast<double*>(out));
  check("ring-polymer centre of mass");
}

}  // namespace turbomace::pimd_ring
