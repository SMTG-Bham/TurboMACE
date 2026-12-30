#pragma once
// The propagation of a ring polymer between two force calls (python/turbomace/pimd/_ring.py) as one CPU loop over
// the atoms or one CUDA kernel (cpp/src/cpu/pimd_ring.cpp, cpp/src/cuda/cuda_pimd.cu): kicks, free ring steps and local
// PILE thermostat steps in normal modes, with the noise of python/turbomace/pimd/noise.py.
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define TM_RING_INLINE __host__ __device__ inline
#else
#define TM_RING_INLINE inline
#endif

namespace turbomace::pimd_ring {

constexpr int64_t kMaxBeads = 256;  // of the CUDA kernel, which holds the beads of an atom in one block

// The parts of a half step, in this order. Bead values are written at the end: the momenta always, the positions with
// kDrift1 or kDrift2. kForces alone only takes the force to its modes mf.
enum Part : int { kKick1 = 1, kDrift1 = 2, kThermostat = 4, kKick2 = 8, kDrift2 = 16, kForces = 32 };

struct Args {
  int64_t beads, atoms;
  int parts;
  double half_dt;
  const double* transform;  // [P, P], beads = transform modes
  double *q, *p;            // [P, A, 3] bead positions and momenta
  const double *force, *bias;  // [P, A, 3], and [A, 3] or null: a force on every bead of the atom
  const double *a, *b, *c;  // [P, A]: P_k <- a P_k + b Q_k, Q_k <- c P_k + a Q_k
  const double *damp, *kick;  // [P, A]: P_k <- damp P_k + kick xi
  const int64_t* keys;      // [P, A] hashed keys of the noise
  int64_t seed, counter;    // the seed's tag and the draw's counter
  double* heat;             // [A]: gains the kinetic energy before the thermostat minus the one after it
  const double* half_inv_mass;  // [A]
  // A run that keeps its state in normal modes: [P, A, 3] each, or null. p is not used then. The first kick of a half
  // step that has no drift takes the new force and keeps its modes in mf, every other kick takes mf.
  double *mq, *mp, *mf;
  // Constraints, each or null. free [A, 3] is 0 along fixed coordinates, which keep the positions hold [A, 3], and
  // frozen [A, 3] is 1 along coordinates whose centroid has no momentum. A walker with a fixed centroid centre of mass
  // loses along [A] times its sums com [W, 2, 3] from the centroid momenta (see com_terms), zero for other walkers.
  const double *free, *hold, *frozen;
  const double *along, *ratio, *com;
  const int64_t* walker;  // [A]
};

// python/turbomace/_hashrng.py, on 63 bits with an arithmetic shift of the first (signed) value
TM_RING_INLINE int64_t mix(int64_t x, int n) {
  for (int i = 0; i < n; ++i) {
    x ^= x >> 29;
    x = int64_t(uint64_t(x) * 0x5851F42D4C957F2Dull & 0x7FFFFFFFFFFFFFFFull);
    x ^= x >> 31;
  }
  return x;
}

// noise.counter_tag
TM_RING_INLINE int64_t draw_tag(int64_t seed, int64_t counter) {
  const uint64_t x = (uint64_t(counter) * 0x9E3779B97F4A7C1ull + 0x632BE5ABull) ^ uint64_t(seed);
  return mix(int64_t(x & 0x7FFFFFFFFFFFFFFFull), 2);
}

TM_RING_INLINE double uniform(int64_t key, int k) {  // the k-th uniform of a tagged key (noise._normals6, thermostat)
  constexpr uint64_t stream = uint64_t(1) << 22;
  const uint64_t x = uint64_t(key) * 0x2545F491ull + (stream * 6 + uint64_t(k)) * 0x632BE5ABull + 0x9E3779B9ull;
  return (double(mix(int64_t(x), 3) >> 11) + 0.5) / 4503599627370496.0;
}

TM_RING_INLINE double normal(int64_t key, int c) {
  return sqrt(-2.0 * log(uniform(key, c))) * cos(6.283185307179586 * uniform(key, 3 + c));
}

// The centroid momentum that atom i gains, times ratio[i], before the first [0..2] and the second [3..5] time that a half
// step takes the centre of mass's momentum out: after its first kick or thermostat and after the other one. The first
// removal leaves no sum, and a thermostat damps the centroids of a walker alike, so what is left to remove the second
// time is the sum over the second part's own forces or noise. The driver adds the terms up over each walker.
TM_RING_INLINE void com_terms(const Args& g, int64_t tag, int64_t i, double* out) {
  const double norm = g.transform[0];  // the first mode is the sum of the beads times this
  const bool kicks = g.parts & (kKick1 | kKick2), thermostat = g.parts & kThermostat;
  const bool kicks_first = g.parts & kKick1 || !thermostat;
  for (int c = 0; c < 3; ++c) {
    double p = 0.0, f = 0.0;
    for (int64_t s = 0; s < g.beads; ++s) {
      const int64_t j = 3 * (s * g.atoms + i) + c;
      p += g.p[j];
      if (kicks) f += g.bias ? g.force[j] + g.bias[3 * i + c] : g.force[j];
    }
    p *= norm;
    f *= norm * g.half_dt;
    const double noise = thermostat ? normal(g.keys[i] ^ tag, c) * g.kick[i] : 0.0;
    out[c] = g.ratio[i] * (kicks_first ? p + f : p * g.damp[i] + noise);
    out[3 + c] = g.ratio[i] * (kicks_first ? noise : f);
  }
}

void step(const Args& a);                                             // on the CPU
void com(const Args& a, double* out);                                 // com_terms of every atom, [A, 6]
void cuda_step(const Args& a, uintptr_t stream);                      // with device pointers
void cuda_com(const Args& a, uintptr_t out, uintptr_t stream);

}  // namespace turbomace::pimd_ring
