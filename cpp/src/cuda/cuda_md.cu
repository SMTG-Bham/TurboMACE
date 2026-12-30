// Fused integrator halves of an MD step (see turbomace/cuda_md.hpp).
#include <cuda_runtime.h>
#include <cub/device/device_segmented_reduce.cuh>
#ifdef CUB_WRAPPED_NAMESPACE
namespace cub = CUB_NS_QUALIFIER;
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "turbomace/cuda_md.hpp"
#include "turbomace/cv_geometry.hpp"
#include "turbomace/md_cell.hpp"
#include "turbomace/md_chain.hpp"
#include "cuda_buffer.hpp"
#include "cuda_md_stretch.cuh"

namespace turbomace {
namespace {

constexpr int kBlock = 256;
constexpr int kRows = 4;  // rows a thread of k_md_pre loads at once

// A generic sum operation selects the segmented reduction used by the
// tensor implementation. The built-in CUB Sum uses a different tree.
struct MdSum {
  __host__ __device__ double operator()(double a, double b) const { return a + b; }
};

__global__ void k_cv_rotation(int64_t size, const double* cov, double* out) {
  for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < size; i += int64_t(gridDim.x)*blockDim.x)
    cv_rotation(cov+9*i,out+9*i);
}

__global__ void k_cv_images(int64_t size, int64_t pairs, const double* d, const double* cells,
                            const int32_t* ranks, double* output) {
  for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < size; i += int64_t(gridDim.x)*blockDim.x) {
    const int64_t s = i/pairs;
    cv_image(d+3*i, cells+9*s, ranks[s], output+3*i);
  }
}

__global__ void k_md_begin(int64_t* slot, int64_t* nstep, int64_t step) {
  *slot = 0;
  *nstep = step;
}

template <class T>
__host__ __device__ __forceinline__ T* P(uintptr_t p) {
  return reinterpret_cast<T*>(p);
}

// amax with NaN propagation (torch.amax)
__device__ __forceinline__ double max_nan(double a, double b) {
  if (a != a) return a;
  if (b != b) return b;
  return a > b ? a : b;
}

// A system's sum of m v: its rows in chunks of kBlock, one row per thread, then the chunks' sums added in the same way
// with chunk c on thread c % kBlock. The order depends only on the system's own rows, so one block per system and one
// block per chunk give the same bits.
// block_sum adds M vectors over the threads of a block: the lanes of each warp, then the warps in order (part, out:
// shared memory).
template <int M>
__device__ void block_sum(double (&sum)[M][3], double (*part)[3][kBlock / 32], double (*out)[3]) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int e = 0; e < 3 * M; ++e) {
    double& x = sum[e / 3][e % 3];
    for (int o = 16; o > 0; o >>= 1) x = __dadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
    if ((tid & 31) == 0) part[e / 3][e % 3][tid >> 5] = x;
  }
  __syncthreads();
  if (tid < 3 * M) {
    const double* p = part[tid / 3][tid % 3];
    double s = p[0];
    for (int w = 1; w < kBlock / 32; ++w) s = __dadd_rn(s, p[w]);
    out[tid / 3][tid % 3] = s;
  }
  __syncthreads();
}

// Add the sums of the kRows chunks from c on to their threads' part of the system's sum
__device__ __forceinline__ void add_chunks(double (&sum)[kRows][3], int64_t c, double (*part)[3][kBlock / 32],
                                           double (*out)[3], double (&top)[1][3]) {
  block_sum<kRows>(sum, part, out);
#pragma unroll
  for (int u = 0; u < kRows; ++u)  // (an absent chunk adds zero)
    if (threadIdx.x == (c + u) % kBlock)
      for (int k = 0; k < 3; ++k) top[0][k] = __dadd_rn(top[0][k], out[u][k]);
  __syncthreads();
}

// Remove each system's centre-of-mass velocity (one block per system), with the sums of k_md_pre.
__global__ void __launch_bounds__(kBlock) k_md_com(const int64_t* off, const double* mass, const double* total,
                                                   double* vel) {
  __shared__ double part[kRows][3][kBlock / 32], out[kRows][3];
  const int64_t s = blockIdx.x, r0 = off[s], r1 = off[s + 1];
  double top[1][3] = {};
  for (int64_t c = 0; r0 + c * kBlock < r1; c += kRows) {
    double sum[kRows][3] = {};
#pragma unroll
    for (int u = 0; u < kRows; ++u) {
      const int64_t i = r0 + (c + u) * kBlock + threadIdx.x;
      if (i < r1)
        for (int k = 0; k < 3; ++k) sum[u][k] = __dmul_rn(mass[i], vel[3 * i + k]);
    }
    add_chunks(sum, c, part, out, top);
  }
  block_sum<1>(top, part, out);
  double q[3];
  for (int k = 0; k < 3; ++k) q[k] = __ddiv_rn(out[0][k], total[s]);
  for (int64_t i = r0 + threadIdx.x; i < r1; i += kBlock)
    for (int k = 0; k < 3; ++k) vel[3 * i + k] = __dsub_rn(vel[3 * i + k], q[k]);
}

// One system over many blocks, a chunk each: the chunks' sums (double[3] per block), then every block adds them up and
// removes the velocity from its rows.
__device__ void chunk_velocity(const double* sums, int64_t blocks, double total, double (*part)[3][kBlock / 32],
                               double (*out)[3], double* q) {
  double top[1][3] = {};
  for (int64_t c = threadIdx.x; c < blocks; c += kBlock)
    for (int k = 0; k < 3; ++k) top[0][k] = __dadd_rn(top[0][k], sums[3 * c + k]);
  block_sum<1>(top, part, out);
  for (int k = 0; k < 3; ++k) q[k] = __ddiv_rn(out[0][k], total);
}

__global__ void __launch_bounds__(kBlock) k_md_com_sum(int64_t n, const double* mass, const double* vel, double* sums) {
  __shared__ double part[1][3][kBlock / 32], out[1][3];
  const int64_t i = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  double sum[1][3] = {};
  if (i < n)
    for (int k = 0; k < 3; ++k) sum[0][k] = __dmul_rn(mass[i], vel[3 * i + k]);
  block_sum<1>(sum, part, out);
  if (threadIdx.x < 3) sums[3 * int64_t(blockIdx.x) + threadIdx.x] = out[0][threadIdx.x];
}

__global__ void __launch_bounds__(kBlock) k_md_com_sub(int64_t n, const double* total, const double* sums, double* vel) {
  __shared__ double part[1][3][kBlock / 32], out[1][3];
  const int64_t i = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  double q[3];
  chunk_velocity(sums, gridDim.x, *total, part, out, q);
  if (i < n)
    for (int k = 0; k < 3; ++k) vel[3 * i + k] = __dsub_rn(vel[3 * i + k], q[k]);
}

// The end of a pre step: block s has the largest displacement mx (per thread) and the probe of its rows. The last block
// to finish turns the bounds of all blocks (scratch: 2 doubles each) into the check row of this slot.
__device__ void finish_pre(const MdPreArgs& a, int64_t slot, int64_t s, double mx, int bad, double* red_b,
                           int* is_last) {
  const int tid = threadIdx.x;
  auto reduce_bound = [&](double m) {
    for (int o = 16; o > 0; o >>= 1) m = max_nan(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((tid & 31) == 0) red_b[tid >> 5] = m;
    __syncthreads();
    if (tid == 0)
      for (int w = 1; w < kBlock / 32; ++w) m = max_nan(m, red_b[w]);
    return m;  // (thread 0)
  };
  double* bounds = P<double>(a.scratch);
  mx = reduce_bound(mx);
  const int any_bad = __syncthreads_or(bad);
  if (tid == 0) {
    bounds[2 * s] = mx;
    bounds[2 * s + 1] = any_bad ? 1.0 : 0.0;
    __threadfence();
    *is_last = atomicAdd(P<unsigned>(a.ticket), 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!*is_last) return;
  __threadfence();
  double m = 0.0;
  int b = 0;
  for (int64_t j = tid; j < gridDim.x; j += kBlock) {
    m = max_nan(m, P<const volatile double>(a.scratch)[2 * j]);
    b |= P<const volatile double>(a.scratch)[2 * j + 1] > 0.0;
  }
  m = reduce_bound(m);
  b = __syncthreads_or(b);
  if (tid) return;
  double* chk = P<double>(a.chk) + 2 * slot;
  chk[0] = __dadd_rn(__dmul_rn(2.0, m), *P<const double>(a.extra));
  chk[1] = b ? __longlong_as_double(0x7ff8000000000000LL) : 0.0;
  *P<int64_t>(a.slot) = slot + 1;
  *P<unsigned>(a.ticket) = 0u;
}

__device__ __forceinline__ double displacement(const double* d) {
  return sqrt(__fma_rn(d[2], d[2], __fma_rn(d[1], d[1], __dmul_rn(d[0], d[0]))));
}

// One block per system. The sequence is that of MDStepper.before_forces plus the step graph's snapshot and skin
// bound (md/_stepgraph.py _pre), each torch kernel's rounding kept:
//   Save the state, then round the products and sums in the kick and drifts separately, as in the Python stepper.
//   Langevin scales the velocity before adding noise. If requested, remove the mass-weighted mean velocity
//   (as cuda_md_com does) before the final drift. The skin bound is twice the maximum displacement plus extra.
// A large single NVE system can use independent slices. Only block
// zero saves the global fields. The last block combines all slice bounds.
template <bool Split = false>
__global__ void __launch_bounds__(kBlock) k_md_pre(MdPreArgs a) {
  const int64_t s = blockIdx.x;
  const int64_t* off = P<const int64_t>(a.offsets);
  const int64_t r0 = Split ? s * a.n_atoms / gridDim.x : off[s];
  const int64_t r1 = Split ? (s + 1) * a.n_atoms / gridDim.x : off[s + 1];
  const int tid = threadIdx.x;
  double* pos = P<double>(a.pos);
  double* vel = P<double>(a.vel);
  const double* F = P<const double>(a.forces);
  const double* invm = P<const double>(a.inv_mass);
  __shared__ double part[kRows][3][kBlock / 32], out[kRows][3];
  __shared__ double red_b[kBlock / 32];
  __shared__ int is_last;

  const int64_t slot = *P<const int64_t>(a.slot);
  double* ring = P<double>(a.ring) + slot * a.blob_numel;
  const int64_t N3 = 3 * a.n_atoms;
  const bool langevin = !Split && a.langevin, fix_com = langevin && a.fix_com;
  const double half = a.half;
  int bad = 0;
  // the fields after the positions, velocities and forces of the snapshot (the state before the step)
  if (tid == 0 && (!Split || !s)) {
    const double en = P<const double>(a.energy)[s];
    ring[3 * N3 + s] = en;
    bad |= !isfinite(en);
  }
  if (a.has_w && tid < 9 && (!Split || !s))
    ring[3 * N3 + a.n_systems + 9 * s + tid] = P<const double>(a.virial)[9 * s + tid];

  // A thread owns every kBlock-th row and takes kRows of them at a time, all loads first: they wait for memory together.
  // Snapshot, half kick, first drift, noise and the terms of the centre of mass.
  double top[1][3] = {};
  for (int64_t c0 = 0; r0 + c0 * kBlock < r1; c0 += kRows) {  // (every thread takes every turn: add_chunks has barriers)
    const int64_t i0 = r0 + c0 * kBlock + tid;
    double x[kRows][3], v[kRows][3], f[kRows][3], z[kRows][3], im[kRows], sg[kRows], m[kRows], sum[kRows][3] = {};
#pragma unroll
    for (int u = 0; u < kRows; ++u) {
      const int64_t i = i0 + u * kBlock;
      if (i >= r1) continue;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        x[u][k] = pos[3 * i + k];
        v[u][k] = vel[3 * i + k];
        f[u][k] = F[3 * i + k];
        if (langevin) z[u][k] = P<const double>(a.noise)[3 * i + k];
      }
      im[u] = invm[i];
      if (langevin) sg[u] = P<const double>(a.sigma)[i];
      if (fix_com) m[u] = P<const double>(a.mass)[i];
    }
#pragma unroll
    for (int u = 0; u < kRows; ++u) {
      const int64_t i = i0 + u * kBlock;
      if (i >= r1) continue;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int64_t e = 3 * i + k;
        ring[e] = x[u][k];
        ring[N3 + e] = v[u][k];
        ring[2 * N3 + e] = f[u][k];
        bad |= !isfinite(f[u][k]);
        double w = __dadd_rn(v[u][k], __dmul_rn(__dmul_rn(f[u][k], im[u]), half));
        pos[e] = __dadd_rn(x[u][k], __dmul_rn(w, langevin ? half : a.dt));
        if (langevin) {
          w = __dmul_rn(w, a.c1);
          w = __dadd_rn(w, __dmul_rn(z[u][k], sg[u]));
        }
        vel[e] = w;
        if (fix_com) sum[u][k] = __dmul_rn(m[u], w);
      }
    }
    if (fix_com) add_chunks(sum, c0, part, out, top);
  }
  double q[3];
  if (fix_com) {
    block_sum<1>(top, part, out);
    for (int k = 0; k < 3; ++k) q[k] = __ddiv_rn(out[0][k], P<const double>(a.total_mass)[s]);
  }

  // the centre of mass, the last drift and the skin bound of this system's atoms
  const double* anc = P<const double>(a.anchor);
  double mx = 0.0;
  for (int64_t i0 = r0 + tid; i0 < r1; i0 += kRows * kBlock) {
    double x[kRows][3], v[kRows][3], c[kRows][3];
#pragma unroll
    for (int u = 0; u < kRows; ++u) {
      const int64_t i = i0 + u * kBlock;
      if (i >= r1) continue;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        x[u][k] = pos[3 * i + k];
        c[u][k] = anc[3 * i + k];
        if (langevin) v[u][k] = vel[3 * i + k];
      }
    }
#pragma unroll
    for (int u = 0; u < kRows; ++u) {
      const int64_t i = i0 + u * kBlock;
      if (i >= r1) continue;
      double d[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        double y = x[u][k];
        if (langevin) {
          double w = v[u][k];
          if (fix_com) {
            w = __dsub_rn(w, q[k]);
            vel[3 * i + k] = w;
          }
          y = __dadd_rn(y, __dmul_rn(w, half));
          pos[3 * i + k] = y;
        }
        d[k] = __dsub_rn(y, c[u][k]);
      }
      mx = max_nan(mx, displacement(d));
    }
  }
  finish_pre(a, slot, s, mx, bad, red_b, &is_last);
}

// k_md_pre for one large system with Langevin noise, a chunk of kBlock rows per block and the same bits. The centre of
// mass needs every row, so the step is cut there: k_md_noise ends with the chunks' sums, k_md_drift starts from them.
// scratch: 2 doubles per block (bound, probe), then 3 per block (sums).
__global__ void __launch_bounds__(kBlock) k_md_noise(MdPreArgs a) {
  __shared__ double part[1][3][kBlock / 32], out[1][3];
  const int tid = threadIdx.x;
  const int64_t b = blockIdx.x, i = b * kBlock + tid, N3 = 3 * a.n_atoms;
  double* ring = P<double>(a.ring) + *P<const int64_t>(a.slot) * a.blob_numel;
  int bad = 0;
  if (!b && !tid) {
    const double en = *P<const double>(a.energy);
    ring[3 * N3] = en;
    bad |= !isfinite(en);
  }
  if (!b && a.has_w && tid < 9) ring[3 * N3 + 1 + tid] = P<const double>(a.virial)[tid];
  double sum[1][3] = {};
  if (i < a.n_atoms) {
    double *pos = P<double>(a.pos), *vel = P<double>(a.vel);
    const double im = P<const double>(a.inv_mass)[i], sg = P<const double>(a.sigma)[i], m = P<const double>(a.mass)[i];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int64_t e = 3 * i + k;
      const double x = pos[e], v = vel[e], f = P<const double>(a.forces)[e], z = P<const double>(a.noise)[e];
      ring[e] = x;
      ring[N3 + e] = v;
      ring[2 * N3 + e] = f;
      bad |= !isfinite(f);
      double w = __dadd_rn(v, __dmul_rn(__dmul_rn(f, im), a.half));
      pos[e] = __dadd_rn(x, __dmul_rn(w, a.half));
      w = __dadd_rn(__dmul_rn(w, a.c1), __dmul_rn(z, sg));
      vel[e] = w;
      sum[0][k] = __dmul_rn(m, w);
    }
  }
  double* scratch = P<double>(a.scratch);
  bad = __syncthreads_or(bad);
  if (!tid) scratch[2 * b + 1] = bad ? 1.0 : 0.0;
  if (!a.fix_com) return;
  block_sum<1>(sum, part, out);
  if (tid < 3) scratch[2 * int64_t(gridDim.x) + 3 * b + tid] = out[0][tid];
}

__global__ void __launch_bounds__(kBlock) k_md_drift(MdPreArgs a) {
  __shared__ double part[1][3][kBlock / 32], out[1][3], red_b[kBlock / 32];
  __shared__ int is_last;
  const int64_t b = blockIdx.x, i = b * kBlock + threadIdx.x;
  const double* scratch = P<const double>(a.scratch);
  double q[3], mx = 0.0;
  if (a.fix_com)
    chunk_velocity(scratch + 2 * int64_t(gridDim.x), gridDim.x, *P<const double>(a.total_mass), part, out, q);
  if (i < a.n_atoms) {
    double *pos = P<double>(a.pos), *vel = P<double>(a.vel), d[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int64_t e = 3 * i + k;
      double w = vel[e];
      if (a.fix_com) vel[e] = w = __dsub_rn(w, q[k]);
      const double y = __dadd_rn(pos[e], __dmul_rn(w, a.half));
      pos[e] = y;
      d[k] = __dsub_rn(y, P<const double>(a.anchor)[e]);
    }
    mx = displacement(d);
  }
  const int bad = scratch[2 * b + 1] > 0.0;
  finish_pre(a, *P<const int64_t>(a.slot), b, mx, bad, red_b, &is_last);
}
__global__ void k_md_post(int64_t n3, double half, double* __restrict__ vel, const double* __restrict__ F,
                          const double* __restrict__ invm, int64_t* __restrict__ nstep) {
  const int64_t e = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (e < n3) vel[e] = __dadd_rn(vel[e], __dmul_rn(invm ? __dmul_rn(F[e], invm[e / 3]) : F[e], half));
  if (e == 0 && nstep) *nstep += 1;
}

// One system, float64 state. Keep the speed check at the existing sync
// boundary and the finite-value probe independent of the skin decision.
__device__ double md_speed(const double* vel, int i) {
  const double x = vel[3 * i], y = vel[3 * i + 1], z = vel[3 * i + 2];
  return sqrt(__fma_rn(z, z, __fma_rn(y, y, __dmul_rn(x, x))));
}

__global__ void k_md_flags(int n, const double* energy, const double* force, const double* vel,
                           double dt, double limit, bool* flags) {
  const int t = threadIdx.x;
  bool bad = energy && t == 0 && !isfinite(energy[0]);
  bool fast = false;
  for (int i = t; i < n; i += kBlock) {
    if (force)
      bad |= !isfinite(force[3 * i]) || !isfinite(force[3 * i + 1]) || !isfinite(force[3 * i + 2]);
    if (vel) fast |= !(__dmul_rn(md_speed(vel, i), dt) <= limit);
  }
  const int invalid = __syncthreads_or(bad);
  const int runaway = __syncthreads_or(fast);
  if (!t) {
    if (energy) flags[0] = invalid;
    if (vel) flags[energy ? 1 : 0] = runaway;
  }
}

__global__ void k_md_status(int n, const double* vel, int count, const double* checks, double* result) {
  const int t = threadIdx.x;
  for (int i = t; i < count; i += kBlock) result[i] = checks[i];
  double m = 0.;
  for (int i = t; i < n; i += kBlock) m = max_nan(m, md_speed(vel, i));
  for (int o = 16; o; o /= 2) m = max_nan(m, __shfl_xor_sync(0xffffffffu, m, o));
  __shared__ double partial[kBlock / 32];
  if ((t & 31) == 0) partial[t / 32] = m;
  __syncthreads();
  if (!t) {
    for (int i = 1; i < kBlock / 32; ++i) m = max_nan(m, partial[i]);
    result[count] = m;
  }
}

// Match the three-lane CUDA sum order (x + z) + y. Scalar unit
// conversions multiply by the reciprocal in the tensor implementation.
// Preserve the driver's per-system reduction by supplying its per-atom terms.
__global__ void k_md_twice_ke(int n, const double* vel, const double* mass, double* terms) {
  const int i = blockIdx.x * kBlock + threadIdx.x;
  if (i < n) {
    const double x = vel[3 * i], y = vel[3 * i + 1], z = vel[3 * i + 2];
    terms[i] = __dmul_rn(mass[i], __dadd_rn(__dadd_rn(__dmul_rn(x, x), __dmul_rn(z, z)), __dmul_rn(y, y)));
  }
}

__global__ void k_md_log(const double* twice_ke, const double* energy, const double* virial,
                         const double* volume, double dof, double kb, double gpa, double kt, double* row) {
  const double k = __dmul_rn(0.5, *twice_ke);
  const double trace = __dadd_rn(__dadd_rn(virial[0], virial[8]), virial[4]);
  row[0] = *energy;
  row[1] = k;
  row[2] = dof > 0 ? __ddiv_rn(2. * k, __dmul_rn(dof, kb)) : 0.;
  row[3] = __dmul_rn(__ddiv_rn(__dsub_rn(2. * k, trace), __dmul_rn(3., *volume)), __ddiv_rn(1., gpa));
  row[4] = *volume;
  row[5] = __dadd_rn(*energy, k);
  row[6] = __dmul_rn(kt, __ddiv_rn(1., kb));
}

struct ChainSteps {
  double d[md_chain::kMaxWeights];
};

__global__ void k_md_chain(int64_t n_systems, int m, double* xi, double* p, const double* q, const double* ke2,
                           const double* ndof, const double* kt, int steps, int n, ChainSteps h, double* scale) {
  for (int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; s < n_systems; s += int64_t(gridDim.x) * blockDim.x)
    scale[s] = md_chain::half_step(m, xi + s * m, p + s * m, q + s * m, ke2[s], ndof[s], kt[s], steps, n, h.d);
}

__global__ void k_md_cell(int64_t n_systems, int op, const double* a, const double* b, double* out) {
  const int width = op == md_cell::kDet ? 1 : 9;
  for (int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; s < n_systems; s += int64_t(gridDim.x) * blockDim.x)
    md_cell::apply(op, a + 9 * s, b ? b + 9 * s : nullptr, out + width * s);
}

// A failed launch: cuda_detail::OutOfMemory for an allocation failure (so callers can back off), else
// cuda_detail::RuntimeError; both are std::runtime_error with the same message as before.
inline void check_launch(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    cuda_detail::throw_cuda_error(e, std::string("md step kernel (") + what + "): " + cudaGetErrorString(e));
}

}  // namespace

bool cuda_md_sum(uintptr_t values, uintptr_t offsets, uintptr_t total, uintptr_t work, size_t bytes, uintptr_t stream) {
  const int64_t* off = P<const int64_t>(offsets);
  auto reduce = [&](void* scratch, size_t& size) {
    auto err = cub::DeviceSegmentedReduce::Reduce(scratch, size, P<const double>(values), P<double>(total), int64_t(1),
                                                  off, off + 1, MdSum{}, 0., reinterpret_cast<cudaStream_t>(stream));
    if (err != cudaSuccess) cuda_detail::throw_cuda_error(err, cudaGetErrorString(err));
  };
  size_t needed = 0;
  reduce(nullptr, needed);
  if (!work || bytes < needed) return false;
  reduce(P<void>(work), bytes);
  return true;
}

void cuda_md_stretch(int n, int systems, double radius, uintptr_t pos, uintptr_t anchor, uintptr_t system,
                     uintptr_t inv, uintptr_t ref, uintptr_t cell, uintptr_t result, uintptr_t stream) {
  if (n < 1 || n > 2048 || systems < 1 || systems > 8 || !pos || !anchor || !system || !result ||
      bool(inv) != bool(ref) || bool(inv) != bool(cell) || !(radius > 0.))
    throw std::invalid_argument("invalid MD stretch inputs");
  md_stretch::bound<<<systems, md_stretch::NT, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      P<const double>(pos), P<const double>(anchor), P<const int64_t>(system), P<const double>(inv),
      P<const double>(ref), P<const double>(cell), P<double>(result), n, radius, true);
  check_launch("stretch");
}

void cuda_md_chain(int64_t n_systems, int m, uintptr_t xi, uintptr_t p, uintptr_t q, uintptr_t ke2, uintptr_t ndof,
                   uintptr_t kt, int steps, int n, const double* d, uintptr_t scale, uintptr_t stream) {
  if (n_systems <= 0) return;
  if (m < 1 || n < 1 || n > md_chain::kMaxWeights) throw std::invalid_argument("invalid Nose-Hoover chain");
  ChainSteps h{};
  std::copy(d, d + n, h.d);
  const unsigned blocks = unsigned(std::min<int64_t>((n_systems + 31) / 32, 65535));
  k_md_chain<<<blocks, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n_systems, m, P<double>(xi), P<double>(p), P<const double>(q), P<const double>(ke2), P<const double>(ndof),
      P<const double>(kt), steps, n, h, P<double>(scale));
  check_launch("chain");
}

void cuda_md_cell(int64_t n_systems, int op, uintptr_t a, uintptr_t b, uintptr_t out, uintptr_t stream) {
  if (n_systems <= 0) return;
  if (op < 0 || op >= md_cell::kOps || (op == md_cell::kUnrotate && !b)) throw std::invalid_argument("invalid 3x3 matrix function");
  const unsigned blocks = unsigned(std::min<int64_t>((n_systems + 31) / 32, 65535));
  k_md_cell<<<blocks, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(n_systems, op, P<const double>(a),
                                                                       P<const double>(b), P<double>(out));
  check_launch("cell");
}

void cuda_md_begin(uintptr_t slot, uintptr_t nstep, int64_t step, uintptr_t stream) {
  k_md_begin<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(P<int64_t>(slot), P<int64_t>(nstep), step);
  check_launch("begin");
}

void cuda_md_com(int64_t n_systems, uintptr_t offsets, uintptr_t mass, uintptr_t total_mass, uintptr_t vel,
                 uintptr_t stream) {
  if (n_systems <= 0) return;
  k_md_com<<<unsigned(n_systems), kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      P<const int64_t>(offsets), P<const double>(mass), P<const double>(total_mass), P<double>(vel));
  check_launch("centre of mass");
}

void cuda_md_com_split(int64_t n_atoms, uintptr_t mass, uintptr_t total_mass, uintptr_t vel, uintptr_t sums,
                       uintptr_t stream) {
  if (n_atoms <= 0) return;
  const unsigned blocks = unsigned((n_atoms + kBlock - 1) / kBlock);
  const auto st = reinterpret_cast<cudaStream_t>(stream);
  k_md_com_sum<<<blocks, kBlock, 0, st>>>(n_atoms, P<const double>(mass), P<const double>(vel), P<double>(sums));
  k_md_com_sub<<<blocks, kBlock, 0, st>>>(n_atoms, P<const double>(total_mass), P<const double>(sums), P<double>(vel));
  check_launch("split centre of mass");
}

void cuda_md_pre(const MdPreArgs& a, uintptr_t stream) {
  if (a.n_systems <= 0) return;
  k_md_pre<false><<<unsigned(a.n_systems), kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a);
  check_launch("pre");
}

void cuda_md_pre_split(const MdPreArgs& a, int num_blocks, uintptr_t stream) {
  if (num_blocks < 1 || num_blocks > a.n_atoms || a.n_systems != 1 ||
      (a.langevin && num_blocks != (a.n_atoms + kBlock - 1) / kBlock))
    throw std::invalid_argument("split MD pre-step requires one system, with Langevin noise in blocks of 256 atoms");
  const auto st = reinterpret_cast<cudaStream_t>(stream);
  if (a.langevin) {
    k_md_noise<<<num_blocks, kBlock, 0, st>>>(a);
    k_md_drift<<<num_blocks, kBlock, 0, st>>>(a);
  } else {
    k_md_pre<true><<<num_blocks, kBlock, 0, st>>>(a);
  }
  check_launch("pre split");
}

void cuda_md_post(int64_t n_atoms, double half, uintptr_t vel, uintptr_t forces, uintptr_t inv_mass,
                  uintptr_t nstep, uintptr_t stream) {
  const int64_t n3 = 3 * n_atoms;
  const int block = 128;
  const int64_t grid = (std::max<int64_t>(n3, 1) + block - 1) / block;
  k_md_post<<<unsigned(grid), block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n3, half, P<double>(vel), P<const double>(forces), P<const double>(inv_mass), P<int64_t>(nstep));
  check_launch("post");
}

void cuda_md_flags(int n, uintptr_t energy, uintptr_t force, uintptr_t vel, double dt, double limit,
                   uintptr_t flags, uintptr_t stream) {
  k_md_flags<<<1, kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n, P<const double>(energy), P<const double>(force), P<const double>(vel), dt, limit, P<bool>(flags));
  check_launch("flags");
}

void cuda_md_status(int n, uintptr_t vel, int count, uintptr_t checks, uintptr_t result, uintptr_t stream) {
  k_md_status<<<1, kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n, P<const double>(vel), count, P<const double>(checks), P<double>(result));
  check_launch("status");
}

void cuda_md_twice_ke(int n, uintptr_t vel, uintptr_t mass, uintptr_t terms, uintptr_t stream) {
  k_md_twice_ke<<<(n + kBlock - 1) / kBlock, kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n, P<const double>(vel), P<const double>(mass), P<double>(terms));
  check_launch("kinetic");
}

void cuda_cv_rotation(int64_t batches, uintptr_t cov, uintptr_t output, uintptr_t stream) {
  if (!batches) return;
  const int blocks = int(std::min<int64_t>((batches+31)/32, 65535));
  k_cv_rotation<<<blocks, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(batches, P<const double>(cov), P<double>(output));
  check_launch("CV optimal rotation");
}

void cuda_cv_images(int64_t batches, int64_t pairs, uintptr_t d, uintptr_t cells, uintptr_t ranks,
                    uintptr_t output, uintptr_t stream) {
  const int64_t size = batches*pairs;
  if (!size) return;
  const int blocks = int(std::min<int64_t>((size+127)/128, 65535));
  k_cv_images<<<blocks, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(size, pairs, P<const double>(d),
      P<const double>(cells), P<const int32_t>(ranks), P<double>(output));
  check_launch("CV minimum image");
}

void cuda_md_log(uintptr_t twice_ke, uintptr_t energy, uintptr_t virial, uintptr_t volume, double dof,
                 double kb, double gpa, double kt, uintptr_t row, uintptr_t stream) {
  k_md_log<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      P<const double>(twice_ke), P<const double>(energy), P<const double>(virial), P<const double>(volume),
      dof, kb, gpa, kt, P<double>(row));
  check_launch("log");
}

}  // namespace turbomace
