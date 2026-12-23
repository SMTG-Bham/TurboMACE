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

// The centre-of-mass velocity q of a system (a block of kBlock threads; part and q in shared memory) from each thread's
// sum of m v over every kBlock-th row. The threads of a warp and the warps are added in a fixed order: the same bits
// every run.
__device__ void com_velocity(double* sum, double total, double (*part)[kBlock / 32], double* q) {
  const int tid = threadIdx.x;
  for (int k = 0; k < 3; ++k) {
    for (int o = 16; o > 0; o >>= 1) sum[k] = __dadd_rn(sum[k], __shfl_xor_sync(0xffffffffu, sum[k], o));
    if ((tid & 31) == 0) part[k][tid >> 5] = sum[k];
  }
  __syncthreads();
  if (tid < 3) {
    double s = part[tid][0];
    for (int w = 1; w < kBlock / 32; ++w) s = __dadd_rn(s, part[tid][w]);
    q[tid] = __ddiv_rn(s, total);
  }
  __syncthreads();
}

// Remove each system's centre-of-mass velocity (one block per system), with the sums of k_md_pre.
__global__ void __launch_bounds__(kBlock) k_md_com(const int64_t* off, const double* mass, const double* total,
                                                   double* vel) {
  __shared__ double part[3][kBlock / 32], q[3];
  const int64_t s = blockIdx.x, r0 = off[s], r1 = off[s + 1];
  double sum[3] = {0.0, 0.0, 0.0};
  for (int64_t i = r0 + threadIdx.x; i < r1; i += kBlock)
    for (int k = 0; k < 3; ++k) sum[k] = __dadd_rn(sum[k], __dmul_rn(mass[i], vel[3 * i + k]));
  com_velocity(sum, total[s], part, q);
  for (int64_t i = r0 + threadIdx.x; i < r1; i += kBlock)
    for (int k = 0; k < 3; ++k) vel[3 * i + k] = __dsub_rn(vel[3 * i + k], q[k]);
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
  __shared__ double q[3];
  __shared__ double part[3][kBlock / 32];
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
  double sum[3] = {0.0, 0.0, 0.0};
  for (int64_t i0 = r0 + tid; i0 < r1; i0 += kRows * kBlock) {
    double x[kRows][3], v[kRows][3], f[kRows][3], z[kRows][3], im[kRows], sg[kRows], m[kRows];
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
        if (fix_com) sum[k] = __dadd_rn(sum[k], __dmul_rn(m[u], w));
      }
    }
  }
  if (fix_com) com_velocity(sum, P<const double>(a.total_mass)[s], part, q);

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
      mx = max_nan(mx, sqrt(__fma_rn(d[2], d[2], __fma_rn(d[1], d[1], __dmul_rn(d[0], d[0])))));
    }
  }
  for (int o = 16; o > 0; o >>= 1) mx = max_nan(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const int any_bad = __syncthreads_or(bad);
  if ((tid & 31) == 0) red_b[tid >> 5] = mx;
  __syncthreads();
  if (tid == 0) {
    double m = red_b[0];
    for (int w = 1; w < kBlock / 32; ++w) m = max_nan(m, red_b[w]);
    double* bounds = P<double>(a.scratch);
    bounds[2 * s] = m;
    bounds[2 * s + 1] = any_bad ? 1.0 : 0.0;
    __threadfence();
    const unsigned t = atomicAdd(P<unsigned>(a.ticket), 1u);
    is_last = (t == gridDim.x - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  // the last block to finish reduces the per-system partials
  if (tid == 0) {
    __threadfence();
    const volatile double* bounds = P<const volatile double>(a.scratch);
    double m = 0.0, b = 0.0;
    for (int64_t j = 0; j < gridDim.x; ++j) {
      m = max_nan(m, bounds[2 * j]);
      b = fmax(b, bounds[2 * j + 1]);
    }
    const double bound = __dadd_rn(__dmul_rn(2.0, m), *P<const double>(a.extra));
    double* chk = P<double>(a.chk) + 2 * slot;
    chk[0] = bound;
    chk[1] = b > 0.0 ? __longlong_as_double(0x7ff8000000000000LL) : 0.0;
    *P<int64_t>(a.slot) = slot + 1;
    *P<unsigned>(a.ticket) = 0u;
  }
}

__global__ void k_md_post(int64_t n3, double half, double* __restrict__ vel, const double* __restrict__ F,
                          const double* __restrict__ invm, int64_t* __restrict__ nstep) {
  const int64_t e = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (e < n3) vel[e] = __dadd_rn(vel[e], __dmul_rn(__dmul_rn(F[e], invm[e / 3]), half));
  if (e == 0) *nstep += 1;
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

void cuda_md_pre(const MdPreArgs& a, uintptr_t stream) {
  if (a.n_systems <= 0) return;
  k_md_pre<false><<<unsigned(a.n_systems), kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a);
  check_launch("pre");
}

void cuda_md_pre_split(const MdPreArgs& a, int blocks, uintptr_t stream) {
  if (blocks < 1 || blocks > a.n_atoms || a.n_systems != 1 || a.langevin)
    throw std::invalid_argument("split MD pre-step requires one plain Verlet system");
  k_md_pre<true><<<blocks, kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a);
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
