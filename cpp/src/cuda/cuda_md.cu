// Fused integrator halves of an MD step (see turbomace/cuda_md.hpp).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "turbomace/cuda_md.hpp"
#include "cuda_buffer.hpp"

namespace turbomace {
namespace {

constexpr int kBlock = 256;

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

// One block per system. The sequence is that of MDStepper.before_forces plus the step graph's snapshot and skin
// bound (md/_stepgraph.py _pre), each torch kernel's rounding kept:
//   Save the state, then round the products and sums in the kick and drifts separately, as in the Python stepper.
//   Langevin scales the velocity before adding noise. If requested, remove the mass-weighted mean velocity
//   in row order before the final drift. The skin bound is twice the maximum displacement plus extra.
__global__ void __launch_bounds__(kBlock) k_md_pre(MdPreArgs a) {
  const int64_t s = blockIdx.x;
  const int64_t* off = P<const int64_t>(a.offsets);
  const int64_t r0 = off[s], r1 = off[s + 1];
  const int tid = threadIdx.x;
  double* pos = P<double>(a.pos);
  double* vel = P<double>(a.vel);
  const double* F = P<const double>(a.forces);
  const double* invm = P<const double>(a.inv_mass);
  __shared__ double q[3];
  __shared__ double red_b[kBlock / 32];
  __shared__ int is_last;

  const int64_t slot = *P<const int64_t>(a.slot);
  double* ring = P<double>(a.ring) + slot * a.blob_numel;
  const int64_t N3 = 3 * a.n_atoms;
  const int64_t e0 = 3 * r0, e1 = 3 * r1;
  int bad = 0;
  // snapshot of the state before the step (blob layout: pos, vel, forces, energy, virial)
  for (int64_t e = e0 + tid; e < e1; e += kBlock) {
    ring[e] = pos[e];
    ring[N3 + e] = vel[e];
    const double f = F[e];
    ring[2 * N3 + e] = f;
    bad |= !isfinite(f);
  }
  if (tid == 0) {
    const double en = P<const double>(a.energy)[s];
    ring[3 * N3 + s] = en;
    bad |= !isfinite(en);
  }
  if (a.has_w && tid < 9) ring[3 * N3 + a.n_systems + 9 * s + tid] = P<const double>(a.virial)[9 * s + tid];
  __syncthreads();  // the update below maps threads to elements differently from the copy above

  // half kick, first drift, noise
  const double half = a.half;
  for (int64_t i = r0 + tid; i < r1; i += kBlock) {
    const double im = invm[i];
    for (int k = 0; k < 3; ++k) {
      const int64_t e = 3 * i + k;
      double v = __dadd_rn(vel[e], __dmul_rn(__dmul_rn(F[e], im), half));
      if (a.langevin) {
        pos[e] = __dadd_rn(pos[e], __dmul_rn(v, half));
        v = __dmul_rn(v, a.c1);
        v = __dadd_rn(v, __dmul_rn(P<const double>(a.noise)[e], P<const double>(a.sigma)[i]));
      } else {
        pos[e] = __dadd_rn(pos[e], __dmul_rn(v, a.dt));
      }
      vel[e] = v;
    }
  }
  __syncthreads();
  if (a.langevin) {
    if (a.fix_com) {
      if (tid < 3) {
        const double* m = P<const double>(a.mass);
        double acc = 0.0;
        for (int64_t i = r0; i < r1; ++i) acc = __dadd_rn(acc, __dmul_rn(m[i], vel[3 * i + tid]));
        q[tid] = __ddiv_rn(acc, P<const double>(a.total_mass)[s]);
      }
      __syncthreads();
    }
    for (int64_t i = r0 + tid; i < r1; i += kBlock) {
      for (int k = 0; k < 3; ++k) {
        const int64_t e = 3 * i + k;
        double v = vel[e];
        if (a.fix_com) {
          v = __dsub_rn(v, q[k]);
          vel[e] = v;
        }
        pos[e] = __dadd_rn(pos[e], __dmul_rn(v, half));
      }
    }
    __syncthreads();
  }
  // skin bound of this system's atoms
  const double* anc = P<const double>(a.anchor);
  double mx = 0.0;
  for (int64_t i = r0 + tid; i < r1; i += kBlock) {
    const double d0 = __dsub_rn(pos[3 * i], anc[3 * i]);
    const double d1 = __dsub_rn(pos[3 * i + 1], anc[3 * i + 1]);
    const double d2 = __dsub_rn(pos[3 * i + 2], anc[3 * i + 2]);
    const double nrm = sqrt(__fma_rn(d2, d2, __fma_rn(d1, d1, __dmul_rn(d0, d0))));
    mx = max_nan(mx, nrm);
  }
  for (int o = 16; o > 0; o >>= 1) mx = max_nan(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const int any_bad = __syncthreads_or(bad);
  if ((tid & 31) == 0) red_b[tid >> 5] = mx;
  __syncthreads();
  if (tid == 0) {
    double m = red_b[0];
    for (int w = 1; w < kBlock / 32; ++w) m = max_nan(m, red_b[w]);
    double* part = P<double>(a.scratch);
    part[2 * s] = m;
    part[2 * s + 1] = any_bad ? 1.0 : 0.0;
    __threadfence();
    const unsigned t = atomicAdd(P<unsigned>(a.ticket), 1u);
    is_last = (t == unsigned(a.n_systems) - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  // the last block to finish reduces the per-system partials
  if (tid == 0) {
    __threadfence();
    const volatile double* part = P<const volatile double>(a.scratch);
    double m = 0.0, b = 0.0;
    for (int64_t j = 0; j < a.n_systems; ++j) {
      m = max_nan(m, part[2 * j]);
      b = fmax(b, part[2 * j + 1]);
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

// A failed launch: cuda_detail::OutOfMemory for an allocation failure (so callers can back off), else
// cuda_detail::RuntimeError; both are std::runtime_error with the same message as before.
inline void check_launch(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    cuda_detail::throw_cuda_error(e, std::string("md step kernel (") + what + "): " + cudaGetErrorString(e));
}

}  // namespace

void cuda_md_pre(const MdPreArgs& a, uintptr_t stream) {
  if (a.n_systems <= 0) return;
  k_md_pre<<<unsigned(a.n_systems), kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a);
  check_launch("pre");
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

}  // namespace turbomace
