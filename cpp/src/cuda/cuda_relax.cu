// The fused L-BFGS step of a relaxation batch (see turbomace/cuda_relax.hpp).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "turbomace/cuda_relax.hpp"
#include "cuda_buffer.hpp"

namespace turbomace {
namespace {

constexpr int kBlock = 256, kWarps = kBlock / 32;
constexpr int kM = int(kRelaxMaxPairs);
constexpr int kG = 4;  // history slots a thread loads at once

template <class T>
__device__ __forceinline__ T* P(uintptr_t p) {
  return reinterpret_cast<T*>(p);
}

// amax with NaN propagation (torch.amax)
__device__ __forceinline__ double max_nan(double a, double b) {
  if (a != a) return a;
  if (b != b) return b;
  return a > b ? a : b;
}

// The largest value of the block, on every thread. red: kWarps shared values.
__device__ double block_max(double v, double* red) {
  for (int o = 16; o > 0; o >>= 1) v = max_nan(v, __shfl_xor_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x == 0)
    for (int w = 1; w < kWarps; ++w) red[0] = max_nan(red[0], red[w]);
  __syncthreads();
  v = red[0];
  __syncthreads();
  return v;
}

__device__ __forceinline__ double norm3(const double* v) { return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

// minus the force, with zero for a component that is not finite
__device__ __forceinline__ double gradient(double f) { return isfinite(f) ? -f : 0.0; }

// One block per system. The sequence is that of relax/driver.py _advance_once with the compact L-BFGS step of
// relax/optimizers.py _lbfgs_compact, then the skin bound and the count of live atoms the driver reads before the next
// step. A thread owns every kBlock-th row. The threads of a warp and the warps add up in a fixed order, so a system's
// result has the same bits in every run and in every batch.
__global__ void __launch_bounds__(kBlock) k_relax_lbfgs(RelaxLbfgsArgs a) {
  __shared__ double red[kWarps], part[4 * kG][kWarps];
  __shared__ double dot[4][kM], ri[kM * kM], ym[kM * kM];
  __shared__ double keep[kM], used[kM], sy[kM], u[kM], v[kM], ca[kM], cb[kM];
  __shared__ double d_new, y2_new, d_inv, gam;
  __shared__ int go, ok, is_last;
  const int64_t s = blockIdx.x, S = a.n_systems;
  const int64_t r0 = P<const int64_t>(a.offsets)[s], r1 = P<const int64_t>(a.offsets)[s + 1];
  const int tid = threadIdx.x, m = int(a.pairs);
  const size_t N3 = 3 * size_t(a.n_atoms);
  double *x = P<double>(a.x), *px = P<double>(a.prev_x), *pg = P<double>(a.prev_g);
  double *hs = P<double>(a.s), *hy = P<double>(a.y);
  const double* F = P<const double>(a.forces);
  const int h = int(P<const int64_t>(a.head)[s]);  // the oldest pair, replaced by this step's
  const bool was_live = !P<const bool>(a.done)[s];

  // the largest force and this step's pair
  double mx = 0.0;
  if (was_live)
    for (int64_t i = r0 + tid; i < r1; i += kBlock) {
      double f[3], x0[3], x1[3], g1[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        f[k] = F[3 * i + k];
        x0[k] = x[3 * i + k];
        x1[k] = px[3 * i + k];
        g1[k] = pg[3 * i + k];
      }
      mx = max_nan(mx, norm3(f));
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        P<double>(a.last_forces)[3 * i + k] = f[k];
        hs[h * N3 + 3 * i + k] = x0[k] - x1[k];
        hy[h * N3 + 3 * i + k] = gradient(f[k]) - g1[k];
      }
    }
  const double fa = block_max(mx, red);
  if (tid == 0) {
    go = 0;
    if (was_live) {
      const double e = P<const double>(a.energy)[s];
      const bool conv = fa < a.fmax, bad = !isfinite(e) || !isfinite(fa);
      P<double>(a.last_energy)[s] = e;
      if (conv || bad || P<const int64_t>(a.steps)[s] >= a.max_steps) {
        if (conv && !bad) P<bool>(a.converged)[s] = true;
        if (bad) P<bool>(a.failed)[s] = true;
        P<bool>(a.done)[s] = true;
      } else {
        P<int64_t>(a.steps)[s] += 1;
        go = 1;
      }
    }
  }
  __syncthreads();
  const bool live = go;

  mx = 0.0;
  if (live) {
    // s.y, y.y, s.g and y.g of every stored pair with the new pair's y and the gradient g
    for (int j0 = 0; j0 < m; j0 += kG) {
      const int nj = m - j0 < kG ? m - j0 : kG;
      double t[4 * kG] = {};
      for (int64_t i = r0 + tid; i < r1; i += kBlock) {
        double yn[3], g[3], si[kG][3], yi[kG][3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          yn[k] = hy[h * N3 + 3 * i + k];
          g[k] = F[3 * i + k];
#pragma unroll
          for (int q = 0; q < kG; ++q)
            if (q < nj) {
              si[q][k] = hs[(j0 + q) * N3 + 3 * i + k];
              yi[q][k] = hy[(j0 + q) * N3 + 3 * i + k];
            }
        }
#pragma unroll
        for (int q = 0; q < kG; ++q)
          if (q < nj)
#pragma unroll
            for (int k = 0; k < 3; ++k) {
              const double gk = gradient(g[k]);
              t[4 * q] += si[q][k] * yn[k];
              t[4 * q + 1] += yi[q][k] * yn[k];
              t[4 * q + 2] += si[q][k] * gk;
              t[4 * q + 3] += yi[q][k] * gk;
            }
      }
#pragma unroll
      for (int c = 0; c < 4 * kG; ++c) {
        for (int o = 16; o > 0; o >>= 1) t[c] += __shfl_xor_sync(0xffffffffu, t[c], o);
        if ((tid & 31) == 0) part[c][tid >> 5] = t[c];
      }
      __syncthreads();
      if (tid < 4 * nj) {
        double sum = part[tid][0];
        for (int w = 1; w < kWarps; ++w) sum += part[tid][w];
        dot[tid & 3][j0 + (tid >> 2)] = sum;
      }
      __syncthreads();
    }
    // The small matrices of the compact form in ring order (a thread per slot): R^-1 and Y^T Y lose the row and column of
    // the oldest pair and gain the new one's.
    if (tid == 0) {
      d_new = dot[0][h];
      y2_new = dot[1][h];
      ok = P<const bool>(a.has_prev)[s] && d_new > a.curvature_eps;
      d_inv = ok ? 1.0 / d_new : 0.0;
    }
    if (tid < m) keep[tid] = tid != h && P<const bool>(a.valid)[tid * S + s] ? 1.0 : 0.0;
    __syncthreads();
    for (int e = tid; e < m * m; e += kBlock) {
      const int p = e / m, q = e % m;
      const bool k = keep[p] != 0.0 && keep[q] != 0.0;
      ri[e] = k ? P<const double>(a.rinv)[(p * S + s) * m + q] : 0.0;
      ym[e] = k ? P<const double>(a.yy)[(p * S + s) * m + q] : 0.0;
    }
    __syncthreads();
    if (tid < m) {
      double c = 0.0;
      for (int q = 0; q < m; ++q) c += ri[tid * m + q] * (dot[0][q] * keep[q]);
      u[tid] = (tid == h ? d_inv : 0.0) - c * d_inv;
      v[tid] = !ok ? 0.0 : tid == h ? 0.5 * y2_new : dot[1][tid] * keep[tid];
      used[tid] = tid == h ? double(ok) : keep[tid];
      sy[tid] = tid != h ? P<const double>(a.sy)[tid * S + s] : ok ? d_new : 0.0;
    }
    __syncthreads();
    if (tid < m) {
      ri[tid * m + h] += u[tid];
      if (tid != h) ym[tid * m + h] += v[tid];
      ym[h * m + tid] += tid == h ? 2.0 * v[tid] : v[tid];
    }
    if (tid == 0) {  // the newest valid pair's scale
      const double g_new = ok ? d_new / fmax(y2_new, 1e-300) : 0.0;
      gam = a.h0;
      for (int k = 0; k < m; ++k) {
        const int j = (h - k + m) % m;
        if (used[j] != 0.0) {
          gam = j == h ? g_new : P<const double>(a.gamma)[j * S + s];
          break;
        }
      }
      P<double>(a.gamma)[h * S + s] = g_new;
      P<double>(a.sy)[h * S + s] = sy[h];
      P<int64_t>(a.head)[s] = (h + 1) % m;
      P<bool>(a.has_prev)[s] = true;
    }
    if (tid < m) P<bool>(a.valid)[tid * S + s] = used[tid] != 0.0;
    __syncthreads();
    for (int e = tid; e < m * m; e += kBlock) {
      P<double>(a.rinv)[(e / m * S + s) * m + e % m] = ri[e];
      P<double>(a.yy)[(e / m * S + s) * m + e % m] = ym[e];
    }
    // a = R^-1 S^T g,  b = R^-T (D a + gamma (Y^T Y a - Y^T g)); the step is -(gamma g - gamma Y a + S b)
    if (tid < m) {
      double c = 0.0;
      for (int q = 0; q < m; ++q) c += ri[tid * m + q] * (dot[2][q] * used[q]);
      u[tid] = c;
    }
    __syncthreads();
    if (tid < m) {
      double c = 0.0;
      for (int q = 0; q < m; ++q) c += ym[tid * m + q] * u[q];
      v[tid] = sy[tid] * u[tid] + gam * (c - dot[3][tid] * used[tid]);
      ca[tid] = -gam * u[tid];
    }
    __syncthreads();
    if (tid < m) {
      double c = 0.0;
      for (int q = 0; q < m; ++q) c += ri[q * m + tid] * v[q];
      cb[tid] = c;
    }
    __syncthreads();

    double* work = P<double>(a.work);
    for (int64_t i = r0 + tid; i < r1; i += kBlock) {
      double r[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) r[k] = gam * gradient(F[3 * i + k]);
      for (int j0 = 0; j0 < m; j0 += kG) {
        const int nj = m - j0 < kG ? m - j0 : kG;
        double si[kG][3], yi[kG][3];
#pragma unroll
        for (int q = 0; q < kG; ++q)
          if (q < nj)
#pragma unroll
            for (int k = 0; k < 3; ++k) {
              si[q][k] = hs[(j0 + q) * N3 + 3 * i + k];
              yi[q][k] = hy[(j0 + q) * N3 + 3 * i + k];
            }
#pragma unroll
        for (int q = 0; q < kG; ++q)
          if (q < nj)
#pragma unroll
            for (int k = 0; k < 3; ++k) r[k] += yi[q][k] * ca[j0 + q] + si[q][k] * cb[j0 + q];
      }
      mx = max_nan(mx, norm3(r));
#pragma unroll
      for (int k = 0; k < 3; ++k) work[3 * i + k] = -r[k];
    }
    const double scale = fmin(a.maxstep / fmax(block_max(mx, red), 1e-300), 1.0);
    for (int64_t i = r0 + tid; i < r1; i += kBlock)
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const double x0 = x[3 * i + k];
        px[3 * i + k] = x0;
        pg[3 * i + k] = gradient(F[3 * i + k]);
        x[3 * i + k] = x0 + work[3 * i + k] * scale;
      }
  }

  mx = 0.0;
  for (int64_t i = r0 + tid; i < r1; i += kBlock) {
    double d[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) d[k] = x[3 * i + k] - P<const double>(a.anchor)[3 * i + k];
    mx = max_nan(mx, norm3(d));
  }
  mx = block_max(mx, red);
  if (tid == 0) {
    P<double>(a.scratch)[2 * s] = mx;
    P<double>(a.scratch)[2 * s + 1] = live ? double(r1 - r0) : 0.0;
    __threadfence();
    is_last = atomicAdd(P<unsigned>(a.ticket), 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!is_last) return;
  // the last block to finish reduces the systems' values
  __threadfence();
  const volatile double* all = P<const volatile double>(a.scratch);
  double b = 0.0, n = 0.0;
  for (int64_t j = tid; j < S; j += kBlock) {
    b = max_nan(b, all[2 * j]);
    n += all[2 * j + 1];
  }
  b = block_max(b, red);
  for (int o = 16; o > 0; o >>= 1) n += __shfl_xor_sync(0xffffffffu, n, o);  // (whole numbers: exact)
  if ((tid & 31) == 0) red[tid >> 5] = n;
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < kWarps; ++w) n += red[w];
    P<double>(a.status)[0] = 2.0 * b;
    P<double>(a.status)[1] = n;
    *P<unsigned>(a.ticket) = 0u;
  }
}

}  // namespace

void cuda_relax_lbfgs(const RelaxLbfgsArgs& a, uintptr_t stream) {
  if (a.n_systems <= 0) return;
  if (a.pairs < 1 || a.pairs > kRelaxMaxPairs) throw std::invalid_argument("relax_lbfgs: 1 to 32 stored pairs");
  k_relax_lbfgs<<<unsigned(a.n_systems), kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    cuda_detail::throw_cuda_error(e, std::string("relaxation step kernel: ") + cudaGetErrorString(e));
}

}  // namespace turbomace
