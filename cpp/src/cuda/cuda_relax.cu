// The fused optimiser step of a relaxation batch (see turbomace/cuda_relax.hpp).
#include <cuda_runtime.h>

#include <cfloat>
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

// The 3x3 matrices of a variable cell, shared by the threads of its block
struct Cell {
  double f[9];            // the deformation gradient F: of this evaluation, then after the step
  double h[9];            // the cell after the step
  double a[18], term[2][18], out[18];  // block_expm
  double dx[9], norm;
  int stopped;            // the volume left its range: the system keeps its geometry
};

__device__ __forceinline__ double cofactor(const double* m, int i, int j) {
  const int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
  return m[3 * i1 + j1] * m[3 * i2 + j2] - m[3 * i1 + j2] * m[3 * i2 + j1];
}
__device__ __forceinline__ double det33(const double* m) {
  return m[0] * cofactor(m, 0, 0) + m[1] * cofactor(m, 0, 1) + m[2] * cofactor(m, 0, 2);
}

// relax/cell.py expm by fixed scaling and squaring, of [[D, U], [0, D]] with D in q.a[0..9) and U in q.a[9..18), or
// (parts = 1) of D alone. The threads below 9 parts compute one element each. Every thread of the block calls it after a
// barrier, and finds the result's D and U in q.out when it returns.
__device__ void block_expm(Cell& q, int parts, int tid) {
  constexpr int kSquarings = 8, kDegree = 12;
  const int i = tid % 9 / 3, j = tid % 3;
  const bool own = tid < 9 * parts, upper = tid >= 9;
  const auto element = [&](const double* l, const double* r) {
    double v = 0.0;
#pragma unroll
    for (int k = 0; k < 3; ++k) v += l[3 * i + k] * r[(upper ? 9 : 0) + 3 * k + j];
    if (upper)
#pragma unroll
      for (int k = 0; k < 3; ++k) v += l[9 + 3 * i + k] * r[3 * k + j];
    return v;
  };
  double r = !upper && i == j ? 1.0 : 0.0;
  if (own) {
    q.a[tid] /= double(1 << kSquarings);
    q.term[0][tid] = r;
  }
  __syncthreads();
  int b = 0;  // the buffer the others read. The next value goes into the other one, so one barrier a round is enough
  for (int k = 1; k <= kDegree; ++k) {
    if (own) {
      const double v = element(q.term[b], q.a) / double(k);
      q.term[b ^ 1][tid] = v;
      r += v;
    }
    b ^= 1;
    __syncthreads();
  }
  for (int k = 0; k < kSquarings; ++k) {
    b ^= 1;
    if (own) q.term[b][tid] = r;
    __syncthreads();
    if (own) r = element(q.term[b], q.term[b]);
  }
  if (own) q.out[tid] = r;
  __syncthreads();
}

// ExpCell.project: the part of a strain gradient or step the constraints allow
__device__ void project(const RelaxCellArgs& c, double* g) {
  if (c.mask)
    for (int e = 0; e < 9; ++e) g[e] *= P<const double>(c.mask)[e];
  if (!c.hydrostatic && !c.constant_volume) return;
  const double tr = (g[0] + g[4] + g[8]) / 3.0;
  for (int e = 0; e < 9; ++e) {
    const double mean = e % 4 == 0 ? tr : 0.0;
    g[e] = c.hydrostatic ? mean : g[e] - mean;
  }
}

// The stress of system s and the forces -dH/dL / c of its cell rows (relax/cell.py cell_gradient), with F in q.f
__device__ void cell_forces(const RelaxCellArgs& c, int64_t s, double* rows, Cell& q, int tid) {
  const double scale = P<const double>(c.scale)[s];
  if (tid == 0) {
    const double *w = P<const double>(c.virial) + 9 * s, *x = P<const double>(c.x_cell) + 9 * s;
    const double vol = fabs(det33(P<const double>(c.cell) + 9 * s));
    double d_f[9];  // dH/dF = (W + p V) F^-T
    for (int e = 0; e < 9; ++e) q.f[e] = P<const double>(c.f_def)[9 * s + e];
    const double det = det33(q.f);
    double top = 0.0;
    for (int i = 0; i < 3; ++i) {
      double sum = 0.0;
      for (int j = 0; j < 3; ++j) {
        double v = 0.0;
        for (int k = 0; k < 3; ++k)
          v += (w[3 * i + k] + (i == k ? c.pressure * vol : 0.0)) * (cofactor(q.f, k, j) / det);
        d_f[3 * i + j] = v;
        sum += fabs(v);
        P<double>(c.stress)[9 * s + 3 * i + j] = P<const double>(c.stress_virial)[9 * s + 3 * i + j] / vol;
      }
      top = max_nan(top, sum);
    }
    q.norm = top < 1.0 ? 1.0 : top > DBL_MAX ? DBL_MAX : top;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        q.a[3 * i + j] = x[3 * j + i] / scale;
        q.a[9 + 3 * i + j] = d_f[3 * i + j] / q.norm;
      }
  }
  __syncthreads();
  block_expm(q, 2, tid);
  if (tid == 0) {
    double g[9];
    for (int e = 0; e < 9; ++e) g[e] = -(q.out[9 + e] * q.norm) / scale;
    project(c, g);
    for (int e = 0; e < 9; ++e) rows[e] = g[e];
  }
  __syncthreads();
}

// ExpCell.advance: c L plus the step q.dx, or as before with q.stopped set when the volume would leave its range
__device__ void advance_cell(const RelaxCellArgs& c, int64_t s, Cell& q) {
  double *x = P<double>(c.x_cell) + 9 * s, y[9];
  const double scale = P<const double>(c.scale)[s], lim = c.max_log_strain * scale;
  project(c, q.dx);
  for (int e = 0; e < 9; ++e) {
    const double v = x[e] + q.dx[e], low = v > lim ? lim : v;
    y[e] = low < -lim ? -lim : low;
  }
  project(c, y);
  const double ratio = exp(y[0] / scale + y[4] / scale + y[8] / scale);  // det exp(L) = exp(tr L)
  q.stopped = !(ratio >= c.volume_low && ratio <= c.volume_high);
  if (q.stopped) return;
  for (int e = 0; e < 9; ++e) {
    x[e] = y[e];
    q.a[e] = y[e] / scale;
  }
}

// The bookkeeping of relax/driver.py _advance_once for system s with the largest force fa (thread 0 of its block). Returns
// whether the system takes a step.
__device__ __forceinline__ bool bookkeep(const RelaxStepArgs& a, int64_t s, double fa) {
  const double e = P<const double>(a.energy)[s];
  const bool conv = fa < a.fmax, bad = !isfinite(e) || !isfinite(fa);
  P<double>(a.last_energy)[s] = e;
  if (conv || bad || P<const int64_t>(a.steps)[s] >= a.max_steps) {
    if (conv && !bad) P<bool>(a.converged)[s] = true;
    if (bad) P<bool>(a.failed)[s] = true;
    P<bool>(a.done)[s] = true;
    return false;
  }
  P<int64_t>(a.steps)[s] += 1;
  return true;
}

// Moves the atoms [r0, r1) of system s and its cell, whose rows start at c0, and writes the geometry of a variable cell.
// step(i, k, x) is component k of row i's displacement from x. It is called once for each.
template <bool kCell, class Step>
__device__ __forceinline__ void take_step(const RelaxStepArgs& a, int64_t s, int64_t r0, int64_t r1, int64_t c0, Cell& box,
                                          Step step) {
  const int tid = threadIdx.x;
  double* x = P<double>(a.x);
  if (kCell) {
    if (tid < 9) box.dx[tid] = step(c0 + tid / 3, tid % 3, P<const double>(a.cell.x_cell)[9 * s + tid]);
    __syncthreads();
    if (tid == 0) {
      advance_cell(a.cell, s, box);
      if (box.stopped) P<bool>(a.failed)[s] = P<bool>(a.done)[s] = true;
    }
    __syncthreads();
  }
  const bool moves = !kCell || !box.stopped;
  for (int64_t i = r0 + tid; i < r1; i += kBlock)
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const double x0 = x[3 * i + k], dx = step(i, k, x0);
      if (moves) x[3 * i + k] = x0 + dx;
    }
  if (kCell && moves) {  // ExpCell.geometry: F = exp(L), the cell C0 F^T and the positions F x
    block_expm(box, 1, tid);
    if (tid < 9) {
      const double* h0 = P<const double>(a.cell.ref_cell) + 9 * s + 3 * (tid / 3);
      const double* f = box.out + 3 * (tid % 3);
      P<double>(a.cell.f_def)[9 * s + tid] = box.out[tid];
      P<double>(a.cell.cell)[9 * s + tid] = h0[0] * f[0] + h0[1] * f[1] + h0[2] * f[2];
    }
    for (int64_t i = r0 + tid; i < r1; i += kBlock)
#pragma unroll
      for (int k = 0; k < 3; ++k)
        P<double>(a.cell.pos)[3 * i + k] =
            box.out[3 * k] * x[3 * i] + box.out[3 * k + 1] * x[3 * i + 1] + box.out[3 * k + 2] * x[3 * i + 2];
  }
  __syncthreads();
}

// The skin bound (neighbors.skin_bound: the largest displacement from the list's positions, moved along with a variable
// cell) and the number of live atoms, which the driver reads before the next step. The last block to get here reduces the
// systems' values.
template <bool kCell>
__device__ __forceinline__ void end_step(const RelaxStepArgs& a, int64_t s, int64_t r0, int64_t r1, bool live,
                                         Cell& box, double* red, int& is_last) {
  const int tid = threadIdx.x;
  const int64_t S = a.n_systems;
  const double* x = P<const double>(a.x);
  double strain = 0.0, mx = 0.0;
  if (kCell && !a.cell.frac) {
    mx = INFINITY;
  } else if (kCell) {
    if (tid < 9) box.h[tid] = P<const double>(a.cell.cell)[9 * s + tid];
    __syncthreads();
    if (tid < 9) {
      const double* inv = P<const double>(a.cell.list_cinv) + 9 * s + 3 * (tid / 3);
      const double* old = P<const double>(a.cell.list_cell) + 9 * s + tid % 3;
#pragma unroll
      for (int k = 0; k < 3; ++k) strain += inv[k] * (box.h[3 * k + tid % 3] - old[3 * k]);
      box.dx[tid] = strain * strain;
    }
    __syncthreads();
    strain = 0.0;
    if (tid == 0) {
      for (int e = 0; e < 9; ++e) strain += box.dx[e];
      strain = sqrt(strain);
    }
  }
  if (!kCell || a.cell.frac)
    for (int64_t i = r0 + tid; i < r1; i += kBlock) {
      double d[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        if (kCell) {
          const double* f = P<const double>(a.cell.frac) + 3 * i;
          d[k] = P<const double>(a.cell.pos)[3 * i + k] - (f[0] * box.h[k] + f[1] * box.h[3 + k] + f[2] * box.h[6 + k]);
        } else {
          d[k] = x[3 * i + k] - P<const double>(a.anchor)[3 * i + k];
        }
      }
      mx = max_nan(mx, norm3(d));
    }
  mx = block_max(mx, red);
  if (tid == 0) {
    P<double>(a.scratch)[3 * s] = mx;
    P<double>(a.scratch)[3 * s + 1] = live && !(kCell && box.stopped) ? double(r1 - r0) : 0.0;
    P<double>(a.scratch)[3 * s + 2] = strain;
    __threadfence();
    is_last = atomicAdd(P<unsigned>(a.ticket), 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  const volatile double* all = P<const volatile double>(a.scratch);
  double b = 0.0, atoms = 0.0;
  strain = 0.0;
  for (int64_t j = tid; j < S; j += kBlock) {
    b = max_nan(b, all[3 * j]);
    atoms += all[3 * j + 1];
    strain = max_nan(strain, all[3 * j + 2]);
  }
  b = block_max(b, red);
  if (kCell) strain = block_max(strain, red);
  for (int o = 16; o > 0; o >>= 1) atoms += __shfl_xor_sync(0xffffffffu, atoms, o);  // (whole numbers: exact)
  if ((tid & 31) == 0) red[tid >> 5] = atoms;
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < kWarps; ++w) atoms += red[w];
    P<double>(a.status)[0] = kCell ? 2.0 * b + strain * a.cell.list_cutoff : 2.0 * b;
    P<double>(a.status)[1] = atoms;
    *P<unsigned>(a.ticket) = 0u;
  }
}

// One block per system. The sequence is that of relax/driver.py _advance_once with the compact L-BFGS step of
// relax/optimizers.py _lbfgs_compact, then the new geometry of a variable cell, the skin bound and the count of live
// atoms the driver reads before the next step. A thread owns every kBlock-th row. The threads of a warp and the warps add
// up in a fixed order, so a system's result has the same bits in every run and in every batch.
template <bool kCell>
__global__ void __launch_bounds__(kBlock) k_relax_lbfgs(RelaxStepArgs a) {
  __shared__ double red[kWarps], part[4 * kG][kWarps];
  __shared__ double dot[4][kM], ri[kM * kM], ym[kM * kM];
  __shared__ double keep[kM], used[kM], sy[kM], u[kM], v[kM], ca[kM], cb[kM];
  __shared__ double d_new, y2_new, d_inv, gam;
  __shared__ int go, ok, is_last;
  __shared__ Cell box;
  const int64_t s = blockIdx.x, S = a.n_systems;
  const int64_t r0 = P<const int64_t>(a.offsets)[s], r1 = P<const int64_t>(a.offsets)[s + 1];
  const int tid = threadIdx.x, m = int(a.pairs);
  const size_t R3 = 3 * size_t(a.n_rows);
  // the system's rows j in [0, nr): its atoms, then the three rows of its cell
  const int64_t n = r1 - r0, nr = n + (kCell ? 3 : 0), c0 = a.n_atoms + 3 * s;
  const auto row = [=](int64_t j) { return kCell && j >= n ? c0 + (j - n) : r0 + j; };
  double *x = P<double>(a.x), *px = P<double>(a.prev_x), *pg = P<double>(a.prev_g);
  double *hs = P<double>(a.s), *hy = P<double>(a.y);
  const double* F = P<const double>(kCell ? a.cell.rows : a.forces);
  const int h = int(P<const int64_t>(a.head)[s]);  // the oldest pair, replaced by this step's
  const bool was_live = !P<const bool>(a.done)[s];

  // the largest force and this step's pair
  double mx = 0.0;
  if (kCell && was_live) cell_forces(a.cell, s, P<double>(a.cell.rows) + 3 * c0, box, tid);
  if (was_live)
    for (int64_t j = tid; j < nr; j += kBlock) {
      const int64_t i = row(j);
      const bool strain = kCell && j >= n;
      double f[3], x0[3], x1[3], g1[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        f[k] = strain ? F[3 * i + k] : P<const double>(a.forces)[3 * i + k];
        x0[k] = strain ? P<const double>(a.cell.x_cell)[9 * s + 3 * (j - n) + k] : x[3 * i + k];
        x1[k] = px[3 * i + k];
        g1[k] = pg[3 * i + k];
      }
      mx = max_nan(mx, strain ? norm3(f) * P<const double>(a.cell.conv_scale)[s] : norm3(f));
      if (!strain)
#pragma unroll
        for (int k = 0; k < 3; ++k) P<double>(a.last_forces)[3 * i + k] = f[k];
      if (kCell && !strain) {  // to the frame of the starting cell: F^T f
        const double u[3] = {f[0], f[1], f[2]};
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          f[k] = u[0] * box.f[k] + u[1] * box.f[3 + k] + u[2] * box.f[6 + k];
          P<double>(a.cell.rows)[3 * i + k] = f[k];
        }
      }
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        hs[h * R3 + 3 * i + k] = x0[k] - x1[k];
        hy[h * R3 + 3 * i + k] = gradient(f[k]) - g1[k];
      }
    }
  const double fa = block_max(mx, red);
  if (tid == 0) go = was_live && bookkeep(a, s, fa);
  __syncthreads();
  const bool live = go;

  mx = 0.0;
  if (live) {
    // s.y, y.y, s.g and y.g of every stored pair with the new pair's y and the gradient g
    for (int j0 = 0; j0 < m; j0 += kG) {
      const int nj = m - j0 < kG ? m - j0 : kG;
      double t[4 * kG] = {};
      for (int64_t j = tid; j < nr; j += kBlock) {
        const int64_t i = row(j);
        double yn[3], g[3], si[kG][3], yi[kG][3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          yn[k] = hy[h * R3 + 3 * i + k];
          g[k] = F[3 * i + k];
#pragma unroll
          for (int q = 0; q < kG; ++q)
            if (q < nj) {
              si[q][k] = hs[(j0 + q) * R3 + 3 * i + k];
              yi[q][k] = hy[(j0 + q) * R3 + 3 * i + k];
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
    for (int64_t j = tid; j < nr; j += kBlock) {
      const int64_t i = row(j);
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
              si[q][k] = hs[(j0 + q) * R3 + 3 * i + k];
              yi[q][k] = hy[(j0 + q) * R3 + 3 * i + k];
            }
#pragma unroll
        for (int q = 0; q < kG; ++q)
          if (q < nj)
#pragma unroll
            for (int k = 0; k < 3; ++k) r[k] += yi[q][k] * ca[j0 + q] + si[q][k] * cb[j0 + q];
      }
      mx = max_nan(mx, kCell && j >= n ? norm3(r) * P<const double>(a.cell.step_scale)[s] : norm3(r));
#pragma unroll
      for (int k = 0; k < 3; ++k) work[3 * i + k] = -r[k];
    }
    const double scale = fmin(a.maxstep / fmax(block_max(mx, red), 1e-300), 1.0);
    take_step<kCell>(a, s, r0, r1, c0, box, [=](int64_t i, int k, double x0) {
      px[3 * i + k] = x0;
      pg[3 * i + k] = gradient(F[3 * i + k]);
      return work[3 * i + k] * scale;
    });
  }
  end_step<kCell>(a, s, r0, r1, live, box, red, is_last);
}

// The step of turbomace.relax.FIRE, or with kTwo of FIRE2 (Algorithm 2 of Guenole et al. 2020), in the same places. The
// sums of a system are over its rows in a fixed order too.
template <bool kCell, bool kTwo>
__global__ void __launch_bounds__(kBlock) k_relax_fire(RelaxStepArgs a) {
  __shared__ double red[kWarps], part[3][kWarps], dot[3];
  __shared__ double keep, kick, mix[2], dt, back;  // the new velocity is keep v + kick f
  __shared__ int go, move, is_last;
  __shared__ Cell box;
  const RelaxFireArgs& o = a.fire;
  const int64_t s = blockIdx.x;
  const int64_t r0 = P<const int64_t>(a.offsets)[s], r1 = P<const int64_t>(a.offsets)[s + 1];
  const int tid = threadIdx.x;
  const int64_t n = r1 - r0, nr = n + (kCell ? 3 : 0), c0 = a.n_atoms + 3 * s;
  const auto row = [=](int64_t j) { return kCell && j >= n ? c0 + (j - n) : r0 + j; };
  double *V = P<double>(o.v), *work = P<double>(a.work);
  const double* F = P<const double>(kCell ? a.cell.rows : a.forces);
  const auto force = [=](int64_t i, int k) {
    const double f = F[3 * i + k];
    return isfinite(f) ? f : 0.0;
  };
  // sums of the block, on every thread after the barrier
  const auto reduce = [&](double* t, int count) {
    for (int c = 0; c < count; ++c) {
      for (int w = 16; w > 0; w >>= 1) t[c] += __shfl_xor_sync(0xffffffffu, t[c], w);
      if ((tid & 31) == 0) part[c][tid >> 5] = t[c];
    }
    __syncthreads();
    if (tid < count) {
      double sum = part[tid][0];
      for (int w = 1; w < kWarps; ++w) sum += part[tid][w];
      dot[tid] = sum;
    }
    __syncthreads();
  };
  const bool was_live = !P<const bool>(a.done)[s];

  // the largest force, f.v, f.f and v.v
  double mx = 0.0, t[3] = {};
  if (kCell && was_live) cell_forces(a.cell, s, P<double>(a.cell.rows) + 3 * c0, box, tid);
  if (was_live) {
    for (int64_t j = tid; j < nr; j += kBlock) {
      const int64_t i = row(j);
      const bool strain = kCell && j >= n;
      double f[3], v[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        f[k] = strain ? F[3 * i + k] : P<const double>(a.forces)[3 * i + k];
        v[k] = V[3 * i + k];
      }
      mx = max_nan(mx, strain ? norm3(f) * P<const double>(a.cell.conv_scale)[s] : norm3(f));
      if (!strain)
#pragma unroll
        for (int k = 0; k < 3; ++k) P<double>(a.last_forces)[3 * i + k] = f[k];
      if (kCell && !strain) {  // to the frame of the starting cell: F^T f
        const double u[3] = {f[0], f[1], f[2]};
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          f[k] = u[0] * box.f[k] + u[1] * box.f[3 + k] + u[2] * box.f[6 + k];
          P<double>(a.cell.rows)[3 * i + k] = f[k];
        }
      }
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const double fk = isfinite(f[k]) ? f[k] : 0.0;
        t[0] += fk * v[k];
        t[1] += fk * fk;
        t[2] += v[k] * v[k];
      }
    }
    reduce(t, 3);
  }
  const double fa = block_max(mx, red);
  if (tid == 0) go = was_live && bookkeep(a, s, fa);
  __syncthreads();
  const bool live = go;

  if (live) {
    if (tid == 0) {
      const double p = dot[0], fn = fmax(sqrt(dot[1]), 1e-300), dt0 = P<const double>(o.dt)[s];
      const bool fresh = P<const bool>(o.fresh)[s];
      double al = P<const double>(o.a)[s];
      int64_t count = P<const int64_t>(o.n)[s];
      dt = dt0;
      move = 1;
      if (!kTwo) {
        const bool up = !fresh && p > 0.0, down = !fresh && !(p > 0.0);
        keep = up ? 1.0 - al : down ? 0.0 : 1.0;  // the mixing uses the old a, the kick the new time step
        kick = up ? al * sqrt(dot[2]) / fn : 0.0;
        if (up && count + 1 > o.n_min) {
          dt = fmin(dt0 * o.finc, o.dtmax);
          al *= o.fa;
        }
        count = up ? count + 1 : down ? 0 : count;
        if (down) {
          al = o.astart;
          dt = dt0 * o.fdec;
        }
        kick += dt;
      } else {
        // pend: stepped back at the last call, so this one only takes the MD step of that iteration
        const bool act = !P<const bool>(o.pend)[s], up = act && !fresh && p > 0.0, down = act && !(p > 0.0);
        const int64_t it = P<const int64_t>(o.i)[s] + (act ? 1 : 0);
        count = up ? count + 1 : down ? 0 : count;
        if (up && count > o.n_min) {
          dt = fmin(dt0 * o.finc, o.dtmax);
          al *= o.fa;
        }
        if (down && !(o.initial_delay && it < o.n_min)) {
          if (dt0 * o.fdec >= o.dtmin) dt = dt0 * o.fdec;
          al = o.astart;
        }
        const bool stay = down && !fresh && o.reevaluate;  // evaluate the point half a step back first
        back = down ? -0.5 * (dt / dt0) : 0.0;
        move = !stay;
        keep = down ? 0.0 : 1.0;
        kick = stay ? 0.0 : dt;
        mix[0] = 1.0 - al;
        mix[1] = al / fn;
        P<int64_t>(o.i)[s] = it;
        P<bool>(o.pend)[s] = stay;
      }
      P<double>(o.dt)[s] = dt;
      P<double>(o.a)[s] = al;
      P<int64_t>(o.n)[s] = count;
      P<bool>(o.fresh)[s] = false;
    }
    __syncthreads();
    double c = keep, g = kick;
    const double h = dt;
    if (kTwo) {  // FIRE2 mixes after the kick, with the length of the new velocity
      double vv = 0.0;
      for (int64_t j = tid; j < nr; j += kBlock)
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const double v = c * V[3 * row(j) + k] + g * force(row(j), k);
          vv += v * v;
        }
      reduce(&vv, 1);
      if (move) {
        c *= mix[0];
        g = mix[0] * g + mix[1] * sqrt(dot[0]);
      }
    }
    double sq = 0.0;
    for (int64_t j = tid; j < nr; j += kBlock) {
      const int64_t i = row(j);
      const double w = kCell && j >= n ? P<const double>(a.cell.step_scale)[s] : 1.0;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const double v = c * V[3 * i + k] + g * force(i, k), dr = h * v;
        V[3 * i + k] = v;
        work[3 * i + k] = dr;
        sq += (w * dr) * (w * dr);
      }
    }
    reduce(&sq, 1);
    const double scale = fmin(a.maxstep / fmax(sqrt(dot[0]), 1e-300), 1.0);
    const double half = kTwo ? back : 0.0;
    const bool moved = move;
    double* last = P<double>(o.last);
    take_step<kCell>(a, s, r0, r1, c0, box, [=](int64_t i, int k, double) {
      double dr = work[3 * i + k] * scale;
      if (kTwo) {
        const double old = last[3 * i + k];
        if (moved) last[3 * i + k] = dr;
        dr = (moved ? dr : 0.0) + half * old;
      }
      return dr;
    });
  }
  end_step<kCell>(a, s, r0, r1, live, box, red, is_last);
}

}  // namespace

void cuda_relax_step(const RelaxStepArgs& a, uintptr_t stream) {
  if (a.n_systems <= 0) return;
  if (a.fire.kind < 0 || a.fire.kind > 2) throw std::invalid_argument("relax_step: unknown optimiser");
  if (a.fire.kind == 0 && (a.pairs < 1 || a.pairs > kRelaxMaxPairs))
    throw std::invalid_argument("relax_step: 1 to 32 stored pairs");
  const auto st = reinterpret_cast<cudaStream_t>(stream);
  const unsigned S = unsigned(a.n_systems);
  const bool cell = a.cell.on;
  if (a.fire.kind == 0 && cell)
    k_relax_lbfgs<true><<<S, kBlock, 0, st>>>(a);
  else if (a.fire.kind == 0)
    k_relax_lbfgs<false><<<S, kBlock, 0, st>>>(a);
  else if (a.fire.kind == 1 && cell)
    k_relax_fire<true, false><<<S, kBlock, 0, st>>>(a);
  else if (a.fire.kind == 1)
    k_relax_fire<false, false><<<S, kBlock, 0, st>>>(a);
  else if (cell)
    k_relax_fire<true, true><<<S, kBlock, 0, st>>>(a);
  else
    k_relax_fire<false, true><<<S, kBlock, 0, st>>>(a);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    cuda_detail::throw_cuda_error(e, std::string("relaxation step kernel: ") + cudaGetErrorString(e));
}

}  // namespace turbomace
