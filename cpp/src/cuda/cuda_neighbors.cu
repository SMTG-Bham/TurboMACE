// Batched CUDA cell list (see turbomace/cuda_neighbors.hpp).
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#ifdef CUB_WRAPPED_NAMESPACE
namespace cub = CUB_NS_QUALIFIER;
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "turbomace/cuda_neighbors.hpp"
#include "cuda_buffer.hpp"
#include "turbomace/env.hpp"

namespace turbomace {
namespace {

__device__ __forceinline__ int floor_div(int a, int n) {
  int q = a / n;
  if ((a % n != 0) && ((a < 0) != (n < 0))) --q;
  return q;
}

// wrap atom i into the cell along periodic axes, remember the integer wrap, and assign a bin
__device__ __forceinline__ void assign_one(int64_t i, const double* __restrict__ pos, const int64_t* __restrict__ sys,
                                           const NlSys* __restrict__ tab, int64_t* __restrict__ bin_id,
                                           int32_t* __restrict__ wrap, double* __restrict__ xw, int32_t* err) {
  const NlSys& T = tab[sys[i]];
  const double p[3] = {pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]};
  if (!(isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]))) {
    atomicOr(err, 1);
    bin_id[i] = T.bin_off;
    wrap[3 * i] = wrap[3 * i + 1] = wrap[3 * i + 2] = 0;
    xw[3 * i] = xw[3 * i + 1] = xw[3 * i + 2] = 0.0;
    return;
  }
  int w[3] = {0, 0, 0}, b[3];
  for (int k = 0; k < 3; ++k) {
    double f = p[0] * T.cinv[k] + p[1] * T.cinv[3 + k] + p[2] * T.cinv[6 + k];
    if (!isfinite(f)) {
      atomicOr(err, 16);
      bin_id[i] = T.bin_off;
      wrap[3 * i] = wrap[3 * i + 1] = wrap[3 * i + 2] = 0;
      xw[3 * i] = xw[3 * i + 1] = xw[3 * i + 2] = 0.0;
      return;
    }
    if (T.periodic[k]) {
      const double fl = floor(f);
      if (!isfinite(fl) || fl < -2147483648.0 || fl > 2147483647.0) {
        atomicOr(err, 2);
        w[k] = 0;
        f = 0.0;
      } else {
        w[k] = int(fl);
        f -= fl;
      }
      b[k] = int(f * T.n[k]);
    } else {
      // Clamp in floating point before the integer cast, including roundoff outside the box.
      const double bin = (f - T.fmin[k]) * T.fscale[k];
      if (!isfinite(bin)) atomicOr(err, 16);
      b[k] = int(fmin(fmax(bin, 0.0), double(T.n[k] - 1)));
    }
    b[k] = min(max(b[k], 0), T.n[k] - 1);
  }
  for (int k = 0; k < 3; ++k) {
    wrap[3 * i + k] = w[k];
    xw[3 * i + k] = p[k] - (w[0] * T.cell[k] + w[1] * T.cell[3 + k] + w[2] * T.cell[6 + k]);
    if (!isfinite(xw[3 * i + k])) {
      atomicOr(err, 16);
      xw[3 * i + k] = 0.0;
    }
  }
  bin_id[i] = T.bin_off + (int64_t(b[0]) * T.n[1] + b[1]) * T.n[2] + b[2];
}

__global__ void k_nl_assign(int64_t N, const double* __restrict__ pos, const int64_t* __restrict__ sys,
                            const NlSys* __restrict__ tab, int64_t* __restrict__ bin_id,
                            int32_t* __restrict__ wrap, double* __restrict__ xw, int32_t* err) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= N) return;
  assign_one(i, pos, sys, tab, bin_id, wrap, xw, err);
}

// Counts and starts are still unused during binning. Recycle them as
// scratch for a stable sort, preserving input order within each bin.
__global__ void k_nl_ids(int n, int64_t* ids, int64_t* status) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ids[i] = i;
  if (i == 0) status[2] = int64_t(1) << 62;
}

__global__ void k_nl_offsets(int n, int bins, const int64_t* sorted, int64_t* offsets) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b > bins) return;
  int lo = 0, hi = n;
  while (lo < hi) {
    int mid = (lo + hi) / 2;
    if (sorted[mid] < b) lo = mid + 1;
    else hi = mid;
  }
  offsets[b] = lo;
}

// Small systems (N <= kSmallN): assignment, the stable sort of the atoms by bin and the bin offsets in ONE block, in
// place of assign + torch's stable argsort + arange + searchsorted (~15 launches). ``order`` is the stable argsort of
// ``bin_id`` (the atom's rank among the atoms of its bin is counted directly: O(N^2 / threads)), ``bin_start[k]`` the
// number of atoms in bins below k (searchsorted, side left). ``status`` (int64[4]) is initialised here: [0] the
// error bits (int32 in its low half), [1] the edge total (written by k_nl_scan), [2] the smallest coincident pair,
// [3] unused.
constexpr int kSmallN = 4096;
constexpr int kSmallBlock = 1024;

__global__ void __launch_bounds__(kSmallBlock)
    k_nl_prep_small(int64_t N, const double* __restrict__ pos, const int64_t* __restrict__ sys,
                    const NlSys* __restrict__ tab, int64_t total_bins, int64_t* __restrict__ bin_id,
                    int32_t* __restrict__ wrap, double* __restrict__ xw, int64_t* __restrict__ order,
                    int64_t* __restrict__ bin_start, int64_t* __restrict__ status) {
  __shared__ int sb[kSmallN];
  __shared__ int rk[kSmallN];
  __shared__ long long tsum[kSmallBlock];
  const int tid = threadIdx.x, bd = blockDim.x;
  if (tid == 0) {
    status[0] = 0;
    status[1] = 0;
    status[2] = int64_t(1) << 62;
    status[3] = 0;
  }
  for (int64_t k = tid; k <= total_bins; k += bd) bin_start[k] = 0;
  __syncthreads();
  int32_t* err = reinterpret_cast<int32_t*>(status);
  for (int64_t i = tid; i < N; i += bd) {
    assign_one(i, pos, sys, tab, bin_id, wrap, xw, err);
    sb[i] = int(bin_id[i]);
  }
  __syncthreads();
  for (int64_t i = tid; i < N; i += bd) {
    const int b = sb[i];
    int r = 0;
    for (int64_t j = 0; j < i; ++j) r += (sb[j] == b);
    rk[i] = r;
    atomicAdd(reinterpret_cast<unsigned long long*>(bin_start) + b + 1, 1ull);
  }
  __syncthreads();
  // inclusive scan of bin_start[0..total_bins]: a chunk per thread, thread 0 scans the chunk sums
  const int64_t len = total_bins + 1, chunk = (len + bd - 1) / bd;
  const int64_t lo = min(int64_t(tid) * chunk, len), hi = min(lo + chunk, len);
  long long s = 0;
  for (int64_t k = lo; k < hi; ++k) s += bin_start[k];
  tsum[tid] = s;
  __syncthreads();
  if (tid == 0) {
    long long run = 0;
    for (int t = 0; t < bd; ++t) {
      const long long v = tsum[t];
      tsum[t] = run;
      run += v;
    }
  }
  __syncthreads();
  s = tsum[tid];
  for (int64_t k = lo; k < hi; ++k) {
    s += bin_start[k];
    bin_start[k] = s;
  }
  __syncthreads();
  for (int64_t i = tid; i < N; i += bd) order[bin_start[sb[i]] + rk[i]] = i;
}

// Extent of the atoms of every system in its search frame: f = pos @ cinv per atom, its minimum and maximum
// per system and axis and the atom count per system, in ONE block, in place of torch's einsum, two scatter
// reductions and a bincount (about seven launches per search of a batch with a non-periodic axis). ``out``
// (uint64[7 S + 1]): [0, 3 S) the minima and [3 S, 6 S) the maxima as float64 bit patterns (+inf and -inf where a
// system has no atom), [6 S, 7 S) the counts, [7 S] non-zero when a coordinate is not finite. Minima and maxima do
// not depend on the order of the atoms, so the compare-and-swap loops give the same values as any reduction.
constexpr int64_t kExtentN = int64_t(1) << 18;
constexpr int64_t kExtentMbMin = 4096;  // the multi-block kernel above this many atoms (TM_NL_EXTENT_MB)

__device__ __forceinline__ void atomic_min_f64(unsigned long long* p, double v) {
  unsigned long long old = *p;
  while (v < __longlong_as_double(static_cast<long long>(old))) {
    const unsigned long long seen = atomicCAS(p, old, static_cast<unsigned long long>(__double_as_longlong(v)));
    if (seen == old) break;
    old = seen;
  }
}
__device__ __forceinline__ void atomic_max_f64(unsigned long long* p, double v) {
  unsigned long long old = *p;
  while (v > __longlong_as_double(static_cast<long long>(old))) {
    const unsigned long long seen = atomicCAS(p, old, static_cast<unsigned long long>(__double_as_longlong(v)));
    if (seen == old) break;
    old = seen;
  }
}

__global__ void __launch_bounds__(kSmallBlock)
    k_nl_extent(int64_t N, const double* __restrict__ pos, const int64_t* __restrict__ sys,
                const double* __restrict__ cinv, int64_t S, unsigned long long* __restrict__ out) {
  const int tid = threadIdx.x, bd = blockDim.x;
  for (int64_t k = tid; k < 7 * S + 1; k += bd)
    out[k] = k < 3 * S ? 0x7FF0000000000000ull : k < 6 * S ? 0xFFF0000000000000ull : 0ull;
  __syncthreads();
  for (int64_t i = tid; i < N; i += bd) {
    const int64_t s = sys[i];
    const double* __restrict__ c = cinv + 9 * s;
    const double p0 = pos[3 * i], p1 = pos[3 * i + 1], p2 = pos[3 * i + 2];
    atomicAdd(out + 6 * S + s, 1ull);
    for (int k = 0; k < 3; ++k) {
      const double f = p0 * c[k] + p1 * c[3 + k] + p2 * c[6 + k];
      if (!isfinite(f)) {
        atomicOr(out + 7 * S, 1ull);
        continue;
      }
      atomic_min_f64(out + 3 * s + k, f);
      atomic_max_f64(out + 3 * S + 3 * s + k, f);
    }
  }
}

// Multi-block extent (TM_NL_EXTENT_MB): the one-block kernel above stops paying between 3840 and 15360 atoms.
// An init kernel writes the identities, then every warp reduces its 32 atoms in registers when they belong to one
// system (atoms are grouped by system) and its lane 0 does the atomics; mixed warps take the per-atom atomics.
// Minima, maxima, counts and the flag do not depend on the order, so the values are those of the one-block kernel.
__global__ void k_nl_extent_init(int64_t S, unsigned long long* __restrict__ out) {
  for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < 7 * S + 1; k += int64_t(gridDim.x) * blockDim.x)
    out[k] = k < 3 * S ? 0x7FF0000000000000ull : k < 6 * S ? 0xFFF0000000000000ull : 0ull;
}
__global__ void __launch_bounds__(256)
    k_nl_extent_mb(int64_t N, const double* __restrict__ pos, const int64_t* __restrict__ sys,
                   const double* __restrict__ cinv, int64_t S, unsigned long long* __restrict__ out) {
  const unsigned full = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t b = int64_t(blockIdx.x) * blockDim.x + (threadIdx.x & ~31); b < N; b += stride) {
    const int64_t i = b + lane;
    const bool ok = i < N;
    const int64_t s = ok ? sys[i] : -1;
    double lo[3], hi[3];
    bool bad = false;
    for (int k = 0; k < 3; ++k) {
      lo[k] = __longlong_as_double(0x7FF0000000000000ll);
      hi[k] = __longlong_as_double(static_cast<long long>(0xFFF0000000000000ull));
    }
    if (ok) {
      const double* __restrict__ c = cinv + 9 * s;
      const double p0 = pos[3 * i], p1 = pos[3 * i + 1], p2 = pos[3 * i + 2];
      for (int k = 0; k < 3; ++k) {
        const double f = p0 * c[k] + p1 * c[3 + k] + p2 * c[6 + k];
        if (!isfinite(f)) bad = true;
        else lo[k] = hi[k] = f;
      }
    }
    const int64_t s0 = __shfl_sync(full, s, 0);  // (lane 0 has an atom: b < N)
    if (__all_sync(full, !ok || s == s0)) {
      const int cnt = __popc(__ballot_sync(full, ok));
      const bool any_bad = __any_sync(full, bad);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        for (int k = 0; k < 3; ++k) {
          const double l = __shfl_xor_sync(full, lo[k], o), h = __shfl_xor_sync(full, hi[k], o);
          lo[k] = l < lo[k] ? l : lo[k];
          hi[k] = h > hi[k] ? h : hi[k];
        }
      if (lane == 0) {
        atomicAdd(out + 6 * S + s0, static_cast<unsigned long long>(cnt));
        if (any_bad) atomicOr(out + 7 * S, 1ull);
        for (int k = 0; k < 3; ++k) {
          atomic_min_f64(out + 3 * s0 + k, lo[k]);
          atomic_max_f64(out + 3 * S + 3 * s0 + k, hi[k]);
        }
      }
    } else if (ok) {
      atomicAdd(out + 6 * S + s, 1ull);
      if (bad) atomicOr(out + 7 * S, 1ull);
      for (int k = 0; k < 3; ++k) {
        atomic_min_f64(out + 3 * s + k, lo[k]);
        atomic_max_f64(out + 3 * S + 3 * s + k, hi[k]);
      }
    }
  }
}

// exclusive scan of the counts (one block) into ``starts`` and the total into status[1]
__global__ void __launch_bounds__(kSmallBlock) k_nl_scan(int64_t N, const int64_t* __restrict__ counts,
                                                         int64_t* __restrict__ starts, int64_t* __restrict__ status) {
  __shared__ long long tsum[kSmallBlock];
  const int tid = threadIdx.x, bd = blockDim.x;
  const int64_t chunk = (N + bd - 1) / bd;
  const int64_t lo = min(int64_t(tid) * chunk, N), hi = min(lo + chunk, N);
  long long s = 0;
  for (int64_t k = lo; k < hi; ++k) s += counts[k];
  tsum[tid] = s;
  __syncthreads();
  if (tid == 0) {
    long long run = 0;
    for (int t = 0; t < bd; ++t) {
      const long long v = tsum[t];
      tsum[t] = run;
      run += v;
    }
    status[1] = run;
  }
  __syncthreads();
  s = tsum[tid];
  for (int64_t k = lo; k < hi; ++k) {
    starts[k] = s;
    s += counts[k];
  }
}

// One warp handles one atom: the lanes share the (2 reach + 1)^3 neighbouring bins round-robin. The
// neighbours of an atom are written lane by lane (lane 0 first), each lane in bin-offset order, so the
// edge order is fixed and does not depend on timing. Visits every neighbouring bin of ``i`` that this
// lane owns and returns how many pairs it found (writing them from ``out`` on if WRITE).
template <bool WRITE>
__device__ int64_t lane_pairs(int64_t i, int lane, int64_t N, const double* __restrict__ pos, const NlSys& T,
                              int64_t bin_i, const int32_t* __restrict__ wrap, const double* __restrict__ xw,
                              const int64_t* __restrict__ order, const int64_t* __restrict__ bin_start,
                              double rc2, bool self_inter, int64_t rcv_limit, int64_t out, int32_t* __restrict__ snd,
                              int32_t* __restrict__ rcv, int32_t* __restrict__ shift, int32_t* err,
                              unsigned long long* bad_pair) {
  const int n0 = T.n[0], n1 = T.n[1], n2 = T.n[2];
  int64_t lb = bin_i - T.bin_off;
  const int b2 = int(lb % n2);
  lb /= n2;
  const int b1 = int(lb % n1);
  const int b0 = int(lb / n1);
  const int w0 = 2 * T.reach[0] + 1, w1 = 2 * T.reach[1] + 1, w2 = 2 * T.reach[2] + 1;
  const int64_t n_off = int64_t(w0) * w1 * w2;
  const double xi = xw[3 * i], yi = xw[3 * i + 1], zi = xw[3 * i + 2];
  const int wi0 = wrap[3 * i], wi1 = wrap[3 * i + 1], wi2 = wrap[3 * i + 2];
  int64_t cnt = 0;
  for (int64_t o = lane; o < n_off; o += 32) {
    const int dc = int(o % w2) - T.reach[2];
    const int64_t rest = o / w2;
    const int db = int(rest % w1) - T.reach[1];
    const int da = int(rest / w1) - T.reach[0];
    int q0 = 0, q1 = 0, q2 = 0, l0 = b0 + da, l1 = b1 + db, l2 = b2 + dc;
    if (T.periodic[0]) {
      q0 = floor_div(l0, n0);
      l0 -= q0 * n0;
    } else if (l0 < 0 || l0 >= n0) {
      continue;
    }
    if (T.periodic[1]) {
      q1 = floor_div(l1, n1);
      l1 -= q1 * n1;
    } else if (l1 < 0 || l1 >= n1) {
      continue;
    }
    if (T.periodic[2]) {
      q2 = floor_div(l2, n2);
      l2 -= q2 * n2;
    } else if (l2 < 0 || l2 >= n2) {
      continue;
    }
    const int64_t cell_id = T.bin_off + (int64_t(l0) * n1 + l1) * n2 + l2;
    const double xiv[3] = {xi, yi, zi};
    for (int64_t t = bin_start[cell_id]; t < bin_start[cell_id + 1]; ++t) {
      const int64_t j = order[t];
      if (j >= rcv_limit) continue;  // receivers past the limit are not wanted (a domain's ghosts)
      if (!(nl_pair_r2(T, q0, q1, q2, xw + 3 * j, xiv) < rc2)) continue;
      if (j == i && q0 == 0 && q1 == 0 && q2 == 0 && !self_inter) continue;
      // shift for the unwrapped input positions
      const long long s0 = (long long)q0 - wrap[3 * j] + wi0;
      const long long s1 = (long long)q1 - wrap[3 * j + 1] + wi1;
      const long long s2 = (long long)q2 - wrap[3 * j + 2] + wi2;
      if (s0 < -2147483648LL || s0 > 2147483647LL || s1 < -2147483648LL || s1 > 2147483647LL ||
          s2 < -2147483648LL || s2 > 2147483647LL) {
        atomicOr(err, 8);
        continue;
      }
      if (!(j == i && s0 == 0 && s1 == 0 && s2 == 0)) {
        // exact coincidence of the original positions (the wrapped ones can round together)
        const double vx = pos[3 * j] - pos[3 * i] + (s0 * T.cell[0] + s1 * T.cell[3] + s2 * T.cell[6]);
        const double vy = pos[3 * j + 1] - pos[3 * i + 1] + (s0 * T.cell[1] + s1 * T.cell[4] + s2 * T.cell[7]);
        const double vz = pos[3 * j + 2] - pos[3 * i + 2] + (s0 * T.cell[2] + s1 * T.cell[5] + s2 * T.cell[8]);
        if (vx == 0.0 && vy == 0.0 && vz == 0.0) {
          atomicOr(err, 4);
          atomicMin(bad_pair, (unsigned long long)i * (unsigned long long)N + (unsigned long long)j);
          continue;
        }
      }
      if (WRITE) {
        const int64_t k = out + cnt;
        snd[k] = int32_t(i);
        rcv[k] = int32_t(j);
        shift[3 * k] = int32_t(s0);
        shift[3 * k + 1] = int32_t(s1);
        shift[3 * k + 2] = int32_t(s2);
      }
      ++cnt;
    }
  }
  return cnt;
}

template <bool FILL>
__global__ void k_nl_pairs(int64_t N, const double* __restrict__ pos, const int64_t* __restrict__ sys,
                           const NlSys* __restrict__ tab, const int64_t* __restrict__ bin_id,
                           const int32_t* __restrict__ wrap, const double* __restrict__ xw,
                           const int64_t* __restrict__ order, const int64_t* __restrict__ bin_start,
                           double rc2, bool self_inter, int64_t rcv_limit, int64_t* __restrict__ counts_or_offsets,
                           int32_t* __restrict__ snd, int32_t* __restrict__ rcv,
                           int32_t* __restrict__ shift, int32_t* err, unsigned long long* bad_pair) {
  const int lane = threadIdx.x & 31;
  const int64_t i = blockIdx.x * int64_t(blockDim.x >> 5) + (threadIdx.x >> 5);
  if (i >= N) return;  // the whole warp leaves together
  const NlSys& T = tab[sys[i]];
  // pass 1: this lane's neighbours
  int64_t mine = lane_pairs<false>(i, lane, N, pos, T, bin_id[i], wrap, xw, order, bin_start, rc2, self_inter,
                                   rcv_limit, 0, snd, rcv, shift, err, bad_pair);
  // exclusive scan over the lanes (and the total, for the count pass)
  int64_t inclusive = mine;
  for (int d = 1; d < 32; d <<= 1) {
    const int64_t up = __shfl_up_sync(0xffffffffu, inclusive, d);
    if (lane >= d) inclusive += up;
  }
  if (!FILL) {
    if (lane == 31) counts_or_offsets[i] = inclusive;
    return;
  }
  // pass 2: write the neighbours after those of the lanes before this one
  lane_pairs<true>(i, lane, N, pos, T, bin_id[i], wrap, xw, order, bin_start, rc2, self_inter, rcv_limit,
                   counts_or_offsets[i] + inclusive - mine, snd, rcv, shift, err, bad_pair);
}

// A failed launch: cuda_detail::OutOfMemory for an allocation failure (so callers can back off), else
// cuda_detail::RuntimeError; both are std::runtime_error with the same message as before.
inline void check_launch(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    cuda_detail::throw_cuda_error(e, std::string("neighbour list (") + what + "): " + cudaGetErrorString(e));
}

template <class T>
inline T* ptr(uintptr_t p) {
  return reinterpret_cast<T*>(p);
}

}  // namespace

void cuda_nl_assign(int64_t n_atoms, uintptr_t pos, uintptr_t system, uintptr_t tab, uintptr_t bin_id,
                    uintptr_t wrap, uintptr_t xw, uintptr_t err, uintptr_t stream) {
  if (n_atoms <= 0) return;
  const int block = 128;
  const int64_t grid = (n_atoms + block - 1) / block;
  k_nl_assign<<<unsigned(grid), block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n_atoms, ptr<const double>(pos), ptr<const int64_t>(system), ptr<const NlSys>(tab),
      ptr<int64_t>(bin_id), ptr<int32_t>(wrap), ptr<double>(xw), ptr<int32_t>(err));
  check_launch("assign");
}

void cuda_nl_pairs(bool fill, int64_t n_atoms, uintptr_t pos, uintptr_t system, uintptr_t tab,
                   uintptr_t bin_id, uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t bin_start,
                   double cutoff, bool self_interaction, uintptr_t counts_or_offsets, uintptr_t snd,
                   uintptr_t rcv, uintptr_t shift, uintptr_t err, uintptr_t bad_pair, uintptr_t stream,
                   int64_t receiver_limit) {
  if (n_atoms <= 0) return;
  const int block = 128;  // four warps, one atom each
  const int64_t grid = (n_atoms + 3) / 4;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const double rc2 = cutoff * cutoff;
  auto args = [&](auto kernel) {
    kernel<<<unsigned(grid), block, 0, s>>>(
        n_atoms, ptr<const double>(pos), ptr<const int64_t>(system), ptr<const NlSys>(tab),
        ptr<const int64_t>(bin_id), ptr<const int32_t>(wrap), ptr<const double>(xw),
        ptr<const int64_t>(order), ptr<const int64_t>(bin_start), rc2, self_interaction,
        receiver_limit < 0 ? n_atoms : receiver_limit, ptr<int64_t>(counts_or_offsets), ptr<int32_t>(snd), ptr<int32_t>(rcv), ptr<int32_t>(shift),
        ptr<int32_t>(err), ptr<unsigned long long>(bad_pair));
  };
  if (fill) args(k_nl_pairs<true>);
  else args(k_nl_pairs<false>);
  check_launch("pairs");
}


void cuda_nl_prep_small(int64_t n_atoms, uintptr_t pos, uintptr_t system, uintptr_t tab, int64_t total_bins,
                        uintptr_t bin_id, uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t bin_start,
                        uintptr_t status, uintptr_t stream) {
  if (n_atoms <= 0 || n_atoms > kSmallN) throw std::runtime_error("neighbour list: small-system prep needs 1..4096 atoms");
  k_nl_prep_small<<<1, kSmallBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n_atoms, ptr<const double>(pos), ptr<const int64_t>(system), ptr<const NlSys>(tab), total_bins,
      ptr<int64_t>(bin_id), ptr<int32_t>(wrap), ptr<double>(xw), ptr<int64_t>(order), ptr<int64_t>(bin_start),
      ptr<int64_t>(status));
  check_launch("prep");
}

void cuda_nl_extent(int64_t n_atoms, uintptr_t pos, uintptr_t system, uintptr_t cinv, int64_t n_systems,
                    uintptr_t out, uintptr_t stream) {
  static const bool mb = env_on("TM_NL_EXTENT_MB");
  if (mb && n_atoms > kExtentMbMin && n_systems > 0) {  // (TM_NL_EXTENT_MB=0: one block up to 2^18 atoms)
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    k_nl_extent_init<<<unsigned(std::min<int64_t>((7 * n_systems + 256) / 256, 1024)), 256, 0, st>>>(
        n_systems, ptr<unsigned long long>(out));
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
      sms = 108;
    k_nl_extent_mb<<<unsigned(std::min<int64_t>((n_atoms + 255) / 256, int64_t(4) * sms)), 256, 0, st>>>(
        n_atoms, ptr<const double>(pos), ptr<const int64_t>(system), ptr<const double>(cinv), n_systems,
        ptr<unsigned long long>(out));
    check_launch("extent");
    return;
  }
  if (n_atoms <= 0 || n_atoms > kExtentN || n_systems <= 0)
    throw std::runtime_error("neighbour list: the extent kernel needs 1..262144 atoms and at least one system");
  k_nl_extent<<<1, kSmallBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n_atoms, ptr<const double>(pos), ptr<const int64_t>(system), ptr<const double>(cinv), n_systems,
      ptr<unsigned long long>(out));
  check_launch("extent");
}

size_t cuda_nl_radix(int n, int bins, uintptr_t keys, uintptr_t sorted, uintptr_t ids, uintptr_t order,
                     uintptr_t offsets, uintptr_t status, uintptr_t workspace, size_t bytes, uintptr_t stream) {
  if (n <= 0 || n > 131072 || bins < 1 || bins > 16777216)
    throw std::invalid_argument("invalid neighbour bin sort dimensions");
  auto st = reinterpret_cast<cudaStream_t>(stream);
  int bits = 1;
  while ((1 << bits) < bins) ++bits;
  if (workspace) {
    k_nl_ids<<<(n + 255) / 256, 256, 0, st>>>(n, ptr<int64_t>(ids), ptr<int64_t>(status));
    check_launch("bin indices");
  }
  auto err = cub::DeviceRadixSort::SortPairs(reinterpret_cast<void*>(workspace), bytes, ptr<int64_t>(keys),
      ptr<int64_t>(sorted), ptr<int64_t>(ids), ptr<int64_t>(order), n, 0, bits, st);
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  if (workspace) {
    k_nl_offsets<<<(bins + 256) / 256, 256, 0, st>>>(n, bins, ptr<int64_t>(sorted), ptr<int64_t>(offsets));
    check_launch("bin offsets");
  }
  return bytes;
}

void cuda_nl_scan(int64_t n_atoms, uintptr_t counts, uintptr_t starts, uintptr_t status, uintptr_t stream) {
  if (n_atoms <= 0) return;
  k_nl_scan<<<1, kSmallBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n_atoms, ptr<const int64_t>(counts), ptr<int64_t>(starts), ptr<int64_t>(status));
  check_launch("scan");
}

}  // namespace turbomace
