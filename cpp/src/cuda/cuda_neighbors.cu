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
#include "cuda_row_edges.cuh"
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

// cuda_nl_sort: 32-bit keys and atom ids in, the int64 order and bin starts out
__global__ void k_nl_sort_in(int64_t n, const int64_t* __restrict__ bin_id, uint32_t* __restrict__ keys,
                             uint32_t* __restrict__ ids) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  keys[i] = uint32_t(bin_id[i]);
  ids[i] = uint32_t(i);
}

__global__ void k_nl_sort_order(int64_t n, const uint32_t* __restrict__ ids, int64_t* __restrict__ order) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) order[i] = ids[i];
}

__global__ void k_nl_sort_starts(int64_t n, int64_t bins, const uint32_t* __restrict__ keys,
                                 int64_t* __restrict__ starts) {
  const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b > bins) return;
  int64_t lo = 0, hi = n;
  while (lo < hi) {
    const int64_t mid = (lo + hi) / 2;
    if (int64_t(keys[mid]) < b) lo = mid + 1;
    else hi = mid;
  }
  starts[b] = lo;
}

__global__ void k_nl_ghosts(int64_t n, int64_t n_owned, int64_t* __restrict__ counts, int64_t* __restrict__ ghosts) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  ghosts[i] = i < n_owned ? counts[i] - ghosts[i] : 0;
  if (i >= n_owned) counts[i] = 0;
}

__global__ void k_nl_total(int64_t n, const int64_t* __restrict__ counts, unsigned long long* __restrict__ total) {
  const int64_t step = int64_t(gridDim.x) * blockDim.x;
  unsigned long long s = 0;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) s += counts[i];
  if (s) atomicAdd(total, s);
}

constexpr int kSmallN = 4096;
constexpr int kSmallBlock = 1024;

__device__ __forceinline__ int64_t warp_prefix(int64_t x) {
  for (int d = 1; d < 32; d <<= 1) {
    const int64_t up = __shfl_up_sync(0xffffffffu, x, d);
    if ((threadIdx.x & 31) >= d) x += up;
  }
  return x;
}

// Exclusive offset of each thread's chunk. All threads participate, even for empty chunks.
__device__ __forceinline__ int64_t block_offset(int64_t x, int64_t* total = nullptr) {
  static_assert(kSmallBlock == 32 * 32);
  __shared__ int64_t sums[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int64_t local = warp_prefix(x);
  if (lane == 31) sums[warp] = local;
  __syncthreads();
  if (warp == 0) {
    const int64_t v = sums[lane], inclusive = warp_prefix(v);
    sums[lane] = inclusive - v;
    if (total && lane == 31) *total = inclusive;
  }
  __syncthreads();
  return sums[warp] + local - x;
}

// Assign bins and stably group up to kSmallN atoms in a single block. The
// atomic ticket only places an atom in its bin's temporary membership list.
__global__ void __launch_bounds__(kSmallBlock)
    k_nl_prep_small(int64_t N, const double* __restrict__ pos, const int64_t* __restrict__ sys,
                    const NlSys* __restrict__ tab, int64_t total_bins, int64_t* __restrict__ bin_id,
                    int32_t* __restrict__ wrap, double* __restrict__ xw, int64_t* __restrict__ order,
                    int64_t* __restrict__ bin_start, int64_t* __restrict__ status) {
  static_assert(kSmallN <= (1 << 16));
  __shared__ uint16_t ticket[kSmallN], members[kSmallN];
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
    ticket[i] = uint16_t(atomicAdd(reinterpret_cast<unsigned long long*>(bin_start) + bin_id[i] + 1, 1ull));
  }
  __syncthreads();
  // Inclusive scan of the bin counts, shifted one place to the right.
  const int64_t len = total_bins + 1, chunk = (len + bd - 1) / bd;
  const int64_t lo = min(int64_t(tid) * chunk, len), hi = min(lo + chunk, len);
  long long s = 0;
  for (int64_t k = lo; k < hi; ++k) s += bin_start[k];
  s = block_offset(s);
  for (int64_t k = lo; k < hi; ++k) {
    s += bin_start[k];
    bin_start[k] = s;
  }
  __syncthreads();
  for (int i = tid; i < N; i += bd) members[bin_start[bin_id[i]] + ticket[i]] = uint16_t(i);
  __syncthreads();
  // Ranking by input index makes the result independent of ticket order.
  for (int i = tid; i < N; i += bd) {
    const int64_t bin = bin_id[i];
    const int first = int(bin_start[bin]), end = int(bin_start[bin + 1]);
    int rank = 0;
    for (int j = first; j < end; ++j) rank += members[j] < i;
    order[first + rank] = i;
  }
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
  const int tid = threadIdx.x, bd = blockDim.x;
  const int64_t chunk = (N + bd - 1) / bd;
  const int64_t lo = min(int64_t(tid) * chunk, N), hi = min(lo + chunk, N);
  long long s = 0;
  for (int64_t k = lo; k < hi; ++k) s += counts[k];
  s = block_offset(s, status + 1);
  for (int64_t k = lo; k < hi; ++k) {
    starts[k] = s;
    s += counts[k];
  }
}

// Row offsets of the engine's receivers (one block): starts[n] sums the degrees of the rows before n, row n being input
// atom perm[n]; starts[N] and status[1] take the total, status[3] the largest degree.
__global__ void __launch_bounds__(kSmallBlock)
    k_nl_row_scan(int64_t N, const int64_t* __restrict__ counts, const int64_t* __restrict__ perm,
                  int64_t* __restrict__ starts, int64_t* __restrict__ status) {
  const int tid = threadIdx.x, bd = blockDim.x;
  const int64_t chunk = (N + bd - 1) / bd;
  const int64_t lo = min(int64_t(tid) * chunk, N), hi = min(lo + chunk, N);
  long long s = 0, top = 0;
  for (int64_t k = lo; k < hi; ++k) {
    const long long c = counts[perm[k]];
    s += c;
    top = c > top ? c : top;
  }
  if (lo < hi) atomicMax(reinterpret_cast<long long*>(status) + 3, top);
  s = block_offset(s, status + 1);
  for (int64_t k = lo; k < hi; ++k) {
    starts[k] = s;
    s += counts[perm[k]];
  }
  if (lo < hi && hi == N) starts[N] = s;
}

// The edges of every receiver in the engine's order (row_edges), written straight into its graph arrays: senders and
// receivers in internal ids and the image indices as one byte per edge (o1) or three int8 (o8). Writes nothing when
// the list has more than ``cap`` edges. ``err``: 32 a row that does not match its count or is too long, 64 an index
// outside [-1, 1], 128 one that does not fit int8.
__global__ void k_nl_rows(int64_t N, const int64_t* __restrict__ sys, const NlSys* __restrict__ tab,
                          const int64_t* __restrict__ bin_id, const int32_t* __restrict__ wrap,
                          const double* __restrict__ xw, const int64_t* __restrict__ order,
                          const int64_t* __restrict__ bin_start, double rc2, const int64_t* __restrict__ perm,
                          const int32_t* __restrict__ inv, const int64_t* __restrict__ row_ptr, int64_t cap,
                          int32_t* __restrict__ snd, int32_t* __restrict__ rcv, uint8_t* __restrict__ o1,
                          int8_t* __restrict__ o8, int32_t* err) {
  __shared__ RowEdgesShared found[4];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int64_t n = int64_t(blockIdx.x) * 4 + w;
  if (n >= N || row_ptr[N] > cap) return;
  const int64_t base = row_ptr[n], L = row_ptr[n + 1] - base, j = perm[n];
  if (L == 0) return;
  int bad = 0;
  bool same = L <= kRowEdges;
  if (same)
    same = row_edges(j, L, tab[sys[j]], bin_id[j], wrap, xw, order, bin_start, rc2, false, found[w],
                     [&](int k, int32_t i, const int32_t* sh) {
                       const int64_t e = base + k;
                       snd[e] = inv[i];
                       rcv[e] = int32_t(n);
                       bool unit = true, narrow = true;
                       for (int c = 0; c < 3; ++c) {
                         unit = unit && sh[c] >= -1 && sh[c] <= 1;
                         narrow = narrow && sh[c] >= -127 && sh[c] <= 127;
                       }
                       bad |= (unit ? 0 : 64) | (narrow ? 0 : 128);
                       if (o1) o1[e] = unit ? uint8_t((sh[0] + 1) * 9 + (sh[1] + 1) * 3 + (sh[2] + 1)) : uint8_t(0);
                       else
                         for (int c = 0; c < 3; ++c) o8[3 * e + c] = int8_t(narrow ? sh[c] : 0);
                     });
  if (!same && lane == 0) bad |= 32;
  if (bad) atomicOr(err, bad);
}

// For up to 1024^2 rows, use starts[block * 1024] as scratch: a
// zero-based exclusive scan always has zero in a tile's first slot.
__global__ void __launch_bounds__(kSmallBlock)
    k_nl_local_scan(int64_t n, const int64_t* __restrict__ counts, int64_t* __restrict__ starts) {
  const int64_t i = int64_t(blockIdx.x) * kSmallBlock + threadIdx.x;
  const int64_t v = i < n ? counts[i] : 0;
  const int64_t offset = block_offset(v, starts + int64_t(blockIdx.x) * kSmallBlock);
  if (i < n && threadIdx.x) starts[i] = offset;
}

// Replace the tile totals by the carry into each tile. All input reads
// precede the first barrier in block_offset, including on a partial tile.
__global__ void __launch_bounds__(kSmallBlock)
    k_nl_tile_scan(int tiles, int64_t* starts, int64_t* status) {
  const int t = int(threadIdx.x);
  const int64_t v = t < tiles ? starts[t * kSmallBlock] : 0;
  const int64_t offset = block_offset(v, status + 1);
  if (t < tiles) starts[t * kSmallBlock] = offset;
}

// Thread zero's slot now contains the final answer. It remains read-only.
__global__ void __launch_bounds__(kSmallBlock) k_nl_add_carry(int64_t n, int64_t* starts) {
  const int64_t base = int64_t(blockIdx.x) * kSmallBlock;
  const int64_t i = base + threadIdx.x;
  if (i < n && threadIdx.x && blockIdx.x) starts[i] += starts[base];
}

// One warp handles one atom: the lanes share the (2 reach + 1)^3 neighbouring bins round-robin. The
// neighbours of an atom are written lane by lane (lane 0 first), each lane in bin-offset order, so the
// edge order is fixed and does not depend on timing. Visits every neighbouring bin of ``i`` that this
// lane owns and returns how many pairs it found (writing them from ``out`` on if WRITE).
constexpr int kPairsBlock = 128;
constexpr int kLaneCapacity = 10;
template <bool WRITE, bool CACHE = false>
__device__ int64_t lane_pairs(int64_t i, int lane, int64_t N, const double* __restrict__ pos, const NlSys& T,
                              int64_t bin_i, const int32_t* __restrict__ wrap, const double* __restrict__ xw,
                              const int64_t* __restrict__ order, const int64_t* __restrict__ bin_start,
                              double rc2, bool self_inter, int64_t rcv_limit, int64_t out, int32_t* __restrict__ snd,
                              int32_t* __restrict__ rcv, int32_t* __restrict__ shift, int32_t* err,
                              unsigned long long* bad_pair, int4* buffer = nullptr) {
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
      if (CACHE && cnt < kLaneCapacity) {
        buffer[cnt * kPairsBlock + threadIdx.x] = make_int4(int(j), int(s0), int(s1), int(s2));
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

template <bool FILL, bool CACHE = false>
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
  // The fill pass already visits every neighbour to assign lane offsets.
  // Hold each lane's own matches until the warp scan resolves the offsets.
  __shared__ int4 buffer[CACHE ? kLaneCapacity * kPairsBlock : 1];
  int64_t mine = lane_pairs<false, CACHE>(i, lane, N, pos, T, bin_id[i], wrap, xw, order, bin_start, rc2,
                                          self_inter, rcv_limit, 0, snd, rcv, shift, err, bad_pair, buffer);
  // exclusive scan over the lanes (and the total, for the count pass)
  const int64_t inclusive = warp_prefix(mine);
  if (!FILL) {
    if (lane == 31) counts_or_offsets[i] = inclusive;
    return;
  }
  const int64_t out = counts_or_offsets[i] + inclusive - mine;
  if (CACHE && mine <= kLaneCapacity) {
    for (int t = 0; t < int(mine); ++t) {
      const int4 e = buffer[t * kPairsBlock + threadIdx.x];
      const int64_t k = out + t;
      snd[k] = int32_t(i);
      rcv[k] = e.x;
      shift[3 * k] = e.y;
      shift[3 * k + 1] = e.z;
      shift[3 * k + 2] = e.w;
    }
    return;
  }
  // An overflowing lane takes the original unrestricted second pass.
  lane_pairs<true>(i, lane, N, pos, T, bin_id[i], wrap, xw, order, bin_start, rc2, self_inter, rcv_limit,
                   out, snd, rcv, shift, err, bad_pair);
}

// A failed launch: cuda_detail::OutOfMemory for an allocation failure (so callers can back off), else
// cuda_detail::RuntimeError; both are std::runtime_error with the same message as before.
inline void check_launch(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    cuda_detail::throw_cuda_error(e, std::string("neighbour list (") + what + "): " + cudaGetErrorString(e));
}

// Use the input's current device even when the wheels JIT compute_90 PTX.
bool supports_pair_buffer(int64_t n) {
  int device, major, minor;
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
         cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
         minor == 0 && (major == 10 || (major == 8 && n <= 8192));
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
  static_assert(kPairsBlock % 32 == 0);
  constexpr int block = kPairsBlock, rows = block / 32;
  const int64_t grid = (n_atoms + rows - 1) / rows;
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
  if (fill && n_atoms >= 1536 && n_atoms <= 131072 && env_on("TM_NL_FUSE_SMALL") && supports_pair_buffer(n_atoms))
    args(k_nl_pairs<true, true>);
  else if (fill) args(k_nl_pairs<true>);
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

void cuda_nl_row_scan(int64_t n_atoms, uintptr_t counts, uintptr_t perm, uintptr_t row_ptr, uintptr_t status,
                      uintptr_t stream) {
  if (n_atoms <= 0) return;
  k_nl_row_scan<<<1, kSmallBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n_atoms, ptr<const int64_t>(counts), ptr<const int64_t>(perm), ptr<int64_t>(row_ptr), ptr<int64_t>(status));
  check_launch("row offsets");
}

void cuda_nl_rows(int64_t n_atoms, uintptr_t system, uintptr_t tab, uintptr_t bin_id, uintptr_t wrap, uintptr_t xw,
                  uintptr_t order, uintptr_t bin_start, double cutoff, uintptr_t perm, uintptr_t inv, uintptr_t row_ptr,
                  int64_t capacity, uintptr_t snd, uintptr_t rcv, uintptr_t shift1, uintptr_t shift8, uintptr_t err,
                  uintptr_t stream) {
  if (n_atoms <= 0) return;
  k_nl_rows<<<unsigned((n_atoms + 3) / 4), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n_atoms, ptr<const int64_t>(system), ptr<const NlSys>(tab), ptr<const int64_t>(bin_id), ptr<const int32_t>(wrap),
      ptr<const double>(xw), ptr<const int64_t>(order), ptr<const int64_t>(bin_start), cutoff * cutoff,
      ptr<const int64_t>(perm), ptr<const int32_t>(inv), ptr<const int64_t>(row_ptr), capacity, ptr<int32_t>(snd),
      ptr<int32_t>(rcv), ptr<uint8_t>(shift1), ptr<int8_t>(shift8), ptr<int32_t>(err));
  check_launch("rows");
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

void cuda_nl_ghosts(int64_t n, int64_t n_owned, uintptr_t counts, uintptr_t ghosts, uintptr_t stream) {
  if (n <= 0) return;
  k_nl_ghosts<<<unsigned((n + 255) / 256), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n, n_owned, ptr<int64_t>(counts), ptr<int64_t>(ghosts));
  check_launch("ghost counts");
}

void cuda_nl_total(int64_t n, uintptr_t counts, uintptr_t total, uintptr_t stream) {
  const auto st = reinterpret_cast<cudaStream_t>(stream);
  if (cudaMemsetAsync(ptr<void>(total), 0, sizeof(int64_t), st) != cudaSuccess)
    throw std::runtime_error("neighbour list: edge total");
  if (n <= 0) return;
  k_nl_total<<<unsigned(std::min<int64_t>((n + 255) / 256, 1024)), 256, 0, st>>>(n, ptr<const int64_t>(counts),
                                                                                 ptr<unsigned long long>(total));
  check_launch("edge total");
}

void cuda_nl_sort(int64_t n, int64_t bins, uintptr_t bin_id, uintptr_t order, uintptr_t bin_start, uintptr_t stream) {
  if (n <= 0 || n >= INT32_MAX || bins < 1 || bins >= INT32_MAX)
    throw std::invalid_argument("neighbour list: the bin sort needs 1 to 2^31 - 2 atoms and bins");
  const auto st = reinterpret_cast<cudaStream_t>(stream);
  auto ck = [](cudaError_t e, const char* what) {
    if (e != cudaSuccess) cuda_detail::throw_cuda_error(e, std::string(what) + ": " + cudaGetErrorString(e));
  };
  cuda_detail::DeviceBuffer<uint32_t> buf;
  buf.ensure_exact(size_t(n) * 4);
  cub::DoubleBuffer<uint32_t> keys(buf.p, buf.p + n), ids(buf.p + 2 * n, buf.p + 3 * n);
  const unsigned blocks = unsigned((n + 255) / 256);
  k_nl_sort_in<<<blocks, 256, 0, st>>>(n, ptr<const int64_t>(bin_id), keys.Current(), ids.Current());
  check_launch("bin sort");
  int bits = 1;
  while ((int64_t(1) << bits) < bins) ++bits;
  size_t bytes = 0;
  ck(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, ids, int(n), 0, bits, st), "bin sort");
  cuda_detail::DeviceBuffer<char> tmp;
  tmp.ensure_exact(std::max<size_t>(bytes, 1));
  ck(cub::DeviceRadixSort::SortPairs(tmp.p, bytes, keys, ids, int(n), 0, bits, st), "bin sort");
  k_nl_sort_order<<<blocks, 256, 0, st>>>(n, ids.Current(), ptr<int64_t>(order));
  k_nl_sort_starts<<<unsigned((bins + 256) / 256), 256, 0, st>>>(n, bins, keys.Current(), ptr<int64_t>(bin_start));
  check_launch("bin order");
  ck(cudaStreamSynchronize(st), "bin sort");
}

void cuda_nl_scan(int64_t n_atoms, uintptr_t counts, uintptr_t starts, uintptr_t status, uintptr_t stream) {
  if (n_atoms <= 0) return;
  const auto st = reinterpret_cast<cudaStream_t>(stream);
  // A single block is cheaper for short lists. Above 8192, neighbouring
  // threads read adjacent rows and tile offsets need no extra allocation.
  if (n_atoms > 8192 && n_atoms <= kSmallBlock * kSmallBlock) {
    const int tiles = int((n_atoms + kSmallBlock - 1) / kSmallBlock);
    k_nl_local_scan<<<tiles, kSmallBlock, 0, st>>>(n_atoms, ptr<const int64_t>(counts), ptr<int64_t>(starts));
    k_nl_tile_scan<<<1, kSmallBlock, 0, st>>>(tiles, ptr<int64_t>(starts), ptr<int64_t>(status));
    k_nl_add_carry<<<tiles, kSmallBlock, 0, st>>>(n_atoms, ptr<int64_t>(starts));
  } else {
    k_nl_scan<<<1, kSmallBlock, 0, st>>>(n_atoms, ptr<const int64_t>(counts), ptr<int64_t>(starts),
                                        ptr<int64_t>(status));
  }
  check_launch("scan");
}

}  // namespace turbomace
