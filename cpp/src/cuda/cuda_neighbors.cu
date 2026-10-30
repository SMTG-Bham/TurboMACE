// Batched CUDA cell list (see turbomace/cuda_neighbors.hpp).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "turbomace/cuda_neighbors.hpp"

namespace turbomace {
namespace {

__device__ __forceinline__ int floor_div(int a, int n) {
  int q = a / n;
  if ((a % n != 0) && ((a < 0) != (n < 0))) --q;
  return q;
}

// wrap atoms into the cell along periodic axes, remember the integer wrap, and assign a bin
__global__ void k_nl_assign(int64_t N, const double* __restrict__ pos, const int64_t* __restrict__ sys,
                            const NlSys* __restrict__ tab, int64_t* __restrict__ bin_id,
                            int32_t* __restrict__ wrap, double* __restrict__ xw, int32_t* err) {
  const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (i >= N) return;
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

// One warp handles one atom: the lanes share the (2 reach + 1)^3 neighbouring bins round-robin. The
// neighbours of an atom are written lane by lane (lane 0 first), each lane in bin-offset order, so the
// edge order is fixed and does not depend on timing. Visits every neighbouring bin of ``i`` that this
// lane owns and returns how many pairs it found (writing them from ``out`` on if WRITE).
template <bool WRITE>
__device__ int64_t lane_pairs(int64_t i, int lane, int64_t N, const double* __restrict__ pos, const NlSys& T,
                              int64_t bin_i, const int32_t* __restrict__ wrap, const double* __restrict__ xw,
                              const int64_t* __restrict__ order, const int64_t* __restrict__ bin_start,
                              double rc2, bool self_inter, int64_t out, int32_t* __restrict__ snd,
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
    const double sx = q0 * T.cell[0] + q1 * T.cell[3] + q2 * T.cell[6];
    const double sy = q0 * T.cell[1] + q1 * T.cell[4] + q2 * T.cell[7];
    const double sz = q0 * T.cell[2] + q1 * T.cell[5] + q2 * T.cell[8];
    const int64_t cell_id = T.bin_off + (int64_t(l0) * n1 + l1) * n2 + l2;
    for (int64_t t = bin_start[cell_id]; t < bin_start[cell_id + 1]; ++t) {
      const int64_t j = order[t];
      const double dx = xw[3 * j] + sx - xi, dy = xw[3 * j + 1] + sy - yi, dz = xw[3 * j + 2] + sz - zi;
      if (!(dx * dx + dy * dy + dz * dz < rc2)) continue;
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
                           double rc2, bool self_inter, int64_t* __restrict__ counts_or_offsets,
                           int32_t* __restrict__ snd, int32_t* __restrict__ rcv,
                           int32_t* __restrict__ shift, int32_t* err, unsigned long long* bad_pair) {
  const int lane = threadIdx.x & 31;
  const int64_t i = blockIdx.x * int64_t(blockDim.x >> 5) + (threadIdx.x >> 5);
  if (i >= N) return;  // the whole warp leaves together
  const NlSys& T = tab[sys[i]];
  // pass 1: this lane's neighbours
  int64_t mine = lane_pairs<false>(i, lane, N, pos, T, bin_id[i], wrap, xw, order, bin_start, rc2, self_inter,
                                   0, snd, rcv, shift, err, bad_pair);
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
  lane_pairs<true>(i, lane, N, pos, T, bin_id[i], wrap, xw, order, bin_start, rc2, self_inter,
                   counts_or_offsets[i] + inclusive - mine, snd, rcv, shift, err, bad_pair);
}

inline void check_launch(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("neighbour list (") + what + "): " + cudaGetErrorString(e));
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
                   uintptr_t rcv, uintptr_t shift, uintptr_t err, uintptr_t bad_pair, uintptr_t stream) {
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
        ptr<int64_t>(counts_or_offsets), ptr<int32_t>(snd), ptr<int32_t>(rcv), ptr<int32_t>(shift),
        ptr<int32_t>(err), ptr<unsigned long long>(bad_pair));
  };
  if (fill) args(k_nl_pairs<true>);
  else args(k_nl_pairs<false>);
  check_launch("pairs");
}

}  // namespace turbomace
