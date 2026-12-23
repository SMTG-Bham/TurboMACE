// One receiver's edges found from its own neighbourhood of the search's cell list, in the order in which the stored
// list sorted by receiver holds them: by sender, then lane, then bin offset, as the sender's warp emitted them
// (lane_pairs in cuda_neighbors.cu). Shared by the per-tile regeneration (cuda_graph.cu) and the engine's own search
// (cuda_nl_rows).
#pragma once

#include <cstdint>

#include "turbomace/cuda_neighbors.hpp"

namespace turbomace {

constexpr int kRowEdges = 256;  // the most edges of a receiver one warp sorts in shared memory
struct RowEdgesShared {         // one per warp of the block
  unsigned long long key[kRowEdges];
  int32_t snd[kRowEdges], sh[kRowEdges][3];
  int16_t idx[kRowEdges];
  int cnt;
};

// Called by the 32 lanes of a warp for receiver ``j`` (input index) with ``L`` edges, 0 < L <= kRowEdges. The warp
// appends its edges to shared memory in any order (one scan, a shared counter) and bitonic-sorts them by key; the
// keys are unique per receiver, so the result does not depend on the order of the appends. ``put(k, i, sh)`` takes
// the k-th edge's sender (input index) and image indices, each edge on one lane. Returns false, without calling
// ``put``, when the neighbourhood does not hold L edges.
template <class I, class Put>
__device__ __forceinline__ bool row_edges(int64_t j, int64_t L, const NlSys& T, int64_t bin_j,
                                          const int32_t* __restrict__ wrap, const double* __restrict__ xw,
                                          const I* __restrict__ order, const I* __restrict__ bin_start, double rc2,
                                          bool self_inter, RowEdgesShared& s, Put put) {
  const int lane = threadIdx.x & 31;
  if (lane == 0) s.cnt = 0;
  __syncwarp();
  const int nb0 = T.n[0], nb1 = T.n[1], nb2 = T.n[2];
  int64_t lb = bin_j - T.bin_off;
  const int b2 = int(lb % nb2);
  lb /= nb2;
  const int b1 = int(lb % nb1);
  const int b0 = int(lb / nb1);
  const int w0 = 2 * T.reach[0] + 1, w1 = 2 * T.reach[1] + 1, w2 = 2 * T.reach[2] + 1;
  const int64_t n_off = int64_t(w0) * w1 * w2;
  for (int64_t o = lane; o < n_off; o += 32) {
    const int dc = int(o % w2) - T.reach[2];
    const int64_t rest = o / w2;
    const int db = int(rest % w1) - T.reach[1];
    const int da = int(rest / w1) - T.reach[0];
    int q0 = 0, q1 = 0, q2 = 0, l0 = b0 + da, l1 = b1 + db, l2 = b2 + dc;
    if (T.periodic[0]) {
      q0 = l0 >= 0 ? l0 / nb0 : -((-l0 + nb0 - 1) / nb0);
      l0 -= q0 * nb0;
    } else if (l0 < 0 || l0 >= nb0) {
      continue;
    }
    if (T.periodic[1]) {
      q1 = l1 >= 0 ? l1 / nb1 : -((-l1 + nb1 - 1) / nb1);
      l1 -= q1 * nb1;
    } else if (l1 < 0 || l1 >= nb1) {
      continue;
    }
    if (T.periodic[2]) {
      q2 = l2 >= 0 ? l2 / nb2 : -((-l2 + nb2 - 1) / nb2);
      l2 -= q2 * nb2;
    } else if (l2 < 0 || l2 >= nb2) {
      continue;
    }
    // seen from the sender i: offset -(da, db, dc), wrap -(q0, q1, q2)
    const int64_t o_i = (int64_t(-da + T.reach[0]) * w1 + (-db + T.reach[1])) * w2 + (-dc + T.reach[2]);
    const int64_t cell_id = T.bin_off + (int64_t(l0) * nb1 + l1) * nb2 + l2;
    for (int64_t t = bin_start[cell_id]; t < bin_start[cell_id + 1]; ++t) {
      const int64_t i = order[t];
      if (!(nl_pair_r2(T, -q0, -q1, -q2, xw + 3 * j, xw + 3 * i) < rc2)) continue;
      if (j == i && q0 == 0 && q1 == 0 && q2 == 0 && !self_inter) continue;
      const int k = atomicAdd(&s.cnt, 1);
      if (k < kRowEdges) {
        s.key[k] = ((unsigned long long)i << 21) | ((unsigned long long)(o_i & 31) << 16) | (unsigned long long)(o_i >> 5);
        s.snd[k] = int32_t(i);
        s.sh[k][0] = -q0 - wrap[3 * j] + wrap[3 * i];
        s.sh[k][1] = -q1 - wrap[3 * j + 1] + wrap[3 * i + 1];
        s.sh[k][2] = -q2 - wrap[3 * j + 2] + wrap[3 * i + 2];
      }
    }
  }
  __syncwarp();
  if (s.cnt != L) return false;
  int P = 1;
  while (P < L) P <<= 1;
  for (int k = lane; k < P; k += 32) {
    if (k >= L) s.key[k] = ~0ull;
    s.idx[k] = int16_t(k);
  }
  __syncwarp();
  for (int size = 2; size <= P; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int k = lane; k < P; k += 32) {
        const int partner = k ^ stride;
        if (partner > k) {
          const bool up = (k & size) == 0;
          const unsigned long long a = s.key[k], b = s.key[partner];
          if ((a > b) == up) {
            s.key[k] = b;
            s.key[partner] = a;
            const int16_t ti = s.idx[k];
            s.idx[k] = s.idx[partner];
            s.idx[partner] = ti;
          }
        }
      }
      __syncwarp();
    }
  for (int k = lane; k < L; k += 32) {
    const int q = s.idx[k];
    put(k, s.snd[q], s.sh[q]);
  }
  return true;
}

}  // namespace turbomace
