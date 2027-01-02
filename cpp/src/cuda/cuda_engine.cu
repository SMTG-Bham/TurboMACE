// CUDA backend of the TurboMACE engine.
//
// Same op program and semantics as the CPU backend (see engine.hpp). Host-side
// setup (graph sort, spline tables, polynomial coefficients) reuses the CPU
// code and is uploaded once per neighbour-list version / element set.
//
// Kernel layout conventions: one thread block per node (receiver, sender or
// atom), one thread per channel u. Node reductions are gathers; per-system
// reductions are fixed-order block reductions, so results are deterministic.
//
// This file holds the public API, compute (geometry, forces, virial, energies, CUDA-graph capture and replay)
// and the op factory; the other stages are in the files listed in cuda_engine_impl.cuh.

#include "cuda_engine_impl.cuh"
#include "turbomace/cuda_preload.hpp"
#include "cuda_kernels_common.cuh"

namespace turbomace {
namespace TM_NS {
bool embed_reset(CudaEngineImpl& E, COp* op, const double* src, double* dst, int64_t words);

namespace {

// ============================================================================ kernels

// The vector v of edge e from its sender (caller's index s) to its receiver (internal row rint, position pt), and its
// length. A geometry the model cannot take sets the error flag.
__device__ __forceinline__ double geom_vector(int64_t e, int32_t rint, int64_t s, const double pt[3],
                                              const double* __restrict__ pos, const double* __restrict__ shifts,
                                              const int32_t* __restrict__ ishifts, const double* __restrict__ cells,
                                              const int32_t* __restrict__ gsys, const uint8_t* __restrict__ isp,
                                              const int8_t* __restrict__ is8, const int32_t* __restrict__ is32,
                                              const int32_t* __restrict__ edge_perm, int* error, double v[3]) {
  const int64_t ue = edge_perm ? edge_perm[e] : e;
  int invalid = 0;
  for (int k = 0; k < 3; ++k) {
    const double sh = (isp || is8 || is32) ? own_shift(isp, is8, is32, cells, gsys, rint, e, k)
                                    : edge_shift(shifts, ishifts, cells, gsys, rint, ue, k);
    v[k] = pt[k] - pos[3 * s + k] + sh;
    if (!isfinite(v[k]) || !isfinite(sh)) invalid |= 1;
  }
  double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (!isfinite(r2)) invalid |= 1;
  if (v[0] == 0 && v[1] == 0 && v[2] == 0) invalid |= 2;
  else if (r2 == 0) invalid |= 4;
  if (invalid) {
    atomicOr(error, invalid);
    // Keep unchecked asynchronous execution memory-safe (notably spline table indexing).
    // These outputs are invalid; the explicit checker reports the original geometry error.
    v[0] = 1; v[1] = v[2] = 0; r2 = 1;
  }
  return sqrt(r2);
}
// the direction the harmonics are of: v / len, or its (y, z, x) for PolarMACE
__device__ __forceinline__ void geom_unit(const double v[3], double len, int yzx, double uw[3]) {
  const double inv = 1.0 / len;
  const double uv[3] = {v[0] * inv, v[1] * inv, v[2] * inv};
  if (yzx) {
    uw[0] = uv[1], uw[1] = uv[2], uw[2] = uv[0];
  } else {
    uw[0] = uv[0], uw[1] = uv[1], uw[2] = uv[2];
  }
}
// k_geom's per-edge part: vec, r (and rf), and the unit vector (of (y, z, x) for yzx) when the edge is live (not a
// dead skin slot) and Y is computed here
__device__ __forceinline__ bool geom_edge(int64_t e, const double* __restrict__ pos, const double* __restrict__ shifts,
                                          const int32_t* __restrict__ ishifts, const double* __restrict__ cells,
                                          const int32_t* __restrict__ gsys, const uint8_t* __restrict__ isp,
                                          const int8_t* __restrict__ is8, const int32_t* __restrict__ is32,
                                          const int64_t* __restrict__ node_perm, const int32_t* __restrict__ edge_perm,
                                          const int32_t* __restrict__ snd, const int32_t* __restrict__ rcv,
                                          double* vec, double* r, fp* Y, int* error, int yzx, double r_dead, fp* rf,
                                          double uw[3]) {
  const int64_t s = node_perm[snd[e]], t = node_perm[rcv[e]];
  const double pt[3] = {pos[3 * t], pos[3 * t + 1], pos[3 * t + 2]};
  double v[3];
  const double len =
      geom_vector(e, rcv[e], s, pt, pos, shifts, ishifts, cells, gsys, isp, is8, is32, edge_perm, error, v);
  r[e] = len;
  if (rf) rf[e] = fp(len);  // the distance value in the feature precision (k_cvt before, #756)
  if (len >= r_dead) return false;  // a dead skin slot (edge_dead_radius): no op reads its vec or Y row
  for (int k = 0; k < 3; ++k) vec[3 * e + k] = v[k];
  if (!Y) return true;  // harmonics computed per tile instead
  geom_unit(v, len, yzx, uw);
  return true;
}

// Degree three has exactly four float4s per row. Stage them with a
// padding vector after each pair of rows. For an eight-lane transaction
// the four-word bank groups used by the writers are 0,4,1,5,2,6,3,7.
// The readers then copy two consecutive rows per transaction. Each warp
// owns its slice and one ballot tells it which slots are safe to store.
__device__ __forceinline__ void geom_store_vec(bool live, const double u[3], float* Y, int64_t e) {
  __shared__ float4 stage[kGeomThreads / 32][16 * 9];
  const int lane = threadIdx.x & 31;
  float4* w = stage[threadIdx.x >> 5];
  if (live) {
    double y[16];
    sph::eval<double>(3, u[0], u[1], u[2], y);
#pragma unroll
    for (int i = 0; i < 4; ++i) w[4 * lane + lane / 2 + i] = SphVec<float>::make(y + 4 * i);
  }
  const unsigned mask = __ballot_sync(0xffffffffu, live);
  __syncthreads();
#pragma unroll
  for (int i = lane; i < 128; i += 32)
    if ((mask >> (i / 4)) & 1u)
      reinterpret_cast<float4*>(Y)[4 * (e - lane) + i] = w[i + i / 8];
}

// LF: the harmonics' degree when >= 0 (sph_launch_L), else L at run time; ST (TM_GEOM_STAGE, a fixed degree): the warp
// stores its harmonics rows together through shared memory (a template flag: the other instantiations hold none)
template <int LF, bool ST, bool Vec = false>
__global__ void k_geom(int64_t N, int64_t E, const double* __restrict__ pos, const double* __restrict__ shifts,
                       const int32_t* __restrict__ ishifts, const double* __restrict__ cells,
                       const int32_t* __restrict__ gsys, const uint8_t* __restrict__ isp,
                       const int8_t* __restrict__ is8, const int32_t* __restrict__ is32,
                       const int64_t* __restrict__ node_perm, const int32_t* __restrict__ edge_perm,
                       const int32_t* __restrict__ snd, const int32_t* __restrict__ rcv,
                       double* vec, double* r, fp* Y, int L, int nY, int* error, int yzx, double r_dead,
                       fp* rf) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e < N && (!isfinite(pos[3 * e]) || !isfinite(pos[3 * e + 1]) || !isfinite(pos[3 * e + 2])))
    atomicOr(error, 1);
  // (ST: no thread returns before the block barrier of sph_store_warp)
  constexpr int NYF = LF >= 0 ? (LF + 1) * (LF + 1) : 0;
  double uw[3] = {0, 0, 1};
  const bool live = e < E && geom_edge(e, pos, shifts, ishifts, cells, gsys, isp, is8, is32, node_perm, edge_perm,
                                       snd, rcv, vec, r, Y, error, yzx, r_dead, rf, uw);
  if constexpr (LF >= 0 && ST) {
    if (Y && nY == NYF) {  // (uniform)
      if constexpr (Vec)
        geom_store_vec(live, uw, reinterpret_cast<float*>(Y), e);
      else
        sph_store_warp<LF>(live, uw, Y, e);
      return;
    }
  }
  if (!live || !Y) return;
  sph_store<LF>(L, nY, uw, Y + e * nY);
}

// The harmonics of a warp's active edges into consecutive rows of Y: a lane's rank counts the active lanes before it
// and dst is the row of rank 0. The rows of a warp go out together through shared memory, as in sph_store_warp and
// geom_store_vec (Vec: degree three in fp32), without a block barrier: a warp reads only its own part.
template <int LF, bool Vec>
__device__ __forceinline__ void geom_store_ranks(bool active, int rank, int rows, const double u[3], fp* dst) {
  constexpr int NY = (LF + 1) * (LF + 1);
  const int lane = threadIdx.x & 31;
  if constexpr (Vec) {
    static_assert(NY == 16 && sizeof(fp) == 4);
    __shared__ float4 stage[kGeomThreads / 32][16 * 9];
    float4* w = stage[threadIdx.x >> 5];
    if (active) {
      double y[NY];
      sph::eval<double>(LF, u[0], u[1], u[2], y);
#pragma unroll
      for (int i = 0; i < 4; ++i) w[4 * rank + rank / 2 + i] = SphVec<float>::make(y + 4 * i);
    }
    __syncwarp();
#pragma unroll
    for (int i = lane; i < 128; i += 32)
      if (i < 4 * rows) reinterpret_cast<float4*>(dst)[i] = w[i + i / 8];
    __syncwarp();  // (before the next tile's rows)
  } else {
    constexpr int S = NY + 1;
    __shared__ fp stage[kGeomThreads / 32][32 * S];
    fp* w = stage[threadIdx.x >> 5];
    if (active) {
      double y[NY];
      sph::eval<double>(LF, u[0], u[1], u[2], y);
#pragma unroll
      for (int k = 0; k < NY; ++k) w[rank * S + k] = fp(y[k]);
    }
    __syncwarp();
#pragma unroll
    for (int i = lane; i < 32 * NY; i += 32)
      if (i < rows * NY) dst[i] = w[i / NY * S + i % NY];
    __syncwarp();
  }
}

// The first word of receiver n's activity bits, for a row that starts at edge b: 32 edges a word, every row in words
// of its own. All rows together take fewer than E / 32 + N words.
__host__ __device__ inline int64_t row_mask_word(int64_t b, int64_t n) { return b / 32 + n; }

// The state k_geom_rows updates, for a new neighbour list: every edge active and in its own slot.
__global__ void k_rows_begin(int64_t N, int64_t E, int64_t words, const int32_t* __restrict__ snd,
                             const int64_t* __restrict__ row, const int32_t* __restrict__ send_edges,
                             int32_t* __restrict__ row_sender, int32_t* __restrict__ send_slots,
                             int32_t* __restrict__ send_pos, int32_t* __restrict__ mask,
                             int64_t* __restrict__ row_end) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < E) {
    const int32_t e = send_edges[i];
    row_sender[i] = snd[i];
    send_slots[i] = e;
    send_pos[e] = int32_t(i);
  }
  if (i < words) mask[i] = -1;
  if (i < N) row_end[i] = row[i + 1];
}
// The edges of a graph inside r_dead at these positions, into total[0]. total[1] takes the error flag of geom_vector:
// the geometry pass that follows reports errors.
__global__ void k_rows_count(int64_t E, const double* __restrict__ pos, const double* __restrict__ shifts,
                             const int32_t* __restrict__ ishifts, const double* __restrict__ cells,
                             const int32_t* __restrict__ gsys, const uint8_t* __restrict__ isp,
                             const int8_t* __restrict__ is8, const int32_t* __restrict__ is32,
                             const int64_t* __restrict__ node_perm, const int32_t* __restrict__ edge_perm,
                             const int32_t* __restrict__ snd, const int32_t* __restrict__ rcv, double r_dead,
                             unsigned long long* total) {
  unsigned long long n = 0;
  for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < E; e += int64_t(gridDim.x) * blockDim.x) {
    const int64_t t = node_perm[rcv[e]];
    const double pt[3] = {pos[3 * t], pos[3 * t + 1], pos[3 * t + 2]};
    double v[3];
    n += geom_vector(e, rcv[e], node_perm[snd[e]], pt, pos, shifts, ishifts, cells, gsys, isp, is8, is32, edge_perm,
                     reinterpret_cast<int*>(total + 1), v) < r_dead;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) n += __shfl_xor_sync(0xffffffffu, n, o);
  if ((threadIdx.x & 31) == 0 && n) atomicAdd(total, n);
}

// k_geom for a list with a skin (TM_SKIN_ROWS): W warps walk each receiver's edges in list order. An active edge
// (r < r_dead) goes to the row's next free slot from the front, so the slots [row[n], row_end[n]) hold the active edges
// in list order and nothing else reads the row. From one step to the next few edges cross the cutoff, so a slot's
// sender, and an edge's slot in the sender's list, are written only when they change. mask, the last call's activity,
// says which do. The slots a row gives up get the distance r_dead, at which no op reads an edge, for the kernels that
// visit every slot.
template <int W, int LF, bool Vec>
__global__ void __launch_bounds__(kGeomThreads) k_geom_rows(
    int64_t N, const double* __restrict__ pos, const double* __restrict__ shifts, const int32_t* __restrict__ ishifts,
    const double* __restrict__ cells, const int32_t* __restrict__ gsys, const uint8_t* __restrict__ isp,
    const int8_t* __restrict__ is8, const int32_t* __restrict__ is32, const int64_t* __restrict__ node_perm,
    const int32_t* __restrict__ edge_perm, const int32_t* __restrict__ snd, const int64_t* __restrict__ row,
    const int32_t* __restrict__ send_pos, double* vec, double* r, fp* Y, int L, int nY, int* error, int yzx,
    double r_dead, fp* rf, int32_t* row_sender, int32_t* send_slots, int32_t* mask, int64_t* row_end, int32_t null) {
  static_assert(kGeomThreads == 128 && (W == 1 || W == 4));
  __shared__ int counts[2][W];
  const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) % W;
  const int64_t n = int64_t(blockIdx.x) * (4 / W) + (W == 1 ? threadIdx.x >> 5 : 0);
  if (n >= N) return;
  const int64_t t = node_perm[n];
  const double pt[3] = {pos[3 * t], pos[3 * t + 1], pos[3 * t + 2]};
  if (!lane && !warp && (!isfinite(pt[0]) || !isfinite(pt[1]) || !isfinite(pt[2]))) atomicOr(error, 1);
  const int b = int(row[n]), end = int(row[n + 1]);
  int32_t* const words = mask + row_mask_word(b, n);
  const unsigned below = (1u << lane) - 1;
  int front = b, last = b;  // the next free slot, now and in the last call
  for (int first = b, tile = 0; first < end; first += 32 * W, ++tile) {
    const int e = first + 32 * warp + lane;
    double v[3] = {1, 0, 0}, u[3] = {0, 0, 1}, len = 1;
    int32_t s = 0;
    bool active = false, was = false;
    if (e < end) {
      s = snd[e];
      len = geom_vector(e, int32_t(n), node_perm[s], pt, pos, shifts, ishifts, cells, gsys, isp, is8, is32, edge_perm,
                        error, v);
      active = len < r_dead;
      was = (unsigned(words[tile * W + warp]) >> lane) & 1u;
    }
    const unsigned now = __ballot_sync(0xffffffffu, active), old = __ballot_sync(0xffffffffu, was);
    const int rows = __popc(now);
    int slot = front, slot_old = last;  // the first slot of this warp's edges
    if constexpr (W == 1) {
      front += rows;
      last += __popc(old);
    } else {
      // (two copies: a warp may reach the next tile before another has read this one)
      int* const c = counts[tile & 1];
      if (!lane) c[warp] = rows | __popc(old) << 16;
      __syncthreads();
#pragma unroll
      for (int w = 0; w < W; ++w) {
        if (w < warp) {
          slot += c[w] & 0xffff;
          slot_old += c[w] >> 16;
        }
        front += c[w] & 0xffff;
        last += c[w] >> 16;
      }
    }
    if (!lane && now != old) words[tile * W + warp] = int32_t(now);
    const int rank = __popc(now & below), p = slot + rank;
    if (active) {
      r[p] = len;
      rf[p] = fp(len);
#pragma unroll
      for (int k = 0; k < 3; ++k) vec[3 * int64_t(p) + k] = v[k];
      geom_unit(v, len, yzx, u);
    }
    if (active ? !was || p != slot_old + __popc(old & below) : was) {
      if (active) row_sender[p] = s;
      send_slots[send_pos[e]] = active ? p : null;
    }
    if (!Y) continue;  // harmonics computed per block of receivers instead
    if constexpr (LF >= 0)
      geom_store_ranks<LF, Vec>(active, rank, rows, u, Y + int64_t(slot) * nY);
    else if (active)
      sph_store<LF>(L, nY, u, Y + int64_t(p) * nY);
  }
  for (int p = front + 32 * warp + lane; p < last; p += 32 * W) r[p] = r_dead;
  if (!lane && !warp && front != last) row_end[n] = front;
}

// A block owns one receiver. Locate the first convolution's spline row
// while each edge's distance is still live. Match k_conv_loc's stable
// order, including inactive skin edges, and keep long lists unsorted.
using GeomPair = std::conditional_t<sizeof(fp) == 4, float2, double2>;
__global__ void k_geom_loc(const double* pos, const double* shifts, const int32_t* ishifts, const double* cells,
                           const int32_t* gsys, const uint8_t* isp, const int8_t* is8, const int32_t* is32,
                           const int64_t* node_perm, const int32_t* edge_perm, const int32_t* snd, const int32_t* rcv,
                           double* vec, double* r, fp* Y, int* error, int yzx, double r_dead, fp* rf, DSpline sp,
                           const int64_t* row, const int32_t* species, int32_t* lq, GeomPair* lt,
                           int32_t* ord, int64_t os, GeomPair* ot) {
  constexpr int max_order = 256;
  static_assert(kGeomThreads == 128);
  __shared__ __align__(16) unsigned keys[max_order];
  const int i = threadIdx.x;
  const int64_t n = blockIdx.x, b = row[n], end = row[n + 1], d = end - b;
  if (!i && (!isfinite(pos[3 * n]) || !isfinite(pos[3 * n + 1]) || !isfinite(pos[3 * n + 2]))) atomicOr(error, 1);
  auto emit = [&](int64_t e, int32_t q, GeomPair t) {
    int64_t p = e;
    if (d <= max_order) {
      const uint4* cols = reinterpret_cast<const uint4*>(keys);
      const unsigned key = keys[e - b];
      int rank = 0;
      for (int j = 0; j < (d + 3) / 4; ++j) {
        const uint4 k = cols[j];
        rank += (k.x < key) + (k.y < key) + (k.z < key) + (k.w < key);
      }
      p = b + rank;
    }
    ord[p] = int32_t(e);
    ord[p + os] = snd[e];
    ord[p + 2 * os] = q;
    ot[p] = t;
  };
  for (int64_t first = b; first < end; first += blockDim.x) {
    const int64_t e = first + i;
    double u[3] = {0, 0, 1};
    const bool live = e < end && geom_edge(e, pos, shifts, ishifts, cells, gsys, isp, is8, is32, node_perm, edge_perm,
                                           snd, rcv, vec, r, Y, error, yzx, r_dead, rf, u);
    long long q = -1;
    fp t = 0, ih = 0;
    if (e < end) {
      if (!sp.locate_q(species[snd[e]], species[n], r[e], q, t, ih)) q = -1;
      lq[e] = int32_t(q);
      lt[e] = GeomPair{t, ih};
    }
    if (ord && d <= max_order) keys[e - b] = (q < 0 ? 0xffffffu : unsigned(q)) << 8 | unsigned(e - b);
    // Inactive lanes pad the rank comparisons with inactive keys, in
    // increasing order past the last real edge. The harmonic store has
    // a block barrier after all keys for this tile have been written.
    sph_store_warp<3>(live, u, Y, e);
    if (d <= blockDim.x) {
      if (ord && e < end) emit(e, int32_t(q), GeomPair{t, ih});
      return;
    }
    __syncthreads();
  }
  if (ord)
    for (int64_t e = b + i; e < end; e += blockDim.x) emit(e, lq[e], lt[e]);
}

// Shared angular contraction; callers retain their radial term and add/set policy. yzx: the harmonics are of
// (y, z, x) (PolarMACE), their gradient mapped back to (x, y, z)
template <int LF>
__device__ __forceinline__ void add_angular_dvec(int L, int nY, const double u[3], double inv_r,
                                                const fp* gY, double out[3], int yzx) {
  if (yzx) {
    const double up[3] = {u[1], u[2], u[0]};
    double o[3] = {0, 0, 0};
    sph_dvec<LF>(L, nY, up, inv_r, gY, o);
    out[1] += o[0];
    out[2] += o[1];
    out[0] += o[2];
  } else {
    sph_dvec<LF>(L, nY, u, inv_r, gY, out);
  }
}

// dE/dvec of the tile's edges (row e - e0) from its dE/dY and dE/dr: the per-edge arithmetic of k_dvec. add: to what a
// conv has added there itself (tile_dv), gY null when no other op wrote dE/dY, nY 4 its compact rows (dvec_edge)
template <int LF>
__global__ void k_tile_dvec(int64_t n, const double* __restrict__ vec, const double* __restrict__ r,
                            const fp* __restrict__ gY, const fp* __restrict__ gr, double* dvec, int L, int nY,
                            int yzx, int add) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double out[3] = {0, 0, 0};
  if (r[i] > 0) {
    double u[3];
    edge_unit(vec, r, i, u);
    if (L == 3 && nY == 4 && gY) {
      const fp* row = gY + 4 * i;
      cuda_detail::sph_dvec_g<1, double>(u[0], u[1], u[2], 1.0 / r[i], row, double(gr[i]) + double(row[0]), out);
    } else {
      if (gY) add_angular_dvec<LF>(L, nY, u, 1.0 / r[i], gY + i * nY, out, yzx);
      for (int k = 0; k < 3; ++k) out[k] += gr[i] * u[k];
    }
  }
  for (int k = 0; k < 3; ++k) dvec[3 * i + k] = add ? dvec[3 * i + k] + out[k] : out[k];
}
// receivers of the tile: f[n] -= sum of dE/dvec over its edges, w[n] += sum vec (x) dE/dvec (fixed order)
__global__ void k_tile_recv_forces(int64_t nt, int64_t n0, const int64_t* __restrict__ row_ptr, int64_t e0,
                                   const double* __restrict__ vec, const double* __restrict__ dvec, double* f,
                                   double* w, bool set_w, const int64_t* __restrict__ fperm) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= nt) return;
  const int64_t n = n0 + j;
  double fs[3] = {0, 0, 0}, W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t e = row_ptr[n]; e < row_ptr[n + 1]; ++e) {
    const int64_t i = e - e0;
    for (int a = 0; a < 3; ++a) {
      fs[a] += dvec[3 * i + a];
      for (int b = 0; b < 3; ++b) W[3 * a + b] += vec[3 * i + a] * dvec[3 * i + b];
    }
  }
  const int64_t m = fperm ? fperm[n] : n;  // fperm: straight into the caller's forces (user order, W1)
  for (int a = 0; a < 3; ++a) f[3 * m + a] -= fs[a];
  // Per-system reduction consumes this tile only. Keep its pointer within the allocation.
  double* const row = w + 9 * (set_w ? j : n);
  for (int k = 0; k < 9; ++k) row[k] = (set_w ? 0.0 : row[k]) + W[k];
}
// senders of the tile's edges: f[s] += sum of dE/dvec over its edges into the tile (fixed order)
__global__ void k_tile_send_forces(int64_t ns, const int32_t* __restrict__ snodes, const int64_t* __restrict__ sptr,
                                   const int32_t* __restrict__ sedges, int64_t e0, const double* __restrict__ dvec,
                                   double* f, const int64_t* __restrict__ fperm) {
  const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= ns) return;
  double fs[3] = {0, 0, 0};
  for (int64_t q = sptr[b]; q < sptr[b + 1]; ++q) {
    const int64_t i = sedges[q] - e0;
    for (int a = 0; a < 3; ++a) fs[a] += dvec[3 * i + a];
  }
  const int64_t s = fperm ? fperm[snodes[b]] : snodes[b];
  for (int a = 0; a < 3; ++a) f[3 * s + a] += fs[a];
}
// the same without sender lists (tile_ga): every edge of the tile adds to its sender atomically
__global__ void k_tile_send_forces_atomic(int64_t ne, const int32_t* __restrict__ sender, const double* __restrict__ dvec,
                                          double* f, const int64_t* __restrict__ fperm) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= ne) return;
  const double d[3] = {dvec[3 * i], dvec[3 * i + 1], dvec[3 * i + 2]};
  if (d[0] == 0.0 && d[1] == 0.0 && d[2] == 0.0) return;  // (an edge of the skin)
  const int64_t s = fperm ? fperm[sender[i]] : sender[i];
  for (int a = 0; a < 3; ++a) atomicAdd(f + 3 * s + a, d[a]);
}
// Per-atom virial (set_atom_virial_output): half of each edge's symmetrised vec (x) dE/dvec to each end, summed
// per atom in a fixed order (its receiver edges, then its sender edges)
__device__ __forceinline__ void add_half_sym(double* W, const double* v, const double* g) {
  for (int a = 0; a < 3; ++a)
    for (int b = a; b < 3; ++b) {  // each pair once: nvcc contracts to FMA, and the two orders would round apart
      const double w = 0.25 * (v[a] * g[b] + v[b] * g[a]);
      W[3 * a + b] += w;
      if (b != a) W[3 * b + a] += w;
    }
}
// graph-sized geometry: straight into the caller's atom order
__global__ void k_atom_virial(int64_t N, RowRange rows, const int64_t* __restrict__ send_ptr,
                              const int32_t* __restrict__ send_edges, const int64_t* __restrict__ node_perm,
                              const double* __restrict__ vec, const double* __restrict__ gvec, double* out) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= N) return;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t e = rows.begin[j], last = rows.end[j]; e < last; ++e) add_half_sym(W, vec + 3 * e, gvec + 3 * e);
  for (int64_t q = send_ptr[j]; q < send_ptr[j + 1]; ++q) {
    const int64_t e = send_edges[q];
    add_half_sym(W, vec + 3 * e, gvec + 3 * e);
  }
  const int64_t u = node_perm[j];
  for (int k = 0; k < 9; ++k) out[9 * u + k] = W[k];
}
// per-tile geometry: the tile's receivers' halves (row e - e0 of the tile buffers) into w (internal order)
__global__ void k_tile_atom_virial_recv(int64_t nt, int64_t n0, const int64_t* __restrict__ row_ptr, int64_t e0,
                                        const double* __restrict__ vec, const double* __restrict__ dvec, double* w) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= nt) return;
  const int64_t n = n0 + j;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t e = row_ptr[n]; e < row_ptr[n + 1]; ++e) add_half_sym(W, vec + 3 * (e - e0), dvec + 3 * (e - e0));
  for (int k = 0; k < 9; ++k) w[9 * n + k] += W[k];
}
// and its senders' halves (the edge ids as k_tile_send_forces reads them)
__global__ void k_tile_atom_virial_send(int64_t ns, const int32_t* __restrict__ snodes, const int64_t* __restrict__ sptr,
                                        const int32_t* __restrict__ sedges, int64_t e0, const double* __restrict__ vec,
                                        const double* __restrict__ dvec, double* w) {
  const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= ns) return;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t q = sptr[b]; q < sptr[b + 1]; ++q) {
    const int64_t i = sedges[q] - e0;
    add_half_sym(W, vec + 3 * i, dvec + 3 * i);
  }
  const int64_t s = snodes[b];
  for (int k = 0; k < 9; ++k) w[9 * s + k] += W[k];
}
// the same without sender lists (tile_ga)
__global__ void k_tile_atom_virial_atomic(int64_t ne, const int32_t* __restrict__ sender, const double* __restrict__ vec,
                                          const double* __restrict__ dvec, double* w) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= ne) return;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  add_half_sym(W, vec + 3 * i, dvec + 3 * i);
  for (int k = 0; k < 9; ++k) atomicAdd(w + 9 * int64_t(sender[i]) + k, W[k]);
}
__global__ void k_scatter9(int64_t N, const int64_t* __restrict__ perm, const double* __restrict__ w, double* out) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= N) return;
  const int64_t u = perm[j];
  for (int k = 0; k < 9; ++k) out[9 * u + k] = w[9 * j + k];
}
// internal-order forces to user order
__global__ void k_scatter3(int64_t N, const int64_t* __restrict__ perm, const double* __restrict__ f, double* out) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= N) return;
  const int64_t u = perm[j];
  for (int a = 0; a < 3; ++a) out[3 * u + a] = f[3 * j + a];
}

// engine-owned image indices packed into one byte per edge when every component is in [-1, 1]
__global__ void k_own_shifts_packed(int64_t n, const int32_t* __restrict__ edge_perm, const int32_t* __restrict__ src,
                                    uint8_t* o, int* wide) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const int64_t ue = edge_perm[e];
  const int32_t a = src[3 * ue], b = src[3 * ue + 1], c = src[3 * ue + 2];
  if (a < -1 || a > 1 || b < -1 || b > 1 || c < -1 || c > 1) {
    if (wide) atomicOr(wide, 1);  // (null: the width is known from the graph check)
  } else
    o[e] = uint8_t((a + 1) * 9 + (b + 1) * 3 + (c + 1));
}

// engine-owned image indices in internal edge order; flags an index that does not fit int8
__global__ void k_own_shifts(int64_t n, const int32_t* __restrict__ edge_perm, const int32_t* __restrict__ src,
                             int8_t* o8, int32_t* o32, int* wide) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const int64_t ue = edge_perm[e];
  for (int k = 0; k < 3; ++k) {
    const int32_t v = src[3 * ue + k];
    if (o32) o32[3 * e + k] = v;
    else if (v < -127 || v > 127) {
      if (wide) atomicOr(wide, 1);
    } else
      o8[3 * e + k] = int8_t(v);
  }
}

// add dE/dY of edges [e0, e0 + n) (tile buffer, row e - e0) to dE/dvec
template <int LF>
__global__ void k_dvec_add(int64_t e0, int64_t n, const double* __restrict__ vec, const double* __restrict__ r,
                           const fp* __restrict__ gY, double* gvec, int L, int nY, int yzx) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t e = e0 + i;
  if (!(r[e] > 0)) return;
  double u[3];
  double out[3] = {0, 0, 0};
  edge_unit(vec, r, e, u);
  add_angular_dvec<LF>(L, nY, u, 1.0 / r[e], gY + i * nY, out, yzx);
  for (int k = 0; k < 3; ++k) gvec[3 * e + k] += out[k];
}

// gY == nullptr: dE/dY was already added to gvec per tile; add only the dE/dr part. yzx: harmonics of
// (y, z, x) (PolarMACE), their gradient mapped back to (x, y, z). Dead skin slots (r >= r_dead, set gY only): their
// dE/dY and dE/dr are zero, so is dE/dvec, written without reading the rows (their vec is stale)
// one edge of k_dvec; returns false for a dead slot (its dE/dvec written as zero)
template <int LF, bool Store = true>
__device__ __forceinline__ bool dvec_edge(int64_t e, const double* __restrict__ vec, const double* __restrict__ r,
                                          const fp* __restrict__ gY, const fp* __restrict__ gr, double* gvec, int L,
                                          int nY, int yzx, double r_dead, double out[3], bool acc = false) {
  out[0] = out[1] = out[2] = 0;
  if (gY && r[e] >= r_dead) {
    if (Store && !acc)
      for (int k = 0; k < 3; ++k) gvec[3 * e + k] = 0;
    return false;
  }
  if (r[e] > 0) {
    double u[3];
    edge_unit(vec, r, e, u);
    if (L == 3 && nY == 4 && gY) {
      // The joint receiver has already pulled back to Y[1:4]. Its radial
      // part shares the compact row. Other radial terms still live in gr.
      const fp* row = gY + 4 * e;
      cuda_detail::sph_dvec_g<1, double>(u[0], u[1], u[2], 1.0 / r[e], row, double(gr[e]) + double(row[0]), out);
    } else if ((LF < 0 ? L : LF) == 3 && nY == 16 && gY && !yzx && (reinterpret_cast<uintptr_t>(gY) & 15) == 0) {
      // TM_SPH_FIXL controls specialization only. Project the polynomial sum
      // once in both kernels. Projecting each harmonic rounds differently.
      fp g[16];
      if constexpr (sizeof(fp) == 4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float4 q = reinterpret_cast<const float4*>(gY + 16 * e)[j];
          g[4 * j] = q.x;
          g[4 * j + 1] = q.y;
          g[4 * j + 2] = q.z;
          g[4 * j + 3] = q.w;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const double2 q = reinterpret_cast<const double2*>(gY + 16 * e)[j];
          g[2 * j] = q.x;
          g[2 * j + 1] = q.y;
        }
      }
      cuda_detail::sph_dvec_g<3, double>(u[0], u[1], u[2], 1.0 / r[e], g, double(gr[e]), out);
    } else {
      if (gY) add_angular_dvec<LF>(L, nY, u, 1.0 / r[e], gY + e * nY, out, yzx);
      for (int k = 0; k < 3; ++k) out[k] += gr[e] * u[k];
    }
  }
  if constexpr (Store)
    for (int k = 0; k < 3; ++k) gvec[3 * e + k] = gY && !acc ? out[k] : gvec[3 * e + k] + out[k];
  return true;
}
// acc (TM_CONV_BWD_FUSE): dE/dvec holds the fused convs' part; the rows' part is added to it
template <int LF>
__global__ void k_dvec(int64_t E, const double* __restrict__ vec, const double* __restrict__ r,
                       const fp* __restrict__ gY, const fp* __restrict__ gr, double* gvec,
                       int L, int nY, int yzx, double r_dead, int acc) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  double out[3];
  dvec_edge<LF>(e, vec, r, gY, gr, gvec, L, nY, yzx, r_dead, out, acc != 0);
}

__global__ void k_forces(int64_t N, RowRange rows,
                         const int64_t* __restrict__ send_ptr, const int32_t* __restrict__ send_edges,
                         const int64_t* __restrict__ node_perm, const double* __restrict__ gvec,
                         double* forces, const double* __restrict__ gpos) {
  // one thread per (node, component) (W3 small systems: few threads, each a long serial chain of loads): the same
  // additions in the same order as one thread per node, so the same bits, with the loads of 8 edges issued before
  // their adds
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= 3 * N) return;
  const int64_t j = i / 3;
  const int k = int(i % 3);
  constexpr int B = 8;
  double f = 0;
  const int64_t r1 = rows.end[j];
  int64_t e = rows.begin[j];
  for (; e + B <= r1; e += B) {
    double v[B];
#pragma unroll
    for (int b = 0; b < B; ++b) v[b] = gvec[3 * (e + b) + k];
#pragma unroll
    for (int b = 0; b < B; ++b) f -= v[b];
  }
  for (; e < r1; ++e) f -= gvec[3 * e + k];
  const int64_t s1 = send_ptr[j + 1];
  int64_t q = send_ptr[j];
  for (; q + B <= s1; q += B) {
    int32_t ix[B];
    double v[B];
#pragma unroll
    for (int b = 0; b < B; ++b) ix[b] = send_edges[q + b];
#pragma unroll
    for (int b = 0; b < B; ++b) v[b] = gvec[3 * int64_t(ix[b]) + k];
#pragma unroll
    for (int b = 0; b < B; ++b) f += v[b];
  }
  for (; q < s1; ++q) f += gvec[3 * int64_t(send_edges[q]) + k];
  if (gpos) f -= gpos[3 * j + k];  // long-range ops' dE/dpos (internal order)
  forces[3 * node_perm[j] + k] = f;
}

// fixed-order block reduction of NV values per thread into shared memory
template <int NV>
__device__ void block_reduce(double (&v)[NV], double* sh) {
  const int t = threadIdx.x, B = blockDim.x;
  for (int k = 0; k < NV; ++k) sh[k * B + t] = v[k];
  __syncthreads();
  for (int s = B / 2; s > 0; s >>= 1) {
    if (t < s)
      for (int k = 0; k < NV; ++k) sh[k * B + t] += sh[k * B + t + s];
    __syncthreads();
  }
  for (int k = 0; k < NV; ++k) v[k] = sh[k * B];
}
// Both virial grids launch 128 threads and only thread zero uses the result.
// Assign components to warps and keep the original stride-64 to stride-1 tree.
__device__ __forceinline__ void reduce_virial(double (&v)[9], double* sh) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 1000)
  const int t = threadIdx.x, lane = t & 31;
#pragma unroll
  for (int k = 0; k < 9; ++k) sh[k * 128 + t] = v[k];
  __syncthreads();
  for (int k = t >> 5; k < 9; k += 4) {
    double* row = sh + k * 128;
    double x = (row[lane] + row[lane + 64]) + (row[lane + 32] + row[lane + 96]);
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
      x += __shfl_down_sync(0xffffffffu, x, delta);
    if (lane == 0) row[0] = x;
  }
  __syncthreads();
  if (!t)
    for (int k = 0; k < 9; ++k) v[k] = sh[k * 128];
#else
  block_reduce<9>(v, sh);
#endif
}
// k_dvec and the virial of a graph of one system (TM_DVEC_VIR, #756): each thread also sums vec (x) dE/dvec over its
// edges (a grid-stride partition fixed by the edge count: at most kDvecVirBlocks blocks), the block's threads in
// block_reduce's order into part[block], and the block that finishes last sums the blocks' partials (a fixed
// partition and order again) and symmetrises, resetting the counter fin for the next call. k_sys_virial_part and
// k_sys_virial_fin read vec and dE/dvec back in another order: the virial changes at rounding level, run to run it
// is the same; dE/dvec (and so the forces) has the same bits.
constexpr int kDvecVirBlocks = 2048;
// k_dvec_vir's work as block b of nb (k_dvec_vir_forces hands the blocks out by ticket)
template <int LF, bool Short = false, bool Defer = false>
__device__ __forceinline__ void dvec_vir_block(unsigned b, unsigned nb, int64_t E, const double* __restrict__ vec,
                                               const double* __restrict__ r, const fp* __restrict__ gY,
                                               const fp* __restrict__ gr, double* gvec, int L, int nY, int yzx,
                                               double r_dead, double* part, unsigned* fin, double* virial, int acc,
                                               double* sh, unsigned* done) {
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t e = int64_t(b) * blockDim.x + threadIdx.x; e < E; e += int64_t(nb) * blockDim.x) {
    double out[3];
    if (acc && r[e] >= r_dead) continue;  // (a dead slot: its dE/dvec stays zero)
    if (!dvec_edge<LF>(e, vec, r, gY, gr, gvec, L, nY, yzx, r_dead, out, acc != 0)) continue;
    if (acc)  // (the whole dE/dvec: the fused convs' part with the rows')
      for (int k = 0; k < 3; ++k) out[k] = gvec[3 * e + k];
    for (int a = 0; a < 3; ++a) {
      const double x = vec[3 * e + a];
      for (int c = 0; c < 3; ++c) W[3 * a + c] += x * out[c];
    }
  }
  reduce_virial(W, sh);
  if constexpr (Defer) {
    // The following force launch consumes each component in block order.
    if (threadIdx.x == 0)
      for (int k = 0; k < 9; ++k) part[k * nb + b] = W[k];
    return;
  }
  if (threadIdx.x == 0)
    for (int k = 0; k < 9; ++k) part[9 * int64_t(b) + k] = W[k];
  __shared__ bool last;
  __threadfence();  // this block's partials (and dE/dvec) before its count
  if (done) {       // (k_dvec_vir_forces: every thread's dE/dvec before the count the force blocks wait for)
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(done, 1u);
  }
  if (threadIdx.x == 0) last = atomicAdd(fin, 1u) == nb - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const volatile double* q = part;  // (other blocks' partials: volatile, past every cache)
  if constexpr (Short) {
    // At most 32 partials. Omit the stride-64 and stride-32 additions
    // of zero and perform the same lower strides within one warp.
    const unsigned lane = threadIdx.x;
    if (lane < 32) {
      double v[9];
#pragma unroll
      for (int k = 0; k < 9; ++k) v[k] = lane < nb ? q[9 * lane + k] : 0;
#pragma unroll
      for (int d = 16; d; d >>= 1)
        for (int k = 0; k < 9; ++k) v[k] += __shfl_down_sync(0xffffffffu, v[k], d);
      if (!lane) {
        for (int a = 0; a < 3; ++a)
          for (int c = 0; c < 3; ++c) virial[3 * a + c] = 0.5 * (v[3 * a + c] + v[3 * c + a]);
        *fin = 0;
      }
    }
    return;
  }
  double V[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int c = threadIdx.x; c < int(nb); c += blockDim.x)
    for (int k = 0; k < 9; ++k) V[k] += q[9 * c + k];
  reduce_virial(V, sh);
  if (threadIdx.x == 0) {
    for (int a = 0; a < 3; ++a)
      for (int c = 0; c < 3; ++c) virial[3 * a + c] = 0.5 * (V[3 * a + c] + V[3 * c + a]);
    *fin = 0;
  }
}
template <int LF, bool Defer = false>
__global__ void __launch_bounds__(128) k_dvec_vir(int64_t E, const double* __restrict__ vec,
                                                  const double* __restrict__ r, const fp* __restrict__ gY,
                                                  const fp* __restrict__ gr, double* gvec, int L, int nY, int yzx,
                                                  double r_dead, double* part, unsigned* fin, double* virial,
                                                  int acc) {
  extern __shared__ double sh[];
  dvec_vir_block<LF, false, Defer>(blockIdx.x, gridDim.x, E, vec, r, gY, gr, gvec, L, nY, yzx, r_dead, part, fin, virial, acc, sh,
                     nullptr);
}
// Prefetch only immutable topology while the derivative blocks are still
// running. The three rounds cover 96 edges per row. Longer rows continue
// with the usual stride, independently for the sender and receiver lists.
struct ForceRow {
  static constexpr int rounds = 3;
  int64_t r0, r1, s0, s1, atom;
  int32_t edge[rounds];

  __device__ __forceinline__ void prepare(int64_t j, RowRange rows, const int64_t* send,
                                          const int32_t* ids, const int64_t* perm) {
    const int lane = threadIdx.x & 31;
    r0 = rows.begin[j] + lane;
    r1 = rows.end[j];
    s0 = send[j] + lane;
    s1 = send[j + 1];
    atom = perm[j];
#pragma unroll
    for (int i = 0; i < rounds; ++i) edge[i] = s0 + 32 * i < s1 ? ids[s0 + 32 * i] : -1;
  }

  template <typename T>
  __device__ __forceinline__ void gather(const int32_t* ids, const T* gv, double* forces) const {
    double fr[3] = {}, fs[3] = {};
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
      const int64_t e = r0 + 32 * i;
      if (e < r1)
        for (int k = 0; k < 3; ++k) fr[k] += gv[3 * e + k];
      if (edge[i] >= 0)
        for (int k = 0; k < 3; ++k) fs[k] += gv[3 * int64_t(edge[i]) + k];
    }
    for (int64_t e = r0 + 32 * rounds; e < r1; e += 32)
      for (int k = 0; k < 3; ++k) fr[k] += gv[3 * e + k];
    for (int64_t q = s0 + 32 * rounds; q < s1; q += 32) {
      const int64_t e = ids[q];
      for (int k = 0; k < 3; ++k) fs[k] += gv[3 * e + k];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      for (int k = 0; k < 3; ++k) {
        fr[k] += __shfl_xor_sync(0xffffffffu, fr[k], o);
        fs[k] += __shfl_xor_sync(0xffffffffu, fs[k], o);
      }
    const int lane = threadIdx.x & 31;
    if (lane < 3)
      forces[3 * atom + lane] = lane == 0 ? fs[0] - fr[0] : lane == 1 ? fs[1] - fr[1] : fs[2] - fr[2];
  }
};

// TM_TAIL_FUSE (#746): k_dvec_vir and the forces (k_forces_virial_small's warp per node) in one launch. Blocks take
// tickets in the order they start: the first nb do k_dvec_vir's blocks (which never wait), the others the forces,
// four nodes each, once every dE/dvec block has counted itself done (cnt[1]); so a waiting block only waits on blocks
// already running. The same arithmetic in the same order as the two kernels: the same bits. cnt: [0] the tickets,
// [1] the dE/dvec blocks done, [2] the force blocks done (the last one resets the three for the next call).
template <int LF, bool Prefetch = false>
__global__ void __launch_bounds__(128) k_dvec_vir_forces(
    int64_t E, const double* __restrict__ vec, const double* __restrict__ r, const fp* __restrict__ gY,
    const fp* __restrict__ gr, double* gvec, int L, int nY, int yzx, double r_dead, double* part, unsigned* fin,
    double* virial, int acc, unsigned nb, unsigned* cnt, int64_t N, RowRange rows,
    const int64_t* __restrict__ send_ptr, const int32_t* __restrict__ send_edges,
    const int64_t* __restrict__ node_perm, double* forces) {
  extern __shared__ double sh[];
  __shared__ unsigned tk;
  if (threadIdx.x == 0) tk = atomicAdd(&cnt[0], 1u);
  __syncthreads();
  const unsigned b = tk;
  if (b < nb) {
    dvec_vir_block<LF>(b, nb, E, vec, r, gY, gr, gvec, L, nY, yzx, r_dead, part, fin, virial, acc, sh, &cnt[1]);
    return;
  }
  const int64_t j = int64_t(b - nb) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  ForceRow row;
  if constexpr (Prefetch)
    if (j < N) row.prepare(j, rows, send_ptr, send_edges, node_perm);
  if (threadIdx.x == 0)
    while (*reinterpret_cast<volatile unsigned*>(&cnt[1]) < nb) {
    }
  __syncthreads();
  __threadfence();
  const volatile double* gv = gvec;  // (written by other blocks in this launch: past the L1)
  const int lane = threadIdx.x & 31;
  if constexpr (Prefetch) {
    if (j < N) row.gather(send_edges, gv, forces);
  } else if (j < N) {
    double fr[3] = {0, 0, 0}, fs[3] = {0, 0, 0};
    for (int64_t e = rows.begin[j] + lane, e1 = rows.end[j]; e < e1; e += 32)
      for (int k = 0; k < 3; ++k) fr[k] += gv[3 * e + k];
    for (int64_t q = send_ptr[j] + lane, q1 = send_ptr[j + 1]; q < q1; q += 32) {
      const int64_t e = send_edges[q];
      for (int k = 0; k < 3; ++k) fs[k] += gv[3 * e + k];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      for (int k = 0; k < 3; ++k) {
        fr[k] += __shfl_xor_sync(0xffffffffu, fr[k], o);
        fs[k] += __shfl_xor_sync(0xffffffffu, fs[k], o);
      }
    if (lane < 3)
      forces[3 * node_perm[j] + lane] = (lane == 0 ? fs[0] - fr[0] : lane == 1 ? fs[1] - fr[1] : fs[2] - fr[2]);
  }
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(&cnt[2], 1u) == unsigned(gridDim.x) - nb - 1) {
    cnt[0] = 0;
    cnt[1] = 0;
    cnt[2] = 0;
  }
}

// For short degree-three graphs use otherwise idle threads to re-evaluate
// the edge derivative in each force row. The first blocks retain the virial
// tree and sole ownership of gvec. The force blocks never read that buffer
// and can finish in parallel with the last block of the virial reduction.
__global__ void __launch_bounds__(128) k_dvec_rows(
    int64_t E, const double* __restrict__ vec, const double* __restrict__ r, const fp* __restrict__ gY,
    const fp* __restrict__ gr, double* gvec, double r_dead, double* part, unsigned* fin,
    double* virial, unsigned nb, RowRange rows,
    const int64_t* __restrict__ send_ptr, const int32_t* __restrict__ send_edges,
    const int64_t* __restrict__ node_perm, double* forces) {
  extern __shared__ double sh[];
  if (blockIdx.x < nb) {
    dvec_vir_block<3, true>(blockIdx.x, nb, E, vec, r, gY, gr, gvec, 3, 16, 0, r_dead, part, fin, virial, 0, sh, nullptr);
    return;
  }
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const bool send = warp >= 2;
  const int j = int(blockIdx.x - nb);
  double f[3] = {};
  const int64_t end = send ? send_ptr[j + 1] : rows.end[j];
  // Two warps start each row. Fold offset 32 first, then let the
  // first warp continue at offset 64, in the original lane order.
  const int64_t row_edge = (send ? send_ptr[j] : rows.begin[j]) + (t & 63);
  if (row_edge < end) {
    const int64_t e = send ? send_edges[row_edge] : row_edge;
    dvec_edge<3, false>(e, vec, r, gY, gr, nullptr, 3, 16, 0, r_dead, f);
  }
  for (int k = 0; k < 3; ++k) sh[128 * k + t] = f[k];
  __syncthreads();
  if (!(warp & 1)) {
    for (int k = 0; k < 3; ++k) f[k] += sh[128 * k + t + 32];
    for (int64_t q = row_edge + 64; q < end; q += 32) {
      const int64_t e = send ? send_edges[q] : q;
      double v[3];
      dvec_edge<3, false>(e, vec, r, gY, gr, nullptr, 3, 16, 0, r_dead, v);
      for (int k = 0; k < 3; ++k) f[k] += v[k];
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
      for (int k = 0; k < 3; ++k) f[k] += __shfl_xor_sync(0xffffffffu, f[k], delta);
    if (!lane)
      for (int k = 0; k < 3; ++k) sh[k + warp * 3] = f[k];
  }
  __syncthreads();
  if (t < 3)
    forces[3 * node_perm[j] + t] = sh[6 + t] - sh[t];
}

// one tile's receiver virials (wt, [nt][9]) added to their systems' sums (block per system, fixed order)
__global__ void k_tile_sys_virial(int64_t nt, int64_t n0, const int32_t* __restrict__ system,
                                  const double* __restrict__ wt, double* acc) {
  extern __shared__ double sh[];
  const int s = blockIdx.x;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t j = threadIdx.x; j < nt; j += blockDim.x)
    if (system[n0 + j] == s)
      for (int k = 0; k < 9; ++k) W[k] += wt[9 * j + k];
  block_reduce<9>(W, sh);
  if (threadIdx.x == 0)
    for (int k = 0; k < 9; ++k) acc[9 * s + k] += W[k];
}
// the long-range (polar) ops' dE/dpos (internal order) taken from forces in user order, after a tiled call
__global__ void k_sub_perm3(int64_t N, const int64_t* __restrict__ perm, const double* __restrict__ g, double* out) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= N) return;
  const int64_t u = perm[j];
  for (int a = 0; a < 3; ++a) out[3 * u + a] -= g[3 * j + a];
}

// the long-range ops' strain derivatives, symmetrised, added to a system's virial after a tiled call
__global__ void k_add_sym9(int64_t S, const double* __restrict__ g, double* virial) {
  const int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= S) return;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) virial[9 * s + 3 * a + b] += 0.5 * (g[9 * s + 3 * a + b] + g[9 * s + 3 * b + a]);
}

__global__ void k_sys_virial_sym(int64_t S, const double* __restrict__ acc, double* virial) {
  const int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= S) return;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) virial[9 * s + 3 * a + b] = 0.5 * (acc[9 * s + 3 * a + b] + acc[9 * s + 3 * b + a]);
}

// per-system energy: block per system over its nodes (internal order)
__global__ void k_sys_energy(const int64_t* __restrict__ ptr, const int32_t* __restrict__ nodes,
                             const double* __restrict__ node_e, double* energy) {
  extern __shared__ double sh[];
  const int64_t s = blockIdx.x;
  double v[1] = {0};
  for (int64_t q = ptr[s] + threadIdx.x; q < ptr[s + 1]; q += blockDim.x) v[0] += node_e[nodes[q]];
  block_reduce<1>(v, sh);
  if (threadIdx.x == 0) energy[s] = v[0];
}

// per-system sums of user-order rows x [N, w]: block (system, column) over the system's nodes (system_sums)
__global__ void k_sys_rows(const int64_t* __restrict__ ptr, const int32_t* __restrict__ nodes,
                           const int64_t* __restrict__ perm, int64_t w, const double* __restrict__ x, double* out) {
  extern __shared__ double sh[];
  const int64_t s = blockIdx.x, c = blockIdx.y;
  double v[1] = {0};
  for (int64_t q = ptr[s] + threadIdx.x; q < ptr[s + 1]; q += blockDim.x) v[0] += x[perm[nodes[q]] * w + c];
  block_reduce<1>(v, sh);
  if (threadIdx.x == 0) out[s * w + c] = v[0];
}

__global__ void k_sys_virial(const int64_t* __restrict__ ptr, const int32_t* __restrict__ edges,
                             const double* __restrict__ vec, const double* __restrict__ gvec,
                             double* virial) {
  extern __shared__ double sh[];
  const int64_t s = blockIdx.x;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t q = ptr[s] + threadIdx.x; q < ptr[s + 1]; q += blockDim.x) {
    const int64_t e = edges[q];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) W[3 * a + b] += vec[3 * e + a] * gvec[3 * e + b];
  }
  block_reduce<9>(W, sh);
  if (threadIdx.x == 0)
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) virial[9 * s + 3 * a + b] = 0.5 * (W[3 * a + b] + W[3 * b + a]);
}

__device__ void sys_virial_fin_all(int64_t S, int chunks, const volatile double* part, double* virial);
// virial in two stages so a single large system uses many blocks: partial sums per (system, chunk), then a
// fixed-order sum over the chunks (deterministic; the chunk count depends only on the problem size). fin
// (TM_TAIL_FOLD): the block that finishes last does the second stage (k_sys_virial_fin's sums, the same order)
__global__ void k_sys_virial_part(const int64_t* __restrict__ ptr, const int32_t* __restrict__ edges,
                                  const double* __restrict__ vec, const double* __restrict__ gvec,
                                  int chunks, double* part, int64_t S = 0, unsigned* fin = nullptr,
                                  double* virial = nullptr) {
  extern __shared__ double sh[];
  const int64_t s = blockIdx.x / chunks;
  const int c = blockIdx.x % chunks;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  // the same edges per thread in the same order (same bits); the loads of 8 edges are issued before their products
  // (few blocks for one large system: each thread a long chain of loads)
  const int64_t step = int64_t(chunks) * blockDim.x, q1 = ptr[s + 1];
  int64_t q = ptr[s] + int64_t(c) * blockDim.x + threadIdx.x;
  constexpr int U = 8;
  for (; q + (U - 1) * step < q1; q += U * step) {
    int32_t ix[U];
    double x[U][3], y[U][3];
#pragma unroll
    for (int u = 0; u < U; ++u) ix[u] = edges ? edges[q + u * step] : int32_t(q + u * step);
#pragma unroll
    for (int u = 0; u < U; ++u)
      for (int a = 0; a < 3; ++a) {
        x[u][a] = vec[3 * int64_t(ix[u]) + a];
        y[u][a] = gvec[3 * int64_t(ix[u]) + a];
      }
#pragma unroll
    for (int u = 0; u < U; ++u)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) W[3 * a + b] += x[u][a] * y[u][b];
  }
  for (; q < q1; q += step) {
    const int64_t e = edges ? int64_t(edges[q]) : q;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) W[3 * a + b] += vec[3 * e + a] * gvec[3 * e + b];
  }
  block_reduce<9>(W, sh);
  if (threadIdx.x == 0)
    for (int k = 0; k < 9; ++k) part[blockIdx.x * 9 + k] = W[k];
  if (!fin) return;
  __shared__ bool last;
  __threadfence();  // this block's partials before its count
  if (threadIdx.x == 0) last = atomicAdd(fin, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  sys_virial_fin_all(S, chunks, part, virial);
  if (threadIdx.x == 0) *fin = 0;
}
// W3 round 6, small graphs: the per-node force sums and the per-system virial partials in ONE launch (they read the
// same dE/dvec and write different outputs). Blocks [0, nfb) take a warp per node (the lanes stride over its receiver
// and sender edges, the three components in registers, a fixed xor-shuffle tree: the sums change at rounding level
// against k_forces, which walks every edge in one thread, but are deterministic); the rest are the blocks of
// k_sys_virial_part (the same body, so the same bits for a given chunk count).
__device__ __forceinline__ void sys_virial_part_body(int64_t vb, int chunks, const int64_t* __restrict__ ptr,
                                                    const int32_t* __restrict__ edges, const double* __restrict__ vec,
                                                    const double* __restrict__ gvec, double* part, double* sh) {
  const int64_t s = vb / chunks;
  const int c = int(vb % chunks);
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  const int64_t step = int64_t(chunks) * blockDim.x, q1 = ptr[s + 1];
  int64_t q = ptr[s] + int64_t(c) * blockDim.x + threadIdx.x;
  for (; q < q1; q += step) {
    const int64_t e = edges[q];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) W[3 * a + b] += vec[3 * e + a] * gvec[3 * e + b];
  }
  block_reduce<9>(W, sh);
  if (threadIdx.x == 0)
    for (int k = 0; k < 9; ++k) part[vb * 9 + k] = W[k];
}
// k_sys_virial_fin's sums for every system, by one block (the same order, so the same bits)
__device__ void sys_virial_fin_all(int64_t S, int chunks, const volatile double* part, double* virial) {
  for (int64_t i = threadIdx.x; i < 9 * S; i += blockDim.x) {
    const int64_t s = i / 9;
    const int a = int(i % 9) / 3, b = int(i % 9) % 3;
    double wab = 0, wba = 0;
    const volatile double* q = part + s * chunks * 9;  // (other blocks' partials: volatile, past every cache)
    int c = 0;
    for (; c + 8 <= chunks; c += 8) {  // (eight loads in flight, then the additions in chunk order)
      double x[8], y[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        x[u] = q[(c + u) * 9 + 3 * a + b];
        y[u] = q[(c + u) * 9 + 3 * b + a];
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        wab += x[u];
        wba += y[u];
      }
    }
    for (; c < chunks; ++c) {
      wab += q[c * 9 + 3 * a + b];
      wba += q[c * 9 + 3 * b + a];
    }
    virial[9 * s + 3 * a + b] = 0.5 * (wab + wba);
  }
}
__device__ __forceinline__ void node_force_warp(
    int64_t N, RowRange rows, const int64_t* send_ptr, const int32_t* send_edges,
    const int64_t* node_perm, const double* gvec, double* forces, int offset = 0) {
  const int lane = threadIdx.x & 31;
  const int64_t j = (int64_t(blockIdx.x) - offset) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (j >= N) return;
  double fr[3] = {0, 0, 0}, fs[3] = {0, 0, 0};
  for (int64_t e = rows.begin[j] + lane, e1 = rows.end[j]; e < e1; e += 32)
    for (int k = 0; k < 3; ++k) fr[k] += gvec[3 * e + k];
  for (int64_t q = send_ptr[j] + lane, q1 = send_ptr[j + 1]; q < q1; q += 32) {
    const int64_t e = send_edges[q];
    for (int k = 0; k < 3; ++k) fs[k] += gvec[3 * e + k];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    for (int k = 0; k < 3; ++k) {
      fr[k] += __shfl_xor_sync(0xffffffffu, fr[k], o);
      fs[k] += __shfl_xor_sync(0xffffffffu, fs[k], o);
    }
  if (lane < 3) forces[3 * node_perm[j] + lane] = (lane == 0 ? fs[0] - fr[0] : lane == 1 ? fs[1] - fr[1] : fs[2] - fr[2]);
}

// With a single system there is no edge indirection for the virial. Accumulate
// six symmetric components and reduce them in a fixed order. The last block
// combines all partials, using the same counter protocol as the generic tail.
template <bool Prefetch>
__global__ void k_pair_tail(int64_t N, int nfb, RowRange rows,
                            const int64_t* __restrict__ send_ptr, const int32_t* __restrict__ send_edges,
                            const int64_t* __restrict__ node_perm, const double* __restrict__ gvec,
                            double* forces, int64_t count, const double* __restrict__ vec, int chunks,
                            double* part, unsigned* fin, double* virial) {
  if (int(blockIdx.x) < nfb) {
    if constexpr (Prefetch) {
      const int64_t j = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
      if (j < N) {
        ForceRow row;
        row.prepare(j, rows, send_ptr, send_edges, node_perm);
        row.gather(send_edges, gvec, forces);
      }
    } else {
      node_force_warp(N, rows, send_ptr, send_edges, node_perm, gvec, forces);
    }
    return;
  }

  constexpr int T = 128;
  extern __shared__ double sh[];
  const int chunk = int(blockIdx.x) - nfb;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  double v[6] = {};
  for (int64_t e = T * chunk + t; e < count; e += T * chunks) {
    const double x = vec[3 * e], y = vec[3 * e + 1], z = vec[3 * e + 2];
    const double a = gvec[3 * e], b = gvec[3 * e + 1], c = gvec[3 * e + 2];
    v[0] += x * a;
    v[1] += x * b + y * a;
    v[2] += x * c + z * a;
    v[3] += y * b;
    v[4] += y * c + z * b;
    v[5] += z * c;
  }
  // Each warp reduces one or two components, each in a separate shared row.
#pragma unroll
  for (int k = 0; k < 6; ++k) sh[k * T + t] = v[k];
  __syncthreads();
  for (int k = warp; k < 6; k += 4) {
    const double* x = sh + k * T + lane;
    double a = (x[0] + x[64]) + (x[32] + x[96]);
#pragma unroll
    for (int d = 16; d; d /= 2) a += __shfl_down_sync(0xffffffffu, a, d);
    if (!lane) sh[k * T] = a;
  }
  __syncthreads();
  __shared__ bool last;
  if (!t) {
#pragma unroll
    for (int k = 0; k < 6; ++k) part[chunk * 8 + k] = sh[k * T];
    __threadfence();
    last = atomicAdd(fin, 1u) == unsigned(chunks) - 1;
  }
  __syncthreads();
  if (!last) return;

  // Stride eight leaves six live lanes per group and two padding lanes.
  const volatile double* q = part;
  const int k = t % 8;
  double a = 0;
  if (k < 6)
    for (int i = t / 8; i < chunks; i += T / 8) a += q[i * 8 + k];
  a += __shfl_down_sync(0xffffffffu, a, 16);
  a += __shfl_down_sync(0xffffffffu, a, 8);
  if (lane < 6) sh[warp * 8 + k] = a;
  __syncthreads();
  if (t < 9) {
    constexpr int component[9] = {0, 1, 2, 1, 3, 4, 2, 4, 5};
    const int m = component[t];
    const double z = (sh[m] + sh[m + 16]) + (sh[m + 8] + sh[m + 24]);
    virial[t] = t % 4 == 0 ? z : 0.5 * z;
    if (!t) *fin = 0;
  }
}

// fin (TM_TAIL_FOLD): the virial block that finishes last (a counter the kernel resets for the next call) also
// sums the partials into the virial, instead of a k_sys_virial_fin launch
__global__ void k_forces_virial_small(int64_t N, int nfb, RowRange rows,
                                      const int64_t* __restrict__ send_ptr, const int32_t* __restrict__ send_edges,
                                      const int64_t* __restrict__ node_perm, const double* __restrict__ gvec,
                                      double* forces, const int64_t* __restrict__ vptr,
                                      const int32_t* __restrict__ vedges, const double* __restrict__ vec, int chunks,
                                      double* part, int64_t S = 0, unsigned* fin = nullptr, double* virial = nullptr) {
  extern __shared__ double sh[];
  if (int(blockIdx.x) >= nfb) {
    sys_virial_part_body(int64_t(blockIdx.x) - nfb, chunks, vptr, vedges, vec, gvec, part, sh);
    if (!fin) return;
    __shared__ bool last;
    __threadfence();  // this block's partials before its count
    if (threadIdx.x == 0) last = atomicAdd(fin, 1u) == unsigned(gridDim.x) - unsigned(nfb) - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    sys_virial_fin_all(S, chunks, part, virial);
    if (threadIdx.x == 0) *fin = 0;
    return;
  }
  node_force_warp(N, rows, send_ptr, send_edges, node_perm, gvec, forces);
}

// Six blocks finish the single-system stress while the other blocks gather
// forces. Each pair of transposed components follows the same arithmetic as
// dvec_vir_block, including both stride-128 partial sums and the final tree.
__global__ void k_forces_dvec_fin(int64_t N, RowRange rows,
                                 const int64_t* __restrict__ send_ptr, const int32_t* __restrict__ send_edges,
                                 const int64_t* __restrict__ node_perm, const double* __restrict__ gvec,
                                 double* forces, int nb, const double* __restrict__ part, double* virial) {
  const int v = int(blockIdx.x);
  if (v >= 6) {
    node_force_warp(N, rows, send_ptr, send_edges, node_perm, gvec, forces, 6);
    return;
  }
  // Upper triangle in xx, yy, zz, xy, xz, yz order. Keep the two
  // off-diagonal sums separate until the last addition.
  constexpr int components[] = {0, 4, 8, 1, 2, 5};
  const int k = components[v];
  const int h = 3 * (k % 3) + k / 3;
  const int t = threadIdx.x;
  double x = 0, y = 0;
#pragma unroll
  for (int i = 0; i < kDvecVirBlocks; i += 128) {
    if (i + t < nb) {
      x += part[k * nb + i + t];
      y += part[h * nb + i + t];
    }
  }
  __shared__ double a[128], b[128];
  a[t] = x;
  b[t] = y;
  __syncthreads();
  if (t < 32) {
    x = (a[t] + a[t + 64]) + (a[t + 32] + a[t + 96]);
    y = (b[t] + b[t + 64]) + (b[t + 32] + b[t + 96]);
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      x += __shfl_down_sync(0xffffffffu, x, d);
      y += __shfl_down_sync(0xffffffffu, y, d);
    }
    if (!t) {
      virial[k] = 0.5 * (x + y);
      if (h != k) virial[h] = 0.5 * (y + x);
    }
  }
}

__global__ void k_sys_virial_fin(int chunks, const double* __restrict__ part, double* virial,
                                 const double* __restrict__ gstrain) {
  const int64_t s = blockIdx.x;
  if (threadIdx.x >= 9) return;
  const int a = threadIdx.x / 3, b = threadIdx.x % 3;
  double wab = 0, wba = 0;
  for (int c = 0; c < chunks; ++c) {
    wab += part[(s * chunks + c) * 9 + 3 * a + b];
    wba += part[(s * chunks + c) * 9 + 3 * b + a];
  }
  if (gstrain) {  // long-range ops' strain derivatives
    wab += gstrain[9 * s + 3 * a + b];
    wba += gstrain[9 * s + 3 * b + a];
  }
  virial[9 * s + 3 * a + b] = 0.5 * (wab + wba);
}

// virial per system from per-atom accumulators w: fixed-order sum over the system's atoms, symmetrised
__global__ void k_sys_virial_nodes(const int64_t* __restrict__ ptr, const int32_t* __restrict__ nodes,
                                   const double* __restrict__ w, double* virial) {
  extern __shared__ double sh[];
  const int64_t s = blockIdx.x;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t q = ptr[s] + threadIdx.x; q < ptr[s + 1]; q += blockDim.x)
    for (int k = 0; k < 9; ++k) W[k] += w[9 * int64_t(nodes[q]) + k];
  block_reduce<9>(W, sh);
  if (threadIdx.x == 0)
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) virial[9 * s + 3 * a + b] = 0.5 * (W[3 * a + b] + W[3 * b + a]);
}

__global__ void k_node_scatter(int64_t N, const int64_t* __restrict__ perm, const double* src,
                               double* dst) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < N) dst[perm[j]] = src[j];
}
// columns of a node value to user-order rows [N, nc] (node_output): output column c0 + c of internal node j is
// src[base[c] + j * stride[c]], up to kNodeCols columns per launch
constexpr int kNodeCols = 16;
struct NodeCols {
  int64_t base[kNodeCols], stride[kNodeCols];
};
__global__ void k_node_cols(int64_t N, int64_t nc, int64_t c0, int64_t n, NodeCols m, const int64_t* __restrict__ perm,
                            const fp* __restrict__ src, double* __restrict__ dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * n) return;
  const int64_t j = i / n, c = i - j * n;
  dst[perm[j] * nc + c0 + c] = double(src[m.base[c] + j * m.stride[c]]);
}
// zero many buffers with one launch (gradient buffers are cleared at the start of every backward pass). TM_TAIL_FOLD
// a region may be set to another value (the energy gradient's seed of 1, k_fill before), and the launch at
// the start of the backward pass may carry the per-system energies (k_sys_energy's blocks as its last grid row: the
// same sums, so the same bits; it then needs blockDim 256 and 256 doubles of shared memory).
struct ZeroRegion {
  fp* p;
  int64_t n;
  fp v;
};
struct SysEnergyArgs {
  const int64_t* ptr;
  const int32_t* nodes;
  const double* node_e;
  double* energy;
  int64_t S;
  const int* error = nullptr;
  int* mirror = nullptr;
};
struct ZeroArgs {
  ZeroRegion r[48];
  int nr;
  SysEnergyArgs se;
  int flat;  // (TM_ZERO_FLAT) every region by grid row 0, 16-byte stores; the energies (if any) by row 1, loads batched
};
using ZeroVec = std::conditional_t<sizeof(fp) == 4, float4, double2>;
constexpr int kZeroW = int(sizeof(ZeroVec) / sizeof(fp));
__global__ void k_zero_multi(ZeroArgs a) {
  const int ri = blockIdx.y;
  // A single grid holds the independent energy and gradient blocks when mirroring the flag.
  // Issue the energy blocks first so their reduction can overlap the stores.
  const unsigned nsys = a.se.mirror ? 1u : 0u;
  if (nsys ? blockIdx.x == 0 : (a.flat ? ri == 1 : (ri == a.nr && a.se.S))) {
    extern __shared__ double sh[];
    for (int64_t s = blockIdx.x; s < a.se.S; s += gridDim.x) {
      double v[1] = {0};
      int64_t q = a.se.ptr[s] + threadIdx.x;
      const int64_t q1 = a.se.ptr[s + 1], st = blockDim.x;
      if (a.flat) {  // (one CTA per system: the loads of 8 of the thread's nodes before their adds, in the same order)
        constexpr int B = 8;
        for (; q + (B - 1) * st < q1; q += B * st) {
          int32_t ix[B];
          double t[B];
#pragma unroll
          for (int b = 0; b < B; ++b) ix[b] = a.se.nodes[q + b * st];
#pragma unroll
          for (int b = 0; b < B; ++b) t[b] = a.se.node_e[ix[b]];
#pragma unroll
          for (int b = 0; b < B; ++b) v[0] += t[b];
        }
      }
      for (; q < q1; q += st) v[0] += a.se.node_e[a.se.nodes[q]];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
      // Keep the same reduction tree. After the first barrier one warp
      // can gather the eight contributions for each lane in a 256-thread CTA.
      const unsigned t = threadIdx.x;
      sh[t] = v[0];
      __syncthreads();
      if (t < 32) {
        const double x = (sh[t] + sh[t + 128]) + (sh[t + 64] + sh[t + 192]);
        const double y = (sh[t + 32] + sh[t + 160]) + (sh[t + 96] + sh[t + 224]);
        v[0] = x + y;
#pragma unroll
        for (int d = 16; d; d >>= 1) v[0] += __shfl_down_sync(0xffffffffu, v[0], d);
      }
#else
      block_reduce<1>(v, sh);
#endif
      if (threadIdx.x == 0) {
        a.se.energy[s] = v[0];
        if (a.se.mirror) *a.se.mirror = *a.se.error;
      }
      __syncthreads();  // (sh is reused by the next system)
    }
    return;
  }
  if (a.flat) {  // one wave of CTAs over the regions in turn: a 16-byte aligned body, its head and tail one by one
    const int64_t t = int64_t(blockIdx.x - nsys) * blockDim.x + threadIdx.x;
    const int64_t step = int64_t(gridDim.x - nsys) * blockDim.x;
    for (int k = 0; k < a.nr; ++k) {
      fp* p = a.r[k].p;
      const int64_t n = a.r[k].n;
      const fp v = a.r[k].v;
      const int64_t head = std::min<int64_t>(n, int64_t((16 - (reinterpret_cast<uintptr_t>(p) & 15)) & 15) / int64_t(sizeof(fp)));
      const int64_t nv = (n - head) / kZeroW;
      ZeroVec w;
      fp* wp = reinterpret_cast<fp*>(&w);
#pragma unroll
      for (int q = 0; q < kZeroW; ++q) wp[q] = v;
      ZeroVec* pv = reinterpret_cast<ZeroVec*>(p + head);
      for (int64_t i = t; i < nv; i += step) pv[i] = w;
      for (int64_t i = t; i < head; i += step) p[i] = v;
      for (int64_t i = head + nv * kZeroW + t; i < n; i += step) p[i] = v;
    }
    return;
  }
  if (ri >= a.nr) return;
  fp* p = a.r[ri].p;
  const int64_t n = a.r[ri].n;
  const fp v = a.r[ri].v;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) p[i] = v;
}

__global__ void k_fill(int64_t n, fp v, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = v;
}

// ---------------------------------------------------------------- alchemical weights
// the caller-order weights in internal order (wn[j] = uwn[node_perm[j]], we[e] = uwe[edge_perm[e]]); dE/dw_e zeroed
__global__ void k_alch_gather(int64_t N, int64_t E, const int64_t* __restrict__ node_perm,
                              const int32_t* __restrict__ edge_perm, const double* __restrict__ uwn,
                              const double* __restrict__ uwe, double* wn, double* we, double* ge) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N) wn[i] = uwn[node_perm[i]];
  if (i < E) {
    we[i] = uwe[edge_perm[i]];
    ge[i] = 0;
  }
}
// every conv message is linear in one harmonic: weighting an edge's Y weights its messages (as the CPU engine)
__global__ void k_alch_scale_y(int64_t n, int nY, const double* __restrict__ we, fp* Y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) Y[i] *= fp(we[i / nY]);
}
// the weighted node energies w_j E_j (summed per system by k_sys_energy)
__global__ void k_alch_energy(int64_t N, const double* __restrict__ wn, const double* __restrict__ e, double* o) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < N) o[j] = wn[j] * e[j];
}
// the energy gradient's seed: dE/dE_j is the node's weight
__global__ void k_alch_seed(int64_t N, const double* __restrict__ wn, fp* g) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < N) g[j] = fp(wn[j]);
}
// k_dvec with the edge weights: gY is dE/d(w Y), so the angular part of dE/dvec is w gY . dY/dvec, and
// dE/dw_e += gY . Y (the unweighted harmonics, float64)
template <int LF>
__device__ __forceinline__ void sph_dvec_alch(int L, int nY, const double u[3], double inv_r, const fp* __restrict__ gY,
                                              double w, double out[3], double& ga) {
  sph_at_L<LF>(L, [&](auto lc) {
    constexpr int LL = decltype(lc)::value, NY = (LL + 1) * (LL + 1);
    double Yb[NY], G[3 * NY];
    sph::eval_grad<double>(LL, u[0], u[1], u[2], inv_r, Yb, G);
#pragma unroll
    for (int k = 0; k < NY; ++k)
      if (k < nY) {
        const double gy = gY[k], a = w * gy;
        ga += gy * Yb[k];
        out[0] += a * G[3 * k];
        out[1] += a * G[3 * k + 1];
        out[2] += a * G[3 * k + 2];
      }
  });
}
template <int LF>
__global__ void k_dvec_alch(int64_t E, const double* __restrict__ vec, const double* __restrict__ r,
                            const fp* __restrict__ gY, const fp* __restrict__ gr, double* gvec, int L, int nY, int yzx,
                            const double* __restrict__ we, double* ge) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  double out[3] = {0, 0, 0};
  if (r[e] > 0) {
    double u[3];
    edge_unit(vec, r, e, u);
    double ga = 0;
    if (yzx) {  // harmonics of (y, z, x) (PolarMACE), their gradient mapped back to (x, y, z)
      const double up[3] = {u[1], u[2], u[0]};
      double o[3] = {0, 0, 0};
      sph_dvec_alch<LF>(L, nY, up, 1.0 / r[e], gY + e * nY, we[e], o, ga);
      out[1] += o[0];
      out[2] += o[1];
      out[0] += o[2];
    } else {
      sph_dvec_alch<LF>(L, nY, u, 1.0 / r[e], gY + e * nY, we[e], out, ga);
    }
    ge[e] += ga;
    for (int k = 0; k < 3; ++k) out[k] += gr[e] * u[k];
  }
  for (int k = 0; k < 3; ++k) gvec[3 * e + k] = out[k];
}

// ============================================================================ ops
std::unique_ptr<COp> make_cuda_op(const std::string& kind, const Params& p) {
  if (auto op = make_cuda_node_op(kind, p)) return op;
  if (auto op = make_cuda_radial_op(kind, p)) return op;
  if (auto op = make_cuda_conv_op(kind, p)) return op;
  if (auto op = make_cuda_symcon_op(kind, p)) return op;
  if (auto op = make_cuda_polar_op(kind, p)) return op;
  throw std::runtime_error("CUDA backend: unknown op '" + kind + "'");
}

}  // namespace


// ============================================================================ profiling
// TM_PROFILE=1: CUDA-event timing of every op (forward / backward) and of the host graph build,
// printed to stderr after each compute() call. Forces a stream sync per call, so it is off by default.
namespace {
inline bool profile_enabled() {
  static const bool on = env_flag("TM_PROFILE");
  return on;
}
struct CudaProf {
  bool on;
  cudaStream_t st;
  struct Rec {
    std::string name;
    cudaEvent_t a, b;
  };
  std::vector<Rec> recs;
  std::vector<size_t> open;  // nested sections (an op may mark parts of itself, e.g. the conv passes)
  fp host_graph_ms = 0;
  fp host_ph[4] = {0, 0, 0, 0};  // of host_graph_ms: graph build, choosers, tiles and sender lists, plan
  explicit CudaProf(cudaStream_t s) : on(profile_enabled()), st(s) {}
  void begin(const std::string& name) {
    if (!on) return;
    Rec r{name, nullptr, nullptr};
    cudaEventCreate(&r.a);
    cudaEventCreate(&r.b);
    cudaEventRecord(r.a, st);
    open.push_back(recs.size());
    recs.push_back(r);
  }
  void end() {
    if (!on || open.empty()) return;
    cudaEventRecord(recs[open.back()].b, st);
    open.pop_back();
  }
  ~CudaProf() {
    if (!on) return;
    cudaStreamSynchronize(st);
    fp tot = 0;
    // entries with the same name (e.g. one per receiver tile) are summed, in order of first appearance
    std::vector<std::string> order;
    std::map<std::string, std::pair<double, int>> sum;
    for (auto& r : recs) {
      float ms = 0;
      cudaEventElapsedTime(&ms, r.a, r.b);
      if (!sum.count(r.name)) order.push_back(r.name);
      sum[r.name].first += ms;
      sum[r.name].second += 1;
      tot += ms;
      cudaEventDestroy(r.a);
      cudaEventDestroy(r.b);
    }
    for (const auto& name : order) {
      const auto& [ms, n] = sum[name];
      if (n > 1) fprintf(stderr, "cuda %-24s %9.3f ms  (%d x)\n", name.c_str(), ms, n);
      else fprintf(stderr, "cuda %-24s %9.3f ms\n", name.c_str(), ms);
    }
    fprintf(stderr, "cuda %-18s %8.3f ms  (device sum; host graph build %.3f ms)\n", "TOTAL", tot,
            host_graph_ms);
    fprintf(stderr, "cuda host: graph %.3f choose %.3f tiles %.3f plan %.3f ms\n", host_ph[0], host_ph[1],
            host_ph[2], host_ph[3]);
  }
};
}  // namespace

// ============================================================================ active edges first (TM_SKIN_ROWS)
// Whether this call's geometry moves each receiver's active edges to the front of its row. If so, the arrays of that
// order are ready. It takes an untiled graph whose convolutions add dE/dH in their receiver pass, so that nothing
// reads an edge through the sender lists but the forces, and whose other ops walk the receivers' rows. A batch packs
// like one system: a row belongs to one receiver, so its slots stay among its system's edges (sys_edges), and the slots
// it gives up have no dE/dvec. Every other call keeps the list order, as do edges that serve one call or were searched
// without a skin, and a list without room for the arrays. TM_SKIN_ROWS: 0 off, 1 always on, unset on SM80 and SM100 from
// 8 atoms unless the skin is thin.
// The first such call of a list counts its active edges and waits for the number.
bool CudaEngineImpl::skin_rows_ready(int64_t N, int64_t Ne, int64_t S, uintptr_t positions, uintptr_t shifts,
                                     uintptr_t packed_input, int64_t packed_words) {
  const int mode = int(env_int("TM_SKIN_ROWS", -1));  // (read on every call: the tests change it)
  if (!mode || (mode < 0 && (!(sm80 || sm100) || N < 8))) return false;
  if (S <= 0 || N <= 0 || Ne <= 0 || Ne >= (int64_t(1) << 30)) return false;
  if (version < 0 || rows_no_room == graph_epoch || !std::isfinite(r_dead)) return false;
  if (g.list_cutoff > 0 && g.list_cutoff <= r_dead) return false;
  if (geo_tiled || y_tiled || active_tile_rows || !tsegs.empty() || !h_list.empty() || checkpoint || halo.on || alch ||
      lr || repeated_weights || core_on || sh_yzx || g.counts_only || regen_active || !g.sender.p || !g.has_transpose ||
      stage_hook || values[Y_id].cols != (sh_lmax + 1) * (sh_lmax + 1))
    return false;
  if (!radial_rows_only(*this) || !conv_rows_only(*this, N)) return false;
  // Moving the edges costs more than a thin skin: compare the volumes where the list's radius is known, then the edges.
  // Below 200 atoms of one system the list order also saves a kernel (early_spline).
  const double thin = S == 1 && N < 200 ? 1.5 : 1.15, reach = g.list_cutoff / r_dead;
  if (mode < 0 && g.list_cutoff > 0 && reach * reach * reach < thin) return false;
  if (active_epoch != graph_epoch) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;  // (a caller's own capture)
    active_total.ensure(2);
    CK(cudaMemsetAsync(active_total.p, 0, 2 * sizeof(unsigned long long), stream));
    if (packed_input)
      CK(cudaMemcpyAsync((void*)positions, (const void*)packed_input, 8 * packed_words, cudaMemcpyHostToDevice, stream));
    const bool own = g.internal_shifts;
    k_rows_count<<<unsigned(std::min<int64_t>(nblocks(Ne, 128), 8LL * n_sm)), 128, 0, stream>>>(
        Ne, (const double*)positions, (const double*)shifts, image_cells ? (const int32_t*)shifts : nullptr,
        image_cells, g.system.p, own ? g.ishp.p : nullptr, own ? g.ish8.p : nullptr, own ? g.ish32.p : nullptr,
        g.node_perm.p, g.edge_perm.p, g.sender.p, g.receiver.p, r_dead, active_total.p);
    unsigned long long total = 0;
    CK(cudaMemcpyAsync(&total, active_total.p, sizeof(total), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    active_count = int64_t(total);
    active_epoch = graph_epoch;
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "geom: %lld of %lld edges active, N=%lld\n", (long long)total, (long long)Ne, (long long)N);
  }
  if (mode < 0 && double(Ne) < thin * double(active_count)) return false;
  g.vec.ensure(size_t(3 * (Ne + 1)));  // (inactive edges read the last slot)
  g.r.ensure(size_t(Ne + 1));
  if (skin_rows && rows_epoch == graph_epoch) return true;
  const int64_t words = Ne / 32 + N;
  try {
    for (auto* b : {&g.row_sender, &g.send_slots, &g.send_pos}) b->ensure(size_t(Ne));
    g.row_mask.ensure(size_t(words));
    g.row_end.ensure(size_t(N));
  } catch (const cuda_detail::OutOfMemory&) {
    g.release_rows();
    rows_no_room = graph_epoch;
    return false;
  }
  k_rows_begin<<<nblocks(std::max(Ne, words), 256), 256, 0, stream>>>(
      N, Ne, words, g.sender.p, g.row_ptr.p, g.send_edges32.p, g.row_sender.p, g.send_slots.p, g.send_pos.p,
      g.row_mask.p, g.row_end.p);
  CK(cudaMemsetAsync(g.vec.p + 3 * Ne, 0, 3 * sizeof(double), stream));
  CK(cudaMemsetAsync(g.r.p + Ne, 0x7f, sizeof(double), stream));  // (a distance past every cutoff)
  CK(cudaGetLastError());
  rows_epoch = graph_epoch;
  return true;
}

// k_geom_rows for this call's positions
static void geom_rows(CudaEngineImpl& E, int nY) {
  const DGraph& g = E.g;
  const int64_t N = g.N;
  // One block per receiver while they all fit on the device at once, then a warp per receiver.
  const bool wide = N <= 16LL * E.n_sm;
  const unsigned blocks = unsigned(wide ? N : (N + 3) / 4);
  fp* const Y = E.sph_rows ? nullptr : E.values[0].data.p;
  sph_launch_L(E.sh_lmax, [&](auto lf) {
    constexpr int LF = decltype(lf)::value;
    auto kernel = wide ? k_geom_rows<4, LF, false> : k_geom_rows<1, LF, false>;
    if constexpr (LF == 3 && sizeof(fp) == 4)
      if ((reinterpret_cast<uintptr_t>(E.values[0].data.p) & 15) == 0)
        kernel = wide ? k_geom_rows<4, LF, true> : k_geom_rows<1, LF, true>;
    kernel<<<blocks, kGeomThreads, 0, E.stream>>>(
        N, E.cur_pos, E.cur_shifts, E.cur_ishifts, E.cur_cells, g.system.p, g.internal_shifts ? g.ishp.p : nullptr,
        g.internal_shifts ? g.ish8.p : nullptr, g.internal_shifts ? g.ish32.p : nullptr, g.node_perm.p, g.edge_perm.p,
        g.sender.p, g.row_ptr.p, g.send_pos.p, g.vec.p, g.r.p, Y, E.sh_lmax, nY, E.geometry_error.p,
        int(E.sh_yzx), E.r_dead, E.values[1].data.p, g.row_sender.p, g.send_slots.p, g.row_mask.p, g.row_end.p,
        int32_t(g.E));
  });
}

void preload_engine() {
  cudaFuncAttributes attr;
  (void)cudaFuncGetAttributes(&attr, k_own_shifts_packed);
}

}  // namespace TM_NS
using namespace TM_NS;

static __global__ void k_core_weights(int64_t n, int64_t core, double* w) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) w[i] = i < core ? 1.0 : 0.0;
}
// 1 for the core rows and 0 for the others, in the caller's order
const double* CudaEngineImpl::core_weights(int64_t N) {
  core_w.ensure(size_t(N));
  k_core_weights<<<nblocks(N, 256), 256, 0, stream>>>(N, owned_rows, core_w.p);
  return core_w.p;
}

// The last layer in blocks of receivers (CudaEngineImpl::last): each block's forward and backward passes in turn. The
// convolution and the products of the linear map after it run on the view of the whole graph, which their kernels and
// edges belong to, with the layer's own values bound to the block's memory. The other ops, and the linear's folded
// node_div, take the block as a tile: a view of its rows, and copies of the values they share with earlier layers.
template <class Zero, class Prof>
void CudaEngineImpl::last_layer(const Zero& zero, Prof& prof) {
  const TSeg& ts = last;
  COp& conv = *ops[size_t(ts.first)];
  const int64_t N = last_end();
  const bool first_dv = dv_first;
  auto pass = [&](const char* name, COp& op, bool bwd) {
    prof.begin(name + op.tag);
    if (bwd) op.backward(*this);
    else op.forward(*this);
    prof.end();
  };
  auto copies = [&](bool in) {
    prof.begin("last layer copy in/out");
    const Tile t{gv.n0, gv.n0 + gv.N, 0, 0, 0};
    if (in)
      for (int v : ts.bwd_gather) tile_rows_copy(v, t, data_cur[size_t(v)], last_mem + ts.d_off[size_t(v)], true);
    for (int v : ts.gprox)
      if (ts.g_off[size_t(v)] >= 0)
        tile_rows_copy(v, t, grad_glob[size_t(v)], last_mem + ts.g_off[size_t(v)], in);
    prof.end();
  };
  std::vector<std::pair<fp*, int64_t>> grads;
  zero(ts.zero_block);
  conv.block_end = N;
  for (int64_t r0 = 0; r0 < N; r0 += last_rows) {
    const Tile t{r0, std::min(N, r0 + last_rows), 0, 0, 0};
    conv.block_at = r0;
    bind_local(ts, last_mem, true);
    pass("fwd ", conv, false);  // (and the linear's products)
    tile_view(t);
    bind_proxied(ts, last_mem, true);
    copies(true);
    for (int j = ts.first + 1; j <= ts.last; ++j) pass("fwd ", *ops[size_t(j)], false);
    for (int j = ts.last; j > ts.first; --j) {
      if (auto z = ts.zero_at.find(j); z != ts.zero_at.end()) {  // gradients that start here
        grads.clear();
        for (const auto& [off, w] : z->second) grads.push_back({last_mem + off, gv.N * w});
        zero(grads);
      }
      if (ts.seed_at == j)
        k_fill<<<nblocks(gv.N, 256), 256, 0, stream>>>(gv.N, 1.0, last_mem + ts.g_off[size_t(E_id)]);
      COp& op = *ops[size_t(j)];
      if (std::any_of(op.in.begin(), op.in.end(), [&](int k) { return val(k).needs_grad; })) pass("bwd ", op, true);
    }
    copies(false);
    bind_proxied(ts, last_mem, false);
    full_view();
    dv_first = first_dv;  // (every block has edges of its own)
    int32_t* const order = std::exchange(ord, ord_shared ? nullptr : ord);  // (as in every backward)
    pass("bwd ", conv, true);  // (after the linear's products)
    ord = order;
  }
  for (int v : ts.local) {
    values[size_t(v)].data.p = nullptr;
    values[size_t(v)].grad.p = nullptr;
  }
}

// ============================================================================ public API
// TM_CUDA_STACK: the bytes of stack for each thread that the GPU can hold, set before the first kernel. CUDA reserves
// 1,024, which is 296 MiB on a B200 and 216 MiB on an A100, and raises the limit itself for a kernel that needs more.
// The limit belongs to the process's CUDA context, so it changes only on request, and only from CUDA's own default: what
// the host program has set stays, and so does what kernels have raised since.
static void limit_stack() {
#if !defined(__HIPCC__)
  const int64_t bytes = env_int("TM_CUDA_STACK", -1);
  size_t now = 0;
  if (bytes < 0 || bytes >= 1024 || cudaDeviceGetLimit(&now, cudaLimitStackSize) != cudaSuccess || now != 1024) return;
  CK(cudaDeviceSetLimit(cudaLimitStackSize, size_t(bytes)));
#endif
}

template <class Impl> CudaEngineT<Impl>::CudaEngineT(int n_values, int n_elements, int sh_lmax, double r_max, int device)
    : impl(std::make_unique<CudaEngineImpl>()) {
  auto& E = *impl;
  E.device = device;
  CK(cudaSetDevice(device));
  limit_stack();
  CB(cublasCreate(&E.blas));
  int optin = 0;
  CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  E.max_shared = size_t(std::max(optin, 48 * 1024));
  CK(cudaDeviceGetAttribute(&E.n_sm, cudaDevAttrMultiProcessorCount, device));
  if (sh_lmax > sph::kMaxL) throw std::runtime_error("sh_lmax above generated maximum");
  const auto arch = nvrtc_architecture(device);
  E.blas_linears = arch == "--gpu-architecture=sm_75" || !ampere_linear_image();
  E.sm80 = arch == "--gpu-architecture=sm_80";
  E.sm100 = arch == "--gpu-architecture=sm_100";
  tc5_card(E);
  E.sh_lmax = sh_lmax;
  E.n_elements = n_elements;
  E.r_max = r_max;
  E.r_max_d = r_max;
  E.values.resize(size_t(n_values));
  E.values[0].kind = Kind::Edge;
  E.values[0].cols = int64_t(sh_lmax + 1) * (sh_lmax + 1);
  E.values[0].needs_grad = true;
  E.values[1].kind = Kind::Edge;
  E.values[1].cols = 1;
  E.values[1].needs_grad = true;
}

template <class Impl> CudaEngineT<Impl>::~CudaEngineT() {
  int previous = -1;
  cudaGetDevice(&previous);
  if (impl) impl->leave_workspace();
  impl.reset();
  if (previous >= 0) cudaSetDevice(previous);
}

// Subnormal parameters (subnormal.hpp): as the CPU engine, every real-valued parameter subnormal in this
// engine's precision is set to zero before the op is built (TM_FLUSH_SUBNORMAL=0 keeps them, with a notice).
template <class Impl> void CudaEngineT<Impl>::add_op(const std::string& kind, std::vector<int> in, int out, const Params& p) {
  CK(cudaSetDevice(impl->device));
  Params q;
  int64_t kept = 0;
  const bool flushed = flush_subnormal_params<TM_REAL>(p, q, kept);
  if (!flushed) note_subnormal_params<TM_REAL>(impl->notices, impl->subnormal_params, kept);
  for (int i : in)
    if (impl->values.at(size_t(i)).folded)
      throw std::runtime_error("add_op: input " + std::to_string(i) + " is the output of a node_div folded into its "
                               "linear by an earlier call (TM_LIN_DIV=0 keeps it)");
  auto op = make_cuda_op(kind, flushed ? q : p);
  op->tag = kind;
  op->in = std::move(in);
  op->out = out;
  op->declare(*impl);
  bool ng = false;
  for (int i : op->in) ng = ng || impl->val(i).needs_grad;
  impl->val(out).needs_grad = impl->val(out).needs_grad || ng;
  impl->ops.push_back(std::move(op));
  impl->prepared = false;
  impl->drop_graph();
}
template <class Impl> void CudaEngineT<Impl>::set_options(const Options& o) {
  impl->require_usable();
  o.validate();
  if (o.spline_rmin >= double(impl->r_max))
    throw std::invalid_argument("spline_rmin must be below the model cutoff");
  impl->opt = o;
  impl->prepared = false;
  CK(cudaSetDevice(impl->device));
  impl->drop_graph();
}
template <class Impl> void CudaEngineT<Impl>::set_present_elements(const std::vector<int32_t>& els) {
  impl->require_usable();
  std::vector<int32_t> sorted = els;
  std::sort(sorted.begin(), sorted.end());
  if (impl->prepared && sorted == impl->present) return;  // same set: keep the spline tables and graph
  impl->present = std::move(sorted);
  impl->prepared = false;
  CK(cudaSetDevice(impl->device));
  impl->drop_graph();
}
// The ops' per-element preparation (spline tables, symcon coefficients, NVRTC kernels): what compute does on its first
// call for a set of present elements. None of it reads the graph.
static void prepare_ops(CudaEngineImpl& E) {
  E.spline_err = 0.0;
  cuda_detail::NvrtcPrefetch::current_owner() = &E;  // compile_nvrtc takes this engine's prefetched programs
  try {
    const bool profile = env_flag("TM_PROFILE");
    tc5_prepare(E);
    for (auto& op : E.ops) {
      if (!profile) {
        op->prepare(E);
        continue;
      }
      const auto start = std::chrono::steady_clock::now();
      op->prepare(E);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      fprintf(stderr, "CUDA prepare %s: %.3f ms (host)\n", op->tag.c_str(), ms);
    }
  } catch (...) {
    cuda_detail::NvrtcPrefetch::current_owner() = nullptr;
    cuda_detail::NvrtcPrefetch::get().drop(&E);
    throw;
  }
  cuda_detail::NvrtcPrefetch::current_owner() = nullptr;
  cuda_detail::NvrtcPrefetch::get().drop(&E);
  E.prepared = true;
}
// Prepare for the present elements now instead of in the first compute (load(..., elements=)): the spline
// tables and kernels then cost nothing in the first call. A call whose graph adds an element prepares again.
template <class Impl> void CudaEngineT<Impl>::prepare() {
  auto& E = *impl;
  E.require_usable();
  if (E.prepared) return;
  CK(cudaSetDevice(E.device));
  E.stream = nullptr;  // uploads and kernels on the legacy stream, finished before the first call's own stream
  CB(cublasSetStream(E.blas, E.stream));
  try {
    fold_node_divs(E);
    fuse_node_ops(E);
    compose_linears(E);
    fuse_edge_sums(E);
    if (cuda_detail::NvrtcPrefetch::threads() > 1) {  // compile the NVRTC programs beside the spline tables
      for (auto& op : E.ops) op->prefetch_jit(E, 0);
      tc5_prefetch(E);
      cuda_detail::NvrtcPrefetch::get().flush();
    }
    prepare_ops(E);
    CK(cudaDeviceSynchronize());
  } catch (const cuda_detail::ContextLost&) {  // (prepared stays false: the next call prepares again)
    E.fail(E.stream, true);
  } catch (const cuda_detail::RuntimeError&) {  // out of memory too (was: unusable)
    E.fail(E.stream);
  } catch (...) {
    E.abort_compute(E.stream);
    throw;
  }
}
template <class Impl> double CudaEngineT<Impl>::spline_error() const { return impl->spline_err; }
template <class Impl> std::vector<std::string> CudaEngineT<Impl>::notices() const { return impl->notices; }
template <class Impl> void CudaEngineT<Impl>::set_checkpointing(bool on) {
  impl->require_usable();
  if (impl->ckpt_user == on) return;
  impl->ckpt_user = on;
  impl->checkpoint = on;  // the next compute decides again (choose_checkpoint)
  impl->plan_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> bool CudaEngineT<Impl>::checkpointing() const { return impl->ckpt_user; }
template <class Impl> void CudaEngineT<Impl>::set_reserve_external(int64_t bytes) {
  if (bytes < 0) throw std::invalid_argument("reserve_external must be non-negative");
  auto& E = *impl;
  if (E.reserve_ext == bytes) return;
  E.reserve_ext = bytes;
  // every chooser decides again with the new room, and the plan follows (it reallocates the arena if it changed)
  E.forget_choices();
  E.plan_key[0] = -1;
}
template <class Impl> int64_t CudaEngineT<Impl>::reserve_external() const { return impl->reserve_ext; }
template <class Impl> void CudaEngineT<Impl>::set_auto_checkpoint(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("auto_checkpoint must be -1 (auto), 0 or 1");
  impl->ckpt_mode = mode;
  impl->ckpt_key[0] = -1;
  impl->plan_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int CudaEngineT<Impl>::auto_checkpoint() const { return impl->ckpt_mode; }
template <class Impl> bool CudaEngineT<Impl>::checkpoint_active() const { return impl->checkpoint; }
template <class Impl> void CudaEngineT<Impl>::set_host_offload(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("host_offload must be -1 (auto), 0 or 1");
  impl->h_mode = mode;
  impl->choose_key[0] = -1;
  impl->h_key[0] = -1;
  impl->plan_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int CudaEngineT<Impl>::host_offload() const { return impl->h_mode; }
template <class Impl> void CudaEngineT<Impl>::set_refuse_offload(bool on) { impl->h_refuse = on; }
template <class Impl> bool CudaEngineT<Impl>::refuse_offload() const { return impl->h_refuse; }
template <class Impl> void CudaEngineT<Impl>::set_halo_overlap(int mode) {
  if (mode < -1 || mode > 2) throw std::invalid_argument("halo_overlap must be -1 (default: off), 0, 1 or 2");
  impl->hx_user = mode;  // (read per call; a change of the node order rebuilds the graph, see `rebuild`)
}
template <class Impl> int CudaEngineT<Impl>::halo_overlap() const { return impl->hx_user; }
template <class Impl> bool CudaEngineT<Impl>::host_offload_active() const { return !impl->h_list.empty(); }
template <class Impl> void CudaEngineT<Impl>::set_conv_ghbuf(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("conv_ghbuf must be -1 (auto), 0 or 1");
  impl->gh_mode = mode;
  impl->gh_key[0] = -1;
  impl->plan_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int CudaEngineT<Impl>::conv_ghbuf() const { return impl->gh_mode; }
template <class Impl> bool CudaEngineT<Impl>::conv_ghbuf_active() const { return impl->gh_active; }
template <class Impl> void CudaEngineT<Impl>::set_tile_rows(int64_t rows) {
  impl->require_usable();
  if (rows < 0) throw std::invalid_argument("tile_rows must be non-negative (0 turns tiling off)");
  if (impl->tile_rows == rows) return;
  impl->tile_rows = rows;
  impl->tile_key[0] = -1;
  impl->plan_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int64_t CudaEngineT<Impl>::tile_rows() const { return impl->tile_rows; }
template <class Impl> void CudaEngineT<Impl>::set_image_cells(uintptr_t cells) { impl->image_cells = reinterpret_cast<const double*>(cells); }
template <class Impl> void CudaEngineT<Impl>::set_order_positions(uintptr_t positions) {
  impl->order_pos = reinterpret_cast<const double*>(positions);
}
template <class Impl> void CudaEngineT<Impl>::set_list_cutoff(int64_t nl_version, double radius) {
  impl->given_version = nl_version;
  impl->given_cutoff = radius;
}
template <class Impl> bool CudaEngineT<Impl>::packs_rows(int64_t N, const std::vector<int32_t>& elements) {
  auto& E = *impl;
  const int mode = int(env_int("TM_SKIN_ROWS", -1));
  if (!mode || (mode < 0 && (!(E.sm80 || E.sm100) || N < 8))) return false;
  if (E.halo.on || E.alch || E.lr || E.repeated_weights || E.sh_yzx || E.ckpt_user ||
      E.values[E.Y_id].cols != (E.sh_lmax + 1) * (E.sh_lmax + 1))
    return false;
  std::vector<int32_t> all = elements;
  all.insert(all.end(), E.present.begin(), E.present.end());
  std::sort(all.begin(), all.end());
  all.erase(std::unique(all.begin(), all.end()), all.end());
  if (all.empty()) return false;
  if (all.front() < 0 || all.back() >= E.n_elements) throw std::invalid_argument("packs_rows: element out of range");
  if (all != E.present) set_present_elements(all);
  prepare();  // (the ops are fused and the convolutions' kernels built)
  return std::isfinite(edge_dead_radius(E)) && radial_rows_only(E) && conv_rows_only(E, N);
}
template <class Impl> void CudaEngineT<Impl>::prepare_graph(int64_t N, int64_t E, int64_t S, uintptr_t species, uintptr_t system, uintptr_t sender,
                              uintptr_t receiver, uintptr_t image_shifts, int64_t nl_version, uintptr_t stream) {
  struct Flag {
    bool& f;
    ~Flag() { f = false; }
  } guard{impl->graph_only};
  impl->graph_only = true;
  compute(N, E, S, 0, species, system, sender, receiver, image_shifts, nl_version, false, false, 0, 0, 0, 0, stream);
}
template <class Impl> void CudaEngineT<Impl>::prepare_graph_counts(int64_t N, int64_t E, int64_t S, uintptr_t species, uintptr_t system,
                                      uintptr_t counts, int64_t nl_version, uintptr_t stream, uintptr_t ghost_counts) {
  struct Flag {
    CudaEngineImpl& i;
    ~Flag() {
      i.graph_only = false;
      i.counts_in = i.counts_ghost_in = 0;
    }
  } guard{*impl};
  if (!counts || N <= 0) throw std::invalid_argument("prepare_graph_counts needs the search's per-atom degrees");
  impl->graph_only = true;
  impl->counts_in = counts;
  impl->counts_ghost_in = ghost_counts;
  compute(N, E, S, 0, species, system, 0, 0, 0, nl_version, false, false, 0, 0, 0, 0, stream);
}
template <class Impl> int64_t CudaEngineT<Impl>::prepare_graph_search(int64_t N, int64_t S, uintptr_t positions, uintptr_t system64,
                                      uintptr_t tab, int64_t total_bins, double cutoff, const int32_t* species,
                                      const int32_t* system, int64_t nl_version, uintptr_t stream) {
  auto& E = *impl;
  E.require_usable(false);
  if (nl_version < 0) throw std::invalid_argument("prepare_graph_search needs a non-negative graph version");
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  int64_t Ne = -1;
  try {
    CK(cudaSetDevice(E.device));
    E.stream = st;
    struct OrderPos {
      CudaEngineImpl& e;
      ~OrderPos() { e.order_pos = nullptr; }
    } order_guard{E};
    E.order_pos = reinterpret_cast<const double*>(positions);
    Ne = E.search_graph(N, S, positions, system64, tab, total_bins, cutoff, species, system);
  } catch (const cuda_detail::ContextLost&) {
    E.fail(st, true);
  } catch (const cuda_detail::RuntimeError&) {
    E.fail(st);
  }
  if (Ne < 0) return Ne;
  struct Flag {
    CudaEngineImpl& i;
    ~Flag() { i.graph_only = i.srch.built = false; }
  } guard{E};
  E.graph_only = true;
  compute(N, Ne, S, 0, 0, 0, 0, 0, 0, nl_version, false, false, 0, 0, 0, 0, stream);
  E.srch.epoch = E.graph_epoch;
  return Ne;
}
template <class Impl> bool CudaEngineT<Impl>::graph_owned() const { return impl->g.internal_shifts; }
template <class Impl> void CudaEngineT<Impl>::set_static_io(bool on) { impl->static_io = on; }
template <class Impl> void CudaEngineT<Impl>::release_workspace() {
  CK(cudaSetDevice(impl->device));
  if (impl->stream) CK(cudaStreamSynchronize(impl->stream));  // no kernel may still use the buffers
  if (impl->shared_ws) {  // (the buffers may be with another engine)
    std::lock_guard<std::mutex> lock(impl->shared_ws->busy);
    if (CudaEngineImpl* h = impl->shared_ws->holder; h && h != impl.get()) {
      CK(cudaDeviceSynchronize());
      h->release_workspace();
    }
  }
  impl->release_workspace();
}
template <class Impl> void CudaEngineT<Impl>::release_graph() {
  release_workspace();
  impl->release_graph();
}
template <class Impl> void CudaEngineT<Impl>::share_workspace(CudaEngineT& other) {
  Impl &E = *impl, &O = *other.impl;
  if (&E == &O || (E.shared_ws && E.shared_ws == O.shared_ws)) return;
  if (E.device != O.device) throw std::invalid_argument("share_workspace: the engines are on different devices");
  if (E.shared_ws && !O.shared_ws) return other.share_workspace(*this);
  if (!O.shared_ws) {
    O.shared_ws = std::make_shared<typename Impl::SharedWorkspace>();
    O.shared_ws->holder = &O;
  }
  E.leave_workspace();
  E.shared_ws = O.shared_ws;
}
template <class Impl> void CudaEngineT<Impl>::set_system_inputs(int64_t S, const double* cells, const double* pbc, const double* charge,
                                  const double* spin, const double* field) {
  auto copy = [S](const double* x, int64_t w) { return x ? std::vector<double>(x, x + S * w) : std::vector<double>(); };
  auto& in = impl->sysin;
  in.cells = copy(cells, 9);
  in.pbc = copy(pbc, 3);
  in.charge = copy(charge, 1);
  in.spin = copy(spin, 1);
  in.field = copy(field, 3);
}
template <class Impl> void CudaEngineT<Impl>::set_sh_frame(bool yzx) {
  impl->sh_yzx = yzx;
  impl->stale_graph();
}
template <class Impl> void CudaEngineT<Impl>::set_alchemical_weights(const double* node_w, int64_t n_nodes,
                                                                     const double* edge_w, int64_t n_edges) {
  auto& E = *impl;
  E.alch_grad_ready = false;
  if (n_nodes < 0 || n_edges < 0) throw std::invalid_argument("alchemical weights: negative sizes");
  CK(cudaSetDevice(E.device));
  if (n_nodes == 0 && n_edges == 0) {  // clear (the buffers are freed: cudaFree waits for the device)
    E.alch_on = false;
    E.alch_N = E.alch_E = 0;
    for (auto* b : {&E.alch_uwn, &E.alch_uwe, &E.alch_wn, &E.alch_we, &E.alch_ge, &E.alch_en}) *b = DBuf<double>();
    return;
  }
  for (int64_t i = 0; i < n_nodes; ++i)
    if (!std::isfinite(node_w[i])) throw std::invalid_argument("alchemical weights must be finite");
  for (int64_t i = 0; i < n_edges; ++i)
    if (!std::isfinite(edge_w[i])) throw std::invalid_argument("alchemical weights must be finite");
  // (synchronous copies: the previous call may still read these buffers on its stream, so wait for the device first)
  CK(cudaDeviceSynchronize());
  E.alch_uwn.upload(node_w, size_t(n_nodes));
  E.alch_uwe.upload(edge_w, size_t(n_edges));
  E.alch_N = n_nodes;
  E.alch_E = n_edges;
  E.alch_on = true;
}
template <class Impl> bool CudaEngineT<Impl>::alchemical() const { return impl->alch_on; }
template <class Impl> void CudaEngineT<Impl>::set_repeated_weights(uintptr_t weights, int64_t n) {
  if (n < 0 || bool(n) != bool(weights) || (weights && !repeated_allowed()))
    throw std::invalid_argument("invalid repeated graph weights");
  impl->repeated_weights = reinterpret_cast<const double*>(weights);
  impl->repeated_n = n;
}
template <class Impl> bool CudaEngineT<Impl>::repeated_allowed() const {
  const auto& e = *impl;
  return !e.alch_on && !e.halo.on && e.owned_rows < 0 && !e.lr && !e.atom_vir_out && e.tile_rows == 0 &&
         e.out_values.empty() && e.grad_out_values.empty();
}
template <class Impl> void CudaEngineT<Impl>::alchemical_edge_grad(double* out, int64_t n_edges) const {
  const auto& E = *impl;
  if (!E.alch_on || !E.alch_grad_ready)
    throw std::runtime_error("no alchemical edge gradient: the last call had no alchemical weights or no backward pass");
  if (n_edges != E.g.E) throw std::invalid_argument("alchemical_edge_grad: out needs one entry per edge of the last call");
  if (!n_edges) return;
  CK(cudaSetDevice(E.device));
  CK(cudaStreamSynchronize(E.stream));
  std::vector<double> ge(static_cast<size_t>(n_edges));
  std::vector<int32_t> perm(static_cast<size_t>(n_edges));
  CK(cudaMemcpy(ge.data(), E.alch_ge.p, size_t(n_edges) * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(perm.data(), E.g.edge_perm.p, size_t(n_edges) * sizeof(int32_t), cudaMemcpyDeviceToHost));
  for (int64_t e = 0; e < n_edges; ++e) out[perm[size_t(e)]] = ge[size_t(e)];
}
template <class Impl> bool CudaEngineT<Impl>::long_range() const { return impl->lr; }
template <class Impl> void CudaEngineT<Impl>::add_output(int value_id) {
  impl->require_usable();
  if (impl->values.at(size_t(value_id)).kind == Kind::Edge) throw std::invalid_argument("add_output: not a node value");
  if (impl->values[size_t(value_id)].folded)
    throw std::runtime_error("add_output: the value was folded away by an earlier call (TM_LIN_DIV=0 keeps it)");
  auto& o = impl->out_values;
  if (std::find(o.begin(), o.end(), value_id) != o.end()) return;
  o.push_back(value_id);
  impl->plan_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> void CudaEngineT<Impl>::add_grad_output(int value_id) {
  impl->require_usable();
  if (impl->values.at(size_t(value_id)).kind == Kind::Edge)
    throw std::invalid_argument("add_grad_output: not a node value");
  if (impl->values[size_t(value_id)].folded)
    throw std::runtime_error("add_grad_output: the value was folded away by an earlier call (TM_LIN_DIV=0 keeps it)");
  auto& o = impl->grad_out_values;
  if (std::find(o.begin(), o.end(), value_id) != o.end()) return;
  o.push_back(value_id);
  impl->plan_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> void CudaEngineT<Impl>::grad_system_sums(int value_id, int64_t S, double* out) const {
  TM_NS::grad_system_sums(*impl, value_id, S, out);
}
template <class Impl> int64_t CudaEngineT<Impl>::value_width(int value_id) const { return impl->values.at(size_t(value_id)).width(); }
template <class Impl> void CudaEngineT<Impl>::system_sums(uintptr_t x, int64_t w, uintptr_t out, uintptr_t stream) const {
  const auto& E = *impl;
  if (!E.outputs_ready)
    throw std::runtime_error("system_sums: no graph (no call since the last graph change or release_workspace)");
  if (!E.g.S || w <= 0) return;
  CK(cudaSetDevice(E.device));
  k_sys_rows<<<dim3(unsigned(E.g.S), unsigned(w)), 256, 256 * sizeof(double), reinterpret_cast<cudaStream_t>(stream)>>>(
      E.g.sys_node_ptr.p, E.g.sys_nodes.p, E.g.node_perm.p, w, reinterpret_cast<const double*>(x),
      reinterpret_cast<double*>(out));
  CK(cudaGetLastError());
}
template <class Impl> void CudaEngineT<Impl>::node_output(int value_id, uintptr_t out, uintptr_t stream, const std::vector<int>& cols) const {
  const auto& E = *impl;
  const auto& o = E.out_values;
  if (std::find(o.begin(), o.end(), value_id) == o.end())
    throw std::invalid_argument("node_output: value " + std::to_string(value_id) + " is not an output (add_output)");
  if (!E.outputs_ready)
    throw std::runtime_error("node_output: no values (no call since the last graph change or release_workspace)");
  const DValue& v = E.values[size_t(value_id)];
  const int64_t N = E.g.N;
  std::vector<int64_t> base, stride;
  node_columns(v.kind == Kind::NodeFeat ? &v.ir : nullptr, v.width(), N, cols, base, stride);
  const int64_t nc = int64_t(base.size());
  if (!N || !nc) return;
  CK(cudaSetDevice(E.device));
  for (int64_t c0 = 0; c0 < nc; c0 += kNodeCols) {
    const int64_t n = std::min<int64_t>(kNodeCols, nc - c0);
    NodeCols m{};
    for (int64_t c = 0; c < n; ++c) {
      m.base[c] = base[size_t(c0 + c)];
      m.stride[c] = stride[size_t(c0 + c)];
    }
    k_node_cols<<<nblocks(N * n, 256), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        N, nc, c0, n, m, E.g.node_perm.p, v.data.p, reinterpret_cast<double*>(out));
  }
  CK(cudaGetLastError());
}

template <class Impl> void CudaEngineT<Impl>::set_auto_tile(bool on) {
  impl->auto_tile = on;
  impl->plan_key[0] = -1;
  impl->choose_key[0] = -1;
}
template <class Impl> bool CudaEngineT<Impl>::auto_tile() const { return impl->auto_tile; }
template <class Impl> void CudaEngineT<Impl>::set_keep_tiles(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("keep_tiles must be -1 (auto), 0 or 1");
  impl->keep_mode = mode;
  impl->plan_key[0] = -1;
  impl->keep_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int CudaEngineT<Impl>::keep_tiles() const { return impl->keep_mode; }
template <class Impl> void CudaEngineT<Impl>::set_tf32(bool on) {  // dense layers on TF32 tensor cores (float32 engine; no effect in float64)
  auto& E = *impl;
  E.require_usable();
  CK(cudaSetDevice(E.device));
  CB(cublasSetMathMode(E.blas, on ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));
  E.tf32 = on;
  E.drop_graph();  // a captured graph holds the old GEMM kernels
}
template <class Impl> bool CudaEngineT<Impl>::tf32() const { return impl->tf32; }
template <class Impl> void CudaEngineT<Impl>::set_mixed(bool on) {
  impl->require_usable();
  if (on && sizeof(fp) != sizeof(float)) throw std::invalid_argument("mixed precision needs the float32 engine");
  if (impl->mixed == on) return;
  CK(cudaSetDevice(impl->device));
  impl->mixed = on;
  impl->prepared = false;  // the conv's basis path and the linears' weight halves are set at preparation
  impl->drop_graph();      // a captured graph holds the other kernels
}
template <class Impl> bool CudaEngineT<Impl>::mixed() const { return impl->mixed; }

template <class Impl> void CudaEngineT<Impl>::set_forward_schedule(int mode, bool retain) {
  auto& E = *impl;
  E.require_usable();
  using Schedule = typename Impl::ForwardSchedule;
  if (mode < 0 || mode > Schedule::Compact) throw std::invalid_argument("invalid forward schedule");
  if (mode && (sizeof(fp) != 4 || (E.mixed && mode <= Schedule::Four) || E.tf32 || !E.opt.spline || !E.prepared ||
               E.g.S != 1 || E.g.N <= 0 || E.g.E <= 0))
    throw std::invalid_argument("schedule requires one evaluated spline graph with compatible precision");
  auto& s = E.fwd_schedule;
  if (!mode && !s.enabled()) return;
  CK(cudaSetDevice(E.device));
  E.drop_graph();
  if (mode && mode <= Schedule::Four)
    for (auto& op : E.ops) op->prepare_forward_choices(E);
  // ASE may switch between two lists for the same structure. Retain
  // only a choice validated on the other density of this same model.
  s.secondary = retain && s.matches_graph(E) ? s.mode : 0;
  s.mixed = E.mixed;
  s.secondary_edges = s.edges;
  s.mode = mode;
  s.atoms = E.g.N;
  s.edges = E.g.E;
  s.elements = E.present;
  s.element_offsets = E.g.elem_ptr_h;
  s.applied_epoch = -1;
}

template <class Impl> std::map<std::string, int64_t> CudaEngineT<Impl>::forward_schedule_info() const {
  const auto& E = *impl;
  const auto& s = E.fwd_schedule;
  int applied = s.applied_epoch == E.graph_epoch ? s.select(E) : 0;
  if (!E.last_grads && applied == Impl::ForwardSchedule::Compact) applied = 0;
  std::map<std::string, int64_t> info{{"mode", s.mode}, {"atoms", E.g.N}, {"edges", E.g.E},
                                     {"applied", applied}};
#if !defined(__HIPCC__)
  int driver = 0, runtime = 0;
  CK(cudaDriverGetVersion(&driver));
  CK(cudaRuntimeGetVersion(&runtime));
  cudaDeviceProp p{};
  CK(cudaGetDeviceProperties(&p, E.device));
  info.insert({{"driver", driver}, {"runtime", runtime}, {"sm", p.major * 10 + p.minor},
               {"multiprocessors", p.multiProcessorCount}, {"l2", p.l2CacheSize},
               {"bus_bits", p.memoryBusWidth}, {"bytes", int64_t(p.totalGlobalMem)}});
#endif
  return info;
}
template <class Impl> void CudaEngineT<Impl>::set_tile_geometry(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("tile_geometry must be -1 (auto), 0 or 1");
  impl->geo_mode = mode;
  impl->plan_key[0] = -1;
  impl->geo_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int CudaEngineT<Impl>::tile_geometry() const { return impl->geo_mode; }
template <class Impl> void CudaEngineT<Impl>::set_atom_virial_output(uintptr_t p) { impl->atom_vir_out = reinterpret_cast<double*>(p); }
template <class Impl> void CudaEngineT<Impl>::set_stage_hook(std::function<void(int)> hook) {
  impl->stage_hook = std::move(hook);
}
template <class Impl> bool CudaEngineT<Impl>::geometry_tiled() const { return impl->geo_tiled; }
template <class Impl> void CudaEngineT<Impl>::set_lazy_tile_lists(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("lazy_tile_lists must be -1 (auto), 0 or 1");
  impl->lazy_mode = mode;
  impl->plan_key[0] = -1;
  impl->tile_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int CudaEngineT<Impl>::lazy_tile_lists() const { return impl->lazy_mode; }
template <class Impl> bool CudaEngineT<Impl>::tile_lists_lazy() const { return impl->lazy_lists; }
template <class Impl> void CudaEngineT<Impl>::set_keep_narrow(int64_t cols) {
  if (cols < 0) throw std::invalid_argument("keep_narrow must be non-negative (0: replay everything)");
  impl->narrow_keep = cols;
  impl->plan_key[0] = -1;
  impl->keep_key[0] = -1;
  impl->choose_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int64_t CudaEngineT<Impl>::keep_narrow() const { return impl->narrow_keep; }
template <class Impl> void CudaEngineT<Impl>::set_sender_chunk_rows(int64_t rows) {
  if (rows < 0) throw std::invalid_argument("sender_chunk_rows must be non-negative (0: one sender pass)");
  impl->sender_chunk = rows;
  impl->chunk_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int64_t CudaEngineT<Impl>::sender_chunk_rows() const { return impl->sender_chunk; }
template <class Impl> void CudaEngineT<Impl>::set_node_virial(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("node_virial must be -1 (auto), 0 or 1");
  impl->node_virial = mode;
  impl->drop_graph();
}
template <class Impl> int CudaEngineT<Impl>::node_virial() const { return impl->node_virial; }
template <class Impl> void CudaEngineT<Impl>::set_regen_edges(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("regen_edges must be -1 (auto), 0 or 1");
  impl->regen_mode = mode;
  if (!mode) {  // the cell list is only kept for regeneration
    impl->cl_xw = DBuf<double>();
    impl->cl_sys = DBuf<int32_t>();
    impl->cl_bin = DBuf<int32_t>();
    impl->cl_order = DBuf<int32_t>();
    impl->cl_bstart = DBuf<int32_t>();
    impl->cl_wrap = DBuf<int32_t>();
    impl->cl_inv = DBuf<int32_t>();
    impl->cl_tab = DBuf<char>();
    impl->cells_version = -1;
  }
  impl->plan_key[0] = -1;
  impl->tile_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> int CudaEngineT<Impl>::regen_edges() const { return impl->regen_mode; }
template <class Impl> void CudaEngineT<Impl>::set_owned_rows(int64_t n_owned, int64_t n_total) {
  if (n_owned >= 0 && n_owned > n_total) throw std::invalid_argument("set_owned_rows: more owned rows than rows");
  impl->owned_rows = n_owned < 0 ? -1 : n_owned;
  impl->owned_total = n_owned < 0 ? -1 : n_total;
  impl->core = false;
  impl->cover_full = false;
}
template <class Impl> void CudaEngineT<Impl>::set_core_rows(int64_t n_core, int64_t n_total) {
  if (n_core >= 0 && (!n_core || n_core > n_total))
    throw std::invalid_argument("set_core_rows: at least one core row and no more than the rows");
  set_owned_rows(n_core, n_total);
  impl->core = n_core >= 0;
}
template <class Impl> void CudaEngineT<Impl>::set_recompute_inputs(bool on) {
  impl->recompute_inputs = on;
  impl->plan_key[0] = -1;
  impl->keep_key[0] = -1;
  impl->choose_key[0] = -1;
  impl->drop_graph();
}
template <class Impl> bool CudaEngineT<Impl>::recompute_inputs() const { return impl->recompute_inputs; }
template <class Impl> void CudaEngineT<Impl>::set_regrow_tiles(bool on) {
  impl->regrow_tiles = on;
  impl->static_plan_ready = false;  // reset even when the tile chooser is currently disabled
  impl->choose_key[0] = -1;
}
template <class Impl> bool CudaEngineT<Impl>::regrow_tiles() const { return impl->regrow_tiles; }

static __global__ void k_fill_owned(int64_t n, fp v, fp* y, const uint8_t* __restrict__ ghost) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = ghost[i] ? fp(0) : v;
}

template <class Impl> std::map<std::string, int64_t> CudaEngineT<Impl>::memory_report() const {
  const auto& E = *impl;
  std::map<std::string, int64_t> m;
  auto bytes = [](const auto& buf) { return int64_t(buf.n * sizeof(*buf.p)); };
  std::vector<std::string> producer(E.values.size());
  if (producer.size() > 1) producer[0] = "sph", producer[1] = "r";
  for (const auto& op : E.ops)
    if (op->out >= 0 && size_t(op->out) < producer.size()) producer[size_t(op->out)] = op->tag;
  // per value: the size of its data and gradient; node_values: what is allocated, i.e. the planned arena
  // (whose buffers overlap by lifetime) plus any node value in its own buffer
  m["node_values"] = bytes(E.arena);
  // TM_HALO_OVERLAP: exchanges the conv overlapped with its interior rows (counts, not bytes)
  m["halo_overlap_fwd"] = E.hx_calls[0];
  m["halo_overlap_bwd"] = E.hx_calls[1];
  // TM_HALO_TIME: totals since the engine was made, microseconds (GPU wait per direction, callback wall time)
  E.hxt_drain();
  m["halo_gap_fwd_us"] = int64_t(1e3 * E.hxt_gap_ms[0]);
  m["halo_gap_bwd_us"] = int64_t(1e3 * E.hxt_gap_ms[1]);
  m["halo_cb_us"] = int64_t(1e3 * E.hxt_cb_ms);
  m["halo_rounds"] = E.hxt_rounds;
  m["node_arena_used"] = E.arena_used * int64_t(sizeof(fp));
  m["conv_blocks"] = E.blocks_planned;
  m["last_blocks"] = E.last_rows ? E.blocks_planned : 0;  // (TM_LAST_BLOCKS: the whole last layer in those blocks)
  m["core_rows"] = E.core_way;  // (set_core_rows: 1 the last layer ran for them alone, 2 for all rows)
  m["sph_blocks"] = E.sph_rows ? E.blocks_planned : 0;  // (TM_SPH_BLOCKS: the harmonics of one of them in memory)
  m["host_offload_streamed"] = 0;
  for (const auto& h : E.h_list)
    if (h.direct) m["host_offload_streamed"] += E.g.N * E.values[size_t(h.v)].width() * int64_t(sizeof(fp));
  for (size_t i = 0; i < E.values.size(); ++i) {
    const DValue& v = E.values[i];
    // dE/dR in R's buffer (TM_ATT_ALIAS); node values may share arena ranges by lifetime, which is not this
    const bool shared = v.kind == Kind::Edge && v.grad.p && v.grad.p == v.data.p;
    const int64_t b = bytes(v.data) + (shared ? 0 : bytes(v.grad));
    const int64_t owned = bytes(v.data.own) + bytes(v.grad.own);
    if (shared) m["edge_values_aliased"] += bytes(v.grad);
    m[v.kind == Kind::Edge ? "edge_values" : "node_values"] += v.kind == Kind::Edge ? b : owned;
    if (b) m["value " + std::to_string(i) + " " + producer[i]] = b;
  }
  const DGraph& g = E.g;
  m["n_nodes"] = g.N;
  m["n_edges"] = g.E;
  m["graph_scratch"] = bytes(g.scr_elem);
  for (const auto& b : g.scr) m["graph_scratch"] += bytes(b);
  m["graph_scratch_wide"] = g.wide_scratch ? 1 : 0;
  m["graph_scratch_lent"] = int64_t(g.loan_used);  // in dE/dvec's memory instead (TM_EDGE_SHARE)
  m["graph_shifts"] = bytes(g.ishp) + bytes(g.ish8) + bytes(g.ish32);
  m["cell_list"] = bytes(E.cl_xw) + bytes(E.cl_sys) + bytes(E.cl_bin) + bytes(E.cl_order) +
                   bytes(E.cl_bstart) + bytes(E.cl_wrap) + bytes(E.cl_inv) + bytes(E.cl_tab) + bytes(E.rg_key) +
                   bytes(E.rg_key2) + bytes(E.rg_val) + bytes(E.rg_val2) + bytes(E.rg_snd) + bytes(E.rg_sh) +
                   bytes(E.tile_snd) + bytes(E.tile_sh) + bytes(E.tile_snd1) + bytes(E.tile_sh1) + bytes(E.rg_seg) +
                   bytes(E.rg_tmp);
  m["graph"] = bytes(g.species) + bytes(g.system) + bytes(g.sender) + bytes(g.receiver) +
               bytes(g.send_edges32) + bytes(g.row_ptr) + bytes(g.send_ptr) + bytes(g.node_perm) +
               bytes(g.edge_perm) + bytes(g.edge_perm_keep) + bytes(g.sys_node_ptr) + bytes(g.sys_edge_ptr) +
               bytes(g.sys_nodes) + bytes(g.sys_edges) + g.rows_held();
  m["edge_geometry"] = bytes(g.vec) + bytes(g.r) + bytes(E.g_vec);
  m["outputs"] = bytes(E.final_node_energy) + bytes(E.vir_part) + bytes(E.geometry_error);
  m["long_range"] = bytes(E.lr_pos) + bytes(E.g_pos) + bytes(E.g_strain) + int64_t(lr_geom_bytes(E));
  m["graph_replay_staging"] = bytes(E.st_pos) + bytes(E.st_shift) + bytes(E.st_cells) + bytes(E.st_en) + bytes(E.st_fo) +
                              bytes(E.st_vi) + bytes(E.st_ne);
  for (const auto& kv : E.st_in) m["graph_replay_staging"] += bytes(kv.second);
  int64_t ws = 0, tables = 0;
  for (const auto& op : E.ops) {
    ws += int64_t(op->workspace_bytes());
    if (!E.prepared) continue;
    size_t n = 0;
    if (const char* mode = op->radial_mode(n)) {
      m["radial " + std::to_string(op->out) + " " + mode] = int64_t(n);
      tables += int64_t(n);
    }
  }
  m["spline_tables"] = tables;
  m["op_workspaces"] = ws;
  m["conv_basis_large"] = E.large_held();  // the first layer's basis products when over 4 GiB (TM_CONV_BASIS_MB)
  m["radial_exact_scratch"] = bytes(E.rex_scratch);
  // Diagnostics overlap op_workspaces and radial_exact_scratch; the estimate uses the actual largest tile.
  m["radial_exact_held"] = rex_held(E, &m);
  m["radial_exact_planned"] = E.active_tile_rows > 0 ? rex_view_need(E, g.E, E.tile_max_edges) : rex_need(E, g.E);
  m["conv_gh_edge"] = bytes(E.gh_edge);  // per-edge dE/dH rows of the conv sender pass (TM_CONV_GHBUF)
#if !defined(__HIPCC__)
  // Host selections and successful captures/replays, not buffer sizes (#1062).
  m["cuda_graph_captures"] = E.graph_captures;
  m["cuda_graph_replays"] = E.graph_replays;
  m["cuda_sender_fixed"] = E.sender_fixed;
  m["cuda_sender_atomic"] = E.sender_atomic;
  m["cuda_sender_rows"] = E.sender_rows;
  m["cuda_sender_other"] = E.sender_other;
  m["cuda_sender_overflows"] = E.sender_overflows;
#endif
  m["conv_gx"] = E.gx_held();  // fixed-point dE/dH sums of the conv receiver passes (#766, #1062)
  m["conv_gh_sub"] = E.gh_sub_held();  // scratch of the per-tile receiver block lists (tiled TM_CONV_GHBUF)
  m["conv_gh_room"] = E.gh_room;  // free + reusable bytes at the last choose_ghbuf evaluation (stable across calls)
  m["tile_arena"] = bytes(E.tile_arena);
  m["tile_lists"] = bytes(E.t_snodes) + bytes(E.t_sedges) + bytes(E.t_sptr) + bytes(E.c_snodes) + bytes(E.c_sedges) +
                    bytes(E.c_sptr) + bytes(E.ts_snodes) + bytes(E.ts_sedges) + bytes(E.ts_sptr) + bytes(E.ts_snodes1) +
                    bytes(E.ts_sedges1) + bytes(E.ts_sptr1);
  m["tile_edges"] = bytes(E.tile_y) + bytes(E.tile_gy) + bytes(E.tile_vec) + bytes(E.tile_r) + bytes(E.tile_dvec) +
                    bytes(E.tile_gr);
  m["conv_spline_loc"] = E.loc_held();  // per-edge spline locations of the conv passes (TM_CONV_LOC)
  m["conv_order_shared"] = E.ord_shared ? 1 : 0;  // with their ordered records in dE/dvec's memory (TM_EDGE_SHARE)
  m["node_forces"] = bytes(E.f_int) + bytes(E.w_node) + bytes(E.tile_w) + bytes(E.vir_acc);
  m["tile_rows_active"] = E.active_tile_rows;
  m["tile_atomic"] = E.tile_ga;
  m["tile_basis"] = std::count_if(E.ops.begin(), E.ops.end(), [](const auto& op) { return op->tile_dv(); });
  m["tile_basis_backwards"] = E.tile_dv_calls;  // tiled layers whose backward pass added dE/dvec themselves
  m["tile_compact"] = E.tile_compact_calls;  // tiles whose convolution wrote four gradient columns per edge
  m["tile_layers_once"] = std::count_if(E.tsegs.begin(), E.tsegs.end(), [](const auto& ts) { return ts.once; });
  m["tile_layers_again"] = std::count_if(E.tsegs.begin(), E.tsegs.end(), [](const auto& ts) { return ts.again; });
  m["domain_tiled"] = E.domain_tiled ? 1 : 0;  // a domain's owned rows did not run as one tile (DomainSystem)
  m["regen_active"] = E.regen_active ? 1 : 0;       // the last call regenerated its tiles' edges
  m["graph_searches"] = E.srch.calls;            // graphs the engine searched itself (prepare_graph_search)
  m["graph_search_sorts"] = E.srch.node_sorts;   // of which with newly sorted nodes
  m["graph_counts_only"] = g.counts_only ? 1 : 0;      // the graph holds row_ptr only (prepare_graph_counts)
  m["graph_edges_active"] = E.skin_rows ? E.active_count : 0;  // (TM_SKIN_ROWS) in the current list's first call
  m["host_offload_cache"] = E.h_held();                               // device: the row cache's bookkeeping
  m["host_offload_pinned"] = int64_t(E.h_host_n * sizeof(*E.h_host));  // host memory, not device
  m["tile_host_keep_pinned"] = int64_t(E.hk_host_n * sizeof(*E.hk_host));  // host keep (W2): host memory, not device
  m["tile_host_keep_tiles"] = E.hk_copied;  // tiles copied to host memory in the last call (all layers)
  m["tile_device_keep"] = bytes(E.hk_dev);  // device keep (TM_TILE_DEV_KEEP round 2): device memory
  m["tile_device_keep_tiles"] = E.hk_run ? E.hk_dev_tiles : 0;  // tiles kept there in the last call (all layers)
  m["graph_edges_kept"] = bytes(g.sender_keep) + bytes(g.ishp_keep);  // (TM_REGEN_ONCE: between calls)
  size_t free_b = 0, total_b = 0;
  if (cudaSetDevice(E.device) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    m["device_used"] = int64_t(total_b - free_b);
    m["device_total"] = int64_t(total_b);
  }
  (void)cudaGetLastError();
  return m;
}
template <class Impl> void CudaEngineT<Impl>::set_input_ptr(int id, uintptr_t ptr, int64_t n, bool per_system) {
  impl->inputs[id] = {reinterpret_cast<const double*>(ptr), n, per_system};
}
namespace {
// CudaIO.slots pads the positions and the nine cell entries separately to 16 bytes.
constexpr int64_t cell_word(int64_t n) { return 3 * n + (n & 1); }
constexpr int64_t image_words(int64_t n) { return cell_word(n) + 10; }

bool short_geometry(const CudaEngineImpl& E, int64_t n, int64_t edges) {
  static const bool automatic = !env_flag("TM_DETERMINISTIC") && !std::getenv("TM_CONV_LOC") &&
                                !std::getenv("TM_CONV_ORDER") && !std::getenv("TM_FUSE");
  return automatic && E.sm80 && E.n_sm == 108 && n > 0 && n <= 768 && edges >= 32 * n && edges <= 96 * n;
}

void throw_geometry_error(int error) {
  if (error & 1) throw std::runtime_error("geometry: nonfinite position, shift, displacement or squared distance");
  if (error & 2) throw std::runtime_error("geometry: coincident atoms on an edge");
  if (error & 4) throw std::runtime_error("geometry: edge distance is too small to evaluate safely");
  if (error & 32)
    throw std::runtime_error("regenerated edges do not match the graph's row degrees (regen_edges needs the cell list of the "
                             "search that built the graph, and a symmetric list)");
}
}  // namespace
template <class Impl> void CudaEngineT<Impl>::check_geometry() const {
  auto& E = *impl;
  E.require_usable();
  if (!E.geometry_error.p) return;  // no evaluation yet
  int error = 0;
  try {
    CK(cudaSetDevice(E.device));
    CK(cudaMemcpyAsync(&error, E.geometry_error.p, sizeof(error), cudaMemcpyDeviceToHost, E.stream));
    CK(cudaStreamSynchronize(E.stream));
  } catch (const cuda_detail::ContextLost&) {
    E.fail(E.stream, true);
  } catch (const cuda_detail::RuntimeError&) {
    E.fail(E.stream);
  }
  throw_geometry_error(error);
}
template <class Impl> void CudaEngineT<Impl>::check_geometry_synced() const {
  auto& E = *impl;
  E.require_usable();
  if (!E.geometry_error_h) return check_geometry();
  throw_geometry_error(*E.geometry_error_h);
}
template <class Impl>
void CudaEngineT<Impl>::compute_io(int64_t N, int64_t Ne, int64_t S, uintptr_t positions, uintptr_t species,
                                   uintptr_t system, uintptr_t sender, uintptr_t receiver, uintptr_t shifts,
                                   int64_t nl_version, bool need_forces, bool need_virial, uintptr_t energy,
                                   uintptr_t forces, uintptr_t virial, uintptr_t stream, uintptr_t in_host,
                                   uintptr_t in_dev, int64_t in_bytes, uintptr_t out_host, uintptr_t out_dev,
                                   int64_t out_bytes, bool static_io, uintptr_t image_cells, bool sync) {
  auto& E = *impl;
  E.require_usable(!E.graph_only);
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  static const bool gx_defer = env_on("TM_GX_DEFER");
  uintptr_t packed_input = 0;
  if (in_bytes > 0) {
    try {
      CK(cudaSetDevice(E.device));
#if !defined(__HIPCC__)
      // Only a synchronous call can borrow a mapped source. A rebuild can
      // order nodes before geometry, so it must still upload the slots eagerly.
      static const bool stage = env_on("TM_SM80_IMAGE_STAGE") && env_on("TM_GEOM_STAGE");
      const bool image = stage && image_cells && N >= 64 && short_geometry(E, N, Ne) &&
                         E.g.internal_shifts && E.gwarm[3] == nl_version && E.opt.spline && !E.tf32 &&
                         in_dev && !((in_host | in_dev) & 15) && image_cells > in_dev &&
                         image_cells - in_dev == uintptr_t(8 * cell_word(N)) &&
                         in_bytes == 8 * image_words(N) && !E.g.counts_only && !E.g.counts_built &&
                         !E.regen_active && !E.alch_on && !E.repeated_weights && !E.field_model && !E.atom_vir_out &&
                         !E.tile_rows && !E.ckpt_user && !E.checkpoint && E.owned_rows < 0 && !profile_enabled();
      const bool xyz = !image_cells && !E.g.internal_shifts && N >= 16 && N <= 128 && in_bytes == 24 * N;
      if (sync && gx_defer && !out_dev && out_host && out_bytes > 0 && static_io && (image || xyz) &&
          need_forces && need_virial && S == 1 && in_host && in_dev == positions &&
          nl_version >= 0 && nl_version == E.version && E.prepared &&
          N == E.g.N && Ne == E.g.E && E.g.S == S && !E.lr && !E.halo.on && !E.active_tile_rows &&
          !E.split_rows(N) && E.g.owned_built == -1 && !E.g.split3 &&
          E.inputs.empty() && !E.stage_hook && !E.graph_only && E.geometry_error_mapped &&
          sizeof(fp) == 4 && E.sh_lmax == 3) {
        cudaPointerAttributes attr{};
        CK(cudaPointerGetAttributes(&attr, reinterpret_cast<void*>(in_host)));
        if (attr.type == cudaMemoryTypeHost && uintptr_t(attr.devicePointer) == in_host) packed_input = in_host;
      }
#endif
      if (!packed_input)
        CK(cudaMemcpyAsync((void*)in_dev, (const void*)in_host, size_t(in_bytes), cudaMemcpyHostToDevice, st));
    } catch (const cuda_detail::ContextLost&) {
      E.fail(st, true);
    } catch (const cuda_detail::RuntimeError&) {
      E.fail(st);
    }
  }
  struct Reset {  // (as the Python caller's set_image_cells / set_static_io around compute_ptr)
    Impl& e;
    ~Reset() {
      e.image_cells = nullptr;
      e.static_io = false;
    }
  } reset{E};
  E.image_cells = reinterpret_cast<const double*>(image_cells);
  E.static_io = static_io;
  // compute_graph only consumes the packed host results. The device
  // staging allocation begins at energy and is scratch on these calls.
  const bool host_only = !out_dev && out_bytes > 0;
  if (host_only) out_dev = energy;
  auto copy_out = [&] {
    if (out_bytes <= 0) return;
    try {
      CK(cudaMemcpyAsync((void*)out_host, (const void*)out_dev, size_t(out_bytes), cudaMemcpyDeviceToHost, st));
    } catch (const cuda_detail::ContextLost&) {
      E.fail(st, true);
    } catch (const cuda_detail::RuntimeError&) {
      E.fail(st);
    }
  };
  // TM_GX_DEFER (#746; 0 off): a synchronised call reads the fixed-point flags (#766) after its own synchronisation
  // instead of compute's extra one (conv_gx_overflow); a flagged call is computed again as compute would, same bits
  // The ASE image-cell path consumes only host outputs. Other asynchronous
  // callers still need the device results, including explicit device graphs.
  if ((sync || (host_only && image_cells && E.sm100)) && gx_defer) {
    const bool packed = host_only && out_host && E.geometry_error_mapped && static_io &&
                        S == 1 && N > 0 && N <= (E.sm100 ? 1280 : 768) && need_forces && need_virial &&
                        forces >= energy && virial >= energy && out_bytes >= 24 * N + 80 &&
                        forces - energy <= uintptr_t(out_bytes - 24 * N) && virial - energy <= uintptr_t(out_bytes - 72);
    compute_once(N, Ne, S, positions, species, system, sender, receiver, shifts, nl_version, need_forces, need_virial,
                 energy, forces, virial, 0, stream, packed ? &out_host : nullptr, packed_input);
    if (packed && !out_host) out_bytes = 0;  // replay already wrote the host slots
    int nf = 0;
    if (!E.graph_only && E.outputs_ready) {
      try {
        E.stream = st;
        nf = conv_gx_flags_enqueue(E);
      } catch (const cuda_detail::ContextLost&) {
        E.fail(st, true);
      } catch (const cuda_detail::RuntimeError&) {
        E.fail(st);
      }
    }
    if (nf < 0) {  // (more convs than the pinned flags hold: compute's check)
      bool again = false;
      try {
        again = conv_gx_overflow(E);
      } catch (const cuda_detail::ContextLost&) {
        E.fail(st, true);
      } catch (const cuda_detail::RuntimeError&) {
        E.fail(st);
      }
      if (again)
        compute(N, Ne, S, positions, species, system, sender, receiver, shifts, nl_version, need_forces, need_virial,
                energy, forces, virial, 0, stream);
      nf = 0;
    }
    copy_out();
    if (nf > 0) {
      bool again = false;
      try {
        CK(cudaStreamSynchronize(st));
        again = conv_gx_flags_read(E);
      } catch (const cuda_detail::ContextLost&) {
        E.fail(st, true);
      } catch (const cuda_detail::RuntimeError&) {
        E.fail(st);
      }
      if (again) {  // (compute's loop from here: it checks the recomputed call itself)
        compute(N, Ne, S, positions, species, system, sender, receiver, shifts, nl_version, need_forces, need_virial,
                energy, forces, virial, 0, stream);
        copy_out();
      }
    }
    if (sync) finish_io(stream);
    return;
  }
  compute(N, Ne, S, positions, species, system, sender, receiver, shifts, nl_version, need_forces, need_virial, energy,
          forces, virial, 0, stream);
  copy_out();
  if (sync) finish_io(stream);
}
template <class Impl> void CudaEngineT<Impl>::finish_io(uintptr_t stream) const {
  auto& E = *impl;
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  // A caller can switch devices between submission and collection.
  // In particular, stream zero refers to the current device's default stream.
  struct RestoreDevice {
    int index = -1;
    ~RestoreDevice() { if (index >= 0) (void)cudaSetDevice(index); }
  } restore;
  try {
    int current;
    CK(cudaGetDevice(&current));
    if (current != E.device) {
      CK(cudaSetDevice(E.device));
      restore.index = current;
    }
    CK(cudaStreamSynchronize(st));
  } catch (const cuda_detail::ContextLost&) {
    E.fail(st, true);
  } catch (const cuda_detail::RuntimeError&) {
    E.fail(st);
  }
  check_geometry_synced();
}
// fp64 fixed-point dE/dH (#766): a conv whose pass flagged a contribution it cannot hold (dE/dH NaN) takes the
// per-edge rows from then on, and the call is computed again (identical runs either way: never the float atomics).
// Only calls that may have taken that pass wait for the stream here (conv_gx_overflow).
template <class Impl> void CudaEngineT<Impl>::compute(int64_t N, int64_t Ne, int64_t S, uintptr_t positions,
                                                     uintptr_t species, uintptr_t system, uintptr_t sender,
                                                     uintptr_t receiver, uintptr_t shifts, int64_t nl_version,
                                                     bool need_forces, bool need_virial, uintptr_t energy,
                                                     uintptr_t forces, uintptr_t virial, uintptr_t node_energy,
                                                     uintptr_t stream) {
  auto& E = *impl;
  for (;;) {  // (ends: each repeat takes at least one more conv off the fixed point)
    compute_once(N, Ne, S, positions, species, system, sender, receiver, shifts, nl_version, need_forces, need_virial,
                 energy, forces, virial, node_energy, stream);
    if (E.graph_only || !E.outputs_ready) return;
    const cudaStream_t user = reinterpret_cast<cudaStream_t>(stream);
    bool again = false;
    try {
      E.stream = user;
      again = conv_gx_overflow(E);
    } catch (const cuda_detail::ContextLost&) {
      E.fail(user, true);
    } catch (const cuda_detail::RuntimeError&) {
      E.fail(user);
    }
    if (!again) return;
  }
}
template <class Impl> void CudaEngineT<Impl>::compute_once(int64_t N, int64_t Ne, int64_t S, uintptr_t positions, uintptr_t species,
                         uintptr_t system, uintptr_t sender, uintptr_t receiver, uintptr_t shifts,
                         int64_t nl_version, bool need_forces, bool need_virial, uintptr_t energy,
                         uintptr_t forces, uintptr_t virial, uintptr_t node_energy,
                         uintptr_t stream, uintptr_t* packed_output, uintptr_t packed_input) {
  auto& E = *impl;
  // Consume on entry, including calls that only prepare a graph or fail before launching.
  const bool held_plan = E.static_plan_ready;
  E.static_plan_ready = false;
  struct OrderPos {  // the spatial order's positions serve this call's graph build only
    CudaEngineImpl& e;
    ~OrderPos() { e.order_pos = nullptr; }
  } order_guard{E};
  if (positions) E.order_pos = reinterpret_cast<const double*>(positions);
  E.require_usable(!E.graph_only);  // (prepare_graph may run before set_halo is repaired)
  const cudaStream_t user = reinterpret_cast<cudaStream_t>(stream);
  E.outputs_ready = false;
  struct Ready {  // add_output values can be read after a call that evaluated the model and returned normally
    CudaEngineImpl& e;
    int n_exc = std::uncaught_exceptions();
    ~Ready() {
      if (std::uncaught_exceptions() == n_exc && !e.graph_only) e.outputs_ready = true;
    }
  } ready{E};
  std::unique_lock<std::mutex> alone;
  if (E.shared_ws) alone = std::unique_lock<std::mutex>(E.shared_ws->busy);
  try {
  E.alch = false;  // this call's alchemical flag, set below once the graph is known
  E.alch_grad_ready = false;
  CK(cudaSetDevice(E.device));
  E.stream = user;
  CB(cublasSetStream(E.blas, E.stream));
  if (E.shared_ws) E.take_workspace();
  DGraph& g = E.g;
  CudaProf prof(E.stream);
  if (prof.on) {
    E.prof_begin = [&prof](const char* n) { prof.begin(n); };
    E.prof_end = [&prof] { prof.end(); };
  } else {
    E.prof_begin = nullptr;
    E.prof_end = nullptr;
  }

  prof_mark("compute: begin");
  if (!E.prepared) {  // (before the first plan; idempotent)
    fold_node_divs(E);
    fuse_node_ops(E);
    compose_linears(E);
    fuse_edge_sums(E);
  }
  // A graph-only call returns before preparation. Generating and hashing
  // every JIT source here would repeat that work at the first evaluation.
  // The evaluation still prefetches before constructing its spline tables.
  if (!E.prepared && !(E.sm100 && E.graph_only) && cuda_detail::NvrtcPrefetch::threads() > 1) {
    for (auto& op : E.ops) op->prefetch_jit(E, N);
    tc5_prefetch(E);
    cuda_detail::NvrtcPrefetch::get().flush();
  }
  // ------------------------------------------------ graph (host sort on NL change)
  const auto t_graph0 = std::chrono::steady_clock::now();
  {  // halo overlap, read per call: TM_HALO_OVERLAP when set, else halo_overlap (default off); 0 off, 1 overlap,
     // 2 its node order only
    const char* v = std::getenv("TM_HALO_OVERLAP");
    E.hx = v && *v ? std::max(0, std::min(2, std::atoi(v))) : std::max(0, E.hx_user);
    if (E.core) E.hx = 0;  // (no halo)
    // a polar model's long-range sums go through the halo's all-reduce (set_halo_allreduce) from inside the
    // ops: with the overlap it could run while the transfer thread is in NCCL, and the ranks' collectives would
    // interleave in different orders. Keep the overlap's order and tiles (mode 2, the same bits) without the overlap.
    if (E.hx == 1 && E.halo.allreduce) E.hx = 2;
    E.hx_warm = E.hx_warm || E.hx_ran;  // an earlier call ran in the overlap's order: overlap from now on (warm-up)
    const char* t = std::getenv("TM_HALO_TIME");  // the exchanges' exposed time (memory_report: halo_gap_*_us)
    E.hxt = t && *t && std::strcmp(t, "0") != 0;
    E.hxt_drain();  // the previous call's rounds
  }
  const bool rebuild = nl_version < 0 || nl_version != E.version || N != g.N || Ne != g.E || S != g.S ||
                       (E.split_rows(N) ? E.owned_rows : -1) != g.owned_built ||
                       (E.split_rows(N) && E.hx > 0) != g.split3;
  // Updating grid sizes in place can leave a slower executable on short
  // graphs. Only re-instantiate on a size change, never for a fixed-size
  // trajectory. An explicit TM_GRAPH_UPDATE still has precedence.
  if (rebuild && E.gexec && sizeof(fp) == 4 && g.S == 1 && S == 1 && N != g.N &&
      N >= 128 && N <= 768 && !E.split_rows(N) && !E.halo.on && !std::getenv("TM_GRAPH_UPDATE")) {
    const bool ampere = E.sm80 && E.n_sm == 108;
    const bool resize = (ampere || (E.sm100 && E.n_sm == 148)) && env_on("TM_GRAPH_RESIZE");
    if (resize) {
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "cuda graph: fresh executable on resize %lld -> %lld\n", (long long)g.N, (long long)N);
      E.drop_graph();
    }
  }
  if (rebuild || !E.prepared) E.stale_graph();
  g.shift_width = -1;  // set by this call's device build when it checks the image indices (prepare_graph)
  if (rebuild) g.counts_only = g.counts_built = false;
  // graphs from TM_DEVICE_GRAPH_EDGES (default 1) edges are built on the device: with its scratch kept between
  // builds and no synchronisation of its own the device build is at least as fast as the host build at every size,
  // with the same bits; only an empty list and any graph the device check rejects (for the host path's exact error)
  // go to the host
  static const int64_t device_graph_edges = [] {
    const char* v = std::getenv("TM_DEVICE_GRAPH_EDGES");
    return v ? std::atoll(v) : int64_t(1);
  }();
  bool built = false;
  const bool counts_build = rebuild && E.counts_in;  // prepare_graph_counts: no edge arrays at all
  // a graph from the caller's edge arrays is sorted with int32 edge ids (edge_perm, transposes); beyond 2^31 edges
  // only the counts-only graph (tiles regenerate their edges with tile-local ids) is possible
  if (rebuild && !counts_build && Ne > int64_t(std::numeric_limits<int32_t>::max()))
    throw std::invalid_argument("a graph given as edge arrays must have fewer than 2^31 edges (" + std::to_string(Ne) +
                                "); larger graphs need the counts-only graph (prepare_graph_counts)");
  // A failed call invalidates the native graph even if a caller still holds its version.
  const bool searched = rebuild && E.srch.built;  // prepare_graph_search: the arrays are filled
  if (rebuild && !counts_build && !searched && Ne > 0 && (!sender || !receiver))
    throw std::invalid_argument("no matching graph for these edges: call prepare_graph again");
  if (rebuild && !searched) {
    // Decide once for this graph, including lazy transpose and virial lists.
    // Check headroom before retaining any extra buffers. A move to a different
    // layout or a counts-only graph must give that memory back.
    static const bool scratch = env_on_prefix("TM_GRAPH_SCRATCH");
    bool wide = scratch && sizeof(fp) == 4 && (E.sm80 || E.sm100) && !counts_build && !(E.split_rows(N) && E.hx > 0) &&
                S == 1 && N >= 2048 && N <= 65536 && Ne >= device_graph_edges &&
                Ne > g.scratch_limit && Ne <= (int64_t(1) << 23);
    const bool check_free = !counts_build && Ne >= device_graph_edges && Ne >= (int64_t(1) << 20);
    // The device build needs about 20 bytes per edge of scratch (sort keys, values, CUB temporaries). The
    // node arena and the tile buffers are not used during a rebuild and are sized again by the plan, so give
    // them back first when free memory is short (large tiled systems).
    // Do not query memory on the ordinary small-list path.
    if (wide || check_free) {
      size_t free_b = 0, total_b = 0;
      CK(cudaMemGetInfo(&free_b, &total_b));
      if (wide && free_b < uint64_t(E.reserve_ext) + (uint64_t(2) << 30) + 64 * uint64_t(Ne)) wide = false;
      if (check_free && double(free_b) < 1.25 * 24.0 * double(Ne)) E.release_workspace();
    }
    if (g.wide_scratch && !wide) g.release_scratch();
    g.wide_scratch = wide;
    g.loan = {};
    g.loan_used = 0;
    if (!counts_build) E.lend_scratch(N, Ne);
  }
  if (searched) {
    if (g.wide_scratch) g.release_scratch();
    g.loan = {};
    built = true;
  } else if (counts_build) {
    built = build_graph_counts_device(E, N, Ne, S, reinterpret_cast<const int32_t*>(species),
                                      reinterpret_cast<const int32_t*>(system),
                                      reinterpret_cast<const int64_t*>(E.counts_in),
                                      reinterpret_cast<const int64_t*>(E.counts_ghost_in));
    if (!built) throw std::invalid_argument("prepare_graph_counts: invalid species, system or atom count");
  } else if (rebuild && Ne >= device_graph_edges)
    built = build_graph_device(E, N, Ne, S, reinterpret_cast<const int32_t*>(species),
                               reinterpret_cast<const int32_t*>(system), reinterpret_cast<const int32_t*>(sender),
                               reinterpret_cast<const int32_t*>(receiver),
                               E.graph_only ? reinterpret_cast<const int32_t*>(shifts) : nullptr);
  if (built) {
    g.N = N;
    g.E = Ne;
    g.S = S;
    E.version = nl_version;
    ++E.graph_epoch;

  }
  if (rebuild && !built) {
    std::vector<int32_t> sp(N), sy(N), sn(Ne), rc(Ne);
    if (N) {
      CK(cudaMemcpyAsync(sp.data(), (const void*)species, N * 4, cudaMemcpyDeviceToHost, E.stream));
      CK(cudaMemcpyAsync(sy.data(), (const void*)system, N * 4, cudaMemcpyDeviceToHost, E.stream));
    }
    if (Ne) {
      CK(cudaMemcpyAsync(sn.data(), (const void*)sender, Ne * 4, cudaMemcpyDeviceToHost, E.stream));
      CK(cudaMemcpyAsync(rc.data(), (const void*)receiver, Ne * 4, cudaMemcpyDeviceToHost, E.stream));
    }
    CK(cudaStreamSynchronize(E.stream));
    // owned rows set: sort by (ghost, species); only valid species are keyed (the host build reports others)
    bool split = E.split_rows(N);
    for (int64_t i = 0; split && i < N; ++i) split = sp[size_t(i)] >= 0 && sp[size_t(i)] < E.n_elements;
    // TM_HALO_OVERLAP: (interior, boundary, ghost) x species; a boundary row has a ghost sender
    const bool split3 = split && E.hx > 0;
    if (split3) {
      std::vector<uint8_t> bnd(size_t(N), 0);
      for (int64_t e = 0; e < Ne; ++e) {
        const int64_t s = sn[size_t(e)], r = rc[size_t(e)];
        if (s >= E.owned_rows && s < N && r >= 0 && r < E.owned_rows) bnd[size_t(r)] = 1;
      }
      for (int64_t i = 0; i < N; ++i) sp[size_t(i)] += E.n_elements * (i >= E.owned_rows ? 2 : bnd[size_t(i)] ? 1 : 0);
    } else if (split) {
      for (int64_t i = E.owned_rows; i < N; ++i) sp[size_t(i)] += E.n_elements;
    }
    build_graph_host_split(E.hg, E.node_perm, E.node_inv, E.edge_perm, E.n_elements, split3 ? 3 : split ? 2 : 1, N,
                           Ne, S, sp.data(), sy.data(), sn.data(), rc.data());
    // per-system node / edge lists (internal ids) for deterministic reductions
    std::vector<int64_t> snp(S + 1, 0), sep(S + 1, 0);
    for (int64_t j = 0; j < N; ++j) snp[E.hg.system[j] + 1]++;
    for (int64_t e = 0; e < Ne; ++e) sep[E.hg.system[E.hg.receiver[e]] + 1]++;
    for (int64_t s = 0; s < S; ++s) {
      snp[s + 1] += snp[s];
      sep[s + 1] += sep[s];
    }
    std::vector<int32_t> sn_list(N), se_list(Ne);
    {
      std::vector<int64_t> cn(snp.begin(), snp.end() - 1), ce(sep.begin(), sep.end() - 1);
      for (int64_t j = 0; j < N; ++j) sn_list[cn[E.hg.system[j]]++] = int32_t(j);
      for (int64_t e = 0; e < Ne; ++e) se_list[ce[E.hg.system[E.hg.receiver[e]]]++] = int32_t(e);
    }
    g.N = N;
    g.E = Ne;
    g.S = S;
    g.elem_ptr_h = E.hg.elem_ptr;
    g.n_active = split3 ? E.hg.elem_ptr[size_t(2 * E.n_elements)] : split ? E.hg.elem_ptr[size_t(E.n_elements)] : N;
    g.n_interior = split3 ? E.hg.elem_ptr[size_t(E.n_elements)] : -1;
    g.split3 = split3;
    g.owned_built = split ? E.owned_rows : -1;
    g.species.upload(E.hg.species);
    g.system.upload(E.hg.system);
    g.sender.upload(E.hg.sender);
    g.receiver.upload(E.hg.receiver);
    g.row_ptr.upload(E.hg.row_ptr);
    E.row_ptr_h = E.hg.row_ptr;
    g.send_ptr.upload(E.hg.send_ptr);
    g.send_edges32.upload(E.hg.send_edges);
    g.has_transpose = g.has_sys_edges = g.has_receiver = true;
    g.node_perm.upload(E.node_perm);
    g.edge_perm.upload(E.edge_perm);
    g.sys_node_ptr.upload(snp);
    g.sys_edge_ptr.upload(sep);
    g.sys_nodes.upload(sn_list);
    g.sys_edges.upload(se_list);
    E.version = nl_version;
    ++E.graph_epoch;

  }
  auto host_last = t_graph0;
  auto host_mark = [&](int k) {  // TM_PROFILE: host phases since the last mark
    const auto now = std::chrono::steady_clock::now();
    auto& last = host_last;
    prof.host_ph[k] += std::chrono::duration<fp, std::milli>(now - last).count();
    last = now;
  };
  host_mark(0);
  prof_mark("compute: graph built");
  if (rebuild && detail::extend_present_elements(E.present, g.elem_ptr_h, E.n_elements)) E.prepared = false;
  if (rebuild && !searched) g.list_cutoff = nl_version >= 0 && nl_version == E.given_version ? E.given_cutoff : 0;
  if (rebuild && g.rows_held() > (int64_t(64) << 20)) g.release_rows();  // (room for the next plan, whatever it is)
  if (rebuild) g.internal_shifts = counts_build || searched;  // rebuilt from caller arrays: the caller's shifts are read (counts-only: regenerated)
  if (E.graph_only) {  // prepare_graph: keep the image shifts in internal order, then stop
    // TM_GRAPH_PREP=0: read the width flag after packing (one more synchronisation) and free edge_perm every rebuild
    static const bool fast_prep = env_on_prefix("TM_GRAPH_PREP");
    const int w = fast_prep ? g.shift_width : -1;
    g.shift_width = -1;
    if (rebuild && shifts && Ne && w >= 0) {
      // the device build's check already read the indices' width with its flags, so the packing needs no flag,
      // no synchronisation and no allocation of its own (same kernels and bits as below)
      if (w == 0) {
        g.ish32 = DBuf<int32_t>();
        g.ish8 = DBuf<int8_t>();
        g.ishp.ensure(size_t(Ne));
        k_own_shifts_packed<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, g.edge_perm.p, (const int32_t*)shifts,
                                                                    g.ishp.p, nullptr);
      } else {
        g.ishp = DBuf<uint8_t>();
        if (w == 1) {
          g.ish32 = DBuf<int32_t>();
          g.ish8.ensure(size_t(3 * Ne));
        } else {
          g.ish8 = DBuf<int8_t>();
          g.ish32.ensure(size_t(3 * Ne));
        }
        k_own_shifts<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, g.edge_perm.p, (const int32_t*)shifts,
                                                             w == 1 ? g.ish8.p : nullptr, w == 2 ? g.ish32.p : nullptr,
                                                             nullptr);
      }
      CK(cudaGetLastError());
      // edge_perm must be empty here. Keep its buffer separately for the
      // next build when the graph can retain its temporary allocations.
      if ((Ne <= g.scratch_limit || g.wide_scratch) && !g.edge_perm_keep.p)
        g.edge_perm_keep = std::move(g.edge_perm);  // (a swap with the empty keep: edge_perm is now empty)
      else
        g.edge_perm = DBuf<int32_t>();
      g.internal_shifts = true;
    } else if (rebuild && shifts && Ne) {
      DBuf<int> wide;
      wide.ensure(1);
      CK(cudaMemsetAsync(wide.p, 0, sizeof(int), E.stream));
      g.ish32 = DBuf<int32_t>();
      g.ish8 = DBuf<int8_t>();
      g.ishp.ensure(size_t(Ne));
      k_own_shifts_packed<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, g.edge_perm.p, (const int32_t*)shifts, g.ishp.p,
                                                                  wide.p);
      int h = 0;
      CK(cudaMemcpyAsync(&h, wide.p, sizeof(int), cudaMemcpyDeviceToHost, E.stream));
      CK(cudaStreamSynchronize(E.stream));
      if (h) {  // an index beyond [-1, 1] (cells shorter than the cutoff): three int8
        g.ishp = DBuf<uint8_t>();
        CK(cudaMemsetAsync(wide.p, 0, sizeof(int), E.stream));
        g.ish8.ensure(size_t(3 * Ne));
        k_own_shifts<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, g.edge_perm.p, (const int32_t*)shifts, g.ish8.p,
                                                             nullptr, wide.p);
        CK(cudaMemcpyAsync(&h, wide.p, sizeof(int), cudaMemcpyDeviceToHost, E.stream));
        CK(cudaStreamSynchronize(E.stream));
      }
      if (h) {  // an index beyond int8: keep int32
        g.ish8 = DBuf<int8_t>();
        g.ish32.ensure(size_t(3 * Ne));
        k_own_shifts<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, g.edge_perm.p, (const int32_t*)shifts, nullptr,
                                                             g.ish32.p, nullptr);
        CK(cudaStreamSynchronize(E.stream));
      }
      g.edge_perm = DBuf<int32_t>();
      g.internal_shifts = true;
    }
    return;
  }
  if (g.internal_shifts && Ne && !E.image_cells)
    throw std::invalid_argument("a graph prepared with image shifts needs the cells of every call");
  struct Core {  // (on every way out)
    CudaEngineImpl& E;
    ~Core() {
      if (E.core_on) E.repeated_weights = nullptr;
      E.core_on = false;
    }
  } core_guard{E};
  if (E.core && E.split_rows(N)) {
    if (E.repeated_weights || E.alch_on || E.halo.on || E.lr || E.atom_vir_out || E.tile_rows || !E.out_values.empty() ||
        !E.grad_out_values.empty())
      throw std::invalid_argument("core rows do not run with weights, a domain halo, long-range ops, per-atom virials, "
                                  "receiver tiles or values of the graph read out");
    E.core_on = true;
  }
  if (E.repeated_weights && (N != E.repeated_n || !repeated_allowed()))
    throw std::invalid_argument("repeated weights require one entry per node on an eligible graph");
  if (E.alch_on) {  // alchemical weights: the untiled plan of a graph from the caller's edge arrays
    if (E.alch_N != N || E.alch_E != Ne)
      throw std::invalid_argument("alchemical weights: one node weight per atom and one edge weight per edge needed");
    if (E.halo.on || E.lr || E.atom_vir_out || E.split_rows(N))
      throw std::invalid_argument("alchemical weights do not run with a domain halo, owned rows, long-range ops or "
                                  "per-atom virials");
    if (E.tile_rows > 0 && E.tile_rows < N)
      throw std::invalid_argument("alchemical weights run untiled: set tile_rows to 0");
    if (Ne && (!g.edge_perm.p || g.internal_shifts || g.counts_only))
      throw std::invalid_argument("alchemical weights need a graph built from the caller's edge arrays (not "
                                  "prepare_graph or prepare_graph_counts)");
    E.alch = true;
  }
  E.full_view();
  if (!E.prepared) {
    prof_mark("compute: prepare ops begin");
    prepare_ops(E);
    prof_mark("compute: prepare ops end");
  }
  for (auto& op : E.ops) op->poll_jit(E, N);
  // (per-view weights, TM_REX_VIEW: a call whose untiled plan does not fit tiles, and its tiles hold the weights
  // of their own edges; the tile chooser then reports what does not fit)
  const bool rex_tiles = rex_view_on() && (E.auto_tile || E.tile_rows > 0);
  if (const int64_t rex = rex_tiles ? 0 : rex_need(E, Ne); rex > 0) {
    // The exact radial MLP (radial="exact" or the spline-budget fallback) keeps its weights for every edge in an
    // untiled call: say so up front instead of failing inside its forward
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const double room = double(free_b) + double(rex_held(E));
    if (double(rex) > room) {
      char buf[768];
      snprintf(buf, sizeof buf,
               "CUDA out of memory: the exact radial MLP (radial=\"exact\", or the fallback when the spline tables "
               "exceed spline_mem_budget) keeps the radial weights of every edge on the GPU, %.1f KB per edge: "
               "%.2f GiB for %lld edges, with %.2f GiB available, and receiver tiling (which computes them per tile) is "
               "off. Let the spline "
               "tables fit (raise spline_tol or spline_mem_budget with model.engine.set_options, or use fewer "
               "distinct elements), or use a smaller system or more GPUs.",
               double(rex - rex_need(E, 0)) / double(std::max<int64_t>(Ne, 1)) / 1024.0, double(rex) / 1073741824.0,
               (long long)Ne, room / 1073741824.0);
      throw cuda_detail::OutOfMemory(buf);
    }
  }
  // A synchronous packed call can reuse the last untiled plan on an unchanged graph.
  // Check the chooser separately: regrowing tiles can invalidate it without dropping
  // the capture. Keep the normal edge allocation, IO address and graph replay checks.
  static const bool static_plan = env_on("TM_SM80_STATIC_PLAN");
  const bool can_hold = static_plan && sizeof(fp) == 4 && E.sm80 && !E.tf32 && E.opt.spline &&
                        packed_output && E.static_io && S == 1 && N > 0 && N <= 768 && Ne > 0 && nl_version >= 0 &&
                        need_forces && need_virial && !node_energy && !E.atom_vir_out && !E.lr && !E.field_model &&
                        !E.halo.on && E.owned_rows < 0 && !E.stage_hook && !prof.on && !E.alch && !E.repeated_weights &&
                        E.inputs.empty() && E.out_values.empty() && E.grad_out_values.empty() &&
                        !g.counts_only && !g.counts_built && !E.sender_chunk && !E.tile_rows && !E.ckpt_user;
  const int64_t untiled[8] = {N, 0, 1, 0, 0, nl_version, 0, 0};  // plan() with gradients and no offload or replay
  const int64_t capture[9] = {N, Ne, 1, nl_version, 1, 1, 0, int64_t(E.image_cells != nullptr), E.lr_epoch};
  const bool reuse_plan = held_plan && can_hold && !rebuild && E.gexec &&
                          std::equal(capture, capture + 9, E.gkey) && std::equal(untiled, untiled + 8, E.plan_key) &&
                          (!E.auto_tile || (E.choose_key[0] == N && !E.chosen_rows && !E.chosen_fallback)) &&
                          !E.active_tile_rows && !E.geo_tiled && !E.y_tiled && !E.energy_tiled &&
                          !E.checkpoint && !E.gh_active && !E.gx_plan && !E.regen_active;
  if (reuse_plan) {
    if (env_flag("TM_DEBUG")) fprintf(stderr, "cuda graph: reusing static plan for %lld atoms\n", (long long)N);
  } else {
    const bool grads = need_forces || need_virial;
    E.large_check(N, Ne, grads);
    const bool ckpt_prev = E.checkpoint;
    E.checkpoint = E.ckpt_user;  // the choices below estimate the plan the user asked for
    E.est_f_given = forces && need_forces;  // tiled plans then keep no per-atom force buffer (tiled_need)
    E.est_S = S;
    E.hk_plan = false;  // the choices below estimate plans without the host keep (choose_hkeep decides it last)
    int64_t rows = E.tile_rows;  // fixed by the user, or chosen when the untiled plan does not fit
    const bool chooser_rows =
        rows == 0 && E.auto_tile && !E.alch && !E.repeated_weights && !E.core_on;  // weighted calls run untiled
    if (E.alch || E.repeated_weights) rows = 0;
    if (chooser_rows) rows = E.choose_tile_rows(N, Ne, grads);  // (also decides the host offload)
    // checkpointing replays only pure ops (the polar geometry is cached per call), receiver tiles leave the layers that
    // hold a polar op whole (they are not row-local), and over domains the polar sums are all-reduced over the ranks
    // (set_halo_allreduce), so polar models take all three
    if (E.lr && ((E.halo.on && !E.halo.allreduce) || (E.split_rows(N) && !E.halo.on)))
      throw std::invalid_argument("long-range (polar) models over domains need the ranks' all-reduce "
                                  "(set_halo_allreduce)");
    // MACEField: the field blocks are row-local, so a domain's rows (owned and ghosts, the ghosts' features exchanged
    // per layer) take the structure's field like any other input. The per-system sum of the field input's gradient
    // then covers this rank's rows, ghosts included: it is no dipole, and DomainSystem reports none. Owned rows
    // without a halo (no exchange) stay refused.
    if (E.field_model && E.split_rows(N) && !E.halo.on)
      throw std::invalid_argument("MACEField models do not run on owned rows without a halo on CUDA");
    // a domain's ghosts: tiled layers cover only the owned rows; untiled, one tile of them
    // (not for polar models: their long-range stage reads every node, ghosts included)
    const bool skip_ghosts = !E.cover_full && !E.lr && E.tile_cover() < N;
    E.domain_tiled = skip_ghosts && rows > 0 && rows < E.tile_cover();
    if (rows <= 0 && skip_ghosts) rows = E.tile_cover();
    // TM_HALO_OVERLAP: instead of one tile of the owned rows, tiles of the interior rows' count, so the first
    // tile is the interior rows ([0, n_interior)) and the others hold the boundary rows (two tiles when the interior is
    // the larger part); hx_tiled overlaps the exchanges with the interior tile
    if (skip_ghosts && rows == E.tile_cover() && E.hx > 0 && g.split3 && g.n_interior > 0 && g.n_interior < rows)
      rows = g.n_interior;
    E.active_tile_rows = rows > 0 && rows < N ? rows : 0;
    if (!E.active_tile_rows || !grads) E.h_offload = false;
    else if (!chooser_rows || E.chosen_rows <= 0) E.h_offload = E.choose_offload(N, Ne, grads, E.active_tile_rows);
    // untiled and the plan does not fit (tiling off, or the user's tile rows 0): checkpoint this call (polar
    // models too)
    // (when the tile chooser picked untiled, the same estimate already found that it fits)
    const bool chooser_ran = chooser_rows && !skip_ghosts;
    auto checkpoint_if_short = [&] {
      if (E.core_on) E.ckpt_key[0] = -1;  // (chosen with and without weights)
      if (!E.checkpoint && !E.active_tile_rows && (E.ckpt_mode == 1 || !chooser_ran) &&
          E.choose_checkpoint(N, Ne, grads))
        E.checkpoint = true;
    };
    checkpoint_if_short();
    if (E.core_on) {
      E.core_way = E.last_in_blocks(N, grads) ? 1 : 2;
      if (E.core_way == 2) {
        E.repeated_weights = E.core_weights(N);
        checkpoint_if_short();
      }
    }
    if (E.checkpoint != ckpt_prev) E.stale_graph();  // a captured graph has the other schedule
    E.tile_ga = grads && E.tiles_atomic(E.active_tile_rows);
    E.tile_keep = 0;
    const bool lazy = E.choose_lazy(N, Ne, grads, E.active_tile_rows);
    // a graph built counts-only regenerates even after materialise_edges filled its edges in for the host offload's
    // sender count (otherwise kept tile lists, chosen when there is room, can hold stored edges and lists that the
    // lazy estimate does not count, and a later call runs out of memory)
    // TM_COUNTS_REGEN=0: only a graph still without edges regenerates by itself (A/B)
    static const bool counts_regen = env_on("TM_COUNTS_REGEN");
    // A domain in one tile runs as an untiled graph does (owned_view), from edges made once
    const bool counts = (g.counts_only || (g.counts_built && counts_regen)) && !E.domain_tile(E.active_tile_rows);
    E.regen_want = E.regen_mode != 0 && (E.regen_mode == 1 || lazy || counts) && E.active_tile_rows &&
                   E.cells_version == E.version && g.internal_shifts && E.cl_xw.p;
    E.regen_active = false;
    if (g.counts_only && !E.regen_want) E.materialise_edges();  // no regeneration this call: the edges are needed
    E.lazy_lists = E.regen_want || lazy;  // kept lists would need the stored senders
    if (env_flag("TM_DEBUG") && E.active_tile_rows)
      fprintf(stderr, "regen: want %d (mode %d lazy %d counts_only %d built %d cells_version %lld version %lld shifts %d cells %d)\n",
              int(E.regen_want), E.regen_mode, int(lazy), int(g.counts_only), int(g.counts_built), (long long)E.cells_version,
              (long long)E.version, int(g.internal_shifts), int(E.cl_xw.p != nullptr));
    E.tile_keep = E.choose_keep(N, Ne, grads, E.active_tile_rows);  // keep instead of replay when it fits
    if (const bool off = E.choose_geo(N, Ne, grads, E.active_tile_rows); off != E.geo_off) {
      E.geo_off = off;  // graph-sized geometry when it fits, after keep
      E.plan_key[0] = -1;
    }
    E.hk_plan = E.choose_hkeep(N, Ne, grads, E.active_tile_rows);  // host keep of replaying layers (W2)
    // regenerate once (TM_REGEN_ONCE round 2): the edges materialised here instead of regenerated in every pass, and kept
    // for the next calls on this graph (MD steps between two lists); the tile lists stay lazy (the plan was chosen for
    // them)
    if (E.regen_want && g.counts_built && E.choose_regen_once(N, Ne, grads, E.active_tile_rows)) {
      E.materialise_edges();  // (nothing to do when an earlier call has made them)
      E.regen_want = false;
    } else if (g.sender_keep.p || g.ishp_keep.p) {
      g.sender_keep = DBuf<int32_t>();
      g.ishp_keep = DBuf<uint8_t>();
    }
    // device keep (TM_TILE_DEV_KEEP round 2): device memory for the tiles the host keep's budget leaves to replay
    E.hk_dev_budget = E.hk_plan ? E.choose_hk_dev(N, Ne, grads, E.active_tile_rows) : 0;
    host_mark(1);
    if (E.active_tile_rows) E.build_tiles();  // receiver tiles of tiled layers
    // per-edge dE/dH rows for the conv sender pass (TM_CONV_GHBUF, W3): decided after the tiling and checkpoint
    // choices, which never count it, so it is used only when there is room beside the plan they chose (untiled
    // calls whose whole rows do not fit run it in receiver blocks of gh_chunk rows); freed before the sender
    // lists and the arena are allocated when this call does not use it (a larger one comes after the arena)
    // fp64 (#766): untiled calls whose convs all add dE/dH in fixed point in their receiver pass need no rows
    E.gx_plan = grads && !E.active_tile_rows && conv_fixed_all(E);
    E.gh_active = !(E.active_tile_rows && grads && conv_whole_all(E)) && E.choose_ghbuf(N, Ne, grads);
    const size_t gh_n = size_t(std::max<int64_t>(E.gh_rows, 1)) * size_t(E.gh_cols);
    if (!E.gh_active || !E.gh_chunk || !E.active_tile_rows) E.gh_sub_free();  // (tiled receiver blocks only)
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "choices: tile_rows %lld atomic %d offload %d checkpoint %d lazy %d keep %u geo_off %d hkeep %d gh %d chunk %lld rows %lld fixed %d\n",
              (long long)E.active_tile_rows, int(E.tile_ga), int(E.h_offload), int(E.checkpoint), int(E.lazy_lists), E.tile_keep,
              int(E.geo_off), int(E.hk_plan), int(E.gh_active), (long long)E.gh_chunk, (long long)E.gh_rows, int(E.gx_plan));
    if (E.gh_edge.p && (!E.gh_active || E.gh_edge.n < gh_n)) {
      E.gh_edge = DBuf<fp>();
      E.stale_graph();  // a captured graph holds the old address
    }
    const int64_t chunk_rows = E.sender_chunk > 0 ? E.sender_chunk : E.gh_active ? E.gh_chunk : 0;
    if (!E.active_tile_rows && grads && chunk_rows > 0 && N > chunk_rows) {
      ensure_transpose(E);  // (untiled: needed anyway) the block lists come from it
      E.build_chunks(chunk_rows);
    } else if (!E.chunks.empty()) {
      E.chunks.clear();
      E.c_snodes = DBuf<int32_t>();
      E.c_sedges = DBuf<int32_t>();
      E.c_sptr = DBuf<int64_t>();
      E.chunk_key[0] = -1;
    }
    host_mark(2);
    conv_loc_prepare(E, Ne, E.active_tile_rows > 0, grads);  // per-edge spline locations (TM_CONV_LOC), before the arena
    if (!E.active_tile_rows && (grads || E.ord_shared)) {  // dE/dvec now: it lends its memory until the backward pass
      E.gvec_room();
      E.lend_scratch(N, Ne);
    }
    conv_gx_prepare(E, N);  // the fixed-point dE/dH sums (#766), before the arena
    zbl_dv_prepare(E, N, Ne, E.active_tile_rows > 0);
    if (E.active_tile_rows)
      for (auto& op : E.ops) op->release_lists(E);
    E.plan(N, grads, E.active_tile_rows);   // node values: arena offsets by lifetime
    if (E.gh_active && !E.gh_edge.p) {
      try {
        E.gh_edge.ensure_exact(gh_n);
      } catch (const std::exception&) {  // no room after all: the sender kernels, as without the buffer
        (void)cudaGetLastError();
        E.gh_edge = DBuf<fp>();
        E.gh_active = E.gh_chosen = false;
      }
      E.stale_graph();
    }
    if (E.gh_active && E.gh_chunk > 0 && E.active_tile_rows > 0 && int64_t(E.gs_sedges.n) < E.tile_max_edges) {
      try {  // the scratch of the per-tile receiver block lists
        E.gh_sub_reserve(E.tile_max_edges, (E.active_tile_rows + E.gh_chunk - 1) / E.gh_chunk);
      } catch (const std::exception&) {
        (void)cudaGetLastError();
        E.gh_sub_free();
        E.gh_edge = DBuf<fp>();
        E.gh_active = E.gh_chosen = false;
        E.stale_graph();
      }
    }
    host_mark(3);
    if (skip_ghosts) {  // the ghosts' tiled-layer outputs are never computed: every conv must be tiled
      bool all = true;
      for (size_t i = 0; i < E.ops.size(); ++i)
        if (E.ops[i]->tag == "conv" && E.tseg_first[i] < 0) all = false;
      if (!all) {
        E.cover_full = true;  // this model: the tiles cover the ghosts as before
        E.build_tiles();
      }
    }
    E.regen_active = E.regen_want && E.geo_tiled;  // plan() dropped the stored senders and shifts
    if (!E.regen_active && g.counts_only) E.materialise_edges();  // not fully tiled after all (plan() found a reader)
    if (!E.regen_active && !g.sender.p && Ne)
      throw std::runtime_error("the graph's edges were dropped for regeneration (regen_edges) but this call's plan is "
                               "not fully tiled: prepare the graph again");
  }
  if (E.core_on && !E.repeated_weights && !E.last_rows)
    throw std::logic_error("core rows: the plan does not run the last layer in blocks; set TM_LAST_BLOCKS=0 and report "
                           "this");
  if ((E.alch || E.repeated_weights) && (E.active_tile_rows || E.y_tiled || E.geo_tiled || E.energy_tiled))
    throw std::runtime_error("alchemical weights: the plan is tiled (internal error)");
  if (E.alch || E.repeated_weights) {
    E.alch_wn.ensure(size_t(std::max<int64_t>(N, 1)));
    E.alch_en.ensure(size_t(std::max<int64_t>(N, 1)));
  }
  if (E.alch) {
    E.alch_we.ensure(size_t(std::max<int64_t>(Ne, 1)));
    E.alch_ge.ensure(size_t(std::max<int64_t>(Ne, 1)));
  }
  if (E.atom_vir_out && E.lr)
    throw std::invalid_argument("per-atom virials (set_atom_virial_output) are not available for polar models: the "
                                "long-range strain terms belong to no atom");
  const int nYc = int(E.values[E.Y_id].cols);
  // TM_ATT_ALIAS=1 (opt-in): an Att conv's dE/dR shares R's buffer when its receiver pass overwrites R in
  // place (CConv::alias_ok), under the same conditions as the gradient overwrite below, and no other op reads R
  // in its backward. It halves the edge MLP's per-edge memory but the NVRTC receiver pass runs about 3.5x slower
  // writing over the lines it has just read (streaming stores do not help), so it is for memory-limited runs only
  std::vector<char> alias(E.values.size(), 0);
  {
    static const bool alias_on = env_flag("TM_ATT_ALIAS");
    static const bool ovw_on = env_on("TM_ATT_OVW");
    if (alias_on && ovw_on && E.active_tile_rows == 0 && !E.checkpoint && !E.halo.on && !E.geo_tiled && !E.y_tiled &&
        !E.core_on) {
      for (auto& op : E.ops)
        if (const int w = conv_alias_input(E, *op); w >= 0) alias[size_t(w)] = 1;
      for (auto& op : E.ops) {
        std::vector<int> rd;
        op->bwd_reads(rd);
        for (int w : rd)
          if (alias[size_t(w)] && conv_gw_full_input(*op) != w) alias[size_t(w)] = 0;
      }
    }
  }
  for (size_t k = 0; k < E.values.size(); ++k) {
    DValue& v = E.values[k];
    if (v.kind != Kind::Edge) continue;
    if ((int(k) == E.Y_id && E.y_tiled) || (int(k) == E.r_id && E.geo_tiled)) {  // per tile only
      if (int(k) == E.Y_id) E.dead_zeroed[1] = nullptr;
      v.data.own = DBuf<fp>();
      v.grad.own = DBuf<fp>();
      v.data.view(nullptr, 0);
      v.grad.view(nullptr, 0);
      continue;
    }
    if (int(k) == E.Y_id && E.sph_rows) {  // one block of receivers at a time (sph_block)
      const size_t need = size_t(E.sph_slots(E.sph_rows, N, Ne) * v.cols);
      const fp* const y0 = v.data.own.p;
      if (v.data.own.n > 2 * need) v.data.own = DBuf<fp>();  // (the whole graph's of an earlier call)
      v.data.ensure(need);
      if (y0 && v.data.p != y0) E.stale_graph();
      E.dead_zeroed[1] = nullptr;
    } else {
      v.data.ensure(size_t(Ne * v.cols));
    }
    const bool was_alias = v.grad.p && v.grad.p != v.grad.own.p;
    if (alias[k]) {
      v.grad.own = DBuf<fp>();
      v.grad.view(v.data.p, size_t(Ne * v.cols));
    } else if (v.needs_grad) {
      const fp* const g0 = v.grad.p;
      v.grad.ensure(size_t(Ne * (int(k) == E.Y_id && E.gy_short() ? 4 : v.cols)));  // (gy_room: the rest)
      // whole rows may be asked for on an unchanged graph (gy_short), whose captured graph holds the old address
      if (int(k) == E.Y_id && g0 && v.grad.p != g0) E.stale_graph();
    }
    if (was_alias != bool(alias[k])) E.stale_graph();  // a captured graph holds the other gradient address
  }
  if (E.geo_tiled) {  // tiles carry their own sender lists and accumulate forces and virial
    g.receiver = DBuf<int32_t>();  // tiled kernels find an edge's receiver in row_ptr
    g.has_receiver = false;
    g.send_edges32 = DBuf<int32_t>();
    g.send_ptr = DBuf<int64_t>();
    g.sys_edges = DBuf<int32_t>();
    g.sys_edge_ptr = DBuf<int64_t>();
    g.has_transpose = g.has_sys_edges = false;
  } else {
    ensure_receiver(E);
    ensure_transpose(E);
    if (need_virial) ensure_sys_edges(E);
  }
  if (E.geo_tiled) {  // geometry per tile only
    g.vec = DBuf<double>();
    E.dead_zeroed[0] = nullptr;
    g.r = DBuf<double>();
    E.g_vec = DBuf<double>();
    g.loan = {};
    double* const v0 = E.tile_vec.p;
    E.tile_vec.ensure_exact(size_t(std::max<int64_t>(3 * E.tile_max_edges, 1)));
    E.tile_r.ensure_exact(size_t(std::max<int64_t>(E.tile_max_edges, 1)));
    if (need_forces || need_virial) {
      E.tile_dvec.ensure_exact(size_t(std::max<int64_t>(3 * E.tile_max_edges, 1)));
      E.tile_gr.ensure_exact(size_t(std::max<int64_t>(E.tile_max_edges, 1)));
      // forces go straight into the caller's buffer when it is given (W1: 24 bytes per atom less)
      if (forces && need_forces) E.f_int = DBuf<double>();
      else E.f_int.ensure(size_t(3 * N));
      E.vir_per_sys = S <= 64 && (E.node_virial == 0 || (E.node_virial < 0 && E.lazy_lists));
      if (E.vir_per_sys) {  // tile-sized receiver virials and per-system sums instead of 72 bytes per atom
        E.w_node = DBuf<double>();
        E.tile_w.ensure_exact(size_t(9 * std::max<int64_t>(E.active_tile_rows, 1)));
        E.vir_acc.ensure(size_t(9 * std::max<int64_t>(S, 1)));
      } else {
        E.tile_w = DBuf<double>();
        E.w_node.ensure(size_t(9 * N));
      }
    }
    if (E.tile_vec.p != v0) E.stale_graph();
  } else {
    g.vec.ensure(3 * Ne);
    g.r.ensure(Ne);
  }
  if (E.y_tiled) {
    fp* const y0 = E.tile_y.p;
    fp* const g0 = E.tile_gy.p;
    E.tile_y.ensure_exact(size_t(std::max<int64_t>(E.tile_max_edges * nYc, 1)));
    if (need_forces || need_virial) E.tile_gy.ensure_exact(size_t(std::max<int64_t>(E.tile_max_edges * nYc, 1)));
    if (E.tile_y.p != y0 || E.tile_gy.p != g0) E.stale_graph();
  }
  // dead skin slots (#756): graph-sized geometry and harmonics, not with alchemical weights (they scale every Y row in
  // place) or long-range ops; TM_GEO_DEAD=0 computes every slot (A/B)
  static const bool dead_on = env_on("TM_GEO_DEAD");
  if (!reuse_plan)  // the cutoff depends on the prepared model and tiling, never on positions
    E.r_dead = dead_on && !E.geo_tiled && !E.y_tiled && !E.alch && !E.lr && Ne ? edge_dead_radius(E)
                                                                               : std::numeric_limits<double>::infinity();
  const bool ishift = E.image_cells != nullptr;  // integer image shifts this call
  const int64_t packed_words = packed_input ? (ishift ? image_words(N) : 3 * N) : 0;
  if (!reuse_plan && E.skin_rows_ready(N, Ne, S, positions, shifts, packed_input, packed_words) != E.skin_rows) {
    E.skin_rows = !E.skin_rows;
    E.stale_graph();  // (a captured graph reads the arrays of the other order)
  }
  if (std::isfinite(E.r_dead)) {  // the rows k_geom leaves must hold finite values: zero each new block once
    const void* p[2] = {g.vec.p, E.sph_rows ? nullptr : E.values[size_t(E.Y_id)].data.own.p};
    const size_t n[2] = {g.vec.n * sizeof(double), E.values[size_t(E.Y_id)].data.own.n * sizeof(fp)};
    for (int k = 0; k < 2; ++k)
      if (p[k] && (p[k] != E.dead_zeroed[k] || n[k] != E.dead_zeroed_n[k])) {
        CK(cudaMemsetAsync(const_cast<void*>(p[k]), 0, n[k], E.stream));
        E.dead_zeroed[k] = p[k];
        E.dead_zeroed_n[k] = n[k];
      }
  }
  E.final_node_energy.ensure(size_t(N));
  E.geometry_error.ensure(1);
  if (!E.geometry_error_h) {  // allocate before capture
    int mapped = 0;
    if (E.sm100 || E.sm80)
      CK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, E.device));
    CK(cudaHostAlloc((void**)&E.geometry_error_h, sizeof(int), mapped ? cudaHostAllocMapped : 0));
    if (mapped) CK(cudaHostGetDevicePointer((void**)&E.geometry_error_mapped, E.geometry_error_h, 0));
    *E.geometry_error_h = 0;
  }
  prof.host_graph_ms =
      std::chrono::duration<fp, std::milli>(std::chrono::steady_clock::now() - t_graph0).count();

  const int nY = int(E.values[0].cols);
  const int64_t Ng = E.geo_tiled ? 0 : Ne;
  // Only the leading spline, embedding and convolution sequence is
  // eligible. Materialised radial models and other schedules keep their
  // original evaluation order. The provider and buffers join the same
  // location cache key as the first convolution.
  static const bool geom_stage = env_on("TM_GEOM_STAGE");
  // An independent scalar pair repulsion may precede the embedding.
  const int emb_idx = E.ops.size() >= 4 && E.ops[1]->tag == "zbl" ? 2 : 1;
  auto early_spline = [&]() -> const CudaRadial* {
#if defined(__HIPCC__)
    return nullptr;
#endif
    // With few edges, folding the lookup into geometry changes rounding
    // enough to affect short-contact forces. Keep the separate lookup.
    if ((!E.mixed && N <= 4 && Ng <= 12) || E.skin_rows) return nullptr;
    const bool ampere = short_geometry(E, N, Ng) && (!E.mixed || (ishift && packed_input));
    if (!std::is_same_v<fp, float> || !geom_stage || prof.on || N <= 0 || (N >= 200 && !ampere) ||
        !Ng || Ng > INT32_MAX ||
        S != 1 || E.sh_lmax != 3 || nY != 16 || E.halo.on || E.alch || E.lr || E.repeated_weights || E.y_tiled ||
        E.sph_rows || E.active_tile_rows || E.checkpoint || !E.tsegs.empty() || !E.h_list.empty() || !E.opt.spline ||
        !conv_loc_env() || !(env_int("TM_FUSE", 7) & 4) || int64_t(E.loc_q.n) < Ng || int64_t(E.loc_t.n) < 2 * Ng ||
        !E.gv.species.p || E.gv.species_all.p != E.gv.species.p || !g.receiver.p || !g.row_ptr.p ||
        E.ops.size() < 3 || E.ops[0]->tag != "radial" || E.ops[emb_idx]->tag != "embed" ||
        E.ops[emb_idx + 1]->tag != "conv" || E.ops[emb_idx + 1]->in.size() < 3 ||
        E.ops[emb_idx + 1]->in[0] != E.ops[emb_idx]->out || E.ops[emb_idx + 1]->in[2] != E.ops[0]->out)
      return nullptr;
    const auto* R = static_cast<const CudaRadial*>(E.val(E.ops[0]->out).provider);
    if (!R || R->exact || !R->sp.table || R->host.n_out <= 0 ||
        int64_t(R->table.n) / (4LL * R->sp.n_out) >= 0xffffffLL) return nullptr;
    if (emb_idx == 2) {
      const DValue& z = E.val(E.ops[1]->out);
      const DValue& x = E.val(E.ops[2]->out);
      if (R->host.n_out != 1794 || !z.data.p || !x.data.p || z.width() != 1 || x.width() != 128 ||
          (x.data.p < z.data.p + N && z.data.p < x.data.p + N * x.width())) return nullptr;
    }
    return R;
  };
  auto evaluate = [&](uintptr_t pos_p, uintptr_t shifts_p, uintptr_t cells_p, uintptr_t en_p, uintptr_t fo_p, uintptr_t vi_p,
                      uintptr_t ne_p, bool& mirrored) {
  // ------------------------------------------------ forward
  E.stage_mark(0);  // compute turbomace/timing: the graph is ready
  E.full_view();
  ++E.loc_seq;  // (new positions: the conv passes locate their edges again)
  E.bind_order();
  E.data_cur = E.data_fwd;
  for (size_t k = 0; k < E.data_fwd.size(); ++k)  // a replay left these on their replay buffers
    if (E.data_fwd[k]) E.values[k].data.p = E.data_fwd[k];
  prof.begin("geom");
  const auto* leading = early_spline();
  // Uploading in the embedding must not change the mixed geometry or its rounding.
  const auto* spline = E.mixed && N >= 200 ? nullptr : leading;
  const bool early_embed = leading && embed_reset(E, E.ops[emb_idx].get(), (const double*)packed_input,
                                                 (double*)pos_p, packed_words);
  if (packed_input && !early_embed)
    CK(cudaMemcpyAsync((void*)pos_p, (const void*)packed_input, 8 * packed_words, cudaMemcpyHostToDevice, E.stream));
  if (packed_input && ishift && early_embed && env_flag("TM_DEBUG"))
    fprintf(stderr, "geom: staging image input in embedding, N=%lld\n", (long long)N);
  if (!early_embed) CK(cudaMemsetAsync(E.geometry_error.p, 0, sizeof(int), E.stream));
  E.cur_pos = (const double*)pos_p;
  E.cur_shifts = (const double*)shifts_p;
  E.cur_ishifts = ishift ? (const int32_t*)shifts_p : nullptr;
  E.cur_cells = ishift ? (const double*)cells_p : nullptr;
  if (spline) {
    const int64_t os = E.ord_n;
    const bool ordered = conv_order_env() && E.ord;
    k_geom_loc<<<unsigned(N), Ng <= 64 * N ? 64 : kGeomThreads, 0, E.stream>>>(
        (const double*)pos_p, (const double*)shifts_p, E.cur_ishifts, E.cur_cells, g.system.p,
        g.internal_shifts ? g.ishp.p : nullptr, g.internal_shifts ? g.ish8.p : nullptr,
        g.internal_shifts ? g.ish32.p : nullptr, g.node_perm.p, g.edge_perm.p, g.sender.p, g.receiver.p,
        g.vec.p, g.r.p, E.values[0].data.p, E.geometry_error.p, int(E.sh_yzx), E.r_dead, E.values[1].data.p,
        spline->sp, g.row_ptr.p, E.gv.species.p, E.loc_q.p, reinterpret_cast<GeomPair*>(E.loc_t.p),
        ordered ? E.ord : nullptr, os, ordered ? reinterpret_cast<GeomPair*>(E.ord_t) : nullptr);
    auto& K = E.loc_key;
    K.seq = E.loc_seq;
    K.R = spline;
    K.snd = E.gv.sender.p;
    K.sp = E.gv.species_all.p;
    K.q = E.loc_q.p;
    static thread_local bool said = false;
    if (!said && env_flag("TM_DEBUG")) {
      said = true;
      fprintf(stderr, "geom: fused spline location and %s embedding\n", early_embed ? "early" : "standard");
    }
  } else if (E.skin_rows) {
    geom_rows(E, nY);
  } else if (N || Ng)
    sph_launch_L(E.sh_lmax, [&](auto lf) {
    constexpr int LF = decltype(lf)::value;
    auto kf = geom_stage ? k_geom<LF, LF >= 0> : k_geom<LF, false>;
    if constexpr (LF == 3 && sizeof(fp) == 4) {
      // The vector transpose reduces store time on SM100. Keep it
      // opt-in on SM80, where the scalar layout can be faster.
      static const bool vec_default = env_on("TM_GEOM_VEC");
      static const bool vec_requested = env_flag("TM_GEOM_VEC");
      const bool vec = (E.sm100 && vec_default) || (E.sm80 && vec_requested);
      if (vec && geom_stage && Ng && !E.y_tiled && !E.sph_rows && nY == 16 &&
          (reinterpret_cast<uintptr_t>(E.values[0].data.p) & 15) == 0) {
        kf = k_geom<LF, true, true>;
        if (env_flag("TM_DEBUG")) fprintf(stderr, "geom: vector harmonic stores, N=%lld\n", (long long)N);
      }
    }
    kf<<<nblocks(std::max(N, Ng), kGeomThreads), kGeomThreads, 0, E.stream>>>(
        N, Ng, (const double*)pos_p, (const double*)shifts_p, E.cur_ishifts, E.cur_cells, g.system.p,
        g.internal_shifts ? g.ishp.p : nullptr, g.internal_shifts ? g.ish8.p : nullptr,
        g.internal_shifts ? g.ish32.p : nullptr, g.node_perm.p,
        g.edge_perm.p,
        g.sender.p, g.receiver.p, g.vec.p, g.r.p, E.y_tiled || E.sph_rows ? nullptr : E.values[0].data.p, E.sh_lmax, nY,
        E.geometry_error.p, int(E.sh_yzx), E.r_dead, Ng ? E.values[1].data.p : nullptr);
    });
  if (E.repeated_weights && N)
    k_alch_gather<<<nblocks(N, 256), 256, 0, E.stream>>>(N, 0, g.node_perm.p, nullptr,
                                                         E.repeated_weights, nullptr, E.alch_wn.p, nullptr, nullptr);
  if (E.alch) {  // alchemical weights in internal order; the edge weights scale the harmonics
    if (N || Ne)
      k_alch_gather<<<nblocks(std::max(N, Ne), 256), 256, 0, E.stream>>>(N, Ne, g.node_perm.p, g.edge_perm.p,
                                                                       E.alch_uwn.p, E.alch_uwe.p, E.alch_wn.p,
                                                                       E.alch_we.p, E.alch_ge.p);
    if (Ne && nY)
      k_alch_scale_y<<<nblocks(Ne * nY, 256), 256, 0, E.stream>>>(Ne * nY, nY, E.alch_we.p, E.values[0].data.p);
  }
  if (E.lr) lr_begin(E, (const double*)pos_p);  // positions of the long-range ops, internal order
  prof.end();
  {  // host keep (W2): copies only outside stream capture (a captured graph replays every tile instead)
    E.hk_run = false;
    if (E.hk_need > 0 && E.hk_host) {  // (untiled calls never ask)
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(E.stream, &cs));
      E.hk_run = cs == cudaStreamCaptureStatusNone;
    }
    E.hk_copied = 0;
    if (E.hk_run) E.hk_events();
  }
  if (E.hx > 0 && E.halo.on && g.split3) E.hx_ran = true;  // TM_HALO_OVERLAP warm-up: later calls may overlap
  E.grads_now = need_forces || need_virial;
  bool late_halo = false;  // the last layer's input has no ghost rows yet
  for (int i = 0; i < int(E.ops.size());) {
    if (early_embed && i == emb_idx) {
      ++i;
      continue;
    }
    if (E.last_rows && i == E.last.first) break;  // (the last layer in blocks: the backward pass runs it)
    const int ti = E.tseg_first[size_t(i)];
    // TM_HALO_OVERLAP: untiled, the conv runs this exchange itself beside its interior rows; tiled (a domain's
    // owned rows), the exchange runs beside the interior tile (below)
    E.hx_now = E.hx_delegate(i);
    const bool hx_t = E.hx_tiled(i);
    if (!E.hx_now && !hx_t)
      for (int hv : E.halo_values(i)) {  // this layer's inputs at ghosts from their owners
        prof.begin("halo forward");
        E.halo_exchange(hv, false);
        prof.end();
        if (!E.h_list.empty()) E.h_store_value(hv);  // host offload: the copy once the ghost rows are in
      }
    if (ti < 0) {
      prof.begin("fwd " + E.ops[size_t(i)]->tag);
      E.ops[size_t(i)]->forward(E);
      E.hx_now = false;
      prof.end();
      if (!E.h_list.empty()) E.h_store(i);  // conv inputs to host memory (cuda_offload.cu)
      ++i;
      continue;
    }
    const auto& ts = E.tsegs[size_t(ti)];  // a tiled layer: all its ops, tile by tile
    if (ts.once) {  // (TSeg::once: the backward pass runs them)
      late_halo = hx_t;  // (and its exchange is there then)
      if (!E.h_list.empty()) E.h_store(ts.last);
      i = ts.last + 1;
      continue;
    }
    const bool hk = E.hk_run && !ts.hkeep.empty();
    const int input = E.h_seg.empty() ? -1 : E.h_seg[size_t(ti)];
    const bool fetch = input >= 0 && E.h_list[size_t(input)].direct;
    const bool prefetch = fetch && E.h_prefetch;
    if (fetch) E.h_begin(input);
    if (prefetch && !E.tiles.empty()) E.h_prepare(E.tiles.front(), 0, input);
    auto tile_fwd = [&](const auto& t) {
      const size_t tid = size_t(&t - E.tiles.data());
      E.cur_tile = int(tid);
      if (prefetch && tid + 1 < E.tiles.size()) E.h_prepare(E.tiles[tid + 1], int(tid + 1), input);
      E.tile_view(t);
      tile_receiver(E, t);
      if (prefetch) E.h_bind(t, int(tid), input);
      else {
        E.tile_edges(t);
        if (fetch) {
          E.tile_lists(t);
          E.h_tile(t, int(tid), input);
        }
      }
      // host keep: the ring slot is free once the copy of the tile two before has left it
      if (hk) CK(cudaStreamWaitEvent(E.stream, E.hk_ev[tid & 1], 0));
      E.tile_bind(ts, true);
      prof.begin("tile fwd geometry+sph");
      if (E.geo_tiled) E.tile_geom(t, false);
      if (E.y_tiled) E.tile_sph(t, false);
      prof.end();
      prof.begin("tile fwd copy in/out");
      for (int v : ts.fwd_gather)
        E.tile_rows_copy(v, t, E.data_cur[size_t(v)], E.tile_arena.p + ts.d_off[size_t(v)], true);
      prof.end();
      E.rex_values = true;  // exact radial views without dW/dr in this pass
      for (int j = ts.first; j <= ts.last; ++j) {
        prof.begin("tile fwd " + E.ops[size_t(j)]->tag + "@" + std::to_string(ti));
        E.ops[size_t(j)]->forward(E);
        prof.end();
      }
      E.rex_values = false;
      prof.begin("tile fwd copy in/out");
      for (int v : ts.fwd_scatter) {
        fp* src = E.tile_arena.p + ts.d_off[size_t(v)];
        const auto h = std::find_if(E.h_list.begin(), E.h_list.end(),
                                    [v](const auto& item) { return item.direct && item.v == v; });
        if (h != E.h_list.end()) E.h_store_tile(*h, t, src);
        else E.tile_rows_copy(v, t, E.data_cur[size_t(v)], src, false);
      }
      prof.end();
      if (hk && E.hk_tile(size_t(ti), tid)) {  // this tile's host-kept rows to pinned memory, beside the next tiles
        ++E.hk_copied;
        CK(cudaEventRecord(E.hk_ev[6], E.stream));
        CK(cudaStreamWaitEvent(E.hk_stream, E.hk_ev[6], 0));
        for (size_t q = 0; q < ts.hkeep.size(); ++q) {
          const int v = ts.hkeep[q];
          const int64_t w = E.values[size_t(v)].width();
          fp* const hp = E.hk_at(size_t(ti), tid, ts.hk_off[q], t.n1 - t.n0);
          E.hk_wait(hp + (t.n1 - t.n0) * w);  // its slice is prepared
          E.hk_copy(hp, E.keep_glob[size_t(v)] + int64_t(tid & 1) * E.hk_rows * w, size_t((t.n1 - t.n0) * w) * sizeof(fp), true);
        }
        CK(cudaEventRecord(E.hk_ev[tid & 1], E.hk_stream));
      }
    };
    if (hx_t) {  // TM_HALO_OVERLAP: the interior tiles (no ghost sender) while the ghost rows arrive, then the others
      size_t k = 0;
      while (k < E.tiles.size() && E.tiles[k].n1 <= g.n_interior) ++k;
      E.halo_exchange(E.halo_values(i)[0], false, [&] {
        for (size_t u = 0; u < k; ++u) tile_fwd(E.tiles[u]);
      });
      for (size_t u = k; u < E.tiles.size(); ++u) tile_fwd(E.tiles[u]);
      if (k) ++E.hx_calls[0];
    } else {
      for (const auto& t : E.tiles) tile_fwd(t);
    }
    if (fetch) E.h_end(input);
    E.tile_bind(ts, false);
    E.full_view();
    if (!E.h_list.empty()) E.h_store(ts.last);
    i = ts.last + 1;
  }
  const double* node_e = E.final_node_energy.p;
  // a last layer that runs in the backward pass (TSeg::once) makes the node energies there
  const bool late_e =
      E.last_rows || std::any_of(E.tsegs.begin(), E.tsegs.end(), [](const auto& ts) { return ts.once; });
  // TM_TAIL_FOLD: with a backward pass the energies are summed by its first zeroing launch (below)
  static const bool tail_fold = env_on("TM_TAIL_FOLD");
  const bool fold_e = tail_fold && S && (need_forces || need_virial) && !E.alch && !E.repeated_weights && !late_e;
  auto sum_energies = [&] {
    prof.begin("sys_energy");
    if (const int64_t na = E.active_tile_rows && !E.tiles.empty() ? E.tiles.back().n1 : N; na < N)  // skipped ghosts carry no energy
      CK(cudaMemsetAsync(E.final_node_energy.p + na, 0, sizeof(double) * size_t(N - na), E.stream));
    if (E.core_on && E.last_rows)  // nor do the atoms around the core rows
      CK(cudaMemsetAsync(E.final_node_energy.p + g.n_active, 0, sizeof(double) * size_t(N - g.n_active), E.stream));
    if ((E.alch || E.repeated_weights) && S) {  // node weights: the energy is sum_j w_j E_j
      if (N) k_alch_energy<<<nblocks(N, 256), 256, 0, E.stream>>>(N, E.alch_wn.p, node_e, E.alch_en.p);
      k_sys_energy<<<unsigned(S), 256, 256 * sizeof(double), E.stream>>>(g.sys_node_ptr.p, g.sys_nodes.p,
                                                                         E.alch_en.p, (double*)en_p);
    } else if (S && !fold_e)
      k_sys_energy<<<unsigned(S), 256, 256 * sizeof(double), E.stream>>>(g.sys_node_ptr.p, g.sys_nodes.p,
                                                                         node_e, (double*)en_p);
    if (ne_p && N)
      k_node_scatter<<<nblocks(N, 256), 256, 0, E.stream>>>(N, g.node_perm.p, node_e,
                                                            (double*)ne_p);
    prof.end();
  };
  if (!late_e) sum_energies();
  E.stage_mark(1);  // the forward pass is done
  if (!need_forces && !need_virial) return;
  prof.begin("bwd init");
  bool seed_folded = false;

  // ------------------------------------------------ backward
  // Gradients in their own buffers (edge values) and the seeded energy gradient are zeroed here; planned
  // node gradients are zeroed just before the backward of their first writer (E.zero_before).
  // fill: regions set to 1 (the energy gradient's seed), se: the per-system energies (TM_TAIL_FOLD), first launch only
  auto zero = [&](const std::vector<std::pair<fp*, int64_t>>& regions, const std::vector<std::pair<fp*, int64_t>>* fill = nullptr,
                  SysEnergyArgs se = {}) {
    // TM_ZERO_FLAT (#746): the regions by one wave of CTAs with 16-byte stores (a grid row per region of up to 1024
    // CTAs with 4- or 8-byte stores before, past one wave for a large edge gradient); same values written
    static const bool flat_on = env_on("TM_ZERO_FLAT");
    ZeroArgs za{};
    za.se = se;
    za.flat = flat_on ? 1 : 0;
    int64_t max_n = se.S, sum_n = 0;
    auto flush = [&] {
      if (!za.nr && !za.se.S) return;
      unsigned gx, gy;
      if (za.flat) {
        gx = unsigned(std::min<int64_t>(std::max((sum_n / kZeroW + 255) / 256, za.se.S), int64_t(E.n_sm) * 8));
        gy = za.se.S ? 2u : 1u;
        // On SM80 fold the flag only when replay writes the packed host results directly.
        if (E.geometry_error_mapped && (E.sm100 || (packed_output && !*packed_output)) &&
            za.se.S == 1 && N <= 8192 && !E.active_tile_rows && !E.geo_tiled) {
          // Geometry is final before backward on untiled graphs. The energy block
          // writes its flag to pinned memory before the existing stream sync.
          gy = 1;
          ++gx;
          za.se.error = E.geometry_error.p;
          za.se.mirror = E.geometry_error_mapped;
          mirrored = true;
        }
      } else {
        gx = unsigned(std::min<int64_t>((max_n + 255) / 256, 1024));
        gy = unsigned(za.nr + (za.se.S ? 1 : 0));
      }
      k_zero_multi<<<dim3(std::max(gx, 1u), gy), 256, za.se.S ? 256 * sizeof(double) : 0, E.stream>>>(za);
      za.nr = 0;
      za.se = {};
      max_n = sum_n = 0;
    };
    auto add = [&](fp* p, int64_t n, fp v) {
      if (!n) return;
      if (za.nr == 48) flush();
      za.r[za.nr++] = {p, n, v};
      max_n = std::max(max_n, n);
      sum_n += n;
    };
    for (const auto& [p, n] : regions) {
      bool filled = false;  // (a region the seed covers is set once, to 1)
      if (fill)
        for (const auto& [fp_, fn] : *fill) filled = filled || (fp_ == p && fn == n);
      if (!filled) add(p, n, fp(0));
    }
    if (fill)
      for (const auto& [p, n] : *fill) add(p, n, fp(1));
    flush();
  };
  g.loan = {};  // from here on the memory is dE/dvec's
  // (with the last layer in blocks only after that layer, whose forward reads the ordered edges. It writes no dE/dvec.)
  const bool late_vec = E.last_rows && E.ord_shared && E.ord && !E.ops[size_t(E.last.first)]->dv_will(E);
  std::vector<std::pair<fp*, int64_t>> vec_regions;
  if (E.ord_shared && !late_vec) E.ord = nullptr;
  {  // TM_CONV_BWD_FUSE (#746): the convs add dE/dvec themselves (untiled calls of one process, degree <= 4); dE/dvec
    // is zeroed with the other gradients, dE/dY only before its first writer's backward (dv_zero_y)
    static const bool dv_env = env_int("TM_CONV_BWD_FUSE", 1) != 0;
    E.dv_on = dv_env && Ne && !E.geo_tiled && !E.y_tiled && E.tsegs.empty() && !E.alch && !E.halo.on && !E.sh_yzx &&
              E.sh_lmax <= 4;
    if (E.dv_on) {  // (only where a conv fuses this call: else the rows' path, as with the switch off)
      bool w = false;
      for (const auto& op : E.ops) w = w || op->dv_will(E);
      E.dv_on = w;
    }
    E.dv_pair = false;
    E.dv_pend_y = E.dv_pend_r = false;
    E.dv_y_zeroed = !E.dv_on;
    E.dv_first = E.dv_on;
    E.dv_y_stride = int(E.values[size_t(E.Y_id)].cols);
    if (E.dv_on) E.g_vec.ensure(size_t(3 * E.edge_slots()));
    else if (!E.y_tiled) E.gy_room();  // (whole rows, zeroed below)
  }
  {
    static const bool ovw_on = env_on("TM_ATT_OVW");
    for (auto& v : E.values) v.grad_overwrite = false;
    if (ovw_on && E.active_tile_rows == 0 && !E.checkpoint && !E.halo.on && !E.core_on)
      for (auto& op : E.ops)
        if (const int w = conv_gw_full_input(*op); w >= 0) E.val(w).grad_overwrite = true;
    std::vector<std::pair<fp*, int64_t>> regions = E.zero_init;
    for (auto& v : E.values)
      if (v.needs_grad && v.grad.p && v.grad.p == v.grad.own.p && !v.grad_overwrite) {
        if (E.dv_on && &v == &E.values[size_t(E.Y_id)]) continue;  // (dv_zero_y)
        regions.push_back({v.grad.p, v.kind == Kind::Edge ? Ne * v.cols : N * v.width()});
      }
    constexpr int64_t words = int64_t(sizeof(double) / sizeof(fp));
    auto& vr = late_vec ? vec_regions : regions;
    if (E.dv_on) vr.push_back({reinterpret_cast<fp*>(E.g_vec.p), 3 * E.edge_slots() * words});
    else if (E.skin_rows) {  // the slot inactive edges read, which no kernel writes
      E.g_vec.ensure(size_t(3 * E.edge_slots()));
      vr.push_back({reinterpret_cast<fp*>(E.g_vec.p + 3 * Ne), 3 * words});
    }
    // the energy gradient's seed with the zeroing (TM_TAIL_FOLD; not with long-range ops, halos or energy tiles)
    seed_folded = fold_e && N && !E.energy_tiled && !E.halo.on && !E.lr && E.values[E.E_id].needs_grad &&
                  E.values[E.E_id].grad.p;
    std::vector<std::pair<fp*, int64_t>> fill;
    if (seed_folded) fill.push_back({E.values[E.E_id].grad.p, N});
    zero(regions, seed_folded ? &fill : nullptr,
         fold_e ? SysEnergyArgs{g.sys_node_ptr.p, g.sys_nodes.p, node_e, (double*)en_p, S} : SysEnergyArgs{});
  }
  if (!E.values[E.E_id].needs_grad) {
    if (fo_p && N) CK(cudaMemsetAsync((void*)fo_p, 0, 3 * N * sizeof(double), E.stream));
    if (vi_p && S) CK(cudaMemsetAsync((void*)vi_p, 0, 9 * S * sizeof(double), E.stream));
    if (E.atom_vir_out && N) CK(cudaMemsetAsync(E.atom_vir_out, 0, 9 * N * sizeof(double), E.stream));
    E.alch_grad_ready = E.alch;  // no edge reaches the energy: dE/dedge_w = 0 (zeroed by k_alch_gather)
    return;
  }
  if (E.lr) lr_backward_begin(E);
  if (N && (E.alch || E.repeated_weights))  // node weights: dE/dE_j is the node's weight
    k_alch_seed<<<nblocks(N, 256), 256, 0, E.stream>>>(N, E.alch_wn.p, E.values[E.E_id].grad.p);
  else if (N && !E.energy_tiled && !seed_folded) {
    if (E.halo.on)  // ghosts carry no energy
      k_fill_owned<<<nblocks(N, 256), 256, 0, E.stream>>>(N, 1.0, E.values[E.E_id].grad.p, E.halo.ghost.p);
    else
      k_fill<<<nblocks(N, 256), 256, 0, E.stream>>>(N, 1.0, E.values[E.E_id].grad.p);
  }
  if (!E.geo_tiled) E.g_vec.ensure(size_t(3 * E.edge_slots()));
  // tiled forces: into the caller's buffer at the user-order rows when no internal-order buffer was kept (W1);
  // the same additions in the same order as through f_int and k_scatter3
  const int64_t* f_perm = E.geo_tiled && need_forces && fo_p && !E.f_int.p ? g.node_perm.p : nullptr;
  double* const f_acc = f_perm ? (double*)fo_p : E.f_int.p;
  if (E.geo_tiled) {  // tiles add forces and the per-atom virial
    if (N) CK(cudaMemsetAsync(f_acc, 0, 3 * N * sizeof(double), E.stream));
    if (N && !E.vir_per_sys) CK(cudaMemsetAsync(E.w_node.p, 0, 9 * N * sizeof(double), E.stream));
    if (S && E.vir_per_sys) CK(cudaMemsetAsync(E.vir_acc.p, 0, 9 * S * sizeof(double), E.stream));
    if (E.atom_vir_out && N) {  // per-atom virials: the tiles add both halves, internal order
      E.atom_w.ensure(size_t(9 * N));
      CK(cudaMemsetAsync(E.atom_w.p, 0, 9 * N * sizeof(double), E.stream));
    }
  } else if (E.y_tiled && Ne) {
    CK(cudaMemsetAsync(E.g_vec.p, 0, 3 * Ne * sizeof(double), E.stream));  // tiles add into it
  }
  prof.end();
  for (int i = int(E.ops.size()) - 1; i >= 0; --i) {
    if (E.last_rows && i == E.last.last) {
      E.last_layer(zero, prof);
      if (late_vec) {
        E.ord = nullptr;
        zero(vec_regions);
      }
      sum_energies();
      i = E.last.first;  // the loop's --i continues before the layer
      continue;
    }
    if (const int ti = E.tseg_last[size_t(i)]; ti >= 0) {  // a tiled layer
      const auto& ts = E.tsegs[size_t(ti)];
      for (int j : E.replay_before[size_t(i)]) {  // graph-sized inputs recomputed from graph inputs
        COp& rop = *E.ops[size_t(j)];
        E.values[size_t(rop.out)].data.p = E.data_cur[size_t(rop.out)] = E.data_rep[size_t(rop.out)];
        prof.begin("replay " + rop.tag);
        E.replaying = true;
        rop.forward(E);
        E.replaying = false;
        prof.end();
      }
      prof.begin("tile bwd zero block");
      zero(ts.zero_block);
      prof.end();
      const int hk = E.h_seg.empty() ? -1 : E.h_seg[size_t(ti)];  // this layer's input is in host memory
      if (hk >= 0) E.h_begin(hk);
      // prefetch (cuda_offload.cu): tile t+1's lists and rows are prepared before tile t computes, its rows copied
      // beside it
      const bool pf = hk >= 0 && E.h_prefetch;
      if (pf && !E.tiles.empty()) {
        prof.begin("tile bwd host prefetch");
        E.h_prepare(E.tiles[0], 0, hk);
        prof.end();
      }
      // host keep (W2): tile u's kept rows into its ring slot on hk_stream; tile u + 1's copy runs beside tile u
      const bool hkk = E.hk_run && !ts.hkeep.empty();
      auto hk_fetch = [&](size_t u) {
        const auto& tu = E.tiles[u];
        for (size_t q = 0; q < ts.hkeep.size(); ++q) {
          const int v = ts.hkeep[q];
          const int64_t w = E.values[size_t(v)].width();
          fp* const hp = E.hk_at(size_t(ti), u, ts.hk_off[q], tu.n1 - tu.n0);
          E.hk_wait(hp + (tu.n1 - tu.n0) * w);
          E.hk_copy(E.keep_glob[size_t(v)] + int64_t(u & 1) * E.hk_rows * w, hp, size_t((tu.n1 - tu.n0) * w) * sizeof(fp), false);
        }
        CK(cudaEventRecord(E.hk_ev[2 + (u & 1)], E.hk_stream));
      };
      if (hkk && !E.tiles.empty()) {
        CK(cudaEventRecord(E.hk_ev[6], E.stream));
        CK(cudaStreamWaitEvent(E.hk_stream, E.hk_ev[6], 0));
        if (E.hk_tile(size_t(ti), 0)) hk_fetch(0);
      }
      E.tile_dv_set(ts);
      int tid = 0;
      std::vector<std::pair<fp*, int64_t>> local_grads;
      auto tile_bwd = [&](const auto& t) {
        const int64_t nt = t.n1 - t.n0;
        const size_t me = size_t(&t - E.tiles.data());
        const bool hk_here = hkk && E.hk_tile(size_t(ti), me);
        const bool hk_skip_here = hk_here || (hkk && E.hk_dev_tile(size_t(ti), me));  // (device keep: read in place)
        if (hkk && me + 1 < E.tiles.size() && E.hk_tile(size_t(ti), me + 1)) {
          if (me >= 1) CK(cudaStreamWaitEvent(E.hk_stream, E.hk_ev[4 + ((me + 1) & 1)], 0));  // tile me - 1 done
          hk_fetch(me + 1);
        }
        E.cur_tile = int(me);
        if (pf && size_t(tid) + 1 < E.tiles.size()) {
          prof.begin("tile bwd host prefetch");
          E.h_prepare(E.tiles[size_t(tid) + 1], tid + 1, hk);
          prof.end();
        }
        E.tile_view(t);
        tile_receiver(E, t);
        if (pf) {
          E.h_bind(t, tid, hk);  // this tile's edges, lists and cached rows, prepared above
        } else {
          E.tile_edges(t);
          E.tile_lists(t);
        }
        E.tile_bind(ts, true, true);
        prof.begin("tile bwd geometry+sph");
        if (E.geo_tiled) E.tile_geom(t, true);
        if (E.y_tiled) E.tile_sph(t, true);
        prof.end();
        if (hk >= 0 && !pf) {
          prof.begin("tile bwd host fetch");
          E.h_tile(t, tid, hk);
          prof.end();
        }
        ++tid;
        prof.begin("tile bwd copy in/zero");
        for (int v : ts.bwd_gather)
          E.tile_rows_copy(v, t, E.data_cur[size_t(v)], E.tile_arena.p + ts.d_off[size_t(v)], true);
        for (int v : ts.gprox)
          if (ts.g_off[size_t(v)] >= 0)
            E.tile_rows_copy(v, t, E.grad_glob[size_t(v)], E.tile_arena.p + ts.g_off[size_t(v)], true);
        prof.end();
        if (hk_here) CK(cudaStreamWaitEvent(E.stream, E.hk_ev[2 + (me & 1)], 0));
        for (int j : ts.replay) {
          if (hk_skip_here && std::find(ts.hk_skip.begin(), ts.hk_skip.end(), j) != ts.hk_skip.end()) continue;
          prof.begin("tile replay " + E.ops[size_t(j)]->tag + "@" + std::to_string(ti));
          E.replaying = true;
          E.ops[size_t(j)]->forward(E);
          E.replaying = false;
          prof.end();
        }
        for (int j = ts.last; j >= ts.first; --j) {
          COp& op = *E.ops[size_t(j)];
          bool any = false;
          for (int k : op.in) any = any || E.val(k).needs_grad;
          if (any) {
            prof.begin("tile bwd " + op.tag + "@" + std::to_string(ti));
            if (auto z = ts.zero_at.find(j); z != ts.zero_at.end()) {  // local gradients start here
              local_grads.clear();
              for (const auto& [off, w] : z->second) local_grads.push_back({E.tile_arena.p + off, nt * w});
              zero(local_grads);
            }
            if (ts.seed_at == j && nt)
              if (E.halo.on)
                k_fill_owned<<<nblocks(nt, 256), 256, 0, E.stream>>>(nt, 1.0, E.tile_arena.p + ts.g_off[size_t(E.E_id)],
                                                                      E.halo.ghost.p + t.n0);
              else
                k_fill<<<nblocks(nt, 256), 256, 0, E.stream>>>(nt, 1.0, E.tile_arena.p + ts.g_off[size_t(E.E_id)]);
            op.backward(E);
            prof.end();
          }
        }
        prof.begin("tile bwd copy out+forces");
        for (int v : ts.gprox)
          if (ts.g_off[size_t(v)] >= 0)
            E.tile_rows_copy(v, t, E.grad_glob[size_t(v)], E.tile_arena.p + ts.g_off[size_t(v)], false);
        const int64_t e0 = E.row_ptr_h[size_t(t.n0)], ne = E.row_ptr_h[size_t(t.n1)] - e0;
        if (E.geo_tiled) {  // this tile's dE/dvec straight into forces and the per-atom virial
          if (ne)
            sph_launch_L(E.sh_lmax, [&](auto lf) {
              k_tile_dvec<decltype(lf)::value><<<nblocks(ne, 128), 128, 0, E.stream>>>(
                  ne, E.tile_vec.p, E.tile_r.p, E.dv_pend_y ? E.tile_gy.p : nullptr, E.tile_gr.p, E.tile_dvec.p,
                  E.sh_lmax, E.dv_y_stride, int(E.sh_yzx), int(E.tile_dv));
            });
          if (t.n1 > t.n0)
            k_tile_recv_forces<<<nblocks(t.n1 - t.n0, 128), 128, 0, E.stream>>>(
                t.n1 - t.n0, t.n0, g.row_ptr.p, e0, E.tile_vec.p, E.tile_dvec.p, f_acc,
                E.vir_per_sys ? E.tile_w.p : E.w_node.p, E.vir_per_sys, f_perm);
          if (E.vir_per_sys && S && t.n1 > t.n0)
            k_tile_sys_virial<<<unsigned(S), 128, 9 * 128 * sizeof(double), E.stream>>>(t.n1 - t.n0, t.n0, g.system.p,
                                                                                    E.tile_w.p, E.vir_acc.p);
          if (E.tile_ga) {
            if (ne)
              k_tile_send_forces_atomic<<<nblocks(ne, 128), 128, 0, E.stream>>>(ne, E.gv.sender.p + e0, E.tile_dvec.p,
                                                                                f_acc, f_perm);
          } else if (E.gv.n_snd)
            k_tile_send_forces<<<nblocks(E.gv.n_snd, 128), 128, 0, E.stream>>>(
                E.gv.n_snd, E.gv.snodes.p, E.gv.send_ptr.p, E.gv.send_edges32.p, e0 - E.gv.send_base, E.tile_dvec.p, f_acc,
                f_perm);  // (row of id q: q + send_base - e0)
          if (E.atom_vir_out) {  // per-atom virials: this tile's receivers' and senders' halves
            if (t.n1 > t.n0)
              k_tile_atom_virial_recv<<<nblocks(t.n1 - t.n0, 128), 128, 0, E.stream>>>(
                  t.n1 - t.n0, t.n0, g.row_ptr.p, e0, E.tile_vec.p, E.tile_dvec.p, E.atom_w.p);
            if (E.tile_ga) {
              if (ne)
                k_tile_atom_virial_atomic<<<nblocks(ne, 128), 128, 0, E.stream>>>(ne, E.gv.sender.p + e0, E.tile_vec.p,
                                                                                  E.tile_dvec.p, E.atom_w.p);
            } else if (E.gv.n_snd)
              k_tile_atom_virial_send<<<nblocks(E.gv.n_snd, 128), 128, 0, E.stream>>>(
                  E.gv.n_snd, E.gv.snodes.p, E.gv.send_ptr.p, E.gv.send_edges32.p, e0 - E.gv.send_base, E.tile_vec.p,
                  E.tile_dvec.p, E.atom_w.p);
          }
        } else if (E.y_tiled && ne && E.dv_pend_y) {  // fold this tile's dE/dY into dE/dvec
          sph_launch_L(E.sh_lmax, [&](auto lf) {
            k_dvec_add<decltype(lf)::value><<<nblocks(ne, 128), 128, 0, E.stream>>>(
                e0, ne, g.vec.p, g.r.p, E.tile_gy.p, E.g_vec.p, E.sh_lmax, nY, int(E.sh_yzx));
          });
        }
        prof.end();
        if (hkk) CK(cudaEventRecord(E.hk_ev[4 + (me & 1)], E.stream));  // its ring slot may be refilled
      };
      // TM_HALO_OVERLAP: the tiles with boundary rows first (every edge of a ghost sender is in them, so after
      // them the ghost rows' dE/dH is complete), then the interior tiles, beside the return of those rows (mode 1;
      // mode 2 keeps this order and returns them after all tiles, the same bits). Otherwise in tile order.
      bool hx_back = false;
      if (E.hx_order(ts.first) && hk < 0 && !hkk) {
        std::vector<size_t> inner, outer;
        for (size_t u = 0; u < E.tiles.size(); ++u) (E.tiles[u].n1 <= g.n_interior ? inner : outer).push_back(u);
        if (ts.once) {  // both exchanges of this layer are here: half of the interior tiles beside each
          const auto half = inner.begin() + std::ptrdiff_t((inner.size() + 1) / 2);
          const std::vector<size_t> head(inner.begin(), half);
          inner.erase(inner.begin(), half);
          auto run_head = [&] {
            for (size_t u : head) tile_bwd(E.tiles[u]);
          };
          if (late_halo) {
            E.halo_exchange(E.halo_values(ts.first)[0], false, run_head);
            if (!head.empty()) ++E.hx_calls[0];
          } else {
            run_head();
          }
        }
        for (size_t u : outer) tile_bwd(E.tiles[u]);
        auto run_inner = [&] {
          for (size_t u : inner) tile_bwd(E.tiles[u]);
        };
        if (E.hx == 1 && !inner.empty()) {
          E.tile_bind(ts, false);  // (the exchange packs from the graph-sized gradient)
          E.full_view();
          E.halo_exchange(E.halo_values(ts.first)[0], true, run_inner);
          ++E.hx_calls[1];
          hx_back = true;
        } else {
          run_inner();
        }
      } else {
        for (const auto& t : E.tiles) tile_bwd(t);
      }
      E.tile_bind(ts, false);
      E.full_view();
      if (ts.once) sum_energies();
      E.h_bound = -1;
      if (hk >= 0) E.h_end(hk);
      if (!hx_back)
      for (int hv : E.halo_values(ts.first)) {  // ghost rows' gradients to their owners
        prof.begin("halo reverse");
        E.halo_exchange(hv, true);
        prof.end();
      }
      i = ts.first;  // the loop's --i continues before the layer
      continue;
    }
    for (int j : E.replay_before[size_t(i)]) {  // recompute this layer's internals
      COp& rop = *E.ops[size_t(j)];
      E.values[size_t(rop.out)].data.p = E.data_cur[size_t(rop.out)] = E.data_rep[size_t(rop.out)];
      prof.begin("replay " + rop.tag);
      E.replaying = true;
      rop.forward(E);
      E.replaying = false;
      prof.end();
    }
    COp& op = *E.ops[size_t(i)];
    bool any = false;
    for (int k : op.in) any = any || E.val(k).needs_grad;
    // TM_HALO_OVERLAP: the conv may return its ghost rows' gradients itself, beside its interior rows
    E.hx_done = false;
    if (any) {
      prof.begin("bwd " + op.tag);
      zero(E.zero_before[size_t(i)]);
      E.hx_now = E.hx_delegate(i);
      if (E.dv_on && !op.dv_self())  // (an op reading the harmonics may write both rows, as the convs do)
        for (int k : op.in) {
          if (k == E.Y_id) E.dv_zero_y();
          E.dv_pend_r = E.dv_pend_r || k == E.r_id;
        }
      op.backward(E);
      E.hx_now = false;
      prof.end();
    }
    if (!E.hx_done)
      for (int hv : E.halo_values(i)) {
        prof.begin("halo reverse");
        E.halo_exchange(hv, true);
        prof.end();
      }
    E.hx_done = false;
  }
  prof.begin("bwd final");
  if (E.geo_tiled) {  // forces and virial were accumulated per tile
    if (need_forces && fo_p && N && !f_perm)
      k_scatter3<<<nblocks(N, 128), 128, 0, E.stream>>>(N, g.node_perm.p, E.f_int.p, (double*)fo_p);
    if (need_virial && vi_p && S && E.vir_per_sys)
      k_sys_virial_sym<<<nblocks(S, 64), 64, 0, E.stream>>>(S, E.vir_acc.p, (double*)vi_p);
    else if (need_virial && vi_p && S)
      k_sys_virial_nodes<<<unsigned(S), 128, 9 * 128 * sizeof(double), E.stream>>>(g.sys_node_ptr.p, g.sys_nodes.p,
                                                                                 E.w_node.p, (double*)vi_p);
    if (E.lr) {  // the long-range ops' dE/dpos and strain derivatives, as k_forces and k_sys_virial_fin add them
      if (need_forces && fo_p && N)
        k_sub_perm3<<<nblocks(N, 128), 128, 0, E.stream>>>(N, g.node_perm.p, E.g_pos.p, (double*)fo_p);
      if (need_virial && vi_p && S) k_add_sym9<<<nblocks(S, 64), 64, 0, E.stream>>>(S, E.g_strain.p, (double*)vi_p);
    }
    if (E.atom_vir_out && N)
      k_scatter9<<<nblocks(N, 128), 128, 0, E.stream>>>(N, g.node_perm.p, E.atom_w.p, E.atom_vir_out);
    prof.end();
    if (E.chosen_fallback && !E.regrown) {  // with every buffer of this call allocated: what is left
      size_t f = 0, t = 0;
      CK(cudaMemGetInfo(&f, &t));
      E.last_free_after = int64_t(f);
    }
    return;
  }
  // small graphs: forces and virial partials in one launch (k_forces_virial_small, TM_TAIL_SMALL=0 off, 1 any size;
  // default: N <= 1280 atoms)
  static const int tail_mode = [] {
    const char* v = std::getenv("TM_TAIL_SMALL");
    return v && *v ? std::atoi(v) : -1;
  }();
  // not with long-range (polar) ops, whose dE/dpos and strain terms the unfused kernels add
  // TM_FORCES_WARP (#746; 0 off): a graph of one system whose virial the dE/dvec kernel can sum (k_dvec_vir) takes
  // that path at every size, its forces by k_forces_virial_small's warp per node without virial blocks (at most 1280
  // atoms that kernel's virial blocks re-read every edge; above, k_forces ran a thread per node and component, a
  // long serial chain of loads for few threads). The forces keep their bits up to 1280 atoms and change at rounding
  // level above; the virial changes at rounding level (another summation order).
  static const bool fwarp_on = env_on("TM_FORCES_WARP");
  static const bool dvec_vir_on = env_on("TM_DVEC_VIR");
  const bool vir_by_dvec = dvec_vir_on && need_virial && vi_p && S == 1 && Ne && !E.alch && !E.lr && !E.y_tiled;
  const bool fwarp = !E.dv_pair && fwarp_on && tail_mode != 1 && !E.lr && (vir_by_dvec || !need_virial || !vi_p);
  const bool tail_small = !fwarp && need_forces && fo_p && N && Ne && !E.lr &&
                          (tail_mode == 1 || (tail_mode < 0 && N <= 1280));
  // larger graphs of one system: the virial summed by the dE/dvec kernel (k_dvec_vir, TM_DVEC_VIR=0: k_sys_virial_part)
  // (TM_CONV_BWD_FUSE: adding the rows other ops wrote, if any; else k_sys_virial_part)
  const bool dv_rows = E.dv_on && (E.dv_pend_y || E.dv_pend_r);
  const bool dvec_vir = !tail_small && vir_by_dvec && (!E.dv_on || dv_rows);
  // TM_TAIL_FUSE (#746): that dE/dvec kernel and the forces' warp per node in one launch (k_dvec_vir_forces); 0 off,
  // 1 any size, default up to 1280 atoms (Si 512: -2.5 us; at 4096 atoms the waiting force blocks hold SM slots the
  // dE/dvec blocks need: +8 us)
  static const int tail_fuse_mode = int(env_int("TM_TAIL_FUSE", -1));
  const bool tail_fuse = tail_fuse_mode != 0 && (tail_fuse_mode == 1 || N <= 1280) && fwarp && need_forces && fo_p &&
                         N && !E.alch;
  // The force launch already waits for all edge derivatives. Finish the
  // virial there too, avoiding a fence and a counter per derivative block.
  static const bool defer_on = env_on("TM_DVEC_DEFER");
  const int64_t active = E.live();
  const bool defer_sm80 = E.sm80 && sizeof(fp) == 4 && N >= 4096 && active >= 32 * N && active <= 128 * N;
  const bool defer = (E.sm100 || defer_sm80) && defer_on && dvec_vir && !tail_fuse &&
                     need_forces && fo_p && N > 1280 && fwarp;
  const unsigned parts = unsigned(std::min<int64_t>((Ne + 127) / 128, kDvecVirBlocks));
  // Gather the immutable edge indices while waiting for the last
  // derivative block. The gradient reads still follow the ticket fence.
  static const bool prefetch_on = env_on("TM_FORCE_PREFETCH");
  const bool prefetch = prefetch_on && sizeof(fp) == 4 && E.sh_lmax == 3 && S == 1 &&
                        ((E.sm80 && E.n_sm == 108 && N >= 128 && N <= 512) ||
                         (E.sm100 && E.n_sm == 148 && E.mixed && N >= 208 && N <= 296)) &&
                        active >= 32 * N && active <= 128 * N;
  if (E.dv_on && env_flag("TM_DEBUG") && E.dv_calls++ == 0)
    fprintf(stderr, "conv bwd fuse: dE/dvec from the convs' kernels; rows added after: dE/dY %d, dE/dr %d\n",
            int(E.dv_pend_y), int(E.dv_pend_r));
  if (Ne && E.alch)  // alchemical weights: dE/dvec through w Y, and dE/dw_e += gY. Y
    sph_launch_L(E.sh_lmax, [&](auto lf) {
      k_dvec_alch<decltype(lf)::value><<<nblocks(Ne, 128), 128, 0, E.stream>>>(
          Ne, g.vec.p, g.r.p, E.values[0].grad.p, E.values[1].grad.p, E.g_vec.p, E.sh_lmax, nY, int(E.sh_yzx),
          E.alch_we.p, E.alch_ge.p);
    });
  else if (dvec_vir && tail_fuse) {
    const unsigned nb = unsigned(std::min<int64_t>((Ne + 127) / 128, kDvecVirBlocks));
    E.vir_part.ensure(size_t(nb) * 9);
    if (!E.dvec_fin.p) {
      E.dvec_fin.ensure(1);
      CK(cudaMemsetAsync(E.dvec_fin.p, 0, sizeof(unsigned), E.stream));
    }
    // Limit redundant arithmetic to short graphs with spare block capacity.
#if !defined(__HIPCC__)
    static const bool fixed_degree = env_on("TM_SPH_FIXL");
    if (tail_fuse_mode < 0 && fixed_degree && E.sh_lmax == 3 && nY == 16 && !E.sh_yzx && !E.dv_on &&
        N >= 16 && N <= 128 && nb <= 32 && Ne <= 96 * N && N + nb <= 2 * E.n_sm) {
      k_dvec_rows<<<nb + unsigned(N), 128, 9 * 128 * sizeof(double), E.stream>>>(
          Ne, g.vec.p, g.r.p, E.values[0].grad.p, E.values[1].grad.p, E.g_vec.p, E.r_dead, E.vir_part.p,
          E.dvec_fin.p, (double*)vi_p, nb, E.gv.rows(), E.gv.send_ptr.p, E.gv.send_edges32.p,
          g.node_perm.p, (double*)fo_p);
    } else
#endif
    {
      if (!E.tail_cnt.p) {
        E.tail_cnt.ensure(3);
        CK(cudaMemsetAsync(E.tail_cnt.p, 0, 3 * sizeof(unsigned), E.stream));
      }
      const unsigned nfb = unsigned((N + 3) / 4);
      sph_launch_L(E.sh_lmax, [&](auto lf) {
        auto kernel = k_dvec_vir_forces<decltype(lf)::value>;
        if constexpr (decltype(lf)::value == 3 && sizeof(fp) == 4) {
          if (prefetch) {
            kernel = k_dvec_vir_forces<3, true>;
            if (env_flag("TM_DEBUG")) fprintf(stderr, "forces: prefetch ticket, N=%lld\n", (long long)N);
          }
        }
        kernel<<<nb + nfb, 128, 9 * 128 * sizeof(double), E.stream>>>(
            Ne, g.vec.p, g.r.p, E.dv_on && !E.dv_pend_y ? nullptr : E.values[0].grad.p, E.values[1].grad.p, E.g_vec.p,
            E.sh_lmax, E.dv_y_stride, int(E.sh_yzx), E.r_dead, E.vir_part.p, E.dvec_fin.p, (double*)vi_p, int(E.dv_on), nb,
            E.tail_cnt.p, N, E.gv.rows(), E.gv.send_ptr.p, E.gv.send_edges32.p, g.node_perm.p, (double*)fo_p);
      });
    }
  } else if (dvec_vir) {
    E.vir_part.ensure(size_t(parts) * 9);
    if (!defer && !E.dvec_fin.p) {
      E.dvec_fin.ensure(1);
      CK(cudaMemsetAsync(E.dvec_fin.p, 0, sizeof(unsigned), E.stream));
    }
    sph_launch_L(E.sh_lmax, [&](auto lf) {
      auto launch = [&](auto pending) {
        k_dvec_vir<decltype(lf)::value, decltype(pending)::value><<<parts, 128, 9 * 128 * sizeof(double), E.stream>>>(
            Ne, g.vec.p, g.r.p, E.dv_on && !E.dv_pend_y ? nullptr : E.values[0].grad.p, E.values[1].grad.p, E.g_vec.p,
            E.sh_lmax, E.dv_y_stride, int(E.sh_yzx), E.r_dead, E.vir_part.p, E.dvec_fin.p, (double*)vi_p, int(E.dv_on));
      };
      if (defer) launch(std::true_type{});
      else launch(std::false_type{});
    });
  } else if (Ne && E.dv_on) {  // (TM_CONV_BWD_FUSE) only the rows other ops wrote, added
    if (E.dv_pend_y || E.dv_pend_r)
      sph_launch_L(E.sh_lmax, [&](auto lf) {
        k_dvec<decltype(lf)::value><<<nblocks(Ne, 128), 128, 0, E.stream>>>(
            Ne, g.vec.p, g.r.p, E.dv_pend_y ? E.values[0].grad.p : nullptr, E.values[1].grad.p, E.g_vec.p, E.sh_lmax,
            E.dv_y_stride, int(E.sh_yzx), E.r_dead, 1);
      });
  } else if (Ne)
    sph_launch_L(E.sh_lmax, [&](auto lf) {
      k_dvec<decltype(lf)::value><<<nblocks(Ne, 128), 128, 0, E.stream>>>(
          Ne, g.vec.p, g.r.p, E.y_tiled ? nullptr : E.values[0].grad.p, E.values[1].grad.p, E.g_vec.p, E.sh_lmax, nY,
          int(E.sh_yzx), E.r_dead, 0);
    });
  E.alch_grad_ready = E.alch;
  if (E.atom_vir_out && N)  // per-atom virials
    k_atom_virial<<<nblocks(N, 128), 128, 0, E.stream>>>(N, E.gv.rows(), E.gv.send_ptr.p, E.gv.send_edges32.p,
                                                         g.node_perm.p, g.vec.p, E.g_vec.p, E.atom_vir_out);
  if (tail_small && E.dv_pair && need_virial && vi_p && S == 1) {
    const int chunks = int(std::min<int64_t>(128, (Ne + 127) / 128));
    E.vir_part.ensure(size_t(chunks) * 8);
    if (!E.tail_fin.p) {
      E.tail_fin.ensure(1);
      CK(cudaMemsetAsync(E.tail_fin.p, 0, sizeof(unsigned), E.stream));
    }
    const int nfb = int((N + 3) / 4);
    auto pair_kernel = k_pair_tail<false>;
    if (prefetch) {
      pair_kernel = k_pair_tail<true>;
      if (env_flag("TM_DEBUG")) fprintf(stderr, "forces: prefetch pair, N=%lld\n", (long long)N);
    }
    pair_kernel<<<unsigned(nfb + chunks), 128, 6 * 128 * sizeof(double), E.stream>>>(
        N, nfb, E.gv.rows(), E.gv.send_ptr.p, E.gv.send_edges32.p, g.node_perm.p, E.g_vec.p, (double*)fo_p,
        Ne, g.vec.p, chunks, E.vir_part.p, E.tail_fin.p, (double*)vi_p);
  } else if (tail_small) {  // forces never depend on whether the virial is asked for (same kernel either way)
    const bool vir = need_virial && vi_p && S;
    const int chunks = int(std::max<int64_t>(1, std::min<int64_t>(64, (Ne / std::max<int64_t>(S, 1)) / 256)));
    if (vir) E.vir_part.ensure(size_t(S) * chunks * 9);
    const int nfb = int((N + 3) / 4);
    static const bool tail_fold = env_on("TM_TAIL_FOLD");  // (=0: the k_sys_virial_fin launch, A/B, same bits)
    unsigned* fin = nullptr;
    if (vir && tail_fold) {
      if (!E.tail_fin.p) {
        E.tail_fin.ensure(1);
        CK(cudaMemsetAsync(E.tail_fin.p, 0, sizeof(unsigned), E.stream));
      }
      fin = E.tail_fin.p;
    }
    k_forces_virial_small<<<unsigned(nfb + (vir ? S * chunks : 0)), 128, 9 * 128 * sizeof(double), E.stream>>>(
        N, nfb, E.gv.rows(), E.gv.send_ptr.p, E.gv.send_edges32.p, g.node_perm.p, E.g_vec.p, (double*)fo_p,
        g.sys_edge_ptr.p, g.sys_edges.p, g.vec.p, chunks, E.vir_part.p, S, fin, (double*)vi_p);
    if (vir && !fin) k_sys_virial_fin<<<unsigned(S), 32, 0, E.stream>>>(chunks, E.vir_part.p, (double*)vi_p, nullptr);
  } else {
  if (need_forces && fo_p && N && fwarp && dvec_vir && tail_fuse) {
    // (forces done by k_dvec_vir_forces above)
  } else if (defer) {
    if (env_flag("TM_DEBUG")) fprintf(stderr, "forces: finishing virial with six blocks, N=%lld\n", (long long)N);
    k_forces_dvec_fin<<<unsigned((N + 3) / 4 + 6), 128, 0, E.stream>>>(
        N, E.gv.rows(), E.gv.send_ptr.p, E.gv.send_edges32.p, g.node_perm.p, E.g_vec.p, (double*)fo_p,
        parts, E.vir_part.p, (double*)vi_p);
  } else if (need_forces && fo_p && N && fwarp)
    k_forces_virial_small<<<unsigned((N + 3) / 4), 128, 0, E.stream>>>(
        N, int((N + 3) / 4), E.gv.rows(), E.gv.send_ptr.p, E.gv.send_edges32.p, g.node_perm.p, E.g_vec.p, (double*)fo_p,
        nullptr, nullptr, nullptr, 1, nullptr);
  else if (need_forces && fo_p && N)
    k_forces<<<nblocks(3 * N, 64), 64, 0, E.stream>>>(N, E.gv.rows(), E.gv.send_ptr.p, E.gv.send_edges32.p,
                                                    g.node_perm.p, E.g_vec.p, (double*)fo_p,
                                                    E.lr ? E.g_pos.p : nullptr);
  if (need_virial && vi_p && S && !dvec_vir)
  {
    const int chunks = int(std::max<int64_t>(1, std::min<int64_t>(64, (Ne / std::max<int64_t>(S, 1)) / 2048)));
    E.vir_part.ensure(size_t(S) * chunks * 9);
    // TM_TAIL_FOLD: the last block sums the partials (not with long-range strain terms: k_sys_virial_fin adds them)
    static const bool tail_fold = env_on("TM_TAIL_FOLD");
    unsigned* fin = nullptr;
    if (tail_fold && !E.lr) {
      if (!E.tail_fin.p) {
        E.tail_fin.ensure(1);
        CK(cudaMemsetAsync(E.tail_fin.p, 0, sizeof(unsigned), E.stream));
      }
      fin = E.tail_fin.p;
    }
    k_sys_virial_part<<<unsigned(S * chunks), 128, 9 * 128 * sizeof(double), E.stream>>>(
        g.sys_edge_ptr.p, S == 1 ? nullptr : g.sys_edges.p, g.vec.p, E.g_vec.p, chunks, E.vir_part.p, S, fin, (double*)vi_p);
    if (!fin)
      k_sys_virial_fin<<<unsigned(S), 32, 0, E.stream>>>(chunks, E.vir_part.p, (double*)vi_p,
                                                         E.lr ? E.g_strain.p : nullptr);
  }
  }
  prof.end();
  };
  auto pipeline = [&](uintptr_t pos_p, uintptr_t shifts_p, uintptr_t cells_p, uintptr_t en_p, uintptr_t fo_p, uintptr_t vi_p,
                      uintptr_t ne_p) {
    bool mirrored = false;
    evaluate(pos_p, shifts_p, cells_p, en_p, fo_p, vi_p, ne_p, mirrored);
    // All other paths, including early returns, still copy the final flag for check_geometry_synced.
    if (!mirrored) CK(cudaMemcpyAsync(E.geometry_error_h, E.geometry_error.p, sizeof(int), cudaMemcpyDeviceToHost, E.stream));
  };
  // Graph replay removes per-kernel launch cost; it pays off while the CPU cannot launch the ~150-200 kernels
  // faster than the GPU runs them. TM_GRAPH=1 forces it on, TM_GRAPH=0 off; default: N < TM_GRAPH_MAX (1280: the
  // host is the limit up to about a thousand atoms). A call with a new graph version runs directly and only the
  // second call of a version can capture, so compute() with a new neighbour list every call never captures.
  // An extended window on SM80 and SM100 waits longer for evidence of reuse.
  static const int graph_mode = [] {
    const char* v = std::getenv("TM_GRAPH");
    return v ? std::atoi(v) : -1;
  }();
  static const int64_t graph_max = [] {
    const char* v = std::getenv("TM_GRAPH_MAX");
    return v && *v ? int64_t(std::atoll(v)) : int64_t(1280);
  }();
  // no host callbacks in a graph; the long-range ops' host-side geometry is prepared before the pipeline (lr_prepare)
  // and their per-system inputs are part of the key (lr_epoch), so polar models replay too
  static const bool default_limit = !std::getenv("TM_GRAPH_MAX");
  // Reusing stable inputs amortises capture on medium graphs. Keep
  // the original short-graph policy on all other paths and overrides.
  const bool medium = (E.sm100 && E.mixed && N <= 36LL * E.n_sm) ||
                      (E.sm80 && sizeof(fp) == 4 && N <= 4096);
  // Prepared ASE lists keep integer images on the device. The topology
  // version and the static IO key protect the images and cell on replay.
  const bool medium_images = E.sm80 && sizeof(fp) == 4 && E.image_cells && g.internal_shifts &&
                             N <= (E.mixed ? 48LL * E.n_sm : 2048);
  const bool extended_window = graph_mode < 0 && default_limit && N >= graph_max &&
                               (g.internal_shifts ? medium_images : medium) &&
                               E.live() <= (medium_images && E.mixed ? 128 : 96) * N && E.single_schedules() &&
                               E.static_io &&
                               !node_energy && E.inputs.empty() && !E.lr && !E.active_tile_rows && nl_version >= 0;
  const bool graphs_on = !E.halo.on && (graph_mode == 1 || (graph_mode < 0 && N < graph_max) || extended_window);
  // node inputs (the joint embedding) are staged like the positions, so their models replay graphs too (
  // TM_INPUT_GRAPH=0: no graphs with node inputs, as before, A/B)
  static const bool input_graphs = env_on_prefix("TM_INPUT_GRAPH");
  if (E.lr) {  // a polar model: a change of its per-system inputs is a new graph key; host geometry outside any capture
    const auto& in = E.sysin;
    auto& seen = E.lr_seen;
    if (in.cells != seen.cells || in.pbc != seen.pbc || in.charge != seen.charge || in.spin != seen.spin ||
        in.field != seen.field) {
      seen = in;
      ++E.lr_epoch;
    }
    lr_prepare(E, (const double*)positions);
  }
  // a MACEField's field: staged here, outside any capture; a replayed graph reads the buffer's current values
  if (E.field_model) field_prepare(E, S);
  E.last_grads = (need_forces || need_virial) && E.values[E.E_id].needs_grad;
  // (a system in mace-torch's box around an open structure has k-vectors that follow the positions: never a graph)
  // (alchemical weights: run directly; a captured graph of the unweighted pipeline stays valid for later calls)
  // (phase marks: they synchronise the stream, which a capture forbids)
  const bool graph_eligible = graphs_on && (E.inputs.empty() || input_graphs) && !prof.on && N > 0 &&
                              !E.atom_vir_out && !(E.lr && lr_boxed(E)) && !E.alch && !E.repeated_weights && !E.stage_hook &&
                              !(E.core && E.split_rows(N));
  // Lazy sender lists and per-tile receiver blocks read list sizes back to the host during backward.
  // Host-offload debug statistics do the same. Stream capture forbids those synchronizations, even when
  // TM_GRAPH=1; preserve the memory plan and execute these schedules directly. Stored lists, untiled
  // receiver chunks and energy-only calls can still replay.
  const bool host_sync_schedule = E.active_tile_rows > 0 && (need_forces || need_virial) &&
      (E.lazy_lists || (E.gh_active && E.gh_chunk > 0) || (!E.h_list.empty() && env_flag("TM_DEBUG")));
  if (graph_eligible && host_sync_schedule) {
    E.notify("CUDA graph replay is unavailable for this tiled schedule because it needs host synchronization "
             "(lazy tile lists, per-tile receiver blocks or host-offload debug statistics); "
             "running directly with the same memory plan");
    E.drop_graph();  // a later compatible schedule must capture its own pipeline
  }
  if (!graph_eligible || host_sync_schedule) {
    pipeline(positions, shifts, uintptr_t(E.image_cells), energy, forces, virial, node_energy);
    CK(cudaGetLastError());
    return;
  }
  const int64_t key[9] = {N, Ne, S, nl_version, int64_t(need_forces), int64_t(need_virial),
                          int64_t(node_energy != 0), int64_t(ishift), E.lr_epoch};
  auto same = [&](const int64_t* a) { return std::equal(a, a + 9, key); };
  E.st_pos.ensure(3 * size_t(N));
  E.st_shift.ensure(3 * size_t(Ne) + 1);
  E.st_en.ensure(size_t(S) + 1);
  E.st_fo.ensure(3 * size_t(N) + 1);
  E.st_vi.ensure(9 * size_t(S) + 1);
  E.st_ne.ensure(size_t(N) + 1);
  // the captured graph reads each node input from its staging buffer; replay only while those are the same
  bool inputs_same = E.st_in_cap.size() == E.inputs.size();
  for (const auto& [id, in] : E.inputs) {
    auto& b = E.st_in[id];
    b.ensure(size_t(in.n) + 1);
    auto c = E.st_in_cap.find(id);
    inputs_same = inputs_same && c != E.st_in_cap.end() && c->second == CudaEngineImpl::Input{b.p, in.n, in.per_system};
  }
  // Static IO (set_static_io, the MD step graphs): the caller keeps its position, output and cell buffers at the same
  // addresses from call to call, so the captured graph reads and writes them directly (no staging copy of the positions
  // and cells, no copies of the outputs) and replays only while the addresses are those it captured. Not with node
  // inputs or node energies. A graph read from the caller's edge arrays (Cartesian or integer shifts: compute_graph's
  // packed path, #765) reads its shifts in place too, once two calls in a row came with the same addresses (a caller
  // that passes new buffers every call keeps the staged graph instead of recapturing every call); TM_SIO_EDGES=0
  // stages those as before (A/B).
  static const bool sio_edges = env_on("TM_SIO_EDGES");
  const int64_t io_now[6] = {int64_t(positions), int64_t(energy), int64_t(forces), int64_t(virial),
                             int64_t(uintptr_t(E.image_cells)), g.internal_shifts ? 0 : int64_t(shifts)};
  const bool io_repeat = std::equal(io_now, io_now + 6, E.io_last);
  std::copy(io_now, io_now + 6, E.io_last);
  // (a staged graph of this key already captured keeps replaying: switching to static IO would capture again, and
  // a graph of the other kind cannot be updated in place)
  const bool staged_graph = E.gexec && same(E.gkey) && inputs_same &&
                            std::all_of(E.gio, E.gio + 6, [](int64_t a) { return a == 0; });
  const bool sio = E.static_io && E.inputs.empty() && node_energy == 0 && positions && energy &&
                   (g.internal_shifts || (sio_edges && io_repeat && (shifts || !Ne) && !staged_graph));
  // Before capturing an image upload check the provider and embedding.
  // If either is unavailable, keep the ordinary transfer outside the graph.
  const bool image_miss = packed_input && ishift && (!reuse_plan || E.gio[6] != int64_t(packed_input)) &&
                          (!early_spline() || E.val(E.ops[emb_idx]->out).width() != 128);
  if (packed_input && (!sio || image_miss)) {
    CK(cudaMemcpyAsync((void*)positions, (const void*)packed_input, 8 * packed_words, cudaMemcpyHostToDevice, E.stream));
    packed_input = 0;
  }
  // A new pinned input allocation also invalidates replay.
  int64_t io[7] = {0, 0, 0, 0, 0, 0, int64_t(packed_input)};
  if (sio) std::copy(io_now, io_now + 6, io);
  // Untiled, single-system kernels write each result once. On SM80
  // compute_io supplies packed_output only for synchronous host results.
  // Include the mapped addresses in the key even if device scratch is unchanged.
  const bool mapped_images = E.image_cells &&
      (E.sm100 || (E.sm80 && sizeof(fp) == 4 && N >= 64 && N <= 768 &&
                   env_on("TM_SM80_PACKED_REPLAY")));
  if (sio && packed_output && !E.active_tile_rows && !E.lr && (!g.internal_shifts || mapped_images) &&
      E.geometry_error_mapped && !E.gx_plan && same(E.gwarm)) {
    cudaPointerAttributes attr{};
    CK(cudaPointerGetAttributes(&attr, reinterpret_cast<void*>(*packed_output)));
    if (attr.type == cudaMemoryTypeHost && attr.devicePointer) {
      const uintptr_t dst = uintptr_t(attr.devicePointer);
      forces = dst + (forces - energy);
      virial = dst + (virial - energy);
      energy = dst;
      io[1] = int64_t(energy);
      io[2] = int64_t(forces);
      io[3] = int64_t(virial);
      *packed_output = 0;
    }
  }
  const bool replay = E.gexec && same(E.gkey) && inputs_same && std::equal(io, io + 7, E.gio);
  if (extended_window && !same(E.gwarm)) E.replay_warm_calls = 0;
  if (!replay && (!same(E.gwarm) || (extended_window && E.replay_warm_calls < 4))) {
    // Run the first four calls of a new extended-window key eagerly, or
    // just the first call for the original short-graph policy.
    pipeline(positions, shifts, uintptr_t(E.image_cells), energy, forces, virial, node_energy);
    CK(cudaGetLastError());
    std::copy(key, key + 9, E.gwarm);
    if (extended_window) ++E.replay_warm_calls;
    return;
  }
  // A capture runs on the engine's own stream (the caller's stream may be the legacy default, which cannot be
  // captured); a replay is launched on the caller's stream itself, which any stream can take (no events: two API
  // calls and a cross-stream dependency less per call; TM_GRAPH_USER_STREAM=0 replays on the engine's stream, A/B)
  static const bool user_launch = env_on("TM_GRAPH_USER_STREAM");
  const bool own_stream = !replay || !user_launch;
  if (own_stream) {
    if (!E.gstream) {
      CK(cudaStreamCreateWithFlags(&E.gstream, cudaStreamNonBlocking));
      CK(cudaEventCreateWithFlags(&E.ev_in, cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&E.ev_out, cudaEventDisableTiming));
    }
    CK(cudaEventRecord(E.ev_in, user));
    CK(cudaStreamWaitEvent(E.gstream, E.ev_in, 0));
    E.stream = E.gstream;
    CB(cublasSetStream(E.blas, E.stream));
  }
  if (!sio) CK(cudaMemcpyAsync(E.st_pos.p, (const void*)positions, 3 * N * 8, cudaMemcpyDeviceToDevice, E.stream));
  // integer image indices are 4 bytes each and come with the cells, which are staged too
  if (Ne && !g.internal_shifts && !sio)
    CK(cudaMemcpyAsync(E.st_shift.p, (const void*)shifts, 3 * Ne * (ishift ? 4 : 8), cudaMemcpyDeviceToDevice,
                       E.stream));
  if (ishift && S && !sio) {
    E.st_cells.ensure(9 * size_t(S));
    CK(cudaMemcpyAsync(E.st_cells.p, E.image_cells, 9 * S * 8, cudaMemcpyDeviceToDevice, E.stream));
  }
  struct RestoreInputs {  // the ops read the staged inputs; the caller's pointers are back after the call
    std::map<int, CudaEngineImpl::Input>& live;
    std::map<int, CudaEngineImpl::Input> user;
    ~RestoreInputs() { live = user; }
  } restore{E.inputs, E.inputs};
  for (auto& [id, in] : E.inputs) {
    auto& b = E.st_in[id];
    if (in.n) CK(cudaMemcpyAsync(b.p, in.p, size_t(in.n) * 8, cudaMemcpyDeviceToDevice, E.stream));
    in.p = b.p;
  }
  // A replacement capture can run on the host while this call's kernels
  // execute. Only use direct static I/O on a warmed, untiled pipeline.
  // Stream capture records commands without running them. The event below
  // covers the eager evaluation, and only a subsequent hit launches the graph.
  static const bool overlap = env_on("TM_GRAPH_OVERLAP");
  const bool eager_update = !replay && overlap && extended_window && sio && E.gexec && E.graph_update() &&
      E.sm80 && sizeof(fp) == 4 && !E.mixed && !E.tf32 && E.opt.spline && N >= 2048 &&
      need_forces && need_virial && !g.internal_shifts && !packed_input && !packed_output &&
      !E.field_model && !E.checkpoint && !E.gx_plan && !E.gh_active && !E.regen_active &&
      E.out_values.empty() && E.grad_out_values.empty();
  if (!replay) {
    if (!E.graph_update()) E.drop_graph();
    if (eager_update) {
      pipeline(positions, shifts, uintptr_t(E.image_cells), energy, forces, virial, 0);
      CK(cudaGetLastError());
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "cuda graph: eager replacement, N=%lld\n", (long long)N);
    }
    struct CapturedGraph {
      cudaGraph_t handle = nullptr;
      ~CapturedGraph() { if (handle) cudaGraphDestroy(handle); }
    } gr;
    CK(cudaStreamBeginCapture(E.stream, cudaStreamCaptureModeRelaxed));
    if (sio)
      pipeline(positions, g.internal_shifts ? uintptr_t(E.st_shift.p) : shifts, uintptr_t(E.image_cells), energy,
               forces, virial, 0);
    else
      pipeline(uintptr_t(E.st_pos.p), uintptr_t(E.st_shift.p), uintptr_t(E.st_cells.p), uintptr_t(E.st_en.p),
               uintptr_t(E.st_fo.p), uintptr_t(E.st_vi.p), uintptr_t(E.st_ne.p));
    CK(cudaStreamEndCapture(E.stream, &gr.handle));
    bool updated = false;
    int why = -1;
    if (E.gexec) {
      cudaGraphExecUpdateResultInfo info{};
      updated = cudaGraphExecUpdate(E.gexec, gr.handle, &info) == cudaSuccess;
      why = int(info.result);
      if (!updated) {
        (void)cudaGetLastError();  // a topology change is not an error: instantiate afresh
        // The launch marker already describes the new capture. Discard
        // only the old executable when switching neighbour lists.
        const auto captured = E.fwd_schedule.applied_epoch;
        E.drop_graph();
        E.fwd_schedule.applied_epoch = captured;
      }
    }
    if (!updated) CK(cudaGraphInstantiate(&E.gexec, gr.handle, 0));
    ++E.graph_captures;
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "cuda graph: %s (update result %d, static io %d)\n", updated ? "updated in place" : "instantiated",
              why, int(sio));
    std::copy(key, key + 9, E.gkey);
    std::copy(io, io + 7, E.gio);
    std::copy(key, key + 9, E.gwarm);
    // what the executable graph now reads (set after it is instantiated or updated in place, whichever path
    // made it; a stale st_in_cap would recapture every call)
    E.st_in_cap = E.inputs;
    if (env_flag("TM_DEBUG") && !E.inputs.empty()) fprintf(stderr, "cuda graph: captured with node inputs\n");
  }
  if (!eager_update) {
    CK(cudaGraphLaunch(E.gexec, E.stream));
    if (replay) ++E.graph_replays;
  }
  if (S && !sio) CK(cudaMemcpyAsync((void*)energy, E.st_en.p, S * 8, cudaMemcpyDeviceToDevice, E.stream));
  if (node_energy && N) CK(cudaMemcpyAsync((void*)node_energy, E.st_ne.p, N * 8, cudaMemcpyDeviceToDevice, E.stream));
  if (need_forces && forces && N && !sio) CK(cudaMemcpyAsync((void*)forces, E.st_fo.p, 3 * N * 8, cudaMemcpyDeviceToDevice, E.stream));
  if (need_virial && virial && S && !sio) CK(cudaMemcpyAsync((void*)virial, E.st_vi.p, 9 * S * 8, cudaMemcpyDeviceToDevice, E.stream));
  if (own_stream) {
    CK(cudaEventRecord(E.ev_out, E.gstream));
    CK(cudaStreamWaitEvent(user, E.ev_out, 0));
    E.stream = user;
    CB(cublasSetStream(E.blas, user));
  }
  CK(cudaGetLastError());
  // Quintic tables and the exact fallback materialise weights even with opt.spline set.
  // Changing the prepared tables drops the graph, so skip the provider scan on a hit.
  E.static_plan_ready = can_hold && sio && !E.active_tile_rows && !E.checkpoint && !E.gh_active &&
                        (reuse_plan || !rex_need(E, 1));
  } catch (const cuda_detail::OutOfMemory&) {
    // abort_compute drops the graph, the cached graph version, the prepared tables and every memory-based
    // choice (forget_choices), so the next call rebuilds and chooses them like a freshly loaded engine;
    // buffers that did grow are kept for reuse.
    E.abort_compute(user);
    throw;
  } catch (const cuda_detail::ContextLost&) {  // a sticky error: only a new process recovers
    E.fail(user, true);
  } catch (const cuda_detail::RuntimeError&) {
    // any other CUDA or cuBLAS failure: the same rollback (fail), and the engine stays usable unless CUDA still fails
    // after it
    E.fail(user);
  } catch (...) {  // a host exception (std::bad_alloc, a rejected input, ...): the same rollback
    E.abort_compute(user);
    throw;
  }
}

// The members defined in this unit, for this unit's feature precision (TM_NS). The halo and cell-list members are
// instantiated in cuda_graph.cu, which defines them.
template class CudaEngineT<TM_NS::CudaEngineImpl>;

}  // namespace turbomace
