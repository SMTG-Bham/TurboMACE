// CUDA engine, graph stage: the internal graph built on the device, receiver tiles and their sender lists, edges
// regenerated per tile from the neighbour search's cell list, the domain halo (set_halo, halo_exchange) and the
// per-tile edge geometry and harmonics (see cuda_engine_impl.cuh).

#include "cuda_engine_impl.cuh"
#include "turbomace/cuda_preload.hpp"
#include "cuda_kernels_common.cuh"
#include "cuda_row_edges.cuh"

#include <future>

namespace turbomace {
namespace TM_NS {
namespace {

// Arrays whose values are global edge ids (sender transpose, per-system edge lists, kept tile lists, receiver chunks)
// are int32: a graph beyond 2^31 edges must run fully tiled with lazy lists, whose ids are tile-local
// (Ne == INT32_MAX is refused too, since the callers' cub scans take int(Ne + 1) items)
void require_int32_edges(int64_t Ne, const char* what) {
  if (Ne >= int64_t(std::numeric_limits<int32_t>::max()))
    throw std::invalid_argument("the graph has " + std::to_string(Ne) + " edges, more than " + what +
                                " can index with int32 edge ids; such graphs run fully tiled with lazily built "
                                "tile lists (the default from 2^20 atoms)");
}

// ============================================================================ kernels

// ---------------------------------------------------------------- per-tile geometry
// vec and r of edges [e0, e0 + n) into tile buffers (row e - e0): the arithmetic and error flags of k_geom
__global__ void k_geom_tile(int64_t e0, int64_t n, const double* __restrict__ pos, const double* __restrict__ shifts,
                            const int32_t* __restrict__ ishifts, const double* __restrict__ cells,
                            const int32_t* __restrict__ gsys, const uint8_t* __restrict__ isp,
                            const int8_t* __restrict__ is8, const int32_t* __restrict__ is32, int64_t n0,
                            int64_t nt, const int64_t* __restrict__ row_ptr,
                            const int64_t* __restrict__ node_perm, const int32_t* __restrict__ edge_perm,
                            const int32_t* __restrict__ snd, const int32_t* __restrict__ rcv, double* vec, double* r,
                            int* error) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t e = e0 + i;
  const int64_t ue = edge_perm ? edge_perm[e] : e;
  const int32_t rint = rcv ? rcv[e] : int32_t(n0 + csr_row(row_ptr + n0, nt, e));
  const int64_t s = node_perm[snd[e]], t = node_perm[rint];
  double v[3];
  int invalid = 0;
  for (int k = 0; k < 3; ++k) {
    const double sh = (isp || is8 || is32) ? own_shift(isp, is8, is32, cells, gsys, rint, e, k)
                                    : edge_shift(shifts, ishifts, cells, gsys, rint, ue, k);
    v[k] = pos[3 * t + k] - pos[3 * s + k] + sh;
    if (!isfinite(v[k]) || !isfinite(sh)) invalid |= 1;
  }
  double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (!isfinite(r2)) invalid |= 1;
  if (v[0] == 0 && v[1] == 0 && v[2] == 0) invalid |= 2;
  else if (r2 == 0) invalid |= 4;
  if (invalid) {
    atomicOr(error, invalid);
    v[0] = 1; v[1] = v[2] = 0; r2 = 1;
  }
  for (int k = 0; k < 3; ++k) vec[3 * i + k] = v[k];
  r[i] = sqrt(r2);
}

// ---------------------------------------------------------------- graph build on the device
__global__ void k_graph_check(int64_t N, int64_t E, int64_t S, int n_el, const int32_t* __restrict__ species,
                              const int32_t* __restrict__ system, const int32_t* __restrict__ snd,
                              const int32_t* __restrict__ rcv, int* err, const int32_t* __restrict__ sh = nullptr) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N && (species[i] < 0 || species[i] >= n_el || system[i] < 0 || system[i] >= S)) atomicOr(err, 1);
  if (i < E) {
    const int32_t s = snd[i], r = rcv[i];
    if (s < 0 || s >= N || r < 0 || r >= N) atomicOr(err, 2);
    else if (system[s] != system[r]) atomicOr(err, 4);
    if (sh) {  // prepare_graph: the width of the image indices, read with the check's flags
      int w = 0;
      for (int k = 0; k < 3; ++k) {
        const int32_t v = sh[3 * i + k];
        if (v < -127 || v > 127) w |= 16;
        else if (v < -1 || v > 1) w |= 8;
      }
      if (w) atomicOr(err, w);
    }
  }
}
__global__ void k_iota32(int64_t n, int32_t* o, int64_t* bounds = nullptr) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = int32_t(i);
  if (bounds && i == 0) {
    bounds[0] = 0;
    bounds[1] = n;
  }
}
__global__ void k_count(int64_t n, const int32_t* __restrict__ key, int64_t K, int32_t* cnt) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  // With deferred validation the host may still reject a species or system index.
  if (i < n && key[i] >= 0 && key[i] < K) atomicAdd(&cnt[key[i]], 1);
}
// CSR offsets of SORTED keys: ptr[k] = first index i with key[i] >= k, k in [0, K]. One thread per index i in [0, n]
// writes the offsets of the keys between its predecessor's and its own: the values of the exclusive sum of the counts,
// without the atomic counting that serialises on the equal keys of a sorted array (k_count)
__global__ void k_sorted_offsets(int64_t n, int64_t K, const int32_t* __restrict__ key, int64_t* __restrict__ ptr) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i > n) return;
  // (clamped to [-1, K]: the same offsets for keys in [0, K), and no write out of range when a graph with invalid
  // indices is built before its check is read)
  const int64_t prev = i == 0 ? -1 : max(int64_t(-1), min(int64_t(key[i - 1]), K));
  const int64_t cur = i == n ? K : max(int64_t(-1), min(int64_t(key[i]), K));
  for (int64_t k = prev + 1; k <= cur; ++k) ptr[k] = i;
}
__global__ void k_widen(int64_t n, const int32_t* __restrict__ a, int64_t* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = a[i];
}
__global__ void k_scatter_inv(int64_t n, const int32_t* __restrict__ perm, int32_t* inv) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) inv[perm[i]] = int32_t(i);
}
__global__ void k_gather32(int64_t n, const int32_t* __restrict__ idx, const int32_t* __restrict__ src, int32_t* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = src[idx[i]];
}
// o[k] = inv[x[perm[k]]] (perm == nullptr: o[k] = inv[x[k]]); an index x outside [0, nx) reads inv[0] (a graph with
// invalid indices is built before its check is read and then discarded)
__global__ void k_remap32(int64_t n, const int32_t* __restrict__ perm, const int32_t* __restrict__ x,
                          const int32_t* __restrict__ inv, int32_t* o, int64_t nx) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const int32_t v = x[perm ? perm[i] : i];
    o[i] = inv[v >= 0 && v < nx ? v : 0];
  }
}
// tile sender lists: a run starts at every change of sender and at every tile start
// receiver block of each edge of a sender-grouped edge list (seg: the blocks' first edges, T + 1 entries)
__global__ void k_block_of(int64_t n, const int32_t* __restrict__ edges, const int64_t* __restrict__ seg, int64_t T,
                           uint16_t* blk, int64_t base = 0) {  // base: added to the ids
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t e = base + edges[i];
  int64_t lo = 0, hi = T;  // last t with seg[t] <= e
  while (hi - lo > 1) {
    const int64_t mid = (lo + hi) >> 1;
    if (seg[mid] <= e) lo = mid; else hi = mid;
  }
  blk[i] = uint16_t(lo);
}
__global__ void k_sender_of(int64_t n, const int32_t* __restrict__ edges, const int32_t* __restrict__ snd,
                            int32_t* key, int64_t base = 0) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) key[i] = snd[base + edges[i]];
}
__global__ void k_run_flags(int64_t n, const int32_t* __restrict__ key, int32_t* flag) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) flag[i] = i == 0 || key[i] != key[i - 1];
  if (i == n) flag[i] = 0;
}
__global__ void k_mark(int64_t T, const int64_t* __restrict__ seg, int64_t n, int32_t* flag) {
  const int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t < T && seg[t] < n) flag[seg[t]] = 1;
}
__global__ void k_runs(int64_t n, const int32_t* __restrict__ flag, const int64_t* __restrict__ idx,
                       const int32_t* __restrict__ key, int32_t* snodes, int64_t* sptr) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && flag[i]) {
    snodes[idx[i]] = key[i];
    sptr[idx[i]] = i;
  }
}
__global__ void k_gather64(int64_t n, const int64_t* __restrict__ idx, const int64_t* __restrict__ src, int64_t* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = src[idx[i]];
}

// harmonics of edges [e0, e0 + n) into Y[(e - e0) * nY], for one receiver tile; yzx: of (y, z, x), as k_geom
// (PolarMACE). ST: a warp stores its rows together (sph_store_warp; degree LF and nY of that degree)
template <int LF, bool ST = false>
__global__ void k_sph_edges(int64_t e0, int64_t n, const double* __restrict__ vec, const double* __restrict__ r,
                            fp* Y, int L, int nY, int yzx) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (ST) {
    double u[3] = {0, 0, 1};
    if (i < n) edge_unit(vec, r, e0 + i, u);
    const double v[3] = {yzx ? u[1] : u[0], yzx ? u[2] : u[1], yzx ? u[0] : u[2]};
    sph_store_warp<LF>(i < n, v, Y, i);
    return;
  }
  if (i >= n) return;
  const int64_t e = e0 + i;
  double u[3];
  edge_unit(vec, r, e, u);
  if (yzx) {
    const double uyzx[3] = {u[1], u[2], u[0]};
    sph_store<LF>(L, nY, uyzx, Y + i * nY);
  } else {
    sph_store<LF>(L, nY, u, Y + i * nY);
  }
}

}  // namespace
void preload_graph() {
  cudaFuncAttributes attr;
  (void)cudaFuncGetAttributes(&attr, k_graph_check);
}

}  // namespace TM_NS
using namespace TM_NS;

static __global__ void k_narrow32(int64_t n, const int64_t* __restrict__ src, int32_t* dst);
static __global__ void k_inv_perm(int64_t N, const int64_t* __restrict__ perm, int32_t* inv);
static __global__ void k_map_local(int64_t n, const int32_t* __restrict__ inv, int32_t* idx);
static __global__ void k_mark_ghost(int64_t n, const int32_t* __restrict__ idx, uint8_t* flag);
template <class Impl> void CudaEngineT<Impl>::set_halo(const std::vector<int64_t>& send_off, uintptr_t send_idx, const std::vector<int64_t>& recv_off,
                         uintptr_t recv_idx, uintptr_t sendbuf, uintptr_t recvbuf, int64_t capacity,
                         std::function<void(int, int64_t)> callback) {
  auto& E = *impl;
  E.require_usable();
  CK(cudaSetDevice(E.device));
  if (send_off.empty() || recv_off.size() != send_off.size())
    throw std::invalid_argument("set_halo: send_off and recv_off need one prefix offset per peer plus one");
  const int64_t N = E.g.N, ns = send_off.back(), nr = recv_off.back();
  if (!N) throw std::invalid_argument("set_halo needs the prepared graph of this rank (prepare_graph)");
  // A failure from here on may have replaced some index buffers (growth frees the old one first) while the earlier
  // halo's offsets stay: the engine then has no halo and refuses calls until set_halo succeeds or clear_halo,
  // rather than run with a mixed halo or none.
  try {
  auto local = [&](DBuf<int32_t>& dst, uintptr_t src, int64_t n) {  // input order -> internal order
    dst.ensure_exact(size_t(std::max<int64_t>(n, 1)));
    if (!n) return;
    CK(cudaMemcpyAsync(dst.p, reinterpret_cast<const void*>(src), size_t(n) * 4, cudaMemcpyDeviceToDevice, E.stream));
    E.cl_inv.ensure_exact(size_t(N));
    k_inv_perm<<<nblocks(N, 256), 256, 0, E.stream>>>(N, E.g.node_perm.p, E.cl_inv.p);
    k_map_local<<<nblocks(n, 256), 256, 0, E.stream>>>(n, E.cl_inv.p, dst.p);
  };
  local(E.halo.send_idx, send_idx, ns);
  local(E.halo.recv_idx, recv_idx, nr);
  E.halo.ghost.ensure_exact(size_t(N));
  CK(cudaMemsetAsync(E.halo.ghost.p, 0, size_t(N), E.stream));
  if (nr) k_mark_ghost<<<nblocks(nr, 256), 256, 0, E.stream>>>(nr, E.halo.recv_idx.p, E.halo.ghost.p);
  CK(cudaStreamSynchronize(E.stream));
  E.halo.send_off = send_off;
  E.halo.recv_off = recv_off;
  E.halo.sendbuf = reinterpret_cast<fp*>(sendbuf);
  E.halo.recvbuf = reinterpret_cast<fp*>(recvbuf);
  E.halo.cap = capacity;
  E.halo.cb = std::move(callback);
  E.halo.on = true;
  } catch (...) {
    auto allreduce = std::move(E.halo.allreduce);  // (set_halo_allreduce's settings are not set_halo's to drop)
    const bool lr_first = E.halo.lr_first;
    E.halo = CudaEngineImpl::Halo{};
    E.halo.allreduce = std::move(allreduce);
    E.halo.lr_first = lr_first;
    E.cells_version = -1;  // cl_inv (the cell list's inverse order, scratch here) may be gone
    E.drop_graph();
    try {
      throw;
    } catch (const cuda_detail::ContextLost&) {
      E.fault = CudaEngineImpl::kFaultContext;
      throw;
    } catch (...) {
      if (E.fault == CudaEngineImpl::kFaultNone) E.fault = CudaEngineImpl::kFaultHalo;
      throw;
    }
  }
  if (E.fault == CudaEngineImpl::kFaultHalo) E.fault = CudaEngineImpl::kFaultNone;
  E.plan_key[0] = -1;  // (the plan of a domain's tiles differs)
  E.drop_graph();  // a captured CUDA graph cannot call back into the host
}
template <class Impl> int64_t CudaEngineT<Impl>::halo_width() const {  // floats per row of the widest exchanged layer input
  auto& E = *impl;
  return detail::halo_width(
      E.ops.size(), [&](size_t i) { return E.halo_values(int(i), true); },
      [&](int v) { return E.values[size_t(v)].width(); });
}
template <class Impl> void CudaEngineT<Impl>::clear_halo() {
  impl->halo = CudaEngineImpl::Halo{};
  impl->plan_key[0] = -1;
  if (impl->fault == CudaEngineImpl::kFaultHalo) impl->fault = CudaEngineImpl::kFaultNone;
  impl->drop_graph();
}
template <class Impl> void CudaEngineT<Impl>::set_halo_allreduce(std::function<void(uintptr_t, int64_t)> callback, bool first) {
  impl->halo.allreduce = std::move(callback);
  impl->halo.lr_first = first;
}
template <class Impl> void CudaEngineT<Impl>::set_cell_list(int64_t N, int64_t S, uintptr_t positions, uintptr_t system, uintptr_t tab, uintptr_t bin_id,
                              uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t bin_start, int64_t n_bin_start,
                              double cutoff, bool self_interaction, uintptr_t stream) {
  auto& E = *impl;
  E.require_usable();
  CK(cudaSetDevice(E.device));
  if (N != E.g.N || !E.g.internal_shifts)
    throw std::invalid_argument("set_cell_list needs the graph prepared from this cell list's search (prepare_graph)");
  cudaStream_t st = stream ? reinterpret_cast<cudaStream_t>(stream) : E.stream;
  auto copy = [&](auto& dst, uintptr_t src, size_t n) {
    dst.ensure_exact(std::max<size_t>(n, 1));
    if (n) CK(cudaMemcpyAsync(dst.p, reinterpret_cast<const void*>(src), n * sizeof(*dst.p), cudaMemcpyDeviceToDevice, st));
  };
  // The search's int64 indices (atoms, systems, bins and bin starts, all below 2^31) are kept as int32, and the
  // unwrapped positions are not kept (the search and the regeneration use the wrapped ones): 36 fewer bytes per
  // atom than copies of the search's arrays (W1)
  if (N >= INT32_MAX || S >= INT32_MAX || n_bin_start >= INT32_MAX)
    throw std::invalid_argument("set_cell_list: more than 2^31 atoms, systems or bins");
  (void)positions;
  // the copies below replace the cell list in place: until they have all finished it belongs to no graph, so a
  // failure part way leaves the graph without one (as before any set_cell_list) instead of a mixed one
  E.cells_version = -1;
  auto narrow = [&](DBuf<int32_t>& dst, uintptr_t src, int64_t n) {
    dst.ensure_exact(size_t(std::max<int64_t>(n, 1)));
    if (n) k_narrow32<<<nblocks(n, 256), 256, 0, st>>>(n, reinterpret_cast<const int64_t*>(src), dst.p);
  };
  narrow(E.cl_sys, system, N);
  copy(E.cl_tab, tab, size_t(S) * sizeof(NlSys));
  narrow(E.cl_bin, bin_id, N);
  copy(E.cl_wrap, wrap, size_t(3 * N));
  copy(E.cl_xw, xw, size_t(3 * N));
  narrow(E.cl_order, order, N);
  narrow(E.cl_bstart, bin_start, n_bin_start);
  E.cl_inv.ensure_exact(size_t(std::max<int64_t>(N, 1)));
  if (N) k_inv_perm<<<nblocks(N, 256), 256, 0, st>>>(N, E.g.node_perm.p, E.cl_inv.p);
  CK(cudaStreamSynchronize(st));
  E.cl_cut = cutoff;
  E.cl_self = self_interaction;
  E.cells_version = E.version;
}

namespace {
int key_bits(int64_t max_key) {  // radix bits that cover keys in [0, max_key]
  int b = 1;
  while (b < 32 && (int64_t(1) << b) <= max_key) ++b;
  return b;
}
// Persistent graph storage avoids synchronising allocations on every rebuild.
// Larger builds use it only if the engine admitted this graph after checking
// free memory. The transpose and per-system lists share the same decision.
struct GS {
  DGraph* g = nullptr;  // null: per-call allocations in the caller's locals
  template <class T>
  T* get(int slot, DBuf<T>& local, size_t n) {
    n = std::max<size_t>(n, 1);
    if (!g) {
      local.ensure(n);
      return local.p;
    }
    if (void* p = g->lent(slot, n * sizeof(T))) return static_cast<T*>(p);
    g->scr[slot].ensure(n * sizeof(T));
    return reinterpret_cast<T*>(g->scr[slot].p);
  }
};
GS graph_scratch(DGraph& g, int64_t N, int64_t Ne, cudaStream_t st) {
  static const bool on = env_on_prefix("TM_GRAPH_SCRATCH");
  if (!on || (!g.wide_scratch && !g.loan.whole && (N > g.scratch_limit || Ne > g.scratch_limit))) return GS{};
  if (g.scr_ev) CK(cudaStreamWaitEvent(st, g.scr_ev, 0));  // its last user may have run on another stream
  return GS{&g};
}
// after the last use of the kept scratch in a stream-ordered (unsynchronised) step
void scratch_done(DGraph& g, cudaStream_t st) {
  if (!g.scr_ev) CK(cudaEventCreateWithFlags(&g.scr_ev, cudaEventDisableTiming));
  CK(cudaEventRecord(g.scr_ev, st));
}
// With one system the stable sort by system preserves internal order.
bool single_system_list(CudaEngineImpl& E, GS gs, int64_t S, int64_t n, DBuf<int32_t>& ids, DBuf<int64_t>& ptr) {
  if (S != 1 || !gs.g || !(E.sm80 || E.sm100)) return false;
  ids.ensure(size_t(n));
  ptr.ensure(2);
  k_iota32<<<nblocks(std::max<int64_t>(n, 1), 256), 256, 0, E.stream>>>(n, ids.p, ptr.p);
  return true;
}
// stable sort of (key, value) pairs by key; keys in [0, max_key]
void sort_pairs(cudaStream_t st, int64_t n, int64_t max_key, const int32_t* kin, int32_t* kout, const int32_t* vin,
                int32_t* vout, GS gs = {}) {
  if (n == 0) return;
  size_t tb = 0;
  CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, kin, kout, vin, vout, int(n), 0, key_bits(max_key), st));
  DBuf<char> tmp;
  char* t = gs.get(7, tmp, tb);
  CK(cub::DeviceRadixSort::SortPairs(t, tb, kin, kout, vin, vout, int(n), 0, key_bits(max_key), st));
}
// ptr[0..K] = exclusive prefix sum of how often each key in [0, K) occurs (CSR offsets of sorted keys)
void key_offsets(cudaStream_t st, int64_t n, const int32_t* key, int64_t K, DBuf<int64_t>& ptr, GS gs = {}) {
  DBuf<int32_t> cnt_l;
  int32_t* cnt = gs.get(8, cnt_l, size_t(K + 1));
  CK(cudaMemsetAsync(cnt, 0, size_t(K + 1) * sizeof(int32_t), st));
  if (n) k_count<<<nblocks(n, 256), 256, 0, st>>>(n, key, K, cnt);
  ptr.ensure(size_t(K + 1));
  size_t tb = 0;
  CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, cnt, ptr.p, int(K + 1), st));
  DBuf<char> tmp;
  char* t = gs.get(9, tmp, tb);
  CK(cub::DeviceScan::ExclusiveSum(t, tb, cnt, ptr.p, int(K + 1), st));
}
// the same for keys already sorted (a sort's output): one kernel instead of memset, counting and scan.
// TM_SORTED_OFFSETS=0 counts with key_offsets instead (A/B, same values)
void key_offsets_sorted(cudaStream_t st, int64_t n, const int32_t* sorted_key, int64_t K, DBuf<int64_t>& ptr, GS gs = {}) {
  static const bool on = env_on_prefix("TM_SORTED_OFFSETS");
  if (!on) return key_offsets(st, n, sorted_key, K, ptr, gs);
  ptr.ensure(size_t(K + 1));
  k_sorted_offsets<<<nblocks(n + 1, 256), 256, 0, st>>>(n, K, sorted_key, ptr.p);
}
}  // namespace

// The internal graph on the device: the same orders as build_graph_host's stable counting sorts (nodes
// by species, edges by internal receiver, the sender transpose, per-system node and edge lists), so results
// are bit-identical. Returns false when an index or system is invalid; the caller then uses the host path,
// which reports the exact error.
// Rows the receiver tiles cover. A domain's ghost rows (set_owned_rows) sort after the owned ones and receive
// no edges; when the halo exchange fills their layer inputs and every conv starts a tiled segment, nothing reads
// their tiled-layer outputs, so the tiles stop at the owned rows.
int64_t CudaEngineImpl::tile_cover() const {
  const int64_t NA = g.n_active;
  if (cover_full || !halo.on || g.owned_built < 0 || NA <= 0 || NA >= g.N) return g.N;
  if (row_ptr_h.size() != size_t(g.N + 1) || row_ptr_h[size_t(NA)] != g.E) return g.N;
  return NA;
}
// A domain's layers run as one tile of the owned rows (skip_ghosts in compute). The ghosts receive no edges, so
// that tile sees the whole edge list, and only the senders reach past its rows. Not in tiles that regenerate
// their edges, offload a layer input or overlap the exchange: their buffers hold part of the graph.
bool CudaEngineImpl::owned_view() const {
  static const bool on = env_on("TM_HALO_WHOLE");
  return on && halo.on && active_tile_rows > 0 && active_tile_rows == tile_cover() &&
         g.S == 1 && hx == 0 && h_list.empty() && !h_offload && !hk_plan && !regen_want && !lazy_lists &&
         !checkpoint && !lr && !alch && !repeated_weights && !sender_chunk;
}

// Whether tiles of so many rows are a domain's one tile, or what the halo overlap makes of it (tiles of its interior rows)
bool CudaEngineImpl::domain_tile(int64_t rows) const {
  return halo.on && (rows >= tile_cover() || (hx > 0 && g.split3 && rows == g.n_interior));
}

bool CudaEngineImpl::tiles_atomic(int64_t rows) {
  // (read on every call: the tests change it. Explicit dE/dH rows or sender kernels keep theirs, as does a domain's
  // one tile, which runs as an untiled graph)
  if (rows <= 0 || env_int("TM_TILE_ATOMIC", 1) == 0 || gh_mode >= 0 || h_offload || checkpoint || alch ||
      repeated_weights || domain_tile(rows))
    return false;
  return conv_tiles_atomic(*this, rows) &&
         std::none_of(ops.begin(), ops.end(), [](const auto& op) { return op->tag == "edge_mlp"; });
}

// node sort keys: species, ghosts (rows from owned on, input order) after the owned rows
static __global__ void k_split_key(int64_t n, int64_t owned, int n_el, const int32_t* __restrict__ sp, int32_t* key) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) key[i] = sp[i] + (i >= owned ? n_el : 0);
}
// TM_HALO_OVERLAP: an owned receiver with a ghost sender is a boundary row (input order)
static __global__ void k_mark_boundary(int64_t ne, int64_t owned, const int32_t* __restrict__ snd,
                                       const int32_t* __restrict__ rcv, uint8_t* flag) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= ne) return;
  const int32_t r = rcv[e];  // (the index check runs after the build: no write for an invalid index)
  if (snd[e] >= owned && r >= 0 && r < owned) flag[r] = 1;
}
// key = species + n_el * class, class 0 interior owned, 1 boundary owned, 2 ghost
static __global__ void k_split_key3(int64_t n, int64_t owned, int n_el, const int32_t* __restrict__ sp,
                                    const uint8_t* __restrict__ boundary, int32_t* key) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) key[i] = sp[i] + n_el * (i >= owned ? 2 : boundary[i] ? 1 : 0);
}
static __global__ void k_mod32(int64_t n, int m, int32_t* p) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) p[i] %= m;
}

// ---- spatial node order (TM_MORTON). Nodes are sorted by species, and within a species they kept the input
// order, so atoms given in a random order (after diffusion, from a packing tool) read their neighbours' rows from all
// over memory: +5% per call at 102k atoms and +12.6% at 1M (fp64). Before the species sort, the nodes are ordered by
// (system, Morton key of the position in the batch's bounding box, 10 bits per axis); the stable species sort keeps
// that order within each species. Input that is already local (a supercell built cell by cell) costs the same.
// bounding box: per block min/max of the three axes (non-finite positions ignored), then one block over the blocks
static __global__ void k_bbox(int64_t n, const double* __restrict__ pos, double* part) {
  __shared__ double s[6][256];
  double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x)
    for (int a = 0; a < 3; ++a) {
      const double x = pos[3 * i + a];
      if (isfinite(x)) {
        lo[a] = fmin(lo[a], x);
        hi[a] = fmax(hi[a], x);
      }
    }
  for (int a = 0; a < 3; ++a) {
    s[a][threadIdx.x] = lo[a];
    s[3 + a][threadIdx.x] = hi[a];
  }
  __syncthreads();
  for (int h = blockDim.x / 2; h > 0; h >>= 1) {
    if (int(threadIdx.x) < h)
      for (int a = 0; a < 3; ++a) {
        s[a][threadIdx.x] = fmin(s[a][threadIdx.x], s[a][threadIdx.x + h]);
        s[3 + a][threadIdx.x] = fmax(s[3 + a][threadIdx.x], s[3 + a][threadIdx.x + h]);
      }
    __syncthreads();
  }
  if (threadIdx.x < 6) part[blockIdx.x * 6 + threadIdx.x] = s[threadIdx.x][0];
}
static __global__ void k_bbox_final(int nb, double* part) {  // one block of 256: part[0..6) = the box
  __shared__ double s[6][256];
  for (int a = 0; a < 6; ++a) {
    double v = a < 3 ? INFINITY : -INFINITY;
    for (int b = int(threadIdx.x); b < nb; b += blockDim.x) v = a < 3 ? fmin(v, part[6 * b + a]) : fmax(v, part[6 * b + a]);
    s[a][threadIdx.x] = v;
  }
  __syncthreads();
  for (int h = blockDim.x / 2; h > 0; h >>= 1) {
    if (int(threadIdx.x) < h)
      for (int a = 0; a < 6; ++a)
        s[a][threadIdx.x] = a < 3 ? fmin(s[a][threadIdx.x], s[a][threadIdx.x + h]) : fmax(s[a][threadIdx.x], s[a][threadIdx.x + h]);
    __syncthreads();
  }
  if (threadIdx.x < 6) part[threadIdx.x] = s[threadIdx.x][0];
}
__device__ __forceinline__ uint64_t morton_spread10(uint64_t x) {  // 10 bits to every third bit
  x &= 0x3ff;
  x = (x | (x << 16)) & 0x030000FF;
  x = (x | (x << 8)) & 0x0300F00F;
  x = (x | (x << 4)) & 0x030C30C3;
  return (x | (x << 2)) & 0x09249249;
}
static __global__ void k_morton_key(int64_t n, const double* __restrict__ pos, const double* __restrict__ box,
                                    const int32_t* __restrict__ system, uint64_t* key) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint64_t m = 0;
  for (int a = 0; a < 3; ++a) {
    const double ext = box[3 + a] - box[a], x = pos[3 * i + a];
    double q = ext > 0 && isfinite(x) ? (x - box[a]) / ext * 1024.0 : 0.0;
    q = fmin(fmax(q, 0.0), 1023.0);
    m |= morton_spread10(uint64_t(q)) << a;
  }
  key[i] = (uint64_t(uint32_t(system[i])) << 30) | m;
}
// TM_MORTON=0 off, 1 from any size; default from TM_MORTON_MIN atoms (default 16384)
static bool morton_wanted(const CudaEngineImpl& E, int64_t N) {
  static const int mode = [] {
    const char* v = std::getenv("TM_MORTON");
    return v ? std::atoi(v) : -1;
  }();
  static const int64_t min_n = [] {
    const char* v = std::getenv("TM_MORTON_MIN");
    return v ? std::atoll(v) : int64_t(16384);
  }();
  if (!E.order_pos || mode == 0 || (E.split_rows(N) && !E.core) || E.halo.on) return false;
  return mode == 1 || N >= min_n;
}
// The nodes in spatial order (perm0, from iota) and their species (sp0), the input of the stable species sort; both
// in `local` (or the kept build scratch), which must outlive their use.
static void morton_order(CudaEngineImpl& E, GS gs, DBuf<char>& local, int64_t N, int64_t S, const int32_t* species,
                         const int32_t* system, const int32_t* iota, int32_t*& perm0, int32_t*& sp0) {
  cudaStream_t st = E.stream;
  const int nb = int(std::min<int64_t>(nblocks(N, 256), 1024));
  const int bits = 30 + key_bits(std::max<int64_t>(S - 1, 1));
  size_t tb = 0;
  CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, (const uint64_t*)nullptr, (uint64_t*)nullptr, iota, (int32_t*)nullptr,
                                     int(N), 0, bits, st));
  auto al = [](size_t b) { return (b + 255) / 256 * 256; };
  const size_t o_k0 = al(6 * nb * sizeof(double)), o_k1 = o_k0 + al(N * 8), o_p = o_k1 + al(N * 8),
               o_s = o_p + al(N * 4), o_t = o_s + al(N * 4), total = o_t + al(tb);
  char* base = gs.get(6, local, total);
  double* part = reinterpret_cast<double*>(base);
  uint64_t* k0 = reinterpret_cast<uint64_t*>(base + o_k0);
  uint64_t* k1 = reinterpret_cast<uint64_t*>(base + o_k1);
  perm0 = reinterpret_cast<int32_t*>(base + o_p);
  sp0 = reinterpret_cast<int32_t*>(base + o_s);
  k_bbox<<<nb, 256, 0, st>>>(N, E.order_pos, part);
  k_bbox_final<<<1, 256, 0, st>>>(nb, part);
  k_morton_key<<<nblocks(N, 256), 256, 0, st>>>(N, E.order_pos, part, system, k0);
  CK(cub::DeviceRadixSort::SortPairs(base + o_t, tb, k0, k1, iota, perm0, int(N), 0, bits, st));
  k_gather32<<<nblocks(N, 256), 256, 0, st>>>(N, perm0, species, sp0);
}

bool build_graph_device(CudaEngineImpl& E, int64_t N, int64_t Ne, int64_t S, const int32_t* species,
                        const int32_t* system, const int32_t* sender, const int32_t* receiver,
                        const int32_t* shifts) {
  const int64_t max_index = std::numeric_limits<int32_t>::max();
  if (N <= 0 || Ne < 0 || S <= 0 || N > max_index || Ne > max_index || S > max_index) return false;
  cudaStream_t st = E.stream;
  DGraph& g = E.g;
  GS gs = graph_scratch(g, N, Ne, st);
  // The check's flags are read with the host copies at the end of the build (one synchronisation instead of two);
  // the build kernels are safe on invalid indices (clamped reads and offsets), and a graph whose check fails is
  // discarded there, so the caller's host path reports the exact error. TM_GRAPH_CHECK=0 reads the flags first
  // (A/B). Graphs that keep their scratch only: larger ones free it per build.
  static const bool fold_check = env_on_prefix("TM_GRAPH_CHECK");
  const bool fold = fold_check && gs.g;
  int* err = nullptr;
  DBuf<int> err_l;
  {
    err = gs.get(0, err_l, 1);
    CK(cudaMemsetAsync(err, 0, sizeof(int), st));
    k_graph_check<<<nblocks(std::max(N, Ne), 256), 256, 0, st>>>(N, Ne, S, E.n_elements, species, system, sender,
                                                                 receiver, err, shifts);
    if (!fold) {
      int h = 0;
      CK(cudaMemcpyAsync(&h, err, sizeof(int), cudaMemcpyDeviceToHost, st));
      CK(cudaStreamSynchronize(st));
      if (h & 7) return false;
      g.shift_width = shifts ? ((h & 16) ? 2 : (h & 8) ? 1 : 0) : -1;
    }
  }
  DBuf<int32_t> iota_l, perm_l, inv_l, k1_l;
  int32_t* iota = gs.get(1, iota_l, size_t(std::max(N, Ne)));
  k_iota32<<<nblocks(std::max(N, Ne), 256), 256, 0, st>>>(std::max(N, Ne), iota);
  // nodes: stable by species; owned rows set: by (ghost, species)
  int32_t* perm = gs.get(2, perm_l, size_t(N));
  int32_t* inv = gs.get(3, inv_l, size_t(N));
  g.species.ensure(size_t(N));
  const bool split = E.split_rows(N);
  const bool split3 = split && E.hx > 0;  // TM_HALO_OVERLAP: (interior, boundary, ghost) x species
  const int n_keys = split3 ? 3 * E.n_elements : split ? 2 * E.n_elements : E.n_elements;
  DBuf<int32_t> skey_l;
  int32_t* skey = nullptr;
  if (split3) {
    skey = gs.get(5, skey_l, size_t(N));
    DBuf<uint8_t> bnd;
    bnd.ensure(size_t(N));
    CK(cudaMemsetAsync(bnd.p, 0, size_t(N), st));
    if (Ne) k_mark_boundary<<<nblocks(Ne, 256), 256, 0, st>>>(Ne, E.owned_rows, sender, receiver, bnd.p);
    k_split_key3<<<nblocks(N, 256), 256, 0, st>>>(N, E.owned_rows, E.n_elements, species, bnd.p, skey);
    CK(cudaStreamSynchronize(st));  // (bnd is freed on leaving this block)
  } else if (split) {
    skey = gs.get(5, skey_l, size_t(N));
    k_split_key<<<nblocks(N, 256), 256, 0, st>>>(N, E.owned_rows, E.n_elements, species, skey);
  }
  DBuf<char> mort_l;  // (spatial order within each species)
  int32_t *perm0 = nullptr, *sp0 = nullptr;
  if (morton_wanted(E, N)) morton_order(E, gs, mort_l, N, S, split ? skey : species, system, iota, perm0, sp0);
  sort_pairs(st, N, n_keys - 1, sp0 ? sp0 : split ? skey : species, g.species.p, perm0 ? perm0 : iota, perm, gs);
  g.node_perm.ensure(size_t(N));
  k_widen<<<nblocks(N, 256), 256, 0, st>>>(N, perm, g.node_perm.p);
  k_scatter_inv<<<nblocks(N, 256), 256, 0, st>>>(N, perm, inv);
  g.system.ensure(size_t(N));
  k_gather32<<<nblocks(N, 256), 256, 0, st>>>(N, perm, system, g.system.p);
  DBuf<int64_t> elem_l;
  DBuf<int64_t>& elem = gs.g ? g.scr_elem : elem_l;
  key_offsets_sorted(st, N, g.species.p, n_keys, elem, gs);
  if (split) k_mod32<<<nblocks(N, 256), 256, 0, st>>>(N, E.n_elements, g.species.p);
  // per-system node lists (the sender transpose and per-system edge lists are added on first use)
  if (!single_system_list(E, gs, S, N, g.sys_nodes, g.sys_node_ptr)) {
    g.sys_nodes.ensure(size_t(N));
    sort_pairs(st, N, S - 1, g.system.p, perm, iota, g.sys_nodes.p, gs);
    key_offsets_sorted(st, N, perm, S, g.sys_node_ptr, gs);  // perm holds the sorted systems
  }
  // edges: stable by internal receiver. The sort ping-pongs between the key/value inputs and the outputs (CUB's
  // double-buffer mode: no extra 8 bytes per edge of temporaries), and its inputs are freed before the senders are
  // allocated, so the build peaks at 16 bytes per edge instead of 32 (W1 follow-up; the same stable sort).
  int32_t* k1 = gs.get(4, k1_l, size_t(std::max<int64_t>(Ne, 1)));
  g.receiver.ensure(size_t(std::max<int64_t>(Ne, 1)));
  if (!g.edge_perm.p && g.edge_perm_keep.p) g.edge_perm = std::move(g.edge_perm_keep);  // (no cudaMalloc)
  g.edge_perm.ensure(size_t(std::max<int64_t>(Ne, 1)));
  if (Ne) {
    k_remap32<<<nblocks(Ne, 256), 256, 0, st>>>(Ne, nullptr, receiver, inv, k1, N);
    cub::DoubleBuffer<int32_t> keys(k1, g.receiver.p), vals(iota, g.edge_perm.p);
    size_t tb = 0;
    CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, keys, vals, int(Ne), 0, key_bits(N - 1), st));
    {
      DBuf<char> tmp_l;
      char* tmp = gs.get(7, tmp_l, tb);
      CK(cub::DeviceRadixSort::SortPairs(tmp, tb, keys, vals, int(Ne), 0, key_bits(N - 1), st));
    }
    if (gs.g) {  // the sorted arrays ended in the scratch buffers: copy them into the graph's
      if (keys.Current() != g.receiver.p)
        CK(cudaMemcpyAsync(g.receiver.p, keys.Current(), size_t(Ne) * 4, cudaMemcpyDeviceToDevice, st));
      if (vals.Current() != g.edge_perm.p)
        CK(cudaMemcpyAsync(g.edge_perm.p, vals.Current(), size_t(Ne) * 4, cudaMemcpyDeviceToDevice, st));
    } else {
      if (keys.Current() != g.receiver.p) std::swap(k1_l, g.receiver);  // the sorted keys ended in the other buffer
      if (vals.Current() != g.edge_perm.p) std::swap(iota_l, g.edge_perm);
    }
  }
  k1_l = DBuf<int32_t>();  // (cudaFree waits for the sort)
  iota_l = DBuf<int32_t>();
  g.sender.ensure(size_t(Ne));
  if (Ne) k_remap32<<<nblocks(Ne, 256), 256, 0, st>>>(Ne, g.edge_perm.p, sender, inv, g.sender.p, N);
  key_offsets_sorted(st, Ne, g.receiver.p, N, g.row_ptr, gs);
  g.has_transpose = g.has_sys_edges = false;
  g.has_receiver = true;
  // host copies: element ranges and row_ptr
  g.elem_ptr_h.resize(size_t(n_keys + 1));
  E.row_ptr_h.resize(size_t(N + 1));
  CK(cudaMemcpyAsync(g.elem_ptr_h.data(), elem.p, g.elem_ptr_h.size() * 8, cudaMemcpyDeviceToHost, st));
  CK(cudaMemcpyAsync(E.row_ptr_h.data(), g.row_ptr.p, E.row_ptr_h.size() * 8, cudaMemcpyDeviceToHost, st));
  int h = 0;
  if (fold) CK(cudaMemcpyAsync(&h, err, sizeof(int), cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));  // the scratch buffers above are freed on return
  if (fold) {
    if (h & 7) {  // invalid indices: nothing built here is used (the host path rebuilds every array and reports)
      g.elem_ptr_h.clear();
      E.row_ptr_h.clear();
      // the previous graph's arrays were overwritten: no call may take them for that graph's version any more
      E.version = std::numeric_limits<int64_t>::min();
      g.N = -1;
      return false;
    }
    g.shift_width = shifts ? ((h & 16) ? 2 : (h & 8) ? 1 : 0) : -1;
  }
  g.n_active = split3 ? g.elem_ptr_h[size_t(2 * E.n_elements)] : split ? g.elem_ptr_h[size_t(E.n_elements)] : N;
  g.n_interior = split3 ? g.elem_ptr_h[size_t(E.n_elements)] : -1;
  g.split3 = split3;
  g.owned_built = split ? E.owned_rows : -1;
  return true;
}

// The engine's own search of a small list (prepare_graph_search): the same graph, edge for edge, as the search followed
// by build_graph_device, without the caller's edge arrays, the edge sort and a second synchronisation. The nodes are
// sorted on the host, and only when the species or systems changed; each receiver's edges are then found from its own
// neighbourhood and written in their final place. They go into the buffers of the last graph before its size is known,
// and once more after growing them when they did not fit. Returns the number of edges, or -1 when the graph has to come
// from the ordinary search and build, which also report every error.
int64_t CudaEngineImpl::search_graph(int64_t N, int64_t S, uintptr_t pos, uintptr_t system64, uintptr_t tab,
                                     int64_t total_bins, double cutoff, const int32_t* sp, const int32_t* sy) {
  if (N <= 0 || N > Search::max_atoms || S <= 0 || total_bins <= 0 || halo.on || split_rows(N) || morton_wanted(*this, N))
    return -1;
  for (int64_t i = 0; i < N; ++i)
    if (sp[i] < 0 || sp[i] >= n_elements || sy[i] < 0 || sy[i] >= S) return -1;
  cudaStream_t st = stream;
  const uintptr_t ust = reinterpret_cast<uintptr_t>(st);
  const bool held = srch.epoch >= 0 && srch.epoch == graph_epoch && version >= 0 && g.N == N && g.S == S &&
                    int64_t(srch.species.size()) == N && std::equal(sp, sp + N, srch.species.begin()) &&
                    std::equal(sy, sy + N, srch.system.begin());
  // the arrays of the previous graph are overwritten from here on
  version = std::numeric_limits<int64_t>::min();
  srch.epoch = -1;
  const size_t step = (size_t(8 * N) + 255) / 256 * 256;
  srch.work.ensure(6 * step + size_t(12 * N));
  srch.bin_start.ensure(size_t(total_bins + 1));
  g.row_ptr.ensure(size_t(N + 5));  // (the status after the offsets: one copy to the host)
  auto at = [](const auto* p) { return reinterpret_cast<uintptr_t>(p); };
  const uintptr_t bin = at(srch.work.p), order = bin + step, counts = order + step, xw = counts + step,
                  wrap = xw + 3 * step, bstart = at(srch.bin_start.p), stat = at(g.row_ptr.p + N + 1);
  cuda_nl_prep_small(N, pos, system64, tab, total_bins, bin, wrap, xw, order, bstart, stat, ust);
  cuda_nl_pairs(false, N, pos, system64, tab, bin, wrap, xw, order, bstart, cutoff, false, counts, 0, 0, 0, stat,
                stat + 16, ust);
  if (!held) {  // the orders of build_graph_device: stable by species, and by system for the per-system lists
    ++srch.node_sorts;
    std::vector<int64_t> perm(static_cast<size_t>(N)), snp(size_t(S + 1), 0);
    std::vector<int32_t> inv(static_cast<size_t>(N)), spi(static_cast<size_t>(N)), syi(static_cast<size_t>(N)),
        nodes(static_cast<size_t>(N));
    std::vector<int64_t>& ep = srch.elem_ptr;
    ep.assign(size_t(n_elements + 1), 0);
    for (int64_t i = 0; i < N; ++i) {
      ++ep[size_t(sp[i] + 1)];
      ++snp[size_t(sy[i] + 1)];
    }
    for (int k = 0; k < n_elements; ++k) ep[size_t(k + 1)] += ep[size_t(k)];
    for (int64_t s = 0; s < S; ++s) snp[size_t(s + 1)] += snp[size_t(s)];
    std::vector<int64_t> next(ep.begin(), ep.end() - 1);
    for (int64_t i = 0; i < N; ++i) {
      const int64_t n = next[size_t(sp[i])]++;
      perm[size_t(n)] = i;
      inv[size_t(i)] = int32_t(n);
      spi[size_t(n)] = sp[i];
      syi[size_t(n)] = sy[i];
    }
    next.assign(snp.begin(), snp.end() - 1);
    for (int64_t n = 0; n < N; ++n) nodes[size_t(next[size_t(syi[size_t(n)])]++)] = int32_t(n);
    auto up = [&](auto& dst, const auto& src) {  // (a pageable source is staged before the call returns)
      dst.ensure(src.size());
      CK(cudaMemcpyAsync(dst.p, src.data(), src.size() * sizeof(src[0]), cudaMemcpyHostToDevice, st));
    };
    up(g.node_perm, perm);
    up(srch.inv, inv);
    up(g.species, spi);
    up(g.system, syi);
    up(g.sys_nodes, nodes);
    up(g.sys_node_ptr, snp);
    srch.species.assign(sp, sp + N);
    srch.system.assign(sy, sy + N);
  }
  cuda_nl_row_scan(N, counts, at(g.node_perm.p), at(g.row_ptr.p), stat, ust);
  if (srch.host_n < N + 5) {
    if (srch.host) CK(cudaFreeHost(std::exchange(srch.host, nullptr)));
    srch.host_n = 0;
    void* p = nullptr;
    CK(cudaMallocHost(&p, size_t(N + 5 + N / 4) * 8));
    srch.host = static_cast<int64_t*>(p);
    srch.host_n = N + 5 + N / 4;
  }
  bool wide = srch.wide;
  int64_t Ne = -1;
  for (int round = 0;; ++round) {
    if (wide) g.ishp = DBuf<uint8_t>();
    else g.ish8 = DBuf<int8_t>();
    g.ish32 = DBuf<int32_t>();
    if (Ne > 0) {
      g.sender.ensure(size_t(Ne));
      g.receiver.ensure(size_t(Ne));
      if (wide) g.ish8.ensure(size_t(3 * Ne));
      else g.ishp.ensure(size_t(Ne));
      if (round) CK(cudaMemsetAsync(g.row_ptr.p + N + 1, 0, 8, st));  // (the error bits of the last round)
    }
    const int64_t cap = int64_t(std::min({g.sender.n, g.receiver.n, wide ? g.ish8.n / 3 : g.ishp.n}));
    if (cap > 0)
      cuda_nl_rows(N, system64, tab, bin, wrap, xw, order, bstart, cutoff, at(g.node_perm.p), at(srch.inv.p),
                   at(g.row_ptr.p), cap, at(g.sender.p), at(g.receiver.p), at(g.ishp.p), at(g.ish8.p), stat, ust);
    CK(cudaMemcpyAsync(srch.host, g.row_ptr.p, size_t(N + 5) * 8, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    const int64_t flags = srch.host[N + 1] & 0xffffffff;
    Ne = srch.host[N];
    if ((flags & (1 | 2 | 4 | 8 | 16 | 32 | 128)) || Ne <= 0 || srch.host[N + 4] > kRowEdges || round > 2) {
      g.N = -1;
      return -1;
    }
    if (Ne > cap) continue;
    if (!wide && (flags & 64)) {
      wide = true;
      continue;
    }
    srch.wide = wide && (flags & 64);
    break;
  }
  row_ptr_h.assign(srch.host, srch.host + N + 1);
  g.list_cutoff = cutoff;
  g.elem_ptr_h = srch.elem_ptr;
  g.has_transpose = g.has_sys_edges = false;
  g.has_receiver = true;
  g.n_active = N;
  g.n_interior = -1;
  g.split3 = false;
  g.owned_built = -1;
  // (the edges are in internal order already: k_geom reads the image indices through edge_perm when it is set)
  if (g.edge_perm.p && !g.edge_perm_keep.p) g.edge_perm_keep = std::move(g.edge_perm);
  g.edge_perm = DBuf<int32_t>();
  srch.built = true;
  ++srch.calls;
  return Ne;
}

// Counts-only graph (prepare_graph_counts): the node part of build_graph_device, then row_ptr as the prefix sum of
// counts[node_perm] (the search's per-atom degree is the receiver degree of a symmetric list). No pair arrays and
// no edge sort: the edges are regenerated per tile from the cell list (tile_edges) or materialised (materialise_edges).
static __global__ void k_counts_gather(int64_t N, const int64_t* __restrict__ perm, const int64_t* __restrict__ counts,
                                       int64_t* o) {  // (int64: the scan below sums in its input type)
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N) o[i] = counts[perm[i]];
  else if (i == N) o[N] = 0;
}
// A domain's node keys without edge arrays: ghosts (rows from owned on) after the owned rows; with the halo
// overlap's three classes, an owned atom with a ghost neighbour (ghost_counts > 0; the pair test is symmetric, so it
// has a ghost sender) is a boundary row, as k_mark_boundary finds from the stored edges. Without ghost_counts every
// owned row counts as boundary (no interior rows: the overlap does not split).
static __global__ void k_split_key3_counts(int64_t n, int64_t owned, int n_el, const int32_t* __restrict__ sp,
                                           const int64_t* __restrict__ ghost, int32_t* key) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) key[i] = sp[i] + n_el * (i >= owned ? 2 : (!ghost || ghost[i] > 0) ? 1 : 0);
}
bool build_graph_counts_device(CudaEngineImpl& E, int64_t N, int64_t Ne, int64_t S, const int32_t* species,
                               const int32_t* system, const int64_t* counts, const int64_t* ghost_counts) {
  const int64_t max_index = std::numeric_limits<int32_t>::max();
  // (no int32 bound on Ne: row_ptr is int64 and the tiles regenerate their edges with tile-local ids;
  // N < INT32_MAX: the row_ptr scan below takes int(N + 1) items)
  if (N <= 0 || Ne < 0 || S <= 0 || N >= max_index || S > max_index) return false;
  cudaStream_t st = E.stream;
  DGraph& g = E.g;
  GS gs = graph_scratch(g, N, Ne, st);
  {
    DBuf<int> err_l;
    int* err = gs.get(0, err_l, 1);
    CK(cudaMemsetAsync(err, 0, sizeof(int), st));
    k_graph_check<<<nblocks(N, 256), 256, 0, st>>>(N, 0, S, E.n_elements, species, system, nullptr, nullptr, err);
    int h = 0;
    CK(cudaMemcpyAsync(&h, err, sizeof(int), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (h) return false;
  }
  DBuf<int32_t> iota_l, perm_l, inv_l;
  int32_t* iota = gs.get(1, iota_l, size_t(N));
  k_iota32<<<nblocks(N, 256), 256, 0, st>>>(N, iota);
  int32_t* perm = gs.get(2, perm_l, size_t(N));
  g.species.ensure(size_t(N));
  // nodes: stable by species; a domain's owned rows (set_owned_rows): by (ghost, species) or, with the halo
  // overlap, (interior, boundary, ghost) x species, the keys of build_graph_device
  const bool split = E.split_rows(N);
  const bool split3 = split && E.hx > 0;
  const int n_keys = split3 ? 3 * E.n_elements : split ? 2 * E.n_elements : E.n_elements;
  DBuf<int32_t> skey_l;
  int32_t* skey = nullptr;
  if (split3) {
    skey = gs.get(5, skey_l, size_t(N));
    k_split_key3_counts<<<nblocks(N, 256), 256, 0, st>>>(N, E.owned_rows, E.n_elements, species, ghost_counts, skey);
  } else if (split) {
    skey = gs.get(5, skey_l, size_t(N));
    k_split_key<<<nblocks(N, 256), 256, 0, st>>>(N, E.owned_rows, E.n_elements, species, skey);
  }
  DBuf<char> mort_l;  // (spatial order within each key; not with a domain's owned rows, morton_wanted)
  int32_t *perm0 = nullptr, *sp0 = nullptr;
  if (morton_wanted(E, N)) morton_order(E, gs, mort_l, N, S, split ? skey : species, system, iota, perm0, sp0);
  sort_pairs(st, N, n_keys - 1, sp0 ? sp0 : split ? skey : species, g.species.p, perm0 ? perm0 : iota, perm, gs);
  g.node_perm.ensure(size_t(N));
  k_widen<<<nblocks(N, 256), 256, 0, st>>>(N, perm, g.node_perm.p);
  g.system.ensure(size_t(N));
  k_gather32<<<nblocks(N, 256), 256, 0, st>>>(N, perm, system, g.system.p);
  DBuf<int64_t> elem_l;
  DBuf<int64_t>& elem = gs.g ? g.scr_elem : elem_l;
  key_offsets_sorted(st, N, g.species.p, n_keys, elem, gs);
  if (split) k_mod32<<<nblocks(N, 256), 256, 0, st>>>(N, E.n_elements, g.species.p);
  if (!single_system_list(E, gs, S, N, g.sys_nodes, g.sys_node_ptr)) {
    g.sys_nodes.ensure(size_t(N));
    sort_pairs(st, N, S - 1, g.system.p, perm, iota, g.sys_nodes.p, gs);
    key_offsets_sorted(st, N, perm, S, g.sys_node_ptr, gs);  // perm holds the sorted systems
  }
  // row_ptr: exclusive prefix sum of the degrees in internal order
  {
    DBuf<int64_t> cnt_l;
    int64_t* cnt = gs.get(4, cnt_l, size_t(N + 1));
    k_counts_gather<<<nblocks(N + 1, 256), 256, 0, st>>>(N, g.node_perm.p, counts, cnt);
    g.row_ptr.ensure(size_t(N + 1));
    size_t tb = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, cnt, g.row_ptr.p, int(N + 1), st));
    DBuf<char> tmp_l;
    char* tmp = gs.get(7, tmp_l, tb);
    CK(cub::DeviceScan::ExclusiveSum(tmp, tb, cnt, g.row_ptr.p, int(N + 1), st));
  }
  g.receiver = DBuf<int32_t>();
  if (E.regen_once_mode && g.sender.p && !g.sender_keep.p) g.sender_keep = std::move(g.sender);  // (TM_REGEN_ONCE: reused)
  if (E.regen_once_mode && g.ishp.p && !g.ishp_keep.p) g.ishp_keep = std::move(g.ishp);
  g.sender = DBuf<int32_t>();
  g.edge_perm = DBuf<int32_t>();
  g.send_edges32 = DBuf<int32_t>();
  g.send_ptr = DBuf<int64_t>();
  g.sys_edges = DBuf<int32_t>();
  g.sys_edge_ptr = DBuf<int64_t>();
  g.ishp = DBuf<uint8_t>();
  g.ish8 = DBuf<int8_t>();
  g.ish32 = DBuf<int32_t>();
  g.has_transpose = g.has_sys_edges = g.has_receiver = false;
  g.elem_ptr_h.resize(size_t(n_keys + 1));
  E.row_ptr_h.resize(size_t(N + 1));
  CK(cudaMemcpyAsync(g.elem_ptr_h.data(), elem.p, g.elem_ptr_h.size() * 8, cudaMemcpyDeviceToHost, st));
  CK(cudaMemcpyAsync(E.row_ptr_h.data(), g.row_ptr.p, E.row_ptr_h.size() * 8, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  if (E.row_ptr_h[size_t(N)] != Ne)
    throw std::invalid_argument("prepare_graph_counts: the degrees sum to " + std::to_string(E.row_ptr_h[size_t(N)]) +
                                " edges, not " + std::to_string(Ne));
  g.n_active = split3 ? g.elem_ptr_h[size_t(2 * E.n_elements)] : split ? g.elem_ptr_h[size_t(E.n_elements)] : N;
  g.n_interior = split3 ? g.elem_ptr_h[size_t(E.n_elements)] : -1;
  g.split3 = split3;
  g.owned_built = split ? E.owned_rows : -1;
  if (split && E.row_ptr_h[size_t(g.n_active)] != Ne)
    throw std::invalid_argument("prepare_graph_counts: a domain's ghost rows must have no edges (counts 0)");
  g.counts_only = g.counts_built = true;
  return true;
}

// receiver of every internal edge from row_ptr (tiled plans drop the array)
static __global__ void k_expand_rows(int64_t N, const int64_t* __restrict__ row_ptr, int32_t* rcv) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= N) return;
  for (int64_t e = row_ptr[n]; e < row_ptr[n + 1]; ++e) rcv[e] = int32_t(n);
}
// receivers of one tile's edges [e0,...): out[e - e0] (no binary search per edge in the tile's kernels)
static __global__ void k_tile_rcv(int64_t nt, const int64_t* __restrict__ row_ptr, int64_t n0, int64_t e0,
                                  int32_t* out) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= nt) return;
  for (int64_t e = row_ptr[n]; e < row_ptr[n + 1]; ++e) out[e - e0] = int32_t(n0 + n);
}
void tile_receiver(CudaEngineImpl& E, const CudaEngineImpl::Tile& t) {
  if (E.g.receiver.p) return;  // the view already points at the graph's receiver array
  const int64_t nt = t.n1 - t.n0, e0 = E.row_ptr_h[size_t(t.n0)];
  E.tile_rcv.ensure_exact(size_t(std::max<int64_t>(E.tile_max_edges, 1)));
  if (nt) k_tile_rcv<<<nblocks(nt, 128), 128, 0, E.stream>>>(nt, E.g.row_ptr.p + t.n0, t.n0, e0, E.tile_rcv.p);
  E.gv.receiver.p = E.tile_rcv.p - e0;  // indexed by the global edge id
}
void ensure_receiver(CudaEngineImpl& E) {
  DGraph& g = E.g;
  if (g.has_receiver) return;
  g.receiver.ensure(size_t(std::max<int64_t>(g.E, 1)));
  if (g.N) k_expand_rows<<<nblocks(g.N, 128), 128, 0, E.stream>>>(g.N, g.row_ptr.p, g.receiver.p);
  g.has_receiver = true;
}

// the sender transpose of a device-built graph: internal edge ids stable by sender, as build_graph_host
void ensure_transpose(CudaEngineImpl& E) {
  DGraph& g = E.g;
  if (g.has_transpose) return;
  const int64_t Ne = g.E;
  require_int32_edges(Ne, "the sender transpose (untiled sender passes)");
  GS gs = graph_scratch(g, g.N, Ne, E.stream);
  DBuf<int32_t> iota_l, keys_l;
  int32_t* iota = gs.get(1, iota_l, size_t(std::max<int64_t>(Ne, 1)));
  int32_t* keys = gs.get(4, keys_l, size_t(std::max<int64_t>(Ne, 1)));
  if (Ne) k_iota32<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, iota);
  g.send_edges32.ensure(size_t(Ne));
  sort_pairs(E.stream, Ne, g.N - 1, g.sender.p, keys, iota, g.send_edges32.p, gs);
  key_offsets_sorted(E.stream, Ne, keys, g.N, g.send_ptr, gs);  // keys: the sorted senders
  if (!gs.g) CK(cudaStreamSynchronize(E.stream));  // scratch freed on return
  else scratch_done(g, E.stream);
  g.has_transpose = true;
}
// The sort keys, values and temporaries of a build take 16 to 20 bytes per edge, dE/dvec 24.
void CudaEngineImpl::lend_scratch(int64_t N, int64_t Ne) {
  static const bool on = edge_share_env();
  g.loan = {};
  if (!on || !g_vec.p || Ne <= DGraph::scratch_limit) return;
  g.loan.p = reinterpret_cast<char*>(g_vec.p);
  g.loan.n = g_vec.n * sizeof(double);
  g.loan.whole = g.loan.n >= size_t(21 * Ne + 128 * N) + (size_t(1) << 20);
  if (g.loan.whole)
    for (auto& b : g.scr) b = DBuf<char>();  // (the first build had no dE/dvec to borrow)
}
// per-system edge lists of a device-built graph (internal edge ids stable by the receiver's system)
void ensure_sys_edges(CudaEngineImpl& E) {
  DGraph& g = E.g;
  if (g.has_sys_edges) return;
  const int64_t Ne = g.E;
  require_int32_edges(Ne, "per-system edge lists (the virial of untiled calls)");
  // One system: edge q of its list is edge q, so k_sys_virial_part takes no list. The one kernel for small graphs
  // (k_forces_virial_small) reads it.
  static const bool no_list = edge_share_env() && env_int("TM_TAIL_SMALL", -1) != 1;
  if (no_list && g.S == 1 && g.N > 1280) {
    g.sys_edge_ptr.ensure(2);
    const int64_t ends[2] = {0, Ne};
    CK(cudaMemcpyAsync(g.sys_edge_ptr.p, ends, sizeof ends, cudaMemcpyHostToDevice, E.stream));
    g.has_sys_edges = true;
    return;
  }
  GS gs = graph_scratch(g, g.N, Ne, E.stream);
  if (single_system_list(E, gs, g.S, Ne, g.sys_edges, g.sys_edge_ptr)) {
    scratch_done(g, E.stream);
    g.has_sys_edges = true;
    return;
  }
  DBuf<int32_t> iota_l, keys_l, out_l;
  int32_t* iota = gs.get(1, iota_l, size_t(std::max<int64_t>(Ne, 1)));
  int32_t* keys = gs.get(4, keys_l, size_t(std::max<int64_t>(Ne, 1)));
  int32_t* out = gs.get(2, out_l, size_t(std::max<int64_t>(Ne, 1)));
  if (Ne) {
    k_iota32<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, iota);
    k_gather32<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, g.receiver.p, g.system.p, keys);
  }
  g.sys_edges.ensure(size_t(Ne));
  sort_pairs(E.stream, Ne, g.S - 1, keys, out, iota, g.sys_edges.p, gs);
  key_offsets_sorted(E.stream, Ne, out, g.S, g.sys_edge_ptr, gs);  // out: the sorted systems
  if (!gs.g) CK(cudaStreamSynchronize(E.stream));
  else scratch_done(g, E.stream);
  g.has_sys_edges = true;
}

void CudaEngineImpl::build_tiles() {
  const int64_t NA = tile_cover();  // the owned rows only when the ghosts are skipped
  // One tile of all owned rows with graph-sized geometry, whose convs add dE/dH in their receiver pass: nothing
  // reads its sender lists (a conv that does after all builds them, whole_lists), so a new graph skips their sort.
  // Tiles whose convs and forces add to the senders directly read none either (tile_ga).
  const bool unread = tile_ga || (geo_off && conv_whole_all(*this) &&
                                  std::none_of(ops.begin(), ops.end(), [](const auto& op) { return op->tag == "edge_mlp"; }));
  const int64_t kind = lazy_lists ? 1 : unread ? 2 : 0;
  // A rebuild can change the maximum tile size even at the same N, edge count and public version.
  if (tile_key[0] == graph_epoch && tile_key[1] == active_tile_rows && tile_key[2] == kind && tile_key[3] == NA &&
      !tiles.empty())
    return;
  tiles.clear();
  tile_max_edges = 0;
  const int64_t R = active_tile_rows, T = (NA + R - 1) / R, Ne = g.E;
  std::vector<int64_t> seg(size_t(T + 1));
  for (int64_t t = 0; t < T; ++t) {
    seg[size_t(t)] = row_ptr_h[size_t(t * R)];
    tile_max_edges = std::max(tile_max_edges, row_ptr_h[size_t(std::min(NA, (t + 1) * R))] - seg[size_t(t)]);
  }
  seg[size_t(T)] = Ne;
  if (kind) {  // only the ranges; each tile's lists are built when needed (tile_lists)
    t_snodes = DBuf<int32_t>();
    t_sedges = DBuf<int32_t>();
    t_sptr = DBuf<int64_t>();
    for (int64_t t = 0; t < T; ++t) tiles.push_back({t * R, std::min(NA, (t + 1) * R), 0, 0, 0});
  } else {
    build_sender_lists(R, seg, tiles, t_snodes, t_sptr, t_sedges, NA);
  }
  tile_key[0] = graph_epoch;
  tile_key[1] = active_tile_rows;
  tile_key[2] = kind;
  tile_key[3] = NA;
}
// The sender lists build_tiles left out, for the pass that needs them (rows: the graph's, ghosts included).
void CudaEngineImpl::whole_lists(int64_t rows) {
  if (tile_key[2] != 2) return;
  const int64_t n = g.N;
  g.N = rows;
  std::vector<Tile> one;
  try {
    build_sender_lists(gv.N, {0, g.E}, one, t_snodes, t_sptr, t_sedges, gv.N);
  } catch (...) {
    g.N = n;
    throw;
  }
  g.N = n;
  tiles[0] = one[0];  // (in place: the layer loop holds the tile)
  tile_key[2] = 0;
  gv.snodes.p = t_snodes.p + one[0].snode_off;
  gv.send_ptr.p = t_sptr.p + one[0].sptr_off;
  gv.send_edges32.p = t_sedges.p;
  gv.n_snd = one[0].nsnd;
  gv.send_base = 0;
}

// Receiver blocks of R rows: each block's edges stable-sorted by sender, its senders and where their edges start
// (CUB segmented sort on the device; the order build_tiles and tile_lists give). seg: each block's first edge.
// transpose (TM_CONV_GHBUF's receiver blocks): the graph's edges grouped by sender in edge order (send_edges32);
// a stable sort of it by block gives the same lists with one short radix pass instead of a segmented sort (a
// few very long segments sort slowly: 124 ms for two blocks of 14M edges)
void CudaEngineImpl::build_sender_lists(int64_t R, const std::vector<int64_t>& seg, std::vector<Tile>& out,
                                        DBuf<int32_t>& snodes, DBuf<int64_t>& sptr, DBuf<int32_t>& sedges,
                                        int64_t rows, const int32_t* transpose) {
  if (rows < 0) rows = g.N;
  const int64_t T = int64_t(seg.size()) - 1, Ne = g.E;
  require_int32_edges(Ne, "sender lists of kept tiles or receiver chunks (lazy_tile_lists off)");
  out.clear();
  DBuf<int64_t> dseg, idx, off;
  dseg.upload(seg);
  // each tile's edges (a contiguous range) stable-sorted by sender: a fixed summation order per sender
  DBuf<int32_t> iota, keys, flag;
  keys.ensure(size_t(std::max<int64_t>(Ne, 1)));
  sedges.ensure(size_t(std::max<int64_t>(Ne, 1)));
  if (Ne && transpose && T < 65536) {
    DBuf<uint16_t> blk, blk_s;
    blk.ensure(size_t(Ne));
    blk_s.ensure(size_t(Ne));
    k_block_of<<<nblocks(Ne, 256), 256, 0, stream>>>(Ne, transpose, dseg.p, T, blk.p);
    size_t tb = 0;
    const int bits = key_bits(T > 1 ? T - 1 : 1);
    CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, blk.p, blk_s.p, transpose, sedges.p, Ne, 0, bits, stream));
    DBuf<char> tmp;
    tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceRadixSort::SortPairs(tmp.p, tb, blk.p, blk_s.p, transpose, sedges.p, Ne, 0, bits, stream));
    k_sender_of<<<nblocks(Ne, 256), 256, 0, stream>>>(Ne, sedges.p, g.sender.p, keys.p);
  } else if (Ne) {
    iota.ensure(size_t(Ne));
    k_iota32<<<nblocks(Ne, 256), 256, 0, stream>>>(Ne, iota.p);
    size_t tb = 0;
    CK(cub::DeviceSegmentedRadixSort::SortPairs(nullptr, tb, g.sender.p, keys.p, iota.p, sedges.p, int(Ne), int(T),
                                                dseg.p, dseg.p + 1, 0, key_bits(g.N - 1), stream));
    DBuf<char> tmp;
    tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceSegmentedRadixSort::SortPairs(tmp.p, tb, g.sender.p, keys.p, iota.p, sedges.p, int(Ne), int(T),
                                                dseg.p, dseg.p + 1, 0, key_bits(g.N - 1), stream));
  }
  // runs of equal sender within a tile: the tile's senders and where their edges start
  flag.ensure(size_t(Ne + 1));
  k_run_flags<<<nblocks(Ne + 1, 256), 256, 0, stream>>>(Ne, keys.p, flag.p);
  k_mark<<<nblocks(T, 256), 256, 0, stream>>>(T, dseg.p, Ne, flag.p);
  idx.ensure(size_t(Ne + 1));
  {
    size_t tb = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, flag.p, idx.p, int(Ne + 1), stream));
    DBuf<char> tmp;
    tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceScan::ExclusiveSum(tmp.p, tb, flag.p, idx.p, int(Ne + 1), stream));
  }
  off.ensure(size_t(T + 1));
  k_gather64<<<nblocks(T + 1, 256), 256, 0, stream>>>(T + 1, dseg.p, idx.p, off.p);
  std::vector<int64_t> off_h(size_t(T + 1));
  CK(cudaMemcpyAsync(off_h.data(), off.p, off_h.size() * 8, cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));
  const int64_t U = off_h[size_t(T)];
  snodes.ensure(size_t(std::max<int64_t>(U, 1)));
  sptr.ensure(size_t(U + 1));
  if (Ne) k_runs<<<nblocks(Ne, 256), 256, 0, stream>>>(Ne, flag.p, idx.p, keys.p, snodes.p, sptr.p);
  CK(cudaMemcpyAsync(sptr.p + U, &seg[size_t(T)], 8, cudaMemcpyHostToDevice, stream));
  CK(cudaStreamSynchronize(stream));  // seg is a host temporary
  for (int64_t t = 0; t < T; ++t) {
    const int64_t n0 = t * R, n1 = std::min(rows, n0 + R);
    out.push_back({n0, n1, off_h[size_t(t)], off_h[size_t(t + 1)] - off_h[size_t(t)], off_h[size_t(t)]});
  }
}

static __global__ void k_iota32_from(int64_t n, int64_t base, int32_t* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = int32_t(base + i);
}
static __global__ void k_set64(int64_t* p, int64_t v) { *p = v; }
// lazy tile lists with tile-local edge ids (GView::send_base = the tile's first edge), so that they stay within int32
// beyond 2^31 edges; TM_TILE_LOCAL_IDS=0: global ids as before (A/B; the same addresses, bit-identical)
static bool local_ids() {
  static const bool on = env_on_prefix("TM_TILE_LOCAL_IDS");
  return on;
}

// Edge regeneration. The neighbour search emits, for each sender i (one warp), its neighbours lane by lane
// in bin-offset order; the graph keeps them stable-sorted by receiver. A receiver j's edges are rebuilt from j's
// own neighbourhood: the pair test is symmetric, and each candidate i is tested exactly as i's warp tested it
// (mirrored bin wrap, nl_pair_r2), then keyed by (i, lane, offset) as i's warp emitted it.
template <bool WRITE>
static __device__ int64_t regen_lane(int64_t j, int lane, const NlSys& T, int64_t bin_j, const int32_t* __restrict__ wrap,
                                     const double* __restrict__ xw, const int32_t* __restrict__ order,
                                     const int32_t* __restrict__ bin_start, double rc2, bool self_inter, int64_t out,
                                     unsigned long long* key, int32_t* val, int32_t* osnd, int32_t* osh) {
  const int n0 = T.n[0], n1 = T.n[1], n2 = T.n[2];
  int64_t lb = bin_j - T.bin_off;
  const int b2 = int(lb % n2);
  lb /= n2;
  const int b1 = int(lb % n1);
  const int b0 = int(lb / n1);
  const int w0 = 2 * T.reach[0] + 1, w1 = 2 * T.reach[1] + 1, w2 = 2 * T.reach[2] + 1;
  const int64_t n_off = int64_t(w0) * w1 * w2;
  int64_t cnt = 0;
  for (int64_t o = lane; o < n_off; o += 32) {
    const int dc = int(o % w2) - T.reach[2];
    const int64_t rest = o / w2;
    const int db = int(rest % w1) - T.reach[1];
    const int da = int(rest / w1) - T.reach[0];
    int q0 = 0, q1 = 0, q2 = 0, l0 = b0 + da, l1 = b1 + db, l2 = b2 + dc;
    if (T.periodic[0]) {
      q0 = l0 >= 0 ? l0 / n0 : -((-l0 + n0 - 1) / n0);
      l0 -= q0 * n0;
    } else if (l0 < 0 || l0 >= n0) {
      continue;
    }
    if (T.periodic[1]) {
      q1 = l1 >= 0 ? l1 / n1 : -((-l1 + n1 - 1) / n1);
      l1 -= q1 * n1;
    } else if (l1 < 0 || l1 >= n1) {
      continue;
    }
    if (T.periodic[2]) {
      q2 = l2 >= 0 ? l2 / n2 : -((-l2 + n2 - 1) / n2);
      l2 -= q2 * n2;
    } else if (l2 < 0 || l2 >= n2) {
      continue;
    }
    // seen from the sender i: offset -(da, db, dc), wrap -(q0, q1, q2)
    const int64_t o_i = (int64_t(-da + T.reach[0]) * w1 + (-db + T.reach[1])) * w2 + (-dc + T.reach[2]);
    const int64_t cell_id = T.bin_off + (int64_t(l0) * n1 + l1) * n2 + l2;
    for (int64_t t = bin_start[cell_id]; t < bin_start[cell_id + 1]; ++t) {
      const int64_t i = order[t];
      if (!(nl_pair_r2(T, -q0, -q1, -q2, xw + 3 * j, xw + 3 * i) < rc2)) continue;
      if (j == i && q0 == 0 && q1 == 0 && q2 == 0 && !self_inter) continue;
      if (WRITE) {
        const int64_t k = out + cnt;
        key[k] = ((unsigned long long)i << 21) | ((unsigned long long)(o_i & 31) << 16) | (unsigned long long)(o_i >> 5);
        val[k] = int32_t(k);
        osnd[k] = int32_t(i);
        osh[3 * k] = -q0 - wrap[3 * j] + wrap[3 * i];
        osh[3 * k + 1] = -q1 - wrap[3 * j + 1] + wrap[3 * i + 1];
        osh[3 * k + 2] = -q2 - wrap[3 * j + 2] + wrap[3 * i + 2];
      }
      ++cnt;
    }
  }
  return cnt;
}
// one warp per receiver of the tile: its edges, unsorted, into its slots of the tile (row_ptr - e0)
static __global__ void k_regen_edges(int64_t n0, int64_t nt, const int64_t* __restrict__ row_ptr, int64_t e0,
                                     const int64_t* __restrict__ node_perm, const int32_t* __restrict__ sys,
                                     const NlSys* __restrict__ tab, const int32_t* __restrict__ bin_id,
                                     const int32_t* __restrict__ wrap, const double* __restrict__ xw,
                                     const int32_t* __restrict__ order, const int32_t* __restrict__ bin_start, double rc2,
                                     bool self_inter, unsigned long long* key, int32_t* val, int32_t* osnd, int32_t* osh,
                                     int* err) {
  const int lane = threadIdx.x & 31;
  const int64_t r = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (r >= nt) return;
  const int64_t n = n0 + r, j = node_perm[n];
  if (row_ptr[n + 1] == row_ptr[n]) return;  // no edges to rebuild (also a domain's ghost rows)
  const NlSys& T = tab[sys[j]];
  const int64_t mine = regen_lane<false>(j, lane, T, bin_id[j], wrap, xw, order, bin_start, rc2, self_inter, 0,
                                         key, val, osnd, osh);
  int64_t inclusive = mine;
  for (int d = 1; d < 32; d <<= 1) {
    const int64_t up = __shfl_up_sync(0xffffffffu, inclusive, d);
    if (lane >= d) inclusive += up;
  }
  const int64_t total = __shfl_sync(0xffffffffu, inclusive, 31);
  if (total != row_ptr[n + 1] - row_ptr[n]) {  // not the graph the cell list built
    if (lane == 0) atomicOr(err, 32);
    return;
  }
  regen_lane<true>(j, lane, T, bin_id[j], wrap, xw, order, bin_start, rc2, self_inter, row_ptr[n] - e0 + inclusive - mine,
                   key, val, osnd, osh);
}
// Faster path (receivers with up to kRegenWarp edges): one warp per receiver finds and sorts its edges in shared
// memory (row_edges) and writes the tile slots directly.
constexpr int kRegenWarp = kRowEdges;
static __global__ void k_regen_warp(int64_t n0, int64_t nt, const int64_t* __restrict__ row_ptr, int64_t e0,
                                    const int64_t* __restrict__ node_perm, const int32_t* __restrict__ sys,
                                    const NlSys* __restrict__ tab, const int32_t* __restrict__ bin_id,
                                    const int32_t* __restrict__ wrap, const double* __restrict__ xw,
                                    const int32_t* __restrict__ order, const int32_t* __restrict__ bin_start, double rc2,
                                    bool self_inter, const int32_t* __restrict__ inv, int32_t* snd_out, int32_t* sh_out,
                                    int* err) {
  __shared__ RowEdgesShared found[4];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int64_t r = int64_t(blockIdx.x) * 4 + w;
  if (r >= nt) return;
  const int64_t n = n0 + r, j = node_perm[n], L = row_ptr[n + 1] - row_ptr[n];
  if (L == 0) return;  // no edges to rebuild (also a domain's ghost rows)
  const int64_t base = row_ptr[n] - e0;
  const bool same = row_edges(j, L, tab[sys[j]], bin_id[j], wrap, xw, order, bin_start, rc2, self_inter, found[w],
                              [&](int k, int32_t i, const int32_t* sh) {
                                snd_out[base + k] = inv[i];
                                for (int c = 0; c < 3; ++c) sh_out[3 * (base + k) + c] = sh[c];
                              });
  if (!same && lane == 0) atomicOr(err, 32);  // not the graph the cell list built
}
static __global__ void k_regen_seg(int64_t nt, const int64_t* __restrict__ row_ptr, int64_t n0, int64_t e0, int64_t* seg) {
  const int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r <= nt) seg[r] = row_ptr[n0 + r] - e0;
}
static __global__ void k_regen_gather(int64_t ne, const int32_t* __restrict__ src, const int32_t* __restrict__ osnd,
                                      const int32_t* __restrict__ osh, const int32_t* __restrict__ inv, int32_t* snd,
                                      int32_t* sh) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= ne) return;
  const int32_t q = src[k];
  snd[k] = inv[osnd[q]];
  for (int c = 0; c < 3; ++c) sh[3 * k + c] = osh[3 * q + c];
}
static __global__ void k_narrow32(int64_t n, const int64_t* __restrict__ src, int32_t* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = int32_t(src[i]);
}
static __global__ void k_inv_perm(int64_t N, const int64_t* __restrict__ perm, int32_t* inv) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < N) inv[perm[n]] = int32_t(n);
}
// TM_REGEN_CHECK: a tile's regenerated senders and shifts against the stored graph
static __global__ void k_regen_cmp(int64_t ne, int64_t e0, const int32_t* __restrict__ snd, const int32_t* __restrict__ sh,
                                   const int32_t* __restrict__ gs, const uint8_t* __restrict__ isp,
                                   const int8_t* __restrict__ is8, const int32_t* __restrict__ is32,
                                   unsigned long long* bad) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= ne) return;
  const int64_t e = e0 + k;
  int s[3];
  if (isp) {
    const int c = isp[e];
    s[0] = c / 9 - 1; s[1] = (c / 3) % 3 - 1; s[2] = c % 3 - 1;
  } else {
    for (int a = 0; a < 3; ++a) s[a] = is8 ? int(is8[3 * e + a]) : is32[3 * e + a];
  }
  if (snd[k] != gs[e] || sh[3 * k] != s[0] || sh[3 * k + 1] != s[1] || sh[3 * k + 2] != s[2]) atomicAdd(bad, 1ull);
}


// halo rows: row k of the packed buffer is node idx[k] of a NodeFeat/Node value (blocks of `dim` columns at
// N * off; up to 8 blocks; `width` = sum of dims), columns q0 .. q0 + cw of the row (the exchange runs in column
// chunks that fit the buffers)
struct HaloBlocks {
  int nb;
  int64_t off[8], dim[8], cum[8];
};
static __global__ void k_halo_pack(int64_t rows, const int32_t* __restrict__ idx, int64_t N, HaloBlocks B,
                                   int64_t q0, int64_t cw, const fp* __restrict__ src, fp* dst, bool zero_src) {
  const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= rows * cw) return;
  const int64_t k = g / cw, q = q0 + g - k * cw;
  int b = 0;
  while (b + 1 < B.nb && q >= B.cum[b + 1]) ++b;
  const int64_t at = N * B.off[b] + int64_t(idx[k]) * B.dim[b] + (q - B.cum[b]);
  dst[g] = src[at];
  if (zero_src) const_cast<fp*>(src)[at] = fp(0);
}
static __global__ void k_halo_unpack(int64_t rows, const int32_t* __restrict__ idx, int64_t N, HaloBlocks B,
                                     int64_t q0, int64_t cw, const fp* __restrict__ src, fp* dst, bool add) {
  const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= rows * cw) return;
  const int64_t k = g / cw, q = q0 + g - k * cw;
  int b = 0;
  while (b + 1 < B.nb && q >= B.cum[b + 1]) ++b;
  const int64_t at = N * B.off[b] + int64_t(idx[k]) * B.dim[b] + (q - B.cum[b]);
  dst[at] = add ? dst[at] + src[g] : src[g];
}
static __global__ void k_mark_ghost(int64_t n, const int32_t* __restrict__ idx, uint8_t* flag) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) flag[idx[i]] = 1;
}
static __global__ void k_map_local(int64_t n, const int32_t* __restrict__ inv, int32_t* idx) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) idx[i] = inv[idx[i]];
}

std::vector<int> CudaEngineImpl::halo_values(int op, bool any) const {
  if (!any && !halo.on) return {};
  return detail::halo_values(ops, size_t(op), [](const COp& value) -> const std::string& { return value.tag; });
}

bool CudaEngineImpl::hx_delegate(int i) const {
  if (hx != 1 || !hx_warm || !halo.on || !g.split3 || g.n_interior < 0 || tseg_first[size_t(i)] >= 0) return false;
  const COp& op = *ops[size_t(i)];
  if (!op.halo_delegate() || op.in.empty()) return false;
  const std::vector<int> hv = halo_values(i);
  return hv.size() == 1 && hv[0] == op.in[0];
}
bool CudaEngineImpl::hx_order(int i) const {
  return hx > 0 && halo.on && g.split3 && g.n_interior > 0 && tseg_first[size_t(i)] >= 0 && h_list.empty() &&
         !hk_run && halo_values(i).size() == 1;
}
bool CudaEngineImpl::hx_tiled(int i) const { return hx == 1 && hx_warm && hx_order(i); }

void CudaEngineImpl::halo_exchange(int v, bool reverse, const std::function<void()>& during) {
  const DValue& d = values[size_t(v)];
  HaloBlocks B{};
  int64_t width = 0;
  if (d.kind == Kind::NodeFeat) {
    B.nb = int(d.ir.b.size());
    if (B.nb > 8) throw std::runtime_error("halo exchange supports up to 8 irreps blocks");
    for (int k = 0; k < B.nb; ++k) {
      B.off[k] = d.ir.b[size_t(k)].off;
      B.dim[k] = d.ir.block_dim(k);
      B.cum[k] = width;
      width += B.dim[k];
    }
  } else {
    B.nb = 1;
    B.off[0] = 0;
    B.dim[0] = B.cum[0] = 0;
    B.dim[0] = d.cols;
    width = d.cols;
  }
  const int64_t ns = halo.send_off.back(), nr = halo.recv_off.back(), rows_max = std::max<int64_t>({ns, nr, 1});
  if (rows_max > halo.cap) throw std::runtime_error("halo buffers are too small for one column of this exchange");
  const int64_t chunk = std::min(width, halo.cap / rows_max);  // columns per exchange (the callback gets this width)
  const int64_t N = g.N;
  // The host waits for the pack, then (first round with `during`) the callback moves the rows on a thread of its own
  // while this thread queues `during`'s work, which may itself wait for the GPU (tile lists): the transfer does not
  // wait for it. The callback takes the GIL itself (the engine runs without it).
  bool ran = false;
  // TM_HALO_TIME: the round's exposed time on the GPU (event a: the pack, or the end of `during`'s work; event b:
  // before the unpack) and the callback's wall time
  auto timed_cb = [&](int kind, int64_t cw) {
    const auto t0 = std::chrono::steady_clock::now();
    halo.cb(kind, cw);
    if (hxt) hxt_cb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  auto exchange_round = [&](int kind, int64_t cw, bool first) {
    HxtPair* tp = hxt ? &hxt_next(kind) : nullptr;
    if (tp) ++hxt_rounds;
    if (!(first && during)) {
      if (tp) CK(cudaEventRecord(tp->a, stream));
      CK(cudaStreamSynchronize(stream));
      timed_cb(kind, cw);
      if (tp) CK(cudaEventRecord(tp->b, stream));
      return;
    }
    if (!hx_ev) CK(cudaEventCreateWithFlags(&hx_ev, cudaEventDisableTiming));
    CK(cudaEventRecord(hx_ev, stream));
    CK(cudaEventSynchronize(hx_ev));
    const int dev = device;
    auto moved = std::async(std::launch::async, [&, dev] {
      CK(cudaSetDevice(dev));
      timed_cb(kind, cw);
    });
    try {
      during();
    } catch (...) {
      moved.wait();
      throw;
    }
    ran = true;
    if (tp) CK(cudaEventRecord(tp->a, stream));
    moved.get();  // (rethrows the callback's error)
    if (tp) CK(cudaEventRecord(tp->b, stream));
  };
  // the graph-sized buffers, taken now: `during` may bind this value to tile buffers (tiled segments)
  fp* const v_data = d.data.p;
  fp* const v_grad = d.grad.p;
  for (int64_t q0 = 0; q0 < width; q0 += chunk) {
    const int64_t cw = std::min(chunk, width - q0);
    if (!reverse) {  // owned rows to the ranks that hold them as ghosts; ghost rows from their owners
      if (ns) k_halo_pack<<<nblocks(ns * cw, 256), 256, 0, stream>>>(ns, halo.send_idx.p, N, B, q0, cw, v_data,
                                                                     halo.sendbuf, false);
      exchange_round(0, cw, q0 == 0);
      if (nr) k_halo_unpack<<<nblocks(nr * cw, 256), 256, 0, stream>>>(nr, halo.recv_idx.p, N, B, q0, cw,
                                                                       halo.recvbuf, v_data, false);
    } else {  // ghost rows' gradients back to their owners, added in peer order (a row can be a ghost on several)
      if (nr) k_halo_pack<<<nblocks(nr * cw, 256), 256, 0, stream>>>(nr, halo.recv_idx.p, N, B, q0, cw, v_grad,
                                                                     halo.sendbuf, true);
      exchange_round(1, cw, q0 == 0);
      for (size_t r = 0; r + 1 < halo.send_off.size(); ++r) {
        const int64_t a = halo.send_off[r], rows = halo.send_off[r + 1] - a;
        if (rows)
          k_halo_unpack<<<nblocks(rows * cw, 256), 256, 0, stream>>>(rows, halo.send_idx.p + a, N, B, q0, cw,
                                                                      halo.recvbuf + a * cw, v_grad, true);
      }
    }
  }
  if (during && !ran) during();  // (no columns: the caller's work still runs)
}
void CudaEngineImpl::tile_edges(const Tile& t, int b) {
  if (!regen_active) return;
  DBuf<int32_t>& tile_snd = b ? tile_snd1 : this->tile_snd;  // (the edge set this call fills)
  DBuf<int32_t>& tile_sh = b ? tile_sh1 : this->tile_sh;
  const int64_t n0 = t.n0, nt = t.n1 - t.n0, e0 = row_ptr_h[size_t(n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
  // the regeneration keeps tile-local int32 edge ids and its segmented sort takes int counts (a counts-only
  // graph has no int32 bound on its edges, so one tile could exceed it); checked before anything is launched
  if (ne >= int64_t(std::numeric_limits<int32_t>::max()))
    throw std::invalid_argument("a tile has " + std::to_string(ne) + " edges, more than its regenerated edge lists "
                                "can index with int32 ids: use smaller tiles (tile_rows)");
  const size_t cap = size_t(std::max<int64_t>(tile_max_edges, 1));
  tile_snd.ensure(cap);
  tile_sh.ensure(3 * cap);
  int64_t maxdeg = 0;  // host row_ptr: the warp path holds a receiver's edges in shared memory
  for (int64_t n = n0; n < t.n1; ++n) maxdeg = std::max(maxdeg, row_ptr_h[size_t(n + 1)] - row_ptr_h[size_t(n)]);
  if (maxdeg <= kRegenWarp) {
    if (nt)
      k_regen_warp<<<nblocks(nt, 4), 128, 0, stream>>>(n0, nt, g.row_ptr.p, e0, g.node_perm.p, cl_sys.p,
                                                        reinterpret_cast<const NlSys*>(cl_tab.p), cl_bin.p, cl_wrap.p,
                                                        cl_xw.p, cl_order.p, cl_bstart.p, cl_cut * cl_cut, cl_self,
                                                        cl_inv.p, tile_snd.p, tile_sh.p, geometry_error.p);
    gv.sender.p = tile_snd.p - e0;
    cur_tile_sh = tile_sh.p;
    return;
  }
  rg_key.ensure(cap);
  rg_key2.ensure(cap);
  rg_val.ensure(cap);
  rg_val2.ensure(cap);
  rg_snd.ensure(cap);
  rg_sh.ensure(3 * cap);
  rg_seg.ensure(size_t(std::max<int64_t>(active_tile_rows, 1) + 1));
  if (nt) {
    k_regen_edges<<<nblocks(nt, 4), 128, 0, stream>>>(n0, nt, g.row_ptr.p, e0, g.node_perm.p, cl_sys.p,
                                                       reinterpret_cast<const NlSys*>(cl_tab.p), cl_bin.p, cl_wrap.p,
                                                       cl_xw.p, cl_order.p, cl_bstart.p, cl_cut * cl_cut, cl_self,
                                                       rg_key.p, rg_val.p, rg_snd.p, rg_sh.p, geometry_error.p);
    k_regen_seg<<<nblocks(nt + 1, 256), 256, 0, stream>>>(nt, g.row_ptr.p, n0, e0, rg_seg.p);
  }
  if (ne) {
    size_t tb = 0;
    const int bits = 21 + key_bits(g.N);
    CK(cub::DeviceSegmentedRadixSort::SortPairs(nullptr, tb, rg_key.p, rg_key2.p, rg_val.p, rg_val2.p, int(ne), int(nt),
                                                rg_seg.p, rg_seg.p + 1, 0, bits, stream));
    rg_tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceSegmentedRadixSort::SortPairs(rg_tmp.p, tb, rg_key.p, rg_key2.p, rg_val.p, rg_val2.p, int(ne), int(nt),
                                                rg_seg.p, rg_seg.p + 1, 0, bits, stream));
    k_regen_gather<<<nblocks(ne, 256), 256, 0, stream>>>(ne, rg_val2.p, rg_snd.p, rg_sh.p, cl_inv.p, tile_snd.p, tile_sh.p);
  }
  gv.sender.p = tile_snd.p - e0;  // kernels index senders by the global edge id
  cur_tile_sh = tile_sh.p;
}

void CudaEngineImpl::check_regen() {
  DBuf<unsigned long long> bad;
  bad.ensure(1);
  CK(cudaMemsetAsync(bad.p, 0, 8, stream));
  geometry_error.ensure(1);
  CK(cudaMemsetAsync(geometry_error.p, 0, sizeof(int), stream));
  for (const Tile& t : tiles) {
    const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
    tile_edges(t);
    if (ne)
      k_regen_cmp<<<nblocks(ne, 256), 256, 0, stream>>>(ne, e0, tile_snd.p, tile_sh.p, g.sender.p, g.ishp.p, g.ish8.p,
                                                        g.ish32.p, bad.p);
  }
  unsigned long long nbad = 0;
  int err = 0;
  CK(cudaMemcpyAsync(&nbad, bad.p, 8, cudaMemcpyDeviceToHost, stream));
  CK(cudaMemcpyAsync(&err, geometry_error.p, 4, cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));
  full_view();
  if (nbad || (err & 32))
    throw std::runtime_error("regenerated edges differ from the stored graph in " + std::to_string(nbad) + " edges");
  if (env_flag("TM_DEBUG")) fprintf(stderr, "regen: all %zu tiles match the stored graph\n", tiles.size());
}

// Tile edges [e0, e0 + ne) (senders in internal ids, image indices) into the graph's own arrays: senders, and the
// image indices as one byte (enc 0, every index in [-1, 1]), three int8 (1) or three int32 (2); `wide` flags an
// index the encoding cannot hold.
static __global__ void k_mat_pack(int64_t ne, int64_t e0, const int32_t* __restrict__ snd, const int32_t* __restrict__ sh,
                                  int32_t* __restrict__ gsnd, int enc, uint8_t* __restrict__ p, int8_t* __restrict__ o8,
                                  int32_t* __restrict__ o32, int* wide) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= ne) return;
  const int64_t e = e0 + k;
  gsnd[e] = snd[k];
  const int32_t a = sh[3 * k], b = sh[3 * k + 1], c = sh[3 * k + 2];
  if (enc == 0) {
    if (a < -1 || a > 1 || b < -1 || b > 1 || c < -1 || c > 1) atomicOr(wide, 1);
    else p[e] = uint8_t((a + 1) * 9 + (b + 1) * 3 + (c + 1));
  } else if (enc == 1) {
    if (a < -127 || a > 127 || b < -127 || b > 127 || c < -127 || c > 127) atomicOr(wide, 1);
    else {
      o8[3 * e] = int8_t(a);
      o8[3 * e + 1] = int8_t(b);
      o8[3 * e + 2] = int8_t(c);
    }
  } else {
    o32[3 * e] = a;
    o32[3 * e + 1] = b;
    o32[3 * e + 2] = c;
  }
}

// A counts-only graph (prepare_graph_counts) for a plan that is not fully tiled: every edge's sender and image
// indices, regenerated from the cell list in row-range tiles (tile_edges, the same edges in the same order as the
// stored graph would hold), kept in the graph's arrays as after prepare_graph. Costs one regeneration pass.
void CudaEngineImpl::materialise_edges() {
  if (!g.counts_only) return;
  if (cells_version != version || !cl_xw.p)
    throw std::runtime_error("the graph holds no edges (prepare_graph_counts) and its cell list is gone: prepare the "
                             "graph again");
  const int64_t N = g.N, Ne = g.E;
  // row ranges of at most about 2^22 edges (one row at least)
  std::vector<Tile> ranges;
  const int64_t cap_edges = int64_t(1) << 22;
  int64_t max_e = 0, max_rows = 1;
  for (int64_t n0 = 0; n0 < N;) {
    int64_t n1 = n0 + 1;
    while (n1 < N && row_ptr_h[size_t(n1 + 1)] - row_ptr_h[size_t(n0)] <= cap_edges) ++n1;
    ranges.push_back({n0, n1, 0, 0, 0});
    max_e = std::max(max_e, row_ptr_h[size_t(n1)] - row_ptr_h[size_t(n0)]);
    max_rows = std::max(max_rows, n1 - n0);
    n0 = n1;
  }
  const int64_t save_max = tile_max_edges, save_rows = active_tile_rows;
  const bool save_active = regen_active;
  tile_max_edges = max_e;
  active_tile_rows = max_rows;
  regen_active = true;
  struct Restore {
    CudaEngineImpl& E;
    int64_t a, b;
    bool c;
    ~Restore() {
      E.tile_max_edges = a;
      E.active_tile_rows = b;
      E.regen_active = c;
    }
  } restore{*this, save_max, save_rows, save_active};
  if (!g.sender.p && g.sender_keep.p) g.sender = std::move(g.sender_keep);  // (TM_REGEN_ONCE: the last call's buffers)
  if (!g.ishp.p && g.ishp_keep.p) g.ishp = std::move(g.ishp_keep);
  g.sender.ensure(size_t(std::max<int64_t>(Ne, 1)));
  geometry_error.ensure(1);
  DBuf<int> wide;
  wide.ensure(1);
  int err = 0;
  CK(cudaMemsetAsync(geometry_error.p, 0, sizeof(int), stream));
  for (int enc = 0; enc < 3; ++enc) {
    if (enc > 0) g.ishp = DBuf<uint8_t>();
    g.ish8 = DBuf<int8_t>();
    g.ish32 = DBuf<int32_t>();
    if (enc == 0) g.ishp.ensure(size_t(std::max<int64_t>(Ne, 1)));
    else if (enc == 1) g.ish8.ensure(size_t(std::max<int64_t>(3 * Ne, 1)));
    else g.ish32.ensure(size_t(std::max<int64_t>(3 * Ne, 1)));
    CK(cudaMemsetAsync(wide.p, 0, sizeof(int), stream));
    for (const Tile& t : ranges) {
      const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
      tile_edges(t);
      if (ne)
        k_mat_pack<<<nblocks(ne, 256), 256, 0, stream>>>(ne, e0, tile_snd.p, tile_sh.p, g.sender.p, enc, g.ishp.p,
                                                         g.ish8.p, g.ish32.p, wide.p);
    }
    int h = 0;
    CK(cudaMemcpyAsync(&h, wide.p, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    if (!h) break;
  }
  CK(cudaMemcpyAsync(&err, geometry_error.p, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));
  full_view();
  if (err & 32)
    throw std::runtime_error("regenerated edges do not match the degrees of the counts-only graph (an asymmetric list?)");
  g.counts_only = false;
  stale_graph();  // a captured graph holds the tile buffers' and the graph arrays' addresses
}

// One tile's edges stable-sorted by sender (the same order build_tiles gives), its senders and where their
// edges start, in tile-sized buffers; costs a sort and one host sync per tile and pass.
void CudaEngineImpl::tile_lists(const Tile& t, int b, const int32_t* snd, bool now) {
  if (!now && (!lazy_lists || tile_ga)) return;
  if (!snd) snd = gv.sender.p;
  DBuf<int32_t>& ts_sedges = b ? ts_sedges1 : this->ts_sedges;  // (the list set this call fills)
  DBuf<int32_t>& ts_snodes = b ? ts_snodes1 : this->ts_snodes;
  DBuf<int64_t>& ts_sptr = b ? ts_sptr1 : this->ts_sptr;
  const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
  require_int32_edges(local_ids() ? ne : e0 + ne, "a tile's sender lists (TM_TILE_LOCAL_IDS=0: global ids)");
  const size_t cap = size_t(std::max<int64_t>(tile_max_edges, 1));
  lz_keys.ensure(cap);
  lz_vals.ensure(cap);
  ts_sedges.ensure(cap);
  ts_snodes.ensure(cap);
  lz_flag.ensure(cap + 1);
  lz_idx.ensure(cap + 1);
  ts_sptr.ensure(cap + 1);
  if (ne) {
    k_iota32_from<<<nblocks(ne, 256), 256, 0, stream>>>(ne, local_ids() ? 0 : e0, lz_vals.p);
    size_t tb = 0;
    CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, snd + e0, lz_keys.p, lz_vals.p, ts_sedges.p, int(ne), 0,
                                       key_bits(g.N - 1), stream));
    lz_tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceRadixSort::SortPairs(lz_tmp.p, tb, snd + e0, lz_keys.p, lz_vals.p, ts_sedges.p, int(ne), 0,
                                       key_bits(g.N - 1), stream));
  }
  k_run_flags<<<nblocks(ne + 1, 256), 256, 0, stream>>>(ne, lz_keys.p, lz_flag.p);
  {
    size_t tb = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, lz_flag.p, lz_idx.p, int(ne + 1), stream));
    lz_tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceScan::ExclusiveSum(lz_tmp.p, tb, lz_flag.p, lz_idx.p, int(ne + 1), stream));
  }
  int64_t U = 0;
  CK(cudaMemcpyAsync(&U, lz_idx.p + ne, 8, cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));
  if (ne) k_runs<<<nblocks(ne, 256), 256, 0, stream>>>(ne, lz_flag.p, lz_idx.p, lz_keys.p, ts_snodes.p, ts_sptr.p);
  k_set64<<<1, 1, 0, stream>>>(ts_sptr.p + U, ne);
  ts_n[b] = U;
  ts_base[b] = local_ids() ? e0 : 0;
  bind_lists(b);
}

// Receiver blocks inside a tile (TM_CONV_GHBUF, fp64 1M+): scratch for tiles of up to `edges` edges.
void CudaEngineImpl::gh_sub_reserve(int64_t edges, int64_t blocks) {
  const size_t cap = size_t(std::max<int64_t>(edges, 1));
  gs_sedges.ensure_exact(cap);
  gs_snodes.ensure_exact(cap);
  gs_keys.ensure_exact(cap);
  gs_flag.ensure_exact(cap + 1);
  gs_sptr.ensure_exact(cap + 1);
  gs_idx.ensure_exact(cap + 1);
  gs_blk.ensure_exact(cap);
  gs_blk_s.ensure_exact(cap);
  gs_seg.ensure_exact(size_t(2 * (blocks + 2)));
  gs_off.ensure_exact(size_t(blocks + 2));
  size_t t1 = 0, t2 = 0;
  CK(cub::DeviceRadixSort::SortPairs(nullptr, t1, gs_blk.p, gs_blk_s.p, gs_sedges.p, gs_sedges.p, int(cap), 0, 8, stream));
  CK(cub::DeviceScan::ExclusiveSum(nullptr, t2, gs_flag.p, gs_idx.p, int(cap + 1), stream));
  gs_tmp.ensure_exact(std::max<size_t>(std::max(t1, t2), 1));
}

// The tile [n0, n1)'s edges (sed: its sender-sorted list of global edge ids, each sender's ascending) split into
// blocks of R receivers: each block's senders and their edges, in the order build_sender_lists gives (one stable
// radix pass by block). out[k].snode_off / sptr_off index gs_snodes / gs_sptr, whose positions index gs_sedges.
void CudaEngineImpl::gh_sub_build(int64_t n0, int64_t n1, const int32_t* sed, int64_t R, std::vector<GhSub>& out,
                                  int64_t sbase) {
  out.clear();
  const int64_t e0 = row_ptr_h[size_t(n0)], ne = row_ptr_h[size_t(n1)] - e0;
  const int64_t T = (n1 - n0 + R - 1) / R;
  std::vector<int64_t> seg(size_t(2 * (T + 1)));
  for (int64_t t = 0; t <= T; ++t) {
    seg[size_t(t)] = row_ptr_h[size_t(std::min(n1, n0 + t * R))];
    seg[size_t(T + 1 + t)] = seg[size_t(t)] - e0;
  }
  gs_seg.ensure(seg.size());
  gs_off.ensure(size_t(T + 1));
  CK(cudaMemcpyAsync(gs_seg.p, seg.data(), seg.size() * 8, cudaMemcpyHostToDevice, stream));
  const int64_t* dg = gs_seg.p;
  const int64_t* dl = gs_seg.p + (T + 1);
  const size_t cap = size_t(std::max<int64_t>(ne, 1));
  gs_sedges.ensure(cap);
  gs_snodes.ensure(cap);
  gs_keys.ensure(cap);
  gs_flag.ensure(cap + 1);
  gs_sptr.ensure(cap + 1);
  gs_idx.ensure(cap + 1);
  gs_blk.ensure(cap);
  gs_blk_s.ensure(cap);
  if (ne) {
    k_block_of<<<nblocks(ne, 256), 256, 0, stream>>>(ne, sed, dg, T, gs_blk.p, sbase);
    size_t tb = 0;
    const int bits = key_bits(T > 1 ? T - 1 : 1);
    CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, gs_blk.p, gs_blk_s.p, sed, gs_sedges.p, int(ne), 0, bits, stream));
    gs_tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceRadixSort::SortPairs(gs_tmp.p, tb, gs_blk.p, gs_blk_s.p, sed, gs_sedges.p, int(ne), 0, bits, stream));
    k_sender_of<<<nblocks(ne, 256), 256, 0, stream>>>(ne, gs_sedges.p, gv.sender.p, gs_keys.p, sbase);
  }
  k_run_flags<<<nblocks(ne + 1, 256), 256, 0, stream>>>(ne, gs_keys.p, gs_flag.p);
  k_mark<<<nblocks(T, 256), 256, 0, stream>>>(T, dl, ne, gs_flag.p);
  {
    size_t tb = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, gs_flag.p, gs_idx.p, int(ne + 1), stream));
    gs_tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceScan::ExclusiveSum(gs_tmp.p, tb, gs_flag.p, gs_idx.p, int(ne + 1), stream));
  }
  k_gather64<<<nblocks(T + 1, 256), 256, 0, stream>>>(T + 1, dl, gs_idx.p, gs_off.p);
  std::vector<int64_t> off(size_t(T + 1));
  CK(cudaMemcpyAsync(off.data(), gs_off.p, off.size() * 8, cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));
  const int64_t U = off[size_t(T)];
  if (ne) k_runs<<<nblocks(ne, 256), 256, 0, stream>>>(ne, gs_flag.p, gs_idx.p, gs_keys.p, gs_snodes.p, gs_sptr.p);
  k_set64<<<1, 1, 0, stream>>>(gs_sptr.p + U, ne);
  for (int64_t t = 0; t < T; ++t)
    out.push_back({n0 + t * R, std::min(n1, n0 + (t + 1) * R), off[size_t(t + 1)] - off[size_t(t)], off[size_t(t)],
                   off[size_t(t)]});
}

void CudaEngineImpl::bind_lists(int b) {
  gv.snodes.p = (b ? ts_snodes1 : ts_snodes).p;
  gv.send_ptr.p = (b ? ts_sptr1 : ts_sptr).p;
  gv.send_edges32.p = (b ? ts_sedges1 : ts_sedges).p;
  gv.n_snd = ts_n[b];
  gv.send_base = ts_base[b];
}

void CudaEngineImpl::tile_geom(const Tile& t, bool bwd) {
  const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
  if (ne)
    k_geom_tile<<<nblocks(ne, 128), 128, 0, stream>>>(e0, ne, cur_pos, cur_shifts, cur_ishifts, cur_cells,
                                                      g.system.p,
                                                      g.internal_shifts && !regen_active ? g.ishp.p : nullptr,
                                                      g.internal_shifts && !regen_active ? g.ish8.p : nullptr,
                                                      regen_active ? cur_tile_sh - 3 * e0
                                                                   : g.internal_shifts ? g.ish32.p : nullptr,
                                                      t.n0, t.n1 - t.n0,
                                                      g.row_ptr.p, g.node_perm.p, g.edge_perm.p,
                                                      gv.sender.p, g.receiver.p, tile_vec.p, tile_r.p,
                                                      geometry_error.p);
  gv.r.p = tile_r.p - e0;  // kernels index r by the global edge id
  if (bwd) {
    if (ne) CK(cudaMemsetAsync(tile_gr.p, 0, size_t(ne) * sizeof(fp), stream));
    if (ne && tile_dv) CK(cudaMemsetAsync(tile_dvec.p, 0, size_t(3 * ne) * sizeof(double), stream));
    values[size_t(r_id)].grad.p = tile_gr.p - e0;
  }
}

void CudaEngineImpl::tile_sph(const Tile& t, bool bwd) {
  const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
  const int nY = int(values[size_t(Y_id)].cols);
  const double* vec = geo_tiled ? tile_vec.p - 3 * e0 : g.vec.p;
  const double* rr = geo_tiled ? tile_r.p - e0 : g.r.p;
  if (ne)
    sph_launch_L(sh_lmax, [&](auto lf) {
      k_sph_edges<decltype(lf)::value><<<nblocks(ne, 128), 128, 0, stream>>>(e0, ne, vec, rr, tile_y.p, sh_lmax, nY,
                                                                             int(sh_yzx));
    });
  // kernels index Y and dE/dY by the global edge id: shift the base so edge e0 is row 0
  values[size_t(Y_id)].data.p = tile_y.p - e0 * nY;
  if (bwd) {
    if (ne && !tile_y_self) CK(cudaMemsetAsync(tile_gy.p, 0, size_t(ne * nY) * sizeof(fp), stream));
    dv_y_zeroed = dv_pend_y = !tile_y_self;  // (else zeroed by the first op that writes there, dv_zero_y)
    dv_y_stride = nY;
    values[size_t(Y_id)].grad.p = tile_gy.p - e0 * nY;
  }
}

void CudaEngineImpl::sph_block(int64_t r0, int64_t r1) {
  const int64_t e0 = row_ptr_h[size_t(r0)], ne = row_ptr_h[size_t(r1)] - e0;
  DValue& Y = values[size_t(Y_id)];
  const int nY = int(Y.cols);
  if (ne)
    sph_launch_L(sh_lmax, [&](auto lf) {
      constexpr int LF = decltype(lf)::value;
      static const bool stage = env_on("TM_GEOM_STAGE");  // (as k_geom)
      const bool staged = stage && LF >= 0 && nY == (LF + 1) * (LF + 1);
      auto kernel = staged ? k_sph_edges<LF, LF >= 0> : k_sph_edges<LF>;
      kernel<<<nblocks(ne, 128), 128, 0, stream>>>(e0, ne, g.vec.p, g.r.p, Y.data.own.p, sh_lmax, nY, int(sh_yzx));
    });
  Y.data.p = Y.data.own.p - e0 * nY;
}

void CudaEngineImpl::sph_all() {
  if (!sph_rows) return;
  sph_rows = 0;
  sph_whole = true;
  plan_key[0] = -1;
  stale_graph();
  DValue& Y = values[size_t(Y_id)];
  Y.data.ensure(size_t(g.E * Y.cols));
  sph_block(0, g.N);
  if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: harmonics of the whole graph after all, N=%lld\n", (long long)g.N);
}

// The CudaEngineT members defined in this unit, for this unit's feature precision (TM_NS); cuda_engine.cu instantiates
// the rest of the class.
template void CudaEngineT<TM_NS::CudaEngineImpl>::set_halo(const std::vector<int64_t>&, uintptr_t,
                                                           const std::vector<int64_t>&, uintptr_t, uintptr_t, uintptr_t,
                                                           int64_t, std::function<void(int, int64_t)>);
template void CudaEngineT<TM_NS::CudaEngineImpl>::clear_halo();
template void CudaEngineT<TM_NS::CudaEngineImpl>::set_halo_allreduce(std::function<void(uintptr_t, int64_t)>, bool);
template int64_t CudaEngineT<TM_NS::CudaEngineImpl>::halo_width() const;
template void CudaEngineT<TM_NS::CudaEngineImpl>::set_cell_list(int64_t, int64_t, uintptr_t, uintptr_t, uintptr_t,
                                                                uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                                                                int64_t, double, bool, uintptr_t);

}  // namespace turbomace
