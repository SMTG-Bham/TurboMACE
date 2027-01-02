// CUDA engine, convolution: the generic conv kernels and the NVRTC-specialised receiver, forward and sender
// kernels (gen_recv_src, gen_fwd_kernel, gen_send_kernel; see cuda_engine_impl.cuh).

// The float-feature CUDA wrapper defines TM_REAL before including this file.
#if defined(TM_REAL) && defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__HIP__)
#define TM_BASIS_LOC_CUDA
#endif

#include "cuda_conv_launch.hpp"
#include "cuda_engine_impl.cuh"
#include "cg_reuse.hpp"
#include "conv_lean.hpp"
#include "turbomace/cuda_preload.hpp"

#include <cfenv>
#include <cstring>
#include <limits>

namespace turbomace {
namespace TM_NS {
const int32_t* linear_projection_columns(const COp& op);
namespace {

// ============================================================================ kernels
// Fused conv sender pass: flag[0] stays nonzero when every edge e = s->n has exactly one edge
// n->s with the exactly negated vector in row s (a full, symmetric neighbour list)
__global__ void k_sym_check(int64_t E, const int64_t* __restrict__ row_ptr, const int32_t* __restrict__ snd,
                            const int32_t* __restrict__ rcv, const double* __restrict__ vec, int* flag) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  const int32_t s = snd[e], n = rcv[e];
  const double x = vec[3 * e], y = vec[3 * e + 1], z = vec[3 * e + 2];
  int hits = 0;
  for (int64_t q = row_ptr[s]; q < row_ptr[s + 1]; ++q)
    hits += (snd[q] == n && vec[3 * q] == -x && vec[3 * q + 1] == -y && vec[3 * q + 2] == -z) ? 1 : 0;
  if (hits != 1) *flag = 0;
}
// dE/dH += the J receiver-chunk partials of the fused pass, in chunk order (deterministic)
__global__ void k_add_parts(int64_t n, int J, const fp* __restrict__ parts, fp* __restrict__ GH, const int* flag) {
  if (!*flag) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  fp v = 0;
  for (int j = 0; j < J; ++j) v += parts[int64_t(j) * n + i];
  GH[i] += v;
}

// Per-edge spline location (TM_CONV_LOC, W3): each edge's table row index (-1: beyond the cutoff) and (t, 1/h), the
// same arithmetic as DeviceSpline::locate, for the NVRTC conv passes. One warp per receiver of the view; lq/lt are
// indexed by the global edge id (based so the view's first edge is element 0).
using fp2 = std::conditional_t<std::is_same_v<fp, float>, float2, double2>;
//
// With ord (TM_CONV_ORDER) it also writes the forward's records: position p of the receiver's list holds its edges in
// table-row order (stable; past the cutoff last), ord[p] the edge, ord[p + os] its sender, ord[p + 2 os] its row, and
// ot[p] its (t, 1/h). Consecutive edges of a warp then read neighbouring rows of the table (cache lines and L2 shared
// between edges instead of one row per edge spread over the table). Receivers with more than kOrderMax edges keep the
// list order.
constexpr int kOrderMax = 256;
#ifdef TM_BASIS_LOC_CUDA
__device__ __forceinline__ void locate_rows(int64_t N, DSpline sp, RowRange rows,
                           const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                           const int32_t* __restrict__ species_r, const double* __restrict__ r,
                           int32_t* __restrict__ lq, fp2* __restrict__ lt, int32_t* __restrict__ ord, int64_t os,
                           fp2* __restrict__ ot, unsigned block) {
  __shared__ __align__(16) unsigned keys[4][kOrderMax];
  const int64_t n = (int64_t(block) * blockDim.x + threadIdx.x) >> 5;
#else  // TM_BASIS_LOC_CUDA
__global__ void __launch_bounds__(128) k_conv_loc(int64_t N, DSpline sp, RowRange rows,
                           const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                           const int32_t* __restrict__ species_r, const double* __restrict__ r,
                           int32_t* __restrict__ lq, fp2* __restrict__ lt, int32_t* __restrict__ ord, int64_t os,
                           fp2* __restrict__ ot) {
  __shared__ __align__(16) unsigned keys[4][kOrderMax];
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
#endif  // TM_BASIS_LOC_CUDA
  if (n >= N) return;
  const int lane = threadIdx.x & 31;
  const int tn = species_r[n];
  const int64_t b = rows.begin[n], d = rows.end[n] - b;
  unsigned* key = keys[(threadIdx.x >> 5) & 3];
  bool big = false;
  for (int64_t e = b + lane; e < b + d; e += 32) {
    long long q = -1;
    fp t = 0, ih = 0;
    if (!sp.locate_q(species[snd[e]], tn, r[e], q, t, ih)) q = -1;
    lq[e] = int32_t(q);
    lt[e] = fp2{t, ih};
    if (ord && d <= kOrderMax)  // (row, position) in one key: rows below 2^24 - 1 (-1, past the cutoff: last)
      key[e - b] = (q < 0 ? 0xffffffu : unsigned(min(q, 0xffffffLL))) << 8 | unsigned(e - b);
    big |= q >= 0xffffffLL;
  }
  if (!ord) return;
  // rank of each edge among the receiver's by key: the warp's lanes over their edges, 4 keys per shared load (padded
  // with keys above every edge's); long lists and rows past 2^24 keep the list order
  const bool sorted = d <= kOrderMax && !__any_sync(0xffffffffu, big);
  if (sorted) {
    for (int64_t i = d + lane; i < ((d + 3) & ~int64_t(3)); i += 32) key[i] = 0xffffffffu;
    __syncwarp();
  }
  const int d4 = int((d + 3) >> 2);
  const uint4* key4 = reinterpret_cast<const uint4*>(key);
  for (int64_t i = lane; i < d; i += 32) {
    int64_t x = i;
    if (sorted) {
      const unsigned ki = key[i];
      int rk = 0;
      for (int j = 0; j < d4; ++j) {
        const uint4 k4 = key4[j];
        rk += (k4.x < ki) + (k4.y < ki) + (k4.z < ki) + (k4.w < ki);
      }
      x = rk;
    }
    const int64_t e = b + i;
    ord[b + x] = int32_t(e);
    ord[b + x + os] = snd[e];
    ord[b + x + 2 * os] = lq[e];
    ot[b + x] = lt[e];
  }
}

#ifdef TM_BASIS_LOC_CUDA
__global__ void __launch_bounds__(128) k_conv_loc(int64_t N, DSpline sp, RowRange rows,
                           const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                           const int32_t* __restrict__ species_r, const double* __restrict__ r,
                           int32_t* __restrict__ lq, fp2* __restrict__ lt, int32_t* __restrict__ ord, int64_t os,
                           fp2* __restrict__ ot) {
  locate_rows(N, sp, rows, snd, species, species_r, r, lq, lt, ord, os, ot, blockIdx.x);
}

#endif  // TM_BASIS_LOC_CUDA
// ---------------------------------------------------------------- convolution
struct ConvDev {
  int n_ins, C;
  const int64_t *in_off, *out_off, *wcol;  // per instruction (per-node offsets)
  const int32_t *d1, *d2, *sh_off, *q0;   // q0: [n_ins+1] entry ranges
  const int32_t *eM, *em1, *em2;
  const fp* ecg;
  int n_out_blk;
  const int64_t *ob_off;  // out blocks: per-node offset
  const int32_t* ob_d;    // and 2l+1
  int64_t out_dim, in_dim;
  int n_in_blk;
  const int64_t* ib_off;
  const int32_t* ib_d;
  // Per-edge T[M,m1] = sum_m2 cg * Y[m2] (one entry t per (path, M, m1) with any nonzero CG).
  // Staged in shared memory once per edge and shared by all channels.
  int nT, nco, nci, slabs;  // output / input component counts, 32-channel slabs
  const int32_t *comp_ptr, *grp_k, *grp_t0, *grp_t1;  // forward: output comp -> groups (path, T range)
  const int64_t *ic_off, *oc_off;  // per component: per-node block offset
  const int32_t *ic_d, *ic_m, *oc_d, *oc_m;  // per component: block width (2l+1) and m
  int J = 1;  // backward receiver pass: blocks per node (edges are split round-robin)
  int dbg;  // TM_DBG_CONV timing experiments (results are wrong when set)
  const int32_t *tptr, *pm2;  // entry t sums pairs [tptr[t], tptr[t+1]): cg * Y[pm2]
  const fp* pcg;
  const int32_t *gk_ptr, *gM, *gt_ptr, *tm1;  // forward: groups (path, M) -> entries (m1)
  const int32_t *sk_ptr, *sm1, *sg_ptr, *sord_t, *sord_M;  // sender pass: groups (path, m1) -> (t, M)
};

// TM_HALO_OVERLAP: sender ids 0.. n-1, so a range of senders runs from the whole transpose
static __global__ void k_hx_iota(int64_t n, int32_t* p) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) p[i] = int32_t(i);
}

// Sender pass from the per-edge dE/dH rows the receiver pass wrote (TM_CONV_GHBUF): dE/dH[s] += the rows of s's
// edges in sender-list order (fixed order, no atomics). Block x = sender, threads over the row's nci * C values
// (each 4 consecutive values of one component when the row allows it). With lq (the per-edge spline rows,
// TM_CONV_LOC), edges past the cutoff (-1) are skipped: the receiver wrote no row for them (TM_CONV_GHSKIP; the
// test is uniform per block).
template <int V, bool Resume>
__global__ void k_conv_gh_sum(int64_t NH, int W, int C, const int32_t* __restrict__ snodes,
                              const int64_t* __restrict__ send_ptr, const int32_t* __restrict__ send_edges,
                              const int32_t* __restrict__ lq,
                              const fp* __restrict__ GE, const int64_t* __restrict__ ic_off,
                              const int32_t* __restrict__ ic_d, const int32_t* __restrict__ ic_m,
                              fp* __restrict__ GH) {
  const int k = (int(blockIdx.y) * blockDim.x + threadIdx.x) * V;
  if (k >= W) return;
  const int64_t b_ = blockIdx.x;
  const int64_t s = snodes ? int64_t(snodes[b_]) : b_;
  const int ic = k / C, u = k - ic * C;
  fp* dst = GH + NH * ic_off[ic] + (s * ic_d[ic] + ic_m[ic]) * int64_t(C) + u;
  fp acc[V];
#pragma unroll
  for (int v = 0; v < V; ++v) acc[v] = Resume ? dst[v] : fp(0);
  const int64_t q1 = send_ptr[b_ + 1];
#pragma unroll 4
  for (int64_t q = send_ptr[b_]; q < q1; ++q) {
    const int32_t e = send_edges[q];
    if (lq && lq[e] < 0) continue;  // past the cutoff: the receiver wrote no row (TM_CONV_GHSKIP)
    const fp* src = GE + int64_t(e) * W + k;
    if constexpr (V == 4 && sizeof(fp) == 4) {
      const float4 x = *reinterpret_cast<const float4*>(src);
      acc[0] += x.x; acc[1] += x.y; acc[2] += x.z; acc[3] += x.w;
    } else if constexpr (V == 2 && sizeof(fp) == 8) {
      const double2 x = *reinterpret_cast<const double2*>(src);
      acc[0] += x.x; acc[1] += x.y;
    } else {
#pragma unroll
      for (int v = 0; v < V; ++v) acc[v] += src[v];
    }
  }
#pragma unroll
  for (int v = 0; v < V; ++v) {
    if constexpr (Resume) dst[v] = acc[v];
    else dst[v] += acc[v];
  }
}

// Fixed-point receiver pass (ga_fixed, #766): dE/dH += h sh + l sl from the pass's integer sums (NaN where the pass
// flagged a contribution out of range or not finite)
__global__ void k_conv_gx_fin(int64_t n, const unsigned long long* __restrict__ GX, const int* __restrict__ flag,
                              fp* __restrict__ GH, double sh, double sl) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if constexpr (sizeof(fp) == 4) {
    GH[i] += *flag ? fp(NAN) : cuda_detail::Fixed32::value(GX[i]);
  } else {
    const ulonglong2 v = reinterpret_cast<const ulonglong2*>(GX)[i];
    const double x = double((long long)v.x) * sh + double((long long)v.y) * sl;
    GH[i] += *flag ? fp(NAN) : fp(x);
  }
}

__device__ __forceinline__ void conv_stage_T(const ConvDev& c, const fp* __restrict__ Ye,
                                             fp* __restrict__ Ts, int u, int B) {
  for (int t = u; t < c.nT; t += B) {
    fp a = 0;
    for (int p = c.tptr[t]; p < c.tptr[t + 1]; ++p) a += c.pcg[p] * Ye[c.pm2[p]];
    Ts[t] = a;
  }
}

// Weights come from the spline table, or (Wm != nullptr) from a materialised
// [E, wstride] edge value: feature-dependent radial weights of the Att block (gradient gWm), or the exact
// radial MLP (dWm = dW/dr, so the receiver pass adds dE/dr directly).


// Forward convolution. A block is (node n, 32-channel slab); lane = channel, warp = owner of a subset of
// the output components (cid % 4 == warp), so accumulators never conflict and live in a small shared array.
// Per edge the block cooperatively stages T[M,m1] (all threads), this slab's input components (warp w loads
// components w, w+4, ...) and the path weights (warp w evaluates paths w, w+4, ...). Barriers separate
// staging from consumption and prevent the next edge from overwriting the single-buffered inputs.
__global__ void k_conv_fwd(int64_t N, int64_t NH, ConvDev c, DSpline sp, WSrc ws,
                           RowRange rows,
                           const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                           const int32_t* __restrict__ species_r,
                           const double* __restrict__ r, const fp* __restrict__ Y, int nY,
                           const fp* __restrict__ H, fp* __restrict__ O) {
  extern __shared__ fp sm[];
  const int64_t n = blockIdx.x / c.slabs;
  const int slab = blockIdx.x % c.slabs;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, B = 128;
  const int C = c.C;
  const int u = slab * 32 + lane;
  const bool ok = u < C;
  const int nco = c.nco, nci = c.nci;
  fp* acc = sm;                         // [nco][32]
  fp* Tbuf = acc + nco * 32;            // [2][nT]
  fp* hs = Tbuf + 2 * c.nT;             // [nci][32]
  fp* wsm = hs + nci * 32;              // [n_ins][32]
  for (int i = tid; i < nco * 32; i += B) acc[i] = 0;
  int par = 0;
  for (int64_t e = rows.begin[n], last = rows.end[n]; e < last; ++e) {
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    const int64_t s = snd[e];
    if (!ws.Wm && !sp.locate(species[s], species_r[n], r[e], row, t, ih)) continue;  // uniform
    fp* Ts = Tbuf + par * c.nT;
    conv_stage_T(c, Y + e * nY, Ts, tid, B);
    if (ok) {
      for (int cc = wid; cc < nci; cc += 4)
        hs[cc * 32 + lane] = H[NH * c.ic_off[cc] + (s * c.ic_d[cc] + c.ic_m[cc]) * int64_t(C) + u];
#pragma unroll 2
      for (int k = wid; k < c.n_ins; k += 4)
        wsm[k * 32 + lane] = ws.Wm ? ws.Wm[e * ws.wstride + c.wcol[k] + u] : sp.val(row, t, c.wcol[k] + u);
    }
    __syncthreads();
    par ^= 1;
    for (int cid = wid; cid < nco; cid += 4) {
      fp a = 0;
      for (int g = c.comp_ptr[cid]; g < c.comp_ptr[cid + 1]; ++g) {
        fp o = 0;
        for (int q = c.grp_t0[g]; q < c.grp_t1[g]; ++q) o += Ts[q] * hs[c.tm1[q] * 32 + lane];
        a += wsm[c.grp_k[g] * 32 + lane] * o;
      }
      acc[cid * 32 + lane] += a;
    }
    __syncthreads();  // all warps must finish reading hs/wsm before the next edge stages them
  }
  if (ok) {
    for (int cid = wid; cid < nco; cid += 4)
      O[N * c.oc_off[cid] + (n * c.oc_d[cid] + c.oc_m[cid]) * int64_t(C) + u] = acc[cid * 32 + lane];
  }
}

// receiver pass of the backward: dE/dY[e] and dE/dr[e]
//
// Per edge, each channel thread accumulates its share of (gY[0..nY), gr) in its own shared-memory
// column (no per-thread local arrays), then the channel sum is a warp-shuffle reduction followed by
// a fixed-order sum over warps (one __syncthreads per edge; partials are fp-buffered).
// Compile unpacking separately to preserve the register footprint
// and launch width of the original generic path for ordinary tables.
template <int J, bool Packed = false>
__global__ void k_conv_bwd_recv(int64_t N, int64_t NH, ConvDev c, DSpline sp, WSrc ws,
                                RowRange rows,
                                const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                                const int32_t* __restrict__ species_r,
                                const double* __restrict__ r, const fp* __restrict__ Y, int nY,
                                const fp* __restrict__ H, const fp* __restrict__ GO,
                                fp* __restrict__ gY, fp* __restrict__ gr) {
  extern __shared__ fp sm[];  // [(nY+1) * B] per-thread columns, then [2][(nY+1) * nwarp] partials
  const int64_t n = blockIdx.x / J;
  const int chunk = blockIdx.x % J;
  const int u = threadIdx.x, B = blockDim.x;
  const int nw = B >> 5, lane = u & 31, wid = u >> 5;
  const int C = c.C;
  const int nv = nY + 1;
  fp* col = sm + u;  // col[k * B]
  fp* part = sm + size_t(nv) * B;
  int par = 0;
  for (int64_t e = rows.begin[n] + chunk, last = rows.end[n]; e < last; e += J) {
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    const int64_t s = snd[e];
    const bool active = ws.Wm ? true : sp.locate(species[s], species_r[n], r[e], row, t, ih);
    if (!active) continue;  // uniform across the block
    for (int k = 0; k < nv; ++k) col[k * B] = 0;
    fp grp = 0;
    // one pass when the block covers every channel (B >= C); narrower blocks (gen_rthreads) loop
    for (int uc = u; uc < C; uc += B) {
      const fp* Ye = Y + e * nY;
      for (int k = 0; k < c.n_ins; ++k) {
        const int64_t wc = c.wcol[k] + uc;
        const fp w = ws.Wm ? ws.Wm[e * ws.wstride + wc] : sp.val<Packed>(row, t, wc);
        const fp dw = ws.Wm ? (ws.dWm ? ws.dWm[e * ws.wstride + wc] : fp(0)) : sp.der<Packed>(row, t, ih, wc);
        const fp* hb = H + NH * c.in_off[k] + s * c.d1[k] * C + uc;
        const fp* gob = GO + N * c.out_off[k] + n * c.d2[k] * C + uc;
        fp gw = 0;
        for (int q = c.q0[k]; q < c.q0[k + 1]; ++q) {
          const fp hg = hb[int64_t(c.em1[q]) * C] * gob[int64_t(c.eM[q]) * C];
          const int m2 = c.sh_off[k] + c.em2[q];
          gw += c.ecg[q] * Ye[m2] * hg;
          col[m2 * B] += c.ecg[q] * hg * w;
        }
        if (ws.gWm) {  // thread-exclusive column
          fp* q = ws.gWm + e * ws.wstride + wc;
          if (ws.ovw) *q = gw;
          else *q += gw;
        }
        if (!ws.Wm || ws.dWm) grp += gw * dw;
      }
    }
    col[nY * B] = grp;
    fp* pp = part + par * (nv * nw);
    for (int k = 0; k < nv; ++k) {
      fp v = col[k * B];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (lane == 0) pp[k * nw + wid] = v;
    }
    __syncthreads();
    for (int k = u; k < nv; k += B) {
      fp v = 0;
      for (int w_ = 0; w_ < nw; ++w_) v += pp[k * nw + w_];
      if (k < nY) gY[e * nY + k] += v;
      else gr[e] += v;
    }
    par ^= 1;
  }
}

// sender pass of the backward: dE/dH (gather over edges grouped by sender)
__global__ void k_conv_bwd_send_blk(int64_t N, int64_t NH, int64_t n0, const int32_t* __restrict__ snodes,
                                ConvDev c, DSpline sp, WSrc ws,
                                const int64_t* __restrict__ send_ptr,
                                const int32_t* __restrict__ send_edges, int64_t sbase,
                                const int32_t* __restrict__ rcv, const int64_t* __restrict__ vrow,
                                const int32_t* __restrict__ species,
                                const double* __restrict__ r, const fp* __restrict__ Y, int nY,
                                const fp* __restrict__ GO, fp* __restrict__ GH) {
  extern __shared__ fp acc[];  // [in_dim] per node, then Ts[2][nT]
  fp* Tbuf = acc + c.in_dim;
  const int64_t b_ = blockIdx.x;
  const int64_t s = snodes ? snodes[b_] : b_;
  const int u = threadIdx.x, B = blockDim.x;
  const int C = c.C;
  for (int64_t k = u; k < c.in_dim; k += B) acc[k] = 0;
  int par = 0;
  for (int64_t q0 = send_ptr[b_]; q0 < send_ptr[b_ + 1]; ++q0) {
    const int64_t e = sbase + send_edges[q0];
    const int64_t n = rcv ? int64_t(rcv[e]) : n0 + csr_row(vrow, N, e);
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    if (!ws.Wm && !sp.locate(species[s], species[n], r[e], row, t, ih)) continue;  // uniform
    fp* Ts = Tbuf + par * c.nT;
    conv_stage_T(c, Y + e * nY, Ts, u, B);
    __syncthreads();
    par ^= 1;
    if (u < C) {
      for (int k = 0; k < c.n_ins; ++k) {
        const fp w = ws.Wm ? ws.Wm[e * ws.wstride + c.wcol[k] + u] : sp.val(row, t, c.wcol[k] + u);
        const fp* gob = GO + N * c.out_off[k] + (n - n0) * c.d2[k] * C + u;
        fp* gh = acc + c.in_off[k] + u;
        for (int g = c.sk_ptr[k]; g < c.sk_ptr[k + 1]; ++g) {
          fp o = 0;
          for (int q = c.sg_ptr[g]; q < c.sg_ptr[g + 1]; ++q)
            o += Ts[c.sord_t[q]] * gob[int64_t(c.sord_M[q]) * C];
          gh[int64_t(c.sm1[g]) * C] += w * o;
        }
      }
    }
  }
  __syncthreads();
  if (u < C) {
    for (int b = 0; b < c.n_in_blk; ++b) {
      const int64_t w_ = int64_t(c.ib_d[b]) * C;
      fp* dst = GH + NH * c.ib_off[b] + s * w_;
      for (int64_t k = u; k < w_; k += C) dst[k] += acc[c.ib_off[b] + k];
    }
  }
}

// sender pass of the backward: dE/dH (gather over edges grouped by sender).
// A block is (sender s, 32-channel slab); each warp takes every 4th edge of s and keeps its own
// accumulators; the 4 warp partials are summed in fixed order at the end (deterministic).
__global__ void k_conv_bwd_send(int64_t N, int64_t NH, int64_t n0, const int32_t* __restrict__ snodes,
                                ConvDev c, DSpline sp, WSrc ws,
                                const int64_t* __restrict__ send_ptr,
                                const int32_t* __restrict__ send_edges, int64_t sbase,
                                const int32_t* __restrict__ rcv, const int64_t* __restrict__ vrow,
                                const int32_t* __restrict__ species,
                                const double* __restrict__ r, const fp* __restrict__ Y, int nY,
                                const fp* __restrict__ GO, fp* __restrict__ GH) {
  extern __shared__ fp sm[];  // per warp: [2][nT] T, [n_ins][32] weights;  then partial acc [4][nci][32]
  const int64_t b_ = blockIdx.x / c.slabs;
  const int64_t s = snodes ? snodes[b_] : b_;
  const int slab = blockIdx.x % c.slabs;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int C = c.C, nci = c.nci;
  const int u = slab * 32 + lane;
  const bool ok = u < C;
  fp* wbase = sm + size_t(wid) * (2 * c.nT + size_t(c.n_ins) * 32);
  fp* wsm = wbase + 2 * c.nT;
  fp* part = sm + size_t(4) * (2 * c.nT + size_t(c.n_ins) * 32);  // [4][nci][32]
  fp* acc = part + size_t(wid) * nci * 32;
  for (int i = 0; i < nci; ++i) acc[i * 32 + lane] = 0;
  int par = 0;
  for (int64_t q0 = send_ptr[b_] + wid; q0 < send_ptr[b_ + 1]; q0 += 4) {
    const int64_t e = sbase + send_edges[q0];
    const int64_t n = rcv ? int64_t(rcv[e]) : n0 + csr_row(vrow, N, e);
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    if (!ws.Wm && !sp.locate(species[s], species[n], r[e], row, t, ih)) continue;
    fp* Ts = wbase + par * c.nT;
    conv_stage_T(c, Y + e * nY, Ts, lane, 32);
    if (ok)
      for (int k = 0; k < c.n_ins; ++k)
        wsm[k * 32 + lane] = ws.Wm ? ws.Wm[e * ws.wstride + c.wcol[k] + u] : sp.val(row, t, c.wcol[k] + u);
    __syncwarp();
    par ^= 1;
    if (ok) {
      for (int k = 0; k < c.n_ins; ++k) {
        const fp w = wsm[k * 32 + lane];
        const fp* gob = GO + N * c.out_off[k] + (n - n0) * c.d2[k] * C + u;
        fp* gh = acc + (c.in_off[k] / C) * 32 + lane;
#pragma unroll 2
        for (int g = c.sk_ptr[k]; g < c.sk_ptr[k + 1]; ++g) {
          fp o = 0;
#pragma unroll 4
          for (int q = c.sg_ptr[g]; q < c.sg_ptr[g + 1]; ++q)
            o += Ts[c.sord_t[q]] * gob[int64_t(c.sord_M[q]) * C];
          gh[int64_t(c.sm1[g]) * 32] += w * o;
        }
      }
    }
  }
  __syncthreads();
  if (ok) {
    for (int cc = wid; cc < nci; cc += 4) {
      fp v = 0;
      for (int w_ = 0; w_ < 4; ++w_) v += part[(w_ * nci + cc) * 32 + lane];
      GH[NH * c.ic_off[cc] + (s * c.ic_d[cc] + c.ic_m[cc]) * int64_t(C) + u] += v;
    }
  }
}

// First-call check for the 64-channel hidden basis. Keep the host check's
// held-out rows, coefficient order, double accumulation and fp
// rounding. The inference table itself still uses k_basis_table below.
// Use the host target's usual contraction policy for the check.
template <bool Fuse>
__device__ double basis_accumulate(double v, double x, double y) {
  if constexpr (Fuse) return __fma_rn(x, y, v);
  return __dadd_rn(v, __dmul_rn(x, y));
}

template <bool Fuse>
__global__ void k_basis_check_project(DSpline sp, int lo, int stride, const double* W, double* projected) {
  const int k = threadIdx.x;
  const int64_t q = int64_t(blockIdx.x) * stride + stride / 2;
  const fp* row = sp.table + q * 4 * sp.n_out;
  double v[4] = {};
  for (int c = 0; c < 512; ++c) {
    fp f[4];
    sp.coef(row, lo + c, f[0], f[1], f[2], f[3]);
    const double w = W[c * 64 + k];
    for (int i = 0; i < 4; ++i) v[i] = basis_accumulate<Fuse>(v[i], w, double(f[i]));
  }
  for (int i = 0; i < 4; ++i) projected[(blockIdx.x * 4 + i) * 64 + k] = double(fp(v[i]));
}

template <bool Fuse>
__global__ void k_basis_check_error(DSpline sp, int lo, int stride, int count, const double* X,
                                    const double* projected, double* errors) {
  const int j = blockIdx.x, lane = threadIdx.x;
  double peak = 0., err = 0.;
  for (int r = lane; r < count; r += 128) {
    const int64_t q = int64_t(r) * stride + stride / 2;
    fp f[4];
    sp.coef(sp.table + q * 4 * sp.n_out, lo + j, f[0], f[1], f[2], f[3]);
    double v[4] = {};
    for (int k = 0; k < 64; ++k) {
      const double w = double(fp(X[k * 512 + j]));
      for (int i = 0; i < 4; ++i)
        v[i] = basis_accumulate<Fuse>(v[i], w, projected[(r * 4 + i) * 64 + k]);
    }
    for (int i = 0; i < 4; ++i) {
      const double x = double(f[i]);
      peak = fmax(peak, fabs(x));
      err = fmax(err, fabs(v[i] - x));
    }
  }
  __shared__ double peaks[128], errs[128];
  peaks[lane] = peak;
  errs[lane] = err;
  __syncthreads();
  for (int n = 64; n; n /= 2) {
    if (lane < n) {
      peaks[lane] = fmax(peaks[lane], peaks[lane + n]);
      errs[lane] = fmax(errs[lane], errs[lane + n]);
    }
    __syncthreads();
  }
  if (!lane) errors[j] = peaks[0] > 0. ? errs[0] / peaks[0] : 0.;
}


// ---------------------------------------------------------------- first layer through a radial basis (TM_CONV_BASIS)
// A first conv whose input is a per-species constant (embedding -> linear, scalars only) reads K spline columns
// cols[k] that span all its weight columns (column lo + j = sum_k X[k][j] col_k, see CConv::basis_prepare). Per
// receiver n and sender species z the edges are summed once into P = sum col_k(r) Y_lm(r); the conv output and its
// gradient are then dense products with Q[z][k][j] = cg X[k][j] h_z[channel of j] (one per path, in one launch: in
// fp32 plain FMAs, the backward on 3xTF32 tensor cores with TM_REX_TC=1, see basis_gemm). P is stored by harmonic
// block so that a path's rows are one matrix: row (l^2 N + n (2l + 1) + m), column
// z Kp + k, with K padded to Kp = 32 KPL (zero columns).
// The K columns are copied once into a compact table bt (row q of the radial table -> Kp columns, fp32 [Kp][4], fp64
// [2][Kp][2]), so that a warp's coefficient loads of 32 columns are one contiguous 512-byte span.
__device__ __forceinline__ int64_t basis_row(int64_t N, int64_t n, int lm) {
  int l = 0;
  while ((l + 1) * (l + 1) <= lm) ++l;  // (unrolled callers: folded at compile time)
  return int64_t(l * l) * N + n * (2 * l + 1) + (lm - l * l);
}
template <class T>
__device__ __forceinline__ void basis_coef(const T* row, int Kp, int k, T& a, T& b, T& c, T& d) {
  if constexpr (sizeof(T) == sizeof(float)) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(row) + k);
    a = v.x; b = v.y; c = v.z; d = v.w;
  } else {
    const double2 v0 = __ldg(reinterpret_cast<const double2*>(row) + k);
    const double2 v1 = __ldg(reinterpret_cast<const double2*>(row + 2 * Kp) + k);
    a = v0.x; b = v0.y; c = v1.x; d = v1.y;
  }
}
// Mixed precision (#746, TM_MX_H16=1; CConv::mx16_build): the fp32 table's rows ([n_out] float4 (a, b, c, d) about
// t = 0) into DeviceSpline::mxt's compact rows of `stride` floats, one warp per row: the cubic about the interval's
// midpoint s = t - 1/2 (in double, one rounding each), (a, b) as floats, (c, d) scaled by the power of two that puts
// the row's largest |value| in [2^14, 2^15) and rounded to fp16 (low half c, high half d), the unscale at [3 n_out],
// zeros to the row's end.
__device__ __forceinline__ unsigned mx_f2h(float f) {  // fp16 bits, round to nearest even (|f| < 65520 here)
  const unsigned x = __float_as_uint(f), sign = (x >> 16) & 0x8000u, ax = x & 0x7fffffffu;
  if (ax < 0x33000001u) return sign;  // at most half the smallest fp16 subnormal: zero
  const int e = int(ax >> 23);
  const unsigned m = (ax & 0x7fffffu) | 0x800000u;
  if (e < 113) {  // an fp16 subnormal, in units of 2^-24
    const int sh = 126 - e;
    unsigned r = m >> sh;
    const unsigned rem = m & ((1u << sh) - 1u), hf = 1u << (sh - 1);
    if (rem > hf || (rem == hf && (r & 1u))) ++r;
    return sign | r;
  }
  unsigned r = (unsigned(e - 112) << 10) | ((m >> 13) & 0x3ffu);
  const unsigned rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
  return sign | r;
}
__global__ void k_mx16(int64_t rows, int64_t n_out, int64_t pitch, int64_t stride,
                       const float4* __restrict__ src, float* __restrict__ dst) {
  const int64_t q = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = int(threadIdx.x & 31);
  if (q >= rows) return;
  const float4* sr = src + q * pitch;
  float* row = dst + q * stride;
  float m = 0.f;
  for (int64_t c = lane; c < n_out; c += 32) {
    const float4 v = sr[c];
    m = fmaxf(m, fmaxf(fabsf(float(double(v.z) + 1.5 * double(v.w))), fabsf(v.w)));
  }
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  int ex = 0;
  if (m > 0.f) frexpf(m, &ex);  // m in [2^(ex - 1), 2^ex)
  const int sh = m > 0.f ? min(max(15 - ex, -100), 125) : 0;
  const double sc = ldexp(1.0, sh);
  for (int64_t c = lane; c < n_out; c += 32) {
    const float4 v = sr[c];
    const double a = v.x, b = v.y, cc = v.z, d = v.w;
    reinterpret_cast<float2*>(row)[c] = make_float2(float(a + 0.5 * b + 0.25 * cc + 0.125 * d), float(b + cc + 0.75 * d));
    reinterpret_cast<unsigned*>(row + 2 * n_out)[c] =
        mx_f2h(float((cc + 1.5 * d) * sc)) | (mx_f2h(float(d * sc)) << 16);
  }
  for (int64_t k = 3 * n_out + lane; k < stride; k += 32) row[k] = k == 3 * n_out ? float(ldexp(1.0, -sh)) : 0.f;
}
// Half-size rows for the forward convolution (CConv::pack_build): each half interval of the fp32 table as a quadratic
// about its middle, whose value is within the table's tolerance. A record holds the value as a float and, in one word,
// 20 bits of the slope and 12 of the curvature. Columns are scaled to [-1, 1] by powers of two, and slope and curvature
// by the largest of their row. Rows are `stride` floats: [ncol] records, then the two scales. The kernels' pk_w
// (gen_prelude) decodes w = a + (1 + slope / 2^23) kb + (1 + curvature / 2^23) kc + kk.
__global__ void k_pack_scale(int64_t rows, int64_t ncol, int64_t pitch, const float4* __restrict__ src,
                             const unsigned char* __restrict__ used, float* __restrict__ unscale, float* __restrict__ top) {
  const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  float m = 0.f;
  for (int64_t q = 0; q < rows; ++q) {
    const float4 v = src[q * pitch + c];
    if (used[q]) m = fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.x + v.y + v.z + v.w)));
  }
  int ex = 0;
  if (m > 0.f) frexpf(m, &ex);  // m in [2^(ex - 1), 2^ex)
  unscale[c] = ldexpf(1.f, ex);
  top[c] = m > 0.f ? ldexpf(m, -ex) : 1.f;
}
__global__ void k_pack_rows(int64_t rows, int64_t ncol, int64_t pitch, int64_t stride, const float4* __restrict__ src,
                            const unsigned char* __restrict__ used, const float* __restrict__ unscale, const float* __restrict__ top,
                            float* __restrict__ dst, float* __restrict__ worst) {
  const int64_t h = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5, q = h >> 1;
  const int lane = int(threadIdx.x & 31);
  if (q >= rows) return;
  const float4* sr = src + q * pitch;
  float* row = dst + h * stride;
  const double tm = h & 1 ? 0.75 : 0.25;
  // the cubic in x = 2 (t - tm), with x^3 replaced by 3/16 x, which is never more than 1/32 away
  auto fit = [&](int64_t c, double& a, double& b, double& cc) {
    const float4 v = sr[c];
    const double s = 1. / unscale[c], d = v.w;
    a = s * (v.x + tm * (v.y + tm * (v.z + tm * d)));
    b = s * (0.5 * (v.y + tm * (2. * v.z + 3. * tm * d)) + 3. / 128. * d);
    cc = s * 0.25 * (v.z + 3. * tm * d);
  };
  float mb = 0.f, mc = 0.f;
  for (int64_t c = lane; c < ncol; c += 32) {
    double a, b, cc;
    fit(c, a, b, cc);
    mb = fmaxf(mb, float(fabs(b)));
    mc = fmaxf(mc, float(fabs(cc)));
  }
  for (int o = 16; o > 0; o >>= 1) {
    mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o));
    mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, o));
  }
  const float sb = mb > 1e-30f ? mb * 1.0001f : 1e-30f, sc = mc > 1e-30f ? mc * 1.001f : 1e-30f;
  float err = 0.f;
  for (int64_t c = lane; c < ncol; c += 32) {
    double a, b, cc;
    fit(c, a, b, cc);
    const unsigned ic = unsigned(fmin(fmax(floor((cc / sc + 1.) * 2048. + 0.5), 0.), 4095.));
    const double left = cc - sc * (double(ic) / 2048. - 1.);
    // the kernel reads the slope with the three highest bits of the curvature behind it
    const double want = (b / sb + 1.) * 4194304. - double(ic >> 9);
    const unsigned ib = unsigned(fmin(fmax(floor(want / 8. + 0.5), 0.), 1048575.));
    const float2 rec = make_float2(float(a + left / 12.), __uint_as_float(ib << 12 | ic));
    reinterpret_cast<float2*>(row)[c] = rec;
    if (!used[q]) continue;
    const float4 v = sr[c];
    for (int k = 0; k <= 4; ++k) {
      const float x = 0.25f * k - 0.5f, kb = x * (2.f * sb), kc = x * x * (4096.f * sc);
      const double t = tm + 0.5 * x, w = v.x + t * (v.y + t * (v.z + t * double(v.w)));
      const float got = rec.x + cuda_detail::pack_tail(__float_as_uint(rec.y), kb, kc, cuda_detail::pack_offset(kb, kc));
      const float e = float(fabs(double(got) - w / unscale[c])) / top[c];
      err = fmaxf(err, e < 3e38f ? e : 3e38f);
    }
  }
  for (int64_t k = 2 * ncol + lane; k < stride; k += 32)
    row[k] = k == 2 * ncol ? 2.f * sb : k == 2 * ncol + 1 ? 4096.f * sc : 0.f;
  for (int o = 16; o > 0; o >>= 1) err = fmaxf(err, __shfl_xor_sync(0xffffffffu, err, o));
  if (lane == 0) atomicMax(reinterpret_cast<int*>(worst), __float_as_int(err));  // (not negative: in order as integers)
}
#if !defined(__HIPCC__)
// Mark a padded row interval for each edge at setup. Subsequent calls must
// check every active edge, including after deformation or a list rebuild.
template<bool Mark>
__global__ void k_projection_coverage(int64_t N, DSpline sp,RowRange rows,const int* snd,
  const int* zs,const int* zr,const double* r,int nr,int* flags,double pad) {
  int n=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
  if(n>=N)return;
  int i=zr[n];
  for(int64_t e=rows.begin[n]+(threadIdx.x&31),last=rows.end[n];e<last;e+=32) {
    int j=zs[snd[e]];
    double d=r[e];
    if(!isfinite(d)||d<0){atomicExch(flags+nr+1,1);continue;}
    long long a,b;fp t,u;
    if constexpr(Mark) {
      if(!sp.locate_q(j,i,fmax(0.,d-pad),a,t,u))continue;
      if(!sp.locate_q(j,i,fmin(sp.r_cut-1.e-12,d+pad),b,t,u)||a<0||b<a||b>=nr) {
        atomicExch(flags+nr+1,1);continue;
      }
      atomicAdd(flags+a,1);
      atomicAdd(flags+b+1,-1);
    }else{
      if(sp.locate_q(j,i,d,a,t,u)&&(a<0||a>=nr||flags[a]==0))atomicExch(flags+nr+1,1);
    }
  }
}

// Device column-pivoted Gram-Schmidt, followed by direct
// Bernstein enclosure of both the value and derivative relative to the
// actual table. Each unordered element pair owns one 32-dimensional map.
__device__ __forceinline__ double projection_warp_sum(double x) {
  for (int d=16;d;d>>=1) x+=__shfl_xor_sync(0xffffffffu,x,d);
  return x;
}
__global__ void k_projection_samples(int count,const int* active,const double* ih,const double* bt,double* work){
  int i=(blockIdx.x*blockDim.x+threadIdx.x);
  if(i>=count*64)return;
  int p=i>>6,k=i&63,q=active[p];
  const double2 v=reinterpret_cast<const double2*>(bt+q*256)[k];
  work[p*128+k]=v.x;
  work[p*128+64+k]=v.y*(ih[p]*.1);
}
__global__ void k_pair_qr(const int* offsets,double* work,double* Q){
  constexpr int W=16;
  const int lane=threadIdx.x&31,w=threadIdx.x>>5;
  const int pair=blockIdx.x,first=2*offsets[pair],last=2*offsets[pair+1];
  __shared__ double u[32][64], n[W];
  __shared__ int pivot[W];
  for(int k=0;k<32;++k){
    double best=-1;
    int arg=first;
    double ux=0,uy=0;
    if(k){ux=u[k-1][lane];uy=u[k-1][lane+32];}
    for(int i=first+w;i<last;i+=W){
      double* a=work+i*64;
      double x=a[lane],y=a[lane+32];
      if(k){
        const double dot=projection_warp_sum(x*ux+y*uy);
        x-=ux*dot;y-=uy*dot;
        a[lane]=x;a[lane+32]=y;
      }
      const double m=projection_warp_sum(x*x+y*y);
      if(m>best){best=m;arg=i;}
    }
    if(!lane){n[w]=best;pivot[w]=arg;}
    __syncthreads();
    if(!w){
      int j=0;
      for(int i=1;i<W;++i)if(n[i]>n[j])j=i;
      const double* a=work+pivot[j]*64;
      double x=a[lane],y=a[lane+32];
      for(int l=0;l<k;++l){
        const double v=u[l][lane],z=u[l][lane+32];
        const double dot=projection_warp_sum(x*v+y*z);
        x-=v*dot;y-=z*dot;
      }
      const double len=projection_warp_sum(x*x+y*y);
      const double inv=(len>1.e-44 && isfinite(len))?1./sqrt(len):0.;
      u[k][lane]=x*inv;u[k][lane+32]=y*inv;
      Q[(pair*32+k)*64+lane]=x*inv;Q[(pair*32+k)*64+lane+32]=y*inv;
    }
    __syncthreads();
  }
}
__global__ void k_project_columns(int count,const int* active,const int* owner,const double* Q,
                                const double* bt,double* reduced) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=count*128)return;
  const int item=p>>7,q=active[item],k=(p>>2)&31,j=p&3;
  const double* u=Q+(owner[item]*32+k)*64;
  const double* a=bt+q*256+(j>>1)*128+(j&1);
  double sum=0;
  #pragma unroll 4
  for(int l=0;l<64;++l)sum+=a[l*2]*u[l];
  reduced[q*128+(j>>1)*64+2*k+(j&1)]=sum;
}
__global__ void k_project_readout(int pairs,const int* map,const double* Q,const double* X,double* R) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=pairs*32*512)return;
  const int j=p&511,k=(p>>9)&31,pair=map[p>>14];
  const double* u=Q+(pair*32+k)*64;
  double sum=0;
  #pragma unroll 4
  for(int i=0;i<64;++i)sum+=u[i]*X[i*512+j];
  R[p]=sum;
}
__global__ void k_projection_residual(DSpline sp,int lo,const int* active,const int* owners,const double* ih,
                        const double* scale,const double* bt,const double* R,double* err) {
  const int p=blockIdx.x,q=active[p],j=threadIdx.x,owner=owners[p];
  const double* row=reinterpret_cast<const double*>(sp.table)+q*sp.n_out*4;
  const double* b=bt+q*128;
  const double* x=R+owner*32*512;
  double a=0,c=0,d=0,e=0;
  #pragma unroll 4
  for(int k=0;k<32;++k){
    const double w=x[512*k+j];
    a+=b[2*k]*w;c+=b[2*k+1]*w;d+=b[64+2*k]*w;e+=b[65+2*k]*w;
  }
  const int col=2*(j+lo);
  a-=row[col];c-=row[col+1];d-=row[col+sp.cdoff];e-=row[col+sp.cdoff+1];
  const double value=fmax(fmax(fabs(a),fabs(a+c/3)),fmax(fabs(a+(2*c+d)/3),fabs(a+c+d+e)));
  const double derivative=fmax(fabs(c),fmax(fabs(c+d),fabs(c+2*d+3*e)))*ih[p]*.1;
  const double residue=fmax(value,derivative)/scale[j];
  double v=isfinite(a)&&isfinite(c)&&isfinite(d)&&isfinite(e)&&isfinite(residue)?residue:INFINITY;
  for(int h=16;h;h>>=1)v=fmax(v,__shfl_xor_sync(0xffffffffu,v,h));
  if(!(j&31))atomicMax(reinterpret_cast<unsigned long long*>(err),static_cast<unsigned long long>(__double_as_longlong(v)));
}

#endif

// the compact table: rows x Kp basis functions b_k = sum_b Wb[b][k] col_{J_b} over nb columns J (fp64 sums, one
// rounding), from the radial table's layout (DeviceSpline::coef); zero past K
__global__ void k_basis_table(int64_t rows, int64_t n_out, int K, int Kp, int nb, int cstride, long long cdoff,
                              const fp* __restrict__ tab, const int32_t* __restrict__ cols,
                              const double* __restrict__ Wb, fp* __restrict__ bt) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * Kp) return;
  const int64_t q = i / Kp;
  const int k = int(i - q * Kp);
  double v[4] = {0, 0, 0, 0};
  if (k < K) {
    const fp* row = tab + q * 4 * n_out;
    for (int b = 0; b < nb; ++b) {  // (the Gram-Schmidt basis: Wb upper triangular, the rest zero)
      const int64_t c = cols[b];
      const double w = Wb[int64_t(b) * K + k];
      for (int j = 0; j < 4; ++j)
        v[j] += w * double(sizeof(fp) == sizeof(float) ? row[c * 4 + j]
                                                       : (j < 2 ? row[c * cstride + j] : row[c * cstride + cdoff + j - 2]));
    }
  }
  fp* o = bt + q * 4 * Kp;
  if (sizeof(fp) == sizeof(float)) {
    for (int j = 0; j < 4; ++j) o[k * 4 + j] = fp(v[j]);
  } else {
    o[2 * k] = fp(v[0]); o[2 * k + 1] = fp(v[1]); o[2 * Kp + 2 * k] = fp(v[2]); o[2 * Kp + 2 * k + 1] = fp(v[3]);
  }
}
// One warp per (receiver n, sender species z), w = n Z + z. The warp scans n's edges 32 at a time: each lane tests
// one edge (sender species z, inside the cutoff), and the matching edges are packed, in edge order, into the warp's
// staging slots (table row, t, 1/h, edge id, Y); with the edges grouped by element (TM_CONV_BASIS_SEG,
// basis_stage_seg) it reads only its own group's, 32 at a time. The warp then walks the staged edges: lane owns columns
// lane + 32 j. Each edge has one receiver and one sender species, so exactly one warp handles it.
template <int nY, bool Stripe = false>
struct BasisStage {
  // The striped reverse pass reads one row per lane in sph_dvec_g. One extra 16-byte vector
  // keeps 16-byte alignment while spreading the 16-harmonic rows over more shared banks.
  static constexpr int nYp = ((nY + 3) & ~3) + (Stripe ? 16 / int(sizeof(fp)) : 0);
  fp Y[32][nYp];
  long long q[32];  // offset of the edge's compact-table row
  fp t[32], ih[32];
  int64_t e[32];
};
// The cache uses the original edge order. A negative row still denotes an inactive skin edge.
// For a full view sorted by species, cut1 and cut2 are the ends of the first two live ranges.
struct BasisLoc {
  const int32_t* q;
  const fp2* t;
  int cut1, cut2;
};
template <int nY, bool Pad, bool Single = false, bool Cached = false>
__device__ __forceinline__ int basis_stage(BasisStage<nY, Pad>& S, int lane, int64_t e0, int64_t e1, int z, int zr,
                                           int Kp, const DSpline& sp, const int32_t* __restrict__ snd,
                                           const int32_t* __restrict__ species, const double* __restrict__ r,
                                           const fp* __restrict__ Y, const int32_t* __restrict__ zmap,
                                           BasisLoc loc = {}, int stride = 1) {
  const int64_t e = e0 + (Cached ? lane * stride : lane);
  bool m = false;
  long long q = 0;
  fp t = 0, ih = 0;
  if (e < e1) {
    if constexpr (Cached) {
      const int s = snd[e];
      const auto ti = loc.t[e];
      q = loc.q[e];
      t = ti.x;
      ih = ti.y;
      m = q >= 0 && (int(s >= loc.cut1) + int(s >= loc.cut2) == z);
    } else {
      const int32_t zs = Single ? zr : species[snd[e]];
      if (Single || zmap[zs] == z) m = sp.locate_q(zs, zr, r[e], q, t, ih);
    }
  }
  const unsigned mask = __ballot_sync(0xffffffffu, m);
  if (m) {
    const int s = __popc(mask & ((1u << lane) - 1u));
    S.q[s] = q * 4 * Kp;
    S.t[s] = t;
    S.ih[s] = ih;
    S.e[s] = e;
    using V = std::conditional_t<sizeof(fp) == sizeof(float), float4, double2>;
    constexpr int VW = int(sizeof(V) / sizeof(fp));
    if constexpr (nY % VW == 0) {  // (rows of nY values stay 16-byte aligned)
      const V* src = reinterpret_cast<const V*>(Y + e * nY);
      V* dst = reinterpret_cast<V*>(&S.Y[s][0]);
#pragma unroll
      for (int v = 0; v < nY / VW; ++v) dst[v] = src[v];
    } else {
#pragma unroll
      for (int l = 0; l < nY; ++l) S.Y[s][l] = Y[e * nY + l];
    }
  }
  __syncwarp();
  return __popc(mask);
}
// TM_CONV_BASIS_SEG (#746): the same staging from the receiver's edges grouped by sender element (k_basis_seg):
// positions [p0, p1) of perm are edges of element zs inside the cutoff, in edge order, so every lane's edge is
// staged (no scan of the other elements' edges, no skin edges) and slot s holds the same edge as basis_stage's.
template <int nY, bool Stripe>
__device__ __forceinline__ int basis_stage_seg(BasisStage<nY, Stripe>& S, int lane, int64_t p0, int64_t p1, int zs, int zr,
                                               int Kp, const DSpline& sp, const int32_t* __restrict__ perm,
                                               const double* __restrict__ r, const fp* __restrict__ Y) {
  if (p0 + lane < p1) {
    const int64_t e = perm[p0 + lane];
#ifdef TM_BASIS_SM100_F32
    // Start moving the aligned harmonic row while looking up the radial interval.
    if constexpr (Stripe && nY == 16 && sizeof(fp) == 4) {
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const unsigned dst = unsigned(__cvta_generic_to_shared(&S.Y[lane][4 * v]));
        const fp* src = Y + 16 * e + 4 * v;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
      }
      asm volatile("cp.async.commit_group;");
    }
#endif
    long long q = 0;
    fp t = 0, ih = 0;
    sp.locate_q(zs, zr, r[e], q, t, ih);  // (true: k_basis_seg kept only edges inside the cutoff)
    S.q[lane] = q * 4 * Kp;
    S.t[lane] = t;
    S.ih[lane] = ih;
    S.e[lane] = e;
    using V = std::conditional_t<sizeof(fp) == sizeof(float), float4, double2>;
    constexpr int VW = int(sizeof(V) / sizeof(fp));
#ifdef TM_BASIS_SM100_F32
    if constexpr (Stripe && nY == 16 && sizeof(fp) == 4) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    } else
#endif
    if constexpr (nY % VW == 0) {
      const V* src = reinterpret_cast<const V*>(Y + e * nY);
      V* dst = reinterpret_cast<V*>(&S.Y[lane][0]);
#pragma unroll
      for (int v = 0; v < nY / VW; ++v) dst[v] = src[v];
    } else {
#pragma unroll
      for (int l = 0; l < nY; ++l) S.Y[lane][l] = Y[e * nY + l];
    }
  }
  __syncwarp();
  return p1 - p0 < 32 ? int(p1 - p0) : 32;
}
// One warp per receiver n: its edges inside the cutoff grouped by sender element (present index z), in edge order
// within each, into perm[row_ptr[n] ...]; seg[n (Z + 1) + z] is element z's first position, seg[n (Z + 1) + Z] the
// end. Two passes over the edges (count, then place); lane z holds element z's count, then its next position.
__global__ void k_basis_seg(int64_t N, int Z, DSpline sp, RowRange rows,
                            const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                            const int32_t* __restrict__ species_r, const double* __restrict__ r,
                            const int32_t* __restrict__ zmap, int32_t* __restrict__ seg, int32_t* __restrict__ perm) {
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (n >= N) return;  // (whole warps)
  const int zr = species_r[n];
  const int64_t e0 = rows.begin[n], e1 = rows.end[n];
  auto elem = [&](int64_t e) -> int {  // e's sender element (present index), -1 past the end or outside the cutoff
    if (e >= e1) return -1;
    const int32_t zs = species[snd[e]];
    long long q;
    fp t, ih;
    return sp.locate_q(zs, zr, r[e], q, t, ih) ? zmap[zs] : -1;
  };
  int cnt = 0;
  for (int64_t b = e0; b < e1; b += 32) {
    const int z = elem(b + lane);
    for (int y = 0; y < Z; ++y) {
      const unsigned m = __ballot_sync(0xffffffffu, z == y);
      if (lane == y) cnt += __popc(m);
    }
  }
  int incl = cnt;  // (lanes Z and up: 0, so lane Z's position is the end)
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  int pos = int(e0) + incl - cnt;
  if (lane <= Z) seg[n * (Z + 1) + lane] = pos;
  for (int64_t b = e0; b < e1; b += 32) {
    const int z = elem(b + lane);
    for (int y = 0; y < Z; ++y) {
      const unsigned m = __ballot_sync(0xffffffffu, z == y);
      const int at = __shfl_sync(0xffffffffu, pos, y);
      if (z == y) perm[at + __popc(m & ((1u << lane) - 1u))] = int32_t(b + lane);
      if (lane == y) pos += __popc(m);
    }
  }
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && __CUDACC_VER_MAJOR__ >= 13
// Two independent fp32 harmonic accumulators for the same basis coefficient.
// Each keeps the scalar FMA order, including the radial derivative's dot product below.
__device__ __forceinline__ void basis_fma_pair(float& x, float& y, float a, float b, float c) {
  asm("{ .reg .b64 p, q, r; mov.b64 p, {%2,%2}; mov.b64 q, {%3,%4}; mov.b64 r, {%0,%1}; "
      "fma.rn.f32x2 r, p, q, r; mov.b64 {%0,%1}, r; }"
      : "+f"(x), "+f"(y) : "f"(a), "f"(b), "f"(c));
}
#endif
// On B200 keep the two 16-harmonic paths at seven blocks per SM.
// The grouped forward loop needs less unrolling to fit its 32 accumulators
// alongside the spline lookup. Apply the same occupancy bound in reverse.
// Lane owns columns lane + 32 j (j < KPL) and sums col_k(r) Y_l over the staged edges, in edge order.
#ifdef TM_BASIS_LOC_CUDA
template <int nY, int KPL, bool SEG, bool Stripe, bool Single>
__device__ __forceinline__ void basis_rows(int64_t N, int Z, DSpline sp, RowRange rows,
                                                   const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                                                   const int32_t* __restrict__ species_r, const double* __restrict__ r,
                                                   const fp* __restrict__ Y, const int32_t* __restrict__ zmap,
                                                   const fp* __restrict__ bt, int Kp, fp* __restrict__ P,
                                                   const int32_t* __restrict__ seg, const int32_t* __restrict__ perm,
                                                   const int32_t* __restrict__ zel) {
#else  // TM_BASIS_LOC_CUDA
template <int nY, int KPL, bool SEG, bool Stripe = false, bool Single = false>
#ifdef TM_BASIS_SM100_F32
__global__ void __launch_bounds__(128, (nY == 16 && KPL == 2 && (Stripe || Single) ? 7 : 1))
#else
__global__ void __launch_bounds__(128)
#endif
k_basis_fwd(int64_t N, int Z, DSpline sp, RowRange rows,
                                                   const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                                                   const int32_t* __restrict__ species_r, const double* __restrict__ r,
                                                   const fp* __restrict__ Y, const int32_t* __restrict__ zmap,
                                                   const fp* __restrict__ bt, int Kp, fp* __restrict__ P,
                                                   const int32_t* __restrict__ seg, const int32_t* __restrict__ perm,
                                                   const int32_t* __restrict__ zel) {
#endif  // TM_BASIS_LOC_CUDA
  __shared__ __align__(16) BasisStage<nY, Stripe> stage[4];
  const int64_t w = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (w >= (Stripe ? N : N * Z)) return;  // (whole warps)
  auto& S = stage[threadIdx.x >> 5];
  const int64_t n = (Stripe || Single) ? w : w / Z;
  const int z = Stripe ? int(blockIdx.y) : int(w - n * Z);
  fp acc[KPL][nY];
#pragma unroll
  for (int j = 0; j < KPL; ++j)
#pragma unroll
    for (int l = 0; l < nY; ++l) acc[j][l] = fp(0);
  const int zr = species_r[n];
  // (SEG: positions of the grouped edges in perm, TM_CONV_BASIS_SEG; else n's edges, scanned for element z)
  const int64_t e1 = SEG ? seg[n * (Z + 1) + z + 1] : rows.end[n];
  const int zs = SEG ? zel[z] : 0;
  for (int64_t e0 = SEG ? seg[n * (Z + 1) + z] : rows.begin[n]; e0 < e1; e0 += 32) {
    int cnt;
    if constexpr (SEG) cnt = basis_stage_seg<nY>(S, lane, e0, e0 + 32 < e1 ? e0 + 32 : e1, zs, zr, Kp, sp, perm, r, Y);
    else cnt = basis_stage<nY, Stripe, Single>(S, lane, e0, e1, z, zr, Kp, sp, snd, species, r, Y, zmap);
#ifdef TM_BASIS_SM100_F32
#pragma unroll (Stripe ? 1 : 2)
#else
#pragma unroll 2
#endif
    for (int i = 0; i < cnt; ++i) {
      const fp* row = bt + S.q[i];
      const fp t = S.t[i];
      fp v[KPL];
#pragma unroll
      for (int j = 0; j < KPL; ++j) {
        fp a, b, c, d;
        basis_coef(row, Kp, lane + 32 * j, a, b, c, d);
        v[j] = a + t * (b + t * (c + t * d));
      }
#pragma unroll
      for (int l = 0; l < nY; ++l) {
        const fp y = S.Y[i][l];
#pragma unroll
        for (int j = 0; j < KPL; ++j) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && __CUDACC_VER_MAJOR__ >= 13
          if constexpr ((Stripe || Single) && nY == 16 && KPL == 2 && sizeof(fp) == 4) {
            if (l % 2 == 0) basis_fma_pair(acc[j][l], acc[j][l + 1], v[j], y, S.Y[i][l + 1]);
          } else
#endif
            acc[j][l] += v[j] * y;
        }
      }
    }
    __syncwarp();  // the slots are rewritten by the next chunk
  }
  const int64_t ZK = int64_t(Z) * Kp;
#pragma unroll
  for (int l = 0; l < nY; ++l)
#pragma unroll
    for (int j = 0; j < KPL; ++j) P[basis_row(N, n, l) * ZK + int64_t(z) * Kp + lane + 32 * j] = acc[j][l];
}
#ifdef TM_BASIS_LOC_CUDA
template <int nY, int KPL, bool SEG, bool Stripe = false, bool Single = false>
#ifdef TM_BASIS_SM100_F32
__global__ void __launch_bounds__(128, (nY == 16 && KPL == 2 && (Stripe || Single) ? 7 : 1))
#else
__global__ void __launch_bounds__(128)
#endif
k_basis_fwd(int64_t N, int Z, DSpline sp, RowRange rows,
                                                   const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                                                   const int32_t* __restrict__ species_r, const double* __restrict__ r,
                                                   const fp* __restrict__ Y, const int32_t* __restrict__ zmap,
                                                   const fp* __restrict__ bt, int Kp, fp* __restrict__ P,
                                                   const int32_t* __restrict__ seg, const int32_t* __restrict__ perm,
                                                   const int32_t* __restrict__ zel) {
  basis_rows<nY, KPL, SEG, Stripe, Single>(N, Z, sp, rows, snd, species, species_r, r, Y, zmap, bt, Kp, P, seg, perm, zel);
}

// Independent warp groups overlap first-layer basis work with the next layer's
// spline locations. Both consume the current geometry and use separate splines.
template <int nY, int KPL>
__global__ void __launch_bounds__(128)
k_basis_loc(int64_t N, int Z, DSpline sp, RowRange rows,
                                                   const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                                                   const int32_t* __restrict__ species_r, const double* __restrict__ r,
                                                   const fp* __restrict__ Y, const int32_t* __restrict__ zmap,
                                                   const fp* __restrict__ bt, int Kp, fp* __restrict__ P,
                                                   const int32_t* __restrict__ seg, const int32_t* __restrict__ perm,
                                                   const int32_t* __restrict__ zel, DSpline next,
              int32_t* __restrict__ lq, fp2* __restrict__ lt,
              int32_t* __restrict__ ord, int64_t os, fp2* __restrict__ ot) {
  const unsigned blocks = unsigned((N + 3) / 4);
  if (blockIdx.x < blocks)
    basis_rows<nY, KPL, false, false, true>(N, Z, sp, rows, snd, species, species_r, r, Y, zmap, bt, Kp, P, seg, perm, zel);
  else
    locate_rows(N, next, rows, snd, species, species_r, r, lq, lt, ord, os, ot, blockIdx.x - blocks);
}

#endif  // TM_BASIS_LOC_CUDA
// FP64 MMA, one 16-harmonic by 8-edge tile over 16 basis columns.
__device__ __forceinline__ void basis_dmma(double (&out)[2][2], const double (*a)[2], const double (&b)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 {%0,%1,%2,%3}, "
               "{%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3};"
               : "+d"(out[0][0]), "+d"(out[0][1]), "+d"(out[1][0]), "+d"(out[1][1])
               : "d"(a[0][0]), "d"(a[0][1]), "d"(a[1][0]), "d"(a[1][1]),
                 "d"(a[2][0]), "d"(a[2][1]), "d"(a[3][0]), "d"(a[3][1]),
                 "d"(b[0]), "d"(b[1]), "d"(b[2]), "d"(b[3]));
#endif
}

// Sum v[0..2H) over the warp, transposed: each step trades half of the values left with the partner lane (lane ^ OFF),
// so that afterwards lane L holds the total of v[0] for index BasisReduce::idx(L); then a butterfly over the lane
// bits left. 2H - 1 + (5 - log2 2H) shuffles. (Template recursion: every index into v is a compile-time constant.)
template <int H, int OFF>
struct BasisReduce {
  static __device__ __forceinline__ void run(fp* v, int lane) {
    const bool up = (lane & OFF) != 0;
#pragma unroll
    for (int i = 0; i < H; ++i) {
      const fp send = up ? v[i] : v[i + H];
      const fp keep = up ? v[i + H] : v[i];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, OFF);
    }
    BasisReduce<H / 2, OFF / 2>::run(v, lane);
  }
  static __device__ __forceinline__ int idx(int lane) { return ((lane & OFF) ? H : 0) + BasisReduce<H / 2, OFF / 2>::idx(lane); }
};
template <int OFF>
struct BasisReduce<0, OFF> {
  static __device__ __forceinline__ void run(fp* v, int) {
#pragma unroll
    for (int o = OFF; o >= 1; o >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
  }
  static __device__ __forceinline__ int idx(int) { return 0; }
};
// Where the scalar/vector interaction joins the basis derivative.
enum class BasisFold { None, Cartesian, Harmonics };

// The reverse, with D = dE/dP (same layout): per edge dE/dY_l += sum_k col_k D[l][k] and dE/dr += sum_k col_k'(r)
// sum_l Y_l D[l][k]. Lane owns columns lane + 32 j with their D[.][k] in registers; per staged edge it forms its
// columns' share of the nY sums and of dE/dr, and one transposed warp reduction (BasisReduce) gives each lane
// one harmonic's total (two lanes per harmonic when nY <= 16). One warp writes each edge: no atomics, a fixed order.
// On small graphs J warps share a (receiver, species), warp jj taking the runs of 32 / J edges jj, jj + J, ... (#767)
// DV (TM_CONV_BWD_FUSE, #746): an edge's sums go to its staged harmonics row instead (dE/dr in slot 0: Y_00 is
// constant), and at the end of each run lane i adds edge i's dE/dvec to gvec (sph_dvec_g): no dE/dY, dE/dr rows
template <int nY, int KPL, bool SEG, bool DV = false, class R = double, bool Stripe = false, int Split = 0,
          bool Single = false, bool Tensor = false, BasisFold Fold = BasisFold::None, bool Cached = false>
#ifdef TM_BASIS_SM100_F32
__global__ void __launch_bounds__(128, (nY == 16 && KPL == 2 && (Stripe || Single) && std::is_same_v<R, float> ? 7 : 1))
#else
__global__ void __launch_bounds__(128)
#endif
k_basis_bwd(int64_t N, int Z, int J, DSpline sp, RowRange rows,
                                                   const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                                                   const int32_t* __restrict__ species_r, const double* __restrict__ r,
                                                   const fp* __restrict__ Y, const int32_t* __restrict__ zmap,
                                                   const fp* __restrict__ bt, int Kp, const fp* __restrict__ D,
                                                   fp* __restrict__ gY, fp* __restrict__ gr,
                                                   const int32_t* __restrict__ seg, const int32_t* __restrict__ perm,
                                                   const int32_t* __restrict__ zel, const double* __restrict__ vec,
                                                   double* __restrict__ gvec, BasisLoc loc) {
  constexpr int V = nY <= 4 ? 4 : nY <= 16 ? 16 : 32;  // sums per lane before the reduction
  // For segmented rows grid.y can fix the sender element for the entire block.
  // Neighbouring receivers then have similar edge counts even for unequal stoichiometries.
  static_assert(!Stripe || (SEG && DV && nY == 16 && (KPL == 1 || KPL == 2)));
  static_assert(!Split || ((!SEG || Stripe) && DV && nY == 16 && (KPL == 1 || KPL == 2)));
  static_assert(!Single || Split == 1 || Split == 2 || Split == 4);
  constexpr bool Pair = Fold == BasisFold::Cartesian;
  constexpr bool FoldLow = Fold == BasisFold::Harmonics;
  static_assert(!Pair || (Split == 4 && !Tensor && !Single));
  static_assert(!FoldLow || (DV && !Pair && !SEG && !Single && nY == 16 && std::is_same_v<R, float>));
  static_assert(!Cached || (DV && !SEG && !Stripe && !Single && !Split && !Tensor && nY == 16 && KPL == 2));
  constexpr bool packed = Stripe || Split != 0;
  if constexpr (Split) J = Split;
  __shared__ __align__(16) BasisStage<nY, packed || Cached> stage[4];
  const int64_t w = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if constexpr (Stripe && !Split) J = 1;
  if (w >= ((Stripe || Cached) ? N * J : N * Z * J)) return;  // (whole warps)
  auto& S = stage[threadIdx.x >> 5];
  const int jj = int(w % J);
  const int64_t n = (Pair || Single || Stripe || Cached) ? w / J : w / J / Z;
  const int z = (Single || Pair) ? 0 : ((Stripe || Cached) ? int(blockIdx.y) : int(w / J - n * Z));
  // In the two-path case reuse the loaded basis gradient across twelve adjacent edges.
  // Four warps cover 48 edges per iteration. Each edge still has exactly one writer.
  // Each warp owns a disjoint slice of the same 32 consecutive edges.
  const int run = Pair ? 12 : 32 / J;
  const int64_t ZK = int64_t(Z) * Kp;
  // Older PTX targets retain the original reduction even on a newer device.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr bool dmma = Tensor;
#else
  constexpr bool dmma = false;
#endif
  double rhs[16][2];
  fp dk[KPL][nY];
  if constexpr (dmma) {
    // A warp holds the complete 16 x Kp basis gradient across all chunks.
    static_assert(nY == 16 && (KPL == 1 || KPL == 2) && DV && packed);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && __CUDACC_VER_MAJOR__ >= 13
    // Transpose the two low two-bit indices in both operands of each K16 tile.
    // One aligned load fetches four consecutive basis coefficients per lane.
    // D and bt are dedicated CUDA allocations. Kp is 32 or 64, so every
    // gradient and table row starts on a 32-byte boundary.
#pragma unroll
    for (int j = 0; j < 8 * KPL; j += 4)
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const auto* row = D + basis_row(N, n, lane / 4 + 8 * t) * ZK + int64_t(z) * Kp;
        const auto v = reinterpret_cast<const double4_32a*>(row)[j + lane % 4];
        rhs[j][t] = v.x;
        rhs[j + 1][t] = v.y;
        rhs[j + 2][t] = v.z;
        rhs[j + 3][t] = v.w;
      }
#else
#pragma unroll
    for (int j = 0; j < 8 * KPL; ++j)
#pragma unroll
      for (int t = 0; t < 2; ++t)
        rhs[j][t] = D[basis_row(N, n, lane / 4 + 8 * t) * ZK + int64_t(z) * Kp + 4 * j + lane % 4];
#endif
  } else {
#pragma unroll
    for (int l = 0; l < nY; ++l)
#pragma unroll
      for (int j = 0; j < KPL; ++j) dk[j][l] = D[basis_row(N, n, l) * ZK + int64_t(z) * Kp + lane + 32 * j];
  }
  const int zr = species_r[n];
  // Segmented edge positions fit in signed 32 bits. Unsigned arithmetic
  // also accommodates the final step beyond the last partial warp.
#ifdef TM_BASIS_SM100_F32
  using EdgeIndex = std::conditional_t<Stripe, uint32_t, int64_t>;
#else
  using EdgeIndex = int64_t;
#endif
  const EdgeIndex e1 = SEG ? seg[n * (Z + 1) + z + 1] : rows.end[n];  // (as in k_basis_fwd)
  const int zs = SEG ? zel[z] : 0;
  const int idx = BasisReduce<V / 2, 16>::idx(lane);
  const bool writer = idx < nY && (lane & (32 / V - 1)) == 0;
  // With cached locations, all lanes gather one edge per pass. The J warps
  // interleave their edges, so each derivative still has exactly one writer.
  const EdgeIndex start = (SEG ? seg[n * (Z + 1) + z] : rows.begin[n]) + int64_t(jj) * (Cached ? 1 : run);
  const EdgeIndex step = Cached ? 32 * J : Stripe ? 32 : int64_t(run) * J;
  for (EdgeIndex e0 = start; e0 < e1; e0 += step) {
    const int64_t c1 = !Cached && e0 + run < e1 ? e0 + run : e1;
    int cnt;
    if constexpr (SEG) cnt = basis_stage_seg<nY>(S, lane, e0, c1, zs, zr, Kp, sp, perm, r, Y);
    else cnt = basis_stage<nY, packed || Cached, Single || Pair, Cached>(S, lane, e0, c1, z, zr, Kp, sp, snd, species, r, Y, zmap, loc, J);
    if constexpr (dmma) {
      // Contract both the spline and its derivative with the same gradient.
      // Inactive columns of a partial tile read a valid edge and discard the result.
      for (int off = 0; off < cnt; off += 8) {
        const int i = off + lane / 4;
        const int col = 2 * (lane % 4);
        const int src = i < cnt ? i : off;
        const fp* row = bt + S.q[src];
        const double t = S.t[src];
        double g[2][2] = {}, h[2][2] = {};
#pragma unroll
        for (int j = 0; j < 8 * KPL; j += 4) {
          double v[4], dv[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && __CUDACC_VER_MAJOR__ >= 13
          const auto* q = reinterpret_cast<const double4_32a*>(row) + 2 * (j + lane % 4);
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const auto ab = q[r], cd = q[r + 16 * KPL];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              const double a = u ? ab.z : ab.x, b = u ? ab.w : ab.y;
              const double c = u ? cd.z : cd.x, d = u ? cd.w : cd.y;
              const double y = c + t * d, z0 = b + t * y;
              v[2 * r + u] = a + t * z0;
              dv[2 * r + u] = z0 + t * (y + t * d);
            }
          }
#else
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            fp a, b, c, d;
            basis_coef(row, 32 * KPL, 4 * (j + p) + lane % 4, a, b, c, d);
            const double y = c + t * d, z0 = b + t * y;
            v[p] = a + t * z0;
            dv[p] = z0 + t * (y + t * d);
          }
#endif
          basis_dmma(g, rhs + j, v);
          basis_dmma(h, rhs + j, dv);
        }
        // Each lane owns two edges and harmonics l and l+8. Write the
        // angular gradient back in place after consuming both Y values.
        const int l = lane / 4;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int edge = off + col + c;
          double dr = 0;
          if (edge < cnt) {
            dr = h[0][c] * S.Y[edge][l] + h[1][c] * S.Y[edge][l + 8];
            S.Y[edge][l + 8] = g[1][c];
            if (l) S.Y[edge][l] = g[0][c];
          }
#pragma unroll
          for (int mask = 16; mask >= 4; mask >>= 1)
            dr += __shfl_xor_sync(0xffffffffu, dr, mask);
          if (l == 0 && edge < cnt) S.Y[edge][0] = dr * S.ih[edge];
        }
      }
    } else for (int i = 0; i < cnt; ++i) {
      const fp* row = bt + S.q[i];
      const fp t = S.t[i];
      fp g[V];
#pragma unroll
      for (int l = 0; l < V; ++l) g[l] = fp(0);
      fp s = 0;
#pragma unroll
      for (int j = 0; j < KPL; ++j) {
        fp a, b, c, d;
        basis_coef(row, Kp, lane + 32 * j, a, b, c, d);
        const fp v = a + t * (b + t * (c + t * d));
        const fp dv = b + t * (2 * c + 3 * t * d);
        fp u = 0;
#pragma unroll
        for (int l = 0; l < nY; ++l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && __CUDACC_VER_MAJOR__ >= 13
          if constexpr ((Stripe || Single) && sizeof(fp) == 4) {
            if (l % 2 == 0) basis_fma_pair(g[l], g[l + 1], v, dk[j][l], dk[j][l + 1]);
          } else
#endif
            g[l] += v * dk[j][l];
          u += dk[j][l] * S.Y[i][l];
        }
        s += dv * u;
      }
      // Y00 is constant. Its unused gradient slot reduces dE/dr in the same XOR
      // order (16, 8, 4, 2, 1) as the separate butterfly, with no extra shuffles.
      if constexpr (packed) g[0] = s;
      BasisReduce<V / 2, 16>::run(g, lane);
      if constexpr (!packed) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      }
      if constexpr (packed) {
        __syncwarp();
        if (writer) S.Y[i][idx] = idx == 0 ? g[0] * S.ih[i] : g[0];
      } else if constexpr (DV) {
        __syncwarp();  // (every lane has read the row)
        if (lane == 0) S.Y[i][0] = s * S.ih[i];
        else if (writer) S.Y[i][idx] = g[0];
      } else {
        const int64_t e = S.e[i];
        if (writer) gY[e * nY + idx] += g[0];
        if (lane == 0) gr[e] += s * S.ih[i];
      }
    }
    if constexpr (DV) {
      constexpr int L = nY == 4 ? 1 : nY == 9 ? 2 : nY == 16 ? 3 : 4;
      __syncwarp();
      if (lane < cnt) {
        const int64_t e = S.e[lane];
        const double rr = r[e];
        if (rr > 0) {
          const double ir = 1.0 / rr;
          R o[3];
          if constexpr (FoldLow) {
            // The other interaction reads only Y00 and the three first harmonics.
            // Add its four adjoints before the common projection (EdgePullback.lean).
            S.Y[lane][0] += gr[e];
#pragma unroll
            for (int k = 1; k < 4; ++k) S.Y[lane][k] += gY[e * nY + k];
          }
          cuda_detail::sph_dvec_g<L, R>(R(vec[3 * e] * ir), R(vec[3 * e + 1] * ir), R(vec[3 * e + 2] * ir), R(ir),
                                        &S.Y[lane][0], R(S.Y[lane][0]), o);
          if constexpr (FoldLow) {
            for (int k = 0; k < 3; ++k) gvec[3 * e + k] = o[k];
          } else if constexpr (Pair) {
            // Only Y[1:4] and r contribute from the other interaction. Keep its
            // Cartesian derivative in double and add after the basis calculation.
            double v[3];
            cuda_detail::sph_dvec_g<1, double>(vec[3 * e] * ir, vec[3 * e + 1] * ir, vec[3 * e + 2] * ir, ir,
                                               gY + e * nY, double(gr[e]), v);
            for (int k = 0; k < 3; ++k) gvec[3 * e + k] = double(o[k]) + v[k];
          } else {
            for (int k = 0; k < 3; ++k) gvec[3 * e + k] += o[k];
          }
        }
      }
    }
    __syncwarp();  // the slots are rewritten by the next chunk
  }
}
// h_z: the input row of a receiver of species z (the input is a per-species constant, so every such row is equal).
// The rows are sorted by species, so only the first row of each run of one species writes (any row would do).
__global__ void k_basis_hz(int64_t N, int C, const fp* __restrict__ H, const int32_t* __restrict__ species_r,
                           const int32_t* __restrict__ zmap, fp* __restrict__ hz) {
  const int64_t n = int64_t(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
  if (n >= N || (n > 0 && species_r[n - 1] == species_r[n])) return;
  fp* o = hz + int64_t(zmap[species_r[n]]) * C;
  for (int c = threadIdx.x & 31; c < C; c += 32) o[c] = H[n * C + c];
}
// per path p (columns w_off[p] - lo + [0, C)): Qf[p][z Kp + k][c] = cg[p] X[k][w_off[p] - lo + c] h_z[c] (X
// unrounded, one rounding; zero for k >= K) and its transpose Qt[p][c][z Kp + k]
template <class Out>
__global__ void k_basis_q(int np, int Z, int K, int Kp, int64_t ncol, int C, const double* __restrict__ X,
                          const fp* __restrict__ hz, const int64_t* __restrict__ woff, const fp* __restrict__ cg,
                          Out* __restrict__ Qf, Out* __restrict__ Qt) {
  const int64_t ZK = int64_t(Z) * Kp;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(np) * ZK * C) return;
  const int64_t p = i / (ZK * C), rem = i - p * ZK * C, zk = rem / C;
  const int c = int(rem - zk * C);
  const int z = int(zk / Kp), k = int(zk - int64_t(z) * Kp);
  const Out v = k < K ? Out(double(cg[p]) * X[int64_t(k) * ncol + woff[p] + c] * double(hz[int64_t(z) * C + c])) : Out(0);
  Qf[i] = v;
  if (Qt) Qt[p * ZK * C + int64_t(c) * ZK + zk] = v;
}

// TM_CONV_BASIS_FOLD: per (conv path, linear path) pair, G[z Kp + k][o] = cg sum_c X[k][woff + c] h_z[c] W[c][o]
// (double sums of X unrounded; zero for k >= K) and its transpose Gt[o][z Kp + k]: the linear after the conv inside
// its products
template <class Out>
__global__ void k_basis_g(int Z, int K, int Kp, int64_t ncol, int C, int M, int zr, const double* __restrict__ X,
                          const fp* __restrict__ hz, int64_t woff, double cg, const fp* __restrict__ W,
                          Out* __restrict__ G, Out* __restrict__ Gt) {
  const int64_t ZK = int64_t(Z) * Kp;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= ZK * M) return;
  const int64_t zk = i / M;
  const int o = int(i - zk * M);
  const int z = int(zk / Kp), k = int(zk - int64_t(z) * Kp);
  double v = 0;
  if (k < K)
    for (int c = 0; c < C; ++c)
      v += X[(zr>=0 ? int64_t(zr*Z+z)*K + k : int64_t(k)) * ncol + woff + c] * double(hz[int64_t(z) * C + c]) * double(W[int64_t(c) * M + o]);
  G[i] = Out(cg * v);
  if (Gt) Gt[int64_t(o) * ZK + zk] = Out(cg * v);
}

// ============================================================================ ops

#ifdef TM_BASIS_LOC_CUDA
// For one element the first scalar features h are constant. Move the
// subsequent linear through both sums and through cubic interpolation.
// For each interval q, degree d, path l and output channel k, tab stores
//   sum_i h[i] * W_l[i,k] * spline[q,l,i,d].
// Form this once in double. Keep all 128 scalar columns and only the
// first 40 nonscalar ones of the exact-zero permutation, restoring the
// original order at the output. Nothing in the input model is reordered.
constexpr int kProjectedWidth = 128 + 3 * 40;
__global__ void k_project_table(const float4* __restrict__ spline, int rows, int64_t stride,
                                const float* __restrict__ h, const float* w0, const float* w1,
                                const float* w2, const float* w3, const int32_t* __restrict__ perm,
                                float4* __restrict__ tab) {
  const int j = threadIdx.x;
  if (j >= kProjectedWidth) return;
  const int l = j < 128 ? 0 : 1 + (j - 128) / 40;
  const int col = l ? perm[(j - 128) % 40] : j;
  const float* w = l == 0 ? w0 : l == 1 ? w1 : l == 2 ? w2 : w3;
  const int q = blockIdx.x * 4;
  double v[4][4] = {};
#pragma unroll 4
  for (int i = 0; i < 128; ++i) {
    const double a = double(h[i]) * double(w[i * 128 + col]);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int row = min(q + t, rows - 1);
      const float4 c = spline[row * stride + l * 128 + i];
      v[t][0] += a * c.x;
      v[t][1] += a * c.y;
      v[t][2] += a * c.z;
      v[t][3] += a * c.w;
    }
  }
#pragma unroll
  for (int t = 0; t < 4; ++t)
    if (q + t < rows)
      tab[(q + t) * kProjectedWidth + j] = make_float4(v[t][0], v[t][1], v[t][2], v[t][3]);
}

// Two blocks per receiver. Each lane owns two scalar channels and one
// angular channel. The second block also zeroes any padding past 40.
__global__ void k_project_fwd(int N, RowRange rows, const int32_t* __restrict__ lq,
                              const float2* __restrict__ lt, const float* __restrict__ Y,
                              const float4* __restrict__ tab, const int32_t* __restrict__ perm,
                              float* __restrict__ O) {
  constexpr int J = 16;
  const int n = blockIdx.x / 2, slot = blockIdx.x % 2;
  const int lane = threadIdx.x & 31, jj = threadIdx.x >> 5;
  float acc[17] = {};
  const int64_t end = rows.end[n];
  for (int64_t i = rows.begin[n] + jj; i < end; i += 32 * J) {
    const int64_t e = i + lane * J;
    const int q = e < end ? lq[e] : -1;
    const float t = q >= 0 ? lt[e].x : 0;
    float y[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) y[k] = q >= 0 ? Y[e * 16 + k] : 0;
    unsigned mask = __ballot_sync(0xffffffffu, q >= 0);
#pragma unroll 2
    while (mask) {
      const int src = __ffs(mask) - 1;
      mask &= mask - 1;
      const int r = __shfl_sync(0xffffffffu, q, src);
      const float u = __shfl_sync(0xffffffffu, t, src);
#pragma unroll
      for (int l = 0; l < 4; ++l)
#pragma unroll
        for (int c = 0; c < (l ? 1 : 2); ++c) {
          const int j = lane + 32 * (slot * (l ? 1 : 2) + c);
          const int offset = l ? 128 + (l - 1) * 40 : 0;
          const float4 a = l && j >= 40 ? float4{} : tab[r * kProjectedWidth + offset + j];
          const float w = a.x + u * (a.y + u * (a.z + u * a.w));
#pragma unroll
          for (int m = 0; m < 2 * l + 1; ++m) {
            const int k = l * l + m;
            acc[l ? k + 1 : c] += w * __shfl_sync(0xffffffffu, y[k], src);
          }
        }
    }
  }
  __shared__ float tmp[J][17][32];
  if (jj)
#pragma unroll
    for (int k = 0; k < 17; ++k) tmp[jj][k][lane] = acc[k];
  __syncthreads();
  if (jj) return;
#pragma unroll
  for (int l = 0; l < 4; ++l)
#pragma unroll
    for (int m = 0; m < 2 * l + 1; ++m)
#pragma unroll
      for (int c = 0; c < (l ? 1 : 2); ++c) {
        const int k = l * l + m, idx = l ? k + 1 : c;
        const int j = lane + 32 * (slot * (l ? 1 : 2) + c);
        float sum = acc[idx];
#pragma unroll
        for (int i = 1; i < J; ++i) sum += tmp[i][idx][lane];
        float* dest = O + (N * l * l + n * (2 * l + 1) + m) * 128;
        dest[l ? perm[j] : j] = sum;
        if (l) dest[perm[j + 64]] = 0;
      }
}

// The derivative uses the same projected coefficients. Each warp owns
// one receiver's strided edge subset. Harmonic zero is constant, so its
// lane reduces the radial derivative instead.
__global__ void k_project_bwd(int N, RowRange rows, const int32_t* __restrict__ lq,
                              const float2* __restrict__ lt, const float* __restrict__ Y,
                              const float4* __restrict__ tab, const int32_t* __restrict__ perm,
                              const float* __restrict__ GO, float* __restrict__ gY, float* __restrict__ gr) {
  constexpr int J = 32;
  const int id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int n = id / J, jj = id % J, lane = threadIdx.x & 31;
  const int64_t end = rows.end[n];
  float go[34];
#pragma unroll
  for (int l = 0; l < 4; ++l)
#pragma unroll
    for (int c = 0; c < (l ? 2 : 4); ++c)
#pragma unroll
      for (int m = 0; m < 2 * l + 1; ++m) {
        const int k = l * l + m, j = lane + 32 * c;
        go[l ? 2 * k + 2 + c : c] = GO[(N * l * l + n * (2 * l + 1) + m) * 128 + (l ? perm[j] : j)];
      }
  for (int64_t i = rows.begin[n] + jj; i < end; i += J * 32) {
    const int64_t p = i + lane * J;
    const int r = p < end ? lq[p] : -1;
    const float2 z = r >= 0 ? lt[p] : float2{};
    unsigned mask = __ballot_sync(0xffffffffu, r >= 0);
    while (mask) {
      const int src = __ffs(mask) - 1;
      mask &= mask - 1;
      const int64_t e = i + src * J;
      const int q = __shfl_sync(0xffffffffu, r, src);
      const float t = __shfl_sync(0xffffffffu, z.x, src), ih = __shfl_sync(0xffffffffu, z.y, src);
      float g[16] = {};
      double grad = 0;
#pragma unroll
      for (int l = 0; l < 4; ++l)
#pragma unroll
        for (int c = 0; c < (l ? 2 : 4); ++c) {
          const int j = lane + 32 * c;
          const int offset = l ? 128 + 40 * (l - 1) : 0;
          const float4 a = l && j >= 40 ? float4{} : tab[q * kProjectedWidth + offset + j];
          const float w = a.x + t * (a.y + t * (a.z + t * a.w));
          const double dw = double(a.y) + double(t) * (2 * double(a.z) + 3 * double(t) * double(a.w));
          double dot = 0;
#pragma unroll
          for (int m = 0; m < 2 * l + 1; ++m) {
            const int k = l * l + m;
            const float h = go[l ? 2 * k + 2 + c : c];
            dot += double(Y[e * 16 + k]) * h;
            g[k] += w * h;
          }
          grad += dot * dw;
        }
      // A short edge can have a steep radial derivative. Delay rounding
      // until the warp reduction, inverse spacing and previous contribution
      // have all been applied, including on float-feature engines.
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) grad += __shfl_xor_sync(0xffffffffu, grad, d);
      if (lane == 0) gr[e] = float(double(gr[e]) + grad * ih);
#pragma unroll
      for (int d = 8; d >= 1; d >>= 1) {
        const bool up = lane & d;
#pragma unroll
        for (int m = 0; m < d; ++m) {
          const float keep = up ? g[m + d] : g[m];
          const float send = up ? g[m] : g[m + d];
          g[m] = keep + __shfl_xor_sync(0xffffffffu, send, d);
        }
      }
      g[0] += __shfl_xor_sync(0xffffffffu, g[0], 16);
      if (lane > 0 && lane < 16) gY[e * 16 + lane] += g[0];
    }
  }
}
#endif

struct CConv : COp {
  using Schedule = CudaEngineImpl::ForwardSchedule;
  ConvOp host;
  ConvDev c{};
  const bool sm80_basis_stripe = env_on("TM_SM80_BASIS_STRIPE");
  const bool sm80_short = env_on("TM_SM80_SHORT_CONV");
  const bool sm80_trim = env_on("TM_SM80_FWD_TRIM");
  const bool short_conv = env_on("TM_SHORT_CONV");
  // the receiver pass reads the node input H; Y and edge weights (in[1], in[2]) are edge values
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }
  DBuf<int64_t> in_off, out_off, wcol, ob_off, ib_off;
  DBuf<int32_t> d1, d2, sh_off, q0, eM, em1, em2, ob_d, ib_d;
  DBuf<fp> ecg;
  DBuf<int32_t> tptr, pm2, gk_ptr, gM, gt_ptr, tm1, sk_ptr, sm1, sg_ptr, sord_t, sord_M;
  DBuf<fp> pcg;
  cuda_detail::DriverModule jit_mod;  // NVRTC-specialised receiver backward (paths and CG baked in)
  CUfunction jit_recv = nullptr, jit_fwd = nullptr, jit_send = nullptr;
  CUfunction jit_recv_fused = nullptr;  // receiver pass that also forms dE/dH through reverse edges
  const bool sm80_md_fwd = env_on("TM_SM80_MD_FWD");
  CUfunction jit_fwd_md = nullptr;  // one warp per channel slab with a live-edge mask
  CUfunction jit_fwd_short = nullptr;  // contiguous 32-channel slices on SM80
  CUfunction jit_fwd_reuse = nullptr;  // previous spline row on large SM86 grids
  CUfunction jit_fwd_tile = nullptr;  // SM100, one 128-channel receiver per block
  CUfunction jit_fwd_scaled = nullptr;  // shared w*h and one output scale per component on SM80
  CUfunction jit_fwd_trim = nullptr;    // scaled forward with a sorted inactive suffix
  CUfunction jit_fwd_tiny = nullptr;  // one channel per lane on short SM80 mixed graphs
  CUfunction jit_fwd_four = nullptr;  // Four warps reduce one 64-channel slab on small SM100 graphs.
  CUfunction jit_fwd_pair = nullptr;  // Two channels per lane on SM100.
  CUfunction jit_fwd_pair_split = nullptr;  // Two warps per fp64 channel slab.
  CUfunction jit_fwd_mixed = nullptr;  // Unstaged ordered mixed views on SM100.
  CUfunction jit_fwd_l0 = nullptr, jit_recv_l0 = nullptr;  // scalar-input forward and receiver (TM_CONV_L0, #767)
  bool l0_bounds_off = false;    // they spilled under their launch bounds: compiled without
  int64_t l0_calls[2] = {0, 0};                             // their passes ([forward, receiver]; TM_DEBUG notes the first)
  DBuf<int> symf;                       // device flag: the graph of epoch sym_epoch is symmetric
  int64_t sym_epoch = -1;
  DBuf<fp> ghp;                         // per-chunk dE/dH partials of the fused pass (J > 1)
  int pair_sym = -1;                    // spline tables do not depend on the edge direction
  bool jit_tried = false;
  // the same kernels for materialised weights (WSrc: Att block, exact radial MLP), built when first needed
  cuda_detail::DriverModule jit_mod_wm;
  CUfunction jit_recv_wm = nullptr, jit_fwd_wm = nullptr, jit_send_wm = nullptr;
  bool jit_wm_tried = false;
  bool fwd_bounds_off[2] = {false, false};  // [wm]: the forward kernels spilled under their launch bounds
  bool sm80_unbounded = false;
  bool fwd_unbounded(bool wm) const { return fwd_bounds_off[wm] || (!wm && sm80_unbounded); }
  bool recv_wide[2] = {false, false};       // [wm]: one channel per thread did not fit a block, two instead (recv_cpt)
  bool recv_wider[2] = {false, false};      // [wm]: two channels per thread did not fit either, four instead
  bool recv_k_off[2] = {false, false};      // [wm]: the K-form receiver spilt, so the previous generator is used
  bool recv_k_nobounds[2] = {false, false}; // [wm]: the K-form receiver spilt under its launch bounds: without them
  bool gx_off[2][2] = {};                   // [alchemical][wm]: the fixed-point receiver spilt (ga_fixed)
  bool gx_over = false;                     // its fixed-point pass flagged a contribution: the rows from then on
  DBuf<int> gx_bad;                         // the fixed-point pass's out-of-range flag (conv_gx_overflow)
  // receiver passes that also write each edge's dE/dH row for the summing sender pass (TM_CONV_GHBUF)
  CUfunction jit_recv_gh = nullptr, jit_recv_gh_wm = nullptr;
  // receiver passes that add each edge's dE/dH contribution into dE/dH[sender] with atomics (conv_atomic_on)
  CUfunction jit_recv_ga = nullptr, jit_recv_ga_wm = nullptr;
  CUfunction jit_recv_ordered = nullptr;  // SM86 atomic receiver in forward spline order
  CUfunction jit_recv_full = nullptr;
  CUfunction jit_recv_adjoint = nullptr, jit_recv_block = nullptr;
  CUfunction jit_recv_adjoint4 = nullptr, jit_recv_block4 = nullptr;
  CUfunction jit_recv_sorted = nullptr, jit_recv_sorted4 = nullptr, jit_recv_sorted_block4 = nullptr;
  int64_t ga_calls = 0;  // backward passes that took the atomic path (tests)
  // K-form receivers of alchemical calls (#748), [wm]: they keep dE/dY_00 (the edge weights scale Y_00), which the
  // default receivers drop at compile time. Their own module, built at the first alchemical backward; the same
  // fallbacks as the default receivers (without launch bounds, then the previous generator)
  cuda_detail::DriverModule alch_mod[2];
  CUfunction alch_recv[2] = {}, alch_gh[2] = {}, alch_ga[2] = {};
  std::vector<CUfunction> alch_grp[2];
  bool alch_tried[2] = {false, false}, alch_k_off[2] = {false, false}, alch_k_nobounds[2] = {false, false};
  // generation and launch context: the alchemical receiver variant (recv_kmode, recv_k_bounds and gen_recv_k read it)
  mutable bool gen_y00 = false;
  // ------------------------------------------------ mixed precision's compact fp16 tables (#746, TM_MX_H16, default 2)
  // The spline-weight module's forward (previous generator) and K-form receivers read DeviceSpline::mxt instead of
  // the float4 table: 12 bytes per column instead of 16, (c, d) in fp16 about each interval's midpoint (their terms
  // then weigh at most 1/4 and 1/8), the row's unscale and the midpoint's powers formed once per edge. The other
  // kernels (staged forward, senders, scalar-input, generic, edge sums, the first layer's basis) keep the float4
  // table, which stays. h16_jit: the module was generated for it (mx16_want when generated); mxt_buf: the copy this
  // conv built (R->sp.mxt; a radial preparation resets that, and the next conv preparation builds it again).
  int compact_cd_jit = 0;
  // A100: the joint receiver in fp64 too
  bool joint64_sm80() const {
    static const bool on = env_on("TM_RECV_JOINT64");
    return on && sizeof(fp) == 8 && sm80_receiver;
  }
  bool bspl_jit = false;  // the spline-weight module reads quintic B-spline rows (DeviceSpline::bspline)
  // Another layout of the table rows needs another module with its own registers. The fallbacks that the last one
  // needed would otherwise stay, and with them the order of its sums.
  void new_rows() {
    kept_src[0].clear();
    jit_tried = false;
    recv_wide[0] = recv_wider[0] = recv_k_off[0] = recv_k_nobounds[0] = false;
    fwd_bounds_off[0] = l0_bounds_off = gx_off[0][0] = gx_off[1][0] = alch_k_off[0] = alch_k_nobounds[0] = false;
  }
  // The fp32 forward reads rows of half the size (k_pack_rows) where their values are within kPackTol of the cubic's, relative to the column's maximum and with the rounding of fp32, and where both
  // tables fit the budget. The receivers need the slope too and keep the float4 rows.
  static constexpr float kPackTol = 2e-7f;
  bool pack_jit = false, pack_off = false;  // the module reads them; the table could not be packed
  int64_t pack_of = -1;                     // CudaRadial::filled of the table that was packed
  DBuf<float> pack_buf;                     // a row with the scale of each column, then the rows
  static int64_t pack_stride(int64_t ncol) { return (2 * ncol + 2 + 31) / 32 * 32; }
  bool pack_want(const CudaEngineImpl& E) const {
    // (not on sm_100: there the tables' reads do not limit the forward, B200)
    static const bool on = env_on("TM_CONV_PACK"), set = std::getenv("TM_CONV_PACK");
#if defined(__HIPCC__)
    if (!set) return false;  // not timed on AMD cards
#endif
    return on && (set || !E.sm100) && !pack_off && sizeof(fp) == sizeof(float) && input_has_l() && one_path_blocks() && !bspl_jit && !E.mixed &&
           E.opt.spline_tol >= 1e-7;
  }
  // false: this table cannot be packed
  bool pack_build(CudaEngineImpl& E) {
    if constexpr (sizeof(fp) == sizeof(float)) {
      const auto& R = *static_cast<const CudaRadial*>(E.val(in[2]).provider);
      if (R.exact || R.lazy || !R.table.p || !R.sp.table || R.sp.cstride != 4) return false;
      if (pack_of == R.filled && pack_buf.p) return true;
      // the rows to fit: those from the distance on from which the table holds its tolerance
      const RadialOp& h = R.host;
      const int64_t pitch = R.sp.n_out, most = int64_t(R.table.n / size_t(4 * pitch)), ncol = w_cols().second - w_cols().first;
      const int segments = h.per_pair ? h.nsp : RadialOp::kSeg;
      const int64_t tables = h.per_pair ? int64_t(h.pseg_n.size()) / segments : most / std::max<int64_t>(h.n_int, 1);
      std::vector<unsigned char> used;
      for (int64_t k = 0; k < tables * segments; ++k) {
        const int64_t p = k / segments, g = k % segments;
        const int64_t first = h.per_pair ? h.pseg_start[size_t(k + p)] : p * h.n_int + h.seg_start[g];
        const int64_t n = h.per_pair ? h.pseg_n[size_t(k)] : h.seg_n[g];
        const double start = double(g) * (h.per_pair ? h.pseg_len : h.seg_len);
        const double per = h.per_pair ? h.pseg_inv_h[size_t(k)] : h.seg_inv_h[g];
        if (n <= 0) continue;
        if (first < 0 || first + n > most) return false;
        if (used.size() < size_t(first + n)) used.resize(size_t(first + n), 0);
        for (int64_t i = 0; i < n; ++i) used[size_t(first + i)] = start + double(i) / per >= E.opt.spline_rmin;
      }
      const int64_t rows = int64_t(used.size()), st = pack_stride(ncol);
      const size_t count = size_t((2 * rows + 1) * st);
      if (rows == 0 || double(R.table.n + count) * sizeof(float) > double(E.opt.spline_mem_budget)) return false;
      DBuf<unsigned char> mask;
      DBuf<float> top, worst;
      pack_of = -1;
      try {
        pack_buf.ensure_exact(count);
        top.ensure(size_t(ncol));
        mask.upload(used);
        worst.upload(std::vector<float>{0.f});
      } catch (const cuda_detail::OutOfMemory&) {
        pack_buf = DBuf<float>();
        return false;
      }
      const auto* src = reinterpret_cast<const float4*>(R.sp.table) + w_cols().first;
      k_pack_scale<<<unsigned((ncol + 127) / 128), 128, 0, E.stream>>>(rows, ncol, pitch, src, mask.p, pack_buf.p, top.p);
      CK(cudaGetLastError());
      k_pack_rows<<<unsigned((2 * rows * 32 + 255) / 256), 256, 0, E.stream>>>(rows, ncol, pitch, st, src, mask.p,
                                                                               pack_buf.p, top.p, pack_buf.p + st, worst.p);
      CK(cudaGetLastError());
      float err = 0;
      CK(cudaMemcpyAsync(&err, worst.p, sizeof(float), cudaMemcpyDeviceToHost, E.stream));
      CK(cudaStreamSynchronize(E.stream));
      const bool good = err <= kPackTol;
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: half-size forward rows %zu bytes beside %zu, largest error %.2e%s\n", count * sizeof(float),
                R.table.n * sizeof(float), double(err), good ? "" : ", not used");
      if (good) pack_of = R.filled;
      else pack_buf = DBuf<float>();
      return good;
    }
    return false;
  }
  bool h16_jit = false;
  bool mixed_receiver = false;
  int64_t mx16_nout = 0;  // (the table's columns when generated)
  DBuf<float> mxt_buf;
  // TM_MX_H16: 2 (the default) the forward only (receivers on the float4 table), 1 forward and K-form receivers, 0 off
  static int mx16_env() {
    static const int v = int(env_int("TM_MX_H16", 2));
    return v == 1 || v == 2 ? v : 0;
  }
  bool mx16_want(CudaEngineImpl& E) const {
    if (sizeof(fp) != sizeof(float) || !E.mixed || !mx16_env() || !E.opt.spline) return false;
    const auto* R = static_cast<const CudaRadial*>(E.val(in[2]).provider);
    return R && R->host.n_out > 0 && !bspl_jit;  // (B-spline rows are smaller, and read as they are)
  }
  // floats per compact row: (a, b), (c, d), the unscale, to a multiple of 32 (128-byte rows)
  static int64_t mx16_stride(int64_t n_out) { return (3 * n_out + 1 + 31) / 32 * 32; }
  void mx16_build(CudaEngineImpl& E) {
    auto* R = static_cast<CudaRadial*>(E.val(in[2]).provider);
    if (!R || R->sp.mxt) return;  // (built by a conv reading the same table)
    if (R->exact || R->lazy || !R->table.p || R->sp.cstride != 4 || !R->sp.table ||
        R->host.n_out != mx16_nout || mx16_nout <= 0 || R->sp.n_out < mx16_nout)
      throw std::logic_error("mixed precision: no fp32 spline table for the fp16 rows the conv kernels expect");
    if constexpr (sizeof(fp) == sizeof(float)) {
      // The fp32 receiver table may have a small alignment prefix and padding after each row.
      // Scan only the logical columns for the mixed scale and keep the compact row layout unchanged.
      const int64_t pitch = R->sp.n_out, rows = int64_t(R->table.n / size_t(4 * pitch));
      const int64_t st = mx16_stride(mx16_nout);
      mxt_buf.ensure_exact(size_t(rows * st));
      k_mx16<<<unsigned((rows * 32 + 255) / 256), 256, 0, E.stream>>>(
          rows, mx16_nout, pitch, st, reinterpret_cast<const float4*>(R->sp.table), mxt_buf.p);
      CK(cudaGetLastError());
      R->sp.mxt = mxt_buf.p;
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: compact fp16 spline rows %.1f MB (fp32 table %.1f MB)\n",
                double(rows * st) * 4.0 / 1048576.0, double(R->table.n) * 4.0 / 1048576.0);
    }
  }
  // ------------------------------------------------ first layer through a radial basis (TM_CONV_BASIS)
  // A composition owns the dense element map and the products indexed by it.
  // P and the edge scratch stay shared across calls, as does the fitted basis.
  struct BasisProducts {
    std::vector<int32_t> elements, zmap_h;  // dense index -> element and inverse
    DBuf<int32_t> zel, zmap;
    int Z = 0;
    bool ready = false;
    DBuf<fp> hz, Qf, Qt;  // [Z][C], [paths][Z Kp][C] and transposed
    std::vector<int64_t> goff;  // per pair: offset into G and Gt
    DBuf<fp> G, Gt;  // per pair and receiver element: [Z Kp][mul_out] and transposed
    // the same matrices for the tcgen05 kernel (tc5_pack), made from unrounded ones (exact, one at a time)
    DBuf<double> exact;
    DBuf<unsigned char> tc5_w;
    DBuf<float> tc5_f;
    // mixed precision (#746): the forward products on k_lin_mx (mx_basis_split, mx_basis_fwd): Qf per path (slot
    // i), then G per pair and receiver element as G holds them (at paths Z Kp C + goff, slot mx_gslot), as split-fp16
    // weights, the low halves mxoff later; their exponents mxs
    DBuf<uint16_t> mxw;
    DBuf<unsigned> mxa;
    DBuf<int> mxs;
    int64_t mxoff = 0;
    bool mx = false;               // the halves hold this preparation's Qf and G
    DBuf<uint16_t> mxbw;           // the backward's: Qt per path, then Gt per pair (TM_MX_BBWD=0: not used)
    DBuf<int> mxbs;
    int64_t mxboff = 0;
    bool mxb = false;
  };
  struct BasisState : BasisProducts {
    // Reuse up to three prior compositions. On a miss, put larger maps in slot zero
    // preferentially because the folded per-element G matrices grow quadratically with Z.
    std::array<BasisProducts, 3> previous;
    size_t next = 0;
    int64_t epoch = -1;

    // Projected readouts depend on both endpoints. Keep the original
    // map available for a single, irreversible restore after a miss.
    bool projection_tried = false, projected = false;
    DBuf<double> full_X;
    DBuf<int> projected_rows;
    int table_rows = 0;
    bool ok = false;               // usable for the present elements (basis_prepare)
    const void* table = nullptr;   // the spline table the basis was found for
    size_t table_n = 0;
    int K = 0, Kp = 0, nY = 0;  // basis columns (padded to Kp = 32 KPL), harmonics
    int nb = 0;                    // table columns the basis is made of (Gram-Schmidt: K; hidden: all)
    bool hidden = false;           // the radial MLP's last hidden layer is the basis (else Gram-Schmidt's)
    int64_t lo = 0, ncol = 0;      // the conv's weight columns [lo, lo + ncol)
    double err = 0;                // reconstruction error on held-out table rows, relative per column
    double xmax = 0;               // largest |X| (TM_DEBUG)
    double eloc = 0;               // the same error relative to each row's own size (TM_DEBUG)
    double fit_ms = 0;             // host time of the fit and its check (TM_DEBUG)
    DBuf<int32_t> cols;            // [K] table columns J_b
    DBuf<double> Wb;               // [K][K]: basis function k = sum_b Wb[b][k] column J_b
    DBuf<double> X;                // [K][ncol], unrounded: Q and the folded G are formed in double, rounded once
    DBuf<int64_t> woff;            // [paths] first column of the path, relative to lo
    DBuf<fp> cg;                   // [paths]
    // [N nY][Z Kp]: the sums over the edges in the forward, their gradient (written anew) in the backward. In the node
    // arena where the plan placed the two (arena), else a buffer of its own
    Slot P;
    bool arena = false;
    DBuf<fp> bt;                   // compact table: [rows][4 Kp]
    // TM_CONV_BASIS_SEG: this call's edges inside the cutoff grouped per (receiver, sender element) (k_basis_seg)
    DBuf<int32_t> seg, perm;       // [N (Z + 1)] first positions, [edges] edge ids
    bool seg_now = false;          // this call's forward grouped them (its backward reads the same lists)
    int64_t seg_calls = 0;
    bool out_once = false;         // every output block is written by exactly one path (products overwrite)
    bool y_once = false;           // no harmonic block is read by two paths (dE/dP products overwrite)
    std::vector<int> y_unused;     // harmonic blocks (l) no path reads: their dE/dP rows are zeroed
    bool fwd = false;              // this call's forward took the path (its backward follows)
    int64_t calls = 0;
    std::vector<double> cgh;       // per path: its one coupling coefficient
    std::string why;               // why not (TM_DEBUG)
    // TM_CONV_BASIS_FOLD: the linear that alone reads this conv's output, done by the products P G (its hook)
    COp* lin = nullptr;
    LinearFoldView lf;
    std::vector<std::array<int, 2>> fpairs;  // (conv path, linear path) through one block
    bool folded = false;           // this call's forward left the linear's output to the hook
    bool dp_ready = false;         // this call's backward: the hook set dE/dP
    int64_t fold_calls = 0;
  } bs;
  // TM_MX_BFWD=0: the forward products stay on cuBLAS in mixed precision too
  static bool mx_bfwd_on() {  // (TM_LIN_TC=0: no tensor cores in mixed precision either)
    static const bool on = env_int("TM_MX_BFWD", 1) != 0 && env_int("TM_LIN_TC", -1) != 0;
    return on;
  }
  // Plain fp32 with split linears: these products are split too, in the calls whose linears are (CLinear::split_rows)
  static bool split_fp32(const CudaEngineImpl& E) {
    static const int mode = int(env_int("TM_LIN_TC", -1));
    return sizeof(fp) == 4 && !E.mixed && !E.tf32 && split_linears(E, mode);
  }
  static bool split_call(const CudaEngineImpl& E) {
    return split_fp32(E) && E.g.N > 1024 && !E.halo.on && !E.alch && !E.repeated_weights && !E.active_tile_rows &&
           !E.checkpoint;
  }
  void mx_basis_split(CudaEngineImpl& E) {
    bs.mx = bs.mxb = false;
    if (E.blas_linears || sizeof(fp) != 4 || !mx_bfwd_on() || !(E.mixed || (split_fp32(E) && !bs.projected))) return;
    const int64_t C = host.C, ZK = int64_t(bs.Z) * bs.Kp;
    const int np = int(host.ins.size());
    const int64_t zr_n = bs.lf.per_elem ? bs.Z : 1;  // (an elem_linear folded in: G per receiver element)
    std::vector<int64_t> gm;
    for (const auto& pk : bs.fpairs) gm.push_back(bs.lf.ir_out->b[size_t(bs.lf.paths[size_t(pk[1])].second)].mul);
    int64_t total = int64_t(np) * ZK * C;
    for (int64_t m : gm) total += zr_n * ZK * m;
    // plain fp32: for rows of scalars what the two halves leave is kept too (lsm::Seg::ref), up to the last of them
    const bool rests = !E.mixed;
    const int64_t g0 = int64_t(np) * ZK * C;
    int64_t end = 0;
    std::vector<char> low_q, low_g;
    for (int i = 0; i < np; ++i) {
      low_q.push_back(rests && host.ir_out.b[size_t(host.ins[size_t(i)].out_block)].l == 0);
      if (low_q.back()) end = std::max(end, int64_t(i + 1) * ZK * C);
    }
    for (size_t q = 0; q < gm.size(); ++q) {
      low_g.push_back(rests && bs.lf.ir_out->b[size_t(bs.lf.paths[size_t(bs.fpairs[q][1])].second)].l == 0);
      if (low_g.back()) end = std::max(end, g0 + bs.goff[q] + zr_n * ZK * gm[q]);
    }
    bs.mxoff = total;
    bs.mxw.ensure_exact(size_t(2 * total + end));
    bs.mxa.ensure_exact(1);
    bs.mxs.ensure_exact(size_t(np + int64_t(gm.size()) * zr_n));
    for (int i = 0; i < np; ++i)
      mx_split_b(E, bs.Qf.p + int64_t(i) * ZK * C, ZK, C, bs.mxw.p + int64_t(i) * ZK * C, total, bs.mxa.p, bs.mxs.p + i,
                 low_q[size_t(i)]);
    for (size_t q = 0; q < gm.size(); ++q)
      for (int64_t zr = 0; zr < zr_n; ++zr) {
        const int64_t go = bs.goff[q] + zr * ZK * gm[q];
        mx_split_b(E, bs.G.p + go, ZK, gm[q], bs.mxw.p + g0 + go, total, bs.mxa.p, bs.mxs.p + mx_gslot(q, zr), low_g[q]);
      }
    bs.mx = true;
    static const bool bwd = env_int("TM_MX_BBWD", 1) != 0;
    bs.mxb = false;
    if (!bwd) return;
    bs.mxboff = total;
    bs.mxbw.ensure_exact(size_t(2 * total + end));
    bs.mxbs.ensure_exact(size_t(np + int64_t(gm.size()) * zr_n));
    for (int i = 0; i < np; ++i)
      mx_split_b(E, bs.Qt.p + int64_t(i) * ZK * C, C, ZK, bs.mxbw.p + int64_t(i) * ZK * C, total, bs.mxa.p,
                 bs.mxbs.p + i, low_q[size_t(i)]);
    for (size_t q = 0; q < gm.size(); ++q)
      for (int64_t zr = 0; zr < zr_n; ++zr) {
        const int64_t go = bs.goff[q] + zr * ZK * gm[q];
        mx_split_b(E, bs.Gt.p + go, gm[q], ZK, bs.mxbw.p + g0 + go, total, bs.mxa.p, bs.mxbs.p + mx_gslot(q, zr),
                   low_g[q]);
      }
    bs.mxb = true;
  }
  // the exponent slot of pair q's G for receiver element zr (zmap; 0 without an elem_linear)
  int mx_gslot(size_t q, int64_t zr) const {
    return int(int64_t(host.ins.size()) + int64_t(q) * (bs.lf.per_elem ? bs.Z : 1) + zr);
  }
  // the backward products dE/dP = dE/dout Qt (dE/dy Gt: fold), into P's blocks (those of one harmonic block summed),
  // on k_lin_mx; false: not taken (nothing launched)
  bool mx_basis_bwd(CudaEngineImpl& E, bool fold, const fp* go) {
    if (!bs.mxb || !(E.mixed || split_call(E))) return false;
    const int64_t N = E.gv.N, C = host.C, ZK = int64_t(bs.Z) * bs.Kp;
    const int np = int(host.ins.size());
    std::vector<MxGemm> g;
    if (fold) {  // (per element range with that element's Gt, as basis_fold_bwd)
      const Irreps& io = *bs.lf.ir_out;
      const int64_t g0 = int64_t(np) * ZK * C;
      for (size_t q = 0; q < bs.fpairs.size(); ++q) {
        const auto& I = host.ins[size_t(bs.fpairs[q][0])];
        const auto& B = io.b[size_t(bs.lf.paths[size_t(bs.fpairs[q][1])].second)];
        const int64_t d = 2 * B.l + 1;
        basis_ranges(E, B.mul, [&](int64_t n0, int64_t nn, int64_t gs) {
          g.push_back({go + N * B.off + n0 * d * B.mul, bs.mxbw.p + g0 + bs.goff[q] + gs,
                       basis_rows(E, I.sh_off, n0, d), nn * d, ZK, B.mul, mx_gslot(q, gs / (ZK * B.mul)), d == 1});
        });
      }
    } else {
      for (int i = 0; i < np; ++i) {
        const auto& I = host.ins[size_t(i)];
        const auto& B = host.ir_out.b[size_t(I.out_block)];
        g.push_back({go + N * B.off, bs.mxbw.p + int64_t(i) * ZK * C, bs.P.p + int64_t(I.sh_off) * N * ZK,
                     N * (2 * B.l + 1), ZK, C, i, B.l == 0});
      }
    }
    return mx_gemms(E, g, bs.mxboff, bs.mxbs.p, fold && bs.lf.trim40);
  }
  // the forward products, out (C) = sum of P[rows of l] times Qf / G, on k_lin_mx; false: not taken (nothing launched)
  bool mx_basis_fwd(CudaEngineImpl& E, bool fold) {
    if (!bs.mx || !(E.mixed || split_call(E))) return false;
    const int64_t N = E.gv.N, C = host.C, ZK = int64_t(bs.Z) * bs.Kp;
    const int np = int(host.ins.size());
    std::vector<MxGemm> g;
    if (fold) {  // (per element range with that element's G, as basis_fold_fwd)
      const Irreps& io = *bs.lf.ir_out;
      fp* Yo = E.val(bs.lin->out).data.p;
      const int64_t g0 = int64_t(np) * ZK * C;
      for (size_t q = 0; q < bs.fpairs.size(); ++q) {
        const auto& I = host.ins[size_t(bs.fpairs[q][0])];
        const auto& B = io.b[size_t(bs.lf.paths[size_t(bs.fpairs[q][1])].second)];
        const int64_t d = 2 * B.l + 1;
        basis_ranges(E, B.mul, [&](int64_t n0, int64_t nn, int64_t gs) {
          g.push_back({basis_rows(E, I.sh_off, n0, d), bs.mxw.p + g0 + bs.goff[q] + gs,
                       Yo + N * B.off + n0 * d * B.mul, nn * d, B.mul, ZK, mx_gslot(q, gs / (ZK * B.mul)),
                       d == 1});
        });
      }
    } else {
      fp* O = E.val(out).data.p;
      for (int i = 0; i < np; ++i) {
        const auto& I = host.ins[size_t(i)];
        const auto& B = host.ir_out.b[size_t(I.out_block)];
        g.push_back({bs.P.p + int64_t(I.sh_off) * N * ZK, bs.mxw.p + int64_t(i) * ZK * C, O + N * B.off,
                     N * (2 * B.l + 1), C, ZK, i, B.l == 0});
      }
    }
    return mx_gemms(E, g, bs.mxoff, bs.mxs.p, fold && bs.lf.trim40);
  }
  // TM_CONV_BASIS=0 turns the path off; TM_CONV_BASIS_MIN (nodes) and TM_CONV_BASIS_ZMAX (present elements) bound
  // where it is used. On an A100 (MACE-MP-0 medium and MACE-MPA-0; Si and BaTiO3, each structure in its own process,
  // direct and ASE calls; #747, with the products in one launch) in fp64 it is never slower: 40 atoms even, 64-128
  // 1-9% faster, 1000 14%; so there is no fp64 floor (a batch and its systems computed one per call then take the same
  // path). In fp32 its extra launches cost 0.01-0.04 ms per call: 3-11% slower at 40-135 atoms, even at 128, 5-7%
  // faster at 216 and 10-13% at 512-1000 (BaTiO3 320: 3-4%), so the fp32 floor is 200. When every edge kernel warp
  // scanned all of its receiver's edges for one sender element, the scan grew with the elements (per call, a 13
  // 500-atom fcc alloy, fp32, 29 ms, gained 3.1 ms with one element, 2.2 ms with four and 0.7 ms with eight); with
  // more than one element and 2000 or more atoms the warps now read their receiver's edges grouped by element
  // (TM_CONV_BASIS_SEG, basis_seg_now), so each reads only its own.
  // Only the current graph's elements contribute columns to the products. The spline tables and the fit
  // continue to use the union of the elements seen so far.
  // TM_CONV_BASIS: 0 off, any other value on; unset or empty: on (in fp32 too since #747, basis_fp32_default). In
  // fp32 Q and the folded G are formed in double from the radial MLP's unrounded last weights and rounded once, and
  // the forward products run on cuBLAS SGEMM (basis_gemm). With the hidden-layer basis and the linear folded in the
  // largest errors against fp64 over Si 64-32 768 and BaTiO3 20 480 (MACE-MP-0 medium and MPA-0, A100) are within
  // 1.2x of the path off's (energy 0.5-1.2x, forces 0.9-1.0x, stress 0.8-0.85x; before, with X rounded to fp32
  // and 3xTF32 products, MPA-0's energy was 1.9x and its stress per structure up to 4.4x the path off's), and on
  // small random models the RMS error over 30 structure sets within 2x (test_conv_basis_fp32_accuracy; the
  // Gram-Schmidt basis: forces and stress up to 3.3x). Per structure the ratios move by up to 2.5x with the
  // summation order alone (TM_DETERMINISTIC=0) on cells whose error is far below the largest.
  // basis_fp32_default: the default with TM_CONV_BASIS unset in fp32 (false: off unless TM_CONV_BASIS=1)
  static constexpr bool basis_fp32_default = true;
  static int conv_basis_env() {
    static const int v = [] {
      const char* e = std::getenv("TM_CONV_BASIS");
      return !e || !*e ? -1 : std::string(e) == "0" ? 0 : 1;
    }();
    return v;
  }
  // TM_CONV_BASIS_KIND: hidden, the radial MLP's last hidden activations (symmetrix's first-layer basis): with
  // w = U^T phi (U the last layer's weights and bias, K x ncol, full rank K), phi = M w with M = R^-1 Q^T from
  // U^T = Q R, and X = U (|X| ~ 1 to 5 for MACE-MP-0 and MPA-0); gs, the orthonormal basis of a pivoted
  // Gram-Schmidt fit to the columns, for radial MLPs without a linear last layer (|X| up to 2e4). Unset: hidden
  // where it applies, else gs. 0 unset, 1 gs, 2 hidden.
  static int basis_kind() {
    static const int v = [] {
      const char* e = std::getenv("TM_CONV_BASIS_KIND");
      const std::string k = e ? e : "";
      return k == "gs" ? 1 : k == "hidden" ? 2 : 0;
    }();
    return v;
  }
  // smallest row size the basis fit weights by, relative to the largest (TM_CONV_BASIS_FLOOR, default 1e-3; a value
  // of 1 or more is an unweighted fit, the A/B for the weighting)
  static double basis_row_floor() {
    static const double f = [] {
      const char* v = std::getenv("TM_CONV_BASIS_FLOOR");
      return v && *v ? std::atof(v) : 1e-3;
    }();
    return f;
  }
  const COp* producer(const CudaEngineImpl& E, int id) const {
    for (const auto& op : E.ops)
      if (op->out == id) return op.get();
    return nullptr;
  }
  // Once per table (present elements): K basis functions that span the conv's weight columns and the coefficients
  // X expressing each column in them. The columns span at most the radial MLP's last hidden width: the hidden
  // layer itself (X the last layer's weights, the functions recovered from the table's columns), or, where that
  // layer is not linear, pivoted Gram-Schmidt in fp64 on a sample of the table's rows (which are samples of every
  // column on a common grid). The reconstruction is checked on the other rows.
  void basis_prepare(CudaEngineImpl& E) {
    if (bs.projected) {
      bs.X=std::move(bs.full_X);
      bs.K=bs.Kp=64;
      bs.table=nullptr;
    }
    bs.projection_tried=bs.projected=false;
    // Preparation can refill the same spline allocation in place.
    projected_element = -1;
    projected_failed = false;
    if (E.present.size() != 1) {
      projected.give_back();
      projected_columns.give_back();
    }
    bs.ok = false;
    if (conv_basis_env() == 0) return;
    auto no = [&](const std::string& w) {
      bs.why = w;
      if (env_flag("TM_DEBUG")) fprintf(stderr, "conv basis: not used (%s)\n", w.c_str());
    };
    if (conv_basis_env() < 0 && sizeof(fp) == sizeof(float) && !basis_fp32_default && !E.mixed)
      return no("fp32: off unless TM_CONV_BASIS=1");
    const DValue& Hv = E.val(in[0]);
    auto* R = static_cast<CudaRadial*>(E.val(in[2]).provider);
    if (!R || R->exact || R->lazy || !R->table.p) return no("weights are not spline tables");
    if (R->sp.bspline()) return no("B-spline tables");
    if (host.ir_in.b.size() != 1 || host.ir_in.b[0].l != 0 || Hv.needs_grad) return no("input is not species-only scalars");
    const COp* lin = producer(E, in[0]);
    const COp* emb = lin && !lin->in.empty() ? producer(E, lin->in[0]) : nullptr;
    const bool species = lin && (lin->tag == "embed" || (lin->tag == "linear" && emb && emb->tag == "embed"));
    if (!species) return no("input is not embed -> linear");  // (or an embedding: TM_LIN_EMBED)
    const int nY = int(E.val(in[1]).cols);
    if (nY != 4 && nY != 9 && nY != 16 && nY != 25) return no("lmax outside 1-4");
    // each path: scalar input times Y_l into an l output block, entries (M = m2 = m) with one coefficient, so that
    // its product is one GEMM over the rows (n, m)
    bs.cgh.clear();
    std::vector<int> out_hits(host.ir_out.b.size(), 0), y_hits(5, 0);
    for (const auto& I : host.ins) {
      const auto& B = host.ir_out.b[size_t(I.out_block)];
      const int d = 2 * B.l + 1;
      bool ok = int(I.cg.size()) == d && I.sh_off == B.l * B.l && B.l * B.l + d <= nY;
      for (size_t q = 0; ok && q < I.cg.size(); ++q)
        ok = I.m1[q] == 0 && I.M[q] == I.m2[q] && std::abs(I.cg[q] - I.cg[0]) <= 1e-12 * std::abs(I.cg[0]);
      if (!ok) return no("unexpected path");
      bs.cgh.push_back(double(I.cg[0]));
      ++out_hits[size_t(I.out_block)];
      ++y_hits[size_t(B.l)];
    }
    bs.out_once = std::all_of(out_hits.begin(), out_hits.end(), [](int h) { return h == 1; });
    bs.y_once = std::all_of(y_hits.begin(), y_hits.end(), [](int h) { return h <= 1; });
    bs.y_unused.clear();
    for (int l = 0; l * l < nY; ++l)
      if (y_hits[size_t(l)] == 0) bs.y_unused.push_back(l);
    const auto [lo, hi] = w_cols();
    const int64_t ncol = hi - lo, n_out = R->sp.n_out;
    // Device tables can have a sub-row alignment prefix. sp.table points to the first coefficient.
    const int64_t rows = int64_t(R->table.n / size_t(4 * n_out));
    if (ncol <= 0 || rows <= 0) return no("empty table");
    if (bs.table == R->sp.table && bs.table_n == R->table.n && bs.K > 0) {
      // (same table: the elements may have changed, the basis has not)
    } else {
      // Basis fitting uses only this convolution's columns. In the
      // two-plane layout each half-row is a separate pitched copy row.
      const int64_t cs = R->sp.cstride;
      const bool compact = E.sm100 && ncol * 2 <= n_out && lo >= 0 && hi <= n_out &&
                           (cs == 4 || (cs == 2 && R->sp.cdoff == 2 * n_out));
      const int64_t first = compact ? lo : 0, width = compact ? ncol : n_out;
      const int64_t cd = compact && cs == 2 ? 2 * width : R->sp.cdoff;
      std::unique_ptr<fp[]> tab;
      auto coef = [&](int64_t q, int64_t c, int i) -> double {  // the layout DeviceSpline::coef reads
        const fp* row = tab.get() + q * 4 * width;
        c -= first;
        if (sizeof(fp) == sizeof(float)) return double(row[c * 4 + i]);
        return double(i < 2 ? row[c * cs + i] : row[c * cs + cd + (i - 2)]);
      };
      const auto t_fit = std::chrono::steady_clock::now();
      // fit rows: every other table row (value and first coefficients); check rows: the rest
      const int64_t stride = std::max<int64_t>(2, rows / 2048 * 2);
      std::vector<int64_t> fit, chk;
      for (int64_t q = 0; q < rows; ++q) (q % stride == 0 ? fit : (q % stride == stride / 2 ? chk : fit)).push_back(q);
      if (fit.size() > 4096) {
        std::vector<int64_t> f2;
        for (size_t i = 0; i < fit.size(); i += fit.size() / 2048 + 1) f2.push_back(fit[i]);
        fit.swap(f2);
      }
      const int64_t m = int64_t(fit.size()) * 2;
      // The rank is at most the width into the radial MLP's last layer (plus one for a bias) when that layer is
      // linear: kcap. Up to kcap, the fit takes every direction above the table's own rounding (fp32 ~6e-8, fp64
      // ~1e-16 relative): a direction dropped at 3e-7 costs more accuracy than the rounding (MACE-MPA-0, one element:
      // 46 of 64), and one dropped at 1e-11 shows in fp64 forces (a 64-wide random radial MLP: 2e-10). A direction
      // near the rounding has a large T = Rj^-1 column, but its coefficients X are as small, so it adds no error.
      // Without a known kcap the stop stays above the rounding, so that noise does not add columns.
      int kcap = 1 << 30;
      const std::decay_t<decltype(R->host.groups.front().layers.front())>* Lk = nullptr;  // that layer
      int64_t gcol = 0;
      for (const auto& g : R->host.groups)
        if (g.col <= lo && hi <= g.col + g.ncol && !g.layers.empty() && g.post == 0) {
          const auto& L = g.layers.back();
          if (L.act < 0 && L.ln_g.empty()) kcap = int(L.n_in) + (L.b.empty() ? 0 : 1), Lk = &L, gcol = g.col;
        }
      const bool f32 = sizeof(fp) == sizeof(float);
      const bool capped = kcap < (1 << 30);
      const double tol = f32 ? (capped ? 1e-8 : 3e-7) : (capped ? 1e-14 : 1e-11);
      const int kmax = int(std::min<int64_t>(96, ncol / 2));
      std::vector<int> J;      // table columns (relative to lo) the basis is made of
      std::vector<double> Wb;  // [b][k]: b_k = sum_b Wb[b][k] col_{J_b}
      std::vector<double> Xd;  // [k][j]: unrounded device coefficients, col_j = sum_k Xd[k][j] b_k
      int K = 0;
      // the hidden-layer basis (TM_CONV_BASIS_KIND unset or hidden); "" when it applies, else why not
      const int kind = basis_kind();
      std::string hwhy = "TM_CONV_BASIS_KIND=gs";
      if (kind != 1) hwhy = [&]() -> std::string {
        if (!Lk || kcap >= kmax) return "no linear last layer of the radial MLP narrower than " + std::to_string(kmax);
        K = kcap;
        std::vector<double> U(size_t(K) * size_t(ncol));  // [k][j]: weight of hidden k (or the bias) in column j
        for (int k = 0; k < K; ++k)
          for (int64_t j = 0; j < ncol; ++j) {
            const int64_t o = lo - gcol + j;
            U[size_t(k) * size_t(ncol) + size_t(j)] = k < Lk->n_in ? Lk->W[size_t(k * Lk->n_out + o)] : Lk->b[size_t(o)];
          }
        J.resize(size_t(ncol));
        for (int64_t j = 0; j < ncol; ++j) J[size_t(j)] = int(j);
        // Only the projection of U is independent of the spline grid.
        // Retain one host entry per thread and precision (512 KiB), never
        // device pointers, table coefficients or an acceptance decision.
        struct Projection {
          std::vector<double> weights, inverse;
        };
        static thread_local Projection last;
        const bool reuse = (E.sm80 || E.sm100) && K == 64 && ncol == 512 && env_on("TM_BASIS_CHECK_DEVICE") &&
                           !env_flag("TM_DEBUG") && std::fegetround() == FE_TONEAREST;
        if (reuse && last.weights.size() == U.size() &&
            std::memcmp(last.weights.data(), U.data(), U.size() * sizeof(double)) == 0) {
          Wb = last.inverse;
          Xd = std::move(U);
          if (env_flag("TM_PROFILE")) fprintf(stderr, "CUDA reused hidden projection\n");
          return "";
        }
        // U^T = Qm Ru (modified Gram-Schmidt, twice), M = Ru^-1 Qm^T: phi_k = sum_j M[k][j] col_j
        std::vector<double> Qm(U), Ru(size_t(K) * size_t(K), 0.0);  // Qm [k][j] (rows: the columns of U^T)
        for (int k = 0; k < K; ++k) {
          double* qk = Qm.data() + size_t(k) * size_t(ncol);
          for (int pass = 0; pass < 2; ++pass)
            for (int b = 0; b < k; ++b) {
              const double* qb = Qm.data() + size_t(b) * size_t(ncol);
              double d = 0;
              for (int64_t j = 0; j < ncol; ++j) d += qb[j] * qk[j];
              for (int64_t j = 0; j < ncol; ++j) qk[j] -= d * qb[j];
              Ru[size_t(b) * size_t(K) + size_t(k)] += d;
            }
          double nr = 0;
          for (int64_t j = 0; j < ncol; ++j) nr += qk[j] * qk[j];
          nr = std::sqrt(nr);
          if (!(nr > 1e-12 * std::sqrt(double(ncol)))) return "the last layer's weights are not of full rank";
          for (int64_t j = 0; j < ncol; ++j) qk[j] /= nr;
          Ru[size_t(k) * size_t(K) + size_t(k)] = nr;
        }
        std::vector<double> Ri(size_t(K) * size_t(K), 0.0);  // Ru^-1, upper triangular
        for (int k = 0; k < K; ++k) {
          Ri[size_t(k) * size_t(K) + size_t(k)] = 1.0 / Ru[size_t(k) * size_t(K) + size_t(k)];
          for (int b = k - 1; b >= 0; --b) {
            double v = 0;
            for (int c = b + 1; c <= k; ++c) v += Ru[size_t(b) * size_t(K) + size_t(c)] * Ri[size_t(c) * size_t(K) + size_t(k)];
            Ri[size_t(b) * size_t(K) + size_t(k)] = -v / Ru[size_t(b) * size_t(K) + size_t(b)];
          }
        }
        Wb.assign(size_t(ncol) * size_t(K), 0.0);  // Wb[j][k] = M[k][j] = sum_c Ri[k][c] Qm[c][j]
        // Accumulate a contiguous row before transposing it into Wb. Each
        // coefficient sees the same products and increasing c order.
        std::vector<double> row(size_t(ncol), 0.0);
        for (int k = 0; k < K; ++k) {
          std::fill(row.begin(), row.end(), 0.0);
          for (int c = k; c < K; ++c) {
            const double r = Ri[size_t(k) * size_t(K) + size_t(c)];
            for (int64_t j = 0; j < ncol; ++j) row[size_t(j)] += r * Qm[size_t(c) * size_t(ncol) + size_t(j)];
          }
          for (int64_t j = 0; j < ncol; ++j) Wb[size_t(j) * size_t(K) + size_t(k)] = row[size_t(j)];
        }
        if (reuse) last = Projection{U, Wb};
        Xd = std::move(U);
        return "";
      }();
      const bool hidden = hwhy.empty();
      // The hidden basis depends on model weights alone. Its acceptance
      // needs the held-out reconstruction, but row scales only serve the
      // Gram-Schmidt fit and TM_DEBUG diagnostics.
      const bool device_check = (E.sm80 || E.sm100) && hidden && K == 64 && ncol == 512 &&
                                lo >= 0 && hi <= n_out && hi <= INT_MAX && stride <= INT_MAX &&
                                !chk.empty() && chk.size() <= 2048 && !env_flag("TM_DEBUG") &&
                                env_on("TM_BASIS_CHECK_DEVICE");
      std::vector<double> cm, sq;
      if (!device_check) {
        tab.reset(new fp[size_t(rows * 4 * width)]);
        if (compact) {
          const size_t bytes = size_t(width * cs) * sizeof(fp);
          CK(cudaMemcpy2D(tab.get(), bytes, R->sp.table + first * cs, size_t(n_out * cs) * sizeof(fp),
                          bytes, size_t(rows * (4 / cs)), cudaMemcpyDeviceToHost));
        } else {
          CK(cudaMemcpy(tab.get(), R->sp.table, size_t(rows * 4 * width) * sizeof(fp), cudaMemcpyDeviceToHost));
        }
        // Row weights: the weights vanish towards the cutoff, where most edges are. A basis fitted with equal row
        // weights reproduces a small weight there as a cancelling sum of basis terms the size of the weights' largest
        // values, and fp32 rounding of those terms then swamps it. Weighting each table row by its inverse size (over
        // all columns, each relative to its largest entry; floored) makes the basis fit the shape everywhere, so a
        // weight is rebuilt from terms of its own local size.
        cm.resize(size_t(ncol));
        sq.resize(size_t(rows));
        // Stream adjacent columns of a spline row. Each column still sees rows in order.
        for (int64_t q = 0; q < rows; ++q)
          for (int64_t j = 0; j < ncol; ++j)
            cm[size_t(j)] = std::max({cm[size_t(j)], std::abs(coef(q, lo + j, 0)), std::abs(coef(q, lo + j, 1))});
        for (int64_t q = 0; q < rows; ++q)
          for (int64_t j = 0; j < ncol; ++j)
            if (cm[size_t(j)] > 0)
              sq[size_t(q)] = std::max({sq[size_t(q)], std::abs(coef(q, lo + j, 0)) / cm[size_t(j)],
                                        std::abs(coef(q, lo + j, 1)) / cm[size_t(j)]});
        const double sfloor = basis_row_floor();
        for (auto& v : sq) v = std::max(v, sfloor);
      }
      if (!hidden) {
        if (kind == 2) return no("hidden basis: " + hwhy);
        J.clear(), Wb.clear(), K = 0;
        std::vector<double> A(static_cast<size_t>(m * ncol));  // column-major: column j at A[j * m]
        for (int64_t j = 0; j < ncol; ++j)
          for (size_t i = 0; i < fit.size(); ++i) {
            const double w = 1.0 / sq[size_t(fit[i])];
            A[size_t(j * m + 2 * int64_t(i))] = w * coef(fit[i], lo + j, 0);
            A[size_t(j * m + 2 * int64_t(i) + 1)] = w * coef(fit[i], lo + j, 1);
          }
        // each column scaled to unit length (sc[j]), so the stopping test and the check below are per column: a
        // small column is reproduced to the same relative accuracy as a large one
        std::vector<double> nrm(static_cast<size_t>(ncol), 0.0), sc(static_cast<size_t>(ncol), 0.0);
        for (int64_t j = 0; j < ncol; ++j) {
          double a = 0;
          for (int64_t i = 0; i < m; ++i) a += A[size_t(j * m + i)] * A[size_t(j * m + i)];
          if (a > 0) {
            sc[size_t(j)] = std::sqrt(a);
            for (int64_t i = 0; i < m; ++i) A[size_t(j * m + i)] /= sc[size_t(j)];
            nrm[size_t(j)] = 1;
          }
        }
        std::vector<double> Rm;  // [k][ncol]: q_k . column j (before deflation)
        while (int(J.size()) < std::min(kmax, kcap)) {
          int p = -1;
          double best = tol * tol;
          for (int64_t j = 0; j < ncol; ++j)
            if (nrm[size_t(j)] > best) best = nrm[size_t(j)], p = int(j);
          if (p < 0) break;
          double s2 = 0;
          for (int64_t i = 0; i < m; ++i) s2 += A[size_t(p * m + i)] * A[size_t(p * m + i)];
          const double inv = 1.0 / std::sqrt(s2);
          std::vector<double> qv(static_cast<size_t>(m));
          for (int64_t i = 0; i < m; ++i) qv[size_t(i)] = A[size_t(p * m + i)] * inv;
          const size_t k0 = Rm.size();
          Rm.resize(k0 + size_t(ncol));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)  // (columns independent: the same sums in any thread count)
#endif
          for (int64_t j = 0; j < ncol; ++j) {
            double d = 0;
            for (int64_t i = 0; i < m; ++i) d += qv[size_t(i)] * A[size_t(j * m + i)];
            Rm[k0 + size_t(j)] = d;
            double a = 0;
            for (int64_t i = 0; i < m; ++i) {
              A[size_t(j * m + i)] -= d * qv[size_t(i)];
              a += A[size_t(j * m + i)] * A[size_t(j * m + i)];
            }
            nrm[size_t(j)] = a;
          }
          J.push_back(p);
        }
        K = int(J.size());
        if (K == 0 || K >= kmax) return no("weight columns do not have a low-rank basis (rank >= " + std::to_string(kmax) + ")");
        // The basis functions are the orthonormal vectors of the elimination, as functions of r: with the scaled
        // columns a_j = col_j / sc_j, a_J = Q Rj (Rj[a][b] = Rm[a][J[b]], upper triangular in selection order), so
        // b_k = sum_b T[b][k] col_{J_b} / sc_{J_b} with T = Rj^-1, and col_j = sc_j sum_k Rm[k][j] b_k. Unlike the
        // selected columns themselves (coefficients Rj^-1 Rm, up to ~1e3 when columns are close to dependent), the
        // coefficients X[k][j] = sc_j Rm[k][j] are no larger than the columns, so the basis' rounding is not amplified.
        std::vector<double> T(static_cast<size_t>(K) * static_cast<size_t>(K), 0.0);  // [b][k]
        for (int k = 0; k < K; ++k) {
          T[size_t(k) * size_t(K) + size_t(k)] = 1.0 / Rm[size_t(k) * size_t(ncol) + size_t(J[size_t(k)])];
          for (int b = k - 1; b >= 0; --b) {
            double v = 0;
            for (int c = b + 1; c <= k; ++c)
              v += Rm[size_t(b) * size_t(ncol) + size_t(J[size_t(c)])] * T[size_t(c) * size_t(K) + size_t(k)];
            T[size_t(b) * size_t(K) + size_t(k)] = -v / Rm[size_t(b) * size_t(ncol) + size_t(J[size_t(b)])];
          }
        }
        Wb.assign(T.size(), 0.0);
        for (int b = 0; b < K; ++b)
          for (int k = 0; k < K; ++k) Wb[size_t(b) * size_t(K) + size_t(k)] = T[size_t(b) * size_t(K) + size_t(k)] / sc[size_t(J[size_t(b)])];
        Xd.resize(static_cast<size_t>(K) * static_cast<size_t>(ncol));
        for (int k = 0; k < K; ++k)
          for (int64_t j = 0; j < ncol; ++j)
            Xd[size_t(k) * size_t(ncol) + size_t(j)] = sc[size_t(j)] * Rm[size_t(k) * size_t(ncol) + size_t(j)];
      }
      const int nbc = int(J.size());
      if (device_check) {
        // Upload the same matrices that inference will use. Only one
        // maximum per column crosses back to the host.
        bs.Wb.ensure_exact(Wb.size());
        bs.X.ensure_exact(Xd.size());
        CK(cudaMemcpyAsync(bs.Wb.p, Wb.data(), Wb.size() * sizeof(double), cudaMemcpyHostToDevice, E.stream));
        CK(cudaMemcpyAsync(bs.X.p, Xd.data(), Xd.size() * sizeof(double), cudaMemcpyHostToDevice, E.stream));
        DBuf<double> scratch;
        scratch.ensure_exact(chk.size() * 4 * 64 + 512);
        double* errors = scratch.p + chk.size() * 4 * 64;
#if defined(__FP_FAST_FMA)
        constexpr bool fuse = true;
#else
        constexpr bool fuse = false;
#endif
        k_basis_check_project<fuse><<<unsigned(chk.size()), 64, 0, E.stream>>>(
            R->sp, int(lo), int(stride), bs.Wb.p, scratch.p);
        CK(cudaGetLastError());
        k_basis_check_error<fuse><<<512, 128, 0, E.stream>>>(
            R->sp, int(lo), int(stride), int(chk.size()), bs.X.p, scratch.p, errors);
        CK(cudaGetLastError());
        double host_errors[512];
        CK(cudaMemcpyAsync(host_errors, errors, sizeof(host_errors), cudaMemcpyDeviceToHost, E.stream));
        CK(cudaStreamSynchronize(E.stream));
        bs.err = *std::max_element(host_errors, host_errors + 512);
      } else {
        // Store the rounded check matrix transposed so each reconstruction reads consecutive k.
        // Q and G use the original unrounded Xd on the device.
        std::vector<double> Xt(Xd.size());
        double xmax = 0;
        for (int k = 0; k < K; ++k)
          for (int64_t j = 0; j < ncol; ++j) {
            const double x = double(fp(Xd[size_t(k) * size_t(ncol) + size_t(j)]));
            Xt[size_t(j) * size_t(K) + size_t(k)] = x;
            xmax = std::max(xmax, std::abs(x));
          }
        // held-out rows, all four coefficients, with the basis rounded as the device table holds it; error relative to
        // each column's own size
        std::vector<double> emax(static_cast<size_t>(ncol), 0.0), cmax(static_cast<size_t>(ncol), 0.0);
        const size_t nb = chk.size() * 4;
        std::vector<double> bk(nb * size_t(K));  // [check row, coefficient][k]: the basis as the device holds it
        // Accumulate independent columns together to read contiguous spans of Wb.
        // Keep the original order within each dot product and round bk before reconstruction.
        constexpr int block = 16;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (size_t qi = 0; qi < nb; ++qi) {
          const int64_t q = chk[qi / 4];
          const int i = int(qi % 4);
          for (int k = 0; k < K; k += block) {
            const int width = std::min(block, K - k);
            double v[block] = {};
            for (int c = 0; c < nbc; ++c) {
              const double x = coef(q, lo + J[size_t(c)], i);
              const double* w = Wb.data() + size_t(c) * size_t(K) + k;
              for (int d = 0; d < width; ++d) v[d] += w[d] * x;
            }
            for (int d = 0; d < width; ++d) bk[qi * size_t(K) + k + d] = double(fp(v[d]));
          }
        }
        std::vector<double> eloc_j(static_cast<size_t>(ncol), 0.0);  // error relative to the row's own size (sq)
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t j = 0; j < ncol; ++j)
          for (size_t qi = 0; qi < nb; ++qi) {
            const int64_t q = chk[qi / 4];
            double v = 0;
            for (int k = 0; k < K; ++k) v += Xt[size_t(j) * size_t(K) + size_t(k)] * bk[qi * size_t(K) + size_t(k)];
            const double t = coef(q, lo + j, int(qi % 4));
            emax[size_t(j)] = std::max(emax[size_t(j)], std::abs(v - t));
            cmax[size_t(j)] = std::max(cmax[size_t(j)], std::abs(t));
            if (cm[size_t(j)] > 0) eloc_j[size_t(j)] = std::max(eloc_j[size_t(j)], std::abs(v - t) / (cm[size_t(j)] * sq[size_t(q)]));
          }
        bs.err = 0;
        double eloc = 0;
        for (int64_t j = 0; j < ncol; ++j) {
          if (cmax[size_t(j)] > 0) bs.err = std::max(bs.err, emax[size_t(j)] / cmax[size_t(j)]);
          eloc = std::max(eloc, eloc_j[size_t(j)]);
        }
        bs.xmax = xmax;
        bs.eloc = eloc;
      }
      bs.fit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fit).count();
      const double etol = sizeof(fp) == sizeof(float) ? 2e-6 : 1e-12;  // (MACE-MP-0, MPA-0: 6e-7 and 3e-14)
      if (env_flag("TM_PROFILE"))
        fprintf(stderr, "CUDA basis check %s: error %.17g, fit %.3f ms\n",
                device_check ? "device" : "host", bs.err, double(bs.fit_ms));
      if (!(bs.err <= etol)) return no("basis reconstruction error " + std::to_string(bs.err));
      std::vector<int32_t> cols_h(static_cast<size_t>(nbc));
      for (int b = 0; b < nbc; ++b) cols_h[size_t(b)] = int32_t(lo + J[size_t(b)]);
      bs.cols.ensure_exact(size_t(nbc));
      bs.Wb.ensure_exact(Wb.size());
      bs.X.ensure_exact(Xd.size());
      CK(cudaMemcpy(bs.cols.p, cols_h.data(), cols_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
      if (!device_check) {
        CK(cudaMemcpy(bs.Wb.p, Wb.data(), Wb.size() * sizeof(double), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(bs.X.p, Xd.data(), Xd.size() * sizeof(double), cudaMemcpyHostToDevice));
      }
      bs.table = R->sp.table;
      bs.table_n = R->table.n;
      bs.K = K;
      bs.nb = nbc;
      bs.hidden = hidden;
      bs.Kp = (K + 31) / 32 * 32;
      bs.lo = lo;
      bs.ncol = ncol;
    }
    if (bs.K > 96) return no("more than 96 basis columns");
    // the compact table, from the table as it is now (rebuilt on every prepare: the tables may have been refilled)
    bs.bt.ensure_exact(size_t(rows) * 4 * size_t(bs.Kp));
    k_basis_table<<<nblocks(rows * bs.Kp, 256), 256, 0, E.stream>>>(rows, n_out, bs.K, bs.Kp, bs.nb, int(R->sp.cstride),
                                                                    R->sp.cdoff, R->sp.table, bs.cols.p, bs.Wb.p,
                                                                    bs.bt.p);
    CK(cudaGetLastError());
    // per path: first column relative to lo, coefficient
    std::vector<int64_t> woff_h;
    std::vector<fp> cg_h;
    for (size_t i = 0; i < host.ins.size(); ++i) {
      woff_h.push_back(host.ins[i].w_off - bs.lo);
      cg_h.push_back(fp(bs.cgh[i]));
    }
    bs.woff.ensure_exact(woff_h.size());
    bs.cg.ensure_exact(cg_h.size());
    CK(cudaMemcpy(bs.woff.p, woff_h.data(), woff_h.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(bs.cg.p, cg_h.data(), cg_h.size() * sizeof(fp), cudaMemcpyHostToDevice));
    bs.epoch = -1;
    bs.elements.clear();
    for (auto& entry : bs.previous) entry.elements.clear();
    bs.nY = nY;
    basis_fold_prepare(E);
    bs.ok = true;
    bs.why.clear();
    if (env_flag("TM_DEBUG"))
      fprintf(stderr,
              "conv basis: %d of %lld columns span the first layer's weights (rel. error %.2e, local %.2e, max |X| %.2e), "
              "%d elements, fit %.0f ms%s\n",
              bs.K, (long long)bs.ncol, bs.err, bs.eloc, bs.xmax, int(E.present.size()), bs.fit_ms, bs.hidden ? " (hidden layer)" : "");
  }
  // A new graph invalidates replay before its first (uncaptured) call. Read the already mirrored
  // element ranges once then. No device sync, host scan or allocation on subsequent calls.
  bool basis_select(CudaEngineImpl& E, int64_t zmax, bool short_mixed_basis) {
    // Use the active composition, not the union of previously prepared
    // elements. Reject a short graph before allocating its products.
    auto eligible = [&](int64_t z) {
      if (z <= 0 || z > zmax) return false;
      return !short_mixed_basis || (z == 1 && E.live() <= 64 * E.g.N) || (z == 3 && E.live() >= 64 * E.g.N);
    };
    if (bs.epoch == E.graph_epoch) return eligible(bs.Z);
    std::vector<int32_t> active;
    if (tile_rows) {
      active = tile_elements(E);
    } else {
      const auto& ep = E.gv.elem_ptr_h;
      if (ep.size() != size_t(E.n_elements) + 1 || ep.back() != E.g.N) return false;
      for (int e = 0; e < E.n_elements; ++e)
        if (ep[e + 1] > ep[e]) active.push_back(e);
    }
    if (!eligible(int64_t(active.size()))) return false;
    if (active != bs.elements) {
      if (!bs.elements.empty()) {
        auto& cache = bs.previous;
        auto hit = std::find_if(cache.begin(), cache.end(), [&](const auto& x) { return x.elements == active; });
        const size_t slot = hit != cache.end() ? size_t(hit - cache.begin()) : bs.Z > 3 ? 0 : bs.next++ % cache.size();
        std::swap(static_cast<BasisProducts&>(bs), cache[slot]);
      }
      if (active != bs.elements) {
        bs.elements = std::move(active);
        bs.Z = int(bs.elements.size());
        bs.ready = bs.mx = bs.mxb = false;
        bs.zmap_h.assign(size_t(E.n_elements), 0);
        for (int z = 0; z < bs.Z; ++z) bs.zmap_h[bs.elements[z]] = z;
        bs.zmap.ensure_exact(bs.zmap_h.size());
        bs.zel.ensure_exact(bs.elements.size());
        CK(cudaMemcpyAsync(bs.zmap.p, bs.zmap_h.data(), bs.zmap_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
        CK(cudaMemcpyAsync(bs.zel.p, bs.elements.data(), bs.elements.size() * sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
        const int64_t ZK = int64_t(bs.Z) * bs.Kp;
        const size_t nq = host.ins.size() * size_t(ZK) * size_t(host.C);
        bs.hz.ensure_exact(size_t(bs.Z) * size_t(host.C));
        bs.Qf.ensure_exact(nq);
        bs.Qt.ensure_exact(nq);
        const int64_t zr_n = (bs.lf.per_elem || bs.projected) ? bs.Z : 1;
        int64_t n = 0;
        bs.goff.clear();
        for (const auto& pk : bs.fpairs) {
          bs.goff.push_back(n);
          n += zr_n * ZK * bs.lf.ir_out->b[size_t(bs.lf.paths[size_t(pk[1])].second)].mul;
        }
        bs.G.ensure_exact(size_t(n));
        bs.Gt.ensure_exact(size_t(n));
      }
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "conv basis: %d active of %zu prepared elements%s\n",
                bs.Z, E.present.size(), bs.ready ? " (cached)" : "");
    }
    bs.epoch = E.graph_epoch;
    return true;
  }
  // this call: the whole untiled graph, H in place, no halo, no alchemical edge weights, enough nodes, not too many
  // elements, and room for P (an allocation that fails leaves the default path)
#if !defined(__HIPCC__)
  template<bool Mark>
  bool projection_coverage(CudaEngineImpl& E,int nr,double pad){
    if constexpr(Mark){
      bs.projected_rows.ensure_exact(nr+2);
      CK(cudaMemsetAsync(bs.projected_rows.p,0,sizeof(int)*(nr+2),E.stream));
    }else CK(cudaMemsetAsync(bs.projected_rows.p+nr+1,0,sizeof(int),E.stream));
    k_projection_coverage<Mark><<<nblocks(E.gv.N*32,128),128,0,E.stream>>>(E.gv.N,spl(E),
        Mark?E.gv.all_rows():E.gv.rows(),E.gv.sender.p,
        E.gv.species_all.p,E.gv.species.p,E.gv.r.p,nr,bs.projected_rows.p,pad);
    CK(cudaGetLastError());
    int miss=0;
    CK(cudaMemcpyAsync(&miss,bs.projected_rows.p+nr+1,sizeof(int),cudaMemcpyDeviceToHost,E.stream));
    CK(cudaStreamSynchronize(E.stream));
    return !miss;
  }
  static constexpr int64_t projection_max = int64_t(1) << 22;  // atoms (the checks do not depend on the size)
  bool project_basis(CudaEngineImpl& E){
    auto* r = static_cast<CudaRadial*>(E.val(in[2]).provider);
    const int Z=int(E.present.size());
    if(!r || !r->host.per_pair || bs.K!=64 || bs.Kp!=64 || bs.ncol!=512 || bs.nY!=16 || !bs.hidden ||
       r->host.n_int>32768 || r->host.n_int<1 || E.gv.N>projection_max || Z != 3)return false;
    const int nr=int(r->host.n_int);
    constexpr double pad = 0.06;
    // The allocator may reuse an address after a budget or tolerance
    // change. A matching pointer alone does not identify a compact table.
    if (!r->sp.paired_layout() || r->sp.short_lo != 513 || r->sp.short_hi != 1793 ||
        E.basis_scale_table != r->sp.table || bs.lo < 0 || bs.lo + 512 > r->sp.short_lo ||
        bs.lo + 512 > int(E.basis_column_scale.size())) return false;
    if (!projection_coverage<true>(E,nr,pad)) return false;
    std::vector<int> active(nr),seen(nr);
    CK(cudaMemcpyAsync(active.data(),bs.projected_rows.p,active.size()*4,cudaMemcpyDeviceToHost,E.stream));
    CK(cudaStreamSynchronize(E.stream));
    int running=0,used=0;
    for(auto& v:active){running+=v;v=int(running>0);used+=v;}
    std::vector<double> ih;
    std::vector<int> rows,pair,owner,zmap(Z*Z,-1),offsets(1,0);
    for(int i=0;i<Z;i++)for(int j=i;j<Z;++j){
      int a=E.present[i],b=E.present[j],ns=r->host.nsp;
      const auto* map=r->host.pseg_rec.data()+(a*E.n_elements+b)*ns;
      const auto* rev=r->host.pseg_rec.data()+(b*E.n_elements+a)*ns;
      int first=map[0].start,last=first;
      for(int l=0;l<ns;++l){
        if(map[l].start!=last || map[l].n<=0 || rev[l].start!=last || rev[l].n!=map[l].n)return false;
        for(int q=0;q<map[l].n;++q){
          if(last<0 || last>=nr || seen[last])return false;
          if(active[last]){
            rows.push_back(last);
            ih.push_back(map[l].inv_h);
            pair.push_back(int(offsets.size()-1));
            owner.push_back(i*Z+j);
          }
          seen[last++]=1;
        }
      }
      if(int(rows.size())-offsets.back()<32)return false;
      zmap[i*Z+j]=zmap[j*Z+i]=int(offsets.size()-1);
      offsets.push_back(int(rows.size()));
    }
    if(int(rows.size())!=used)return false;
    const int ZZ=Z*Z,np=Z*(Z+1)/2;
    size_t avail=0,total=0;
    if(cudaMemGetInfo(&avail,&total)!=cudaSuccess || avail<(size_t(400)<<20)){cudaGetLastError();return false;}
    DBuf<int> qr,qp,qo,qm,qoff;
    qr.upload(rows.data(),rows.size());
    qp.upload(pair.data(),pair.size());
    qo.upload(owner.data(),owner.size());
    qm.upload(zmap.data(),zmap.size());
    qoff.upload(offsets.data(),offsets.size());
    DBuf<double> inv,scale,work,Q,V,R,d_err;
    inv.upload(ih.data(),ih.size());
    scale.upload(E.basis_column_scale.data()+bs.lo,512);
    work.ensure_exact(used*128);Q.ensure_exact(np*32*64);
    V.ensure_exact(size_t(nr)*128);R.ensure_exact(ZZ*32*512);
    d_err.ensure_exact(1);
    CK(cudaMemsetAsync(d_err.p,0,8,E.stream));
    CK(cudaMemsetAsync(V.p,0,V.n*8,E.stream));
    auto* x=reinterpret_cast<const double*>(bs.X.p);
    auto* t=reinterpret_cast<const double*>(bs.bt.p);
    k_projection_samples<<<nblocks(used*64,128),128,0,E.stream>>>(used,qr.p,inv.p,t,work.p);
    k_pair_qr<<<np,512,0,E.stream>>>(qoff.p,work.p,Q.p);
    k_project_columns<<<nblocks(used*128,128),128,0,E.stream>>>(used,qr.p,qp.p,Q.p,t,V.p);
    k_project_readout<<<nblocks(ZZ*32*512,128),128,0,E.stream>>>(ZZ,qm.p,Q.p,x,R.p);
    k_projection_residual<<<used,512,0,E.stream>>>(r->sp,int(bs.lo),qr.p,qo.p,inv.p,scale.p,V.p,R.p,d_err.p);
    CK(cudaGetLastError());
    double worst=0.;
    CK(cudaMemcpyAsync(&worst,d_err.p,8,cudaMemcpyDeviceToHost,E.stream));
    CK(cudaStreamSynchronize(E.stream));
    const double err=E.spline_err+1.25*worst;
    // The spline's available slack alone can admit too large a
    // perturbation of the folded linear map. Impose an independent cap:
    // measured force changes stay within 4e-8 eV/A up to it and reach 1.1e-7 by 3e-9.
    const bool pass = std::isfinite(err) && err <= E.opt.spline_tol && worst <= 1.5e-9;
    if (env_flag("TM_DEBUG")) fprintf(stderr,"conv basis: projection pad %.2g used %d/%d err %.10g + 1.25 x %.10g pass %d\n",
      pad,used,nr,E.spline_err,worst,int(pass));
    if(!pass)return false;
    bs.table=nullptr;
    bs.K=bs.Kp=32;
    bs.table_rows=nr;
    // bt retains its full allocation for restoring all rows on a miss.
    bs.full_X=std::move(bs.X);
    bs.X=std::move(R);
    CK(cudaMemcpyAsync(bs.projected_rows.p,active.data(),active.size()*4,cudaMemcpyHostToDevice,E.stream));
    CK(cudaMemcpyAsync(bs.bt.p,V.p,V.n*8,cudaMemcpyDeviceToDevice,E.stream));

    CK(cudaStreamSynchronize(E.stream));
    bs.epoch=-1;bs.elements.clear();bs.ready=false;
    for(auto& entry:bs.previous)entry.elements.clear();
    E.spline_err=err;
    return true;
  }
  void restore_basis(CudaEngineImpl& E){
    bs.projected=false;
    bs.K=bs.Kp=64;
    bs.X=std::move(bs.full_X);
    auto* r = static_cast<CudaRadial*>(E.val(in[2]).provider);
    const auto& sp=r->sp;
    k_basis_table<<<nblocks(bs.table_rows*64,256),256,0,E.stream>>>(bs.table_rows,sp.n_out,64,64,bs.nb,
        int(sp.cstride),sp.cdoff,sp.table,bs.cols.p,bs.Wb.p,bs.bt.p);
    CK(cudaGetLastError());
    bs.epoch=-1;bs.elements.clear();bs.ready=false;
    for(auto& entry:bs.previous)entry.elements.clear();
  }
#endif
  // Check the current graph rather than the union of prepared elements.
  // Use the live graph, including all stored padding, rather than the
  // elements already resident on the device from an earlier structure.
  bool short_basis_graph(const CudaEngineImpl& E) const {
    const auto n = E.g.N;
    const bool ampere = E.sm80 && E.n_sm == 108 && (!E.mixed || sm80_short) &&
                         n >= 128 && n <= (E.mixed ? 288 : 300);
    const bool blackwell = E.sm100 && E.n_sm == 148 && E.mixed && n >= 208 && n <= 2LL * E.n_sm;
    if (!short_conv || (!ampere && !blackwell) || sizeof(fp) != 4 || !auto_joint || host.C != 128 ||
        (E.mixed && (!h16_jit || mx16_nout != 1794)) || !auto_scalar_split() ||
        !E.single_schedules() || E.gv.N != n || E.gv.NH != n || E.gv.n0 || E.live() < 32 * n || E.live() > 96 * n ||
        E.halo.on || E.alch || E.geo_tiled || E.y_tiled || E.repeated_weights || E.active_tile_rows ||
        E.energy_tiled || E.checkpoint || E.lr || E.field_model || E.g.counts_only || E.regen_active ||
        !E.tsegs.empty() || !E.out_values.empty() || !E.grad_out_values.empty() || !E.inputs.empty() ||
        env_flag("TM_DETERMINISTIC") || std::getenv("TM_RECV_COMPACT_GY") ||
        std::getenv("TM_RECV_RADIAL")) return false;
    const auto& ep = E.gv.elem_ptr_h;
    if (ep.size() != size_t(E.n_elements) + 1 || ep.front() != 0 || ep.back() != n) return false;
    int z = 0;
    for (int e = 0; e < E.n_elements; ++e) z += ep[e + 1] > ep[e];
    return (z == 1 && E.live() <= 64 * n) ||
           (z == 3 && E.live() >= 64 * n && n >= 180 && ampere && !E.mixed);
  }
  bool short_basis_layout() const {
    static const bool automatic = auto_scalar_split() && !std::getenv("TM_CONV_BASIS_ZMAX") &&
        !std::getenv("TM_CONV_BASIS_KIND") && !std::getenv("TM_CONV_BASIS_FOLD") &&
        !std::getenv("TM_CONV_BASIS_ELEM") && !std::getenv("TM_CONV_BASIS_J") && basis_seg_env() < 0 &&
        !std::getenv("TM_MX_BFWD") && !std::getenv("TM_MX_BBWD") && !linear_tc_override();
    return automatic && host.C == 128 && host.ins.size() == 4 && bs.hidden && bs.nY == 16 &&
           bs.K == 64 && bs.ncol == 512 && bs.lin && bs.lf.per_elem && bs.fpairs.size() == 4 &&
           bs.lf.ir_out->dim == 2048 && !bs.lf.taken();
  }
  // On a full A100, folding the four per-element products into the
  // species basis pays for its setup earlier on short mixed graphs.
  // Keep the normal floor for other layouts and explicit tuning.
  bool short_sm80_basis(const CudaEngineImpl& E) const {
    if (!E.sm80 || E.n_sm != 108 || sizeof(fp) != 4 || !auto_joint || mx16_nout != 1794 ||
        E.g.N < 192 || E.g.N > 288 || !E.single_schedules() || E.live() < 32 * E.g.N || E.live() > 96 * E.g.N ||
        E.repeated_weights || E.active_tile_rows || E.energy_tiled || E.checkpoint || E.lr || E.field_model ||
        !E.out_values.empty() || !E.grad_out_values.empty() || !E.inputs.empty()) return false;
    return short_basis_layout();
  }
  // The basis takes its elements and their features from the owned rows, so a domain's ghosts must not bring
  // an element of their own.
  bool ghosts_in_basis(const CudaEngineImpl& E) const {
    const auto& ep = E.g.elem_ptr_h;
    const size_t ne = size_t(E.n_elements);
    if (!E.whole_view || ep.size() != 2 * ne + 1) return false;
    for (size_t e = 0; e < ne; ++e)
      if (ep[ne + e + 1] > ep[ne + e] && ep[e + 1] == ep[e]) return false;
    return true;
  }
  // P holds N nY Z Kp values: 12 kB per atom for three elements in fp32, 24 kB in fp64 (half of it projected). The plan
  // places it in the node arena where it fits beside the few node values alive at the ends of a call (arena_work). A
  // buffer of its own is not in the tile choice's estimate, so beyond basis_base it is taken only from memory that
  // neither the plan nor the next neighbour list and graph build need, and given back when the graph's size changes
  // (compute) or with the workspace.
  static int64_t basis_base() {
    static const int64_t bytes = std::max<int64_t>(env_int("TM_CONV_BASIS_FREE_MB", 4096), 0) << 20;
    return bytes;
  }
  // (a rebuild frees the whole workspace under 92.4 bytes per edge and 1 GiB, lammps_api.cpp: ask for a little more)
  static size_t basis_room(const CudaEngineImpl& E) {
    return size_t(97.0 * double(std::max<int64_t>(E.g.E, 0))) + (size_t(1) << 30) + size_t(std::max<int64_t>(E.reserve_ext, 0));
  }
  int64_t large_held() const override {
    const int64_t b = int64_t(bs.P.own.n * sizeof(fp));
    return b > basis_base() ? b : 0;
  }
  void release_large(CudaEngineImpl& E) override {
    if (!large_held()) return;
    bs.P.own = DBuf<fp>();
    bs.P.view(nullptr, 0);
    E.stale_graph();  // (a captured graph holds the old address)
  }
  int64_t lists_held() const override { return int64_t((bs.perm.n + bs.seg.n) * sizeof(int32_t)); }
  void release_lists(CudaEngineImpl& E) override {
    // (tiles that group their own edges have lists of their size, basis_seg_now)
    if (bs.perm.n <= size_t(E.tile_max_edges) && bs.seg.n <= size_t(E.active_tile_rows * (bs.Z + 1))) return;
    bs.perm = DBuf<int32_t>();
    bs.seg = DBuf<int32_t>();
    E.stale_graph();
  }
  static int64_t basis_fixed_mb() {
    static const int64_t mb = env_int("TM_CONV_BASIS_MB", -1);
    return mb;
  }
  static int64_t basis_floor(const CudaEngineImpl& E) {
    static const int64_t nmin = env_int("TM_CONV_BASIS_MIN", sizeof(fp) == sizeof(float) ? 200 : 0);
    static const int64_t mx_nmin = env_int("TM_MX_BASIS_MIN", 300);  // mixed precision (#746): from this many nodes
    return E.mixed ? mx_nmin : nmin;
  }
  static int64_t basis_zmax() {
    static const int64_t zmax = env_int("TM_CONV_BASIS_ZMAX", 8);
    return zmax;
  }
  bool basis_folds(const CudaEngineImpl& E) const {  // the linear makes the products itself: this op's output is not used
    auto listed = [&](const std::vector<int>& v) { return std::find(v.begin(), v.end(), out) != v.end(); };
    return bs.lin && !bs.lf.taken() && !listed(E.out_values) && !listed(E.grad_out_values);
  }
  // P for the plan. basis_now decides later whether the call takes the basis path, and allocates where this said none.
  // (A graph without edges yet counts like any other: after a call in tiles the choice between tiles and none is made
  // before the edges, and an untiled call makes them before its plan.)
  int64_t arena_work(const CudaEngineImpl& E, int64_t N, const COp*& last) const override {
    if (!bs.ok || !basis_folds(E) || basis_fixed_mb() == 0 || E.alch || E.halo.on || N < basis_floor(E)) return 0;
    const auto& ep = E.g.elem_ptr_h;
    if (ep.size() != size_t(E.n_elements) + 1 || ep.back() != N) return 0;
    int64_t z = 0;
    for (int e = 0; e < E.n_elements; ++e) z += ep[size_t(e) + 1] > ep[size_t(e)];
    if (z > basis_zmax()) return 0;
    last = bs.lin;
    const int64_t n = N * bs.nY * z * bs.Kp;
    return basis_fixed_mb() > 0 && n * int64_t(sizeof(fp)) > (basis_fixed_mb() << 20) ? 0 : n;
  }
  // Cells in tiles (TM_TILE_BASIS; 0 off): the path in every tile of the first layer. Its output and that output's
  // gradient are unused when the linear makes the products, so their tile buffers hold P, a block of the tile's rows at a
  // time (tile_rows). h_z, Q and G are those of the whole graph, as a tile may lack one of its elements. The choice
  // depends on the call only: every tile takes the path or none does, and the backward pass follows the forward pass.
  int64_t tile_rows = 0;  // rows of P in the current tile's blocks, 0: not a tile on this path
  bool tile_on = false;   // this call's tiles take the path
  // the elements of the graph, in a domain those of its ghosts too (range e of elem_ptr_h holds element e % n_elements)
  std::vector<int32_t> tile_elements(const CudaEngineImpl& E) const {
    const auto& ep = E.g.elem_ptr_h;
    const size_t ne = size_t(std::max(E.n_elements, 1));
    std::vector<int32_t> found;
    if (ep.size() <= ne || (ep.size() - 1) % ne || ep.back() != E.g.N) return found;
    for (size_t e = 0; e < ne; ++e)
      for (size_t k = e; k + 1 < ep.size(); k += ne)
        if (ep[k + 1] > ep[k]) {
          found.push_back(int32_t(e));
          break;
        }
    return found;
  }
  bool tile_basis(const CudaEngineImpl& E, int64_t rows) const override {
    static const bool on = env_on("TM_TILE_BASIS");
    if (!on || !bs.ok || E.tsegs.empty() || rows <= 0 || E.alch || E.domain_tile(rows) || !basis_folds(E) ||
        basis_fixed_mb() == 0 || E.g.N < basis_floor(E)) return false;
    const bool local = std::any_of(E.tsegs.begin(), E.tsegs.end(), [&](const auto& ts) {
      return std::find(ts.local.begin(), ts.local.end(), out) != ts.local.end() &&
             std::find(ts.keep.begin(), ts.keep.end(), out) == ts.keep.end();
    });
    if (!local) return false;
    const int64_t z = int64_t(tile_elements(E).size());
    return z > 0 && z <= basis_zmax() && tile_block(rows, z) > 0;
  }
  // the rows of P that the output of the largest tile has room for
  int64_t tile_block(int64_t rows, int64_t Z) const {
    return rows * host.ir_out.dim / (bs.nY * Z * (bs.projected ? 64 : bs.Kp));
  }
  bool tile_choose(const CudaEngineImpl& E) override {
    return tile_on = tile_basis(E, E.active_tile_rows) && E.h_bound != in[0] &&
                     std::none_of(E.h_list.begin(), E.h_list.end(), [&](const auto& h) { return h.v == in[0]; });
  }
  bool tile_now(CudaEngineImpl& E) {
    tile_rows = 0;
    if (!tile_choose(E)) return false;
#if !defined(__HIPCC__)
    if (bs.projected) restore_basis(E);  // (the projection is that of a whole graph's distances)
#endif
    tile_rows = E.active_tile_rows;
    if (!basis_select(E, basis_zmax(), false)) return tile_rows = 0, tile_on = false;
    tile_split(E);
    bs.seg_now = basis_seg_now(E);
    return true;
  }
  void tile_split(const CudaEngineImpl& E) {  // the current tile's rows in even blocks
    const int64_t n = std::max<int64_t>(E.gv.N, 1), cap = tile_block(E.active_tile_rows, bs.Z), blocks = (n + cap - 1) / cap;
    tile_rows = (n + blocks - 1) / blocks;
  }
  int64_t block_of_rows() const { return tile_rows ? tile_rows : work_rows; }  // (0: P holds all rows)
  bool tile_dv() const override { return tile_on; }
  size_t workspace_bytes() const override { return bs.P.own.n * sizeof(fp); }
  void basis_grad_room(CudaEngineImpl& E) {  // the backward's first use of P
    if (tile_rows) bs.P.view(E.val(out).grad.p, size_t(tile_rows * bs.nY * bs.Z * bs.Kp));
    if (tile_rows || !bs.arena) return;
    if (!work_bwd) throw std::logic_error("conv basis: a backward without its workspace");
    bs.P.view(work_bwd, bs.P.n);
  }
  bool basis_now(CudaEngineImpl& E, bool hx) {
    if (!bs.ok || hx || E.alch || E.halo.on || E.gv.n0 != 0 || E.gv.N != E.g.N ||
        (E.gv.NH != E.g.N && !ghosts_in_basis(E))) return false;
    if (E.geo_tiled || E.y_tiled || !E.tsegs.empty() || E.regen_active || E.g.counts_only || E.h_bound == in[0])
      return false;
    // TM_CONV_BASIS_MB: a fixed limit of P (0: this path off). Unset: any size up to basis_base, and beyond it while a
    // neighbour-list rebuild still fits beside P (basis_room)
    const int64_t fixed_mb = basis_fixed_mb(), zmax = basis_zmax();
#if !defined(__HIPCC__)
    // Only on the qualified three-element, single-system compact table.
    // The per-pair maps require all three elements and a folded consumer.
    if (sizeof(fp) == 8 && (bs.projected ||
        (!bs.projection_tried && E.gv.N >= 4096 && E.present.size() == 3 && E.basis_scale_table &&
         E.opt.spline_tol == 1e-7 && !env_flag("TM_DETERMINISTIC") && !env_flag("TM_GRAPH")))) {
      cudaStreamCaptureStatus cap;
      CK(cudaStreamIsCapturing(E.stream, &cap));
      const auto& ep = E.gv.elem_ptr_h;
      const bool eligible = cap == cudaStreamCaptureStatusNone && bs.lin && !bs.lf.taken() &&
          E.present.size() == 3 && E.g.S == 1 && !E.gexec && E.gv.N <= projection_max && !E.repeated_weights &&
          E.gv.N >= 4096 && E.g.E < (int64_t(1) << 31) &&
          std::find(E.out_values.begin(), E.out_values.end(), out) == E.out_values.end() &&
          std::find(E.grad_out_values.begin(), E.grad_out_values.end(), out) == E.grad_out_values.end() &&
          ep.size() == size_t(E.n_elements + 1) &&
          std::all_of(E.present.begin(), E.present.end(), [&](int z){ return ep[z+1] > ep[z]; });
      if (bs.projected && !eligible) return false;
      if (eligible && !bs.projection_tried) {
        bs.projection_tried = true;
        bs.projected = project_basis(E);
      }
      if (bs.projected && !projection_coverage<false>(E, bs.table_rows, 0)) {
        if (env_flag("TM_DEBUG")) fprintf(stderr, "conv basis: restoring full projection after support miss\n");
        restore_basis(E);
      }
    }
#endif
    const bool below_floor = E.gv.N < basis_floor(E);
    const bool short_mixed_basis = below_floor && E.mixed && short_sm80_basis(E);
    const bool early_basis = below_floor && !short_mixed_basis &&
                             short_basis_graph(E) && short_basis_layout();
    if (below_floor && !short_mixed_basis && !early_basis) {
#if defined(__HIPCC__)
      return false;
#else
      // Dense binary graphs amortise the species projection earlier.
      // Count edges (live()) just as in dense_binary.
      if (sizeof(fp) != 4 || E.mixed || !auto_joint || host.C != 128 || !E.single_schedules() ||
          E.gv.N < 64 || E.live() < 80 * E.g.N || E.live() > 128 * E.g.N || E.present.size() != 2 ||
          E.repeated_weights || E.checkpoint || !conv_order_env() || !conv_loc_env() ||
          env_flag("TM_DETERMINISTIC") || std::getenv("TM_CONV_BASIS_MIN") ||
          std::getenv("TM_FWD_CPT") || std::getenv("TM_FWD_J") || std::getenv("TM_FWD_JW") ||
          std::getenv("TM_FWD_STAGE")) return false;
#endif
    }
    if (!basis_select(E, zmax, short_mixed_basis || early_basis) ||
        (below_floor && !E.mixed && !early_basis && bs.Z != 2)) return false;
    const size_t nP = size_t(work_rows ? work_rows : E.gv.N) * size_t(bs.nY) * size_t(bs.Z) * size_t(bs.Kp);
    if (fixed_mb >= 0 && int64_t(nP * sizeof(fp)) > (fixed_mb << 20)) return false;
    bs.arena = work_fwd && work_n >= int64_t(nP) && basis_folds(E);
    if (bs.arena) {
      if (bs.P.own.p) {
        bs.P.own.give_back();
        E.stale_graph();  // (a captured graph holds the old address)
      }
      bs.P.view(work_fwd, nP);
    } else if (nP > bs.P.own.n) {
      if (bs.P.own.n * sizeof(fp) > size_t(basis_base())) release_large(E);  // (before the free memory is read)
      const size_t beside = fixed_mb < 0 && int64_t(nP * sizeof(fp)) > basis_base() ? basis_room(E) : size_t(256) << 20;
      size_t fr = 0, tot = 0;
      if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || nP * sizeof(fp) / 32 * 33 + beside > fr) {
        cudaGetLastError();
        if (E.whole_view && fixed_mb < 0) E.keep_less(out);
        return false;
      }
      try {
        bs.P.ensure(nP);
      } catch (const std::exception&) {
        cudaGetLastError();
        return false;
      }
    } else {
      bs.P.view(bs.P.own.p, bs.P.own.n);
    }
    bs.seg_now = basis_seg_now(E);
    if (short_mixed_basis && env_flag("TM_DEBUG"))
      fprintf(stderr, "conv basis: SM80 short mixed, N=%lld, Z=%d\n", (long long)E.g.N, bs.Z);
    if (early_basis && env_flag("TM_DEBUG"))
      fprintf(stderr, "conv: early basis, N=%lld, Z=%d\n", (long long)E.g.N, bs.Z);
    return true;
  }
  // Three elements give the grouped basis a second grid dimension
  // even with only two receivers per SM. The joint receiver needs
  // more independent walks at this size to cover device latency.
  static bool short_ternary(const CudaEngineImpl& E) {
    return sizeof(fp) == 4 && E.sm100 && E.g.N >= 2LL * E.n_sm && E.g.N < 3LL * E.n_sm &&
           E.single_schedules() && E.live() >= 32 * E.g.N && E.live() <= row_limit(E) * E.g.N && E.present.size() == 3;
  }
  // The longest average row of the SM100 schedules for moderate rows. In list order it includes the skin: a neighbour
  // list for MD holds up to 1.6 times the edges inside the cutoff, and only those cost arithmetic.
  static int64_t row_limit(const CudaEngineImpl& E) {
    static const int limit = env_int("TM_CONV_ROW_LIMIT", 128);
    return E.sm100 && sizeof(fp) == 4 && E.g.N < 24LL * E.n_sm ? limit : 96;
  }
  // On a full view, group neighbouring receivers by sender species.
  // Split the backward edge scan between warps without splitting any sum.
  bool medium_basis(const CudaEngineImpl& E) const {
    static const bool automatic = !std::getenv("TM_CONV_BASIS_J") && basis_seg_env() < 0;
    const bool blackwell = E.sm100 && (bs.Z == 1 || bs.Z == 3) &&
                           (E.g.N >= 3LL * E.n_sm || (bs.Z == 3 && short_ternary(E)));
    const bool ampere = E.sm80 && sizeof(fp) == 4 && bs.Z == 3 && E.g.N >= 4LL * E.n_sm;
    return automatic && (blackwell || ampere) && conv_atomic_env() && host.C == 128 && bs.nY == 16 && bs.Kp == 64 &&
           E.g.N < 2000 && E.gv.N == E.g.N &&
           E.single_schedules() && E.live() >= 32 * E.g.N && E.live() <= 128 * E.g.N && !E.active_tile_rows &&
           !E.halo.on && !E.geo_tiled && !E.repeated_weights && !E.alch && !E.checkpoint && !E.lr;
  }
  // TM_CONV_BASIS_SEG (#746; 0 off, 1 on; unset: multiple elements from 2000 atoms, or medium_basis): the edge kernels
  // (in fp32 the forward and SM100 striped reverse, basis_launch) read each receiver's edges grouped by sender element (k_basis_seg, once
  // per forward) instead of every warp scanning all of its receiver's edges for its own element, which made the scan
  // grow with the elements (BaTiO3: three times the staging passes of Si per edge) and staged skin edges too. Same
  // edges in the same order per warp: the same bits. MACE-MP-0, BaTiO3 20 480 atoms, A100, basis kernels per call:
  // fp64 0.29 ms less (forward -0.25, backward -0.08, grouping +0.04), fp32 0.05 ms; native calls 0.1-0.5% faster.
  // About even at 2560 atoms, 1-3% slower at 40-320 (one more launch), hence the floor.
  static int basis_seg_env() {
    static const int v = [] {
      const char* e = std::getenv("TM_CONV_BASIS_SEG");
      return !e || !*e ? -1 : std::string(e) == "0" ? 0 : 1;
    }();
    return v;
  }
  bool basis_seg_now(CudaEngineImpl& E) {
    const int env = basis_seg_env();
    if (env == 0 || bs.Z > 31 || E.g.E >= (int64_t(1) << 31)) return false;
    if (env < 0 && (bs.Z < 2 || ((tile_rows ? E.active_tile_rows : E.gv.N) < 2000 && !medium_basis(E)))) return false;
    const size_t ns = size_t(tile_rows ? E.active_tile_rows : E.gv.N) * size_t(bs.Z + 1);
    const size_t ne = size_t(std::max<int64_t>(tile_rows ? E.tile_max_edges : E.g.E, 1));
    if (bs.perm.n < ne || bs.seg.n < ns) {
      try {
        if (tile_rows) {
          bs.perm.ensure_exact(ne);
          bs.seg.ensure_exact(ns);
        } else {
          bs.perm.ensure(ne);
          bs.seg.ensure(ns);
        }
      } catch (const std::exception&) {
        cudaGetLastError();
        bs.perm = DBuf<int32_t>();
        bs.seg = DBuf<int32_t>();
        return false;
      }
      E.stale_graph();  // a captured graph holds the old addresses
    }
    return true;
  }
  template <int NYT, int KPL>
  void basis_launch(CudaEngineImpl& E, const DSpline& sp, bool grad) {
    const DValue& Yv = E.val(in[1]);
    // backward warps per (receiver, species) (TM_CONV_BASIS_J; default: up to 8 while under 16 warps per SM; A100,
    // MACE-MP-0 fp64, 64 Si atoms: 64 -> 21 us)
    static const int jenv = int(env_int("TM_CONV_BASIS_J", 0));
    int J = 1;
    if (grad) {
      if (jenv == 1 || jenv == 2 || jenv == 4 || jenv == 8) J = jenv;
      else
        while (J < 8 && E.gv.N * bs.Z * J < int64_t(E.n_sm) * 16) J *= 2;
    }
    const int64_t Nn = basis_n(E);  // these rows (the whole graph's size chooses the kernels)
    RowRange rows = E.gv.rows();
    rows.begin += basis_r0;
    rows.end += basis_r0;
    const int32_t* const species = E.gv.species.p + basis_r0;
    const int64_t warps = Nn * bs.Z * J;
    const unsigned nb = unsigned((warps + 3) / 4);
    // (a tile's list starts at its first edge, and the next tile's takes its place: the backward pass makes it again)
    int32_t* const edges = bs.seg_now ? bs.perm.p - (tile_rows ? E.row_ptr_h[size_t(E.gv.n0)] : 0) : nullptr;
    const int32_t* perm = edges;
    if ((!grad || tile_rows) && perm && !basis_r0) {  // (all rows at once)
      k_basis_seg<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(E.gv.N, bs.Z, sp, E.gv.rows(), E.gv.sender.p,
                                                                  E.gv.species_all.p, E.gv.species.p, E.gv.r.p,
                                                                  bs.zmap.p, bs.seg.p, edges);
      if (bs.seg_calls++ == 0 && env_flag("TM_DEBUG"))
        fprintf(stderr, "conv basis: edges grouped by sender element (%d elements)\n", bs.Z);
    }
    auto fwd = perm ? k_basis_fwd<NYT, KPL, true> : k_basis_fwd<NYT, KPL, false>;
    // (the general backward reads the groups only in fp64. SM100 below uses them in both precisions.
    // On A100, the original grouped fp32 k_basis_bwd takes more registers, MACE-MP-0's
    // 77 -> 88, one block fewer per SM, and is 6-12% slower on Si 32 768 and BaTiO3 20 480 than the scan, A100)
    const bool dv = grad && (tile_rows ? E.tile_dv : E.dv_on) && NYT == bs.nY;  // (TM_CONV_BWD_FUSE: dE/dvec straight into the engine's)
    // every row of the graph, or a tile of them: the elements are those of the whole graph either way
    const bool whole = tile_rows || (E.gv.N == E.g.N && !E.geo_tiled);
    using RD = std::conditional_t<std::is_same_v<fp, double>, double, float>;  // (dv_f64: double)
    auto bwd = perm && std::is_same_v<fp, double>
                   ? (dv ? k_basis_bwd<NYT, KPL, true, true> : k_basis_bwd<NYT, KPL, true>)
                   : (dv ? (dv_f64() ? k_basis_bwd<NYT, KPL, false, true> : k_basis_bwd<NYT, KPL, false, true, RD>)
                         : k_basis_bwd<NYT, KPL, false>);
    dim3 grid(nb);
    const bool dmma = sizeof(fp) == 8 && E.sm100 && conv_atomic_env() && !jenv &&
                      whole && !E.halo.on && !E.repeated_weights && !E.alch;
    if constexpr (std::is_same_v<fp, float> && NYT == 16 && KPL == 2) {
      // Specialise the existing split for each (receiver, species) warp group.
      // The packed radial reduction also covers dense shells without a permutation.
      if (small_reverse(E) && !perm && dv && !dv_f64() && E.gv.N == E.g.N) {
        if (J == 1) bwd = k_basis_bwd<NYT, KPL, false, true, float, false, 1>;
        if (J == 2) bwd = k_basis_bwd<NYT, KPL, false, true, float, false, 2>;
        if (J == 8) bwd = k_basis_bwd<NYT, KPL, false, true, float, false, 8>;
        if (J == 4) bwd = k_basis_bwd<NYT, KPL, false, true, float, false, 4>;
      }
    }
    if constexpr (NYT == 16 && KPL == 2) {
      if (medium_basis(E) && (perm || (bs.Z == 1 && (sizeof(fp) == 4 || E.present.size() == 1)))) {
        if (!grad) {
          grid = dim3(unsigned((Nn + 3) / 4), unsigned(bs.Z));
          fwd = perm ? k_basis_fwd<16, 2, true, true> : k_basis_fwd<16, 2, false, false, true>;
        } else if (dv) {
          // More independent rows need fewer gradient reloads. In fp64
          // the tensor product consumes eight edges at once.
          if constexpr (sizeof(fp) == 8)
            J = E.gv.N < 4LL * E.n_sm ? 4 : E.gv.N < 8LL * E.n_sm ? 2 : 1;
          else if (E.sm80)
            J = E.gv.N < 8LL * E.n_sm ? 2 : 1;
          else
            J = E.gv.N < 8LL * E.n_sm ? 4 : E.gv.N * bs.Z < 24LL * E.n_sm ? 2 : 1;
          grid = dim3(unsigned((Nn * J + 3) / 4), unsigned(bs.Z));
          auto pick = [&](auto split) {
            constexpr int j = decltype(split)::value;
            if constexpr (sizeof(fp) == 8) {
              if (dmma)
                return perm ? k_basis_bwd<16, 2, true, true, RD, true, j, false, true>
                            : k_basis_bwd<16, 2, false, true, RD, false, j, true, true>;
            }
            return perm ? k_basis_bwd<16, 2, true, true, RD, true, j>
                        : k_basis_bwd<16, 2, false, true, RD, false, j, true>;
          };
          bwd = J == 4 ? pick(std::integral_constant<int, 4>{}) :
                J == 2 ? pick(std::integral_constant<int, 2>{}) : pick(std::integral_constant<int, 1>{});
          if (env_flag("TM_DEBUG"))
            fprintf(stderr, "conv basis: SM%d medium reverse, Z=%d J=%d\n", E.sm80 ? 80 : 100, bs.Z, J);
        }
      }
      // Consecutive warps share one sender species. The A100 forward
      // benefits as soon as the edge groups exist. In the medium
      // window the same grouping cuts redundant scans on the reverse.
      const bool medium_reverse = grad && sizeof(fp) == 4 && E.gv.N <= 48LL * E.n_sm &&
                                  E.gv.N == E.g.N && E.single_schedules() && E.live() >= 32 * E.g.N &&
                                  E.live() <= 128 * E.g.N && !jenv && basis_seg_env() < 0 && conv_atomic_env() &&
                                  !E.halo.on && !E.geo_tiled && !E.repeated_weights && !E.alch &&
                                  !E.active_tile_rows && !E.checkpoint && !E.lr;
      const bool stripe_three = E.sm80 && bs.Z == 3 &&
                                (E.gv.N >= 16384 || (!grad && sm80_basis_stripe) || medium_reverse);
      if ((sm100 || stripe_three) && perm && (!grad || dv) && J == 1 && bs.Z > 1 && E.gv.N >= 2000) {
        grid = dim3(unsigned((Nn + 3) / 4), unsigned(bs.Z));
        if (grad && dmma)
          bwd = k_basis_bwd<NYT, KPL, true, true, RD, true, 0, false, true>;
        else if (grad) bwd = k_basis_bwd<NYT, KPL, true, true, RD, true>;
        else fwd = k_basis_fwd<NYT, KPL, true, true>;
      }
    }
    if constexpr (NYT == 16 && KPL == 2) {
      // A complete one-element view needs no per-edge sender lookup. With one
      // warp per receiver the reverse pass can reuse Y00 for the radial sum,
      // keeping the butterfly order of the separate derivative reduction.
      // basis_select counts the species in this complete view. A previous
      // graph can leave extra species in the prepared spline tables.
      const bool single = bs.Z == 1 && (sizeof(fp) == 4 || E.present.size() == 1);
      if (E.sm100 && single && !perm && E.gv.N >= 4096 && whole && !E.halo.on && !E.repeated_weights && !E.alch) {
        if (!grad) fwd = k_basis_fwd<NYT, KPL, false, false, true>;
        if constexpr (sizeof(fp) == 8) {
          if (dv && J == 1)
            bwd = dmma ? k_basis_bwd<NYT, KPL, false, true, double, false, 1, true, true>
                       : k_basis_bwd<NYT, KPL, false, true, double, false, 1, true>;
        } else if (dv && J == 1 && !dv_f64()) {
          bwd = k_basis_bwd<NYT, KPL, false, true, float, false, 1, true>;
        }
        if (env_flag("TM_DEBUG") && !grad) fprintf(stderr, "conv basis: SM100 single element\n");
      }
    }
    if constexpr (sizeof(fp)==8 && NYT==16 && KPL==1) {
      if (bs.projected && bs.Z==3 && perm && E.present.size()==3 && E.gv.N==E.g.N && !E.halo.on &&
          !E.geo_tiled && !E.repeated_weights && !E.alch && J==1 && (!grad || (dv && dmma))) {
        grid=dim3(unsigned((Nn+3)/4),unsigned(bs.Z));
        if (!grad) fwd=k_basis_fwd<16,1,true,true>;
        else bwd=k_basis_bwd<16,1,true,true,double,true,0,false,true>;
      }
    }
#ifdef TM_BASIS_LOC_CUDA
    if constexpr (sizeof(fp)==4 && NYT==16 && KPL==2) {
      if (!grad && bs.Z==1 && !perm && E.gv.N<=768 && E.gv.N>=256 && E.gv.N==E.g.N &&
          E.g.E>0 && E.g.E<=INT32_MAX && E.gv.n0==0 && !E.halo.on && !E.geo_tiled &&
          !E.repeated_weights && !E.alch && !E.active_tile_rows && !E.checkpoint &&
          E.tsegs.empty() && !E.lr && conv_loc_env() && spline_w(E) && (env_int("TM_FUSE",7)&4) &&
          int64_t(E.loc_q.n)>=E.g.E && int64_t(E.loc_t.n)>=2*E.g.E && E.loc_key.seq != E.loc_seq) {
        // Density fusion already computes these records on compatible models.
        if (std::none_of(E.ops.begin(), E.ops.end(), [](const auto& op) {
              return op->tag == "edge_sum" || op->tag == "node_div";
            })) {
        bool ahead=false;
        for (const auto& op:E.ops) {
          if (op.get()==this) ahead=true;
          else if (auto* cv=dynamic_cast<CConv*>(op.get()); ahead && cv && cv->loc_able(E)) {
            const int64_t os=E.ord_n;
            bool ordered=conv_order_env() && E.ord;
            k_basis_loc<NYT,KPL><<<2*nblocks(E.gv.N*32,128), 128, 0, E.stream>>>(E.gv.N, bs.Z, sp, E.gv.rows(), E.gv.sender.p, E.gv.species_all.p, E.gv.species.p,
                                    E.gv.r.p, Yv.data.p, bs.zmap.p, bs.bt.p, bs.Kp, bs.P.p, bs.seg.p, perm, bs.zel.p,
            cv->spl(E),E.loc_q.p,reinterpret_cast<fp2*>(E.loc_t.p),ordered? E.ord:nullptr,os,
            ordered?reinterpret_cast<fp2*>(E.ord_t):nullptr);
            auto& K=E.loc_key;
            K.seq=E.loc_seq;
            K.R=E.val(cv->in[2]).provider;
            K.snd=E.gv.sender.p;
            K.sp=E.gv.species_all.p;
            K.q=E.loc_q.p;
            if (env_flag("TM_DEBUG")) fprintf(stderr,"conv basis: shared launch with spline lookup\n");
            return;
          }
        }
        }
      }
    }
#endif  // TM_BASIS_LOC_CUDA
#ifdef TM_BASIS_LOC_CUDA
    if constexpr (NYT == 16 && KPL == 2) {
      const bool pair = bs.Z == 1 && E.g.N >= 256 && E.g.N <= 768;
      const bool fold = bs.Z == 3 && E.g.N >= 216 && E.g.N <= 1000 && !E.mixed;
      if (grad && dv && E.dv_first && E.dv_pend_y && E.dv_pend_r && (pair || fold) && !perm && !dv_f64() &&
          E.gv.N == E.g.N && E.gv.n0 == 0 && E.g.S == 1 &&
          E.g.E <= INT32_MAX && E.sh_lmax == 3 && !E.repeated_weights && !E.active_tile_rows && !E.checkpoint &&
          !E.lr && !E.alch && !E.halo.on && E.tsegs.empty() && !E.geo_tiled && !E.y_tiled &&
          !jenv && conv_atomic_env() && !env_flag("TM_DETERMINISTIC") && Yv.grad.p && E.val(E.r_id).grad.p &&
          env_on("TM_TAIL_FOLD") && env_on("TM_FORCES_WARP") && env_on("TM_DVEC_VIR") &&
          !std::getenv("TM_TAIL_FUSE") && !std::getenv("TM_TAIL_SMALL") && spline_w(E)) {
        // A shared spline means both interactions omit exactly the same skin edges.
        // Exclude extra writers to r or Y and any other angular paths.
        int pairs = 0;
        bool compatible = true;
        for (const auto& op : E.ops) {
          if (op.get() == this) continue;
          if (const auto* next = dynamic_cast<const CConv*>(op.get())) {
            ++pairs;
            compatible = compatible && next->in[1] == in[1] && next->in[2] == in[2] && next->low_angular_pair(16);
          } else if (op->tag != "radial") {
            for (int k : op->in)
              if (k == E.r_id || k == E.Y_id) compatible = false;
          }
        }
        if (compatible && pairs == 1) {
          if (fold) {
            // Keep the ordinary species scan and J. Each live edge has one
            // writer, and skipped skin edges retain the zero from backward init.
            bwd = k_basis_bwd<NYT, KPL, false, true, float, false, 0, false, false, BasisFold::Harmonics>;
            if (env_flag("TM_DEBUG"))
              fprintf(stderr, "conv basis: shared angular projection, N=%lld\n", static_cast<long long>(E.g.N));
          } else {
            J = 4;
            grid = dim3(unsigned(E.gv.N));
            bwd = k_basis_bwd<NYT, KPL, false, true, float, false, 4, false, false, BasisFold::Cartesian>;
            if (env_flag("TM_DEBUG")) fprintf(stderr, "conv basis: scalar and vector derivative folded into reverse\n");
          }
          E.dv_pend_y = E.dv_pend_r = false;
          E.dv_pair = true;
        }
      }
    }
#endif
    BasisLoc loc{};
#ifdef TM_BASIS_LOC_CUDA
    if constexpr (NYT == 16 && KPL == 2) {
      // Reuse only the records for this full view, spline provider and position update.
      // The same key guards the angular convolution in loc_run.
      static const bool cached = env_on("TM_SM80_BASIS_LOC") && env_on("TM_GEOM_STAGE") &&
                                 !env_flag("TM_DETERMINISTIC") && !std::getenv("TM_CONV_ORDER") &&
                                 !std::getenv("TM_CONV_LOC") && !std::getenv("TM_FUSE") &&
                                 !std::getenv("TM_CONV_BASIS_SEG") && !std::getenv("TM_CONV_BASIS_J");
      const auto& key = E.loc_key;
      const auto& ep = E.gv.elem_ptr_h;
      if (cached && E.sm80 && E.n_sm == 108 && !E.mixed && !perm && !jenv && (bs.Z == 1 || bs.Z == 3) &&
          grad && !E.dv_pair && dv && !dv_f64() && bs.Kp == 64 && E.g.N >= 192 && E.g.N <= 431 &&
          E.live() >= 32 * E.g.N && E.live() <= 96 * E.g.N && !E.energy_tiled && !E.field_model &&
          E.gv.N == E.g.N && E.gv.NH == E.g.N && !E.gv.n0 && E.single_schedules() &&
          !E.halo.on && !E.alch && !E.active_tile_rows && !E.geo_tiled && !E.y_tiled &&
          !E.repeated_weights && !E.checkpoint && !E.lr && E.tsegs.empty() && !E.regen_active &&
          ep.size() == size_t(E.n_elements + 1) && ep.front() == 0 && ep.back() == E.g.N &&
          E.gv.species_all.p == E.gv.species.p && key.seq == E.loc_seq && key.R == E.val(in[2]).provider &&
          key.snd == E.gv.sender.p && key.sp == E.gv.species_all.p && key.q == E.loc_q.p &&
          E.loc_q.p && E.loc_t.p && int64_t(E.loc_q.n) >= E.g.E && int64_t(E.loc_t.n) >= 2 * E.g.E &&
          !E.g.counts_only && spline_w(E) && bs.elements.size() == size_t(bs.Z)) {
        const int cut1 = int(ep[bs.elements[0] + 1]);
        const int cut2 = bs.Z == 1 ? cut1 : int(ep[bs.elements[1] + 1]);
        loc = {E.loc_q.p, reinterpret_cast<const fp2*>(E.loc_t.p), cut1, cut2};
        bwd = k_basis_bwd<16, 2, false, true, float, false, 0, false, false, BasisFold::None, true>;
        grid = dim3(unsigned((Nn * J + 3) / 4), unsigned(bs.Z));
        if (env_flag("TM_DEBUG")) fprintf(stderr, "conv basis: SM80 cached reverse, Z=%d J=%d\n", bs.Z, J);
      }
    }
#endif
    if (grad && !dv) E.dv_zero_y();
    const int32_t* const seg = perm ? bs.seg.p + basis_r0 * (bs.Z + 1) : bs.seg.p;
    if (!grad)
      fwd<<<grid, 128, 0, E.stream>>>(Nn, bs.Z, sp, rows, E.gv.sender.p, E.gv.species_all.p, species,
                                    E.gv.r.p, Yv.data.p, bs.zmap.p, bs.bt.p, bs.Kp, bs.P.p, seg, perm, bs.zel.p);
    else
      bwd<<<grid, 128, 0, E.stream>>>(Nn, bs.Z, J, sp, rows, E.gv.sender.p, E.gv.species_all.p,
                                    species, E.gv.r.p, Yv.data.p, bs.zmap.p, bs.bt.p, bs.Kp, bs.P.p, Yv.grad.p,
                                    E.val(E.r_id).grad.p, seg, perm, bs.zel.p, E.edge_vec(), dv ? E.edge_dvec() : nullptr, loc);
    if (grad && dv) E.dv_first = false;  // (added to: a later fused writer must add too)
  }
  template <int NYT>
  void basis_launch_k(CudaEngineImpl& E, const DSpline& sp, bool grad) {
    if (bs.Kp == 32) basis_launch<NYT, 1>(E, sp, grad);
    else if (bs.Kp == 64) basis_launch<NYT, 2>(E, sp, grad);
    else basis_launch<NYT, 3>(E, sp, grad);
  }
  void basis_edges(CudaEngineImpl& E, bool grad) {
    const DSpline sp = spl(E);
    switch (bs.nY) {
      case 4: basis_launch_k<4>(E, sp, grad); break;
      case 9: basis_launch_k<9>(E, sp, grad); break;
      case 16: basis_launch_k<16>(E, sp, grad); break;
      default: basis_launch_k<25>(E, sp, grad); break;
    }
    CK(cudaGetLastError());
  }
  // C[m, n] (= or +=) A[m, k] B[k, n], all row-major and dense, where lin_gemms does not apply: fp32 on the 3xTF32
  // tensor-core kernel (tc_gemm, TM_REX_TC=1), or (sgemm) on cuBLAS. In fp32 the products take lin_gemms' plain-FMA
  // kernel since #747 (one launch each way; TM_LIN_BIG=0: one cuBLAS GEMM per path). Never 3xTF32 in the forward:
  // its sums over the basis terms cancel, and 3xTF32's rounding there is biased enough to show in sums over all atoms
  // (fp32 against fp64, with Q and G from unrounded X: MACE-MPA-0 energy 1.9x the path off's, compressed Si stress
  // 3.2x; cuBLAS: 1.0x and 1.8x). 3xTF32 in the backward (TM_REX_TC=1) changes no error above the run-to-run spread.
  void basis_gemm(CudaEngineImpl& E, int64_t m, int64_t n, int64_t k, const fp* A, const fp* B, fp* C, bool acc,
                  bool sgemm = false) {
    if (!acc && !sgemm && tc_gemm(E, m, n, k, A, B, C, n)) return;
    E.gemm(false, false, m, n, k, fp(1), A, k, B, n, acc ? fp(1) : fp(0), C, n);
  }
  // the forward products in one launch (lin_gemms, #763): fp64, and fp32 on its plain-FMA kernel (#747); with
  // TM_REX_TC=1 fp32 would run them on 3xTF32 (k_lin_tc2), which the forward avoids (basis_gemm): one cuBLAS GEMM
  // per path there
  static bool basis_fwd_gemms(CudaEngineImpl& E, const std::vector<LinGemm>& lg, const LinScale* sc = nullptr, bool trim40 = false) {
    static const bool rex = env_flag("TM_REX_TC");
    return (std::is_same_v<fp, double> || !rex) && lin_gemms(E, lg, sc, false, trim40);
  }
  // TM_BASIS_DIV (0 off): a node_div folded into the basis path's folded linear scales in the products' kernels (its
  // outputs forward, the dE/dy rows as they are read backward; the node_div's arithmetic, so the same bits) instead of
  // passes over y and dE/dy in place. fp32 too since #746 (k_lin_simt scales as k_lin_dmma does; not with TM_REX_TC=1,
  // whose 3xTF32 kernel does not scale and keeps the passes)
  bool basis_div(CudaEngineImpl& E, LinScale& sc, int mode) {
    if constexpr (!std::is_same_v<fp, double>)
      if (env_flag("TM_REX_TC")) return false;
    static const bool on = env_on("TM_BASIS_DIV");
    if (!on || !bs.lf.div_scale || !bs.lf.div_scale(E, sc)) return false;
    sc.mode = mode;
    sc.N = E.gv.N;
    return true;
  }
  void basis_div_said(int mode) {
    static bool said[3] = {};
    if (!said[mode] && env_flag("TM_DEBUG"))
      fprintf(stderr, "conv basis: the folded node_div scaled in the products (%s)\n", mode == 1 ? "forward" : "backward");
    said[mode] = true;
  }
  // Q and G for the products on tcgen05: from their float64 values, which three fp16 numbers keep to more than fp32
  void tc5_basis(CudaEngineImpl& E) {
    if (!tc5_wanted(E) || !E.tc5.ready) return;
    const int64_t C = host.C, ZK = int64_t(bs.Z) * bs.Kp, np = int64_t(host.ins.size());
    const int zn = (bs.lf.per_elem || bs.projected) ? bs.Z : 1;
    auto width = [&](size_t q) { return int64_t(bs.lf.ir_out->b[size_t(bs.lf.paths[size_t(bs.fpairs[q][1])].second)].mul); };
    int64_t bytes = np * (tc5_bytes(ZK, C) + tc5_bytes(C, ZK)), factors = np * (tc5_factors(ZK, C) + tc5_factors(C, ZK));
    int64_t largest = np * ZK * C;
    for (size_t q = 0; q < bs.fpairs.size(); ++q) {
      const int64_t M = width(q);
      bytes += zn * (tc5_bytes(ZK, M) + tc5_bytes(M, ZK));
      factors += zn * (tc5_factors(ZK, M) + tc5_factors(M, ZK));
      largest = std::max(largest, ZK * M);
    }
    bs.tc5_w.ensure_exact(size_t(bytes));
    bs.tc5_f.ensure_exact(size_t(factors));
    bs.exact.ensure_exact(size_t(largest));
    unsigned char* w = bs.tc5_w.p;
    float* f = bs.tc5_f.p;
    auto pack = [&](const double* B, const fp* forward, const fp* backward, int64_t n) {  // B [ZK][n]
      for (const bool back : {false, true}) {
        const int64_t k = back ? n : ZK, m = back ? ZK : n;
        tc5_pack(E, B, 1, k, m, back, w, f);
        E.tc5.packs[{back ? backward : forward, false}] = {w, f, k, m};
        w += tc5_bytes(k, m);
        f += tc5_factors(k, m);
      }
    };
    k_basis_q<double><<<nblocks(np * ZK * C, 256), 256, 0, E.stream>>>(int(np), bs.Z, bs.K, bs.Kp, bs.ncol, int(C), bs.X.p, bs.hz.p,
                                                                       bs.woff.p, bs.cg.p, bs.exact.p, nullptr);
    for (int64_t p = 0; p < np; ++p) pack(bs.exact.p + p * ZK * C, bs.Qf.p + p * ZK * C, bs.Qt.p + p * ZK * C, C);
    for (size_t q = 0; q < bs.fpairs.size(); ++q) {
      const auto [p, k] = bs.fpairs[q];
      const int64_t M = width(q), Mi = bs.lf.ir_in->b[size_t(bs.lf.paths[size_t(k)].first)].mul;
      for (int zr = 0; zr < zn; ++zr) {
        const fp* W = bs.lf.W[size_t(k)] + (bs.lf.per_elem ? int64_t(bs.elements[zr]) * Mi * M : 0);
        k_basis_g<double><<<nblocks(ZK * M, 256), 256, 0, E.stream>>>(bs.Z, bs.K, bs.Kp, bs.ncol, int(C), int(M), bs.projected ? zr : -1,
                                                                      bs.X.p, bs.hz.p, host.ins[size_t(p)].w_off - bs.lo,
                                                                      bs.cgh[size_t(p)], W, bs.exact.p, nullptr);
        const int64_t go = bs.goff[q] + zr * ZK * M;
        pack(bs.exact.p, bs.G.p + go, bs.Gt.p + go, M);
      }
    }
    CK(cudaGetLastError());
  }
  // h_z, Q and the folded G for the elements with nodes in this call, when one of them has none yet (h_z is a
  // per-element constant: the input is embed -> linear of the species)
  void basis_hzq(CudaEngineImpl& E) {
    const int64_t N = tile_rows ? E.g.N : E.gv.N, C = host.C, ZK = int64_t(bs.Z) * bs.Kp;
    if (bs.ready) return;
    const int np = int(host.ins.size());
    k_basis_hz<<<unsigned((N + 7) / 8), 256, 0, E.stream>>>(N, int(C), E.val(in[0]).data.p,
                                                           tile_rows ? E.g.species.p : E.gv.species.p, bs.zmap.p,
                                                           bs.hz.p);
    const int64_t nq = int64_t(np) * ZK * C;
    k_basis_q<<<unsigned((nq + 255) / 256), 256, 0, E.stream>>>(np, bs.Z, bs.K, bs.Kp, bs.ncol, int(C), bs.X.p,
                                                              bs.hz.p, bs.woff.p, bs.cg.p, bs.Qf.p, bs.Qt.p);
    for (size_t q = 0; q < bs.fpairs.size(); ++q) {
      const auto [p, k] = bs.fpairs[q];
      const int M = bs.lf.ir_out->b[size_t(bs.lf.paths[size_t(k)].second)].mul;
      // per receiver element (an elem_linear, TM_CONV_BASIS_ELEM): G_zr from that element's weights, zr = zmap[el]
      for (int zr = 0; zr < ((bs.lf.per_elem || bs.projected) ? bs.Z : 1); ++zr) {
        const int32_t el = bs.elements[zr];
        const int64_t Mi = bs.lf.ir_in->b[size_t(bs.lf.paths[size_t(k)].first)].mul;
        const fp* W = bs.lf.W[size_t(k)] + (bs.lf.per_elem ? int64_t(el) * Mi * M : 0);
        const int64_t go = bs.goff[q] + zr * ZK * M;
        k_basis_g<<<nblocks(ZK * M, 256), 256, 0, E.stream>>>(bs.Z, bs.K, bs.Kp, bs.ncol, int(C), M, bs.projected ? zr : -1, bs.X.p, bs.hz.p,
                                                             host.ins[size_t(p)].w_off - bs.lo, bs.cgh[size_t(p)], W,
                                                             bs.G.p + go, bs.Gt.p + go);
      }
    }
    CK(cudaGetLastError());
    mx_basis_split(E);
    tc5_basis(E);
    bs.ready = true;
  }
  // TM_CONV_BASIS_FOLD (default on in fp64 and with the hidden-layer basis; 0 off, 1 on): when this conv's output is read by one plain linear alone (and is no
  // output of the call), out[block] W of that linear is P[rows of l] G with G = Qf W (k_basis_g), so the conv
  // output and the linear's own products are skipped; the linear's hook runs those products in its place
  void basis_fold_prepare(CudaEngineImpl& E) {
    // (unset: on in fp64 and with the hidden-layer basis; off in fp32 with the Gram-Schmidt basis, where G's sums
    // over the basis terms cancel more than the two products' apart: MACE-MPA-0 energy ~2x, stress ~1.7x the
    // unfolded error against fp64; with the hidden-layer basis folding halves MACE-MPA-0's fp32 stress error)
    static const int fenv = [] {
      const char* e = std::getenv("TM_CONV_BASIS_FOLD");
      return !e || !*e ? -1 : std::string(e) != "0" ? 1 : 0;
    }();
    const bool on = fenv < 0 ? sizeof(fp) == sizeof(double) || bs.hidden : fenv == 1;
    if (bs.lin) {  // (the previous preparation's linear: hook off)
      LinearFoldView f;
      linear_fold(*bs.lin, f, {});
    }
    bs.lin = nullptr;
    bs.fpairs.clear();
    bs.goff.clear();
    if (!on) return;
    COp* L = nullptr;
    int readers = 0;
    for (const auto& op : E.ops)
      if (std::find(op->in.begin(), op->in.end(), out) != op->in.end()) ++readers, L = op.get();
    if (readers != 1 || (L->tag != "linear" && L->tag != "elem_linear") || L->in.empty() || L->in[0] != out)
      return;  // (in[1]: a folded rho)
    LinearFoldView f;
    if (!linear_fold(*L, f, {})) return;
    const auto& bo = host.ir_out.b;
    if (f.ir_in->b.size() != bo.size()) return;
    for (size_t b = 0; b < bo.size(); ++b)
      if (f.ir_in->b[b].l != bo[b].l || f.ir_in->b[b].mul != bo[b].mul) return;
    for (size_t p = 0; p < host.ins.size(); ++p)
      for (size_t k = 0; k < f.paths.size(); ++k)
        if (f.paths[k].first == host.ins[p].out_block) {
          if (f.ir_out->b[size_t(f.paths[k].second)].l != bo[size_t(host.ins[p].out_block)].l) return;
          bs.fpairs.push_back({int(p), int(k)});
        }
    if (bs.fpairs.empty()) return;
    if (bs.fpairs.size() != 4) f.trim40 = false;
    for (int i = 0; f.trim40 && i < 4; ++i)
      f.trim40 = bs.fpairs[i][1] == i;
    bs.lf = f;
    bs.lin = L;
    linear_fold(*L, f, [this](CudaEngineImpl& Ex, bool bwd) { return bwd ? basis_fold_bwd(Ex) : basis_fold_fwd(Ex); });
  }
  // a pair's product in pieces (first node, nodes, offset into the pair's G of M columns): the whole block, or for an
  // elem_linear (TM_CONV_BASIS_ELEM) one per element range of the nodes (E.gv.elem_ptr_h: range e holds element e %
  // n_elements) with that element's G, as CLinear runs its per-element GEMMs
  template <class F> void basis_ranges(CudaEngineImpl& E, int64_t M, F&& f) const {
    const int64_t r0 = basis_r0, r1 = r0 + basis_n(E), ZK = int64_t(bs.Z) * bs.Kp;
    if (!(bs.lf.per_elem || bs.projected)) {
      f(r0, r1 - r0, int64_t(0));
      return;
    }
    const auto& ep = E.gv.elem_ptr_h;
    for (size_t e = 0; e + 1 < ep.size(); ++e) {
      const int64_t a = std::max<int64_t>(ep[e], r0), b = std::min<int64_t>(ep[e + 1], r1);
      if (b <= a) continue;
      const size_t el = e % size_t(std::max(E.n_elements, 1));
      f(a, b - a, int64_t(bs.zmap_h[el]) * ZK * M);
    }
  }
  // Blocks of receivers (TM_CONV_BLOCKS): P holds the rows [basis_r0, basis_r0 + basis_rn) only, and the linear's hook runs
  // the edge kernels too, block by block (work_rows, set by the plan: the rows of a block, 0: P holds all rows)
  int64_t basis_r0 = 0, basis_rn = 0;
  int64_t basis_n(const CudaEngineImpl& E) const { return basis_rn ? basis_rn : E.gv.N; }
  // P's rows of the nodes from n0 on, for the harmonics of degree l (d = 2 l + 1) from sh_off on
  fp* basis_rows(const CudaEngineImpl& E, int64_t sh_off, int64_t n0, int64_t d) const {
    return bs.P.p + (sh_off * basis_n(E) + (n0 - basis_r0) * d) * bs.Z * bs.Kp;
  }
  template <class Run>
  void basis_blocks(CudaEngineImpl& E, Run&& run) {
    const int64_t rows = block_of_rows();
    if (!rows) return run();
    for (int64_t r0 = 0; r0 < E.gv.N; r0 += rows) {
      basis_r0 = r0;
      basis_rn = std::min<int64_t>(rows, E.gv.N - r0);
      if (E.sph_rows) E.sph_block(r0, r0 + basis_rn);
      run();
    }
    basis_r0 = basis_rn = 0;
  }
  bool basis_in_blocks() const override { return bs.ok && bs.lin; }
  [[noreturn]] static void split_scale() {
    throw std::logic_error("conv basis: some blocks of receivers scale by the node_div and some do not; set TM_CONV_BLOCKS=0 "
                           "and report this");
  }
  // the linear's forward: its output blocks from P (blocks no pair writes: zero; the first pair into one overwrites)
  bool basis_fold_fwd(CudaEngineImpl& E) {
    if (!bs.fwd || !bs.folded) return false;
    if (projected_live) { projected_launch(E, false); return true; }
    const int64_t N = E.gv.N, ZK = int64_t(bs.Z) * bs.Kp;
    const Irreps& io = *bs.lf.ir_out;
    fp* Yo = E.val(bs.lin->out).data.p;
    std::vector<char> write(io.b.size(), 1);
    for (const auto& pk : bs.fpairs) write[size_t(bs.lf.paths[size_t(pk[1])].second)] = 2;
    for (size_t b = 0; b < io.b.size(); ++b)
      if (write[b] == 1) CK(cudaMemsetAsync(Yo + N * io.b[b].off, 0, sizeof(fp) * size_t(N * io.block_dim(int(b))), E.stream));
    int scaled = 0;  // whether the products scaled by the node_div: 1 no, 2 yes
    basis_blocks(E, [&] {
      if (block_of_rows()) basis_edges(E, false);
      std::vector<char> first = write;
      std::vector<LinGemm> lg;  // all products in one launch (#763), the pairs into one block summed in registers
      for (size_t q = 0; q < bs.fpairs.size(); ++q) {
        const auto& I = host.ins[size_t(bs.fpairs[q][0])];
        const auto& B = io.b[size_t(bs.lf.paths[size_t(bs.fpairs[q][1])].second)];
        const int64_t d = 2 * B.l + 1;
        basis_ranges(E, B.mul, [&](int64_t n0, int64_t nn, int64_t gs) {
          lg.push_back({basis_rows(E, I.sh_off, n0, d), bs.G.p + bs.goff[q] + gs,
                        Yo + N * B.off + n0 * d * B.mul, nn * d, B.mul, ZK, n0, nn});
        });
      }
      LinScale sc;  // (mixed, #746: the split-fp16 products do not scale; the node_div then runs as a pass)
      const bool mx = mx_basis_fwd(E, true);
      const bool scf = !mx && basis_div(E, sc, 1);
      const bool one = mx || basis_fwd_gemms(E, lg, scf ? &sc : nullptr, bs.lf.trim40);
      for (size_t q = 0; q < bs.fpairs.size() && !one; ++q) {
        const auto& I = host.ins[size_t(bs.fpairs[q][0])];
        const int ob = bs.lf.paths[size_t(bs.fpairs[q][1])].second;
        const auto& B = io.b[size_t(ob)];
        const int64_t d = 2 * B.l + 1;
        basis_ranges(E, B.mul, [&](int64_t n0, int64_t nn, int64_t gs) {
          basis_gemm(E, nn * d, B.mul, ZK, basis_rows(E, I.sh_off, n0, d), bs.G.p + bs.goff[q] + gs,
                     Yo + N * B.off + n0 * d * B.mul, first[size_t(ob)] == 0, true);
        });
        first[size_t(ob)] = 0;
      }
      const int sc_now = one && scf ? 2 : 1;
      if (scaled && scaled != sc_now) split_scale();
      scaled = sc_now;
    });
    if (scaled != 2) bs.lf.div_fwd(E, Yo);  // (a node_div folded into the linear, #751: its scale, as the linear applies it)
    else basis_div_said(1);
    if (bs.fold_calls++ == 0 && env_flag("TM_DEBUG"))
      fprintf(stderr, "conv basis: linear folded (%zu products%s)\n", bs.fpairs.size(), bs.lf.per_elem ? ", per element" : "");
    return true;
  }
  // the linear's backward: dE/dP = dE/dout_linear Gt into P's buffer (harmonic blocks no pair reads: zero)
  bool basis_fold_bwd(CudaEngineImpl& E) {
    if (tile_on) {  // (each tile's backward pass clears what the forward pass of all tiles set)
      bs.fwd = bs.folded = true;
      tile_split(E);
    }
    if (!bs.fwd || !bs.folded) return false;
    if (projected_live) { projected_launch(E, true); return true; }
    basis_grad_room(E);
    const int64_t N = E.gv.N, ZK = int64_t(bs.Z) * bs.Kp;
    const Irreps& io = *bs.lf.ir_out;
    const fp* GY = E.val(bs.lin->out).grad.p;
    std::vector<int> hits(size_t(bs.nY), 0);  // pairs per harmonic block (index l^2)
    for (const auto& pk : bs.fpairs) ++hits[size_t(host.ins[size_t(pk[0])].sh_off)];
    LinScale sc;  // (TM_BASIS_DIV: the products scale dE/dy's rows as they read them, when they run in one launch;
                  // not the split-fp16 products of mixed precision, #746: dE/dy is scaled in place for them)
    const bool mx = bs.mxb && (E.mixed || split_call(E));
    const bool div = !mx && basis_div(E, sc, 2);  // (before div_bwd, which clears what this reads)
    int divided = 0;  // the node_div's pass over the whole rows ran: 1 they are scaled, 2 the products scale them
    basis_blocks(E, [&] {
      std::vector<LinGemm> lg;  // all products in one launch (#763), the pairs into one harmonic block summed in registers
      for (size_t q = 0; q < bs.fpairs.size(); ++q) {
        const auto& I = host.ins[size_t(bs.fpairs[q][0])];
        const auto& B = io.b[size_t(bs.lf.paths[size_t(bs.fpairs[q][1])].second)];
        const int64_t d = 2 * B.l + 1;
        basis_ranges(E, B.mul, [&](int64_t n0, int64_t nn, int64_t gs) {
          lg.push_back({GY + N * B.off + n0 * d * B.mul, bs.Gt.p + bs.goff[q] + gs,
                        basis_rows(E, I.sh_off, n0, d), nn * d, ZK, B.mul, n0, nn});
        });
      }
      const bool scb = div && lin_gemms(E, lg, &sc, true);
      if (!divided) bs.lf.div_bwd(E, !scb);  // (a folded node_div: dE/drho, and dE/dy scaled in place to what the products read)
      else if (scb != (divided == 2)) split_scale();
      divided = scb ? 2 : 1;
      const bool one = (mx && mx_basis_bwd(E, true, GY)) || lin_gemms(E, lg, scb ? &sc : nullptr, false, bs.lf.trim40);
      if (scb && !one) throw std::runtime_error("conv basis: the products refused the node_div scale they accepted");
      if (scb) basis_div_said(2);
      const bool once = one || std::none_of(hits.begin(), hits.end(), [](int h) { return h > 1; });
      const int64_t Np = basis_n(E);
      if (!once) CK(cudaMemsetAsync(bs.P.p, 0, size_t(Np * bs.nY * ZK) * sizeof(fp), E.stream));
      else
        for (int l = 0; l * l < bs.nY; ++l)
          if (hits[size_t(l * l)] == 0)
            CK(cudaMemsetAsync(bs.P.p + int64_t(l * l) * Np * ZK, 0, size_t(Np * (2 * l + 1) * ZK) * sizeof(fp), E.stream));
      for (size_t q = 0; q < bs.fpairs.size() && !one; ++q) {
        const auto& I = host.ins[size_t(bs.fpairs[q][0])];
        const auto& B = io.b[size_t(bs.lf.paths[size_t(bs.fpairs[q][1])].second)];
        const int64_t d = 2 * B.l + 1;
        basis_ranges(E, B.mul, [&](int64_t n0, int64_t nn, int64_t gs) {
          basis_gemm(E, nn * d, ZK, B.mul, GY + N * B.off + n0 * d * B.mul, bs.Gt.p + bs.goff[q] + gs,
                     basis_rows(E, I.sh_off, n0, d), !once);
        });
      }
      if (block_of_rows()) basis_edges(E, true);
    });
    bs.dp_ready = true;
    return true;
  }
  // A single bounded table per eligible convolution, prepared outside
  // graph capture and independent of changing positions and neighbour
  // lists. Keep the previous schedule for deterministic or explicitly
  // tuned calls, alternate layouts, and requests for internal gradients.
  DBuf<fp> projected;
  DBuf<int32_t> projected_columns;
  int projected_element = -1;
  bool projected_failed = false, projected_live = false;
  bool projected_forward(CudaEngineImpl& E, bool hx) {
#ifdef TM_BASIS_LOC_CUDA
    static const bool on = conv_atomic_env() && !env_flag("TM_DETERMINISTIC") && !std::getenv("TM_CONV_BWD_FUSE") &&
      !std::getenv("TM_CONV_L0_RLB") && !linear_tc_override() && !std::getenv("TM_CONV_BASIS_FOLD") &&
      !std::getenv("TM_CONV_ATOMIC") && !std::getenv("TM_CONV_BASIS") && !std::getenv("TM_CONV_BASIS_MIN") &&
      !std::getenv("TM_MX_BASIS_MIN") && !std::getenv("TM_CONV_BASIS_ZMAX") && !std::getenv("TM_MX_H16") &&
      !std::getenv("TM_CONV_L0") && !std::getenv("TM_LIN_SMALL") && !std::getenv("TM_RECV_Y00") &&
      !std::getenv("TM_CONV_FUSE") && !std::getenv("TM_CONV_ORDER") && !std::getenv("TM_FUSE");
    if (!on || projected_failed || E.gv.N < 24 || E.gv.N > 128 || !bs.ok || !bs.lin ||
        E.present.empty() || E.alch || E.halo.on || hx || E.lr || E.repeated_weights ||
        E.gv.n0 || E.gv.N != E.g.N || E.gv.NH != E.g.N || E.g.counts_only || E.h_bound == in[0] ||
        E.geo_tiled || E.y_tiled || !E.tsegs.empty() || E.regen_active || E.energy_tiled || E.checkpoint ||
        E.active_tile_rows || E.replaying || !E.out_values.empty() || !E.grad_out_values.empty() ||
        !E.inputs.empty() || !E.h_list.empty() || E.g.E <= 0 || E.live() > E.gv.N * 128 ||
        !jit_fwd_l0 || !jit_recv_l0 || !loc_able(E) || int64_t(E.loc_q.n) < E.g.E ||
        int64_t(E.loc_t.n) < 2 * E.g.E || bs.lf.taken() || bs.lin->in.size() != 1 ||
        gen_y00 || recv_y00_env() || bwd_fuse_env() >= 2) return false;
    // The prepared set can include species from earlier graphs. Use
    // the current graph's mirrored element ranges, as basis_select does.
    // Rebuild the single bounded table if the embedding row changes.
    int element = E.present.front();
    if (E.present.size() != 1) {
      const auto& ep = E.gv.elem_ptr_h;
      if (ep.size() != size_t(E.n_elements) + 1 || ep.front() != 0 || ep.back() != E.g.N) return false;
      const auto it = std::upper_bound(ep.begin(), ep.end(), int64_t(0));
      if (it == ep.end() || *it != E.g.N) return false;
      element = int(it - ep.begin()) - 1;
    }
    if (projected_element != element) {
      if (E.gstream && E.stream == E.gstream) return false;
      if (!l0_tile(bs.nY) || bs.lf.per_elem || bs.fpairs.size() != 4 || !bs.out_once ||
          !bs.y_once || bs.lf.W.size() != 4 || bs.lf.paths.size() != 4 || host.ir_in.dim != 128 ||
          host.ir_out.dim != 2048 || bs.lf.ir_out->dim != 2048 || E.val(in[0]).needs_grad ||
          !E.val(in[0]).data.p || !bs.hidden) return false;
      for (int p = 0; p < 4; ++p) {
        const auto& I = host.ins[p];
        if (I.out_block != p || I.w_off != 128 * p || I.sh_off != p * p ||
            bs.lf.paths[p] != std::make_pair(p, p) || !bs.lf.W[p]) return false;
        for (size_t j = 0; j < I.cg.size(); ++j)
          if (fp(I.cg[j]) != fp(1) || I.m2[j] != int(j)) return false;
      }
      const int32_t* perm = linear_projection_columns(*bs.lin);
      const auto* R = static_cast<const CudaRadial*>(E.val(in[2]).provider);
      if (!perm || !R || R->exact || R->lazy || !R->table.p || R->sp.n_out < 512 ||
          R->sp.cstride != 4 || R->sp.cdoff != 2 || (uintptr_t(R->sp.table) & 15)) return false;
      const size_t rows = R->table.n / (4 * R->sp.n_out);
      const size_t cols = rows * kProjectedWidth * 4;
      const int64_t mb = std::min<int64_t>(32, env_int("TM_CONV_BASIS_MB", 4096));
      if (!rows || mb <= 0 || cols * sizeof(fp) + 128 * sizeof(int32_t) > size_t(mb) * (1 << 20)) return false;
      if (cols > projected.n) {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || cols * sizeof(fp) + (size_t(256) << 20) > fr) {
          cudaGetLastError();
          projected_failed = true;
          return false;
        }
        try {
          projected_columns.ensure_exact(128);
          projected.ensure_exact(cols);
        } catch (const std::exception&) {
          cudaGetLastError();
          projected_failed = true;
          return false;
        }
      }
      CK(cudaMemcpyAsync(projected_columns.p, perm, 128 * sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
      k_project_table<<<unsigned((rows + 3) / 4), 256, 0, E.stream>>>(
          reinterpret_cast<const float4*>(R->sp.table), int(rows), R->sp.n_out, E.val(in[0]).data.p,
          bs.lf.W[0], bs.lf.W[1], bs.lf.W[2], bs.lf.W[3], projected_columns.p,
          reinterpret_cast<float4*>(projected.p));
      CK(cudaGetLastError());
      projected_element = element;
      if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: preprojected %zu rows, %zu bytes\n", rows, cols * sizeof(fp));
    }
    bs.folded = bs.fwd = projected_live = true;
    return true;
#else
    return false;
#endif
  }
  void projected_launch(CudaEngineImpl& E, bool bwd) {
#ifdef TM_BASIS_LOC_CUDA
    const auto loc = loc_run(E, E.gv.sender.p, E.gv.species_all.p);
    const int N = int(E.gv.N);
    const auto* q = static_cast<const int32_t*>(loc.first);
    const auto* t = static_cast<const float2*>(loc.second);
    const auto* wt = reinterpret_cast<const float4*>(projected.p);
    if (!bwd) {
      k_project_fwd<<<N * 2, 512, 0, E.stream>>>(N, E.gv.rows(), q, t, E.val(in[1]).data.p, wt,
                                                projected_columns.p, E.val(bs.lin->out).data.p);
    } else {
      E.dv_zero_y();
      k_project_bwd<<<N * 8, 128, 0, E.stream>>>(N, E.gv.rows(), q, t, E.val(in[1]).data.p, wt,
                                                 projected_columns.p, E.val(bs.lin->out).grad.p,
                                                 E.val(in[1]).grad.p, E.val(E.r_id).grad.p);
    }
    CK(cudaGetLastError());
#endif
  }
  // forward: P from the edges, Q from this call's H, then out[block of path] = P[rows of l] Qf[path]
  bool basis_forward(CudaEngineImpl& E, bool hx) {
    bs.fwd = projected_live = false;
    if (tile_now(E)) {
      bs.P.view(E.val(out).data.p, size_t(tile_rows * bs.nY * bs.Z * bs.Kp));
      if (!bs.P.p) throw std::logic_error("conv basis: a tile without room for its products");
      bs.folded = true;
    } else if (projected_forward(E, hx)) return true;
    else if (!basis_now(E, hx)) return false;
    const int64_t N = E.gv.N, C = host.C, ZK = int64_t(bs.Z) * bs.Kp;
    int np = int(host.ins.size());
    if (!tile_rows) bs.folded = basis_folds(E);
    if (bs.projected && (!bs.folded || bs.elements != E.present)) return false;
    if (work_rows && !bs.folded) return false;
    basis_hzq(E);
    if (!block_of_rows()) basis_edges(E, false);
    if (bs.folded) {  // (the linear's hook does the products, into its output)
      bs.fwd = true;
      if (E.fwd_schedule.enabled() && E.fwd_schedule.select(E) == Schedule::Basis &&
          short_basis_graph(E) && short_basis_layout()) E.fwd_schedule.applied_epoch = E.graph_epoch;
      if (bs.calls++ == 0 && env_flag("TM_DEBUG"))
        fprintf(stderr, "conv basis: in use (%lld nodes, %d elements), the linear after it folded in\n", (long long)N,
                bs.Z);
      return true;
    }
    fp* O = E.val(out).data.p;
    std::vector<LinGemm> lg;  // all products in one launch (#763), the paths into one block summed in registers
    std::vector<char> hit(host.ir_out.b.size(), 0);
    for (int i = 0; i < np; ++i) {
      const auto& I = host.ins[size_t(i)];
      const auto& B = host.ir_out.b[size_t(I.out_block)];
      hit[size_t(I.out_block)] = 1;
      lg.push_back({bs.P.p + int64_t(I.sh_off) * N * ZK, bs.Qf.p + int64_t(i) * ZK * C, O + N * B.off, N * (2 * B.l + 1), C, ZK});
    }
    if (mx_basis_fwd(E, false) || basis_fwd_gemms(E, lg)) {
      for (size_t b = 0; b < hit.size(); ++b)
        if (!hit[b])
          CK(cudaMemsetAsync(O + N * host.ir_out.b[b].off, 0, sizeof(fp) * size_t(N * host.ir_out.block_dim(int(b))), E.stream));
      np = 0;
    }
    if (np && !bs.out_once) CK(cudaMemsetAsync(O, 0, size_t(N * host.ir_out.dim) * sizeof(fp), E.stream));
    for (int i = 0; i < np; ++i) {  // rows (n, m) of the path's block: one product
      const auto& I = host.ins[size_t(i)];
      const auto& B = host.ir_out.b[size_t(I.out_block)];
      const int64_t d = 2 * B.l + 1;
      basis_gemm(E, N * d, C, ZK, bs.P.p + int64_t(I.sh_off) * N * ZK, bs.Qf.p + int64_t(i) * ZK * C, O + N * B.off,
                 !bs.out_once, true);
    }
    bs.fwd = true;
    if (bs.calls++ == 0 && env_flag("TM_DEBUG"))
      fprintf(stderr, "conv basis: in use (%lld nodes, %d elements)\n", (long long)N, bs.Z);
    return true;
  }
  // backward: dE/dP = dE/dout Qt into P's buffer, then dE/dY and dE/dr per edge
  void basis_backward(CudaEngineImpl& E) {
    if (projected_live) { bs.fwd = projected_live = false; return; }
    if (bs.folded) {  // dE/dP from the linear's hook
      if (!bs.dp_ready) throw std::runtime_error("conv basis: the folded linear's backward did not run");
      bs.dp_ready = false;
      if (!block_of_rows()) basis_edges(E, true);  // (else the linear's backward ran them, block by block)
      bs.fwd = false;
      return;
    }
    basis_grad_room(E);
    const int64_t N = E.gv.N, C = host.C, ZK = int64_t(bs.Z) * bs.Kp, nY = bs.nY;
    const fp* GO = E.val(out).grad.p;
    std::vector<LinGemm> lg;  // all products in one launch (#763), the paths into one harmonic block summed in registers
    for (size_t i = 0; i < host.ins.size(); ++i) {
      const auto& I = host.ins[i];
      const auto& B = host.ir_out.b[size_t(I.out_block)];
      lg.push_back({GO + N * B.off, bs.Qt.p + int64_t(i) * ZK * C, bs.P.p + int64_t(I.sh_off) * N * ZK, N * (2 * B.l + 1), ZK, C});
    }
    const bool one = mx_basis_bwd(E, false, GO) || lin_gemms(E, lg);
    if (!bs.y_once && !one) CK(cudaMemsetAsync(bs.P.p, 0, size_t(N * nY * ZK) * sizeof(fp), E.stream));
    else
      for (int l : bs.y_unused)
        CK(cudaMemsetAsync(bs.P.p + int64_t(l * l) * N * ZK, 0, size_t(N * (2 * l + 1) * ZK) * sizeof(fp), E.stream));
    for (size_t i = 0; i < host.ins.size() && !one; ++i) {
      const auto& I = host.ins[i];
      const auto& B = host.ir_out.b[size_t(I.out_block)];
      const int64_t d = 2 * B.l + 1;
      basis_gemm(E, N * d, ZK, C, GO + N * B.off, bs.Qt.p + int64_t(i) * ZK * C, bs.P.p + int64_t(I.sh_off) * N * ZK,
                 !bs.y_once);
    }
    basis_edges(E, true);
    bs.fwd = false;
  }
  DBuf<int32_t> comp_ptr, grp_k, grp_t0, grp_t1, ic_d, ic_m, oc_d, oc_m;
  DBuf<int64_t> ic_off, oc_off;
  int threads = 32;
  int gen_rthreads = 32;  // generic receiver (k_conv_bwd_recv) block: threads, halved until a block fits an SM
  int n_groups_fwd = 0;
  explicit CConv(const Params& p) : host(p) {
    std::vector<int64_t> vin, vout, vw, vob, vib;
    std::vector<int32_t> vd1, vd2, vsh, vq0{0}, vM, vm1, vm2, vobd, vibd;
    std::vector<fp> vcg;
    for (const auto& I : host.ins) {
      vin.push_back(host.ir_in.b[I.in_block].off);
      vout.push_back(host.ir_out.b[I.out_block].off);
      vw.push_back(I.w_off);
      vd1.push_back(2 * host.ir_in.b[I.in_block].l + 1);
      vd2.push_back(2 * host.ir_out.b[I.out_block].l + 1);
      vsh.push_back(I.sh_off);
      for (size_t q = 0; q < I.cg.size(); ++q) {
        vM.push_back(I.M[q]);
        vm1.push_back(I.m1[q]);
        vm2.push_back(I.m2[q]);
        vcg.push_back(I.cg[q]);
      }
      vq0.push_back(int32_t(vcg.size()));
    }
    for (auto& B : host.ir_out.b) {
      vob.push_back(B.off);
      vobd.push_back(2 * B.l + 1);
    }
    for (auto& B : host.ir_in.b) {
      vib.push_back(B.off);
      vibd.push_back(2 * B.l + 1);
    }
    in_off.upload(vin); out_off.upload(vout); wcol.upload(vw); d1.upload(vd1); d2.upload(vd2);
    sh_off.upload(vsh); q0.upload(vq0); eM.upload(vM); em1.upload(vm1); em2.upload(vm2);
    ecg.upload(vcg); ob_off.upload(vob); ob_d.upload(vobd); ib_off.upload(vib); ib_d.upload(vibd);
    c.n_ins = int(host.ins.size());
    c.C = int(host.C);
    c.in_off = in_off.p; c.out_off = out_off.p; c.wcol = wcol.p; c.d1 = d1.p; c.d2 = d2.p;
    c.sh_off = sh_off.p; c.q0 = q0.p; c.eM = eM.p; c.em1 = em1.p; c.em2 = em2.p; c.ecg = ecg.p;
    c.n_out_blk = int(vob.size()); c.ob_off = ob_off.p; c.ob_d = ob_d.p;
    c.n_in_blk = int(vib.size()); c.ib_off = ib_off.p; c.ib_d = ib_d.p;
    c.out_dim = host.ir_out.dim;
    c.in_dim = host.ir_in.dim;
    build_T_tables();
    c.dbg = int(env_int("TM_DBG_CONV", 0));
    for (auto& B : host.ir_out.b)
      if (B.mul != c.C) throw std::runtime_error("conv: non-uniform channel count");
    threads = pow2_at_least(c.C);
    if (threads > 1024) throw std::runtime_error("conv: more than 1024 channels");
  }
  // Upload the host convolution's pair schedule in the CUDA device layout.
  void build_T_tables() {
    const auto p = detail::pack_conv_schedule<fp>(host);
    c.nT = p.nT; c.nco = p.nco; c.nci = p.nci; c.slabs = p.slabs;
    n_groups_fwd = int(p.gM.size());
    tptr.upload(p.tptr); pm2.upload(p.pm2); pcg.upload(p.pcg);
    gk_ptr.upload(p.gk); gM.upload(p.gM); gt_ptr.upload(p.gt); tm1.upload(p.tm1);
    sk_ptr.upload(p.sk); sm1.upload(p.sm1); sg_ptr.upload(p.sg); sord_t.upload(p.sord_t);
    sord_M.upload(p.sord_M);
    comp_ptr.upload(p.comp_ptr); grp_k.upload(p.grp_k); grp_t0.upload(p.grp_t0); grp_t1.upload(p.grp_t1);
    ic_off.upload(p.ic_off); ic_d.upload(p.ic_d); ic_m.upload(p.ic_m);
    oc_off.upload(p.oc_off); oc_d.upload(p.oc_d); oc_m.upload(p.oc_m);
    c.comp_ptr = comp_ptr.p; c.grp_k = grp_k.p; c.grp_t0 = grp_t0.p; c.grp_t1 = grp_t1.p;
    c.ic_off = ic_off.p; c.ic_d = ic_d.p; c.ic_m = ic_m.p;
    c.oc_off = oc_off.p; c.oc_d = oc_d.p; c.oc_m = oc_m.p;
    c.tptr = tptr.p; c.pm2 = pm2.p; c.pcg = pcg.p;
    c.gk_ptr = gk_ptr.p; c.gM = gM.p; c.gt_ptr = gt_ptr.p; c.tm1 = tm1.p;
    c.sk_ptr = sk_ptr.p; c.sm1 = sm1.p; c.sg_ptr = sg_ptr.p; c.sord_t = sord_t.p; c.sord_M = sord_M.p;
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = host.ir_out;
  }
  size_t sh_fwd() const {
    return sizeof(fp) * (size_t(c.nco) * 32 + 2 * size_t(c.nT) + size_t(c.nci) * 32 + size_t(c.n_ins) * 32);
  }

  // ---- NVRTC specialisation of the receiver backward: every path, CG entry and component index becomes a
  // compile-time constant, so h / gout / Y live in registers and gY[m2] accumulate in registers.
  // an edge's harmonics y0..y{NY-1} from Ye: 16-byte vector loads when the row allows (rows start at
  // multiples of NY elements of a 256-byte aligned buffer), else one load per component
  static void gen_y_loads(std::ostringstream& o, int NY, const char* ind) {
    const bool f32 = std::is_same_v<fp, float>;
    const int vw = f32 ? 4 : 2;
    if (NY % vw != 0) {
      for (int k = 0; k < NY; ++k) o << ind << "const fp y" << k << " = Ye[" << k << "];\n";
      return;
    }
    const char* vt = f32 ? "float4" : "double2";
    const char* comp[] = {"x", "y", "z", "w"};
    for (int v = 0; v < NY / vw; ++v) {
      o << ind << "const " << vt << " yv" << v << " = reinterpret_cast<const " << vt << "*>(Ye)[" << v << "];\n";
      for (int c = 0; c < vw; ++c) o << ind << "const fp y" << v * vw + c << " = yv" << v << "." << comp[c] << ";\n";
    }
  }
  static constexpr int kRecvBatch = 4;
  // receiver passes' edges per barrier: kRecvBatch, 8 in the K form (TM_RECV_RB)
  int recv_rb(bool wm) const {
    static const int env = int(env_int("TM_RECV_RB", 0));
    return env > 0 ? env : recv_kmode(wm) ? 8 : kRecvBatch;
  }
  // K-form receivers: each block stages its edges' records (sender, spline row, t, 1/h, harmonics) in shared memory,
  // SB at a time (TM_RECV_STAGE, default 32 (fp64: 128), rounded up to even; 0: every thread loads them)
  int recv_stage(bool wm) const {
    // (fp64 128: one staging barrier pair per 128 edges, 2% faster receivers with the per-warp atomics, MACE-MP-0
    // BaTiO3 20,480 atoms on an A100; fp32 and mixed stay at 32, 64 there being slower)
    static const int env = int(env_int("TM_RECV_STAGE", std::is_same_v<fp, double> ? 128 : 32));
    return recv_kmode(wm) && env > 0 ? (env + 1) / 2 * 2 : 0;
  }
  // dynamic shared memory of the receiver passes: the partial-sum ring, plus the K-form staging
  size_t recv_shmem(bool wm, int nY) const {
    const int nw = recv_threads(wm) / 32;
    size_t b = sizeof(long long) * 2 * recv_rb(wm) + sizeof(fp) * 2 * recv_rb(wm) * (nY + 1) * nw;
    if (const int sb = recv_stage(wm)) b += size_t(sb) * (sizeof(fp) * (nY + 2) + sizeof(int) + sizeof(long long));
    // (dv: sD, the harmonics' gradients (warp-atomic receivers), and su, unit vectors and 1 / r (the others))
    if (dv_gen(wm, nY)) b += size_t(recv_stage(wm)) * (size_t(nY) * 3 * sizeof(fp) + 4 * sizeof(double));
    return b;
  }
  // Channels per thread (E22): "want" 2 means several channels per thread where the channel count allows it:
  // 2 when C is a multiple of 64 (u and u + 32 in a 64-channel slab), else 3 when C is a multiple of 96 (one
  // warp covers 96 channels, e.g. MACE-OFF23 small); 3 or 1 can also be forced with TM_*_CPT.
  int pick_cpt(int want) const {
    if (want == 3) return host.C % 96 == 0 ? 3 : 1;
    if (want != 2) return 1;
    if (host.C % 64 == 0) return 2;
    return host.C % 96 == 0 ? 3 : 1;
  }
  int fwd_cpt() const {  // 2 measured no faster for the forward pass on 64k-channel models (more accumulators), so 1
    // there; 3 for 96k channels (slightly faster per call)
    // mixed precision's compact rows (h16_jit, TM_MX_H16): 2, the fp16 decode's registers shared by two channels
    // (MACE-MP-0 BaTiO3 20,480 atoms, A100: 5.03 -> 4.52 ms; 1 per thread is faster on the float4 table)
    static const int env = int(env_int("TM_FWD_CPT", 0));
    if (env > 0) return pick_cpt(env);
    if (h16_jit && host.C % 64 == 0) return 2;
    return host.C % 64 != 0 && host.C % 96 == 0 ? 3 : 1;
  }
  // forward kernels' __launch_bounds__(128, blocks per SM): 4 in fp32, 2 in fp64 (OMAT-0 medium layer 2 had
  // 108 / 174 registers, which already give that occupancy), TM_CONV_FWD_BOUNDS=n sets it, 0 = no bounds. A layer
  // whose forward kernel then spills is compiled again without them (fwd_bounds_off).
  static int fwd_min_blocks() {
    static const int env = int(env_int("TM_CONV_FWD_BOUNDS", -1));
    return env >= 0 ? env : (std::is_same_v<fp, float> ? 4 : 2);
  }
  int send_cpt() const {
    static const int env = int(env_int("TM_SEND_CPT", 0));
    return pick_cpt(env > 0 ? env : 2);
  }
  // receiver-pass channels per thread: a thread handles u, u + C/CPT, ... (E22), sharing the per-edge work
  // TM_CONV_FUSE: 1 = fused sender pass (opt-in), 0 or unset = separate sender kernel
  // atomic dE/dH (default, #757/#746; conv_atomic_on): the receiver pass adds dE/dH[sender] with atomics instead
  // of per-edge rows and a sender pass; faster, but the sums' order (so the last bits) varies between runs. Without
  // it (TM_DETERMINISTIC=1 or TM_CONV_ATOMIC=0) fp64 defaults to fixed point, fp32 to the rows.
  static bool conv_atomic_env() { return conv_atomic_on(); }
  // fixed-point dE/dH (#766; TM_CONV_FIXED=0/1, default on; fp64 when the atomics are off): the K-form receiver
  // pass (K in registers) adds each contribution x to dE/dH[sender] as two 64-bit integers, x = h 2^-4 + l 2^-56
  // (gx_k), with atomics, and one pass adds those sums to dE/dH. Integer sums do not depend on their order, so runs
  // are identical, without the per-edge rows and their sender sums. h is 0 for |x| < 2^-5 (about 99% of the
  // contributions of MACE-MP-0 / MPA-0 medium), and then only l is added. A contribution of 2^47 or more, or not
  // finite, sets this conv's flag (gx_bad; the sums themselves wrap only past 2^59 and 2^63: never with flag-free
  // contributions to fewer than 4096 edges per sender); compute then recomputes the call with this conv on the
  // per-edge rows, which it keeps from then on (gx_over, conv_gx_overflow: unscaled radial bases such as Chebyshev
  // reach 1e29). Absolute resolution 2^-56 per contribution (#766b; 2^-72 before, about 1e-16 relative in the
  // forces). The ga kernel of a process is this variant or the float atomics. Untiled calls whose convs all take it
  // plan no per-edge rows (fixed_planned, conv_fixed_all). Not with the halo exchange: one rank alone cannot repeat
  // a call.
  static bool conv_fixed_env() {
    // FP32 opts in during hardware qualification (#1062). Float atomics
    // still take precedence. The fp64 default remains unchanged.
    static const bool on = sizeof(fp) == 8 ? env_on("TM_CONV_FIXED") : env_flag("TM_CONV_FIXED");
    return on;
  }
  static constexpr int gx_words() { return sizeof(fp) == 4 ? 1 : 2; }
  static constexpr int gx_k() { return 4; }  // the scales: h in units of 2^-4, l of 2^-56
  // (gx_off [alchemical][wm]: the compiled variant spills, so the rows instead)
  bool ga_fixed(bool wm) const {
    return !conv_atomic_env() && conv_fixed_env() && !gx_over && recv_kmode(wm) == 1 &&
           !gx_off[gen_y00 ? 1 : 0][wm ? 1 : 0];
  }
  bool ga_on(bool wm) const { return conv_atomic_env() || ga_fixed(wm); }  // the ga receiver is compiled
  // and taken by this call where its pass allows: fixed point only on the automatic dE/dH choice (an explicit
  // TM_CONV_GHBUF / engine.conv_ghbuf of 0 or 1 keeps the sender kernels or the rows)
  bool ga_take(CudaEngineImpl& E) const {
    // Compressing a defective crystal can direct thousands of edges to one sender.
    // The two fixed-point limbs only guarantee no wrap below 4096 contributions.
    // Keep floating atomics or the deterministic sender reduction for weighted graphs.
    return conv_atomic_env() ||
           (!E.mixed && !E.repeated_weights && E.gh_mode < 0 && !E.halo.on && ga_fixed(!spline_w(E)));
  }
  // this conv's backward takes the fixed-point receiver pass on an untiled call of E (the planner's view of
  // backward()'s test, before the call): it then needs no per-edge dE/dH rows (conv_fixed_all). Alchemical calls: their
  // variant, built here at the first such call
  bool fixed_planned(CudaEngineImpl& E) {
    if (E.gh_mode >= 0 || conv_atomic_env() || !conv_fixed_env() || !E.val(in[0]).needs_grad) return false;
    if (conv_fuse_env() == 1 || E.mixed || E.halo.on || E.repeated_weights) return false;  // match ga_take
    const bool wm = !spline_w(E), av = alch_variant(E);
    if (av && !alch_tried[wm ? 1 : 0]) build_alch(E, wm);
    const bool s = gen_y00;
    gen_y00 = av;
    const bool ok = ga_fixed(wm) && k_recv_ga(E) && k_recv(E) && !split_on(E, 'r', E.g.N);
    gen_y00 = s;
    return ok;
  }
  // the fixed-point variant spills more than a few registers (A100, fp64 MACE-MP-0 medium: 16 bytes, and still 2.6 ms
  // faster than the rows at 20,480 atoms; TM_RECV_SPILL_OK=1 accepts any spill)
  static bool gx_spills(CUfunction f) {
    int l = 0;
    return f && !env_flag("TM_RECV_SPILL_OK") &&
           cuFuncGetAttribute(&l, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f) == CUDA_SUCCESS && l > 32;
  }
  static int conv_fuse_env() {
    static const int env = [] { const char* v = std::getenv("TM_CONV_FUSE"); return v && *v ? std::atoi(v) : 0; }();
    return env;
  }
  // auto (TM_CONV_SPLIT unset): fp64 receivers take one channel per thread where the default is two (C a multiple
  // of 64): fewer live registers and faster at every size measured; three per thread (C = 96) stays, since one is
  // slower there. One channel per thread is C threads (rounded up to a power of two) per block: where the compiled
  // receiver then needs more registers than a block has (MACE-POLAR-1, 257-512 channels: 512 threads x 134
  // registers), the program is compiled again with two (recv_wide, wm: its program)
  static int recv_cpt_env() {
    static const int env = int(env_int("TM_RECV_CPT", 0));
    return env;
  }
  // the auto rule chose one channel per thread where two were possible (the case recv_wide undoes). Only for convs
  // whose input has l >= 1 components (TM_RECV_NARROW_L0=1: every conv): the register pressure one channel per
  // thread relieves comes from them, and a conv on scalar features alone runs faster with two
  bool recv_narrowed(bool wm) const {
    static const bool l0_too = env_flag("TM_RECV_NARROW_L0");
    return recv_cpt_env() <= 0 && !recv_wide[wm ? 1 : 0] && pick_cpt(2) == 2 && split_env() == 2 &&
           std::is_same_v<fp, double> && (l0_too || input_has_l());
  }
  bool input_has_l() const {
    for (const auto& B : host.ir_in.b)
      if (B.l > 0) return true;
    return false;
  }
  // Four channels per thread only as the second fallback (recv_wider): where two per thread still needs more registers
  // than a block has (MACE-OMOL-0 extra large, 1024 channels in fp64: 512 threads x 164-226 registers). It needs C
  // a multiple of 128, so each thread's channels u + k C/4 start whole warps.
  int recv_cpt(bool wm) const {
    if (recv_cpt_env() > 0) return pick_cpt(recv_cpt_env());
    if (recv_kmode(wm) == 1) return 1;  // K in registers per channel
    if (recv_wider[wm ? 1 : 0]) return 4;
    return recv_narrowed(wm) ? 1 : pick_cpt(2);
  }
  // receiver-pass block size: whole warps covering C / CPT channels (threads is C rounded up to a power of two)
  int recv_threads(bool wm) const {
    const int k = recv_cpt(wm);
    if (k == 3) return int((host.C / 3 + 31) / 32 * 32);
    return std::max(32, threads / k);
  }  // receiver-pass edges per barrier (JIT kernel)
  // wm: the variant for materialised weights (WSrc: the Att block's edge_mlp output, or the exact radial MLP)
  // reads Wm[e * ws + col] instead of evaluating the spline; prelude: emit the shared definitions
  // paths: the instructions this kernel handles (empty: all of them); gname: kernel-name suffix of a path group
  // (TM_CONV_SPLIT: one kernel per group of paths, so each kernel holds only its paths' dE/dout and weights)
  std::vector<int> all_paths() const {
    std::vector<int> v(host.ins.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = int(i);
    return v;
  }
  // an edge's spline row, t and 1/h: from k_conv_loc's buffer (TM_CONV_LOC; lq/lt non-null), else located here
  // from the species pair (receiver species expression rsp) and r
  static std::string gen_locate(const std::string& rsp, const std::string& miss = "continue;", bool hm = false) {
    if (hm)  // (mixed precision's compact rows, DeviceSpline::mxt)
      return "    if (lq) {\n      const int q = lq[e];\n      if (q < 0) " + miss + "\n      const fp2 v = lt[e];\n"
             "      row = sp.mxt + (long long)q * MXS;\n      t = v.x;\n      ih = v.y;\n"
             "    } else {\n      long long q_ = 0;\n      if (!sp.locate_q(species[s], " + rsp + ", r[e], q_, t, ih)) " + miss +
             "\n      row = sp.mxt + q_ * MXS;\n    }\n";
    return "    if (lq) {\n      const int q = lq[e];\n      if (q < 0) " + miss + "\n      const fp2 v = lt[e];\n"
           "      row = sp.table + (long long)q * 4 * sp.n_out;\n      t = v.x;\n      ih = v.y;\n"
           "    } else if (!sp.locate(species[s], " + rsp + ", r[e], row, t, ih)) " + miss + "\n";
  }
  // ---- K-form receiver (#748). For path p the receiver's dE/dout g is fixed over its edges, so per channel
  // K_p[m1][m2] = sum_M cg(m1,m2,M) g_M is formed once per receiver (kmode 1, registers) or once per edge and path
  // from g (kmode 2). Per edge, v[m1] = sum_m2 y_m2 K[m1][m2] gives both the dE/dH contribution (w v[m1]) and
  // dE/dw = h . v, and dE/dY[m2] += sum_m1 (w h_m1) K[m1][m2]: two products per (m1, m2) pair instead of the CG
  // contraction twice per edge. Same kernel names, arguments and block shapes as gen_recv_src; for convs whose input
  // has l > 0 (TM_RECV_K=0: the previous generator, 1 / 2: force a mode).
  static int recv_k_env() {
    static const int env = [] { const char* v = std::getenv("TM_RECV_K"); return v && *v ? std::atoi(v) : -1; }();
    return env;
  }
  int recv_npairs() const {  // distinct (path, m1, m2) of all paths: K values per channel
    int n = 0;
    for (const auto& I : host.ins) {
      std::set<std::pair<int, int>> pr;
      for (size_t q = 0; q < I.cg.size(); ++q) pr.insert({I.m1[q], I.m2[q]});
      n += int(pr.size());
    }
    return n;
  }
  int recv_kmode(bool wm) const {
    if (!input_has_l() || (gen_y00 ? alch_k_off : recv_k_off)[wm ? 1 : 0]) return 0;
    const int env = recv_k_env();
    if (env >= 0) return env == 1 || env == 2 ? env : 0;
    // K in registers where it fits one channel per thread (up to 96 values, 256 channels), else per edge (fp32).
    // fp64 (#758): K in registers within that size, under launch bounds of 255 registers (recv_k_bounds); elsewhere,
    // and where three channels per thread are the default (C a multiple of 96), the previous generator (not measured)
    const bool fits = recv_npairs() <= 96 && host.C <= 256;
    if (!std::is_same_v<fp, float>) return fits && pick_cpt(2) != 3 ? 1 : 0;
    return fits ? 1 : 2;
  }
  // K-form receivers' __launch_bounds__: blocks per SM for at most TM_RECV_REGS registers per thread (default 128
  // in fp32, 255 in fp64; 0: no bounds). In fp32 kmode 1 they otherwise take ~160 registers, 3 blocks of 128 threads
  // per SM instead of 4: 5-10% slower for MACE-MP-0 medium. fp64 kmode 1 needs 255 (2 blocks): under 170 (3 blocks)
  // it spills ~470 bytes and is 70% slower, and without bounds it spills. Compiled again without them where they make
  // the kernel spill.
  int recv_k_bounds(bool wm) const {
    static const int env = int(env_int("TM_RECV_REGS", std::is_same_v<fp, float> ? 128 : 255));
    if (env <= 0 || (gen_y00 ? alch_k_nobounds : recv_k_nobounds)[wm ? 1 : 0]) return 0;
    return std::max(1, 65536 / (recv_threads(wm) * env));
  }
  // TM_RECV_Y00=1: the default K-form receivers keep dE/dY_00 too (one receiver variant for every call, as before
  // the alchemical variant); otherwise they drop it at compile time and alchemical calls take their own kernels
  static bool recv_warp_atomic_env() {
    static const bool on = env_on("TM_RECV_WARP_ATOMIC");
    return on;
  }
  static bool recv_y00_env() {
    static const bool on = env_flag("TM_RECV_Y00");
    return on;
  }
  // TM_CONV_BWD_FUSE (#746; default 1, 0 off): the basis path's k_basis_bwd (1) and also the K-form receivers (2)
  // turn each edge's dE/dY and dE/dr into dE/dvec themselves (sph_dvec_g, in the kernel's precision, added to the
  // engine's dE/dvec), so those rows are not written and read back
  static int bwd_fuse_env() {
    static const int v = int(env_int("TM_CONV_BWD_FUSE", 1));
    return v;
  }
  static bool dv_f64() { return std::is_same_v<fp, double>; }
  // this program's K-form receiver text carries the fused dE/dvec (gen_recv_k): staged edge records and dE/dr in
  // the harmonics' slot 0 (no dE/dY_00), so an edge's NY sums fit its staged harmonics' row. Taken per call when the
  // kernel is passed a dE/dvec buffer (dv_args)
  bool dv_gen(bool wm, int NY) const {
    return bwd_fuse_env() >= 2 && recv_kmode(wm) && recv_stage(wm) > 0 && NY <= 32 && !gen_y00 && !recv_y00_env();
  }
  // this call's receiver pass adds dE/dvec itself (the engine's dvec_fuse for this call; the whole graph's view; not
  // with the halo overlap, whose ghost rows run in their own launches)
  bool dv_take(CudaEngineImpl& E) const { return E.dv_on && E.gv.n0 == 0 && E.gv.N == E.g.N && !E.geo_tiled; }
  bool compact_gy_env() const {
    // Capture can switch between short and long lists on the same model.
    return (sm100 || sm80_receiver) ? env_on("TM_RECV_COMPACT_GY") : env_flag("TM_RECV_COMPACT_GY");
  }
  // A short mixed graph has too few rows to fill the device with the
  // usual split. Check the live graph, including views and density, on
  // every launch. Forward and receiver tuning remain independent.
  bool short_mixed(const CudaEngineImpl& E) const {
    return sm80_short && E.sm80 && sizeof(fp) == 4 && E.mixed && h16_jit && mx16_nout == 1794 &&
           host.C == 128 && host.ins.size() == 10 && E.g.N >= 128 && E.g.N < 4LL * E.n_sm &&
           E.live() >= 32 * E.g.N && E.live() <= 96 * E.g.N && E.single_schedules() &&
           E.gv.n0 == 0 && E.gv.N == E.g.N &&
           !E.halo.on && !E.alch && !E.checkpoint && !E.geo_tiled && !E.active_tile_rows && !E.repeated_weights;
  }
  static bool auto_scalar_split() {
    static const bool on = !std::getenv("TM_CONV_L0_RJ") && !std::getenv("TM_CONV_L0_RLB") &&
                           !std::getenv("TM_CONV_L0") && !std::getenv("TM_CONV_BASIS") &&
                           !std::getenv("TM_CONV_BASIS_MIN") && !std::getenv("TM_MX_BASIS_MIN");
    return on;
  }
  // Both short-row schedules use the live graph. Restrict the B200
  // choices to single-species shells through two receivers per SM.
  bool short_sm100_rows(const CudaEngineImpl& E) const {
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13
    if (!sm100 || !E.sm100 || E.n_sm != 148 || !E.mixed || !auto_joint || !h16_jit || mx16_nout != 1794)
      return false;
    static const bool automatic = auto_scalar_split() && !std::getenv("TM_CONV_L0_CPT") &&
                                  !std::getenv("TM_CONV_LOC") && !std::getenv("TM_RECV_COMPACT_GY") &&
                                  !std::getenv("TM_RECV_RADIAL");
    return automatic && E.g.N >= 176 && E.g.N <= 2LL * E.n_sm && E.single_schedules() && E.present.size() == 1 &&
           E.live() >= 32 * E.g.N && E.live() <= 64 * E.g.N && E.gv.N == E.g.N && E.gv.n0 == 0 &&
           !E.halo.on && !E.alch && !E.repeated_weights && !E.active_tile_rows && !E.geo_tiled &&
           !E.y_tiled && !E.checkpoint && !E.lr && !E.field_model;
#else
    return false;
#endif
  }
  bool short_adjoint(const CudaEngineImpl& E) const {
    return sm80_receiver && auto_joint && short_mixed(E) && !std::getenv("TM_RECV_COMPACT_GY") &&
           !std::getenv("TM_RECV_RADIAL");
  }
  bool gy_compact = false;  // this backward's choice (compact_gy_ok)
  // Only the joint receiver writes dE/dY. The basis convolution must
  // contribute directly to dE/dvec. Both force tails accept this stride.
  bool compact_gy_ok(const CudaEngineImpl& E, bool short_basis = false) const {
    // Keep the explicit SM80 override's original 2048-row lower bound.
    // Automatic lists can switch stride earlier after the basis has
    // committed to writing vector gradients directly.
    static const bool automatic = !std::getenv("TM_RECV_COMPACT_GY");
    // At higher loads fp32 and mixed save twelve gradient columns
    // per edge, even when there are many more rows than SMs.
    const bool ampere = automatic && sm80_receiver && auto_joint &&
                        (E.g.N >= 4LL * E.n_sm || short_adjoint(E)) &&
                        (sizeof(fp) == 4 || joint64_sm80() || E.g.N <= 48LL * E.n_sm) &&
                        E.live() >= 32 * E.g.N && E.live() <= 128 * E.g.N;
    if (E.sm80 && automatic && !ampere && !short_basis) return false;
    // On small, very dense SM100 graphs the compact fp32 reduction
    // can shift stress by 1e-7 eV/A^3. Keep the full gradient there.
    if (automatic && E.sm100 && sizeof(fp) == 4 && E.g.N < 2048 && E.live() > 128 * E.g.N) return false;
    // A tile of a layer where no other op reads the harmonics. Its own dE/dvec is made from the rows (k_tile_dvec)
    if (E.y_tiled)
      return E.geo_tiled && E.tile_y_reads == 1 && E.tile_y_self && !E.dv_y_zeroed && E.sh_lmax == 3 &&
             E.dv_y_stride == 16 && (E.sm80 || E.sm100) && E.g.N >= 2048 && !E.sh_yzx && !E.checkpoint && !E.lr &&
             E.grad_out_values.empty() && in[1] == E.Y_id;
    if (!E.dv_on || E.dv_y_zeroed || !E.dv_first || E.sh_lmax != 3 || E.dv_y_stride != 16 ||
        !(E.sm80 || E.sm100) || E.checkpoint || E.active_tile_rows || E.lr ||
        (E.g.N < 2048 && !ampere && !short_basis &&
         !(E.sm100 && auto_joint && (E.g.N >= 3LL * E.n_sm || short_ternary(E)))) ||
        !E.grad_out_values.empty() || in[1] != E.Y_id) return false;
    bool basis = false;
    for (const auto& op : E.ops) {
      if (op->bwd_grad_extra() == E.Y_id) return false;
      const auto uses = std::count(op->in.begin(), op->in.end(), E.Y_id);
      if (!uses) continue;
      if (uses != 1) return false;
      if (op.get() == this) continue;
      const auto* cv = dynamic_cast<const CConv*>(op.get());
      if (basis || !cv || cv->in[1] != E.Y_id || !cv->bs.fwd || cv->projected_live || cv->bs.nY != 16) return false;
      if (short_basis && (!cv->bs.folded || !cv->short_basis_layout())) return false;
      basis = true;
    }
    return basis;
  }
  bool dv_self() const override { return true; }  // (backward zeroes dE/dY itself where it writes the rows)
  // (the basis path's backward, which this call's forward took, or with =2 the receivers too)
  bool dv_will(CudaEngineImpl& E) const override { return E.gv.N > 0 && ((bs.fwd && !projected_live) || bwd_fuse_env() >= 2); }
  // this call's receivers are the alchemical variant: K-form receivers (of the default module) and alchemical weights
  bool alch_variant(CudaEngineImpl& E) const {
    if (!E.alch || recv_y00_env() || cg_fallback(E)) return false;
    const bool s = gen_y00;
    gen_y00 = false;
    const int k = recv_kmode(!spline_w(E));
    gen_y00 = s;
    return k != 0;
  }
  bool recv_pair_shape(int NY) const {
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13
    return sm100 && std::is_same_v<fp, float> && host.C == 128 && NY == 16 &&
           host.ir_out.dim == 40 * host.C && host.ins.size() == 10;
#else
    return false;
#endif
  }
  const bool cg_requested = cg_reuse::requested();
  bool cg_enabled = false;
  cg_reuse::Plan cg_plan(int ny, const std::vector<int>& sel) const {
    if (!cg_enabled || gen_y00) return {};
    return cg_reuse::make_plan<fp>(host, ny, sel);
  }
  // A module is cached across calls, including changes to alchemical
  // weights and the harmonic frame. Use the generic kernels on those calls.
  bool cg_fallback(const CudaEngineImpl& E) const {
    return cg_enabled && !cg_reuse::standard(in[1] == E.Y_id, E.sh_yzx, E.alch);
  }

  // The forward with shared angular products (conv_lean.hpp). It needs the harmonics of unit vectors in the engine's
  // order. Alchemical calls scale them per pair, so the first one replaces the module for good.
  bool lean_jit = false, lean_off = false;
  bool lean_possible(const CudaEngineImpl& E) const {
    // In fp32 the shared products gain only beside the half-size rows: with the cubic's an A100 takes up to 4% longer,
    // and a B200, where they leave less to do in pairs (f32x2), up to 7%.
    static const bool on = env_on("TM_CONV_LEAN"), set = std::getenv("TM_CONV_LEAN");
    return on && (set || sizeof(fp) == 8 || pack_want(E)) && !lean_off && cg_reuse::standard(in[1] == E.Y_id, E.sh_yzx, E.alch);
  }
  // staged: each warp makes the pair constants once. Two more sums save two operations where registers allow.
  conv_lean::Program lean_plan(int ny, bool wm, const std::vector<int>& sel, bool staged, bool more_sums = true) const {
    if (wm || !lean_jit || sel.size() != host.ins.size()) return {};
    return conv_lean::make_program(host, ny, staged, more_sums);
  }
  // The statements of path k (-1: all) for every channel of a lane. Weights are lw<k>_<cc>, features
  // hv<block>_<m>_<cc><suffix>, pair constants e<i>. pair: two channels in one instruction where no term is negative.
  void gen_lean(std::ostringstream& o, const conv_lean::Program& p, int k, int cpt, const std::string& ind,
                const std::string& suffix, bool pair) const {
    const int scalar = host.ir_in.b[0].l == 0 ? 0 : 1;
    auto name = [&](const std::string& x, int cc) -> std::string {
      const std::string c = "_" + std::to_string(cc);
      if (x == "k") return "(fp)1.2909944487358056284";
      if (x[0] == 'e') return x;
      if (x[0] == 'h') {
        const int i = x[1] - '0';
        return "hv" + std::to_string(i ? 1 - scalar : scalar) + "_" + std::to_string(i ? i - 1 : 0) + c + suffix;
      }
      return (x[0] == 'w' ? "l" : "L") + x + c;
    };
    auto product = [&](const conv_lean::Product& t, int cc) {
      return name(t.a, cc) + (t.b.empty() ? "" : " * " + name(t.b, cc));
    };
    for (const auto& l : p.lines) {
      if (k >= 0 && l.path != k) continue;
      const bool two = pair && cpt == 2 &&
                       std::all_of(l.sum.begin(), l.sum.end(), [](const auto& t) { return t.sign > 0 && !t.b.empty(); });
      auto paired = [&](const conv_lean::Product& t, const std::string& x, const std::string& y) {
        o << ind << "mx_acc(" << x << ", " << y << ", " << name(t.a, 0) << ", " << name(t.a, 1) << ", " << name(t.b, 0) << ", "
          << name(t.b, 1) << ");\n";
      };
      if (l.name.empty()) {
        const std::string i = "[" + std::to_string(l.acc) + "]";
        if (two) paired(l.sum[0], "sums[0]" + i, "sums[1]" + i);
        else
          for (int cc = 0; cc < cpt; ++cc)
            o << ind << "sums[" << cc << "]" << i << (l.sum[0].sign < 0 ? " -= " : " += ") << product(l.sum[0], cc) << ";\n";
        continue;
      }
      for (int cc = 0; cc < cpt; ++cc) {
        o << ind << "fp L" << l.name << "_" << cc << " = ";
        for (size_t i = 0; i < (two ? 1 : l.sum.size()); ++i)
          o << (i ? l.sum[i].sign < 0 ? " - " : " + " : l.sum[i].sign < 0 ? "-" : "") << product(l.sum[i], cc);
        o << ";\n";
      }
      for (size_t i = 1; two && i < l.sum.size(); ++i) paired(l.sum[i], "L" + l.name + "_0", "L" + l.name + "_1");
    }
  }
  static void gen_lean_sums(std::ostringstream& o, const conv_lean::Program& p) {
    o << "  fp sums[FCPT][" << p.sums << "];\n#pragma unroll\n  for (int cc = 0; cc < FCPT; ++cc)\n#pragma unroll\n"
      << "    for (int k = 0; k < " << p.sums << "; ++k) sums[cc][k] = 0;\n";
  }
  // after the loop over the pairs: the output components from the sums. packed: times the scale of each column
  template <class Base>
  void gen_lean_out(std::ostringstream& o, const conv_lean::Program& p, int cpt, Base base, bool packed) const {
    for (int k = 0; packed && k < 10; ++k)
      for (int cc = 0; cc < cpt; ++cc)
        o << "  const fp size" << k << "_" << cc << " = sp.mxt[" << packed_col(p.paths[size_t(k)], cc) << " - PKS];\n";
    for (int k = 0; k < 10; ++k)
      for (size_t m = 0; m < p.out[k].size(); ++m)
        for (int cc = 0; cc < cpt; ++cc) {
          o << "  acc[" << cc << "][" << base(host.ins[size_t(p.paths[size_t(k)])].out_block) + int(m) << "] = ";
          bool first = true;
          if (packed) o << "size" << k << "_" << cc << " * (";
          for (const auto& [i, f] : p.out[k][m]) {
            o << (first ? "" : " + ") << "(fp)" << f << " * sums[" << cc << "][" << i << "]";
            first = false;
          }
          o << (packed ? ");\n" : ";\n");
        }
  }

  // No two paths share an output block, so that a block can be scaled behind the sums
  bool one_path_blocks() const {
    std::set<int> seen;
    for (const auto& I : host.ins)
      if (!seen.insert(int(I.out_block)).second) return false;
    return true;
  }
  // after the loop over the pairs, without gen_lean_out: the scale of each column of the half-size rows
  template <class Base>
  void gen_pack_out(std::ostringstream& o, const std::vector<int>& sel, int cpt, Base base, bool cguard = false) const {
    for (int ii : sel) {
      const int b = int(host.ins[size_t(ii)].out_block), d = 2 * host.ir_out.b[size_t(b)].l + 1;
      for (int cc = 0; cc < cpt; ++cc) {
        o << "  {\n    const fp size = " << (cguard ? "u + " + std::to_string(32 * cc) + " < C ? " : "") << "sp.mxt["
          << packed_col(ii, cc) << " - PKS]" << (cguard ? " : (fp)0" : "") << ";\n";
        for (int m = 0; m < d; ++m) o << "    acc[" << cc << "][" << base(b) + m << "] *= size;\n";
        o << "  }\n";
      }
    }
  }

  // a path's column in the half-size rows
  std::string packed_col(int ii, int cc) const {
    return std::to_string(host.ins[size_t(ii)].w_off - w_cols().first) + "LL + u + " + std::to_string(32 * cc);
  }

  static std::string projection(int i, int m, int cc) {
    return "proj" + std::to_string(i) + "_" + std::to_string(m) + "_" + std::to_string(cc);
  }

  // Keep the two unweighted projections live over the path scopes.
  // The staged version supplies the same couplings from its shared row.
  template <class Coupling>
  void gen_projection(std::ostringstream& o, const cg_reuse::Plan& plan, int i, int cc, int base,
                      const std::string& weight, const std::string& suffix, Coupling coupling) const {
    const auto& p = host.ins[i];
    for (int m = 0; m < p.d2; ++m) {
      const auto value = projection(i, m, cc);
      o << "      const fp " << value << " = ";
      if (plan.high.count(i)) {
        const auto& id = plan.high.at(i);
        o << "fp(" << id.a() << ") * " << projection(id.dot, 0, cc) << " * " << coupling(m, -1)
          << " + fp(" << id.b() << ") * " << projection(id.lower, m, cc);
      } else {
        bool first = true;
        for (int h = 0; h < 3; ++h) {
          const auto c = coupling(m, h);
          if (c.empty()) continue;
          o << (first ? "" : " + ") << c << " * hv" << p.in_block << "_" << h << "_" << cc << suffix;
          first = false;
        }
      }
      o << ";\n      acc[" << cc << "][" << base + m << "] += " << weight << " * " << value << ";\n";
    }
  }

  // Differentiate g.T_high = a D (g.Y_l) + b (g.T_lower), D = T(0,1).
  // The receiver needs dY and dw as well as optional dH. The standalone
  // sender only needs dH. Y00 is constant on the unit sphere.
  void gen_pullback(std::ostringstream& o, const cg_reuse::Identity& id, int base, bool receiver,
                    bool feature, const std::string& suffix = "", const std::string& channel = "") const {
    const auto& lower = host.ins[id.lower];
    const auto& dot = host.ins[id.dot];
    o << "        { const fp gy = fp(" << id.a() << ") * (";
    for (int m = 0; m < lower.d2; ++m)
      o << (m ? " + " : "") << "g" << m << suffix << " * y" << id.l * id.l + m;
    o << ");\n";
    if (receiver) {
      o << "        const fp direct = w * fp(" << id.a() << ") * dot" << id.dot << ";\n";
      for (int m = 0; m < lower.d2; ++m)
        o << "        gyl[" << id.l * id.l + m << "] += direct * g" << m << ";\n";
    }
    for (int h = 0; h < 3; ++h) {
      o << "        const fp u" << h << " = fp(" << dot.cg[h] << ") * gy;\n";
      if (receiver) o << "        gyl[" << h + 1 << "] += w * h" << h << " * u" << h << ";\n";
      for (size_t q = 0; q < lower.cg.size(); ++q) {
        if (lower.m1[q] != h) continue;
        o << "        const fp v" << q << " = fp(" << id.b() * lower.cg[q] << ") * g" << lower.M[q] << suffix << ";\n";
        if (receiver && lower.sh_off)
          o << "        gyl[" << lower.sh_off + lower.m2[q] << "] += w * h" << h << " * v" << q << ";\n";
      }
      o << "        const fp dh" << h << " = u" << h << " * y" << h + 1;
      for (size_t q = 0; q < lower.cg.size(); ++q)
        if (lower.m1[q] == h)
          o << " + v" << q << " * y" << lower.sh_off + lower.m2[q];
      o << ";\n";
      if (feature) o << "        acc" << channel << "[" << base + h << "] += w" << suffix << " * dh" << h << ";\n";
    }
    if (receiver) o << "        gw = h0 * dh0 + h1 * dh1 + h2 * dh2;\n";
    o << "        }\n";
  }

  // Both receiver layouts expose h0..2 and g0..M inside a path scope.
  void gen_cg_receiver(std::ostringstream& o, const cg_reuse::Plan& plan, int i, bool wm, bool feature) const {
    const auto& p = host.ins[i];
    const int base = int(host.ir_in.b[p.in_block].off / host.C);
    o << "        fp gw;\n";
    if (plan.dots.count(i)) {
      o << "        dot" << i << " = ";
      for (int h = 0; h < 3; ++h)
        o << (h ? " + " : "") << "fp(" << p.cg[h] << ") * h" << h << " * y" << h + 1;
      o << ";\n        gw = g0 * dot" << i << ";\n";
      for (int h = 0; h < 3; ++h) {
        o << "        gyl[" << h + 1 << "] += w * fp(" << p.cg[h] << ") * g0 * h" << h << ";\n";
        if (feature) o << "        acc[" << base + h << "] += w * fp(" << p.cg[h] << ") * g0 * y" << h + 1 << ";\n";
      }
    } else {
      gen_pullback(o, plan.high.at(i), base, true, feature);
    }
    if (wm)
      o << "        if (wm.gWm) { fp* q = wm.gWm + e * wm.wstride + col; if (wm.ovw) *q = gw; else *q += gw; }\n";
    o << "        grp += gw * dw;\n      }\n";
  }

  // After path elimination an lmax=3 program can have a scalar and vector as
  // its only active harmonics. Check each instruction and harmonic offset.
  bool low_angular_pair(int NY) const {
    if (NY != 16 || host.C != 128 || host.ins.size() != 2) return false;
    for (const auto& I : host.ins)
      for (const auto m : I.m2)
        if (I.sh_off + m < 0 || I.sh_off + m >= 4) return false;
    return true;
  }

  std::string gen_recv_k(int NY, bool wm, std::vector<int> sel, const std::string& gname, bool gh, bool ga) const {
    std::ostringstream o;
    o.precision(17);
    const int kmode = recv_kmode(wm);
    const bool hm = !wm && h16_jit && mx16_env() == 1;  // mixed precision's compact rows (DeviceSpline::mxt)
    const std::string K = std::string(wm ? "_wm" : "") + gname;
    const int64_t Cc = host.C;
    const int nci = int(host.ir_in.dim / Cc);
    int nyp = 16;
    while (nyp < NY) nyp *= 2;
    if (nyp > 32) nyp = 0;
    // Y_00 is constant, so dE/dY_00 is needed only when the harmonics carry alchemical edge weights (y00: the
    // alchemical variant, gen_y00, or TM_RECV_Y00=1); the other kernels drop its terms at compile time. dE/dr is
    // reduced in a free slot of the harmonics' transpose-reduce: slot 0 (dE/dY_00's) without y00; with it slot NY
    // where NYP > NY, else slot 0 with dE/dY_00's terms in gz, which takes a plain reduce into slot NY. The flush
    // sums NV slots per edge, slot RK being dE/dr.
    const bool y00 = gen_y00 || recv_y00_env();
    const int rslot = !nyp ? -1 : !y00 ? 0 : NY < nyp ? NY : 0;
    const bool gz = y00 && rslot == 0;
    const int nv = rslot == 0 && !y00 ? NY : NY + 1, rk = rslot >= 0 ? rslot : NY;
    const bool dv = dv_gen(wm, NY);  // (then nv == NY, rk == 0)
    o << "#undef GN0\n#define GN0 " << (gh ? "gn0" : "0LL") << "\n#undef NV\n#define NV " << nv << "\n#undef RK\n#define RK "
      << rk << "\n#undef GZ_DECL\n#define GZ_DECL " << (gz ? "fp gz = 0;" : "") << "\n";
    o << "extern \"C\" __global__ void ";
    if (const int lb = recv_k_bounds(wm)) o << "__launch_bounds__(" << recv_threads(wm) << ", " << lb << ") ";
    const bool gx = ga && ga_fixed(wm);  // (the same kernel name: one ga variant per process)
    // TM_RECV_WARP_ATOMIC (default on; atomics variant, not fixed point, dE/dr in slot 0): each warp adds its sums
    // straight to the edge's dE/dY / dE/dr rows (atomics, one per warp and value), or with dv its dE/dvec part
    // (atomics of 3 values, from the staged gradients sD), with no partial-sum ring, barrier or flush
    const bool wa = ga && !gx && rslot == 0 && !y00 && nyp && recv_warp_atomic_env();
    o << "conv_recv" << (gh ? "_gh" : "") << (ga ? "_ga" : "") << "_jit" << K
      << R"SRC((long long N, long long NH, int C, int J, DSpline sp,
    WSrc wm, RowRange rows, const int* __restrict__ snd, const int* __restrict__ species,
    const int* __restrict__ species_r, const double* __restrict__ r, const fp* __restrict__ Y, const fp* __restrict__ H,
    const fp* __restrict__ GO, fp* __restrict__ gY, fp* __restrict__ gr, const int* __restrict__ lq,
    const fp2* __restrict__ lt)SRC";
    if (gh) o << ", fp* __restrict__ GE, long long gn0, int ghz";
    if (gx && sizeof(fp) == 4) o << ", turbomace::cuda_detail::Fixed32 GX, int* __restrict__ gxf";
    else if (gx) o << ", unsigned long long* __restrict__ GX, int* __restrict__ gxf";
    else if (ga) o << ", fp* __restrict__ GH";
    const bool sorted_warp = gname == "_sorted" || gname == "_sorted4";
    const bool sorted_block = gname == "_sorted_block4";
    const bool sorted = sorted_warp || sorted_block;
    const bool ordered = gname == "_ordered" || sorted;
    if (ordered) o << ", const int* __restrict__ perm";
    // (dv: gvec null keeps the dE/dY / dE/dr rows; else each slot's sums go to its edge's staged harmonics row, and
    // every chunk of SB edges ends with their dE/dvec added to gvec)
    if (dv) o << ", const double* __restrict__ vec, double* __restrict__ gvec, int dvset";
    // B200, 128-channel atomic spline receiver. Fold the channel stride and
    // stage Y in 16-byte vectors. Keep the deterministic receiver unchanged
    // as it spills with the constant stride.
    const bool packed = ga && !gx && !wm && !hm && !dv && !y00 && kmode == 1 && host.C == 128 &&
                        std::is_same_v<fp, float> && NY == 16 && recv_stage(wm) == 32 && recv_rb(wm) == 8;
    const bool paired = packed && wa && recv_threads(wm) == 128 && recv_pair_shape(NY);
    const bool ampere = packed && wa && recv_threads(wm) == 128 && sm80_receiver;
    if (paired && env_flag("TM_DEBUG")) fprintf(stderr, "conv: generating paired fp32 receiver FMAs\n");
    const bool packed64 = sm100 && ga && wa && !wm && !dv && kmode == 1 && host.C == 128 &&
                          std::is_same_v<fp, double> && NY == 16 && recv_stage(wm) == 128 && recv_rb(wm) == 8 &&
                          recv_threads(wm) == 128;
    const bool grouped64 = packed64 && paired_planes() && host.ins.size() == 10;
    const bool ampere64 = joint64_sm80() && ga && wa && !wm && !dv && kmode == 1 && host.C == 128 &&
                          std::is_same_v<fp, double> && NY == 16 && recv_stage(wm) == 128 && recv_rb(wm) == 8 &&
                          recv_threads(wm) == 128 && paired_planes() && host.ins.size() == 10;
    o << ") {\n";
    if (packed || packed64) o << "#if __CUDA_ARCH__ == 1000\n  C = 128;\n#endif\n";
    o << R"SRC(  extern __shared__ __align__(16) char smraw[];
  long long* eids = reinterpret_cast<long long*>(smraw);  // [2][RB] edge of each slot
  fp* part = reinterpret_cast<fp*>(smraw + sizeof(long long) * 2 * RB);  // [2][RB][(NY+1) * nw]
)SRC";
    // The same kernel handles changing graph sizes. In a one-dimensional launch
    // both extra indices are zero. A padded slab must exit before reading its row.
    if (sorted_block) o << "  C = 128; J = 1;\n";
    if (sorted_warp)
      o << R"SRC(  // Process corresponding parts of adjacent receivers together.
  C = 128;
  const long long n = blockIdx.x % unsigned(N);
  const int channel = threadIdx.x;
)SRC";
    else if (ga && sm86_receiver && !wm && kmode == 1)
      o << R"SRC(  const long long n = ((long long)blockIdx.z * gridDim.x + blockIdx.x) / J;
  if (n >= N) return;
  const int channel = blockIdx.y * blockDim.x + threadIdx.x;
)SRC";
    else
      o << R"SRC(  const long long n = GN0 + blockIdx.x / J;
  const int channel = threadIdx.x;
)SRC";
    o << "  const int chunk = " << (sorted_warp ? "blockIdx.x / unsigned(N)" : "blockIdx.x % J") << ";\n";
    o << R"SRC(  const int u = threadIdx.x, lane = u & 31, wid = u >> 5, nw = blockDim.x >> 5;
  const int UC = C / CPT;
  int par = 0, cnt = 0;
  auto flush = [&]() {
    __syncthreads();
    const fp* pb = part + par * RB * ((NY + 1) * nw);
    for (int q = u; q < cnt * NV; q += blockDim.x) {
      const int slot = q / NV, k = q - slot * NV;
      const fp* ps = pb + slot * ((NY + 1) * nw);
      fp v = 0;
      for (int w_ = 0; w_ < nw; ++w_) v += ps[k * nw + w_];
      const long long ee = eids[par * RB + slot];
)SRC";
    if (dv)
      o << "      if (gvec) {\n        reinterpret_cast<fp*>(smraw + sizeof(long long) * 2 * RB + sizeof(fp) * 2 * RB * (NY + 1) * "
           "nw + (sizeof(fp) * NY * 3 + sizeof(double) * 4) * " << recv_stage(wm)
        << ")[ee * NY + k] = v;\n        continue;\n      }\n";
    o << R"SRC(      if (k == RK) gr[ee] += v;
      else if (k < NY) gY[ee * NY + k] += v;
      else gY[ee * NY] += v;  // (dE/dY_00 from gz)
    }
    par ^= 1;
    cnt = 0;
  };
)SRC";
    // per path: its (m1, m2) pairs with their (M, cg) entries, in entry order
    struct PP {
      int m1, m2;  // m2: harmonic index (sh_off + m2)
      std::vector<std::pair<int, double>> e;
    };
    auto pairs_of = [&](int ii) {
      const auto& I = host.ins[size_t(ii)];
      std::vector<PP> v;
      std::map<std::pair<int, int>, size_t> at;
      for (size_t q = 0; q < I.cg.size(); ++q) {
        const std::pair<int, int> key{I.m1[q], I.sh_off + I.m2[q]};
        auto it = at.find(key);
        if (it == at.end()) {
          at[key] = v.size();
          v.push_back({key.first, key.second, {}});
          it = at.find(key);
        }
        v[it->second].e.push_back({I.M[q], I.cg[q]});
      }
      return v;
    };
    auto kname = [](int ii, const PP& p) { return "k" + std::to_string(ii) + "_" + std::to_string(p.m1) + "_" + std::to_string(p.m2); };
    auto kval = [&](const PP& p, const std::string& gpre, const char* gsfx) {  // cg g_M + ...
      std::ostringstream s;
      s.precision(17);
      for (size_t i = 0; i < p.e.size(); ++i)
        s << (i ? " + " : "") << "(fp)" << p.e[i].second << " * " << gpre << p.e[i].first << gsfx;
      return s.str();
    };
    // The angular energy adjoint is a polynomial in p = sqrt(3) r_hat.
    // Pull it back to p directly, leaving only three angular components to
    // reduce. A radial component added to dE/dp vanishes in the Jacobian of
    // r_hat. Require the original CG maps and unscaled, normalised harmonics.
    const auto cg = cg_plan(NY, sel);
    const bool canonical = [&] {
      if (cg_enabled) return false;
      if (sizeof(fp) == 4 && hm) return false;
      if (!wa || gh || wm || dv || NY != 16 || kmode != 1 || Cc != 128 ||
          host.ins.size() != 10 || sel.size() != 10 || host.ir_in.b.size() != 2 ||
          host.ir_in.b[0].l != 0 || host.ir_in.b[0].off != 0 || host.ir_in.b[1].l != 1 ||
          host.ir_in.b[1].off != Cc) return false;
      for (int i = 0; i < 10; ++i) {
        if (sel[i] != i) return false;
        if (i == 0 || i == 2 || i == 3 || i == 6)
          for (const auto& p : pairs_of(i)) if (p.m2 >= 4) return false;
      }
      struct Term { int path, m1, harmonic, m; double cg; };
      static constexpr Term terms[] = {
        {1, 0, 1, 0, 0.57735026918962584},
        {1, 1, 2, 0, 0.57735026918962584},
        {1, 2, 3, 0, 0.57735026918962584},
        {4, 0, 4, 2, 0.54772255750516663},
        {4, 0, 5, 1, 0.54772255750516585},
        {4, 0, 6, 0, -0.31622776601683766},
        {4, 0, 8, 0, -0.54772255750516652},
        {4, 1, 5, 0, 0.54772255750516585},
        {4, 1, 6, 1, 0.63245553203367566},
        {4, 1, 7, 2, 0.54772255750516696},
        {4, 2, 4, 0, 0.54772255750516652},
        {4, 2, 6, 2, -0.316227766016838},
        {4, 2, 7, 1, 0.54772255750516574},
        {4, 2, 8, 2, 0.54772255750516652},
        {5, 0, 4, 0, 1},
        {5, 0, 5, 1, 1},
        {5, 0, 6, 2, 1},
        {5, 0, 7, 3, 1},
        {5, 0, 8, 4, 1},
        {6, 0, 1, 2, -0.40824829046386268},
        {6, 0, 1, 4, -0.70710678118654813},
        {6, 0, 2, 1, 0.70710678118654724},
        {6, 0, 3, 0, 0.70710678118654824},
        {6, 1, 1, 1, 0.70710678118654735},
        {6, 1, 2, 2, 0.81649658092772592},
        {6, 1, 3, 3, 0.70710678118654868},
        {6, 2, 1, 0, 0.70710678118654813},
        {6, 2, 2, 3, 0.70710678118654713},
        {6, 2, 3, 2, -0.40824829046386313},
        {6, 2, 3, 4, 0.70710678118654813},
        {7, 0, 9, 4, 0.59761430466719712},
        {7, 0, 10, 3, 0.48795003647426671},
        {7, 0, 11, 2, 0.53452248382484902},
        {7, 0, 11, 4, 0.15430334996209166},
        {7, 0, 12, 1, -0.37796447300922692},
        {7, 0, 13, 0, -0.15430334996209183},
        {7, 0, 14, 1, -0.48795003647426688},
        {7, 0, 15, 0, -0.59761430466719723},
        {7, 1, 10, 0, 0.48795003647426671},
        {7, 1, 11, 1, 0.61721339984836754},
        {7, 1, 12, 2, 0.65465367070797709},
        {7, 1, 13, 3, 0.61721339984836743},
        {7, 1, 14, 4, 0.48795003647426677},
        {7, 2, 9, 0, 0.59761430466719778},
        {7, 2, 10, 1, 0.48795003647426693},
        {7, 2, 11, 0, -0.15430334996209186},
        {7, 2, 12, 3, -0.37796447300922714},
        {7, 2, 13, 2, 0.53452248382484902},
        {7, 2, 13, 4, -0.15430334996209186},
        {7, 2, 14, 3, 0.48795003647426721},
        {7, 2, 15, 4, 0.59761430466719789},
        {8, 0, 9, 0, 1},
        {8, 0, 10, 1, 1},
        {8, 0, 11, 2, 1},
        {8, 0, 12, 3, 1},
        {8, 0, 13, 4, 1},
        {8, 0, 14, 5, 1},
        {8, 0, 15, 6, 1},
        {9, 0, 4, 4, -0.18257418583505527},
        {9, 0, 4, 6, -0.70710678118654802},
        {9, 0, 5, 3, -0.44721359549995754},
        {9, 0, 5, 5, -0.57735026918962606},
        {9, 0, 6, 2, 0.63245553203367622},
        {9, 0, 7, 1, 0.57735026918962584},
        {9, 0, 8, 0, 0.70710678118654791},
        {9, 0, 8, 2, 0.18257418583505508},
        {9, 1, 4, 1, 0.57735026918962584},
        {9, 1, 5, 2, 0.73029674334022143},
        {9, 1, 6, 3, 0.77459666924148329},
        {9, 1, 7, 4, 0.73029674334022121},
        {9, 1, 8, 5, 0.57735026918962595},
        {9, 2, 4, 0, 0.70710678118654857},
        {9, 2, 4, 2, -0.1825741858350553},
        {9, 2, 5, 1, 0.57735026918962618},
        {9, 2, 6, 4, 0.63245553203367622},
        {9, 2, 7, 3, -0.44721359549995787},
        {9, 2, 7, 5, 0.57735026918962651},
        {9, 2, 8, 4, -0.1825741858350553},
        {9, 2, 8, 6, 0.70710678118654879},
      };
      size_t count = 0;
      for (int path : {1, 4, 5, 6, 7, 8, 9}) {
        if (path == 6 && sizeof(fp) == 8) {
          while (count < sizeof(terms) / sizeof(*terms) && terms[count].path == 6) ++count;
          continue;
        }
        const auto& ins = host.ins[size_t(path)];
        const int out_l = path == 1 ? 0 : path == 4 ? 1 : path <= 7 ? 2 : 3;
        if (ins.in_block != (path == 5 || path == 8 ? 0 : 1) ||
            host.ir_out.b[size_t(ins.out_block)].l != out_l) return false;
        for (const auto& p : pairs_of(path))
          for (const auto& [m, c] : p.e) {
            if (count >= sizeof(terms) / sizeof(*terms)) return false;
            const auto& t = terms[count++];
            if (t.path != path || t.m1 != p.m1 || t.harmonic != p.m2 || t.m != m || fp(t.cg) != fp(c)) return false;
          }
      }
      return count == sizeof(terms) / sizeof(*terms);
    }();
    const bool compact = gname == "_adjoint4" || gname == "_block4" || gname == "_sorted4" || sorted_block;
    const bool joint = canonical && (gname == "_adjoint" || gname == "_block" || compact || sorted_warp);
    // Projecting the path 8 angular gradient onto p recovers the cubic
    // without keeping seven extra gradients per channel live. The direct
    // dot product preserves the original fp32 rounding elsewhere.
    const bool direct_cubic = joint && sizeof(fp) == 4 && !(compact && sm100_cubic);
    // For each sender component h, accumulate sum(v * dw) across paths.
    // Multiply by h once, before the unchanged per-edge warp reduction.
    // The joint kernel also shares hp = dot(h1, p) across paths 1, 4, 7.
    const bool adjacent = compact && sm100;
    const bool factor = joint && (!mixed_receiver || adjacent) && env_on("TM_RECV_RADIAL");
    const bool wide_sm80 = joint && ampere;
    if (wide_sm80 && env_flag("TM_DEBUG"))
      fprintf(stderr, "conv: generating SM80 float4 joint receiver\n");
    const bool cartesian = canonical && (sizeof(fp) == 8 || joint);
    if (kmode == 1) {  // K per receiver and channel, in registers
      for (int ii : sel) {
        const auto& I = host.ins[size_t(ii)];
        const auto& B = host.ir_out.b[size_t(I.out_block)];
        if (cg.high.count(ii) || cg.dots.count(ii)) {
          for (int m = 0; m < I.d2; ++m)
            o << "  fp cg" << ii << "_" << m << "[CPT];\n#pragma unroll\n  for (int cc = 0; cc < CPT; ++cc) cg"
              << ii << "_" << m << "[cc] = u < UC ? GO[N * " << B.off << "LL + n * " << I.d2 << "LL * C + "
              << m << "LL * C + channel + cc * UC] : (fp)0;\n";
          continue;
        }
        const auto pp = pairs_of(cartesian && ii == 8 ? 9 : ii);
        if (direct_cubic && ii == 8) o << "  fp p8[7][CPT];\n";
        if (cartesian && ii == 4) o << R"SRC(  fp P0[CPT], P1[CPT], P2[CPT];
)SRC";
        else if (cartesian && ii == 7) o << R"SRC(  fp Q0[CPT], Q1[CPT], Q2[CPT], Q3[CPT], Q4[CPT], Q5[CPT];
)SRC";
        else
          for (const auto& p : pp) o << "  fp " << kname(ii, p) << "[CPT];\n";
        std::set<int> Ms;
        for (const auto& p : pp)
          for (const auto& [M, cg] : p.e) Ms.insert(M);
        o << "#pragma unroll\n  for (int cc = 0; cc < CPT; ++cc) {\n    const fp* gb = GO + N * " << B.off << "LL + n * "
          << 2 * B.l + 1 << "LL * C + channel + cc * UC;\n";
        for (int M : Ms) o << "    const fp g" << M << " = u < UC ? gb[" << M << "LL * C] : (fp)0;\n";
        if (direct_cubic && ii == 8)
          for (int M : Ms) o << "    p8[" << M << "][cc] = g" << M << ";\n";
        if (cartesian && ii == 4) o << R"SRC(    P0[cc] = fp(0.7071067811865475244)*g0;
    P1[cc] = fp(0.7071067811865475244)*g1;
    P2[cc] = fp(0.7071067811865475244)*g2;
)SRC";
        else if (cartesian && ii == 7) o << R"SRC(    Q0[cc] = -g2*fp(0.3333333333333333333)-g4*fp(0.57735026918962576451);
    Q1[cc] = g2*fp(0.6666666666666666667);
    Q2[cc] = -g2*fp(0.3333333333333333333)+g4*fp(0.57735026918962576451);
    Q3[cc] = g1*fp(0.57735026918962576451);
    Q4[cc] = g0*fp(0.57735026918962576451);
    Q5[cc] = g3*fp(0.57735026918962576451);
)SRC";
        else
          for (const auto& p : pp) o << "    " << kname(ii, p) << "[cc] = " << kval(p, "g", "") << ";\n";
        o << "  }\n";
      }
    } else {  // dE/dout of the receiver in registers; K per edge and path
      std::set<std::pair<int, int>> gos;
      for (int ii : sel) {
        const auto& I = host.ins[size_t(ii)];
        for (size_t q = 0; q < I.cg.size(); ++q) gos.insert({I.out_block, I.M[q]});
      }
      for (const auto& [b, m] : gos) {
        const auto& B = host.ir_out.b[b];
        o << "  fp go" << b << "_" << m << "[CPT];\n#pragma unroll\n  for (int cc = 0; cc < CPT; ++cc) go" << b << "_" << m
          << "[cc] = u < UC ? GO[N * " << B.off << "LL + n * " << 2 * B.l + 1 << "LL * C + " << m
          << "LL * C + u + cc * UC] : (fp)0;\n";
      }
    }
    std::ostringstream zr;  // an edge past the cutoff: a zero dE/dH row where the sender sums read every edge
    if (!wm && gh)
      zr << "      if (u < UC && (ghz || !lq))\n#pragma unroll\n        for (int cc = 0; cc < CPT; ++cc)\n#pragma unroll\n"
            "          for (int k = 0; k < " << nci << "; ++k) GE[e * (" << nci << "LL * C) + k * C + u + cc * UC] = (fp)0;\n";
    const int sb = recv_stage(wm);
    // With four warps and four live derivatives, a whole 32-edge tile
    // fits alongside the edge records in the existing 7168-byte allocation.
    const bool block_sum = joint && (gname == "_block" || gname == "_block4" || sorted_block);
    // The compact mixed SM80 warp pass has the same 7168-byte budget.
    // Stage up to 74 edge records once across the four channel warps.
    const bool ampere_tile = ampere && compact && mixed_receiver && !std::getenv("TM_RECV_COMPACT_GY");
    if (sorted_warp || block_sum || packed64 || ampere_tile || (packed && wa && sm100 && recv_threads(wm) == 128)) {
      // Reuse the unused partial-sum ring. The atomic pass takes 64 fp32, 74 paired fp32 or mixed, or 128 fp64 edges
      // (fp32 at most 7104 of 7168 bytes, fp64 22528 of 28800 at RB=8, four warps).
      // One thread resolves the row address before all channels use it.
      o << "#define SB " << (sorted || block_sum ? 32 : packed64 ? 128 : (h16_jit || paired) ? 74 : 64) << "\n";
      // Align the two spline parameters together at byte 16 and stage
      // each paired receiver record beside its sixteen harmonics. The
      // 74 records still occupy 7104 bytes in the existing allocation.
      if (paired)
        o << R"SRC(  struct __align__(16) Edge { const fp* row; long long e; fp t, ih; int sender; int pad; };
  struct Record { Edge edge; float4 y[4]; };
  static_assert(sizeof(Record) == 96, "paired receiver record");
  Record* records = reinterpret_cast<Record*>(smraw);
)SRC";
      else if (grouped64)
        o << R"SRC(  struct __align__(16) Edge { const fp* row; long long e; int sender; fp t, ih; int pad; };
  struct Record { Edge edge; float4 y[8]; };
  static_assert(sizeof(Record) == 176, "fp64 receiver record");
  Record* records = reinterpret_cast<Record*>(smraw);
)SRC";
      else
        o << R"SRC(  struct __align__(16) Edge { const fp* row; long long e; int sender; fp t, ih; int pad; };
  static_assert(sizeof(Edge) == (sizeof(fp) == 4 ? 32 : 48), "record alignment");
  fp* sy = reinterpret_cast<fp*>(smraw);
  Edge* edge = reinterpret_cast<Edge*>(sy + SB * NY);
)SRC";
      if (block_sum)
        o << R"SRC(  constexpr int plane = SB * 4;
  static_assert(SB * (sizeof(Edge) + NY * sizeof(fp)) + 4 * plane * sizeof(fp) == 5120, "joint tile");
  fp* sums = reinterpret_cast<fp*>(edge + SB);
)SRC";
      // Each block owns a contiguous slice of a receiver in forward spline
      // order. Keep the original edge id for Y and all gradient destinations.
      if (sorted_warp)
        o << R"SRC(  const long long first = rows.begin[n], count = rows.end[n] - first;
  const long long eb = first + count * chunk / J;
  const int ne = int(first + count * (chunk + 1) / J - eb);
)SRC";
      else
        o << R"SRC(  long long eb = rows.begin[n] + chunk, ee = rows.end[n];
  if (J == 2 && N <= 1280) {
    const long long first = eb - chunk, mid = first + (ee - first + 1) / 2;
    if (chunk) eb = mid;
    else ee = mid;
    J = 1;
  }
  const int ne = eb < ee ? (int)((ee - eb + J - 1) / J) : 0;
)SRC";
      o << R"SRC(  for (int i0 = 0; i0 < ne; i0 += SB) {
    const int nb = min(SB, ne - i0);
    if (i0) __syncthreads();
)SRC";
      if (sorted) {
        // Four vectors per edge and 32 edges per tile fill the 128 threads.
        o << R"SRC(    const long long p = eb + i0;
    if (u < nb) {
      const int q = lq[p + u];
      const fp2 v = lt[p + u];
      edge[u] = {q < 0 ? nullptr : sp.table + (long long)q * 4 * sp.n_out,
                 perm[p + u], snd[p + u], v.x, v.y, 0};
    }
    if (u < 4 * nb) {
      const long long id = perm[p + (u >> 2)];
      reinterpret_cast<float4*>(sy)[u] = reinterpret_cast<const float4*>(Y)[id * 4 + (u & 3)];
    }
    __syncthreads();
#pragma unroll 1
  for (int i = 0; i < nb; ++i) {
    const Edge& entry = edge[i];
    const fp* row = entry.row;
    if (!row) continue;
)SRC";
      } else if (ampere_tile && !paired && !block_sum) {
        // Preserve the order of active edges within this tile. The four
        // warps share an offset table. The tile barrier before reuse also
        // protects the table. Inactive rows contribute to no atomics.
        o << R"SRC(    __shared__ int count[4];
    const long long id = eb + (long long)(i0 + u) * J;
    const int sender = u < nb ? snd[id] : -1;
    long long loc = -1;
    fp tx = 0, invh = 0;
    if (u < nb) {
      if (lq) {
        loc = lq[id];
        const fp2 v = lt[id];
        tx = v.x;
        invh = v.y;
      } else if (!sp.locate_q(species[sender], species_r[n], r[id], loc, tx, invh)) loc = -1;
    }
    const unsigned mask = __ballot_sync(0xffffffffu, loc >= 0);
    if (!lane) count[wid] = __popc(mask);
    __syncthreads();
    const int active = count[0] + count[1] + count[2] + count[3];
    int offset = __popc(mask & ((1u << lane) - 1));
    if (wid >= 1) offset += count[0];
    if (wid >= 2) offset += count[1];
    if (wid >= 3) offset += count[2];
    if (loc >= 0) {
      edge[offset] = {sp.table + loc * 4 * sp.n_out, id, sender, tx, invh, 0};
      const float4* src = reinterpret_cast<const float4*>(Y + id * NY);
      float4* dst = reinterpret_cast<float4*>(sy + offset * NY);
#pragma unroll
      for (int k = 0; k < 4; ++k) dst[k] = src[k];
    }
    __syncthreads();
  for (int i = 0; i < active; ++i) {
    const Edge& entry = edge[i];
    const fp* row = entry.row;
)SRC";
      } else {
        o << R"SRC(    if (u < nb) {
      const long long e = eb + (long long)(i0 + u) * J;
      int s_ = snd[e];
      long long q = -1;
      fp t_ = 0, ih_ = 0;
      if (lq) {
        q = lq[e];
        const fp2 v = lt[e];
        t_ = v.x;
        ih_ = v.y;
      } else if (!sp.locate_q(species[s_], species_r[n], r[e], q, t_, ih_)) q = -1;
      )SRC" << (paired || grouped64 ? "records[u].edge" : "edge[u]") << R"SRC( = {q < 0 ? nullptr : sp.table + q * 4 * sp.n_out, e, )SRC"
        << (paired ? "t_, ih_, s_" : "s_, t_, ih_") << R"SRC(, 0};
    }
    constexpr int V = NY * sizeof(fp) / 16;
    for (int k = u; k < nb * V; k += blockDim.x) {
      const int i = k / V;
      const long long e = eb + (long long)(i0 + i) * J;
      )SRC" << (paired || grouped64 ? "records[i].y[k % V]" : "reinterpret_cast<float4*>(sy)[k]")
        << R"SRC( = reinterpret_cast<const float4*>(Y)[e * V + k % V];
    }
    __syncthreads();
  for (int i = 0; i < nb; ++i) {
    const Edge& entry = )SRC" << (paired || grouped64 ? "records[i].edge" : "edge[i]") << R"SRC(;
    const fp* row = entry.row;
    if (!row) continue;
)SRC";
      }
      o << R"SRC(    const long long e = entry.e;
    const long long s = entry.sender;
    const fp t = entry.t, ih = entry.ih;
    fp gyl[NYP];
#pragma unroll
    for (int k = 0; k < NYP; ++k) gyl[k] = 0;
    fp grp = 0;
    GZ_DECL
    if (u < UC) {
      const fp* Ye = )SRC" << (paired || grouped64 ? "reinterpret_cast<const fp*>(records[i].y)" : "sy + i * NY") << R"SRC(;
)SRC";
    } else if (sb) {  // edge records of SB edges at a time in shared memory, read by every thread from there
      o << "#define SB " << sb << "\n";
      // (dv: su [SB][4], each edge's unit vector and 1 / r for its dE/dvec, ahead of the records)
      if (dv)
        o << "  fp* sD = reinterpret_cast<fp*>(smraw + sizeof(long long) * 2 * RB + sizeof(fp) * 2 * RB * (NY + 1) * "
             "nw);\n  double* su = reinterpret_cast<double*>(sD + SB * NY * 3);\n"
             "  fp* sy = reinterpret_cast<fp*>(su + 4 * SB);\n";
      else
        o << "  fp* sy = reinterpret_cast<fp*>(smraw + sizeof(long long) * 2 * RB + sizeof(fp) * 2 * RB * (NY + 1) * nw);\n";
      o << R"SRC(  fp* st = sy + SB * NY;  // [SB][2] t, 1/h
  long long* sq = reinterpret_cast<long long*>(st + 2 * SB);  // [SB] spline row (-1: past the cutoff)
  int* ss = reinterpret_cast<int*>(sq + SB);  // [SB] sender
  long long eb = rows.begin[n] + chunk, ee = rows.end[n];
)SRC";
      // Only the visit order changes. Use original edge ids for the location,
      // sender, harmonics and all gradient writes, including skin edges.
      auto edge = [ordered](const char* index) {
        std::string pos = std::string("eb + (long long)(i0 + ") + index + ") * J";
        return ordered ? "perm[" + pos + "]" : pos;
      };
      // Fold the sender stride inside the edge loop. Keep the row gradient
      // loads above on the usual schedule to limit register pressure.
      if (wide_sm80) o << "  C = 128;\n";
      // Contiguous halves coalesce the staged records. Only the atomic
      // receiver can change edge order without changing a fixed reduction.
      if (ga && !gx && !wm && host.C == 128)
        o << R"SRC(#if __CUDA_ARCH__ == 1000
  if (J == 2 && N <= 1280) {
    const long long first = eb - chunk, mid = first + (ee - first + 1) / 2;
    if (chunk) eb = mid;
    else ee = mid;
    J = 1;
  }
#endif
)SRC";
      o << R"SRC(
  const int ne = eb < ee ? (int)((ee - eb + J - 1) / J) : 0;
  for (int i0 = 0; i0 < ne; i0 += SB) {
    const int nb = min(SB, ne - i0);
    __syncthreads();  // the previous records are read
    for (int k = u; k < nb; k += blockDim.x) {
      const long long e = )SRC" << edge("k") << R"SRC(;
      const int s_ = snd[e];
      ss[k] = s_;
)SRC";
      if (wm) o << "      sq[k] = 0;\n";
      else
        o << R"SRC(      long long q = -1;
      fp t_ = 0, ih_ = 0;
      if (lq) {
        q = lq[e];
        const fp2 v = lt[e];
        t_ = v.x;
        ih_ = v.y;
      } else if (!sp.locate_q(species[s_], species_r[n], r[e], q, t_, ih_)) q = -1;
      sq[k] = q;
      st[2 * k] = t_;
      st[2 * k + 1] = ih_;
)SRC";
      o << "    }\n";
      if (dv && wa) {  // (the block's last threads, beside the records' first)
        int L = 0;
        while ((L + 1) * (L + 1) < NY) ++L;
        o << "    if (gvec)\n      for (int k = blockDim.x - 1 - u; k < nb; k += blockDim.x) {\n"
             "        const long long e = eb + (long long)(i0 + k) * J;\n"
             "        const double rr = r[e], ir = rr > 0 ? 1.0 / rr : 0.0;\n"
             "        turbomace::cuda_detail::sph_dY<" << L
          << ", fp>((fp)(vec[3 * e] * ir), (fp)(vec[3 * e + 1] * ir), (fp)(vec[3 * e + 2] * ir), (fp)ir, "
             "sD + k * (NY * 3));\n      }\n";
      } else if (dv)  // (the block's last threads, beside the records' first)
        o << R"SRC(    if (gvec)
      for (int k = blockDim.x - 1 - u; k < nb; k += blockDim.x) {
        const long long e = eb + (long long)(i0 + k) * J;
        const double rr = r[e], ir = rr > 0 ? 1.0 / rr : 0.0;
        su[4 * k] = vec[3 * e] * ir;
        su[4 * k + 1] = vec[3 * e + 1] * ir;
        su[4 * k + 2] = vec[3 * e + 2] * ir;
        su[4 * k + 3] = ir;
      }
)SRC";
      if (packed) {
        // Four aligned float4 per 16-harmonic row. Even the last partial
        // stage contains only whole rows. The ordered pass uses perm below.
        o << (wide_sm80 ? "#if __CUDA_ARCH__ == 800\n" : "#if __CUDA_ARCH__ == 1000\n");
        o << R"SRC(    for (int k = u; k < nb * (NY / 4); k += blockDim.x) {
      const int i = k / (NY / 4);
      const long long e = eb + (long long)(i0 + i) * J;
      reinterpret_cast<float4*>(sy)[k] = reinterpret_cast<const float4*>(Y)[e * (NY / 4) + k % (NY / 4)];
    }
#else
)SRC";
      }
      o << R"SRC(    for (int k = u; k < nb * NY; k += blockDim.x) {
      const int i = k / NY;
      sy[k] = Y[()SRC" << edge("i") << R"SRC() * NY + (k - i * NY)];
    }
)SRC";
      if (packed) o << "#endif\n";
      o << R"SRC(    __syncthreads();
  for (int i = 0; i < nb; ++i) {
    const long long e = )SRC" << edge("i") << R"SRC(;
    if (sq[i] < 0) {
)SRC";
      o << zr.str() << "      continue;\n    }\n";
      if (!wm)
        o << "    const fp* row = " << (hm ? "sp.mxt + sq[i] * MXS" : "sp.table + sq[i] * 4 * sp.n_out")
          << ";\n    const fp t = st[2 * i], ih = st[2 * i + 1];\n";
      o << R"SRC(    const long long s = ss[i];
    fp gyl[NYP];
#pragma unroll
    for (int k = 0; k < NYP; ++k) gyl[k] = 0;
    fp grp = 0;
    GZ_DECL
    if (u < UC) {
      const fp* Ye = sy + i * NY;
)SRC";
    } else {
      o << R"SRC(  for (long long e = rows.begin[n] + chunk, last = rows.end[n]; e < last; e += J) {
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    const long long s = snd[e];
)SRC";
      if (!wm) o << gen_locate("species_r[n]", zr.str().empty() ? "continue;" : "{\n" + zr.str() + "      continue;\n    }", hm);
      o << R"SRC(    fp gyl[NYP];
#pragma unroll
    for (int k = 0; k < NYP; ++k) gyl[k] = 0;
    fp grp = 0;
    GZ_DECL
    if (u < UC) {
      const fp* Ye = Y + e * NY;
)SRC";
    }
    gen_y_loads(o, NY, "      ");
    if (hm)  // (the powers of s = t - 1/2, those of c and d times the row's unscale)
      o << "      const fp sm_ = t - 0.5f, hu_ = row[3 * MXN], t2 = sm_ * sm_ * hu_, t3 = t2 * sm_, d2 = (sm_ + sm_) * hu_, "
           "d3 = (fp)3 * sm_ * sm_ * hu_;\n";
    else if (!wm && bspl_jit)
      o << "      fp bw_[6], bd_[6];\n      sp.bspline_value(t, bw_);\n      sp.bspline_slope(t, bd_);\n";
    else if (!wm)
      o << "      const fp t2 = t * t, t3 = t2 * t, d2 = t + t, d3 = (fp)3 * t2;\n";
    std::set<int> blocks_used;
    for (int ii : sel) blocks_used.insert(host.ins[size_t(ii)].in_block);
    o << "#pragma unroll\n      for (int cc = 0; cc < CPT; ++cc) {\n      const int uc = channel + cc * UC;\n";
    if (gh || ga) {
      o << "      fp acc[" << nci << "];\n";
      for (int k = 0; k < nci; ++k) o << "      acc[" << k << "] = 0;\n";
    }
    for (int b : blocks_used) {
      const auto& B = host.ir_in.b[size_t(b)];
      const int d = 2 * B.l + 1;
      o << "      const fp* hb" << b << " = H + NH * " << B.off << "LL + s * " << d << "LL * C + uc;\n";
      for (int m = 0; m < d; ++m) o << "      const fp h" << b << "_" << m << " = hb" << b << "[" << m << "LL * C];\n";
    }
    if (factor) o << "      fp dr0 = 0, dr1 = 0, dr2 = 0, dr3 = 0, drp = 0;\n";
    for (int i : cg.dots) o << "      fp dot" << i << ";\n";
    // Rank-one pullbacks from paths 1, 4 and 7 share the projection p.h.
    if (joint) o << "      const fp hp=h1_0*y1+h1_1*y2+h1_2*y3;\n      fp U, w6, dw6, w7, dw7;\n";
    for (size_t path = 0; path < sel.size(); ++path) {
      const int ii = sel[path];
      const auto& I = host.ins[size_t(ii)];
      const int ib = I.in_block, ibase = int(host.ir_in.b[size_t(ib)].off / Cc);
      const auto pp = pairs_of(ii);
      std::set<int> m1s;
      std::map<int, std::vector<size_t>> by_m2;
      for (size_t i = 0; i < pp.size(); ++i) {
        m1s.insert(pp[i].m1);
        by_m2[pp[i].m2].push_back(i);
      }
      // Keep three independent radial lookups in flight before contracting the
      // paths. Preserve the order of the Horner steps and all accumulations.
      if (grouped64 && path % 3 == 0) {
        for (size_t k = path; k < std::min(path + 3, sel.size()); ++k) {
          const auto& col = host.ins[size_t(sel[k])].w_off;
          if (bspl_jit) {
            o << "      fp weight_" << k << ", dweight_" << k << ";\n      sp.bspline_both(row, bw_, bd_, " << col
              << "LL + uc, weight_" << k << ", dweight_" << k << ");\n";
            continue;
          }
          o << "      const long long col" << k << " = " << col << "LL + uc;\n"
            << "      const double2 a" << k << " = sp.pair_ab(row, col" << k << ");\n"
            << "      const double2 c" << k << " = sp.pair_cd(row, col" << k << ");\n"
            << "      const fp y_" << k << " = c" << k << ".x + t * c" << k << ".y;\n"
            << "      const fp z_" << k << " = a" << k << ".y + t * y_" << k << ";\n"
            << "      const fp weight_" << k << " = a" << k << ".x + t * z_" << k << ";\n"
            << "      const fp dweight_" << k << " = z_" << k << " + t * (y_" << k << " + t * c" << k << ".y);\n";
        }
      }
      o << "      {\n";
      if (!grouped64) o << "        const long long col = " << I.w_off << "LL + uc;\n";
      if (grouped64)
        o << "        const fp w = weight_" << path << ", dw = dweight_" << path << ";\n";
      else if (wm)
        o << "        const fp w = wm.Wm[e * wm.wstride + col], dw = wm.dWm ? wm.dWm[e * wm.wstride + col] : (fp)0;\n";
      else if (hm)
        o << "        const float2 ab_ = reinterpret_cast<const float2*>(row)[col];\n"
             "        const float2 cd_ = mx_cd(reinterpret_cast<const unsigned*>(row + 2 * MXN)[col]);\n"
             "        const fp w = ab_.x + sm_ * ab_.y + t2 * cd_.x + t3 * cd_.y, dw = ab_.y + d2 * cd_.x + d3 * cd_.y;\n";
      else if (bspl_jit)
        o << "        fp w, dw;\n        sp.bspline_both(row, bw_, bd_, col, w, dw);\n";
      else if (packed64 && paired_planes())
        // The launch verifies the two coefficient planes. Reuse the forward
        // Horner steps y = c + t*d and z = b + t*y in the derivative
        // z + t*(y + t*d), keeping the deterministic kernels unchanged.
        o << "        const double2 ab_ = sp.pair_ab(row, col);\n"
             "        const double2 cd_ = sp.pair_cd(row, col);\n"
             "        const fp y_ = cd_.x + t * cd_.y, z_ = ab_.y + t * y_;\n"
             "        const fp w = ab_.x + t * z_, dw = z_ + t * (y_ + t * cd_.y);\n";
      else if (ampere)
        // Share Horner intermediates between the value and its derivative.
        o << "        fp a_, b_, c_, d_;\n        sp.coef(row, col, a_, b_, c_, d_);\n"
             "        const fp y_ = c_ + t * d_, z_ = b_ + t * y_;\n"
             "        const fp w = a_ + t * z_, dw = z_ + t * (y_ + t * d_);\n";
      else if (paired)  // Evaluate the spline and derivative together, from the same four fp32 coefficients.
        o << "        fp a_, b_, c_, d_;\n        sp.coef(row, col, a_, b_, c_, d_);\n"
             "        fp w = a_ + t * b_, dw = b_;\n"
             "        mx_acc(w, dw, t2, d2, c_, c_);\n"
             "        mx_acc(w, dw, t3, d3, d_, d_);\n";
      else
        o << "        fp a_, b_, c_, d_;\n        sp.coef(row, col, a_, b_, c_, d_);\n"
             "        const fp w = a_ + t * b_ + t2 * c_ + t3 * d_, dw = b_ + d2 * c_ + d3 * d_;\n";
      if (cg.high.count(ii) || cg.dots.count(ii)) {
        for (int h = 0; h < 3; ++h) o << "        const fp h" << h << " = h" << ib << "_" << h << ";\n";
        for (int m = 0; m < I.d2; ++m)
          o << "        const fp g" << m << " = " << (kmode == 1 ? "cg" : "go")
            << (kmode == 1 ? ii : I.out_block) << "_" << m << "[cc];\n";
        gen_cg_receiver(o, cg, ii, wm, gh || ga);
        continue;
      }
      if (joint && ii == 1) {
        o << R"SRC(        U=w*k1_0_1[cc];
        )SRC" << (factor ? "drp += k1_0_1[cc] * dw;" : "grp+=(hp*k1_0_1[cc])*dw;") << R"SRC(
      }
)SRC";
        continue;
      }
      if (joint && ii == 4) {
        o << R"SRC(        const fp ax=P0[cc], ay=P1[cc], az=P2[cc];
        const fp ap=ax*y1+ay*y2+az*y3;
)SRC";
        if (factor)
          o << R"SRC(        drp += ap * dw;
        dr1 -= ax * dw; dr2 -= ay * dw; dr3 -= az * dw;
)SRC";
        else
          o << R"SRC(        const fp ah=ax*h1_0+ay*h1_1+az*h1_2;
        grp+=(ap*hp-ah)*dw;
)SRC";
        o << R"SRC(        U+=w*ap;
        acc[1]-=w*ax; acc[2]-=w*ay; acc[3]-=w*az;
        const fp z=w*hp;
        gyl[1]+=z*ax;gyl[2]+=z*ay;gyl[3]+=z*az;
      }
)SRC";
        continue;
      }
      if (joint && (ii == 6 || ii == 7)) {
        o << "        w" << ii << " = w; dw" << ii << " = dw;\n      }\n";
        continue;
      }
      if (joint && ii == 9) {
        // B, Q are symmetric rank-two tensors and T is a symmetric rank-three
        // tensor contracted once with p. Weight and add before the matrix-vector
        // product: the shared angular derivative is (w6 B - w7 Q + 2 w9 T) h.
        o << R"SRC(        const fp w9=w, dw9=dw;
        constexpr fp a2=fp(0.3726779962499649494), cb2=fp(0.6454972243679028142), c2=fp(0.7453559924999298988);
        const fp B00=k6_0_1[cc];
        const fp B01=k6_0_2[cc];
        const fp B02=k6_0_3[cc];
        const fp B11=k6_1_2[cc];
        const fp B12=k6_1_3[cc];
        const fp B22=k6_2_3[cc];
        const fp Q00=Q0[cc];
        const fp Q01=Q3[cc];
        const fp Q02=Q4[cc];
        const fp Q11=Q1[cc];
        const fp Q12=Q5[cc];
        const fp Q22=Q2[cc];
        const fp T00=(-a2*k9_0_6[cc]-cb2*k9_0_8[cc])*y1+(cb2*k9_0_5[cc])*y2+(cb2*k9_0_4[cc])*y3;
        const fp T01=(cb2*k9_0_5[cc])*y1+(c2*k9_0_6[cc])*y2+(cb2*k9_0_7[cc])*y3;
        const fp T02=(cb2*k9_0_4[cc])*y1+(cb2*k9_0_7[cc])*y2+(-a2*k9_0_6[cc]+cb2*k9_0_8[cc])*y3;
        const fp T11=(c2*k9_0_6[cc])*y1+(c2*k9_1_6[cc])*y2+(cb2*k9_1_7[cc])*y3;
        const fp T12=(cb2*k9_0_7[cc])*y1+(cb2*k9_1_7[cc])*y2+(-a2*k9_1_6[cc]+cb2*k9_1_8[cc])*y3;
)SRC" << (sizeof(fp) == 8 ? "        const fp T22=-T00-T11;\n" : R"SRC(        const fp T22=(-a2*k9_0_6[cc]+cb2*k9_0_8[cc])*y1+(-a2*k9_1_6[cc]+cb2*k9_1_8[cc])*y2+(-a2*k9_2_6[cc]+cb2*k9_2_8[cc])*y3;
)SRC") << R"SRC(        const fp q0=Q00*y1+Q01*y2+Q02*y3;
        const fp q1=Q01*y1+Q11*y2+Q12*y3;
        const fp q2=Q02*y1+Q12*y2+Q22*y3;
        const fp qp=fp(0.8333333333333333333)*(q0*y1+q1*y2+q2*y3);
        U+=w7*qp;
        const fp cross=fp(1.6666666666666666667)*w7*hp;
        acc[1]+=U*y1;gyl[1]+=U*h1_0;gyl[1]+=cross*q0;
        acc[2]+=U*y2;gyl[2]+=U*h1_1;gyl[2]+=cross*q1;
        acc[3]+=U*y3;gyl[3]+=U*h1_2;gyl[3]+=cross*q2;
        const fp b0=B00*y1+B01*y2+B02*y3;
        const fp b1=B01*y1+B11*y2+B12*y3;
        const fp b2=B02*y1+B12*y2+B22*y3;
        const fp z0=T00*y1+T01*y2+T02*y3;
        const fp z1=T01*y1+T11*y2+T12*y3;
        const fp z2=T02*y1+T12*y2+T22*y3;
)SRC";
        // Paths 6, 7 and 9 contribute Bp, qp*p - Qp and T(p)p.
        // The sender gradient and the coefficient of each h in dE/dr
        // use the same vector. Update the pair with one f32x2 FMA.
        const bool together = adjacent && paired && factor;
        if (together)
          o << R"SRC(        drp+=qp*dw7;
        mx_acc(acc[1],dr1,w6,dw6,b0,b0);
        mx_acc(acc[2],dr2,w6,dw6,b1,b1);
        mx_acc(acc[3],dr3,w6,dw6,b2,b2);
        mx_acc(acc[1],dr1,-w7,-dw7,q0,q0);
        mx_acc(acc[2],dr2,-w7,-dw7,q1,q1);
        mx_acc(acc[3],dr3,-w7,-dw7,q2,q2);
        mx_acc(acc[1],dr1,w9,dw9,z0,z0);
        mx_acc(acc[2],dr2,w9,dw9,z1,z1);
        mx_acc(acc[3],dr3,w9,dw9,z2,z2);
)SRC";
        else if (factor)
          o << R"SRC(        drp+=qp*dw7;
        dr1+=dw6*b0; dr2+=dw6*b1; dr3+=dw6*b2;
        dr1-=dw7*q0; dr2-=dw7*q1; dr3-=dw7*q2;
        dr1+=dw9*z0; dr2+=dw9*z1; dr3+=dw9*z2;
)SRC";
        else
          o << R"SRC(        grp+=dw6*(b0*h1_0+b1*h1_1+b2*h1_2);
        grp+=dw7*(qp*hp-(q0*h1_0+q1*h1_1+q2*h1_2));
        grp+=dw9*(z0*h1_0+z1*h1_1+z2*h1_2);
)SRC";
        if (!together)
          o << R"SRC(        acc[1]+=w6*b0-w7*q0+w9*z0;
        acc[2]+=w6*b1-w7*q1+w9*z1;
        acc[3]+=w6*b2-w7*q2+w9*z2;
)SRC";
        o << R"SRC(        const fp tw=w9+w9;
        const fp G00=w6*B00-w7*Q00+tw*T00;
        const fp G01=w6*B01-w7*Q01+tw*T01;
        const fp G02=w6*B02-w7*Q02+tw*T02;
        const fp G11=w6*B11-w7*Q11+tw*T11;
        const fp G12=w6*B12-w7*Q12+tw*T12;
)SRC" << (sizeof(fp) == 8 ? "        const fp G22=-G00-G11;\n" : "        const fp G22=w6*B22-w7*Q22+tw*T22;\n") << R"SRC(        gyl[1]+=G00*h1_0+G01*h1_1+G02*h1_2;
        gyl[2]+=G01*h1_0+G11*h1_1+G12*h1_2;
        gyl[3]+=G02*h1_0+G12*h1_1+G22*h1_2;
      }
)SRC";
        continue;
      }
      if (cartesian && ii == 1) {
        // p.h
        o << R"SRC(        const fp hdp=h1_0*y1+h1_1*y2+h1_2*y3;
        const fp z=w*k1_0_1[cc];
        grp += (k1_0_1[cc]*hdp)*dw;
        acc[1]+=z*y1;acc[2]+=z*y2;acc[3]+=z*y3;
        gyl[1]+=z*h1_0;gyl[2]+=z*h1_1;gyl[3]+=z*h1_2;
      }
)SRC";
        continue;
      }
      if (cartesian && ii == 4) {
        // (a.p)p - a
        o << R"SRC(        const fp ax=P0[cc], ay=P1[cc], az=P2[cc];
        const fp ap = ax*y1+ay*y2+az*y3;
        const fp v0 = ap*y1-ax, v1=ap*y2-ay, v2=ap*y3-az;
        const fp gw = h1_0 * v0 + h1_1 * v1 + h1_2 * v2;
        grp += gw * dw;
        acc[1] += w * v0;
        acc[2] += w * v1;
        acc[3] += w * v2;
        const fp hp = h1_0*y1+h1_1*y2+h1_2*y3;
        const fp wh=w*hp, wa=w*ap;
        gyl[1]+=ax*wh+h1_0*wa;
        gyl[2]+=ay*wh+h1_1*wa;
        gyl[3]+=az*wh+h1_2*wa;
      }
)SRC";
        continue;
      }
      if (cartesian && ii == 5) {
        // p.Qp has gradient 2Qp.
        o << R"SRC(        constexpr fp a2=fp(0.3726779962499649494), b2=fp(0.6454972243679028142), c2=fp(0.7453559924999298988);
        const fp A00=-a2*k5_0_6[cc]-b2*k5_0_8[cc];
        const fp A01=b2*k5_0_5[cc];
        const fp A02=b2*k5_0_4[cc];
        const fp A11=c2*k5_0_6[cc];
        const fp A12=b2*k5_0_7[cc];
        const fp A22=-a2*k5_0_6[cc]+b2*k5_0_8[cc];
        const fp a=A00*y1+A01*y2+A02*y3;
        const fp b=A01*y1+A11*y2+A12*y3;
        const fp c=A02*y1+A12*y2+A22*y3;
        const fp p=a*y1+b*y2+c*y3;
        )SRC" << (factor ? "dr0 += p * dw;" : "grp+=dw*(h0_0*p);") << R"SRC(
        acc[0]+=w*p;
        const fp z=(w+w)*h0_0;
        gyl[1]+=z*a; gyl[2]+=z*b; gyl[3]+=z*c;
      }
)SRC";
        continue;
      }
      if (cartesian && ii == 7) {
        // (5/6)(p.Qp)p - Qp
        o << R"SRC(        const fp xx=Q0[cc], yy=Q1[cc], zz=Q2[cc],xy=Q3[cc],xz=Q4[cc],yz=Q5[cc];
        const fp a=xx*y1+xy*y2+xz*y3;
        const fp b=xy*y1+yy*y2+yz*y3;
        const fp c=xz*y1+yz*y2+zz*y3;
        const fp p=fp(0.8333333333333333333)*(a*y1+b*y2+c*y3);
        const fp v0=p*y1-a, v1=p*y2-b, v2=p*y3-c;
        const fp gw = h1_0 * v0 + h1_1 * v1 + h1_2 * v2;
        grp += gw * dw;
        acc[1] += w * v0;
        acc[2] += w * v1;
        acc[3] += w * v2;
        const fp hp=fp(1.6666666666666666667)*(h1_0*y1+h1_1*y2+h1_2*y3);
        const fp ah=xx*h1_0+xy*h1_1+xz*h1_2;
        const fp bh=xy*h1_0+yy*h1_1+yz*h1_2;
        const fp ch=xz*h1_0+yz*h1_1+zz*h1_2;
        gyl[1]+=w*(hp*a+p*h1_0-ah);
        gyl[2]+=w*(hp*b+p*h1_1-bh);
        gyl[3]+=w*(hp*c+p*h1_2-ch);
      }
)SRC";
        continue;
      }
      if (cartesian && ii == 8) {
        // With t = K9(g8) Y2, the cubic is sqrt(7)/3 p.t with gradient sqrt(7) t.
        // In fp64 the first factor is taken into K9, outside the loop over the edges.
        const bool scaled = joint && sizeof(fp) == 8;
        for (const auto& p : pairs_of(9))
          o << "        const fp K" << p.m1 << "_" << p.m2 << " = " << (scaled ? "fp(0.88191710368819686) * " : "") << kname(ii, p)
            << "[cc];\n";
        o << R"SRC(        const fp t0 = y4 * K0_4 + y5 * K0_5 + y6 * K0_6 + y7 * K0_7 + y8 * K0_8;
        const fp v1 = y4 * K1_4 + y5 * K1_5 + y6 * K1_6 + y7 * K1_7 + y8 * K1_8;
        const fp v2 = y4 * K2_4 + y5 * K2_5 + y6 * K2_6 + y7 * K2_7 + y8 * K2_8;
)SRC";
        if (direct_cubic)
          o << "        const fp v0=p8[0][cc]*y9+p8[1][cc]*y10+p8[2][cc]*y11+p8[3][cc]*y12+"
               "             p8[4][cc]*y13+p8[5][cc]*y14+p8[6][cc]*y15;\n";
        else
          o << "        const fp v0=" << (scaled ? "" : "fp(0.8819171036881969)*") << "(y1*t0+y2*v1+y3*v2);\n";
        o << R"SRC(
        )SRC" << (factor ? "dr0 += v0 * dw;" : "const fp gw = h0_0 * v0;\n        grp += gw * dw;") << R"SRC(
        acc[0] += w * v0;
        const fp q=w*h0_0*fp()SRC" << (scaled ? "3" : "2.6457513110645906") << R"SRC();
        gyl[1]+=q*t0; gyl[2]+=q*v1; gyl[3]+=q*v2;
      }
)SRC";
        continue;
      }
      if (cartesian && ii == 9) {
        // Symmetric T of rank three. T(p,p) contracted with h has gradient 2 T(p,h).
        o << R"SRC(        constexpr fp a2=fp(0.3726779962499649494), b2=fp(0.6454972243679028142), c2=fp(0.7453559924999298988);
        const fp T00=(-a2*k9_0_6[cc]-b2*k9_0_8[cc])*y1+(b2*k9_0_5[cc])*y2+(b2*k9_0_4[cc])*y3;
        const fp T01=(b2*k9_0_5[cc])*y1+(c2*k9_0_6[cc])*y2+(b2*k9_0_7[cc])*y3;
        const fp T02=(b2*k9_0_4[cc])*y1+(b2*k9_0_7[cc])*y2+(-a2*k9_0_6[cc]+b2*k9_0_8[cc])*y3;
        const fp T11=(c2*k9_0_6[cc])*y1+(c2*k9_1_6[cc])*y2+(b2*k9_1_7[cc])*y3;
        const fp T12=(b2*k9_0_7[cc])*y1+(b2*k9_1_7[cc])*y2+(-a2*k9_1_6[cc]+b2*k9_1_8[cc])*y3;
)SRC";
        if (sizeof(fp) == 8) o << R"SRC(        const fp T22=-T00-T11;
)SRC";
        else o << R"SRC(        const fp T22=(-a2*k9_0_6[cc]+b2*k9_0_8[cc])*y1+(-a2*k9_1_6[cc]+b2*k9_1_8[cc])*y2+(-a2*k9_2_6[cc]+b2*k9_2_8[cc])*y3;
)SRC";
        o << R"SRC(        const fp a=T00*y1+T01*y2+T02*y3;
        const fp b=T01*y1+T11*y2+T12*y3;
        const fp c=T02*y1+T12*y2+T22*y3;
        const fp d=T00*h1_0+T01*h1_1+T02*h1_2;
        const fp f=T01*h1_0+T11*h1_1+T12*h1_2;
        const fp g=T02*h1_0+T12*h1_1+T22*h1_2;
        grp+=dw*(a*h1_0+b*h1_1+c*h1_2);
        acc[1]+=w*a; acc[2]+=w*b; acc[3]+=w*c;
        const fp z=w+w;
        gyl[1]+=z*d; gyl[2]+=z*f; gyl[3]+=z*g;
      }
)SRC";
        continue;
      }
      for (const auto& p : pp) {
        if (kmode == 1)
          o << "        const fp K" << p.m1 << "_" << p.m2 << " = " << kname(ii, p) << "[cc];\n";
        else
          o << "        const fp K" << p.m1 << "_" << p.m2 << " = " << kval(p, "go" + std::to_string(I.out_block) + "_", "[cc]")
            << ";\n";
      }
      for (int m1 : m1s) {
        o << "        const fp v" << m1 << " = ";
        bool first = true;
        for (const auto& p : pp)
          if (p.m1 == m1) {
            o << (first ? "" : " + ") << (cartesian && p.m2 == 0 ? "" : "y" + std::to_string(p.m2) + " * ") << "K" << p.m1 << "_" << p.m2;
            first = false;
          }
        o << ";\n";
      }
      if (factor) {
        for (int m1 : m1s) o << "        dr" << ibase + m1 << " += v" << m1 << " * dw;\n";
      } else {
        o << "        const fp gw = ";
        {
          bool first = true;
          for (int m1 : m1s) {
            o << (first ? "" : " + ") << "h" << ib << "_" << m1 << " * v" << m1;
            first = false;
          }
        }
        o << ";\n";
        if (wm)
          o << "        if (wm.gWm) { fp* q = wm.gWm + e * wm.wstride + col; if (wm.ovw) *q = gw; else *q += gw; }\n";
        o << "        grp += gw * dw;\n";
      }
      if (gh || ga)
        for (int m1 : m1s) o << "        acc[" << ibase + m1 << "] += w * v" << m1 << ";\n";
      for (int m1 : m1s) o << "        const fp wh" << m1 << " = w * h" << ib << "_" << m1 << ";\n";
      if (paired) {
        // One term per harmonic per round. Two distinct sums can share a packed FMA
        // without changing the order of the terms in either sum. Slot 0 is dE/dr.
        for (size_t term = 0;; ++term) {
          const PP* prev = nullptr;
          bool any = false;
          for (const auto& [m2, is] : by_m2) {
            if (!m2 || term >= is.size()) continue;
            any = true;
            const auto& y = pp[is[term]];
            if (!prev) {
              prev = &y;
              continue;
            }
            const auto& x = *prev;
            o << "        mx_acc(gyl[" << x.m2 << "], gyl[" << y.m2 << "], wh" << x.m1 << ", wh" << y.m1
              << ", K" << x.m1 << "_" << x.m2 << ", K" << y.m1 << "_" << y.m2 << ");\n";
            prev = nullptr;
          }
          if (!any) break;
          if (prev)
            o << "        gyl[" << prev->m2 << "] += wh" << prev->m1 << " * K" << prev->m1 << "_" << prev->m2 << ";\n";
        }
      } else {
        for (const auto& [m2, is] : by_m2)
          for (size_t i : is)
            if (m2 != 0 || y00)  // (dE/dY_00: only with y00)
              o << "        " << (m2 == 0 && gz ? std::string("gz") : "gyl[" + std::to_string(m2) + "]") << " += wh"
                << pp[i].m1 << " * K" << pp[i].m1 << "_" << m2 << ";\n";
      }
      o << "      }\n";
    }
    if (gh)
      for (int k = 0; k < nci; ++k) o << "      GE[e * (" << nci << "LL * C) + " << k << "LL * C + uc] = acc[" << k << "];\n";
    if (ga)
      for (const auto& B : host.ir_in.b) {
        const int d = 2 * B.l + 1;
        for (int m = 0; m < d; ++m) {
          const std::string at = "NH * " + std::to_string(B.off) + "LL + (s * " + std::to_string(d) + "LL + " +
                                 std::to_string(m) + ") * C + uc", x = "acc[" + std::to_string(B.off / Cc + m) + "]";
          if (!gx) {
            o << "      atomicAdd(GH + " << at << ", " << x << ");\n";
            continue;
          }
          if constexpr (sizeof(fp) == 4) {
            o << "      GX.add(" << at << ", gxf, " << x << ");\n";
            continue;
          }
          // fixed point (ga_fixed): x = h 2^-K + l 2^-(K+52) with integers h, l (|l| <= 2^51), both rounded by
          // adding 1.5 2^52; integer sums do not depend on their order. h is 0 for |x| < 2^-(K+1), and is then not
          // added (one atomic). (A test of h inside that branch, or a branch per path, spill 72 bytes instead of 16.)
          const int K = gx_k();
          auto p2 = [](int e) { return "0x1p" + std::to_string(e); };
          const char* M = "0x1.8p52", *MI = "0x4338000000000000LL";
          o << "      {\n        const fp x_ = " << x << ";\n"
            << "        if (!(fabs(x_) < " << p2(51 - K) << ")) atomicOr(gxf, 1);\n"
            << "        unsigned long long* q_ = GX + 2 * (" << at << ");\n"
            << "        const double t_ = fma(x_, " << p2(K) << ", " << M << ");\n"
            << "        const long long h_ = __double_as_longlong(t_) - " << MI << ";\n"
            << "        const long long l_ = __double_as_longlong(fma(fma(t_ - " << M << ", -" << p2(-K) << ", x_), "
            << p2(K + 52) << ", " << M << ")) - " << MI << ";\n"
            << "        if (h_) atomicAdd(q_, (unsigned long long)h_);\n"
            << "        atomicAdd(q_ + 1, (unsigned long long)l_);\n      }\n";
        }
      }
    if (factor) {
      o << "      grp += hp * drp;\n"
           "      grp += h0_0 * dr0;\n"
           "      grp += h1_0 * dr1;\n"
           "      grp += h1_1 * dr2;\n"
           "      grp += h1_2 * dr3;\n";
    }
    o << "      }\n";  // channels
    if (!wm) o << "      grp *= ih;\n";
    o << "    }\n    fp* pp = part + (par * RB + cnt) * ((NY + 1) * nw);\n";
    // TM_RECV_WARP_ATOMIC=1 (atomics variant, not fixed point, dE/dr in slot 0): each warp adds its sums straight
    // to the edge's dE/dY / dE/dr rows (atomics, 4 warps), with no partial-sum ring, barrier or flush
    if (wa) {
      o << "    gyl[0] = grp;\n";
      std::ostringstream rr;
      // Avoid folding twelve known zeros and atomically adding them to gY.
      // Use the full transpose whenever a consumer needs every lane.
      // The smaller butterfly changes the order of warp sums on the
      // floating-point atomic path only.
      const bool low = !dv && !wm && gname.empty() && low_angular_pair(NY);
      // The SM100 compact row uses adjacent lanes for the four atomics.
      // Other joint receivers keep lanes 0,4,8,12 and the original tree.
      gen_recv_reduce(rr, NY, (cartesian || low) ? 4 : nyp, 0, joint && !adjacent);
      std::string t = rr.str();
      const std::string w = "    if (lane < NY) pp[lane * nw + wid] = gyl[0];\n";
      const size_t at = t.find(w);
      if (at == std::string::npos) throw std::runtime_error("conv: receiver reduce text changed (warp atomics)");
      std::string put =
          "    if (lane == 0) atomicAdd(gr + e, gyl[0]);\n    else if (lane < NY) atomicAdd(gY + e * NY + lane, gyl[0]);\n";
      // Both schedules use lane zero for dE/dr. Select the destination in
      // each lane so a single warp atomic handles all sixteen derivatives.
      if (paired || packed64 || ampere)
        put = "    if (lane < NY) atomicAdd(lane ? gY + e * NY + lane : gr + e, gyl[0]);\n";
      if (cartesian || low)
        put = "    if (lane < 4) atomicAdd(lane ? gY + e * NY + lane : gr + e, gyl[0]);\n";
      if (block_sum)
        put = "    if ((lane & 19) == 0) sums[wid * plane + 4 * i + (lane >> 2)] = gyl[0];\n";
      else if (adjacent)
        put = "    if (lane < 4) atomicAdd(gY + e * 4 + lane, gyl[0]);\n";
      else if (compact)  // Store this receiver's radial part in the unused Y00 slot.
        put = "    if ((lane & 19) == 0) atomicAdd(gY + e * 4 + (lane >> 2), gyl[0]);\n";
      else if (joint)
        put = "    if ((lane & 19) == 0) atomicAdd(lane ? gY + e * NY + (lane >> 2) : gr + e, gyl[0]);\n";
      if (dv)  // (lane k < NY: this warp's dE/dY_k, lane 0 dE/dr; sD row 0 is the unit vector)
        put = R"SRC(    if (gvec) {
      const fp* d_ = sD + i * (NY * 3) + 3 * (lane < NY ? lane : 0);
      const fp g_ = lane < NY ? gyl[0] : (fp)0;
      fp f0 = g_ * d_[0], f1 = g_ * d_[1], f2 = g_ * d_[2];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        f0 += __shfl_xor_sync(0xffffffffu, f0, o);
        f1 += __shfl_xor_sync(0xffffffffu, f1, o);
        f2 += __shfl_xor_sync(0xffffffffu, f2, o);
      }
      if (lane == 0) {
        atomicAdd(gvec + 3 * e, (double)f0);
        atomicAdd(gvec + 3 * e + 1, (double)f1);
        atomicAdd(gvec + 3 * e + 2, (double)f2);
      }
    } else
)SRC" + put;
      t.replace(at, w.size(), put);
      o << t << "  }\n";
      // One thread per (edge, derivative). The next staging barrier
      // protects the reads, including when the tail has fewer than 32 edges.
      if (block_sum) {
        o << R"SRC(    __syncthreads();
    if (u < 4 * nb) {
      const Edge& rec = edge[u >> 2];
      if (rec.row) {
        const int k = u & 3;
        const fp* z = sums + u;
        const fp v = (z[0] + z[plane]) + (z[2 * plane] + z[3 * plane]);
)SRC";
        // One block owns each edge. Overwrite all four compact columns
        // including zeros for inactive skin edges, without a prior memset.
        if (compact)
          o << "        gY[4 * rec.e + k] = v;\n      } else {\n        gY[4 * rec.e + (u & 3)] = 0;\n";
        else
          o << "        atomicAdd(k ? gY + rec.e * NY + k : gr + rec.e, v);\n";
        o << "      }\n    }\n";
      }
    } else if (rslot >= 0) {
      o << "    gyl[" << rslot << "] = grp;\n";
      gen_recv_reduce(o, NY, nyp, rslot == NY ? 1 : 0);
      if (gz)
        o << R"SRC(    {
      fp v = gz;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (lane == 0) pp[NY * nw + wid] = v;
    }
)SRC";
    } else
      gen_recv_reduce(o, NY, nyp);
    if (!wa) {
      o << (dv ? "    if (u == 0) eids[par * RB + cnt] = gvec ? (long long)i : e;\n"
               : "    if (u == 0) eids[par * RB + cnt] = e;\n");
      o << R"SRC(    if (++cnt == RB) flush();
  }
)SRC";
    }
    if (dv && !wa) {  // the chunk's dE/dvec: one thread per edge from its sums (row i of sy: dE/dr in slot 0, dY_k in k)
      int L = 0;
      while ((L + 1) * (L + 1) < NY) ++L;
      const char* R = dv_f64() ? "double" : "float";
      // (dvset: this pass is dE/dvec's first writer, and the only one of these edges: it sets them; the others stay
      // zero)
      o << "  if (gvec) {\n    if (cnt) flush();\n    __syncthreads();\n"
           "    for (int i = u; i < nb; i += blockDim.x) {\n      const double ir = su[4 * i + 3];\n"
           "      if (sq[i] < 0 || !(ir > 0)) continue;\n"
           "      const long long e = eb + (long long)(i0 + i) * J;\n      const fp* g_ = sy + i * NY;\n"
        << "      " << R << " o_[3];\n      turbomace::cuda_detail::sph_dvec_g<" << L << ", " << R << ">((" << R
        << ")su[4 * i], (" << R << ")su[4 * i + 1], (" << R << ")su[4 * i + 2], (" << R << ")ir, g_, (" << R
        << ")g_[0], o_);\n"
           "      double* q_ = gvec + 3 * e;\n"
           "      if (dvset) {\n        q_[0] = o_[0];\n        q_[1] = o_[1];\n        q_[2] = o_[2];\n      } else {\n"
           "        q_[0] += o_[0];\n        q_[1] += o_[1];\n        q_[2] += o_[2];\n      }\n    }\n  }\n";
    }
    if (sb) o << "  }\n#undef SB\n";
    o << R"SRC(  if (cnt) flush();
}
)SRC";
    // Retain the ordinary fp32 receiver. The same model may run on both
    // sides of the size threshold, including during graph recapture.
    // Tiny graphs keep the original reduction order for close contacts.
    if (sizeof(fp) == 4 && wa && !dv && !wm && !h16_jit && gname.empty() && low_angular_pair(NY))
      o << gen_recv_k(NY, wm, sel, "_full", gh, ga);
    // The paired fp64 coefficient planes use the same angular map. Only
    // generate these variants for the full, atomic SM100 receiver.
    if (canonical && (sizeof(fp) == 4 || ((grouped64 || ampere64) && auto_joint && !gx && !y00)) && gname.empty()) {
      o << gen_recv_k(NY, wm, sel, "_adjoint", gh, ga);
      if (ampere && auto_joint && recv_cpt(wm) == 1 && !std::getenv("TM_RECV_COMPACT_GY") &&
          !std::getenv("TM_RECV_RADIAL") && !std::getenv("TM_CONV_ORDER") && !std::getenv("TM_CONV_LOC") &&
          !env_flag("TM_DETERMINISTIC") && env_on("TM_SM80_SORTED_RECV")) {
        o << gen_recv_k(NY, wm, sel, "_sorted", gh, ga);
        o << gen_recv_k(NY, wm, sel, "_sorted4", gh, ga);
        if (!mixed_receiver) o << gen_recv_k(NY, wm, sel, "_sorted_block4", gh, ga);
      }
      if (ampere && !mixed_receiver) o << gen_recv_k(NY, wm, sel, "_block", gh, ga);
      if (compact_gy_env() && (ampere || ampere64 || sm100)) {
        o << gen_recv_k(NY, wm, sel, "_adjoint4", gh, ga);
        if (ampere && !mixed_receiver) o << gen_recv_k(NY, wm, sel, "_block4", gh, ga);
      }
    }
    return o.str();
  }
  // dE/dY and dE/dr of the edge: lane-sums into this warp's slot pp (transpose-reduce), as the receiver passes do
  // extra >= 0: the caller put dE/dr in a transpose slot (slot NY when extra is 1, so lane NY writes it too), so no
  // separate dE/dr reduce
  static void gen_recv_reduce(std::ostringstream& o, int NY, int nyp, int extra = -1, bool sparse4 = false) {
    if (nyp) {
      for (int ob = nyp / 2; ob >= 1; ob >>= 1) {
        const int mask = sparse4 ? 4 * ob : ob;
        o << "    {\n      const bool up = (lane & " << mask << ") != 0;\n";
        for (int i = 0; i < ob; ++i)
          o << "      { const fp snd = up ? gyl[" << i << "] : gyl[" << i + ob << "]; const fp keep = up ? gyl[" << i + ob
            << "] : gyl[" << i << "]; gyl[" << i << "] = keep + __shfl_xor_sync(0xffffffffu, snd, " << mask << "); }\n";
        o << "    }\n";
      }
      if (sparse4)
        for (int stride : {2, 1})
          o << "    gyl[0] += __shfl_xor_sync(0xffffffffu, gyl[0], " << stride << ");\n";
      for (int stride = sparse4 ? 16 : nyp; stride < 32; stride *= 2)
        o << "    gyl[0] += __shfl_xor_sync(0xffffffffu, gyl[0], " << stride << ");\n";
      o << "    if (lane < " << (extra > 0 ? "NY + 1" : "NY") << ") pp[lane * nw + wid] = gyl[0];\n";
    } else {
      o << "#pragma unroll\n    for (int k = 0; k < NY; ++k) {\n      fp v = gyl[k];\n#pragma unroll\n"
           "      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);\n"
           "      if (lane == 0) pp[k * nw + wid] = v;\n    }\n";
    }
    if (extra < 0)
      o << R"SRC(    {
      fp v = grp;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (lane == 0) pp[NY * nw + wid] = v;
    }
)SRC";
  }
  // Shared definitions for the main NVRTC program and the opt-in forward kernels.
  void gen_prelude(std::ostringstream& o, int NY, int nyp, bool wm) const {
    o << "typedef " << (std::is_same_v<fp, float> ? "float" : "double") << " fp;\n";
    o << "typedef " << (std::is_same_v<fp, float> ? "float2" : "double2") << " fp2;\n";
    o << "#define FP32 " << (std::is_same_v<fp, float> ? 1 : 0) << "\n";
    o << "#define NY " << NY << "\n#define NYP " << (nyp ? nyp : NY) << "\n#define KSEG " << RadialOp::kSeg << "\n";
    o << "#define RB " << recv_rb(wm) << "\n#define CPT " << recv_cpt(wm) << "\n";
    if (!wm) o << "#define TM_BSPLINE_ROWS " << int(bspl_jit) << "\n";
    if (sizeof(fp) == 8 && !wm)
      o << (compact_cd_jit ? "#define TM_COMPACT_CD " + std::to_string(compact_cd_jit) + "\n" : "#define TM_FULL_CD 1\n");
    o << R"SRC(
#include "cuda_math.cuh"
using DSpline = turbomace::cuda_detail::DeviceSpline<fp, KSEG>;
using WSrc = turbomace::cuda_detail::DeviceWeights<fp>;
using turbomace::cuda_detail::RowRange;
using turbomace::cuda_detail::csr_row;
)SRC";
    if (!wm && h16_jit) {  // (mixed precision's compact rows, DeviceSpline::mxt)
      o << "#define MXN " << mx16_nout << "LL\n#define MXS " << mx16_stride(mx16_nout) << "LL\n";
      o << R"SRC(// a compact row's (c, d) fp16 pair (low half c) as floats
__device__ __forceinline__ float2 mx_cd(unsigned h) {
  float c, d;
  asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\tcvt.f32.f16 %0, lo;\n\tcvt.f32.f16 %1, hi;\n\t}"
      : "=f"(c), "=f"(d) : "r"(h));
  return make_float2(c, d);
}
// the weight of column c at s = t - 1/2 (su2, su3: s^2 and s^3 times the row's unscale)
__device__ __forceinline__ float mx_w(const float* row, long long c, float s, float su2, float su3) {
  const float2 ab = reinterpret_cast<const float2*>(row)[c];
  const float2 cd = mx_cd(reinterpret_cast<const unsigned*>(row + 2 * MXN)[c]);
  return ab.x + s * ab.y + su2 * cd.x + su3 * cd.y;
}
)SRC";
    }
    if (!wm && pack_jit) {
      const int64_t ncol = w_cols().second - w_cols().first;
      o << "#define PKN " << ncol << "LL\n#define PKS " << pack_stride(ncol) << "LL\n";
      o << R"SRC(// half-size rows (DeviceSpline::mxt): the half of the interval that holds t, and the factors of one edge
struct PackEdge {
  const float2* row;
  float kb, kc, offset;
  __device__ __forceinline__ PackEdge(const float* rows, long long q, float t) {
    const bool upper = t >= 0.5f;
    const float* half = rows + (2 * q + upper) * PKS;
    const float x = 2.f * t - (upper ? 1.5f : 0.5f);
    const float2 scale = reinterpret_cast<const float2*>(half)[PKN];
    row = reinterpret_cast<const float2*>(half);
    kb = x * scale.x;
    kc = x * x * scale.y;
    offset = turbomace::cuda_detail::pack_offset(kb, kc);
  }
  __device__ __forceinline__ float weight(float2 v) const {
    return v.x + turbomace::cuda_detail::pack_tail(__float_as_uint(v.y), kb, kc, offset);
  }
};
)SRC";
    }
    // Shared by the SM100 receiver and two-channel forward kernels. Each lane keeps its own accumulation order.
    if (!wm && (pair_channels() || (ga_on(wm) && !ga_fixed(wm) && recv_pair_shape(NY))))
      o << R"SRC(
__device__ __forceinline__ void mx_acc(float& x, float& y, float a, float b, float c, float d) {
  asm("{ .reg .b64 p, q, r;\n"
      "mov.b64 p, {%2,%3}; mov.b64 q, {%4,%5}; mov.b64 r, {%0,%1};\n"
      "fma.rn.f32x2 r, p, q, r; mov.b64 {%0,%1}, r; }"
      : "+f"(x), "+f"(y) : "f"(a), "f"(b), "f"(c), "f"(d));
}
)SRC";
  }
  // ga (conv_atomic_on: the default): the gh variant's per-edge dE/dH contribution added straight into
  // dE/dH[sender] with atomics (no per-edge rows, no sender pass; the sums' order, so the bits, vary between runs)
  std::string gen_recv_src(int NY, bool wm, bool prelude, bool fused = false, std::vector<int> sel = {},
                           const std::string& gname = "", bool gh = false, bool ga = false) const {
    if (sel.empty()) sel = all_paths();
    std::ostringstream o;
    o.precision(17);
    const std::string K = std::string(wm ? "_wm" : "") + gname;
    const int nci_gh = int(host.ir_in.dim / host.C);
    int nyp = 16;
    while (nyp < NY) nyp *= 2;
    if (nyp > 32) nyp = 0;  // very large lmax: plain shuffle trees
    if (prelude) gen_prelude(o, NY, nyp, wm);
    if (!fused && recv_kmode(wm)) {  // K-form receivers (#748)
      o << gen_recv_k(NY, wm, sel, gname, gh, ga);
      return o.str();
    }
    o << "#undef GN0\n#define GN0 " << (gh ? "gn0" : "0LL") << "\n";
    o << "extern \"C\" __global__ void conv_recv" << (fused ? "_fused" : "") << (gh ? "_gh" : "") << (ga ? "_ga" : "")
      << "_jit" << K << R"SRC((long long N, long long NH, int C, int J, DSpline sp,
    WSrc wm, RowRange rows, const int* __restrict__ snd, const int* __restrict__ species,
    const int* __restrict__ species_r, const double* __restrict__ r, const fp* __restrict__ Y, const fp* __restrict__ H,
    const fp* __restrict__ GO, fp* __restrict__ gY, fp* __restrict__ gr, const int* __restrict__ lq,
    const fp2* __restrict__ lt)SRC";
    if (fused) o << ", fp* __restrict__ GH, fp* __restrict__ GHp, const int* __restrict__ symf";
    if (gh) o << ", fp* __restrict__ GE, long long gn0, int ghz";  // per-edge dE/dH rows [E][nci * C] (TM_CONV_GHBUF)
    if (ga) o << ", fp* __restrict__ GH";  // dE/dH, laid out as H ([block off * NH + (s * d + m) * C + c])
    o << R"SRC() {
  // Warp partials of RB edges go to one half of a ring; one barrier then sums and writes all of them, while
  // the next RB edges fill the other half (one barrier per RB edges instead of per edge).
  extern __shared__ __align__(16) char smraw[];
  long long* eids = reinterpret_cast<long long*>(smraw);  // [2][RB] edge of each slot
  fp* part = reinterpret_cast<fp*>(smraw + sizeof(long long) * 2 * RB);  // [2][RB][(NY+1) * nw]
  const long long n = GN0 + blockIdx.x / J;  // (the gh variant runs a block of receivers from gn0)
  const int chunk = blockIdx.x % J;
  const int u = threadIdx.x, lane = u & 31, wid = u >> 5, nw = blockDim.x >> 5;
  const int UC = C / CPT;  // channels u, u + UC, ... of this thread
  int par = 0, cnt = 0;
  auto flush = [&]() {
    __syncthreads();
    const fp* pb = part + par * RB * ((NY + 1) * nw);
    for (int q = u; q < cnt * (NY + 1); q += blockDim.x) {
      const int slot = q / (NY + 1), k = q - slot * (NY + 1);
      const fp* ps = pb + slot * ((NY + 1) * nw);
      fp v = 0;
      for (int w_ = 0; w_ < nw; ++w_) v += ps[k * nw + w_];
      const long long ee = eids[par * RB + slot];
      if (k < NY) gY[ee * NY + k] += v; else gr[ee] += v;
    }
    par ^= 1;
    cnt = 0;
  };
)SRC";
    {  // dE/dout of the block's receiver, loaded once for all its edges
      std::set<std::pair<int, int>> gos;
      for (int ii : sel) {
        const auto& I = host.ins[size_t(ii)];
        for (size_t q = 0; q < I.cg.size(); ++q) gos.insert({I.out_block, I.M[q]});
      }
      for (const auto& [b, m] : gos) {
        const auto& B = host.ir_out.b[b];
        o << "  fp go" << b << "_" << m << "[CPT];\n#pragma unroll\n  for (int cc = 0; cc < CPT; ++cc) go" << b << "_" << m
          << "[cc] = u < UC ? GO[N * " << B.off << "LL + n * " << 2 * B.l + 1 << "LL * C + " << m
          << "LL * C + u + cc * UC] : (fp)0;\n";
      }
    }
    const int nci = int(host.ir_in.dim / host.C);
    if (fused)  // dE/dH of this node through the reverse edges: fz is uniform (graph symmetric)
      o << "  const bool fz = *symf != 0;\n  fp hacc[CPT][" << nci << "];\n#pragma unroll\n  for (int cc = 0; cc < CPT; ++cc)\n"
           "#pragma unroll\n    for (int k = 0; k < " << nci << "; ++k) hacc[cc][k] = 0;\n";
    o << R"SRC(  for (long long e = rows.begin[n] + chunk, last = rows.end[n]; e < last; e += J) {
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    const long long s = snd[e];
)SRC";
    if (!wm && gh) {  // an edge past the cutoff gets a zero dE/dH row only when the sender sum reads every edge (no
      // location buffer, or TM_CONV_GHSKIP=0: ghz); with lq the sum skips it (TM_CONV_GHSKIP)
      std::ostringstream z;
      z << "{\n      if (u < UC && (ghz || !lq))\n#pragma unroll\n"
           "        for (int cc = 0; cc < CPT; ++cc)\n#pragma unroll\n          for (int k = 0; k < " << nci_gh
        << "; ++k) GE[e * (" << nci_gh << "LL * C) + k * C + u + cc * UC] = (fp)0;\n      continue;\n    }";
      o << gen_locate("species_r[n]", z.str());
    } else if (!wm) o << gen_locate("species_r[n]");  // (uniform)
    o << R"SRC(    fp gyl[NYP];
#pragma unroll
    for (int k = 0; k < NYP; ++k) gyl[k] = 0;
    fp grp = 0;
    if (u < UC) {
      const fp* Ye = Y + e * NY;
)SRC";
    gen_y_loads(o, NY, "      ");
    o << "#pragma unroll\n      for (int cc = 0; cc < CPT; ++cc) {\n      const int uc = u + cc * UC;\n";
    if (gh || ga) {  // this edge's dE/dH[s] contribution: acc[m1] = sum_paths w sum_M c(m1,M) g_M, as the sender pass forms it
      o << "      fp acc[" << nci_gh << "];\n";
      for (int k = 0; k < nci_gh; ++k) o << "      acc[" << k << "] = 0;\n";
    }
    const auto cg = fused ? cg_reuse::Plan{} : cg_plan(NY, sel);
    for (int i : cg.dots) o << "      fp dot" << i << ";\n";
    for (int ii : sel) {
      const auto& I = host.ins[size_t(ii)];
      const int in_off = int(host.ir_in.b[I.in_block].off), d1 = 2 * host.ir_in.b[I.in_block].l + 1;
      std::set<int> m1s, Ms;
      std::set<std::pair<int, int>> hgs;
      std::map<int, std::vector<size_t>> by_m2;  // t[m2] = sum_q cg h g: one FMA per CG entry
      for (size_t q = 0; q < I.cg.size(); ++q) {
        m1s.insert(I.m1[q]);
        Ms.insert(I.M[q]);
        hgs.insert({I.m1[q], I.M[q]});
        by_m2[I.sh_off + I.m2[q]].push_back(q);
      }
      o << "      {\n        const long long col = " << I.w_off << "LL + uc;\n";
      if (wm)
        o << "        const fp w = wm.Wm[e * wm.wstride + col], dw = wm.dWm ? wm.dWm[e * wm.wstride + col] : (fp)0;\n";
      else
        o << "        const fp w = sp.val(row, t, col), dw = sp.der(row, t, ih, col);\n";
      o << "        const fp* hb = H + NH * " << in_off << "LL + s * " << d1 << "LL * C + uc;\n";
      for (int m : m1s) o << "        const fp h" << m << " = hb[" << m << "LL * C];\n";
      for (int m : Ms) o << "        const fp g" << m << " = go" << I.out_block << "_" << m << "[cc];\n";
      if (cg.high.count(ii) || cg.dots.count(ii)) {
        gen_cg_receiver(o, cg, ii, wm, gh || ga);
        continue;
      }
      for (const auto& [a, b] : hgs) o << "        const fp hg" << a << "_" << b << " = h" << a << " * g" << b << ";\n";
      o << "        fp gw = 0;\n";
      for (const auto& [m2, qs] : by_m2) {
        o << "        { fp tq = (fp)" << I.cg[qs[0]] << " * hg" << I.m1[qs[0]] << "_" << I.M[qs[0]] << ";";
        for (size_t i = 1; i < qs.size(); ++i)
          o << " tq += (fp)" << I.cg[qs[i]] << " * hg" << I.m1[qs[i]] << "_" << I.M[qs[i]] << ";";
        o << " gw += y" << m2 << " * tq; gyl[" << m2 << "] += w * tq; }\n";
      }
      if (wm)
        o << "        if (wm.gWm) { fp* q = wm.gWm + e * wm.wstride + col; if (wm.ovw) *q = gw; else *q += gw; }\n";
      o << "        grp += gw * dw;\n";
      if (gh || ga) gen_contract(o, I, true, int(host.ir_in.b[I.in_block].off / host.C));
      if (fused) {  // reverse edge n -> s: the same weight, Y(-x) = (-1)^l Y(x), dE/dout of s
        int lsh = 0;
        while ((lsh + 1) * (lsh + 1) <= I.sh_off) ++lsh;  // sh block l from its offset l^2
        const int out_off = int(host.ir_out.b[I.out_block].off), d2 = 2 * host.ir_out.b[I.out_block].l + 1;
        const int ibase = int(host.ir_in.b[I.in_block].off / host.C);
        std::map<std::pair<int, int>, std::vector<size_t>> by_pair;
        for (size_t q = 0; q < I.cg.size(); ++q) by_pair[{I.m1[q], I.M[q]}].push_back(q);
        std::map<int, std::vector<std::pair<int, int>>> by_m1;
        for (const auto& kv : by_pair) by_m1[kv.first.first].push_back(kv.first);
        o << "        if (fz) {\n          const fp* gs = GO + N * " << out_off << "LL + s * " << d2 << "LL * C + uc;\n";
        o << "          const fp wr = " << (lsh % 2 ? "-w" : "w") << ";\n";
        for (int m : Ms) o << "          const fp q" << m << " = gs[" << m << "LL * C];\n";
        for (const auto& [m1, prs] : by_m1) {
          o << "          { fp z = 0;\n";
          for (const auto& pr : prs) {
            const auto& qs = by_pair[pr];
            o << "            { fp c = (fp)" << I.cg[qs[0]] << " * y" << I.sh_off + I.m2[qs[0]] << ";";
            for (size_t i = 1; i < qs.size(); ++i) o << " c += (fp)" << I.cg[qs[i]] << " * y" << I.sh_off + I.m2[qs[i]] << ";";
            o << " z += c * q" << pr.second << "; }\n";
          }
          o << "            hacc[cc][" << ibase + m1 << "] += wr * z; }\n";
        }
        o << "        }\n";
      }
      o << "      }\n";
    }
    if (gh)  // coalesced: lanes hold consecutive channels
      for (int k = 0; k < nci_gh; ++k)
        o << "      GE[e * (" << nci_gh << "LL * C) + " << k << "LL * C + uc] = acc[" << k << "];\n";
    if (ga)  // coalesced atomics: lanes hold consecutive channels of sender s
      for (const auto& B : host.ir_in.b) {
        const int d = 2 * B.l + 1;
        for (int m = 0; m < d; ++m)
          o << "      atomicAdd(GH + NH * " << B.off << "LL + (s * " << d << "LL + " << m << ") * C + uc, acc["
            << B.off / host.C + m << "]);\n";
      }
    o << "      }\n";  // channels of this thread
    o << "    }\n    fp* pp = part + (par * RB + cnt) * ((NY + 1) * nw);\n";
    if (nyp) {
      // butterfly transpose-reduce: after log2(NYP) exchange stages lane l holds the lane-sum of component l
      for (int ob = nyp / 2; ob >= 1; ob >>= 1) {
        o << "    {\n      const bool up = (lane & " << ob << ") != 0;\n";
        for (int i = 0; i < ob; ++i)
          o << "      { const fp snd = up ? gyl[" << i << "] : gyl[" << i + ob << "]; const fp keep = up ? gyl[" << i + ob
            << "] : gyl[" << i << "]; gyl[" << i << "] = keep + __shfl_xor_sync(0xffffffffu, snd, " << ob << "); }\n";
        o << "    }\n";
      }
      if (nyp == 16) o << "    gyl[0] += __shfl_xor_sync(0xffffffffu, gyl[0], 16);\n";
      o << "    if (lane < NY) pp[lane * nw + wid] = gyl[0];\n";
    } else {
      o << "#pragma unroll\n    for (int k = 0; k < NY; ++k) {\n      fp v = gyl[k];\n#pragma unroll\n"
           "      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);\n"
           "      if (lane == 0) pp[k * nw + wid] = v;\n    }\n";
    }
    o << R"SRC(    {
      fp v = grp;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (lane == 0) pp[NY * nw + wid] = v;
    }
    if (u == 0) eids[par * RB + cnt] = e;
    if (++cnt == RB) flush();
  }
  if (cnt) flush();
)SRC";
    if (fused) {  // GH rows of node n (untiled: NH == N); with J chunks, per-chunk partials summed by k_add_parts
      o << "  if (fz && u < UC) {\n#pragma unroll\n    for (int cc = 0; cc < CPT; ++cc) {\n      const int uc = u + cc * UC;\n";
      for (const auto& B : host.ir_in.b) {
        const int d = 2 * B.l + 1;
        for (int m = 0; m < d; ++m) {
          o << "      { const long long ix = N * " << B.off << "LL + (n * " << d << "LL + " << m << ") * C + uc;\n";
          o << "        if (GHp) GHp[(long long)chunk * N * " << host.ir_in.dim << "LL + ix] = hacc[cc][" << B.off / host.C + m
            << "]; else GH[ix] += hacc[cc][" << B.off / host.C + m << "]; }\n";
        }
      }
      o << "    }\n  }\n";
    }
    o << "}\n";
    return o.str();
  }

  // acc[out] += w * sum_q cg y_m2 x_in through the warp-uniform c(m1,M) = sum_m2 cg y_m2: one FMA per CG entry,
  // then one per (m1, M) pair. Forward: x = h (in m1), out M. Sender pass (send): x = g (in M), out m1.
  template <class Ins>
  static void gen_contract(std::ostringstream& o, const Ins& I, bool send, int base, int cpt = 0, bool pair_fma = false,
                           bool pair_inner = false, bool scale_input = false, const double* post = nullptr) {
    std::map<std::pair<int, int>, std::vector<size_t>> by_pair;
    for (size_t q = 0; q < I.cg.size(); ++q) by_pair[{I.m1[q], I.M[q]}].push_back(q);
    std::map<int, std::vector<std::pair<int, int>>> by_out;
    for (const auto& kv : by_pair) by_out[send ? kv.first.first : kv.first.second].push_back(kv.first);
    // cpt > 0: names carry a channel suffix (w_c, g<M>_c, acc[c][...]) and c(m1,M) is shared by the channels
    const int nc = std::max(cpt, 1);
    auto sfx = [&](int cc) { return cpt ? "_" + std::to_string(cc) : std::string(); };
    for (const auto& [out, prs] : by_out) {
      o << "      {\n";
      if (!scale_input)
        for (int cc = 0; cc < nc; ++cc) o << "        fp z" << sfx(cc) << " = 0;\n";
      for (const auto& pr : prs) {
        const auto& qs = by_pair[pr];
        auto cg = [&](size_t q) { return post ? I.cg[q] / post[base + out] : I.cg[q]; };
        o << "        { fp c = (fp)" << cg(qs[0]) << " * y" << I.sh_off + I.m2[qs[0]] << ";";
        for (size_t i = 1; i < qs.size(); ++i) o << " c += (fp)" << cg(qs[i]) << " * y" << I.sh_off + I.m2[qs[i]] << ";";
        if (scale_input && !pair_inner) {
          for (int cc = 0; cc < nc; ++cc)
            o << " acc[" << cc << "][" << base + out << "] += c * (w" << sfx(cc)
              << " * h" << pr.first << sfx(cc) << ");";
        } else if (scale_input)
          o << " mx_acc(acc[0][" << base + out << "], acc[1][" << base + out << "], c, c, w_0*h"
            << pr.first << "_0, w_1*h" << pr.first << "_1);";
        else if (pair_inner)
          o << " mx_acc(z_0, z_1, c, c, h" << pr.first << "_0, h" << pr.first << "_1);";
        else for (int cc = 0; cc < nc; ++cc)
          o << " z" << sfx(cc) << " += c * " << (send ? "g" : "h") << (send ? pr.second : pr.first) << sfx(cc) << ";";
        o << " }\n";
      }
      if (scale_input) {
        o << "      }\n";
        continue;
      }
      if (pair_fma)
        o << "        mx_acc(acc[0][" << base + out << "], acc[1][" << base + out << "], w_0, w_1, z_0, z_1);\n";
      else for (int cc = 0; cc < nc; ++cc)
        o << "        acc" << (cpt ? "[" + std::to_string(cc) + "]" : std::string()) << "[" << base + out << "] += w" << sfx(cc)
          << " * z" << sfx(cc) << ";\n";
      o << "      }\n";
    }
  }
  // Forward / sender-backward: a warp owns (node, 32-channel slab); every accumulator is a register, no barriers.
  // the output blocks a path group writes in the forward pass, and each one's first accumulator: the blocks of its
  // paths, plus (group 0, own) blocks no path writes (zeros), so the groups together write every block once
  std::vector<std::pair<int, int>> fwd_blocks(const std::vector<int>& sel, bool own) const {
    std::vector<char> in(host.ir_out.b.size(), 0), any(host.ir_out.b.size(), 0);
    for (int ii : sel) in[size_t(host.ins[size_t(ii)].out_block)] = 1;
    for (const auto& I : host.ins) any[size_t(I.out_block)] = 1;
    std::vector<std::pair<int, int>> v;
    int base = 0;
    for (size_t b = 0; b < in.size(); ++b)
      if (in[b] || (own && !any[b])) {
        v.push_back({int(b), base});
        base += 2 * host.ir_out.b[b].l + 1;
      }
    return v;
  }
  // ---- Staged forward (#759, TM_FWD_STAGE: default on in fp64, off in fp32; 0/1 force). Each warp (node, slab)
  // takes its receiver's edges SB at a time (TM_FWD_SB, default 16): lane k loads edge k's record (sender, spline row
  // and t), the edges past the cutoff (skin slots) are dropped with a ballot, and lane k forms its edge's coupling
  // values T(path, M, m1) = sum_m2 cg y_m2 once into the warp's shared-memory rows, so a channel lane no longer forms
  // them per edge. Per edge and channel: the spline weight of each path, wh(m1) = w h(m1), and acc[M] += T wh: about
  // 130 multiply-adds instead of 230 for MACE-MP-0's second layer. The edges are summed in list order
  // (deterministic). On an A100 this is up to 10% faster in fp64 (BaTiO3 20k atoms; Si 32k with MACE-MP-0: 0.5%)
  // but 10-17% slower in fp32, where the spline-table loads bound the previous kernel and the coupling arithmetic
  // was worth only about 3%. TM_FWD_PF=1 loads the next edge's spline coefficients and features while this edge
  // computes (default off: slower in both precisions, and in fp32 it needs more registers than the launch bounds
  // allow).
  static bool fwd_stage_on() {
    static const int v = int(env_int("TM_FWD_STAGE", -1));
    return v < 0 ? std::is_same_v<fp, double> : v != 0;
  }
  static bool paired_planes() {
    static const bool enabled = env_on("TM_SPLINE_PLANES");
    return enabled;
  }
  static int fwd_sb() {
    static const int v = [] {
      const int k = int(env_int("TM_FWD_SB", 16));
      return k >= 32 ? 32 : k >= 16 ? 16 : k >= 8 ? 8 : 4;
    }();
    return v;
  }
  static bool fwd_pf() {
    static const bool on = env_int("TM_FWD_PF", 0) != 0;
    return on;
  }
  // a warp's coupling-value row stride (values): nT padded so that the 8 lanes of a 16-byte store phase hit distinct
  // banks (fp32: 4 mod 32; fp64: 2 mod 16)
  static int fwd_ntp(int nt) {
    const int m = std::is_same_v<fp, float> ? 32 : 16, r = std::is_same_v<fp, float> ? 4 : 2;
    int v = std::max(nt, 1);
    while (v % m != r) ++v;
    return v;
  }
  int fwd_nt(const std::vector<int>& sel) const {  // coupling values (path, M, m1) of these paths
    int n = 0;
    for (int ii : sel) {
      const auto& I = host.ins[size_t(ii)];
      std::set<std::pair<int, int>> pr;
      for (size_t q = 0; q < I.cg.size(); ++q) pr.insert({I.M[q], I.m1[q]});
      n += int(pr.size());
    }
    return n;
  }
  // edges per chunk: TM_FWD_SB, halved while a block's coupling rows (4 warps) would pass 48 KB; 0 when even 4 edges
  // would (wide hidden irreps: those layers keep the previous generator)
  int fwd_sb_eff(bool wide = false) const {
    const size_t row = size_t(fwd_ntp(fwd_nt(all_paths()))) * sizeof(fp) * 4;
    // The paired SM100 fp64 kernel can stage 24 edges at up to 64 KiB
    // per block. Two blocks still fit on an SM at this register count.
    if (wide && paired_planes() && 24 * row <= 64 * 1024) return 24;
    int sb = fwd_sb();
    while (sb > 4 && size_t(sb) * row > 48 * 1024) sb /= 2;
    return size_t(sb) * row > 48 * 1024 ? 0 : sb;
  }
  bool fwd_staged() const { return fwd_stage_on() && fwd_sb_eff() > 0; }
  // the forward kernels' dynamic shared memory per 128-thread block: the staged kernels' 4 warps' coupling rows, the
  // J > 1 sums
  size_t fwd_shmem(int J, bool staged_pair = false, bool wide = false) const {
    const size_t red = J > 1 ? size_t(4 * fwd_cpt()) * size_t(host.ir_out.dim / host.C) * 32 * sizeof(fp) : 0;
    if (!staged_pair && !fwd_staged()) return red;
    const size_t t = size_t(4) * size_t(fwd_sb_eff(wide)) * size_t(fwd_ntp(fwd_nt(all_paths()))) * sizeof(fp);
    return std::max(t, red);
  }
  void gen_fwd_warp(std::ostringstream& o, bool wm, bool full, bool grid = false) const {
    // In a one-dimensional grid the same expression reduces to the
    // original warp index. Each warp still contracts edges in list order.
    if ((slab_rows || grid) && !h16_jit && !wm && full)
      o << R"SRC(  const long long tile_block = (long long)blockIdx.z * gridDim.x + blockIdx.x;
  long long wid = ((tile_block * blockDim.x + threadIdx.x) >> 5) * gridDim.y + blockIdx.y;
)SRC";
    else o << "  long long wid = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n";
  }
  std::string gen_fwd_staged(int NY, bool wm, std::vector<int> sel, const std::string& gname, bool own) const {
    const bool full = sel.empty();
    if (full) sel = all_paths();
    std::ostringstream o;
    o.precision(17);
    const int64_t Cc = host.C;
    const bool f32 = std::is_same_v<fp, float>;
    const auto blocks = fwd_blocks(sel, own);
    std::map<int, int> lbase;
    int nco = 0;
    for (const auto& [b, base] : blocks) {
      lbase[b] = full ? int(host.ir_out.b[size_t(b)].off / Cc) : base;
      nco = full ? int(host.ir_out.dim / Cc) : base + 2 * host.ir_out.b[size_t(b)].l + 1;
    }
    if (blocks.empty()) nco = full ? int(host.ir_out.dim / Cc) : 1;
    const bool split_pair = !f32 && gname == "_pair_split";
    const bool wide = !f32 && (gname == "_pair" || split_pair);
    const int cpt = wide ? 2 : fwd_cpt(), vw = f32 ? 4 : 2;
    int sb = fwd_sb_eff(wide);
    // The automatic two-channel variant keeps the compact mixed spline and
    // the same order of the midpoint polynomial. Prefetch stays on its own path.
    const bool compact = !wm && h16_jit && gname == "_pair";
    const bool cguard = Cc % (32 * cpt) != 0;  // lanes past C (load nothing, store nothing)
    // coupling values in order (path, M, m1): each one's CG entries (cg, harmonic index)
    struct TV {
      int ii, M, m1;
      std::vector<std::pair<double, int>> e;
    };
    std::vector<TV> tv;
    const auto cg = cg_plan(NY, sel);
    const auto lean = lean_plan(NY, wm, sel, true, !wide);
    const bool packed = !wm && !compact && pack_jit, pf = fwd_pf() && !packed;
    for (const auto& [f, k] : lean.pair) tv.push_back({-1, 0, 0, {{f, k}}});
    for (int ii : sel) {
      if (lean) break;
      const auto& I = host.ins[size_t(ii)];
      if (cg.high.count(ii)) {
        // One Y_l per output instead of the full (M, m1) matrix.
        // The existing shared-memory allocation remains an upper bound.
        const int l = cg.high.at(ii).l;
        for (int m = 0; m < I.d2; ++m) tv.push_back({ii, m, -1, {{1., l * l + m}}});
        continue;
      }
      std::map<std::pair<int, int>, size_t> at;
      std::vector<TV> mine;
      for (size_t q = 0; q < I.cg.size(); ++q) {
        const std::pair<int, int> key{I.M[q], I.m1[q]};
        if (!at.count(key)) {
          at[key] = mine.size();
          mine.push_back({ii, I.M[q], I.m1[q], {}});
        }
        mine[at[key]].e.push_back({double(I.cg[q]), I.sh_off + I.m2[q]});
      }
      std::sort(mine.begin(), mine.end(), [](const TV& a, const TV& b) { return std::make_pair(a.M, a.m1) < std::make_pair(b.M, b.m1); });
      tv.insert(tv.end(), mine.begin(), mine.end());
    }
    const int nt = int(tv.size()), ntp = fwd_ntp(nt), ng = (nt + vw - 1) / vw;
    // fewer values per edge: more edges in the same shared memory
    if (lean) sb = std::min(32, sb * fwd_ntp(fwd_nt(sel)) / ntp);
    std::set<std::pair<int, int>> hs;  // (input block, m1) read
    for (int ii : sel) {
      const auto& I = host.ins[size_t(ii)];
      for (size_t q = 0; q < I.cg.size(); ++q) hs.insert({int(I.in_block), I.m1[q]});
    }
    if (!full || compact || wide) o << "#undef NCO\n#undef FCPT\n#undef FSB\n#undef FNTP\n";
    o << "#define NCO " << nco << "\n#define FCPT " << cpt << "\n#define FSB " << sb << "\n#define FNTP " << ntp << "\n";
    const int lb = (compact || wide || fwd_unbounded(wm)) ? 0 : fwd_min_blocks();
    o << "extern \"C\" __global__ void ";
    if (lb > 0) o << "__launch_bounds__(128, " << lb << ") ";
    const char* fv = f32 ? "float4" : "double2";
    o << "conv_fwd_jit" << (wm ? "_wm" : "") << gname << R"SRC((long long N, long long NH, int C, DSpline sp,
    WSrc wm, RowRange rows, const int* __restrict__ snd, const int* __restrict__ species,
    const int* __restrict__ species_r, const double* __restrict__ r,
    const fp* __restrict__ Y, const fp* __restrict__ H, fp* __restrict__ O, const int* __restrict__ lq,
    const fp2* __restrict__ lt, int J, long long n_beg, const int* __restrict__ lp) {
  extern __shared__ __align__(16) unsigned char tm_fwd_sm[];
)SRC";
    gen_fwd_warp(o, wm, full);
    // Both fp64 variants span the full graph. In a split slab the
    // two warps for the same 64 channels must stay adjacent.
    if (split_pair) o << "  J = 2; n_beg = 0;\n";
    else if (wide && paired_planes()) o << "  J = 1; n_beg = 0;\n";
    if (wide && !split_pair) o << R"SRC(  // Launches span the full view. Visit one 64-channel slab of 512 receivers at a time.
  C = 128;
  const int T = 512;
  const long long base = wid & ~(2LL * T - 1);
  const int slot = int(wid - base);
  if (base + 2 * T <= 2 * N) wid = base + 2 * (slot % T) + slot / T;
)SRC";
    o << R"SRC(
  const int lane = threadIdx.x & 31;
  const int jj = (int)(wid % J);
  const int slabs = (C + 32 * FCPT - 1) / (32 * FCPT);
  const long long n = n_beg + (wid / J) / slabs;
  if (J == 1 && n >= N) return;  // (whole warps)
  const int u = (int)((wid / J) % slabs) * 32 * FCPT + lane;
  const bool valid = n < N;
  fp* Ts = (fp*)tm_fwd_sm + (threadIdx.x >> 5) * (FSB * FNTP);  // this warp's coupling rows [FSB][FNTP]
  fp acc[FCPT][NCO];
#pragma unroll
  for (int cc = 0; cc < FCPT; ++cc)
#pragma unroll
    for (int k = 0; k < NCO; ++k) acc[cc][k] = 0;
)SRC";
    if (lean) gen_lean_sums(o, lean);
    o << R"SRC(  const long long e_end = valid ? rows.end[n] : 0;
  for (long long e0 = valid ? rows.begin[n] + jj : 0; e0 < e_end; e0 += (long long)FSB * J) {
    const long long pk = e0 + (long long)lane * J;  // lane k: position pk (lp, TM_CONV_ORDER: records), edge ek
    long long ek = pk;
    int qk = -1, sk = 0;
    fp tk = 0;
    if (lane < FSB && pk < e_end) {
      if (lp) ek = lp[pk];
      sk = snd[pk];
)SRC";
    if (wm)
      o << "      qk = 0;\n";
    else
      o << R"SRC(      if (lq) {
        qk = lq[pk];
        tk = lt[pk].x;
      } else {
        long long q_ = 0;
        fp ih_ = 0;
        if (sp.locate_q(species[sk], species_r[n], r[ek], q_, tk, ih_)) qk = (int)q_;
      }
)SRC";
    o << R"SRC(    }
    const unsigned alive = __ballot_sync(0xffffffffu, qk >= 0);
    if (!alive) continue;
    __syncwarp();  // the previous chunk's rows are read
    if (qk >= 0) {  // lane k: its edge's coupling values into row slot (live edges in list order)
      const fp* Ye = Y + ek * NY;
)SRC";
    gen_y_loads(o, NY, "      ");
    o << "      " << fv << "* tr = reinterpret_cast<" << fv << "*>(Ts + __popc(alive & ((1u << lane) - 1u)) * FNTP);\n";
    auto texpr = [&](int t) {
      if (t >= nt) return std::string("(fp)0");
      std::ostringstream z;
      z.precision(17);
      for (size_t i = 0; i < tv[size_t(t)].e.size(); ++i)
        z << (i ? " + " : "") << "(fp)" << tv[size_t(t)].e[i].first << " * y" << tv[size_t(t)].e[i].second;
      return z.str();
    };
    for (int g = 0; g < ng; ++g) {
      o << "      tr[" << g << "] = make_" << fv << "(";
      for (int k = 0; k < vw; ++k) o << (k ? ", " : "") << texpr(g * vw + k);
      o << ");\n";
    }
    o << "    }\n    __syncwarp();\n";
    // the loads of one edge (current or next) into named registers (cst: const declarations); vars: their names
    // without the suffix, for the prefetch rotation
    std::vector<std::string> vars;
    auto loads = [&](const std::string& sfx, const std::string& sv, const std::string& qv, const std::string& ev,
                     const std::string& ind, bool cst) {
      vars.clear();
      const std::string q = cst ? "const " : "";
      if (compact)
        o << ind << "const fp* row" << sfx << " = sp.mxt + (long long)" << qv << " * MXS;\n"
          << ind << "const fp sm_ = t_c - 0.5f, hu_ = row" << sfx
          << "[3 * MXN], su2_ = sm_ * sm_ * hu_, su3_ = su2_ * sm_;\n";
      else if (packed) o << ind << "const PackEdge at" << sfx << "(sp.mxt, " << qv << ", t" << sfx << ");\n";
      else if (!wm) o << ind << "const fp* row" << sfx << " = sp.table + (long long)" << qv << " * 4 * sp.n_out;\n";
      if (!wm && !compact && bspl_jit)
        o << ind << "fp bw" << sfx << "[6];\n" << ind << "sp.bspline_value(" << (sfx == "_n" ? "t_n" : "t_c") << ", bw"
          << sfx << ");\n";
      for (int ii : sel) {
        const auto& I = host.ins[size_t(ii)];
        for (int cc = 0; cc < cpt; ++cc) {
          const std::string col = std::to_string(I.w_off) + "LL + u + " + std::to_string(32 * cc);
          const std::string g = cguard ? "u + " + std::to_string(32 * cc) + " < C ? " : "";
          const std::string nm = std::to_string(ii) + "_" + std::to_string(cc);
          if (wm) {
            o << ind << q << "fp wv" << nm << sfx << " = " << g << "wm.Wm[" << ev << " * wm.wstride + " << col << "]"
              << (cguard ? " : (fp)0" : "") << ";\n";
            vars.push_back("wv" + nm);
          } else if (compact) {
            o << ind << "const fp wv" << nm << sfx << " = mx_w(row" << sfx << ", " << col << ", sm_, su2_, su3_);\n";
          } else if (packed) {
            o << ind << "const float2 pv" << nm << " = " << g << "at" << sfx << ".row[" << packed_col(ii, cc) << "]"
              << (cguard ? " : make_float2(0.f, 0.f)" : "") << ";\n";
          } else if (bspl_jit) {
            o << ind << q << "fp wv" << nm << sfx << " = " << g << "sp.bspline_at(row" << sfx << ", bw" << sfx << ", " << col
              << ")" << (cguard ? " : (fp)0" : "") << ";\n";
            vars.push_back("wv" + nm);
          } else if (f32) {
            o << ind << q << "float4 cf" << nm << sfx << " = " << g << "reinterpret_cast<const float4*>(row" << sfx << ")[" << col
              << "]" << (cguard ? " : make_float4(0.f, 0.f, 0.f, 0.f)" : "") << ";\n";
            vars.push_back("cf" + nm);
          } else {
            o << ind << "double2 cfa" << nm << sfx << " = make_double2(0., 0.), cfb" << nm << sfx << " = make_double2(0., 0.);\n";
            o << ind << (cguard ? "if (u + " + std::to_string(32 * cc) + " < C) " : "") << "{ fp a_, b_, c_, d_; sp.coef(row" << sfx
              << ", " << col << ", a_, b_, c_, d_); cfa" << nm << sfx << " = make_double2(a_, b_); cfb" << nm << sfx
              << " = make_double2(c_, d_); }\n";
            vars.push_back("cfa" + nm);
            vars.push_back("cfb" + nm);
          }
        }
      }
      for (const auto& [b, m] : hs) {
        const int in_off = int(host.ir_in.b[size_t(b)].off), d1 = 2 * host.ir_in.b[size_t(b)].l + 1;
        for (int cc = 0; cc < cpt; ++cc) {
          const std::string nm = "hv" + std::to_string(b) + "_" + std::to_string(m) + "_" + std::to_string(cc);
          o << ind << q << "fp " << nm << sfx << " = " << (cguard ? "u + " + std::to_string(32 * cc) + " < C ? " : "") << "H[NH * "
            << in_off << "LL + (long long)" << sv << " * " << d1 << "LL * C + u + " << m << "LL * C + " << 32 * cc << "]"
            << (cguard ? " : (fp)0" : "") << ";\n";
          vars.push_back(nm);
        }
      }
    };
    // the current edge (registers sfx): per path the weight w and wh(m1) = w h(m1) (weights), then acc[M] += T(M, m1)
    // wh(m1) in (M, m1) order with its coupling row i, each 16-byte group of the row loaded once (contract)
    auto weights = [&](const std::string& sfx, const std::string& tvar, const std::string& ind) {
      for (int ii : sel) {
        const auto& I = host.ins[size_t(ii)];
        std::set<int> m1s;
        for (size_t q = 0; q < I.cg.size(); ++q) m1s.insert(I.m1[q]);
        for (int cc = 0; cc < cpt; ++cc) {
          const std::string nm = std::to_string(ii) + "_" + std::to_string(cc);
          const std::string c = "_" + std::to_string(cc);
          if (wm || compact || bspl_jit)
            o << ind << "const fp w" << nm << " = wv" << nm << sfx << ";\n";
          else if (packed)
            o << ind << "const fp w" << nm << " = at" << sfx << ".weight(pv" << nm << ");\n";
          else if (f32)
            o << ind << "const fp w" << nm << " = cf" << nm << sfx << ".x + " << tvar << " * (cf" << nm << sfx << ".y + " << tvar
              << " * (cf" << nm << sfx << ".z + " << tvar << " * cf" << nm << sfx << ".w));\n";
          else
            o << ind << "const fp w" << nm << " = cfa" << nm << sfx << ".x + " << tvar << " * (cfa" << nm << sfx << ".y + " << tvar
              << " * (cfb" << nm << sfx << ".x + " << tvar << " * cfb" << nm << sfx << ".y));\n";
          if (cg.uses(ii) || lean) continue;
          for (int m : m1s)
            o << ind << "const fp wh" << ii << "_" << m << c << " = w" << nm << " * hv" << I.in_block << "_" << m << c << sfx << ";\n";
        }
      }
    };
    auto lean_pair = [&](const std::string& ind) {
      for (int t = 0; t < nt; ++t)
        o << ind << "const fp e" << t << " = tg" << t / vw << "." << "xyzw"[t % vw] << ";\n";
    };
    auto staged_projection = [&](int ii, int cc, const std::string& weight) {
      auto coupling = [&](int m, int h) {
        for (int t = 0; t < nt; ++t)
          if (tv[t].ii == ii && tv[t].M == m && tv[t].m1 == h)
            return "tg" + std::to_string(t / vw) + "." + "xyzw"[t % vw];
        return std::string();
      };
      gen_projection(o, cg, ii, cc, lbase.at(host.ins[ii].out_block), weight, "_c", coupling);
    };
    auto contract = [&](const std::string& ind) {
      o << ind << "const " << fv << "* trow = reinterpret_cast<const " << fv << "*>(Ts + i * FNTP);\n";
      const char* comp[] = {"x", "y", "z", "w"};
      for (int g = 0; g < ng; ++g) o << ind << "const " << fv << " tg" << g << " = trow[" << g << "];\n";
      if (lean) {
        lean_pair(ind);
        for (int k = 0; k < 10; ++k)
          for (int cc = 0; cc < cpt; ++cc) o << ind << "const fp lw" << k << "_" << cc << " = w" << lean.paths[k] << "_" << cc << ";\n";
        gen_lean(o, lean, -1, cpt, ind, "_c", false);
        return;
      }
      for (int ii : sel)
        if (cg.uses(ii))
          for (int cc = 0; cc < cpt; ++cc) staged_projection(ii, cc, "w" + std::to_string(ii) + "_" + std::to_string(cc));
      for (int t = 0; t < nt; ++t) {
        const int ii = tv[size_t(t)].ii, cbase = lbase.at(host.ins[size_t(ii)].out_block);
        if (cg.uses(ii)) continue;
        for (int cc = 0; cc < cpt; ++cc)
          o << ind << "acc[" << cc << "][" << cbase + tv[size_t(t)].M << "] += tg" << t / vw << "." << comp[t % vw] << " * wh" << ii
            << "_" << tv[size_t(t)].m1 << "_" << cc << ";\n";
      }
    };
    o << "    unsigned rest = alive;\n    int src = __ffs(rest) - 1;\n";
    o << "    int s_c = __shfl_sync(0xffffffffu, sk, src), q_c = __shfl_sync(0xffffffffu, qk, src);\n";
    o << "    fp t_c = __shfl_sync(0xffffffffu, tk, src);\n";
    if (wm) o << "    long long e_c = e0 + (long long)src * J;\n";
    if (pf) loads("_c", "s_c", "q_c", "e_c", "    ", false);
    o << "    for (int i = 0; rest; ++i) {\n";
    o << "      const unsigned nxt = rest & (rest - 1u);\n";
    if (pf) {
      // the next live edge's records and loads (none past the chunk's last: it reloads this edge, unused)
      o << "      const int src_n = nxt ? __ffs(nxt) - 1 : src;\n";
      o << "      const int s_n = __shfl_sync(0xffffffffu, sk, src_n), q_n = __shfl_sync(0xffffffffu, qk, src_n);\n";
      o << "      const fp t_n = __shfl_sync(0xffffffffu, tk, src_n);\n";
      if (wm) o << "      const long long e_n = e0 + (long long)src_n * J;\n";
      weights("_c", "t_c", "      ");  // (frees this edge's coefficient registers for the next edge's)
      loads("_n", "s_n", "q_n", "e_n", "      ", true);
      contract("      ");
      o << "      src = src_n;\n      s_c = s_n;\n      q_c = q_n;\n      t_c = t_n;\n";
      if (wm) o << "      e_c = e_n;\n";
      for (const auto& v : vars) o << "      " << v << "_c = " << v << "_n;\n";
    } else {
      if (wide) {
        // Load only one pair of channel weights at a time. Keeping all ten
        // paths live beside 80 fp64 accumulators spills on SM100.
        o << "      const fp* row_c = sp.table + (long long)q_c * 4 * sp.n_out;\n";
        if (bspl_jit) o << "      fp bw_[6];\n      sp.bspline_value(t_c, bw_);\n";
        for (const auto& [b, m] : hs) {
          const int in_off = int(host.ir_in.b[size_t(b)].off), d1 = 2 * host.ir_in.b[size_t(b)].l + 1;
          for (int cc = 0; cc < cpt; ++cc)
            o << "      const fp hv" << b << "_" << m << "_" << cc << "_c = H[NH * " << in_off
              << "LL + (long long)s_c * " << d1 << "LL * C + u + " << m << "LL * C + " << 32 * cc << "];\n";
        }
        o << "      const double2* trow = reinterpret_cast<const double2*>(Ts + i * FNTP);\n";
        // Fetch the staged coupling vectors before issuing the spline reads.
        for (int g = 0; g < ng && !lean; ++g) o << "      const double2 tg" << g << " = trow[" << g << "];\n";
        int first = 0;
        std::vector<char> read(size_t(ng), 0);
        for (size_t at = 0; at < sel.size(); ++at) {
          const int step = lean ? conv_lean::order[at] : 0;
          const int ii = lean ? lean.paths[size_t(step)] : sel[at];
          const auto& I = host.ins[size_t(ii)];
          std::set<int> m1s(I.m1.begin(), I.m1.end());
          for (int cc = 0; cc < cpt; ++cc) {
            const std::string weight = (lean ? "lw" + std::to_string(step) : "cw" + std::to_string(ii)) + "_" + std::to_string(cc);
            if (cg.uses(ii) || lean) o << "      fp " << weight << ";\n";
            // The launch checks the actual spline pitch. Each plane supplies
            // a contiguous pair of coefficients for every lane.
            if (bspl_jit)
              o << "      { const fp w = sp.bspline_at(row_c, bw_, " << I.w_off << "LL + u + " << 32 * cc << ");\n";
            else if (paired_planes())
              o << "      { const long long col = " << I.w_off << "LL + u + " << 32 * cc << ";\n"
                 "        const double2 a = sp.pair_ab(row_c, col);\n"
                 "        const double2 b = sp.pair_cd(row_c, col);\n"
                 "        const fp w = a.x + t_c * (a.y + t_c * (b.x + t_c * b.y));\n";
            else
              o << "      { fp a, b, c, d; sp.coef(row_c, " << I.w_off << "LL + u + " << 32 * cc << ", a, b, c, d);\n"
                << "        const fp w = a + t_c * (b + t_c * (c + t_c * d));\n";
            if (cg.uses(ii) || lean) {
              o << "        " << weight << " = w;\n      }\n";
              if (!lean) staged_projection(ii, cc, weight);
              continue;
            }
            for (int m : m1s) o << "        const fp wh" << m << " = w * hv" << I.in_block << "_" << m << "_" << cc << "_c;\n";
            for (int t = first; t < nt && tv[size_t(t)].ii == ii; ++t)
              o << "        acc[" << cc << "][" << lbase.at(I.out_block) + tv[size_t(t)].M << "] += tg" << t / 2
                << "." << (t % 2 ? "y" : "x") << " * wh" << tv[size_t(t)].m1 << ";\n";
            o << "      }\n";
          }
          if (lean) {
            // Pair constants from the first path that needs one
            for (const auto& l : lean.lines)
              for (const auto& t : l.sum)
                if (l.path == step && t.b[0] == 'e' && !read[size_t(std::stoi(t.b.substr(1)) / 2)]) {
                  const int g = std::stoi(t.b.substr(1)) / 2;
                  read[size_t(g)] = 1;
                  o << "      const double2 tg" << g << " = trow[" << g << "];\n";
                  for (int k = 2 * g; k < std::min(nt, 2 * g + 2); ++k)
                    o << "      const fp e" << k << " = tg" << g << (k % 2 ? ".y" : ".x") << ";\n";
                }
            gen_lean(o, lean, step, cpt, "      ", "_c", false);
          }
          while (first < nt && tv[size_t(first)].ii == ii) ++first;
          if (at == 4) o << "      asm volatile(\"\" ::: \"memory\");\n";
        }
      } else {
        loads("_c", "s_c", "q_c", "e_c", "      ", true);
        weights("_c", "t_c", "      ");
        contract("      ");
      }
      o << "      src = nxt ? __ffs(nxt) - 1 : src;\n";
      o << "      s_c = __shfl_sync(0xffffffffu, sk, src);\n      q_c = __shfl_sync(0xffffffffu, qk, src);\n";
      o << "      t_c = __shfl_sync(0xffffffffu, tk, src);\n";
      if (wm) o << "      e_c = e0 + (long long)src * J;\n";
    }
    o << "      rest = nxt;\n    }\n  }\n";
    if (lean) gen_lean_out(o, lean, cpt, [&](int b) { return lbase.at(b); }, packed);
    else if (packed) gen_pack_out(o, sel, cpt, [&](int b) { return lbase.at(b); }, cguard);
    // For a fixed pair only the odd warp stores a partial sum. Map
    // both warps to one slot, halving the reduction buffer to 40 KiB.
    o << R"SRC(  if (J > 1) {
    fp* red = (fp*)tm_fwd_sm;  // (the coupling rows, done with)
    const int w = threadIdx.x >> )SRC" << (split_pair ? 6 : 5) << R"SRC(;
    __syncthreads();
    if (jj != 0)
#pragma unroll
      for (int cc = 0; cc < FCPT; ++cc)
#pragma unroll
        for (int k = 0; k < NCO; ++k) red[((w * FCPT + cc) * NCO + k) * 32 + lane] = acc[cc][k];
    __syncthreads();
    if (jj != 0) return;
    for (int q = 1; q < J; ++q) {
      const int slot = )SRC" << (split_pair ? "w" : "w + q") << R"SRC(;
#pragma unroll
      for (int cc = 0; cc < FCPT; ++cc)
#pragma unroll
        for (int k = 0; k < NCO; ++k) acc[cc][k] += red[((slot * FCPT + cc) * NCO + k) * 32 + lane];
    }
  }
  if (!valid) return;
)SRC";
    for (const auto& [b, base] : blocks) {
      const auto& B = host.ir_out.b[size_t(b)];
      const int d = 2 * B.l + 1;
      for (int m = 0; m < d; ++m)
        for (int cc = 0; cc < cpt; ++cc)
          o << "  " << (cguard ? "if (u + " + std::to_string(32 * cc) + " < C) " : "") << "O[N * " << B.off << "LL + (n * " << d
            << "LL + " << m << ") * C + u + " << 32 * cc << "] = acc[" << cc << "][" << lbase.at(b) + m << "];\n";
    }
    o << "}\n";
    return o.str();
  }
  bool pair_channels() const {
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13
    return sizeof(fp) == 4 && pair_eligible();
#else
    return false;
#endif
  }
  // Keep deterministic calls and explicit receiver overrides on the
  // same compact coefficients as the unpaired reference kernel.
  static bool mixed_full_rows() {
    static const bool enabled = conv_atomic_env() && !std::getenv("TM_CONV_ATOMIC");
    return enabled;
  }
  bool pair_mixed() const { return h16_jit && pair_channels(); }
  bool pair_eligible() const {
    static const bool automatic = !std::getenv("TM_FWD_CPT") && !std::getenv("TM_CONV_FWD_BOUNDS");
    static const bool auto_mixed = !std::getenv("TM_FWD_STAGE") && !std::getenv("TM_FWD_PF") &&
                                   !std::getenv("TM_FWD_SB") && !std::getenv("TM_MX_H16");
    if constexpr (std::is_same_v<fp, double>)
      return sm100 && automatic && auto_mixed && host.C == 128 && input_has_l() &&
             fwd_staged() && host.ir_out.dim / host.C == 40 && host.ins.size() == 10;
    return sm100 && automatic && std::is_same_v<fp, float> && host.C == 128 && input_has_l() &&
           !fwd_staged() && host.ir_out.dim / host.C == 40 &&
           (!h16_jit || (auto_mixed && !fwd_pf() && fwd_sb_eff() > 0));
  }
  // The SM100 paired fp32 and mixed kernels can consume ordered records directly. Keep the
  // generic pair when location precomputation or ordering is disabled for A/B.
  bool ordered_pair() const {
    return sizeof(fp) == 4 && conv_loc_env() && conv_order_env();
  }
  // Each lane gathers one edge record. The warp then consumes the valid
  // records in increasing edge order. The scalar-input variant has no
  // permutation and uses all 16 harmonics. The pair needs only four.
  // In reverse, broadcast just the metadata to limit register pressure.
  static void gen_edge_tile(std::ostringstream& o, bool l0, bool recv = false) {
    const int n = recv ? 0 : l0 ? 16 : 4;
    o << "  for (long long start = e_beg; start < e_end; start += 32 * J) {\n";
    if (n) o << "    float4 tile[" << n / 4 << "] = {};\n";
    o << R"SRC(    const long long p = start + lane * J;
    long long index = -1;
    int sender = 0;
    fp frac = 0, ih = 0;
    if (p < e_end) {
      sender = snd[p];
)SRC";
    o << "      const long long e = " << (l0 ? "p" : "lp ? lp[p] : p") << ";\n";
    o << R"SRC(      if (lq) {
        index = lq[p];
        if (index >= 0) { frac = lt[p].x; ih = lt[p].y; }
      } else {
        if (!sp.locate_q(species[sender], species_r[n], r[e], index, frac, ih)) index = -1;
      }
)SRC";
    if (n) {
      o << "      if (index >= 0) {\n";
      for (int k = 0; k < n / 4; ++k)
        o << "        tile[" << k << "] = reinterpret_cast<const float4*>(Y + e * NY)[" << k << "];\n";
      o << "      }\n";
    }
    o << "    }\n    unsigned live = __ballot_sync(0xffffffffu, index >= 0);\n"
      << "#pragma unroll " << (l0 ? 1 : 2) << "\n"
      << R"SRC(    for (; live; live &= live - 1) {
      const int src = __ffs(live) - 1;
      const long long q = __shfl_sync(0xffffffffu, index, src);
      const long long s = __shfl_sync(0xffffffffu, sender, src);
      const fp t = __shfl_sync(0xffffffffu, frac, src);
)SRC";
    if (recv) {
      o << "      const long long e = start + src * J;\n"
        << "      ihc = __shfl_sync(0xffffffffu, ih, src);\n";
      for (int k = 0; k < 16; ++k)
        o << "      yc" << k << " = Y[e * NY + " << k << "];\n";
    }
    for (int k = 0; k < n; ++k)
      o << "      " << (l0 ? "yc" : "const fp y") << k << " = __shfl_sync(0xffffffffu, tile[" << k / 4
        << "]." << "xyzw"[k % 4] << ", src);\n";
  }

  std::string gen_fwd_kernel(int NY, bool wm, std::vector<int> sel = {}, const std::string& gname = "",
                             bool own = true, bool paired = false, bool factor = false) const {
    if (fwd_staged()) return gen_fwd_staged(NY, wm, std::move(sel), gname, own);
    const bool full = sel.empty();
    if (full) sel = all_paths();
    std::ostringstream o;
    o.precision(17);
    const int64_t Cc = host.C;
    // accumulators: every output component (all paths: the original layout), else this group's blocks only
    const auto blocks = fwd_blocks(sel, own);
    std::map<int, int> lbase;
    int nco = 0;
    for (const auto& [b, base] : blocks) {
      lbase[b] = full ? int(host.ir_out.b[size_t(b)].off / Cc) : base;
      nco = full ? int(host.ir_out.dim / Cc) : base + 2 * host.ir_out.b[size_t(b)].l + 1;
    }
    if (blocks.empty()) nco = full ? int(host.ir_out.dim / Cc) : 1;
    const bool md = gname == "_md";
    const bool slice = gname == "_short";
    const bool single = slice && h16_jit;
    const bool reuse = gname == "_reuse" || single;
    const bool cache = reuse || slice;
    const bool keep_row = cache && !bspl_jit;  // (B-spline rows are read again: neighbouring intervals share them)
    const bool tile = gname == "_tile";
    const bool trim = gname == "_trim";
    const bool tiny = gname == "_tiny" || tile;
    const bool four = gname == "_four";
    const int cpt = (tiny || reuse) ? 1 : paired ? 2 : fwd_cpt();
    if (!full || paired || tiny || reuse || factor) o << "#undef NCO\n#undef FCPT\n";  // the unsplit kernel, if present, came first
    o << "#define NCO " << nco << "\n#define FCPT " << cpt << "\n";
    o << R"SRC(
)SRC";
    // launch bounds: the same occupancy as before, but ptxas may then use the registers that occupancy leaves
    // free (it kept them unused and interleaved the edge's loads with the arithmetic)
    // Keep three blocks resident for the ordered mixed forward on SM100.
    // The spill check guards other shapes.
    // Like the staged forward, reuse w*h for every output component of a path.
    // Leave deterministic and explicitly tuned calls on the original contraction order.
    // The calibration module can also test this factorisation with
    // scalar FMAs and with a four-way reduction. Each lane forms w*h
    // once for all outputs that use the same input component.
    const auto cg = cg_plan(NY, sel);
    const auto lean = lean_plan(NY, wm, sel, false);
    const bool packed = !wm && pack_jit;
    const bool scale_input = !lean && cg.high.empty() && (factor || (paired && !four && !wm && NY == 16 && ordered_pair() && pair_channels() &&
                             mixed_full_rows() && host.ins.size() == 10 && !std::getenv("TM_CONV_SPLIT")));
    // Leave room for the saved coefficient row and per-lane edge records.
    const int min_blocks = cache ? 3 : fwd_min_blocks();
    const int lb = (md || tile) ? 4 : paired ? (h16_jit && ordered_pair() && !scale_input ? 3 : 0)
                                               : (fwd_unbounded(wm) ? 0 : min_blocks);
    o << "extern \"C\" __global__ void ";
    if (lb > 0) o << "__launch_bounds__(128, " << lb << ") ";
    o << "conv_fwd_jit" << (wm ? "_wm" : "") << gname << R"SRC((long long N, long long NH, int C, DSpline sp,
    WSrc wm, RowRange rows, const int* __restrict__ snd, const int* __restrict__ species,
    const int* __restrict__ species_r, const double* __restrict__ r,
    const fp* __restrict__ Y, const fp* __restrict__ H, fp* __restrict__ O, const int* __restrict__ lq,
    const fp2* __restrict__ lt, int J, long long n_beg, const int* __restrict__ lp) {
)SRC";
    if (four) o << "  C = 128; J = 4; n_beg = 0;\n";
    else if (paired) o << "  C = 128; J = 1;\n";
    else if (trim || slice) o << "  C = 128;\n";
    o << R"SRC(  // J warps share a (node, slab) on small graphs. For J = 1 no reduction is required.
)SRC";
    if (!reuse && !tile && !md) gen_fwd_warp(o, wm, full, gname == "_grid" || gname == "_slab");
    if (paired && !four) o << R"SRC(  // Visit the same 64 channels across a tile before switching slabs.
  // Keep the partial tile in row order.
  constexpr int T = 2048;
  const long long base = wid & ~(2LL * T - 1);
  const int slot = int(wid - base);
  if (base + 2 * T <= 2 * N) wid = base + 2 * (slot % T) + slot / T;
)SRC";
    if (md) {
      // A partial slab can contain spare warps, never partial warps.
      o << R"SRC(  C = 128;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n = int((blockIdx.z * gridDim.x + blockIdx.x) * 4) + warp;
  if (n >= N) return;
  const int u = blockIdx.y * 32 + lane;
)SRC";
    } else if (single) {
      // Four receivers per block. Each warp reads its entire row.
      o << R"SRC(  const long long n = (long long)blockIdx.x * 4 + threadIdx.x / 32;
  if (n >= N) return;
  const int lane = threadIdx.x & 31;
  const int u = blockIdx.y * 32 + lane;
)SRC";
    } else if (reuse) {
      // Eight receivers per block. The launch is always a complete 128-channel
      // view with J=1. A partial tile may have just one live half of a warp.
      o << R"SRC(  C = 128;
  const long long n = ((long long)blockIdx.z * gridDim.x + blockIdx.x) * 8 + threadIdx.x / 16;
  if (n >= N) return;
  const int lane = threadIdx.x & 15;
  const int u = blockIdx.y * 16 + lane;
)SRC";
    } else if (tile) {
      // One complete block per receiver. No lane can exit before a barrier.
      o << R"SRC(  C = 128;
  const long long n = blockIdx.x;
  const int u = threadIdx.x;
)SRC";
    } else o << R"SRC(  const int lane = threadIdx.x & 31;
  const int jj = (int)(wid % J);
  const int slabs = (C + 32 * FCPT - 1) / (32 * FCPT);
  const long long n = n_beg + (wid / J) / slabs;  // (rows n_beg .. N: TM_HALO_OVERLAP runs a range)
  if (J == 1 && n >= N) return;
  const int u = (int)((wid / J) % slabs) * 32 * FCPT + lane;
  if (J == 1 && u >= C) return;
  const bool valid = n < N && u < C;
)SRC";
    o << R"SRC(  fp acc[FCPT][NCO];
#pragma unroll
  for (int cc = 0; cc < FCPT; ++cc)
#pragma unroll
    for (int k = 0; k < NCO; ++k) acc[cc][k] = 0;
)SRC";
    if (lean) gen_lean_sums(o, lean);
    // Each warp or half warp visits its own ordered edge list.
    // Cache only the coefficients. Even neighbours in one interval use
    // different local coordinates, so always recompute the polynomial.
    if (keep_row)
      o << "  const " << (packed ? "float2* previous = nullptr; float2" : "fp* previous = nullptr; float4") << " coeff[" << sel.size()
        << "];\n";
    const bool ordered = md || tile || cache || trim || (paired && ordered_pair());
    // SM86 half-warps and ordered SM100 mixed kernels read the
    // receiver's float4 table. Other mixed kernels keep compact midpoint rows.
    const bool hm = !wm && h16_jit && !reuse && (trim || !(ordered && mixed_full_rows()));
    // A sparse angular contraction has very little independent work to
    // hide the scalar edge lookups. Have a warp gather one tile in parallel,
    // then visit live lanes from low to high, preserving the edge order.
    const bool gather = std::is_same_v<fp, float> && full && !wm && gname.empty() &&
                        cpt <= 2 && nco == 2 && low_angular_pair(NY);
    if (md) {
      // Stage one contiguous tile of ordered metadata using warp loads.
      // Preserve every active edge in order, even on unsorted long rows
      // with interior holes. Only immutable coefficients may be reused.
      o << R"SRC(  constexpr unsigned mask = 0xffffffffu;
  const int end = int(rows.end[n]);
  for (int first = int(rows.begin[n]); first < end;) {
    const int count = min(32, end - first);
    int interval = -1, edge = 0, sender = 0;
    float local_t = 0;
    if (lane < count) {
      interval = lq[first + lane];
      edge = lp[first + lane];
      sender = snd[first + lane];
      local_t = lt[first + lane].x;
    }
    first += count;
    unsigned active = __ballot_sync(mask, interval >= 0);
    while (active) {
      const int src = __ffs(active) - 1;
      active &= active - 1;
      const int q = __shfl_sync(mask, interval, src);
      const int s = __shfl_sync(mask, sender, src);
      const long long e = __shfl_sync(mask, edge, src);
      const fp t = __shfl_sync(mask, local_t, src);
)SRC";
      o << (packed ? "      const PackEdge at(sp.mxt, q, t);\n" : "      const fp* row = sp.table + (long long)q * 4 * sp.n_out;\n");
    } else if (cache) {
      // Keep identical spline intervals together even when several warps
      // share a row. A padded warp must still reach the reduction barrier.
      if (slice && !single)
        o << R"SRC(  constexpr unsigned mask = 0xffffffffu;
  constexpr int width = 32;
  const int first = valid ? int(rows.begin[n]) : 0;
  const int count = valid ? int(rows.end[n]) - first : 0;
  const int begin = first + count * jj / J;
  const int end = first + count * (jj + 1) / J;
)SRC";
      else {
        if (single) o << "  constexpr unsigned mask = 0xffffffffu; constexpr int width = 32;\n";
        else o << "  const unsigned mask = 0xffffu << (threadIdx.x & 16); constexpr int width = 16;\n";
        o << "  const int begin = int(rows.begin[n]), end = int(rows.end[n]);\n";
      }
      o << R"SRC(  int sender = 0, edge = 0, interval = 0;
  fp local_t = 0;
  for (int p = begin; p < end; ++p) {
    const int slot = (p - begin) & (width - 1);
    if (slot == 0 && lane < end - p) {
      sender = snd[p + lane];
      edge = lp[p + lane];
      interval = lq[p + lane];
      local_t = lt[p + lane].x;
    }
    const int q = __shfl_sync(mask, interval, slot, width);
    if (q < 0) continue;
    const int s = __shfl_sync(mask, sender, slot, width);
    const long long e = __shfl_sync(mask, edge, slot, width);
    const fp t = __shfl_sync(mask, local_t, slot, width);
)SRC";
      o << (packed ? "    const PackEdge at(sp.mxt, q, t);\n" : "    const fp* row = sp.table + (long long)q * 4 * sp.n_out;\n");
    } else if (gather) {
      o << R"SRC(  const long long e_end = valid ? rows.end[n] : 0;
  const long long e_beg = valid ? rows.begin[n] + jj : 0;
)SRC";
      gen_edge_tile(o, false);
      o << (packed ? "      const PackEdge at(sp.mxt, q, t);\n"
            : hm ? "      const fp* row = sp.mxt + q * MXS;\n"
               : "      const fp* row = sp.table + q * 4 * sp.n_out;\n");
    } else if (tile) {
      // loc_run supplies the aligned sender and spline rows and the index
      // into the original harmonic array. Load each record once for all
      // four warps. Even an inactive interval occupies its slot in Y.
      o << R"SRC(  struct __align__(16) Location { int q, sender; float t; int pad; };
  __shared__ Location loc[32];
  __shared__ float4 harmonics[32 * 4];
  const int first = int(rows.begin[n]), end = int(rows.end[n]);
  for (long long p = first; p < end; p += 32) {
    const int count = min(32, int(end - p));
    if (p != first) __syncthreads();
    if (u < count) loc[u] = {lq[p+u], snd[p+u], lt[p+u].x, 0};
    if (u < 4 * count)
      harmonics[u] = reinterpret_cast<const float4*>(Y)[4LL * lp[p + (u >> 2)] + (u & 3)];
    __syncthreads();
    for (int i = 0; i < count; ++i) {
      const Location item = loc[i];
      if (item.q < 0) continue;
      const int s = item.sender;
      const fp t = item.t;
)SRC";
      o << (packed ? "      const PackEdge at(sp.mxt, item.q, t);\n"
                   : "      const fp* row = sp.table + (long long)item.q * 4 * sp.n_out;\n");
    } else if (ordered) {
      // loc_run emits ordered records only for views whose absolute edge ids fit
      // in int. Four-way splits use one whole block per slab. Keep the
      // strided lookahead wide even at the upper limit of ordered records.
      o << "  using Edge = " << (four || trim ? "long long" : "int") << ";\n";
      if (trim) {
        // Spare warps in a split block still participate in the final
        // reduction barrier. Only complete, short rows are sorted.
        o << R"SRC(  const Edge e_end = valid ? rows.end[n] : 0;
  const Edge first = valid ? rows.begin[n] : 0;
  const Edge e_beg = first + jj;
)SRC";
        o << "  const bool sorted = e_end - first <= " << kOrderMax << ";\n";
      } else o << R"SRC(  const Edge e_end = Edge(rows.end[n]);
  const Edge e_beg = Edge(rows.begin[n]) + jj;
)SRC";
      o << R"SRC(  int s_nx = 0, x_nx = 0, q_nx = 0;
  fp2 v_nx = {0, 0};
  if (e_beg < e_end) {
    s_nx = snd[e_beg]; x_nx = lp[e_beg]; q_nx = lq[e_beg]; v_nx = lt[e_beg];
  }
  for (Edge p = e_beg; p < e_end; p += J) {
    const int s = s_nx, q_c = q_nx;
    const long long e = x_nx;
    const fp2 v_c = v_nx;
    if (p + J < e_end) {
      s_nx = snd[p + J]; x_nx = lp[p + J]; q_nx = lq[p + J]; v_nx = lt[p + J];
    }
)SRC";
      if (trim) o << "    if (q_c < 0 && sorted) break;\n";
      o << "    if (q_c < 0) continue;\n    const fp t = v_c.x;\n";
      o << (packed ? "    const PackEdge at(sp.mxt, q_c, t);\n"
            : hm ? "    const fp* row = sp.mxt + (long long)q_c * MXS;\n"
               : "    const fp* row = sp.table + (long long)q_c * 4 * sp.n_out;\n");
    } else o << R"SRC(  const long long e_end = valid ? rows.end[n] : 0;
  // the next edge's sender and spline location are loaded while this edge computes. p: the position in the
  // receiver's list; with lp (TM_CONV_ORDER) senders and locations are the positions' records and lp[p] the edge
  const long long e_beg = valid ? rows.begin[n] + jj : 0;
  long long s_nx = 0, x_nx = e_beg;
  int q_nx = 0;
  fp2 v_nx = {0, 0};
  if (e_beg < e_end) {
    s_nx = snd[e_beg];
    if (lq) { q_nx = lq[e_beg]; v_nx = lt[e_beg]; }
    if (lp) x_nx = lp[e_beg];
  }
  for (long long p = e_beg; p < e_end; p += J) {
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    const long long e = x_nx;
    const long long s = s_nx;
    const int q_c = q_nx;
    const fp2 v_c = v_nx;
    if (p + J < e_end) {
      s_nx = snd[p + J];
      if (lq) { q_nx = lq[p + J]; v_nx = lt[p + J]; }
      x_nx = lp ? (long long)lp[p + J] : p + J;
    }
)SRC";
    if (hm) {  // Mixed precision uses the midpoint polynomial on compact rows.
      if (!ordered && !gather) o << R"SRC(    if (lq) {
      if (q_c < 0) continue;
      row = sp.mxt + (long long)q_c * MXS;
      t = v_c.x;
      ih = v_c.y;
    } else {
      long long q_ = 0;
      if (!sp.locate_q(species[s], species_r[n], r[e], q_, t, ih)) continue;
      row = sp.mxt + q_ * MXS;
    }
)SRC";
      o << "    const fp sm_ = t - 0.5f, hu_ = row[3 * MXN], su2_ = sm_ * sm_ * hu_, su3_ = su2_ * sm_;\n";
    } else if (packed && !ordered && !gather) {
      o << R"SRC(    long long q_ = q_c;
    if (lq) {
      if (q_c < 0) continue;
      t = v_c.x;
    } else if (!sp.locate_q(species[s], species_r[n], r[e], q_, t, ih)) continue;
    const PackEdge at(sp.mxt, q_, t);
)SRC";
    } else if (!wm && !ordered && !gather)
      o << "    if (lq) {\n      if (q_c < 0) continue;\n      row = sp.table + (long long)q_c * 4 * sp.n_out;\n"
           "      t = v_c.x;\n      ih = v_c.y;\n    } else if (!sp.locate(species[s], species_r[n], r[e], row, t, ih)) continue;\n";
    if (ordered && (!reuse || factor) && NY == 16) {
      if (tile) o << "    const float4* Ys = harmonics + 4 * i;\n";
      else o << "    const float4* Ys = reinterpret_cast<const float4*>(Y + e * NY);\n";
      for (int k = 0; k < NY; ++k)
        o << "    const fp y" << k << " = Ys[" << k / 4 << "]." << "xyzw"[k % 4] << ";\n";
    } else if (!gather) {
      o << "    const fp* Ye = Y + e * NY;\n";
      for (int k = 0; k < NY; ++k) o << "    const fp y" << k << " = Ye[" << k << "];\n";
    }
    if (keep_row) {
      const std::string row = packed ? "at.row" : "row";
      o << "    if (" << row << " != previous) {\n      previous = " << row << ";\n";
      for (int ii : sel)
        if (packed) o << "      coeff[" << ii << "] = at.row[" << packed_col(ii, 0) << "];\n";
        else o << "      coeff[" << ii << "] = reinterpret_cast<const float4*>(row)[" << host.ins[size_t(ii)].w_off
               << "LL + u];\n";
      o << "    }\n";
    }
    // every load of the edge first: the weights of each path, then each (input block, component) once
    if (!wm && !hm && bspl_jit) o << "    fp bw_[6];\n    sp.bspline_value(t, bw_);\n";
    std::set<std::pair<int, int>> hs;
    for (int ii : sel) {
      const auto& I = host.ins[size_t(ii)];
      for (size_t q = 0; q < I.cg.size(); ++q) hs.insert({int(I.in_block), I.m1[q]});
      for (int cc = 0; cc < cpt; ++cc) {
        o << "    const fp pw" << ii << "_" << cc << " = ";
        if (wm)
          o << "wm.Wm[e * wm.wstride + " << I.w_off << "LL + u + " << 32 * cc << "];\n";
        else if (hm)
          o << "mx_w(row, " << I.w_off << "LL + u + " << 32 * cc << ", sm_, su2_, su3_);\n";
        else if (packed && keep_row)
          o << "at.weight(coeff[" << ii << "]);\n";
        else if (packed)
          o << "at.weight(at.row[" << packed_col(ii, cc) << "]);\n";
        else if (keep_row) {
          const std::string v = "coeff[" + std::to_string(ii) + "]";
          o << v << ".x + t * (" << v << ".y + t * (" << v << ".z + t * " << v << ".w));\n";
        } else if (bspl_jit)
          o << "sp.bspline_at(row, bw_, " << I.w_off << "LL + u + " << 32 * cc << ");\n";
        else
          o << "sp.val(row, t, " << I.w_off << "LL + u + " << 32 * cc << ");\n";
      }
    }
    for (const auto& [b, m] : hs) {
      const int in_off = int(host.ir_in.b[size_t(b)].off), d1 = 2 * host.ir_in.b[size_t(b)].l + 1;
      for (int cc = 0; cc < cpt; ++cc)
        o << "    const fp hv" << b << "_" << m << "_" << cc << " = H[NH * " << in_off << "LL + s * " << d1 << "LL * C + u + "
          << m << "LL * C + " << 32 * cc << "];\n";
    }
    // Pull a common CG magnitude out of the edge sum. Choose the most frequent one
    // in fp32 so its terms become +/-Y. All paths writing a component must use the
    // same divisor. The scale is restored once, after reducing over neighbours.
    std::vector<double> post;
    if (scale_input) {
      post.assign(nco, 1.);
      std::vector<std::map<float, int>> counts(nco);
      std::vector<int> best(nco, 0);
      for (int ii : sel) {
        const auto& I = host.ins[size_t(ii)];
        const int base = lbase.at(I.out_block);
        for (size_t q = 0; q < I.cg.size(); ++q) {
          const int k = base + I.M[q];
          const double mag = std::abs(I.cg[q]);
          if (mag == 0) continue;
          if (!(mag >= 1e-3 && mag <= 1e3)) {  // Keep the entire component unscaled for extreme custom couplings.
            post[k] = 1.;
            best[k] = std::numeric_limits<int>::max();
            continue;
          }
          const int count = ++counts[k][float(mag)];
          if (count > best[k]) {
            best[k] = count;
            post[k] = mag;
          }
        }
      }
    }
    if (lean) {
      for (size_t i = 0; i < lean.pair.size(); ++i) {
        o << "    const fp e" << i << " = ";
        if (lean.pair[i].first != 1) o << "(fp)" << lean.pair[i].first << " * ";
        o << "y" << lean.pair[i].second << ";\n";
      }
      for (int k = 0; k < 10; ++k)
        for (int cc = 0; cc < cpt; ++cc) o << "    const fp lw" << k << "_" << cc << " = pw" << lean.paths[k] << "_" << cc << ";\n";
      gen_lean(o, lean, -1, cpt, "    ", "", paired && !four && pair_channels());
    }
    for (int ii : sel) {
      if (lean) break;
      const auto& I = host.ins[size_t(ii)];
      const int cbase = lbase.at(I.out_block);
      if (cg.uses(ii)) {
        auto coupling = [&](int m, int h) {
          if (h < 0) return "y" + std::to_string(cg.high.at(ii).l * cg.high.at(ii).l + m);
          std::ostringstream c;
          c.precision(17);
          for (size_t q = 0; q < I.cg.size(); ++q)
            if (I.M[q] == m && I.m1[q] == h)
              c << (c.tellp() > 0 ? " + " : "") << "fp(" << I.cg[q] << ") * y" << I.sh_off + I.m2[q];
          return c.str().empty() ? std::string() : "(" + c.str() + ")";
        };
        for (int cc = 0; cc < cpt; ++cc)
          gen_projection(o, cg, ii, cc, cbase, "pw" + std::to_string(ii) + "_" + std::to_string(cc), "", coupling);
        continue;
      }
      std::set<int> m1s;
      for (size_t q = 0; q < I.cg.size(); ++q) m1s.insert(I.m1[q]);
      o << "    {\n";
      for (int cc = 0; cc < cpt; ++cc) {
        o << "      const fp w_" << cc << " = pw" << ii << "_" << cc << ";\n";
        for (int m : m1s) o << "      const fp h" << m << "_" << cc << " = hv" << I.in_block << "_" << m << "_" << cc << ";\n";
      }
      // Both channels keep their contraction order. The compact path
      // pairs only the final update.
      const bool inner = paired && !hm && (!four || factor) && pair_channels();
      gen_contract(o, I, false, cbase, cpt, inner || (paired && hm), inner, scale_input, scale_input ? post.data() : nullptr);
      o << "    }\n";
    }
    o << "  }\n";
    if (md || gather || tile) o << "  }\n";
    if (lean) gen_lean_out(o, lean, cpt, [&](int b) { return lbase.at(b); }, packed);
    else if (packed) gen_pack_out(o, sel, cpt, [&](int b) { return lbase.at(b); });
    if (!md && !reuse && !tile) o << R"SRC(  if (J > 1) {
    extern __shared__ __align__(16) unsigned char tm_fwd_red[];
    fp* red = (fp*)tm_fwd_red;
    const int w = threadIdx.x >> 5;
    if (jj != 0)
#pragma unroll
      for (int cc = 0; cc < FCPT; ++cc)
#pragma unroll
        for (int k = 0; k < NCO; ++k) red[((w * FCPT + cc) * NCO + k) * 32 + lane] = acc[cc][k];
    __syncthreads();
    if (jj != 0) return;
    for (int q = 1; q < J; ++q)
#pragma unroll
      for (int cc = 0; cc < FCPT; ++cc)
#pragma unroll
        for (int k = 0; k < NCO; ++k) acc[cc][k] += red[(((w + q) * FCPT + cc) * NCO + k) * 32 + lane];
  }
  if (!valid) return;
)SRC";
    for (size_t k = 0; k < post.size(); ++k)
      if (float(post[k]) != 1.f)
        for (int cc = 0; cc < cpt; ++cc)
          o << "  acc[" << cc << "][" << k << "] *= (fp)" << post[k] << ";\n";
    for (const auto& [b, base] : blocks) {
      const auto& B = host.ir_out.b[size_t(b)];
      const int d = 2 * B.l + 1;
      for (int m = 0; m < d; ++m)
        for (int cc = 0; cc < cpt; ++cc)
          o << "  O[N * " << B.off << "LL + (n * " << d << "LL + " << m << ") * C + u + " << 32 * cc << "] = acc[" << cc
            << "][" << lbase.at(b) + m << "];\n";
    }
    o << "}\n";
    return o.str();
  }
  std::string gen_send_kernel(int NY, bool wm, std::vector<int> sel = {}, const std::string& gname = "") const {
    const bool full = sel.empty();
    if (full) sel = all_paths();
    std::ostringstream o;
    o.precision(17);
    const int64_t Cc = host.C;
    const int nci = int(host.ir_in.dim / Cc);
    const int cpt = send_cpt();  // channels per thread: u and u + 32 of a 64-channel slab (E22)
    const auto cg = cg_plan(NY, sel);
    std::vector<char> in_used(host.ir_in.b.size(), 0);  // input blocks this group adds into
    for (int ii : sel) in_used[size_t(host.ins[size_t(ii)].in_block)] = 1;
    if (!full) o << "#undef NCI\n#undef SCPT\n";
    o << "#define NCI " << nci << "\n#define SCPT " << cpt << "\n";
    o << R"SRC(
)SRC";
    o << "extern \"C\" __global__ void conv_send_jit" << (wm ? "_wm" : "") << gname << R"SRC((long long N, long long NH, long long n0,
    long long NS, const int* __restrict__ snodes, int C, DSpline sp, WSrc wm, const long long* __restrict__ send_ptr,
    const int* __restrict__ send_edges, const int* __restrict__ rcv, const long long* __restrict__ vrow,
    const int* __restrict__ species,
    const double* __restrict__ r, const fp* __restrict__ Y, const fp* __restrict__ GO, fp* __restrict__ GH,
    const int* __restrict__ skip, const int* __restrict__ lq, const fp2* __restrict__ lt, long long sbase) {
  if (skip && *skip) return;  // the fused receiver pass formed dE/dH
  const long long wid = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int slabs = (C + 32 * SCPT - 1) / (32 * SCPT);
  const long long b_ = wid / slabs;
  if (b_ >= NS) return;
  const long long s = snodes ? (long long)snodes[b_] : b_;
  const int u = (int)(wid % slabs) * 32 * SCPT + lane;
  if (u >= C) return;
  fp acc[SCPT][NCI];
#pragma unroll
  for (int cc = 0; cc < SCPT; ++cc)
#pragma unroll
    for (int k = 0; k < NCI; ++k) acc[cc][k] = 0;
  for (long long q0 = send_ptr[b_]; q0 < send_ptr[b_ + 1]; ++q0) {
    const long long e = sbase + send_edges[q0];
    const long long n = rcv ? (long long)rcv[e] : n0 + csr_row(vrow, N, e);
    const fp* row = nullptr;
    fp t = 0, ih = 0;
)SRC";
    if (!wm) o << gen_locate("species[n]");
    o << "    const fp* Ye = Y + e * NY;\n";
    for (int k = 0; k < NY; ++k) o << "    const fp y" << k << " = Ye[" << k << "];\n";
    for (int ii : sel) {
      const auto& I = host.ins[size_t(ii)];
      const int out_off = int(host.ir_out.b[I.out_block].off), d2 = 2 * host.ir_out.b[I.out_block].l + 1;
      const int ibase = int(host.ir_in.b[I.in_block].off / Cc);
      std::set<int> Ms;
      for (size_t q = 0; q < I.cg.size(); ++q) Ms.insert(I.M[q]);
      o << "    {\n      const fp* gb = GO + N * " << out_off << "LL + (n - n0) * " << d2 << "LL * C + u;\n";
      for (int cc = 0; cc < cpt; ++cc) {
        if (wm)
          o << "      const fp w_" << cc << " = wm.Wm[e * wm.wstride + " << I.w_off << "LL + u + " << 32 * cc << "];\n";
        else
          o << "      const fp w_" << cc << " = sp.val(row, t, " << I.w_off << "LL + u + " << 32 * cc << ");\n";
        for (int m : Ms) o << "      const fp g" << m << "_" << cc << " = gb[" << m << "LL * C + " << 32 * cc << "];\n";
      }
      if (cg.high.count(ii)) {
        for (int cc = 0; cc < cpt; ++cc)
          gen_pullback(o, cg.high.at(ii), ibase, false, true, "_" + std::to_string(cc), "[" + std::to_string(cc) + "]");
      } else {
        gen_contract(o, I, true, ibase, cpt);
      }
      o << "    }\n";
    }
    o << "  }\n";
    for (size_t b = 0; b < host.ir_in.b.size(); ++b) {
      const auto& B = host.ir_in.b[b];
      if (!full && !in_used[b]) continue;
      const int d = 2 * B.l + 1;
      for (int m = 0; m < d; ++m)
        for (int cc = 0; cc < cpt; ++cc)
          o << "  GH[NH * " << B.off << "LL + (s * " << d << "LL + " << m << ") * C + u + " << 32 * cc << "] += acc[" << cc
            << "][" << B.off / Cc + m << "];\n";
    }
    o << "}\n";
    return o.str();
  }
  // ---- scalar-input convolutions (#767): every path reads an l = 0 input block (a first layer on the species
  // embedding), so a path's coupling is k_M = sum_q cg_q Y[m2_q] per output component, with no input index. One
  // warp covers 32 l0_cpt() channels of a node, the edge's records, harmonics and couplings shared by them: the
  // forward is acc[M] += (w h) k_M per channel; the receiver forms gk[m2] = sum_q cg_q dE/dout[M_q] once per receiver
  // and per edge dE/dY[m2] = sum_c (w h)_c gk_c[m2], dE/dr = sum_c h_c sum_paths w'_c (Y . gk_c), its channel sums
  // reduced within the warp (no barriers; each edge's sums are one warp's, so the results do not depend on J).
  // TM_CONV_L0=0: the general kernels (A/B). The receiver is used where H needs no gradient (the embedding).
  static bool l0_env() {
    static const bool on = [] { const char* v = std::getenv("TM_CONV_L0"); return !(v && *v && std::string(v) == "0"); }();
    return on;
  }
  bool l0_able(int NY) const {
    if (!l0_env() || host.C % 32 != 0 || host.ins.empty() || NY > 32) return false;
    for (const auto& I : host.ins) {
      if (host.ir_in.b[size_t(I.in_block)].l != 0) return false;
      for (int32_t m : I.m1)
        if (m != 0) return false;
    }
    return true;
  }
  // channels per lane (TM_CONV_L0_CPT, default 2; 4 spills in fp32 at C = 128), fewer where C is not a multiple of 32
  // times that; a warp loops over the node's channel groups
  int l0_cpt() const {
    static const int env = int(env_int("TM_CONV_L0_CPT", 0));
    int k = env > 0 ? env : 2;
    while (k > 1 && host.C % (32 * k) != 0) --k;
    return k;
  }
  // the couplings k_M of path I: per output component M, its (cg, m2) terms (m1 is 0)
  template <class Ins>
  static std::map<int, std::vector<std::pair<double, int>>> l0_terms(const Ins& I, bool by_m2) {
    std::map<int, std::vector<std::pair<double, int>>> t;
    for (size_t q = 0; q < I.cg.size(); ++q) t[by_m2 ? I.m2[q] : I.M[q]].push_back({double(I.cg[q]), by_m2 ? I.M[q] : I.m2[q]});
    return t;
  }
  // the edge's registers (set X): ok, t, 1/h, the paths' spline coefficients per channel, the harmonics, and h per
  // input block and channel
  void l0_decl(std::ostringstream& o, const std::string& X, int NY, const char* ind) const {
    const int cpt = l0_cpt();
    o << ind << "bool ok" << X << " = false;\n" << ind << "fp t" << X << " = 0, ih" << X << " = 0;\n";
    for (size_t ii = 0; ii < host.ins.size(); ++ii)
      for (int cc = 0; cc < cpt; ++cc) {
        const std::string s = X + std::to_string(ii) + "_" + std::to_string(cc);
        o << ind << "fp pa" << s << " = 0, pb" << s << " = 0, pq" << s << " = 0, pd" << s << " = 0;\n";
      }
    for (int k = 0; k < NY; ++k) o << ind << "fp y" << X << k << " = 0;\n";
    for (int b : l0_in_blocks())
      for (int cc = 0; cc < cpt; ++cc) o << ind << "fp h" << X << b << "_" << cc << " = 0;\n";
  }
  std::set<int> l0_in_blocks() const {
    std::set<int> s;
    for (const auto& I : host.ins) s.insert(I.in_block);
    return s;
  }
  void l0_read_coeff(std::ostringstream& o, const std::string& X, const std::string& sv, const std::string& i2) const {
    const int cpt = l0_cpt();
    // B-spline rows: pa and pb are the value and the slope at t
    if (bspl_jit)
      o << i2 << "  fp bw_[6], bd_[6];\n" << i2 << "  sp.bspline_value(t" << X << ", bw_);\n" << i2 << "  sp.bspline_slope(t"
        << X << ", bd_);\n";
    for (size_t ii = 0; ii < host.ins.size(); ++ii)
      for (int cc = 0; cc < cpt; ++cc) {
        const std::string s = X + std::to_string(ii) + "_" + std::to_string(cc);
        if (bspl_jit) {
          o << i2 << "  sp.bspline_both(row, bw_, bd_, " << host.ins[ii].w_off << "LL + u + " << 32 * cc << ", pa" << s
            << ", pb" << s << ");\n";
          continue;
        }
        o << i2 << "  sp.coef(row, " << host.ins[ii].w_off << "LL + u + " << 32 * cc << ", pa" << s << ", pb" << s
          << ", pq" << s << ", pd" << s << ");\n";
      }
    for (int b : l0_in_blocks())
      for (int cc = 0; cc < cpt; ++cc)
        o << i2 << "  h" << X << b << "_" << cc << " = H[NH * " << host.ir_in.b[size_t(b)].off << "LL + " << sv
          << " * C + u + " << 32 * cc << "];\n";
  }
  // load edge set X of edge ev (record sv, qv, vv)
  void l0_load(std::ostringstream& o, const std::string& X, int NY, const std::string& sv, const std::string& qv,
               const std::string& vv, const std::string& ev, const char* ind) const {
    const bool f32 = std::is_same_v<fp, float>;
    const std::string i2 = std::string(ind) + "  ";
    o << ind << "{\n" << i2 << "const fp* row = nullptr;\n";
    o << i2 << "if (lq) {\n" << i2 << "  ok" << X << " = " << qv << " >= 0;\n" << i2 << "  row = sp.table + (long long)"
      << qv << " * 4 * sp.n_out;\n" << i2 << "  t" << X << " = " << vv << ".x;\n" << i2 << "  ih" << X << " = " << vv
      << ".y;\n" << i2 << "} else ok" << X << " = sp.locate(species[" << sv << "], species_r[n], r[" << ev << "], row, t"
      << X << ", ih" << X << ");\n";
    o << i2 << "if (ok" << X << ") {\n";
    o << i2 << "  const fp* Ye = Y + (" << ev << ") * NY;\n";
    const int vw = f32 ? 4 : 2;
    if (NY % vw == 0) {
      const char* vt = f32 ? "float4" : "double2";
      const char* comp[] = {"x", "y", "z", "w"};
      for (int v = 0; v < NY / vw; ++v) {
        o << i2 << "  { const " << vt << " yv = reinterpret_cast<const " << vt << "*>(Ye)[" << v << "];";
        for (int c = 0; c < vw; ++c) o << " y" << X << v * vw + c << " = yv." << comp[c] << ";";
        o << " }\n";
      }
    } else {
      for (int k = 0; k < NY; ++k) o << i2 << "  y" << X << k << " = Ye[" << k << "];\n";
    }
    l0_read_coeff(o, X, sv, i2);
    o << i2 << "}\n" << ind << "}\n";
  }
  bool l0_tile(int NY) const {
    return std::is_same_v<fp, float> && NY == 16 && host.C == 128 && l0_cpt() == 2 &&
           host.ins.size() == 4 && !std::getenv("TM_CONV_L0_CPT");
  }
  // the edge loop (warp jj of a node: edges e_beg, e_beg + J, ...); body: the computation on edge e (set c). (Loading
  // the next edge while this one computes, double-buffered, was slower: fp32 160-184 registers, fp64 spills.)
  void l0_loop(std::ostringstream& o, int NY, const std::string& body, const char* ind, bool recv) const {
    const std::string i2 = std::string(ind) + "  ";
    l0_decl(o, "c", NY, ind);
    if (l0_tile(NY)) {
      gen_edge_tile(o, true, recv);
      o << "      tc = t;\n      const fp* row = sp.table + q * 4 * sp.n_out;\n";
      l0_read_coeff(o, "c", "s", "    ");
      o << body << "    }\n  }\n";
      return;
    }
    o << ind << "for (long long e = e_beg; e < e_end; e += J) {\n";
    o << i2 << "const long long s0 = snd[e];\n" << i2 << "int q0 = 0;\n" << i2 << "fp2 v0 = {0, 0};\n" << i2
      << "if (lq) { q0 = lq[e]; v0 = lt[e]; }\n";
    l0_load(o, "c", NY, "s0", "q0", "v0", "e", i2.c_str());
    o << i2 << "if (okc) {\n" << body << i2 << "}\n" << ind << "}\n";
  }
  // blocks per SM in their launch bounds: the forward's as the general forward's (fwd_min_blocks; TM_CONV_L0_LB),
  // the receiver's 5 in fp32 (at most 102 registers; A100, MACE-MP-0 32 768 Si atoms: 24% faster than none; 6 spills)
  // and none in fp64 (TM_CONV_L0_RLB); none for either once they spilled (l0_bounds_off)
  int l0_bounds(bool recv) const {
    static const int f = int(env_int("TM_CONV_L0_LB", fwd_min_blocks()));
    static const int r = int(env_int("TM_CONV_L0_RLB", std::is_same_v<fp, float> ? 5 : 0));
    // (the six rows of a B-spline table spill under five blocks)
    return l0_bounds_off ? 0 : recv ? (bspl_jit ? std::min(r, 4) : r) : f;
  }
  std::string gen_fwd_l0(int NY) const {
    std::ostringstream o;
    o.precision(17);
    const int64_t Cc = host.C;
    const int cpt = l0_cpt(), nco = int(host.ir_out.dim / Cc);
    const int lb = l0_bounds(false);
    o << "#define L0CPT " << cpt << "\n#define L0NCO " << nco << "\n";
    o << "extern \"C\" __global__ void ";
    if (lb > 0) o << "__launch_bounds__(128, " << lb << ") ";
    o << R"SRC(conv_fwd_l0_jit(long long N, long long NH, int C, DSpline sp,
    WSrc wm, RowRange rows, const int* __restrict__ snd, const int* __restrict__ species,
    const int* __restrict__ species_r, const double* __restrict__ r,
    const fp* __restrict__ Y, const fp* __restrict__ H, fp* __restrict__ O, const int* __restrict__ lq,
    const fp2* __restrict__ lt, int J, long long n_beg) {
  // J warps share a (node, channel group) on small graphs, each over every J-th edge, then add their sums in warp
  // order through shared memory (J divides the 4 warps of a block)
  const long long wid = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int jj = (int)(wid % J);
  const int groups = C / (32 * L0CPT);
  const long long n = n_beg + (wid / J) / groups;
  if (J == 1 && n >= N) return;
  const int u = (int)((wid / J) % groups) * 32 * L0CPT + lane;
  const bool valid = n < N;
  fp acc[L0CPT][L0NCO];
#pragma unroll
  for (int cc = 0; cc < L0CPT; ++cc)
#pragma unroll
    for (int k = 0; k < L0NCO; ++k) acc[cc][k] = 0;
  const long long e_end = valid ? rows.end[n] : 0;
  const long long e_beg = valid ? rows.begin[n] + jj : 0;
)SRC";
    std::ostringstream b;
    b.precision(17);
    for (size_t ii = 0; ii < host.ins.size(); ++ii) {
      const auto& I = host.ins[ii];
      for (const auto& [M, ts] : l0_terms(I, false)) {
        b << "      const fp k" << ii << "_" << M << " = ";
        for (size_t i = 0; i < ts.size(); ++i)
          b << (i ? " + " : "") << "(fp)" << ts[i].first << " * yc" << I.sh_off + ts[i].second;
        b << ";\n";
      }
    }
    for (int cc = 0; cc < cpt; ++cc)
      for (size_t ii = 0; ii < host.ins.size(); ++ii) {
        const auto& I = host.ins[ii];
        const int base = int(host.ir_out.b[size_t(I.out_block)].off / Cc);
        const std::string s = std::to_string(ii) + "_" + std::to_string(cc);
        if (bspl_jit) b << "      {\n        const fp a = pac" << s << " * hc" << I.in_block << "_" << cc << ";\n";
        else b << "      {\n        const fp a = (pac" << s << " + tc * (pbc" << s << " + tc * (pqc" << s << " + tc * pdc" << s
          << "))) * hc" << I.in_block << "_" << cc << ";\n";
        for (const auto& kv : l0_terms(I, false))
          b << "        acc[" << cc << "][" << base + kv.first << "] += a * k" << ii << "_" << kv.first << ";\n";
        b << "      }\n";
      }
    l0_loop(o, NY, b.str(), "  ", false);
    o << R"SRC(  if (J > 1) {
    extern __shared__ __align__(16) unsigned char tm_fwd_red[];
    fp* red = (fp*)tm_fwd_red;
    const int w = threadIdx.x >> 5;
    if (jj != 0)
#pragma unroll
      for (int cc = 0; cc < L0CPT; ++cc)
#pragma unroll
        for (int k = 0; k < L0NCO; ++k) red[((w * L0CPT + cc) * L0NCO + k) * 32 + lane] = acc[cc][k];
    __syncthreads();
    if (jj != 0) return;
    for (int q = 1; q < J; ++q)
#pragma unroll
      for (int cc = 0; cc < L0CPT; ++cc)
#pragma unroll
        for (int k = 0; k < L0NCO; ++k) acc[cc][k] += red[(((w + q) * L0CPT + cc) * L0NCO + k) * 32 + lane];
  }
  if (!valid) return;
)SRC";
    for (const auto& B : host.ir_out.b) {
      const int d = 2 * B.l + 1;
      for (int m = 0; m < d; ++m)
        for (int cc = 0; cc < cpt; ++cc)
          o << "  O[N * " << B.off << "LL + (n * " << d << "LL + " << m << ") * C + u + " << 32 * cc << "] = acc[" << cc
            << "][" << B.off / Cc + m << "];\n";
    }
    o << "}\n";
    return o.str();
  }
  std::string gen_recv_l0(int NY) const {
    std::ostringstream o;
    o.precision(17);
    const int nyp = NY <= 16 ? 16 : 32;
    const int cpt = l0_cpt();
    // The tiled loop keeps the edge records live across each channel
    // group. Leave room for them under the existing spill guard.
    const int rlb = l0_tile(NY) && !std::getenv("TM_CONV_L0_RLB") ? std::min(3, l0_bounds(true)) : l0_bounds(true);
    o << "#undef L0CPT\n#define L0CPT " << cpt << "\n";
    o << "extern \"C\" __global__ void __launch_bounds__(128" << (rlb > 0 ? ", " + std::to_string(rlb) : "") << ") ";
    o << R"SRC(conv_recv_l0_jit(long long N, long long NH, int C, int J,
    DSpline sp, WSrc wm, RowRange rows, const int* __restrict__ snd,
    const int* __restrict__ species, const int* __restrict__ species_r, const double* __restrict__ r,
    const fp* __restrict__ Y, const fp* __restrict__ H, const fp* __restrict__ GO, fp* __restrict__ gY,
    fp* __restrict__ gr, const int* __restrict__ lq, const fp2* __restrict__ lt) {
  // warp (n, jj): receiver n's edges jj, jj + J, ...; every channel group of the node in turn
  const long long wid = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const long long n = wid / J;
  if (n >= N) return;
  const long long e_beg = rows.begin[n] + (int)(wid % J), e_end = rows.end[n];
  if (e_beg >= e_end) return;
#pragma unroll 1
  for (int u0 = 0; u0 < C; u0 += 32 * L0CPT) {
    const int u = u0 + lane;
)SRC";
    // gk[m2] of each path and channel: sum_q cg_q dE/dout[M_q], fixed over the receiver's edges
    std::set<std::pair<int, int>> gos;
    for (const auto& I : host.ins)
      for (size_t q = 0; q < I.cg.size(); ++q) gos.insert({I.out_block, I.M[q]});
    for (const auto& [b, m] : gos) {
      const auto& B = host.ir_out.b[size_t(b)];
      for (int cc = 0; cc < cpt; ++cc)
        o << "    const fp go" << b << "_" << m << "_" << cc << " = GO[N * " << B.off << "LL + (n * " << 2 * B.l + 1
          << "LL + " << m << ") * C + u + " << 32 * cc << "];\n";
    }
    for (size_t ii = 0; ii < host.ins.size(); ++ii) {
      const auto& I = host.ins[ii];
      for (const auto& [m2, ts] : l0_terms(I, true))
        for (int cc = 0; cc < cpt; ++cc) {
          o << "    const fp gk" << ii << "_" << m2 << "_" << cc << " = ";
          for (size_t i = 0; i < ts.size(); ++i)
            o << (i ? " + " : "") << "(fp)" << ts[i].first << " * go" << I.out_block << "_" << ts[i].second << "_" << cc;
          o << ";\n";
        }
    }
    std::ostringstream b;
    b.precision(17);
    b << "      fp gyl[" << nyp << "];\n#pragma unroll\n      for (int k = 0; k < " << nyp << "; ++k) gyl[k] = 0;\n";
    b << "      fp grq = 0;\n";
    for (int cc = 0; cc < cpt; ++cc)
      for (size_t ii = 0; ii < host.ins.size(); ++ii) {
        const auto& I = host.ins[ii];
        const std::string s = std::to_string(ii) + "_" + std::to_string(cc);
        const std::string h = "hc" + std::to_string(I.in_block) + "_" + std::to_string(cc);
        if (bspl_jit)
          b << "      {\n        const fp aw = pac" << s << " * " << h << ", dw = pbc" << s << " * " << h << ";\n";
        else b << "      {\n        const fp aw = (pac" << s << " + tc * (pbc" << s << " + tc * (pqc" << s << " + tc * pdc" << s
          << "))) * " << h << ";\n        const fp dw = (pbc" << s << " + tc * (2 * pqc" << s << " + 3 * tc * pdc" << s << ")) * " << h << ";\n";
        bool first = true;
        for (const auto& kv : l0_terms(I, true)) {
          const std::string g = "gk" + std::to_string(ii) + "_" + std::to_string(kv.first) + "_" + std::to_string(cc);
          b << "        " << (first ? "fp gw = " : "gw += ") << "yc" << I.sh_off + kv.first << " * " << g << ";\n";
          b << "        gyl[" << I.sh_off + kv.first << "] += aw * " << g << ";\n";
          first = false;
        }
        b << "        grq += dw * gw;\n      }\n";
      }
    b << "      fp grp = grq * ihc;\n";
    // butterfly transpose-reduce: lane l ends with the warp's sum of component l
    for (int ob = nyp / 2; ob >= 1; ob >>= 1) {
      b << "      {\n        const bool up = (lane & " << ob << ") != 0;\n";
      for (int i = 0; i < ob; ++i)
        b << "        { const fp snd_ = up ? gyl[" << i << "] : gyl[" << i + ob << "]; const fp keep = up ? gyl[" << i + ob
          << "] : gyl[" << i << "]; gyl[" << i << "] = keep + __shfl_xor_sync(0xffffffffu, snd_, " << ob << "); }\n";
      b << "      }\n";
    }
    if (nyp == 16) b << "      gyl[0] += __shfl_xor_sync(0xffffffffu, gyl[0], 16);\n";
    b << R"SRC(#pragma unroll
      for (int o_ = 16; o_ > 0; o_ >>= 1) grp += __shfl_down_sync(0xffffffffu, grp, o_);
      if (lane < NY) gY[e * NY + lane] += gyl[0];
      if (lane == 0) gr[e] += grp;
)SRC";
    l0_loop(o, NY, b.str(), "    ", true);
    o << "  }\n}\n";
    return o.str();
  }
  // TM_CONV_L0 kernels of this call: spline weights, the program has them (an l = 0 input; not where they spilled)
  bool l0_fwd_on(CudaEngineImpl& E) const { return jit_fwd_l0 && spline_w(E); }
  bool l0_recv_on(CudaEngineImpl& E, const DValue& Hv) const { return jit_recv_l0 && spline_w(E) && !Hv.needs_grad; }
  // ---- TM_CONV_SPLIT: a pass as one NVRTC kernel per group of paths instead of one kernel for all paths, so
  // each kernel holds only its paths' dE/dout, weights and accumulators in registers; the per-edge work (spline
  // location, harmonics, the receiver's reduction and gY/gr update) is repeated per group. 0 off (and the
  // receiver's channels per thread without the auto rule, see recv_cpt); 1 on for the passes in
  // TM_CONV_SPLIT_PASSES (default "frs": forward, receiver, sender); auto (default): the sender pass of fp64 layers
  // whose one-kernel version needs TM_CONV_SPLIT_REGS registers or more (default 0: all), from TM_CONV_SPLIT_MIN
  // receiver rows in the call or tile (default 4096: on small graphs the split sender is slower; from about 10k atoms
  // it is faster). Split receivers lose to one channel per thread (C = 128) and to the three-channel kernel; fp32
  // and the forward pass are slower split in every case measured (see docs/performance.md).
  static int split_env() {
    static const int env = [] {
      const char* v = std::getenv("TM_CONV_SPLIT");
      if (!v || !*v || std::string(v) == "auto") return 2;
      return std::atoi(v) ? 1 : 0;
    }();
    return env;
  }
  static int pass_index(char p) { return p == 'f' ? 0 : p == 'r' ? 1 : 2; }
  // passes whose split kernels are compiled
  static bool split_built(char p) {
    static const std::string passes = [] { const char* v = std::getenv("TM_CONV_SPLIT_PASSES"); return std::string(v ? v : "frs"); }();
    const int m = split_env();
    if (m == 1) return passes.find(p) != std::string::npos;
    return m == 2 && std::is_same_v<fp, double> && p == 's';
  }
  // Path groups balanced by work (CG entries plus a per-path cost for the weight). Paths are keyed by output l
  // (forward, receiver) or by input block (sender: each dE/dH component keeps one writer and its summation
  // order, so the split sender pass is bit-identical; by output l when there is one input block); keys go whole
  // into the currently lightest of K groups, heaviest first (K = TM_CONV_SPLIT_K, default 2).
  std::vector<std::vector<int>> path_groups(bool sender) const {
    static const int K_env = [] { const char* v = std::getenv("TM_CONV_SPLIT_K"); return v ? std::atoi(v) : 2; }();
    std::set<int> in_blocks;
    for (const auto& I : host.ins) in_blocks.insert(I.in_block);
    const bool by_in = sender && in_blocks.size() > 1;
    std::map<int, std::vector<int>> by_key;
    std::map<int, int64_t> weight;
    for (size_t i = 0; i < host.ins.size(); ++i) {
      const auto& I = host.ins[i];
      const int key = by_in ? I.in_block : host.ir_out.b[size_t(I.out_block)].l;
      by_key[key].push_back(int(i));
      weight[key] += int64_t(I.cg.size()) + 4;
    }
    const int K = std::max(1, std::min<int>(K_env, int(by_key.size())));
    std::vector<std::pair<int64_t, int>> keys;
    for (const auto& [k, w] : weight) keys.push_back({-w, k});
    std::sort(keys.begin(), keys.end());
    std::vector<std::vector<int>> g(static_cast<size_t>(K) + 0);
    std::vector<int64_t> load(static_cast<size_t>(K), int64_t(0));
    for (const auto& [nw, k] : keys) {
      const size_t j = size_t(std::min_element(load.begin(), load.end()) - load.begin());
      load[j] -= nw;
      g[j].insert(g[j].end(), by_key[k].begin(), by_key[k].end());
    }
    for (auto& v : g) std::sort(v.begin(), v.end());
    g.erase(std::remove_if(g.begin(), g.end(), [](const std::vector<int>& v) { return v.empty(); }), g.end());
    return g;
  }
  std::vector<std::vector<int>> grp[3];   // path groups of the forward, receiver and sender passes (split built)
  std::vector<CUfunction> gk[2][3];       // their kernels, [wm][pass]
  bool split_auto[2][3] = {};             // auto mode: split this pass ([wm][pass])
  // split kernels for this pass and call?
  bool split_on(CudaEngineImpl& E, char pass, int64_t rows = -1) const {  // rows: the view's (default E.gv.N)
    const int m = split_env(), p = pass_index(pass);
    if (m == 0 || !split_built(pass)) return false;
    if (m == 1) return true;
    static const int64_t min_rows = [] { const char* v = std::getenv("TM_CONV_SPLIT_MIN"); return v ? std::atoll(v) : int64_t(4096); }();
    return split_auto[spline_w(E) ? 0 : 1][p] && (rows < 0 ? E.gv.N : rows) >= min_rows;
  }
  // the NVRTC program of the conv passes for materialised (wm) or spline weights (sets `grp`, the path groups)
  std::string jit_src(CudaEngineImpl& E, bool wm) {
    cg_enabled = cg_requested && in[1] == E.Y_id &&
                 !cg_reuse::make_plan<fp>(host, int(E.values[E.Y_id].cols), all_paths()).high.empty();
    if (!wm) {
      lean_jit = !cg_enabled && lean_possible(E);
      lean_jit = lean_jit && bool(lean_plan(int(E.values[0].cols), false, all_paths(), true));
      pack_jit = pack_want(E);
      if (lean_jit && env_flag("TM_DEBUG")) fprintf(stderr, "conv: forward with shared angular products\n");
    }
    if (cg_enabled && env_flag("TM_DEBUG")) fprintf(stderr, "conv: generating guarded CG reuse\n");
    // Prefetch builds the NVRTC source before prepare(). Select the same
    // receiver for prefetch, synchronous compilation and the launch.
    const bool receiver_auto = conv_atomic_env() && !std::getenv("TM_CONV_ATOMIC") &&
                    !std::getenv("TM_CONV_SPLIT") && !std::getenv("TM_CONV_BWD_FUSE") &&
                    !std::getenv("TM_RECV_K") && !std::getenv("TM_RECV_RB") && !std::getenv("TM_RECV_CPT") &&
                    !std::getenv("TM_RECV_REGS") && !std::getenv("TM_RECV_STAGE") &&
                    !std::getenv("TM_RECV_WARP_ATOMIC") && !std::getenv("TM_RECV_Y00") &&
                    !std::getenv("TM_RECV_SPILL_OK");
    sm80_receiver = receiver_auto && E.sm80;
    if (!wm) {
      h16_jit = mx16_want(E);
      auto_joint = receiver_auto && (!E.mixed || ((E.sm80 || E.sm100) && h16_jit && !std::getenv("TM_MX_H16")));
      sm100_cubic = sm100 && sizeof(fp) == 4 && auto_joint && !std::getenv("TM_RECV_COMPACT_GY") &&
                    !std::getenv("TM_RECV_RADIAL") && env_on("TM_SM100_CUBIC");
      mixed_receiver = E.mixed;
      mx16_nout = h16_jit ? static_cast<const CudaRadial*>(E.val(in[2]).provider)->host.n_out : 0;
      // Group equal 32-channel slabs across receivers for spline cache reuse.
      // Select the same mapping at JIT prefetch and on synchronous compilation.
      const bool sm86 = sizeof(fp) == 4 && nvrtc_architecture(E.device) == "--gpu-architecture=sm_86";
      // Default mixed precision packs only the forward rows. Its atomic
      // receiver still reads the same fp32 coefficients and gradients.
      const bool full_receiver = !E.mixed || (h16_jit && !std::getenv("TM_MX_H16"));
      sm86_receiver = sm86 && full_receiver && receiver_auto && host.C == 128 && host.ins.size() == 10 &&
                      host.ir_out.dim == 40 * host.C && input_has_l();
      const bool forward_auto = host.C == 128 && host.ins.size() == 10 &&
                  host.ir_out.dim == 40 * host.C && input_has_l() &&
                  conv_atomic_env() && !std::getenv("TM_CONV_ATOMIC") && !std::getenv("TM_CONV_SPLIT") &&
                  !std::getenv("TM_FWD_CPT") && !std::getenv("TM_FWD_STAGE") && !std::getenv("TM_FWD_SB") &&
                  !std::getenv("TM_FWD_PF") && !std::getenv("TM_FWD_J") && !std::getenv("TM_FWD_JW") &&
                  !std::getenv("TM_CONV_FWD_BOUNDS") && !std::getenv("TM_CONV_LOC") &&
                  !std::getenv("TM_CONV_ORDER") && !std::getenv("TM_SPLINE_PLANES") && !std::getenv("TM_MX_H16");
      // A receiver override must not change the forward reduction tree.
      auto_double_pair = forward_auto && E.sm100 && sizeof(fp) == 8 && pair_eligible() && paired_planes();
      auto_ordered = forward_auto && E.sm100 && sizeof(fp) == 4 && E.values[0].cols == 16 &&
                     (!E.mixed || (h16_jit && mx16_nout == 1794));
      const bool ampere_auto = (E.sm80 || sm86) && forward_auto;
      can_tune = forward_auto && sizeof(fp) == 4 && !E.mixed && !fwd_staged() && fwd_cpt() == 1 &&
                 ordered_pair() && E.values[0].cols == 16 && !env_flag("TM_DETERMINISTIC");
      // The mixed fallback has two channels per lane and a linear grid.
      // Only launch its slab grid with the one-channel reuse kernel.
      const bool mixed_reuse = sm86 && h16_jit && !fwd_staged() && fwd_cpt() == 2;
      slab_rows = ampere_auto && (E.mixed ? mixed_reuse : fwd_cpt() == 1) ? (sm86 ? 2048 : 128) : 0;
      // Compile both widths once so alternating graph sizes never require a rebuild.
      sm80_scaled = E.sm80 && forward_auto && sizeof(fp) == 4 && E.values[0].cols == 16 &&
                    !fwd_staged() && !env_flag("TM_DETERMINISTIC") &&
                    (E.mixed ? h16_jit && mx16_nout == 1794 && fwd_cpt() == 2 : fwd_cpt() == 1) &&
                    !cg_enabled;
      sm80_tiny = E.sm80 && ampere_auto && E.mixed && h16_jit && fwd_cpt() == 2 && !fwd_staged();
      // The two-channel mixed forward on a full A100 spills under the
      // default four-block bound. Generate the same program as its spill
      // retry directly, both for prefetch and synchronous compilation.
      // Recompute on precision changes so FP32 keeps its own bounds.
      sm80_unbounded = sm80_scaled && receiver_auto && E.mixed && E.n_sm == 108 && ordered_pair() &&
                       host.ir_in.dim == 512 && fwd_nt(all_paths()) == 76;
      if (sm80_unbounded && env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: SM80 mixed forward without launch bounds\n");
      // On SM100 the 10-path mixed forward spills under the default
      // four-block bound. Prefetch the same unbounded program the spill
      // retry would select. The paired kernel has its own launch bounds.
      if (pair_mixed() && ordered_pair() && host.ins.size() == 10 && host.ir_in.dim == 512 &&
          E.values[0].cols == 16 && fwd_cpt() == 2)
        fwd_bounds_off[0] = true;
    }
    const int NY = int(E.values[0].cols);
    const bool want_fused = !wm && conv_fuse_env() == 1;  // opt-in (TM_CONV_FUSE=1): only then compiled
    const bool want_gh = E.gh_mode != 0;                // per-edge dE/dH receiver variant (TM_CONV_GHBUF)
    std::string src = gen_recv_src(NY, wm, true) + gen_fwd_kernel(NY, wm) + gen_send_kernel(NY, wm) +
                      (want_fused ? gen_recv_src(NY, false, false, true) : std::string()) +
                      (want_gh ? gen_recv_src(NY, wm, false, false, {}, "", true) : std::string()) +
                      (ga_on(wm) ? gen_recv_src(NY, wm, false, false, {}, "", false, true) : std::string()) +
                      (!wm && l0_able(NY) ? gen_fwd_l0(NY) + gen_recv_l0(NY) : std::string());
    if (!wm && pair_eligible())
      src += (h16_jit || sizeof(fp) == 8) ? gen_fwd_staged(NY, false, {}, "_pair", true)
                     : gen_fwd_kernel(NY, false, {}, "_pair", true, true);
    if (!wm && auto_double_pair)
      src += gen_fwd_staged(NY, false, {}, "_pair_split", true);
    if (!wm && slab_rows && !E.sm80) src += gen_fwd_kernel(NY, false, {}, "_reuse");
    if (!wm && sm86_receiver && ga_on(false) && !ga_fixed(false) && recv_kmode(false) == 1 &&
        NY == 16 && recv_stage(false) == 32 && !dv_gen(false, NY) && conv_order_env())
      src += gen_recv_src(NY, false, false, false, {}, "_ordered", false, true);
    if (!wm && auto_ordered && pair_channels() && ordered_pair())
      src += gen_fwd_kernel(NY, false, {}, "_tile", true, false, true);
    if (!wm && sm80_tiny) src += gen_fwd_kernel(NY, false, {}, "_tiny");
    if (!wm && sm80_scaled) {
      src += gen_fwd_kernel(NY, false, {}, "_scaled", true, false, true);
      if (E.n_sm == 108 && sm80_short && !std::getenv("TM_SM80_FWD_TRIM") &&
          !std::getenv("TM_CONV_ORDER") && !std::getenv("TM_CONV_LOC"))
        src += gen_fwd_kernel(NY, false, {}, "_short", true, false, true);
    }
    if (!wm && sm80_scaled && E.n_sm == 108 && !E.mixed && !h16_jit && sm80_trim &&
        sm80_md_fwd && !std::getenv("TM_SM80_FWD_TRIM"))
      src += gen_fwd_kernel(NY, false, {}, "_md", true, false, true);
    if (!wm && sm80_scaled && sm80_trim)
      src += gen_fwd_kernel(NY, false, {}, "_trim", true, false, true);
    if (!wm && sizeof(fp) == 4 && !h16_jit && pair_eligible() && ordered_pair())
      src += gen_fwd_kernel(NY, false, {}, "_four", true, true);
    if (!wm && pair_mixed()) {
      src += gen_fwd_kernel(NY, false, {}, "_mixed", true, true);
    }
    for (int p = 0; p < 3; ++p) {
      grp[p].clear();
      if (!split_built("frs"[p])) continue;
      grp[p] = path_groups(p == 2);
      if (grp[p].size() < 2) grp[p].clear();
      for (size_t g = 0; g < grp[p].size(); ++g) {
        const std::string gn = "_g" + std::to_string(g);
        src += p == 0 ? gen_fwd_kernel(NY, wm, grp[p][g], gn, g == 0)
             : p == 1 ? gen_recv_src(NY, wm, false, false, grp[p][g], gn) : gen_send_kernel(NY, wm, grp[p][g], gn);
      }
    }
    return src;
  }
  // first call: queue this layer's program for background compilation before the radial tables exist, guessing
  // that the weights come from spline tables when the radial function has a table provider and splines are on
  // (a wrong guess costs a background compile; the op then builds its own program as before)
  void prefetch_jit(CudaEngineImpl& E, int64_t) override {
    const char* en = std::getenv("TM_JIT");
    if (en && std::string(en) == "0") return;
    const bool wm = !(E.val(in[2]).provider && E.opt.spline);
    if (wm ? (jit_wm_tried || !jit_materialised()) : jit_tried) return;
    // kept for build_jit_recv (the same program: generated and hashed once per first call)
    kept_arch[wm] = nvrtc_architecture(E.device);
    sm100 = kept_arch[wm] == "--gpu-architecture=sm_100";
    if (!wm) bspl_jit = CudaRadial::bspline_rows() == 1;
    if (!wm && sizeof(fp) == 8 && input_has_l() && !bspl_jit) {
      const auto* r = static_cast<const CudaRadial*>(E.val(in[2]).provider);
      compact_cd_jit = DSpline::record_bytes(compact_cd_columns(E, in[2], r->host.n_out).first);
    }
    kept_src[wm] = jit_src(E, wm);
    const cuda_detail::NvrtcHeader header{"cuda_math.cuh", cuda_detail::cuda_math_source};
    kept_key[wm] = cuda_detail::nvrtc_cache_key(kept_src[wm], "conv_recv.cu", kept_arch[wm], &header);
    cuda_detail::NvrtcPrefetch::get().submit(&E, kept_src[wm], "conv_recv.cu", kept_arch[wm], &header,
                                             "receiver kernel", 0, &kept_key[wm]);
  }
  // prefetch_jit's program per wm (empty: none kept) and its cache key and architecture
  std::string kept_src[2], kept_arch[2];
  cuda_detail::kernel_cache::Key kept_key[2] = {};
  void build_jit_recv(CudaEngineImpl& E, bool wm) {
    if (!wm) jit_fwd_md = nullptr;
    if (!wm) jit_fwd_short = jit_recv_sorted = jit_recv_sorted4 = jit_recv_sorted_block4 = nullptr;
    const char* en = std::getenv("TM_JIT");
    if (en && std::string(en) == "0") return;
    const bool want_fused = !wm && conv_fuse_env() == 1;
    const bool want_gh = E.gh_mode != 0;
    const std::string arch = nvrtc_architecture(E.device);
    sm100 = arch == "--gpu-architecture=sm_100";
    // prefetch_jit's program of this call (it also set `grp`), else generated here
    const bool kept = !kept_src[wm].empty() && kept_arch[wm] == arch;
    std::string src = kept ? std::move(kept_src[wm]) : jit_src(E, wm);
    const cuda_detail::kernel_cache::Key src_key = kept_key[wm];
    for (auto& s : kept_src) std::string().swap(s);
    CUfunction& f_gh = wm ? jit_recv_gh_wm : jit_recv_gh;
    CUfunction& f_ga = wm ? jit_recv_ga_wm : jit_recv_ga;
    static const char* kname[3] = {"conv_fwd_jit", "conv_recv_jit", "conv_send_jit"};
    cuda_detail::DriverModule& mod = wm ? jit_mod_wm : jit_mod;
    CUfunction& f_recv = wm ? jit_recv_wm : jit_recv;
    CUfunction& f_fwd = wm ? jit_fwd_wm : jit_fwd;
    CUfunction& f_send = wm ? jit_send_wm : jit_send;
    auto& gkw = gk[wm ? 1 : 0];
    const std::string sfx = wm ? "_wm" : "";
    const char* conv_notice =
        "a convolution layer could not use the NVRTC-specialised kernels (see the NVRTC message on "
        "standard error, if any; check that libnvrtc is available): using the generic CUDA kernels, "
        "which are several times slower";
    const cuda_detail::NvrtcHeader header{"cuda_math.cuh", cuda_detail::cuda_math_source};
    bool load_failed = false;  // a compile failure has already printed NVRTC's log
    auto load = [&](const std::vector<char>& cubin) {
      const bool want_ga = ga_on(wm);  // (the fixed-point variant needs the K form: per program)
      if (!want_ga) f_ga = nullptr;
      cudaFree(nullptr);  // make sure the primary context is current for the driver API
      load_failed = !(mod.load(cubin.data()) == CUDA_SUCCESS &&
                      cuModuleGetFunction(&f_recv, mod, ("conv_recv_jit" + sfx).c_str()) == CUDA_SUCCESS &&
                      cuModuleGetFunction(&f_fwd, mod, ("conv_fwd_jit" + sfx).c_str()) == CUDA_SUCCESS &&
                      cuModuleGetFunction(&f_send, mod, ("conv_send_jit" + sfx).c_str()) == CUDA_SUCCESS &&
                      (!want_fused ||
                       cuModuleGetFunction(&jit_recv_fused, mod, "conv_recv_fused_jit") == CUDA_SUCCESS) &&
                      (!want_gh || cuModuleGetFunction(&f_gh, mod, ("conv_recv_gh_jit" + sfx).c_str()) == CUDA_SUCCESS) &&
                      (!want_ga || cuModuleGetFunction(&f_ga, mod, ("conv_recv_ga_jit" + sfx).c_str()) == CUDA_SUCCESS));
      if (!wm) {  // scalar-input kernels: where the program has them (else, or on failure, the general ones)
        if (load_failed || !pair_eligible() ||
            cuModuleGetFunction(&jit_fwd_pair, mod, "conv_fwd_jit_pair") != CUDA_SUCCESS)
          jit_fwd_pair = nullptr;
        if (load_failed || !auto_double_pair || !jit_fwd_pair ||
            cuModuleGetFunction(&jit_fwd_pair_split, mod, "conv_fwd_jit_pair_split") != CUDA_SUCCESS)
          jit_fwd_pair_split = nullptr;
        if (load_failed || sizeof(fp) != 4 || h16_jit || !pair_eligible() || !ordered_pair() ||
            cuModuleGetFunction(&jit_fwd_four, mod, "conv_fwd_jit_four") != CUDA_SUCCESS)
          jit_fwd_four = nullptr;
        if (load_failed || !slab_rows || E.sm80 ||
            cuModuleGetFunction(&jit_fwd_reuse, mod, "conv_fwd_jit_reuse") != CUDA_SUCCESS)
          jit_fwd_reuse = nullptr;
        if (load_failed || !sm86_receiver ||
            cuModuleGetFunction(&jit_recv_ordered, mod, "conv_recv_ga_jit_ordered") != CUDA_SUCCESS)
          jit_recv_ordered = nullptr;
        if (load_failed || !auto_ordered ||
            cuModuleGetFunction(&jit_fwd_tile, mod, "conv_fwd_jit_tile") != CUDA_SUCCESS)
          jit_fwd_tile = nullptr;
        if (load_failed || !sm80_tiny ||
            cuModuleGetFunction(&jit_fwd_tiny, mod, "conv_fwd_jit_tiny") != CUDA_SUCCESS)
          jit_fwd_tiny = nullptr;
        if (load_failed || !sm80_scaled ||
            cuModuleGetFunction(&jit_fwd_scaled, mod, "conv_fwd_jit_scaled") != CUDA_SUCCESS)
          jit_fwd_scaled = nullptr;
        if (load_failed || !sm80_scaled || !sm80_trim ||
            cuModuleGetFunction(&jit_fwd_trim, mod, "conv_fwd_jit_trim") != CUDA_SUCCESS)
          jit_fwd_trim = nullptr;
        if (load_failed || !pair_mixed() ||
            cuModuleGetFunction(&jit_fwd_mixed, mod, "conv_fwd_jit_mixed") != CUDA_SUCCESS)
          jit_fwd_mixed = nullptr;
        const bool l0 = l0_able(int(E.values[0].cols));
        if (!l0 || cuModuleGetFunction(&jit_fwd_l0, mod, "conv_fwd_l0_jit") != CUDA_SUCCESS) jit_fwd_l0 = nullptr;
        if (!l0 || cuModuleGetFunction(&jit_recv_l0, mod, "conv_recv_l0_jit") != CUDA_SUCCESS) jit_recv_l0 = nullptr;
      }
      for (int p = 0; p < 3; ++p) {
        gkw[p].assign(grp[p].size(), nullptr);
        for (size_t g = 0; !load_failed && g < grp[p].size(); ++g)
          load_failed = cuModuleGetFunction(&gkw[p][g], mod, (kname[p] + sfx + "_g" + std::to_string(g)).c_str()) !=
                        CUDA_SUCCESS;
      }
      if (load_failed) {
        f_recv = f_fwd = f_send = f_gh = f_ga = nullptr;
        if (!wm) {
          jit_recv_ordered = nullptr;
          jit_fwd_reuse = jit_recv_fused = jit_fwd_tiny = jit_fwd_scaled = jit_fwd_four = jit_fwd_pair = jit_fwd_pair_split = nullptr;
          jit_fwd_trim = jit_fwd_tile = jit_fwd_mixed = jit_fwd_l0 = jit_recv_l0 = nullptr;
        }
        for (auto& v : gkw) v.clear();
        mod.reset();
      }
      return !load_failed;
    };
    bool built = cuda_detail::compile_and_load(src, "conv_recv.cu", arch, "receiver kernel", &header, load,
                                               kept ? &src_key : nullptr);
    // forward kernels that spill under their launch bounds (a register cap below what they need): without bounds
    auto spills = [](CUfunction f, int limit = 0) {
      int l = 0;
      return f && cuFuncGetAttribute(&l, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f) == CUDA_SUCCESS && l > limit;
    };
    // scalar-input kernels: fp64 receivers keep an 8-byte stack frame with NVRTC 13 on SM100 at 96 registers (a
    // 32-bit value stored once before the channel-group loop and loaded once in it, outside the edge loop, #842); a
    // frame that small is no register spill, so it neither drops the kernels nor removes the forward's launch bounds
    auto l0_spills = [&](CUfunction f) { return spills(f, sizeof(fp) == 8 ? 16 : 0); };
    // K-form receivers (#748) that spill or cannot launch their block: without launch bounds, then the previous
    // generator
    // (TM_RECV_SPILL_OK=1: a spill is accepted, for measurements; TM_DEBUG: each attempt's registers)
    auto k_bad = [&] {
      static const bool spill_ok = env_flag("TM_RECV_SPILL_OK");
      const int need = recv_threads(wm);
      auto bad = [&](CUfunction f, bool spill = true) {
        int m = 0;
        return f && ((spill && !spill_ok && spills(f)) ||
                     (cuFuncGetAttribute(&m, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f) == CUDA_SUCCESS && m < need));
      };
      if (env_flag("TM_DEBUG"))
        for (const auto& [nm, f] : std::vector<std::pair<const char*, CUfunction>>{{"recv", f_recv}, {"recv_gh", f_gh},
                                                                                     {"recv_ga", f_ga}})
          if (f) {
            int r = 0, l = 0;
            cuFuncGetAttribute(&r, CU_FUNC_ATTRIBUTE_NUM_REGS, f);
            cuFuncGetAttribute(&l, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f);
            fprintf(stderr, "conv: K-form %s (bounds %d blocks): %d registers, %d local bytes\n", nm, recv_k_bounds(wm), r,
                    l);
          }
      // fp64: spills judged by the plain receiver (and its path groups) alone, which every module compiles, so the
      // receiver form, and the plain receiver's bits, do not depend on which variants a call needs (the per-edge rows
      // of a 16-channel model spill 64 bytes where its plain receiver does not); fp32: by every variant, as before
      const bool all = std::is_same_v<fp, float>;
      // (TM_CONV_BWD_FUSE: the atomics and per-edge-row variants, whose dE/dvec text adds registers, may spill up to
      // 32 bytes under the bounds, MACE-MP-0 medium 8-16 bytes, rather than every variant losing them)
      const bool dvg = all && dv_gen(wm, int(E.values[0].cols));
      auto small = [&](CUfunction f) {
        int l = 0;
        return dvg && f && cuFuncGetAttribute(&l, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f) == CUDA_SUCCESS && l <= 32;
      };
      bool b = bad(f_recv) || bad(f_gh, all && !small(f_gh)) || bad(f_ga, all && !small(f_ga));
      for (CUfunction f : gkw[1]) b = b || bad(f);
      return b;
    };
    if (built && recv_kmode(wm) && recv_k_bounds(wm) && k_bad()) {
      recv_k_nobounds[wm ? 1 : 0] = true;
      if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: K-form receiver spills under launch bounds: compiled without\n");
      src = jit_src(E, wm);
      built = cuda_detail::compile_and_load(src, "conv_recv.cu", arch, "receiver kernel", &header, load);
    }
    if (built && ga_fixed(wm) && gx_spills(f_ga)) {  // (the fixed-point variant alone: the rows instead)
      gx_off[0][wm ? 1 : 0] = true;
      if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: fixed-point receiver spills: per-edge rows instead\n");
    }
    if (built && recv_kmode(wm) && k_bad()) {
      recv_k_off[wm ? 1 : 0] = true;
      if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: K-form receiver spills or does not fit: previous generator\n");
      src = jit_src(E, wm);
      built = cuda_detail::compile_and_load(src, "conv_recv.cu", arch, "receiver kernel", &header, load);
    }
    bool fwd_spill = spills(f_fwd);
    for (CUfunction f : gkw[0]) fwd_spill = fwd_spill || spills(f);
    if (built && env_flag("TM_DEBUG") && !fwd_unbounded(wm) && fwd_min_blocks() > 0) {
      // the most registers and local bytes of the forward kernels under their bounds (a GPU may fit them: no spill)
      int r = 0, l = 0;
      std::vector<CUfunction> fs(gkw[0].begin(), gkw[0].end());
      fs.push_back(f_fwd);
      for (CUfunction f : fs) {
        int fr = 0, fl = 0;
        if (f && cuFuncGetAttribute(&fr, CU_FUNC_ATTRIBUTE_NUM_REGS, f) == CUDA_SUCCESS &&
            cuFuncGetAttribute(&fl, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f) == CUDA_SUCCESS) {
          r = std::max(r, fr);
          l = std::max(l, fl);
        }
      }
      fprintf(stderr, "conv: forward kernels (bounds %d blocks): %d registers, %d local bytes\n", fwd_min_blocks(), r, l);
    }
    if (built && fwd_spill && !fwd_unbounded(wm) && fwd_min_blocks() > 0) {
      fwd_bounds_off[wm ? 1 : 0] = true;
      if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: forward kernels spill under launch bounds: compiled without\n");
      src = jit_src(E, wm);
      built = cuda_detail::compile_and_load(src, "conv_recv.cu", arch, "receiver kernel", &header, load);
    }
    // receiver kernels that cannot launch recv_threads() threads (registers per block): two channels per thread
    auto recv_fits = [&] {
      const int need = recv_threads(wm);
      auto fits = [need](CUfunction f) {
        int m = 0;
        return !f || (cuFuncGetAttribute(&m, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f) == CUDA_SUCCESS && m >= need);
      };
      bool ok = fits(f_recv) && fits(f_gh) && (wm || fits(jit_recv_fused));
      for (CUfunction f : gkw[1]) ok = ok && fits(f);
      return ok;
    };
    if (built && !recv_fits() && recv_narrowed(wm)) {
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: receiver kernels do not fit %d threads per block: two channels per thread\n",
                recv_threads(wm));
      recv_wide[wm ? 1 : 0] = true;
      src = jit_src(E, wm);
      built = cuda_detail::compile_and_load(src, "conv_recv.cu", arch, "receiver kernel", &header, load);
    }
    if (built && !recv_fits() && recv_cpt_env() <= 0 && recv_cpt(wm) == 2 && host.C % 128 == 0) {
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: receiver kernels do not fit %d threads per block: four channels per thread\n",
                recv_threads(wm));
      recv_wider[wm ? 1 : 0] = true;
      src = jit_src(E, wm);
      built = cuda_detail::compile_and_load(src, "conv_recv.cu", arch, "receiver kernel", &header, load);
    }
    // receiver kernels that still cannot launch recv_threads() threads: a channel count with neither the two- nor the
    // four-channel form (257-512 channels not a multiple of 64 in fp64, e.g. 300: 512 threads x 252 registers). The
    // generic kernels for this module, which loop over channels in narrower blocks (#840).
    if (built && !recv_fits()) {
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: receiver kernels do not fit %d threads per block: generic kernels\n",
                recv_threads(wm));
      E.notify("a convolution layer with " + std::to_string(host.C) +
               " channels could not use the NVRTC-specialised kernels (its receiver kernels need more registers "
               "than a block of " + std::to_string(recv_threads(wm)) +
               " threads has): using the generic CUDA kernels, which are several times slower");
      f_recv = f_fwd = f_send = f_gh = f_ga = nullptr;
      if (!wm) {
        jit_recv_ordered = nullptr;
        jit_fwd_reuse = jit_recv_fused = jit_fwd_tiny = jit_fwd_scaled = jit_fwd_four = jit_fwd_pair = jit_fwd_pair_split = nullptr;
        jit_fwd_trim = jit_fwd_tile = jit_fwd_mixed = jit_fwd_l0 = jit_recv_l0 = nullptr;
      }
      for (auto& v : gkw) v.clear();
      mod.reset();
      return;
    }
    if (built && !wm && (l0_spills(jit_fwd_l0) || l0_spills(jit_recv_l0)) && !l0_bounds_off &&
        (l0_bounds(false) > 0 || l0_bounds(true) > 0)) {
      l0_bounds_off = true;
      if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: scalar-input kernels spill under launch bounds: compiled without\n");
      src = jit_src(E, wm);
      built = cuda_detail::compile_and_load(src, "conv_recv.cu", arch, "receiver kernel", &header, load);
    }
    if (!built) {
      if (load_failed)
        fprintf(stderr, "turbomace: loading the NVRTC receiver kernel failed (using the generic kernel)\n");
      E.notify(conv_notice);
      return;
    }
    auto regs_of = [](CUfunction f) {
      int r = 0;
      cuFuncGetAttribute(&r, CU_FUNC_ATTRIBUTE_NUM_REGS, f);
      return r;
    };
    if (!wm && spills(jit_fwd_reuse)) jit_fwd_reuse = nullptr;
    if (!wm && built && sm80_scaled && src.find("conv_fwd_jit_short(") != std::string::npos) {
      CUfunction f = nullptr;
      if (cuModuleGetFunction(&f, mod, "conv_fwd_jit_short") == CUDA_SUCCESS && !spills(f))
        jit_fwd_short = f;
    }
    if (!wm && spills(jit_recv_ordered)) jit_recv_ordered = nullptr;
    if (!wm && (sizeof(fp) == 4 || ((sm100 || joint64_sm80()) && auto_joint))) {
      jit_recv_full = nullptr;
      if (built && f_ga && src.find("conv_recv_ga_jit_full(") != std::string::npos) {
        CUfunction f = nullptr;
        if (cuModuleGetFunction(&f, mod, "conv_recv_ga_jit_full") == CUDA_SUCCESS)
          jit_recv_full = f;
      }
      // The joint fp64 receiver keeps 8 bytes at 253 registers and is still 10 to 22% faster than the separate
      // passes on B200. Allow the same small frame as in the other fp64 kernels.
      auto receiver = [&](const char* name) -> CUfunction {
        CUfunction f = nullptr;
        if (built && f_ga && src.find(std::string(name) + "(") != std::string::npos &&
            cuModuleGetFunction(&f, mod, name) == CUDA_SUCCESS && !spills(f, sizeof(fp) == 8 ? 16 : 0)) return f;
        return nullptr;
      };
      jit_recv_adjoint = receiver("conv_recv_ga_jit_adjoint");
      jit_recv_block = jit_recv_adjoint ? receiver("conv_recv_ga_jit_block") : nullptr;
      jit_recv_adjoint4 = jit_recv_adjoint ? receiver("conv_recv_ga_jit_adjoint4") : nullptr;
      jit_recv_block4 = jit_recv_block ? receiver("conv_recv_ga_jit_block4") : nullptr;
      jit_recv_sorted = jit_recv_adjoint ? receiver("conv_recv_ga_jit_sorted") : nullptr;
      jit_recv_sorted4 = jit_recv_adjoint4 ? receiver("conv_recv_ga_jit_sorted4") : nullptr;
      jit_recv_sorted_block4 = jit_recv_block4 ? receiver("conv_recv_ga_jit_sorted_block4") : nullptr;
    }
    if (!wm && spills(jit_fwd_pair_split, 16)) jit_fwd_pair_split = nullptr;
    if (!wm && spills(jit_fwd_tile)) jit_fwd_tile = nullptr;
    if (!wm && spills(jit_fwd_tiny)) jit_fwd_tiny = nullptr;
    if (!wm && spills(jit_fwd_scaled)) jit_fwd_scaled = nullptr;
    if (!wm && spills(jit_fwd_trim)) jit_fwd_trim = nullptr;
    if (!wm && jit_fwd_trim && sm80_md_fwd && src.find("conv_fwd_jit_md(") != std::string::npos) {
      CUfunction f = nullptr;
      if (cuModuleGetFunction(&f, mod, "conv_fwd_jit_md") == CUDA_SUCCESS && !spills(f))
        jit_fwd_md = f;
      if (env_flag("TM_DEBUG") && !jit_fwd_md)
        fprintf(stderr, "conv: SM80 MD forward unavailable or spilled\n");
    }
    if (!wm && spills(jit_fwd_four)) jit_fwd_four = nullptr;
    if (!wm && spills(jit_fwd_mixed)) jit_fwd_mixed = nullptr;
    // On SM100 a two-channel fp64 lane still beats the one-channel
    // kernel with two doubles in local storage. Keep the fp32 limit.
    if (!wm && spills(jit_fwd_pair, sizeof(fp) == 8 ? 16 : 0)) {
      if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: paired forward spills, using the general kernel\n");
      jit_fwd_pair = nullptr;
    }
    if (!wm && (l0_spills(jit_fwd_l0) || l0_spills(jit_recv_l0))) {  // a scalar-input kernel spilt: the general kernels
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: scalar-input kernels spill (forward %d, receiver %d registers): general kernels\n",
                jit_fwd_l0 ? regs_of(jit_fwd_l0) : 0, jit_recv_l0 ? regs_of(jit_recv_l0) : 0);
      if (l0_spills(jit_fwd_l0)) jit_fwd_l0 = nullptr;
      if (l0_spills(jit_recv_l0)) jit_recv_l0 = nullptr;
    }
    static const int min_regs = int(env_int("TM_CONV_SPLIT_REGS", 0));
    const CUfunction one[3] = {f_fwd, f_recv, f_send};
    for (int p = 0; p < 3; ++p) split_auto[wm ? 1 : 0][p] = !gkw[p].empty() && regs_of(one[p]) >= min_regs;
    if (env_flag("TM_DEBUG") && f_recv) {
      fprintf(stderr, "conv: NVRTC kernels%s ready (%zu bytes of source), receiver K mode %d, %d channels per thread\n",
              wm ? " (materialised weights)" : "", src.size(), recv_kmode(wm), recv_cpt(wm));
      fprintf(stderr, "conv: forward %s (SB %d, %d coupling values, %zu shared bytes per block at J 1)\n",
              fwd_staged() ? "staged" : "previous generator", fwd_sb_eff(), fwd_nt(all_paths()), fwd_shmem(1));
      auto regs = [&](const std::string& name, CUfunction f, const std::vector<int>* sel, int p) {
        int l = 0;
        cuFuncGetAttribute(&l, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f);
        std::string s;
        if (sel)
          for (int ii : *sel) s += " " + std::to_string(ii);
        fprintf(stderr, "conv regs: %-16s %4d registers, %5d local bytes%s%s%s\n", name.c_str(), regs_of(f), l,
                sel ? " | paths" : "", s.c_str(), !sel && p >= 0 && split_auto[wm ? 1 : 0][p] ? " | split (auto)" : "");
      };
      for (int p = 0; p < 3; ++p) {
        regs(std::string(kname[p] + 5), one[p], nullptr, split_env() == 2 ? p : -1);
        for (size_t g = 0; g < gkw[p].size(); ++g)
          regs(std::string(kname[p] + 5) + "_g" + std::to_string(g), gkw[p][g], &grp[p][g], -1);
      }
      if (f_gh) regs("recv_gh_jit", f_gh, nullptr, -1);
      if (f_ga) regs("recv_ga_jit", f_ga, nullptr, -1);
      if (!wm && jit_fwd_tile) regs("fwd_tile_jit", jit_fwd_tile, nullptr, -1);
      if (!wm && jit_fwd_mixed) regs("fwd_mixed_jit", jit_fwd_mixed, nullptr, -1);
      if (!wm && jit_fwd_four) regs("fwd_four_jit", jit_fwd_four, nullptr, -1);
      if (!wm && jit_fwd_pair) regs("fwd_pair_jit", jit_fwd_pair, nullptr, -1);
      if (!wm && jit_fwd_pair_split) regs("fwd_pair_split", jit_fwd_pair_split, nullptr, -1);
      if (!wm && jit_fwd_l0) regs("fwd_l0_jit", jit_fwd_l0, nullptr, -1);
      if (!wm && jit_recv_l0) regs("recv_l0_jit", jit_recv_l0, nullptr, -1);
    }
  }
  // the alchemical receiver variant (gen_y00) of the default module's receivers: plain, per-edge dE/dH rows, atomic and
  // the split receiver groups, as that module has them. Without launch bounds where they spill under them, then the
  // previous generator; none (the generic receiver) where it does not compile.
  void build_alch(CudaEngineImpl& E, bool wm) {
    const int w = wm ? 1 : 0;
    alch_tried[w] = true;
    const char* en = std::getenv("TM_JIT");
    if (en && std::string(en) == "0") return;
    const bool s = gen_y00;
    gen_y00 = true;
    const int NY = int(E.values[0].cols);
    const bool want_gh = (wm ? jit_recv_gh_wm : jit_recv_gh) != nullptr;
    const bool want_ga = (wm ? jit_recv_ga_wm : jit_recv_ga) != nullptr;
    const std::string sfx = wm ? "_wm" : "";
    auto src_of = [&] {
      std::string src = gen_recv_src(NY, wm, true) +
                        (want_gh ? gen_recv_src(NY, wm, false, false, {}, "", true) : std::string()) +
                        (want_ga ? gen_recv_src(NY, wm, false, false, {}, "", false, true) : std::string());
      for (size_t g = 0; g < grp[1].size(); ++g) src += gen_recv_src(NY, wm, false, false, grp[1][g], "_g" + std::to_string(g));
      return src;
    };
    const std::string arch = nvrtc_architecture(E.device);
    const cuda_detail::NvrtcHeader header{"cuda_math.cuh", cuda_detail::cuda_math_source};
    auto load = [&](const std::vector<char>& cubin) {
      cudaFree(nullptr);
      bool ok = alch_mod[w].load(cubin.data()) == CUDA_SUCCESS &&
                cuModuleGetFunction(&alch_recv[w], alch_mod[w], ("conv_recv_jit" + sfx).c_str()) == CUDA_SUCCESS &&
                (!want_gh || cuModuleGetFunction(&alch_gh[w], alch_mod[w], ("conv_recv_gh_jit" + sfx).c_str()) == CUDA_SUCCESS) &&
                (!want_ga || cuModuleGetFunction(&alch_ga[w], alch_mod[w], ("conv_recv_ga_jit" + sfx).c_str()) == CUDA_SUCCESS);
      alch_grp[w].assign(grp[1].size(), nullptr);
      for (size_t g = 0; ok && g < grp[1].size(); ++g)
        ok = cuModuleGetFunction(&alch_grp[w][g], alch_mod[w], ("conv_recv_jit" + sfx + "_g" + std::to_string(g)).c_str()) ==
             CUDA_SUCCESS;
      if (!ok) {
        alch_recv[w] = alch_gh[w] = alch_ga[w] = nullptr;
        alch_grp[w].clear();
        alch_mod[w].reset();
      }
      return ok;
    };
    auto bad = [&] {
      const int need = recv_threads(wm);
      static const bool spill_ok = env_flag("TM_RECV_SPILL_OK");
      auto one = [&](CUfunction f, bool spill = true) {
        int l = 0, m = 0;
        const bool sp = f && spill && !spill_ok &&
                        cuFuncGetAttribute(&l, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f) == CUDA_SUCCESS && l > 0;
        return f && (sp ||
                     (cuFuncGetAttribute(&m, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f) == CUDA_SUCCESS && m < need));
      };
      const bool all = std::is_same_v<fp, float>;  // (fp64: spills of the plain receiver alone, as k_bad)
      bool b = one(alch_recv[w]) || one(alch_gh[w], all) || one(alch_ga[w], all);
      for (CUfunction f : alch_grp[w]) b = b || one(f);
      return b;
    };
    bool built = cuda_detail::compile_and_load(src_of(), "conv_recv.cu", arch, "receiver kernel", &header, load);
    if (built && recv_kmode(wm) && recv_k_bounds(wm) && bad()) {
      alch_k_nobounds[w] = true;
      built = cuda_detail::compile_and_load(src_of(), "conv_recv.cu", arch, "receiver kernel", &header, load);
    }
    if (built && recv_kmode(wm) && bad()) {
      alch_k_off[w] = true;
      built = cuda_detail::compile_and_load(src_of(), "conv_recv.cu", arch, "receiver kernel", &header, load);
    }
    if (built && ga_fixed(wm) && gx_spills(alch_ga[w])) gx_off[1][w] = true;
    if (env_flag("TM_DEBUG") && alch_recv[w]) {
      fprintf(stderr, "conv: alchemical receiver kernels%s ready, receiver K mode %d%s\n",
              wm ? " (materialised weights)" : "", recv_kmode(wm), alch_k_nobounds[w] ? " (no launch bounds)" : "");
      auto regs = [](const char* name, CUfunction f) {
        int r = 0, l = 0;
        cuFuncGetAttribute(&r, CU_FUNC_ATTRIBUTE_NUM_REGS, f);
        cuFuncGetAttribute(&l, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f);
        fprintf(stderr, "conv regs: %-16s %4d registers, %5d local bytes\n", name, r, l);
      };
      regs("recv_alch", alch_recv[w]);
      if (alch_gh[w]) regs("recv_gh_alch", alch_gh[w]);
      if (alch_ga[w]) regs("recv_ga_alch", alch_ga[w]);
    }
    gen_y00 = s;
  }
  cuda_detail::ConvSenderLaunch sender_launch(const CudaEngineImpl& E) const {
    return {sh_send(), sh_send_blk(), E.max_shared};
  }
  size_t sh_send_blk() const { return sizeof(fp) * (size_t(c.in_dim) + 2 * size_t(c.nT)); }
  size_t sh_send() const {
    return sizeof(fp) * (4 * (2 * size_t(c.nT) + size_t(c.n_ins) * 32) + 4 * size_t(c.nci) * 32);
  }
  // the receiver pass writes every column of every edge of a materialised edge value that only this conv
  // reads (Att block), so its gradient needs no zeroing (att)
  bool gw_full = false;
  // Per-edge spline location (TM_CONV_LOC, W3): before the forward pass, and once before the receiver and sender
  // passes, k_conv_loc writes every edge's row index and (t, 1/h) of the view into the engine's edge buffer
  // (E.loc_q/E.loc_t, sized by conv_loc_prepare), and the NVRTC passes read them instead of locating the spline
  // per edge (the sender species gather, the pair/segment record and the interval arithmetic). Same values, so
  // the results are bit-identical. Spline weights and NVRTC kernels only; {nullptr, nullptr}: locate in the kernel.
  bool loc_able(CudaEngineImpl& E) const {
    if (!conv_loc_env() || !spline_w(E) || !jit_fwd) return false;
    const auto* R = static_cast<const CudaRadial*>(E.val(in[2]).provider);  // row indices must fit int32
    return R->host.n_out > 0 && int64_t(R->table.n) / (4 * R->sp.n_out) < (int64_t(1) << 31);
  }
  // the locations (first, second) and, with TM_CONV_ORDER, the forward's records (order: [3] edge, sender, row
  // arrays and their (t, 1/h) in order_t)
  struct LocBufs {
    const void *first = nullptr, *second = nullptr;
    const int32_t* order = nullptr;
    const void* order_t = nullptr;
  };
  LocBufs loc_run(CudaEngineImpl& E, const int32_t* snd, const int32_t* sp_all) {
    if (!loc_able(E)) return {};
    const bool full = E.gv.n0 == 0 && E.gv.N == E.g.N;
    const int64_t e0 = full ? 0 : E.row_ptr_h[size_t(E.gv.n0)];
    const int64_t ne = (full ? E.g.E : E.row_ptr_h[size_t(E.gv.n0 + E.gv.N)]) - e0;
    if (ne <= 0 || int64_t(E.loc_q.n) < ne || int64_t(E.loc_t.n) < 2 * ne) return {};
    int32_t* q = E.loc_q.p - e0;
    fp2* t = reinterpret_cast<fp2*>(E.loc_t.p) - e0;
    const int64_t os = E.ord_n;
    // (the records hold int32 edge ids: views past them keep the list order)
    const bool ordered = conv_order_env() && E.ord && e0 + ne <= int64_t(INT32_MAX);
    int32_t* o = ordered ? E.ord - e0 : nullptr;
    fp2* ot = ordered ? reinterpret_cast<fp2*>(E.ord_t) - e0 : nullptr;
    static const bool once_env = (env_int("TM_FUSE", 7) & 4) != 0;  // (#760) once per call on the full view
    if (once_env && full && !E.geo_tiled) {
      auto& K = E.loc_key;
      const void* R = E.val(in[2]).provider;
      if (K.seq == E.loc_seq && K.R == R && K.snd == snd && K.sp == sp_all && K.q == E.loc_q.p) return {q, t, o, ot};
      K.seq = E.loc_seq;
      K.R = R;
      K.snd = snd;
      K.sp = sp_all;
      K.q = E.loc_q.p;
    } else {
      E.loc_key.seq = -1;  // (a view's locations overwrite the buffer)
    }
    k_conv_loc<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(E.gv.N, spl(E), E.gv.rows(), snd, sp_all,
                                                              E.gv.species.p, E.gv.r.p, q, t, o, os, ot);
    return {q, t, o, ot};
  }
  // #808: on SM100 a few hundred 128-channel rows already supply
  // enough parallelism. Extra splits repeat the per-row gradient loads.
  bool sm100 = false;
  // Count the padded edges the kernel actually scans. The measured dense
  // window covers complete binary fp32 spline graphs with automatic tuning.
  bool dense_binary(const CudaEngineImpl& E) const {
    return sizeof(fp) == 4 && auto_joint && !E.mixed && host.C == 128 && host.ins.size() == 10 &&
           host.ir_out.dim == 40 * host.C && E.single_schedules() && E.present.size() == 2 &&
           E.live() >= 80 * E.g.N && E.live() <= 128 * E.g.N && E.gv.N == E.g.N &&
           !E.halo.on && !E.alch && !E.repeated_weights && !E.active_tile_rows && !E.geo_tiled &&
           !E.checkpoint && conv_order_env() && conv_loc_env() && !std::getenv("TM_FWD_CPT") &&
           !std::getenv("TM_FWD_J") && !std::getenv("TM_FWD_JW") && !std::getenv("TM_FWD_STAGE");
  }
  bool small_reverse(const CudaEngineImpl& E) const {
    return sm100 && c.C == 128 && !E.halo.on && !E.alch &&
           E.g.N >= 3LL * E.n_sm && E.g.N <= 8LL * E.n_sm &&
           E.live() >= 32 * E.g.N && E.live() <= 96 * E.g.N;
  }
  // The two-plane fp64 kernels give each lane two channels.
  // Both start at row 0 and require the entire graph in a single view.
  bool medium_double(const CudaEngineImpl& E) const {
    if (!auto_double_pair) return false;
    const bool padded = E.g.N > 4LL * E.n_sm && E.g.N <= 8LL * E.n_sm && E.live() <= 128 * E.g.N;
    return E.g.N >= 3LL * E.n_sm && E.g.N < 24LL * E.n_sm &&
           E.single_schedules() && E.live() >= 32 * E.g.N && (E.live() <= 96 * E.g.N || padded) &&
           E.gv.N == E.g.N && !E.gv.n0 && !E.halo.on && !E.alch && !E.geo_tiled &&
           !E.active_tile_rows && !E.repeated_weights && !E.checkpoint;
  }
  bool mid_size(const CudaEngineImpl& E) const {
    // Use the whole graph for the forward split, including tile replays.
    // The atomic backward already requires the untiled view.
    return small_reverse(E) && E.live() <= 64 * E.g.N;
  }
  bool sm80_receiver = false, sm86_receiver = false, sm80_tiny = false, sm80_scaled = false;
  bool auto_joint = false, auto_ordered = false, auto_double_pair = false;
  bool sm100_cubic = false;
  static bool ampere_slab_graph(const CudaEngineImpl& E) {
    const auto n = E.g.N;
    if (n < 216 || n > 65536) return false;
    // Below 512 receivers only the single-species SM86 fp32 path is qualified.
    if (n < 512 && E.present.size() != 1) return false;
    // Only SM86 fp32 uses the smaller graphs. SM80 fp64 and SM86 mixed
    // retain the large-cell rule. The caller checks the architecture.
    if (n < 8192 && (E.sm80 || sizeof(fp) != 4 || E.mixed)) return false;
    // List order counts skin edges too. Small ASE cells can carry a wider neighbour shell.
    if (E.present.size() == 3) {
      const int limit = n < 1024 ? 116 : n < 4096 ? 104 : 100;
      return E.live() >= 64 * n && E.live() <= limit * n;
    }
    return E.present.size() == 1 && E.live() >= 32 * n && E.live() <= (n < 1024 ? 74 : 64) * n;
  }
  int slab_rows = 0;
  void prepare(CudaEngineImpl& E) override {
    if (auto* R = static_cast<CudaRadial*>(E.val(in[2]).provider)) {  // (per-view weights: the planner sizes them)
      const auto [lo, hi] = w_cols();
      rex_register(*R, lo, hi);
    }
    {
      const DValue& v = E.val(in[2]);
      int readers = 0;
      for (const auto& op : E.ops)
        for (int k : op->in) readers += k == in[2];
      std::vector<char> hit(size_t(std::max<int64_t>(v.cols, 0)), 0);
      bool ok = !v.provider && v.kind == Kind::Edge && readers == 1;
      for (const auto& I : host.ins)
        for (int64_t u = 0; ok && u < host.C; ++u) {
          const int64_t col = I.w_off + u;
          ok = col >= 0 && col < v.cols && !hit[size_t(col)];
          if (ok) hit[size_t(col)] = 1;
        }
      for (char h : hit) ok = ok && h;
      gw_full = ok;
    }
    const size_t sh_f = sh_fwd();
    const auto sender = sender_launch(E);
    const size_t sh_b = sender.slab_bytes;
    sender.check(sh_f);
    CK(cudaFuncSetAttribute(k_conv_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_f)));
    const bool wm = !spline_w(E);  // materialised weights: edge_mlp output or the exact radial MLP
    if (!wm && sizeof(fp) == 4 && mixed_receiver != E.mixed) {
      // set_mixed can switch precision even when compact tables are disabled.
      kept_src[0].clear();
      jit_tried = false;
    }
    if (!wm) {
      const bool rows = static_cast<const CudaRadial*>(E.val(in[2]).provider)->sp.bspline();
      if (bspl_jit != rows) {
        bspl_jit = rows;
        new_rows();
        alternatives.reset();
      }
    }
    if (!wm && lean_jit && !lean_possible(E)) {
      lean_off = true;
      new_rows();
    }
    if (!wm && sizeof(fp) == 8) {
      const auto& s = static_cast<const CudaRadial*>(E.val(in[2]).provider)->sp;
      const auto b = w_cols();
      const int packed = s.short_hi > s.short_lo && b.first >= s.short_lo && b.second <= s.short_hi
                             ? DSpline::record_bytes(s.short_lo) : 0;
      // The builder can reject rounded coefficients, switch to host
      // tables or retry with a different element set. A prefetched or
      // previously loaded module must always match the final representation.
      if (compact_cd_jit != packed) {
        compact_cd_jit = packed;
        new_rows();
      }
    }
    auto unpack = [&] {  // a module generated for rows that this table cannot give
      if (wm || !pack_jit || pack_build(E)) return;
      pack_off = true;
      new_rows();
    };
    unpack();
    if (wm && !jit_wm_tried && jit_materialised()) {
      jit_wm_tried = true;
      build_jit_recv(E, true);
    } else if (!wm && (!jit_tried || h16_jit != mx16_want(E))) {  // (mixed precision switched: the other rows)
      jit_tried = true;
      alch_tried[0] = false;
      build_jit_recv(E, false);
    }
    if (!wm && h16_jit) mx16_build(E);
    if ((wm ? jit_recv_gh_wm : jit_recv_gh) && E.val(in[0]).needs_grad)  // what the gh buffer holds per edge
      E.gh_cols = std::max<int64_t>(E.gh_cols, c.in_dim);
    {
      // the generic receiver gives each channel a thread (threads = C rounded up to a power of two); where such a
      // block cannot run on an SM (registers or shared memory: 1024 channels) it is halved, and each thread
      // then loops over channels u, u + B, ... (one pass, the same arithmetic, whenever the block covers C)
      auto sh_of = [&](int t) { return sizeof(fp) * size_t(E.values[0].cols + 1) * (t + 2 * (t / 32)); };
      auto fits = [&](int t) {
        const size_t sh = sh_of(t);
        bool ok = true;
        auto one = [&](auto kern) {
          if (sh > 48 * 1024 && cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh)) !=
                                    cudaSuccess) {
            cudaGetLastError();
            ok = false;
            return;
          }
          int nb = 0;
          if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, t, sh) != cudaSuccess) {
            cudaGetLastError();
            nb = 0;
          }
          ok = ok && nb > 0;
        };
        if (compact_cd_jit) {
          one(k_conv_bwd_recv<1, true>);
          one(k_conv_bwd_recv<2, true>);
          one(k_conv_bwd_recv<4, true>);
          one(k_conv_bwd_recv<8, true>);
        } else {
          one(k_conv_bwd_recv<1>);
          one(k_conv_bwd_recv<2>);
          one(k_conv_bwd_recv<4>);
          one(k_conv_bwd_recv<8>);
        }
        return ok;
      };
      gen_rthreads = threads;
      while (gen_rthreads > 32 && !fits(gen_rthreads)) gen_rthreads /= 2;
      if (gen_rthreads != threads && env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: generic receiver blocks of %d threads do not fit an SM: %d threads, %d channels each\n",
                threads, gen_rthreads, (c.C + gen_rthreads - 1) / gen_rthreads);
    }
    if (env_flag("TM_DEBUG")) {
      int nb_f = 0, nb_s = 0, nb_r = 0;
      const size_t sh_r = sizeof(fp) * size_t(E.values[0].cols + 1) * (gen_rthreads + 2 * (gen_rthreads / 32));
      const auto receiver = compact_cd_jit ? k_conv_bwd_recv<1, true> : k_conv_bwd_recv<1>;
      CK(cudaFuncSetAttribute(receiver, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_r)));
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_f, k_conv_fwd, 128, sh_f));
      if (sender.slabs_fit())
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_s, k_conv_bwd_send, 128, sh_b));
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_r, receiver, gen_rthreads, sh_r));
      fprintf(stderr,
              "conv: n_ins %d Q %zu nT %d groups %d C %d in_dim %lld out_dim %lld threads %d | smem fwd %zu send %zu recv %zu "
              "| blocks/SM fwd %d send %d recv %d\n",
              c.n_ins, size_t(host.ins.empty() ? 0 : [&] { size_t q = 0; for (auto& I : host.ins) q += I.cg.size(); return q; }()), c.nT, n_groups_fwd, c.C, (long long)c.in_dim, (long long)c.out_dim, threads, sh_f, sh_b, sh_r,
              nb_f, nb_s, nb_r);
    }
    if (sender.slabs_fit())
      CK(cudaFuncSetAttribute(k_conv_bwd_send, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_b)));
    if (sender.block_fits())
      CK(cudaFuncSetAttribute(k_conv_bwd_send_blk, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sender.block_bytes)));
    basis_prepare(E);
  }
  bool conv_columns(int64_t& lo, int64_t& hi, bool& high) const override {
    const auto bounds = w_cols();
    lo = bounds.first;
    hi = bounds.second;
    high = input_has_l();
    return true;
  }
  // the radial-weight columns the conv reads
  std::pair<int64_t, int64_t> w_cols() const {
    int64_t lo = INT64_MAX, hi = 0;
    for (const auto& I : host.ins) {
      lo = std::min<int64_t>(lo, I.w_off);
      hi = std::max<int64_t>(hi, I.w_off + host.C);
    }
    return {std::min(lo, hi), hi};
  }
  WSrc wsrc(CudaEngineImpl& E) {
    WSrc w;
    DValue& v = E.val(in[2]);
    if (!v.provider) {
      w.Wm = v.data.p;
      w.gWm = v.needs_grad ? v.grad.p : nullptr;
      w.wstride = v.cols;
      w.ovw = v.grad_overwrite ? 1 : 0;
    } else if (auto* R = static_cast<CudaRadial*>(v.provider); R->exact && R->lazy) {
      const auto [lo, hi] = w_cols();  // this view's weights of the conv's columns (TM_REX_VIEW)
      w = rex_view(E, *R, lo, hi);
    } else if (R->exact) {
      w.Wm = R->Wm.p;  // exact radial MLP: materialised weights and dW/dr
      w.dWm = R->dWm.p;
      w.wstride = R->host.n_out;
    }
    return w;
  }
  DSpline spl(CudaEngineImpl& E) { return E.val(in[2]).provider ? spline_of(E, in[2]) : DSpline{}; }
  // the weights come from spline tables (else from a materialised WSrc)
  bool spline_w(CudaEngineImpl& E) const {
    const void* p = E.val(in[2]).provider;
    return p && !static_cast<const CudaRadial*>(p)->exact;
  }
  // NVRTC kernels for materialised weights (O1); TM_JIT_WM=0 keeps the generic kernels for them (A/B)
  static bool jit_materialised() {
    static const bool on = env_on("TM_JIT_WM");
    return on;
  }
  CUfunction k_fwd(CudaEngineImpl& E) const {
    if (cg_fallback(E)) return nullptr;
    return spline_w(E) ? jit_fwd : jit_fwd_wm;
  }
  // the receiver kernels: plain, with per-edge dE/dH rows, atomic (the alchemical variant's in its context, gen_y00)
  CUfunction k_recv(CudaEngineImpl& E) const {
    if (cg_fallback(E)) return nullptr;
    const bool wm = !spline_w(E);
    return gen_y00 ? alch_recv[wm ? 1 : 0] : wm ? jit_recv_wm : jit_recv;
  }
  CUfunction k_recv_gh(CudaEngineImpl& E) const {
    if (cg_fallback(E)) return nullptr;
    const bool wm = !spline_w(E);
    return gen_y00 ? alch_gh[wm ? 1 : 0] : wm ? jit_recv_gh_wm : jit_recv_gh;
  }
  CUfunction k_recv_ga(CudaEngineImpl& E) const {
    if (cg_fallback(E)) return nullptr;
    const bool wm = !spline_w(E);
    return gen_y00 ? alch_ga[wm ? 1 : 0] : wm ? jit_recv_ga_wm : jit_recv_ga;
  }
  // the receiver pass writes per-edge dE/dH rows that the sender sums add up (TM_CONV_GHBUF): one receiver kernel,
  // the planner's buffer, no fused reverse-edge pass; rows: the view's receiver count
  bool gh_path(CudaEngineImpl& E, const DValue& Hv, bool fz, int64_t rows) const {
    return E.gh_active && k_recv_gh(E) && Hv.needs_grad && !fz && k_recv(E) && !split_on(E, 'r', rows);
  }
  // TM_ATT_ALIAS: dE/dR may share R's buffer (one [E, K] buffer less, ~10 KB per edge in fp64) when this conv
  // is R's only reader and writes every element of dE/dR (gw_full), and nothing reads R after its receiver pass:
  // materialised weights with no sender pass (H needs no gradient) or on the per-edge dE/dH path, whose sender
  // sums never read R, for the whole untiled graph.
  // Each R element is read by the receiver thread that then writes its gradient (a thread-exclusive column).
  // compute() calls this after the tiling, chunk and dE/dH buffer choices; backward() re-checks the path.
  bool alias_ok(CudaEngineImpl& E) const {
    const DValue& Wv = E.val(in[2]);
    if (!gw_full || Wv.provider || !Wv.needs_grad || spline_w(E)) return false;
    const DValue& Hv = E.val(in[0]);
    if (!Hv.needs_grad) return true;  // no sender pass at all (e.g. a first layer on the species embedding)
    // atomic dE/dH (the default): no sender pass either (compute() aliases only untiled, unhaloed calls, which
    // backward() runs on that path)
    // (fixed point: not for alchemical calls, whose variant decides at launch; they alias through the rows' test)
    if ((conv_atomic_env() || (!E.alch && ga_take(E))) && k_recv_ga(E) && k_recv(E) && !split_on(E, 'r', E.g.N))
      return true;
    if (!gh_path(E, Hv, false, E.g.N)) return false;
    if (E.row_ptr_h.size() != size_t(E.g.N + 1)) return false;
    int64_t ne = 0;  // the largest block of receiver rows the pass runs (as backward() forms them)
    if (!E.chunks.empty())
      for (const auto& ch : E.chunks)
        ne = std::max(ne, E.row_ptr_h[size_t(ch.n1)] - E.row_ptr_h[size_t(ch.n0)]);
    else
      ne = E.row_ptr_h[size_t(E.g.N)] - E.row_ptr_h[0];
    return E.gh_edge.n >= size_t(ne) * size_t(c.in_dim);
  }
  CUfunction k_send(CudaEngineImpl& E) const {
    if (cg_fallback(E)) return nullptr;
    return spline_w(E) ? jit_send : jit_send_wm;
  }
  // the kernels of a pass for this call: the split group kernels (TM_CONV_SPLIT) or the one kernel f
  std::vector<CUfunction> pass_kernels(CudaEngineImpl& E, char pass, CUfunction f) const {
    if (f && split_on(E, pass)) {
      const auto& g = pass == 'r' && gen_y00 ? alch_grp[spline_w(E) ? 0 : 1] : gk[spline_w(E) ? 0 : 1][pass_index(pass)];
      if (!g.empty()) return g;
    }
    return {f};
  }
  // where the forward and the receiver pass read H: graph-sized (NH rows, senders and their species as in the view),
  // or, when H is in host memory for this layer's backward (cuda_offload.cu), the tile's row cache with each edge's
  // sender remapped to its cache slot and the slots' species
  struct HIn {
    const fp* H;
    long long NH;
    const int32_t* snd;
    const int32_t* sp;
  };
  HIn h_in(CudaEngineImpl& E) const {
    if (E.h_bound == in[0]) return {E.h_buf, (long long)E.h_cap, E.h_snd_v, E.h_csp.p};
    return {E.val(in[0]).data.p, (long long)E.gv.NH, E.gv.sender.p, E.gv.species_all.p};
  }
  // Warps per (node, slab) of the NVRTC forward kernel (TM_FWD_J=1|2|4 forces it; W3 small systems): on small graphs
  // one warp per (node, slab) walking all its edges leaves most of the GPU idle, so J warps split the edges while the
  // graph's warps stay under TM_FWD_JW warps per SM. Chosen from the whole graph's node count, so tiled and
  // untiled calls and checkpoint replays use the same J; J > 1 sums each node's edges as J partial sums.
  int fwd_split(const CudaEngineImpl& E, int cpt) const {
    static const int force = int(env_int("TM_FWD_J", 0));
    // default warps per SM: fp32 40, fp64 32
    static const int per_sm = [] {
      const char* v = std::getenv("TM_FWD_JW");
      return v ? std::max(1, std::atoi(v)) : (sizeof(fp) == 4 ? 40 : 32);
    }();
    if (force == 1 || force == 2 || force == 4) return force;
    const int64_t w = E.g.N * ((c.C + 32 * cpt - 1) / (32 * cpt));
    int J = 1;
    while (J < 4 && w * J * 2 <= int64_t(E.n_sm) * per_sm) J *= 2;  // w * J stays within per_sm warps per SM
    return J;
  }
  struct Alternatives {
    cuda_detail::DriverModule module;
    CUfunction kernel[Schedule::Four + 1] = {};
  };
  std::unique_ptr<Alternatives> alternatives;
  bool can_tune = false;

  // An independent module leaves the normal kernels, including any
  // register-pressure retries, untouched on all shapes and precisions.
  void prepare_forward_choices(CudaEngineImpl& E) override {
    if (!can_tune || !jit_fwd || !spline_w(E) || alternatives || h16_jit || split_on(E, 'f')) return;
    auto choices = std::make_unique<Alternatives>();
    std::ostringstream prelude;
    gen_prelude(prelude, 16, 16, false);
    const auto source = prelude.str() + gen_fwd_kernel(16, false, {}, "_grid") +
                        gen_fwd_kernel(16, false, {}, "_slab", true, false, true) +
                        gen_fwd_kernel(16, false, {}, "_reuse", true, false, true) +
                        gen_fwd_kernel(16, false, {}, "_pair", true, true) +
                        gen_fwd_kernel(16, false, {}, "_four", true, true, true);
    const cuda_detail::NvrtcHeader header{"cuda_math.cuh", cuda_detail::cuda_math_source};
    auto load = [&](const std::vector<char>& cubin) {
      if (choices->module.load(cubin.data()) != CUDA_SUCCESS) return false;
      auto find = [&](const char* name) -> CUfunction {
        CUfunction f = nullptr;
        int local = 0, threads = 0;
        if (cuModuleGetFunction(&f, choices->module, name) != CUDA_SUCCESS ||
            cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f) != CUDA_SUCCESS || local ||
            cuFuncGetAttribute(&threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f) != CUDA_SUCCESS ||
            threads < 128) return nullptr;
        return f;
      };
      auto* k = choices->kernel;
      k[Schedule::Linear] = find("conv_fwd_jit_grid");
      k[Schedule::Slab] = find("conv_fwd_jit_slab");
      if (!k[Schedule::Slab]) k[Schedule::Slab] = k[Schedule::Linear];
      k[Schedule::Reuse] = find("conv_fwd_jit_reuse");
      k[Schedule::Pair] = find("conv_fwd_jit_pair");
      k[Schedule::Four] = find("conv_fwd_jit_four");
      return true;
    };
    cuda_detail::compile_and_load(source, "conv_choices.cu", nvrtc_architecture(E.device),
                                  "forward alternatives", &header, load);
    alternatives = std::move(choices);
  }

  bool launch_calibrated(CudaEngineImpl& E, void** args, int& J) const {
    auto& s = E.fwd_schedule;
    if (!alternatives || !can_tune || cg_fallback(E) || E.mixed || E.tf32 || E.halo.on || E.alch ||
        E.active_tile_rows || E.geo_tiled || E.checkpoint || E.repeated_weights || E.gv.n0 != 0 ||
        E.gv.N != E.g.N || !spline_w(E) || split_on(E, 'f')) return false;
    const int mode = s.select(E);
    if (mode > Schedule::Four) return false;  // basis and compact use the normal forward dispatch
    const CUfunction f = alternatives->kernel[mode];
    if (!f) return false;
    const auto n = E.g.N;
    dim3 grid(static_cast<unsigned>(n));  // four warps per block, four channel groups per node
    unsigned shared = 0;
    J = 1;
    if (mode == Schedule::Slab) grid = dim3(32, 4, unsigned((n + 127) / 128));
    if (mode == Schedule::Reuse) grid = dim3(64, 8, unsigned((n + 511) / 512));
    if (mode == Schedule::Pair) grid = dim3(unsigned((n + 1) / 2));
    if (mode == Schedule::Four) {
      grid = dim3(unsigned(n * 2));
      J = 4;
      shared = 4 * 2 * 40 * 32 * sizeof(fp);
    }
    if (cuLaunchKernel(f, grid.x, grid.y, grid.z, 128, 1, 1, shared, E.stream, args, nullptr) != CUDA_SUCCESS)
      throw cuda_detail::RuntimeError("NVRTC calibrated forward kernel launch failed");
    s.applied_epoch = E.graph_epoch;
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "conv: calibrated fp32 forward, mode=%d, N=%lld\n", mode, (long long)n);
    return true;
  }
  bool halo_delegate() const override { return true; }
  // A domain's single tile of owned rows (owned_view) as an untiled graph of those rows, for the length of one
  // pass: the kernels chosen for whole graphs then run on it. H keeps its own row count (gv.NH, ghosts included).
  struct WholeView {
    CudaEngineImpl& E;
    const bool on;
    const int64_t N = E.g.N, rows = E.active_tile_rows;
    const bool geo = E.geo_tiled, y = E.y_tiled;
    std::vector<CudaEngineImpl::TSeg> segs;
    std::vector<int64_t> elem;
    explicit WholeView(CudaEngineImpl& e)
        : E(e), on(conv_atomic_env() && e.owned_view() && e.gv.n0 == 0 && e.gv.N == e.active_tile_rows) {
      if (!on) return;
      elem = E.gv.elem_ptr_h;
      E.gv.elem_ptr_h.resize(size_t(E.n_elements) + 1);  // (the ghosts' ranges are empty in this view)
      segs.swap(E.tsegs);
      E.g.N = E.gv.N;
      E.active_tile_rows = 0;
      E.geo_tiled = E.y_tiled = E.halo.on = false;
      E.whole_view = true;
    }
    ~WholeView() {
      if (!on) return;
      E.whole_view = false;
      E.halo.on = true;
      E.geo_tiled = geo;
      E.y_tiled = y;
      E.active_tile_rows = rows;
      E.g.N = N;
      segs.swap(E.tsegs);
      E.gv.elem_ptr_h.swap(elem);
    }
    WholeView(const WholeView&) = delete;
    WholeView& operator=(const WholeView&) = delete;
  };
  // the backward of such a view adds dE/dH in its receiver pass: no per-edge rows (conv_whole_all)
  bool whole_planned(CudaEngineImpl& E) { return atomic_planned(E, E.active_tile_rows); }
  bool atomic_planned(CudaEngineImpl& E, int64_t rows) {
    return conv_atomic_env() && conv_fuse_env() != 1 && k_recv_ga(E) && k_recv(E) && !split_on(E, 'r', rows);
  }
  // and so does the backward of tiles of so many rows (CudaEngineImpl::tiles_atomic)
  bool tiles_planned(CudaEngineImpl& E, int64_t rows) { return atomic_planned(E, rows) && !other_pitch(E); }
  // fp64 tables whose physical pitch the paired receivers of SM100 cannot read
  bool other_pitch(CudaEngineImpl& E) {
    if constexpr (sizeof(fp) == 8) {
      if (sm100 && spline_w(E) && paired_planes()) {
        const DSpline table = spl(E);
        return !table.paired_layout() && !table.bspline();
      }
    }
    return false;
  }
  // no pass of this conv gathers over the senders' lists: H needs no gradient or the receiver pass adds it
  // (backward()'s test for an untiled call), and the weights come from the spline tables
  bool rows_only(CudaEngineImpl& E, int64_t N) {
    if (!spline_w(E) || cg_fallback(E) || conv_fuse_env() == 1) return false;
    if constexpr (sizeof(fp) == 8)
      if (paired_planes() && !spl(E).paired_layout() && !spl(E).bspline()) return false;
    return !E.val(in[0]).needs_grad || (k_recv_ga(E) && k_recv(E) && !split_on(E, 'r', N));
  }
  // Blocks of receivers (COp::block_rows): the kernels that take the edges of a range of rows from shifted row pointers.
  // The receiver pass must add dE/dH itself, as a pass over the senders reads the gradient of all rows.
  bool blocks_ok(CudaEngineImpl& E, bool grads) override {
    if (!input_has_l() || !spline_w(E) || !k_fwd(E) || E.halo.on || E.alch || E.repeated_weights ||
        E.fwd_schedule.enabled())
      return false;
    return !grads || (E.val(in[0]).needs_grad && ga_take(E) && rows_only(E, E.g.N));
  }
  // (not the fixed-point sums of dE/dH, which one pass over all rows rounds once)
  bool blocks_apart(CudaEngineImpl& E) override { return !ga_fixed(!spline_w(E)); }
  // run(rows) for the whole view, or for each block with the kernels' row arguments moved to it (Y: its harmonics)
  template <class Run>
  void each_block(CudaEngineImpl& E, long long& Nn, RowRange& row, const void*& species, const void*& Y, bool bwd,
                  Run&& run) {
    if (!block_rows) return run();
    for (int64_t r0 = block_last ? block_at : 0; r0 < (block_last ? block_at + 1 : E.gv.N); r0 += block_rows) {
      const int64_t r1 = std::min<int64_t>(E.gv.N, r0 + block_rows);
      if (bwd) block_with->backward_rows(E, r0, r1);
      Nn = r1 - r0;
      row = E.gv.rows();
      row.begin += r0;
      row.end += r0;
      species = E.gv.species.p + r0;
      if (E.sph_rows) {
        if (!bwd || !block_last) E.sph_block(r0, r1);  // (else the forward of this block has just made them)
        Y = E.val(in[1]).data.p;
      }
      run();
      if (!bwd) block_with->forward_rows(E, r0, r1);
    }
  }
  // The plan expected the basis path in blocks (work_rows), where the linear makes the products and this op's output has no
  // memory, but the call cannot take that path: the output and its gradient get buffers of their own
  void out_room(CudaEngineImpl& E) {
    DValue& O = E.val(out);
    const size_t n = size_t(E.gv.N * O.width());
    if (!O.data.p) {
      O.data.ensure(n);
      E.stale_graph();
    }
    if (E.last_grads && O.needs_grad && !O.grad.p) O.grad.ensure(n);  // (zeroed at the backward's start, as every such buffer)
  }
  [[noreturn]] static void not_blocked(const char* pass) {
    throw std::logic_error(std::string("conv: the plan runs this ") + pass +
                           " in blocks of receivers, but its kernels cannot; set TM_CONV_BLOCKS=0 and report this");
  }
  void forward(CudaEngineImpl& E) override {
    const WholeView whole(E);
    // TM_HALO_OVERLAP: the engine left this layer's exchange of H to this op (hx_now)
    const bool hx = E.hx_now;
    E.hx_now = false;
    if (E.gv.N == 0) {
      if (hx) E.halo_exchange(in[0], false);
      return;
    }
    if (basis_forward(E, hx)) return;  // TM_CONV_BASIS
    if (work_rows) out_room(E);
    if (work_rows || !block_rows) E.sph_all();
    const DValue& Yv = E.val(in[1]);
    const HIn hi = h_in(E);
    CUfunction kf = k_fwd(E);
    // the interior rows (no ghost sender) run while the ghost rows arrive: the whole graph, the NVRTC kernels, H in
    // place (not the host offload's row cache); otherwise the exchange first, as without the overlap
    const bool ov = hx && kf && E.gv.n0 == 0 && E.gv.N == E.g.N && hi.H == E.val(in[0]).data.p && E.g.n_interior >= 0;
    if (hx && !ov) E.halo_exchange(in[0], false);
    if (block_rows && (!kf || ov || E.fwd_schedule.enabled())) not_blocked("forward");
    if (kf) {
      long long Nn = E.gv.N, NHn = hi.NH, n_beg = 0;
      int Ci = int(c.C);
      DSpline sp = spl(E);
      if constexpr (sizeof(fp) == sizeof(float))
        if (pack_jit) sp.mxt = pack_buf.p + pack_stride(w_cols().second - w_cols().first);
      WSrc ws = wsrc(E);
      RowRange a_row = E.gv.rows(); const void* a_snd = hi.snd; const void* a_sp = hi.sp;
      const void* a_spr = E.gv.species.p;
      const void* a_r = E.gv.r.p; const void* a_Y = Yv.data.p; const void* a_H = hi.H;
      void* a_O = E.val(out).data.p;
      const auto loc = loc_run(E, hi.snd, hi.sp);  // (senders' species and r only: no ghost features)
      const void* a_lq = loc.first; const void* a_lt = loc.second; const void* a_lp = nullptr;
      const bool l0 = l0_fwd_on(E);  // the scalar-input kernel (TM_CONV_L0): one warp per (node, channel group)
      if (loc.order && !l0) {  // (TM_CONV_ORDER) positions in row order: senders and locations by position, Y by lp
        const int64_t os = E.ord_n;
        a_lp = loc.order;
        a_snd = loc.order + os;
        a_lq = loc.order + 2 * os;
        a_lt = loc.order_t;
      }
      if (l0 && l0_calls[0]++ == 0 && env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: scalar-input forward kernel in use (%d channels per lane)\n", l0_cpt());
      int Ji;
      void* args[] = {&Nn, &NHn, &Ci, &sp, &ws, &a_row, &a_snd, &a_sp, &a_spr, &a_r, &a_Y, &a_H, &a_O, &a_lq, &a_lt, &Ji,
                      &n_beg, &a_lp};
      if (E.fwd_schedule.enabled() && a_lp && a_lq && !l0 && launch_calibrated(E, args, Ji)) return;
      // Use whole-graph size across tile replays. For the four-warp
      // schedule, size the reduction for both channels in each lane.
      static const bool auto_split = !std::getenv("TM_FWD_J") && !std::getenv("TM_FWD_JW");
      const bool mid = auto_split && mid_size(E) && !l0 && spline_w(E) && input_has_l() && conv_atomic_env();
      // One block per row shares the ordered lookups across four warps.
      // With more rows the two-channel kernel amortises the same loads
      // across pairs of channels without any block barriers.
      // A padded row can still use its ordered locations up to one edge
      // per thread in a 128-thread block. Keep the existing tile window.
      const bool padded = E.g.N > 4LL * E.n_sm && E.g.N < 1024 && E.live() <= 128 * E.g.N;
      const bool ordered_view = auto_ordered && a_lp && !l0 && spline_w(E) && !E.halo.on && !E.alch &&
                                !E.geo_tiled && !E.active_tile_rows && !E.repeated_weights && !E.checkpoint &&
                                E.gv.N == E.g.N && E.single_schedules() && E.g.N < 24LL * E.n_sm &&
                                E.live() >= 32 * E.g.N && (E.live() <= row_limit(E) * E.g.N || padded) && !split_on(E, 'f');
      const bool ordered_tile = ordered_view && jit_fwd_tile &&
                                ((E.g.N > 2LL * E.n_sm && E.g.N <= 4LL * E.n_sm) ||
                                 (E.g.N > 6LL * E.n_sm && E.g.N <= 8LL * E.n_sm && E.live() <= 64 * E.g.N));
      if (ordered_tile) {
        Ji = 1;
        if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM100 shared ordered forward, N=%lld\n", Nn);
        each_block(E, Nn, a_row, a_spr, a_Y, false, [&] {
          if (cuLaunchKernel(jit_fwd_tile, unsigned(Nn), 1, 1, 128, 1, 1, 0, E.stream, args, nullptr) != CUDA_SUCCESS)
            throw cuda_detail::RuntimeError("ordered forward tile launch failed");
        });
        return;
      }
      const bool ordered_mid = ordered_view && E.g.N > 4LL * E.n_sm && (E.mixed ? jit_fwd_mixed : jit_fwd_pair);
      // The existing four-warp split covers the same range on views
      // that cannot use ordered pairs.
      const bool four = mid && !ordered_mid && sizeof(fp) == 4 && E.g.N > 4LL * E.n_sm &&
                        E.g.N <= 6LL * E.n_sm && host.ir_out.dim / host.C == 40 &&
                        pair_eligible() && ordered_pair() && a_lp && !split_on(E, 'f') &&
                        (E.mixed ? h16_jit : jit_fwd_four != nullptr);
      // With three to four receivers per SM the ordered mixed kernel
      // avoids staging two copies of the coupling rows. Use it only for
      // the aligned 1794-column density table and a complete order buffer.
      const bool mid_mixed = mid && E.mixed && h16_jit && E.g.N <= 4LL * E.n_sm &&
                             mx16_nout == 1794 && host.ins.size() == 10 && jit_fwd_mixed &&
                             ordered_pair() && mixed_full_rows() && a_lp && !split_on(E, 'f');
      const bool staged_pair = !four && !mid_mixed && !ordered_mid && mid && E.mixed && h16_jit;
      CUfunction wide = E.mixed && !staged_pair ? jit_fwd_mixed : jit_fwd_pair;
      // At three to four rows per SM, pair fp32 columns only if the
      // ordered kernel can skip the indirect spline lookup. Keep J = 1.
      const bool mid_pair = mid && (sizeof(fp) == 8 || (!E.mixed && E.g.N <= 4LL * E.n_sm && ordered_pair() && a_lp));
      // Past the four-warp window, give each ordered channel pair one warp.
      // This also avoids a two-way neighbour reduction at 8–10 rows per SM.
      const bool medium_pair = ordered_mid || (wide && auto_split && !E.mixed && ordered_pair() && a_lp &&
                               E.g.N > 6LL * E.n_sm && E.g.N < 24LL * E.n_sm &&
                               ((E.live() >= 32 * E.g.N && E.live() <= 64 * E.g.N) ||
                                (sm100 && E.g.N <= 12LL * E.n_sm && dense_binary(E))) &&
                               !E.active_tile_rows && !E.repeated_weights && conv_atomic_env());
      // A missing order buffer (workspace, indexing limit) needs the generic kernel.
      const bool double_pair = medium_double(E);
      const bool plane_layout = sizeof(fp) != 8 || !paired_planes() || sp.paired_layout() || sp.bspline();
      const bool paired = !l0 && wide && plane_layout && spline_w(E) && !E.halo.on && !E.alch && (staged_pair || !ordered_pair() || a_lp) &&
                          (staged_pair || mid_pair || mid_mixed || medium_pair || double_pair ||
                           (E.g.N >= 24LL * E.n_sm && fwd_split(E, 2) == 1)) &&
                          !split_on(E, 'f');
      // Two warps can share a dense slab while there are still too few
      // independent rows. Do not dispatch a fixed split if it cannot fit.
      const bool pair_split = paired && double_pair && jit_fwd_pair_split && E.max_shared >= 64 * 1024 &&
                              E.g.N > 4LL * E.n_sm && E.g.N <= 8LL * E.n_sm && E.live() > 64 * E.g.N;
      // The ordinary mixed kernel already handles two channels per lane.
      if (four && !E.mixed) kf = jit_fwd_four;
      else if (paired) {
        kf = pair_split ? jit_fwd_pair_split : wide;
        if (pair_split && env_flag("TM_DEBUG"))
          fprintf(stderr, "conv: SM100 split fp64 pair, N=%lld\n", (long long)E.g.N);
        if (double_pair && env_flag("TM_DEBUG"))
          fprintf(stderr, "conv: SM100 medium paired fp64 forward, N=%lld\n", (long long)E.g.N);
        if (medium_pair && !E.mixed && env_flag("TM_DEBUG"))
          fprintf(stderr, "conv: SM100 medium paired fp32 forward, N=%lld\n", (long long)E.g.N);
        if (E.mixed && !staged_pair && ordered_pair() && mixed_full_rows() && env_flag("TM_DEBUG"))
          fprintf(stderr, "conv: SM100 ordered mixed forward with fp32 coefficients\n");
      }
      // One channel per lane doubles the number of independent warps on small graphs.
      // Keep the default kernel for other graph shapes and explicit tuning.
      const bool tiny = jit_fwd_tiny && !l0 && !paired && !four && E.mixed && spline_w(E) &&
                        E.g.N >= 48 && E.g.N <= 96 && E.gv.N == E.g.N && !E.halo.on && !E.alch && !E.active_tile_rows &&
                        !E.geo_tiled && !E.repeated_weights && !E.checkpoint && !split_on(E, 'f') &&
                        E.live() >= 32 * E.g.N && E.live() <= 64 * E.g.N;
      if (tiny) {
        kf = jit_fwd_tiny;
        if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM80 small mixed forward, one channel per lane\n");
      }
      // On populated SM80 rows reuse w*h across angular outputs. Keep
      // very short rows and split views on the original reduction.
      // Recheck at launch when a model changes size or density.
      const bool slices = jit_fwd_short && sm80_scaled && !l0 && !paired && !four && !tiny &&
                          a_lp && a_lq && a_lt && spline_w(E) && sp.table && E.single_schedules() &&
                          E.gv.n0 == 0 && E.gv.N == E.g.N && E.live() >= 32 * Nn && E.live() <= 96 * Nn &&
                          !E.halo.on && !E.alch && !E.checkpoint && !E.active_tile_rows && !E.geo_tiled &&
                          !E.y_tiled && !E.repeated_weights && !E.fwd_schedule.enabled() && !split_on(E, 'f');
      if (slices && E.mixed && h16_jit && Nn >= 192 && Nn <= 512 && E.live() <= 64 * Nn) {
        Ji = 1;
        each_block(E, Nn, a_row, a_spr, a_Y, false, [&] {
          if (cuLaunchKernel(jit_fwd_short, unsigned((Nn + 3) / 4), 4, 1, 128, 1, 1, 0, E.stream, args, nullptr) != CUDA_SUCCESS)
            throw cuda_detail::RuntimeError("NVRTC short mixed forward kernel launch failed");
        });
        if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM80 full-warp forward, N=%lld\n", Nn);
        return;
      }
      const bool short_scaled = jit_fwd_scaled && short_mixed(E);
      if (jit_fwd_scaled && !l0 && !paired && !four && !tiny && spline_w(E) &&
          E.single_schedules() && E.gv.n0 == 0 && E.gv.N == E.g.N && (short_scaled || E.g.N >= 4LL * E.n_sm) &&
          E.live() >= 32 * E.g.N && E.live() <= 128 * E.g.N && !E.halo.on && !E.alch && !E.checkpoint &&
          !E.active_tile_rows && !E.geo_tiled && !E.repeated_weights && !split_on(E, 'f')) {
        kf = jit_fwd_scaled;
        if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM80 scaled forward, N=%lld\n", (long long)E.g.N);
        if (jit_fwd_trim && a_lp) {
          // k_conv_loc may keep the input order for any row whose
          // spline indices exceed the 24-bit sort key. The row length
          // check in the kernel handles the independent degree limit.
          const auto* R = static_cast<const CudaRadial*>(E.val(in[2]).provider);
          if (R->table.n / (4 * R->sp.n_out) < 0xffffffu) {
            kf = jit_fwd_trim;
            if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM80 trimmed forward, N=%lld\n", (long long)E.g.N);
          }
        }
      }
      const int cpt = tiny ? 1 : l0 ? l0_cpt() : (four || paired) ? 2 : fwd_cpt();
      Ji = four ? 4 : pair_split ? 2 : (mid || (paired && (medium_pair || double_pair))) ? 1 : fwd_split(E, cpt);
      // The two-channel mixed kernel launches 2N blocks at J=4. Once
      // this exceeds three blocks per SM, J=2 gives one block per row.
      if (auto_split && !l0 && !paired && !four && cpt == 2 && Ji == 4 && E.sm100 &&
          2 * Nn > 3LL * E.n_sm && short_sm100_rows(E) && short_basis_graph(E) &&
          host.ins.size() == 10 && kf == jit_fwd && !split_on(E, 'f') && spline_w(E) &&
          !std::getenv("TM_FWD_CPT") && !std::getenv("TM_FWD_STAGE")) {
        Ji = 2;
        if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: short SM100 forward, J=2, N=%lld\n", Nn);
      }
      if (short_scaled && (kf == jit_fwd_scaled || (jit_fwd_trim && kf == jit_fwd_trim))) {
        Ji = 4;
        if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM80 short mixed forward, J=4, N=%lld\n", (long long)E.g.N);
      }
      // A few hundred rows leave the last wave of SM80 warps underfilled.
      // Preserve the original order for deterministic calls and tuning overrides.
      if (E.sm80 && auto_split && !E.mixed && !l0 && conv_atomic_env() && !E.halo.on && !E.alch &&
          !E.active_tile_rows && !E.repeated_weights && !E.checkpoint && E.g.N <= 768 && c.C == 128 &&
          spline_w(E) && input_has_l() && !split_on(E, 'f') && !std::getenv("TM_FWD_CPT") &&
          !std::getenv("TM_FWD_STAGE") && !std::getenv("TM_CONV_SPLIT")) {
        if (sizeof(fp) == 8 && E.g.N > 4LL * E.n_sm && Ji == 1) Ji = 2;
        if (sizeof(fp) == 4 && E.g.N >= 320) Ji = 4;
      }
      if (slices && !E.mixed && !h16_jit && kf == jit_fwd && cpt == 1 && (Ji == 2 || Ji == 4) &&
          Nn >= 128 && Nn < 4LL * E.n_sm) {
        kf = jit_fwd_short;
        if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM80 split forward, N=%lld, J=%d\n", Nn, Ji);
      }
      if (jit_fwd_md && kf == jit_fwd_trim && sm80_scaled && !l0 && !paired && !four && !tiny &&
          Ji == 1 && cpt == 1 && E.sm80 && !E.mixed && !h16_jit && a_lp && a_lq && a_lt && E.single_schedules() &&
          E.gv.n0 == 0 && E.gv.N == E.g.N && Nn >= 4096 && Nn <= 65536 && E.live() >= 32 * Nn &&
          E.live() <= 128 * Nn && !E.halo.on && !E.alch && !E.checkpoint && !E.active_tile_rows &&
          !E.geo_tiled && !E.y_tiled && !E.repeated_weights && !E.fwd_schedule.enabled() && !split_on(E, 'f')) {
        each_block(E, Nn, a_row, a_spr, a_Y, false, [&] {
          if (cuLaunchKernel(jit_fwd_md, 32, 4, unsigned((Nn + 127) / 128), 128, 1, 1, 0, E.stream, args, nullptr)
              != CUDA_SUCCESS)
            throw cuda_detail::RuntimeError("SM80 MD forward kernel launch failed");
        });
        if (env_flag("TM_DEBUG"))
          fprintf(stderr, "conv: SM80 MD forward, N=%lld\n", Nn);
        return;
      }
      // (the staged kernels' coupling rows, the J > 1 sums; the scalar-input kernel is not staged: its J > 1 sums only)
      auto shared_bytes = [&](int warps) -> size_t {
        if (l0 || four || tiny)
          return warps > 1 ? size_t(4 * cpt) * (host.ir_out.dim / c.C) * 32 * sizeof(fp) : 0;
        if (pair_split) {
          const size_t partials = size_t(2 * cpt) * (host.ir_out.dim / c.C) * 32 * sizeof(fp);
          return std::max(partials, fwd_shmem(1, false, true));
        }
        return fwd_shmem(warps, paired && staged_pair, paired && sizeof(fp) == 8);
      };
      size_t shb = shared_bytes(Ji);
      // All split sizes reserve sums for four warps. At three fp64
      // channels per lane and 40 outputs that takes 120 KiB. A single
      // warp needs only the staged rows and has no reduction buffer.
      if (Ji > 1 && shb > E.max_shared) {
        if (env_flag("TM_DEBUG"))
          fprintf(stderr, "conv: forward split needs %zu shared bytes, using one warp per slab\n", shb);
        Ji = 1;
        shb = shared_bytes(Ji);
      }
      const std::vector<CUfunction> kfs = l0 ? std::vector<CUfunction>{jit_fwd_l0} : pass_kernels(E, 'f', kf);
      // rows [r0, r1); the last block's spare warps may compute rows past r1 (before N): a later range overwrites them
      auto launch = [&](int64_t r0, int64_t r1) {
        n_beg = r0;
        const long long warps = (r1 - r0) * ((c.C + 32 * cpt - 1) / (32 * cpt)) * Ji;
        if (warps <= 0) return;
        dim3 grid(unsigned((warps + 3) / 4));
        // Four warps per block cover four receivers in the same channel slab.
        // The J=1 kernel drops spare warps in the last tile.
        // Seven 128-row tiles already pay for slab ordering on dense A100 graphs.
        const int slab_min = sizeof(fp) != 4 || E.mixed ? 2048 :
                             E.sm80 && r1 < 1024 && dense_binary(E) ? 896 : 1024;
        const bool slab_size = E.sm80 ? r1 >= slab_min && r1 <= 32768
            : ampere_slab_graph(E);
        const bool reuse = jit_fwd_reuse && a_lq && kfs.size() == 1;
        if (slab_rows && slab_size && Ji == 1 && (E.mixed ? reuse : cpt == 1) && !l0 && spline_w(E) && a_lp &&
            !E.halo.on && !E.alch && !E.active_tile_rows && !E.geo_tiled && !E.checkpoint && !E.repeated_weights &&
            r0 == 0 && r1 == E.g.N && !split_on(E, 'f')) {
          const int rows = E.sm80 && sizeof(fp) == 8 && ampere_slab_graph(E) ? 2048 : slab_rows;
          grid = dim3(rows / 4, 4, unsigned((r1 + rows - 1) / rows));
          if (env_flag("TM_DEBUG"))
            fprintf(stderr, "conv: %s slab grid, N=%lld, rows=%d\n", E.sm80 ? "SM80" : "SM86", (long long)r1, rows);
        }
        for (CUfunction f : kfs) {
          if (grid.y == 4 && reuse) {
            f = jit_fwd_reuse;
            grid = dim3(slab_rows / 8, 8, grid.z);
            if (env_flag("TM_DEBUG"))
              fprintf(stderr, "conv: SM86 spline row reuse, N=%lld, channels=16\n", (long long)r1);
          }
          if (shb > 48 * 1024) cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(shb));
          if (cuLaunchKernel(f, grid.x, grid.y, grid.z, 128, 1, 1, shb, E.stream, args, nullptr) != CUDA_SUCCESS)
            throw cuda_detail::RuntimeError("NVRTC forward kernel launch failed");
        }
      };
      if (ov) {
        const int64_t nI = E.g.n_interior;
        E.halo_exchange(in[0], false, [&] { launch(0, nI); });
        launch(nI, E.gv.N);
        ++E.hx_calls[0];
      } else {
        each_block(E, Nn, a_row, a_spr, a_Y, false, [&] { launch(0, Nn); });
      }
      return;
    }
    k_conv_fwd<<<unsigned(E.gv.N * c.slabs), 128, sh_fwd(), E.stream>>>(
        E.gv.N, hi.NH, c, spl(E), wsrc(E), E.gv.rows(), hi.snd, hi.sp, E.gv.species.p,
        E.gv.r.p, Yv.data.p, int(Yv.cols), hi.H, E.val(out).data.p);
  }
  // Fused sender pass (opt-in with TM_CONV_FUSE=1): spline weights that do not depend on the edge
  // direction, the whole graph (untiled, no tile view), dE/dH wanted. Whether the graph is symmetric is decided
  // on the device (symf); without it the receiver kernel skips the extra work and the sender kernel runs.
  bool fused_ok(CudaEngineImpl& E, const DValue& Hv) {
    // opt-in (TM_CONV_FUSE=1): with two channels per receiver thread (C = 128) the extra registers make the
    // receiver pass slower than the two passes it replaces, and with three (C = 96) it is not faster.
    if (conv_fuse_env() != 1 || cg_fallback(E)) return false;
    if (E.alch) return false;  // alchemical edge weights scale Y per edge: an edge and its reverse can differ
    if (!jit_recv_fused || !Hv.needs_grad || !spline_w(E)) return false;
    if (E.gv.n0 != 0 || E.gv.N != E.g.N || E.gv.NH != E.g.N || E.geo_tiled || !E.g.receiver.p || !E.g.vec.p) return false;
    if (pair_sym < 0) {
      const auto& R = static_cast<const CudaRadial*>(E.val(in[2]).provider)->host;
      pair_sym = 1;
      for (int a = 0; a < R.n_el; ++a)
        for (int b = 0; b < R.n_el; ++b)
          if (R.pair_table[size_t(a) * R.n_el + b] != R.pair_table[size_t(b) * R.n_el + a]) pair_sym = 0;
    }
    return pair_sym == 1;
  }
  void backward(CudaEngineImpl& E) override {
    const WholeView whole(E);
    const bool hx = E.hx_now;  // TM_HALO_OVERLAP: this op may return the ghost rows' dE/dH itself
    E.hx_now = false;
    if (E.gv.N == 0) return;
    if (bs.fwd && !hx) {  // TM_CONV_BASIS: this call's forward took the basis path
      basis_backward(E);
      return;
    }
    DValue& Hv = E.val(in[0]);
    DValue& Yv = E.val(in[1]);
    const int nY = int(Yv.cols);
    const size_t sh_recv = sizeof(fp) * size_t(nY + 1) * (gen_rthreads + 2 * (gen_rthreads / 32));
    (void)sh_recv;
    // edge chunks per receiver: enough blocks for about 32 per SM, so small tiles do not leave a part-empty wave
    int J = 1;
    while (J < 8 && E.gv.N * J < int64_t(E.n_sm) * 32) J *= 2;
    E.mark("  conv recv pass");
    const bool fz = fused_ok(E, Hv);
    // alchemical calls: the receivers that keep dE/dY_00 (their module built at the first such call); the receiver
    // geometry (recv_threads, recv_shmem) and kernels below are then the variant's
    const bool av = alch_variant(E);
    if (av && !alch_tried[spline_w(E) ? 0 : 1]) build_alch(E, !spline_w(E));
    struct Y00Ctx {
      const CConv& c;
      ~Y00Ctx() { c.gen_y00 = false; }
    } y00ctx{*this};
    gen_y00 = av;
    if (fz && sym_epoch != E.graph_epoch) {  // once per graph: is every edge paired with its reverse?
      symf.ensure(1);
      CK(cudaMemsetAsync(symf.p, 1, sizeof(int), E.stream));
      k_sym_check<<<nblocks(E.g.E, 128), 128, 0, E.stream>>>(E.g.E, E.g.row_ptr.p, E.g.sender.p, E.g.receiver.p,
                                                           E.g.vec.p, symf.p);
      sym_epoch = E.graph_epoch;
    }
    const HIn hi = h_in(E);  // (fz needs the whole graph untiled, so never the host offload's cache)
    // per-edge dE/dH rows (TM_CONV_GHBUF): the planner chose it for this call and sized gh_edge; the one-kernel
    // receiver only (split receivers would write the same rows from several kernels)
    // The rows run in blocks of receivers, each a contiguous range [e0, e1) of the global edge ids the kernels use,
    // held from the buffer's row 0 (pointer shifted by e0 rows, as tile_y for the harmonics): the whole view (untiled
    // call or tile), or the receiver blocks of the sender lists in chunks (sender_chunk_rows, or gh_chunk when the
    // whole call's rows do not fit), each block's receiver pass followed by its sums
    CUfunction kgh = k_recv_gh(E);
    struct GhBlock {
      int64_t n0, n1, ns;  // view rows and senders
      const int32_t* sn;
      const int64_t* sptr;
      const int32_t* se;
      int64_t e0;
      int64_t sb = 0;  // added to the ids in se (lazy tile lists: tile-local ids)
    };
    std::vector<GhBlock> ghb;
    // atomic dE/dH (default; TM_DETERMINISTIC=1 off): one receiver pass that also adds dE/dH[sender] with
    // atomics, for the whole untiled graph read from H itself or one of its tiles (tile_ga); the host offload cache,
    // halo overlap and the fused pass keep the deterministic passes (rows where planned, else the sender pass)
    const bool tile = E.tile_ga && !whole.on && E.active_tile_rows > 0;
    CUfunction kga = k_recv_ga(E);
    if (kga && jit_recv_full && E.g.S == 1 && E.g.N <= 4 && E.live() <= 12 && !E.mixed && !tile &&
        !E.halo.on && !E.alch && !E.repeated_weights && !gen_y00 && spline_w(E))
      kga = jit_recv_full;
    // The joint contraction saves work at moderate load, but can lose
    // throughput with many resident rows. Preserve the existing SM80 range.
    // On short dense binary graphs the paths share enough angular work
    // to use the joint contraction even below two receivers per SM.
    // The compact receiver also wins between 12 rows per SM and the
    // general 2048-row cutoff. Keep the previous range for full rows.
    const bool padded = E.sm100 && E.g.N > 4LL * E.n_sm && E.g.N < 1024 &&
                        E.live() > 96 * E.g.N && E.live() <= 128 * E.g.N;
    const int mode = E.fwd_schedule.enabled() ? E.fwd_schedule.select(E) : Schedule::Auto;
    const bool short_receiver = host.ins.size() == 10 && host.ir_out.dim == 40 * host.C &&
                                nY == 16 && short_basis_graph(E);
    // On sparse fp32 rows above two rows per SM, keep the full-width
    // three-block receiver. A measured per-model choice can override it.
    const bool basis_only = short_receiver && mode == Schedule::Basis;
    const bool short_compact = short_receiver && !basis_only &&
        (mode == Schedule::Compact || E.sm100 || E.g.N <= 2LL * E.n_sm || E.live() > 64 * E.g.N);
    const bool compact_short = !basis_only && auto_joint && (E.sm100 || short_compact) &&
        E.g.N < 2048 && jit_recv_adjoint4 && (E.live() <= row_limit(E) * E.g.N || padded) &&
        compact_gy_ok(E, short_compact);
    // Only forward weights use the half-packed spline. The SM80 joint
    // receiver reads fp32 coefficients for both gradient layouts.
    const bool ampere_mixed = sm80_receiver && E.mixed && E.g.N >= 4LL * E.n_sm && E.live() <= 96 * E.g.N;
    const bool ordinary_short = auto_joint && (!E.mixed || ampere_mixed) && E.g.N < 2048 &&
                                (E.g.N >= 2LL * E.n_sm || (E.g.N >= 64 && dense_binary(E))) &&
                                (E.g.N <= 12LL * E.n_sm || sm80_receiver);
    const bool double_joint = sizeof(fp) == 8 && auto_joint && paired_planes() &&
                              (E.sm100 ? pair_eligible() : joint64_sm80()) && E.g.N >= 3LL * E.n_sm && E.live() >= 32 * E.g.N && E.live() <= 128 * E.g.N &&
                              (tile || (!E.active_tile_rows && !E.geo_tiled)) && !E.checkpoint;
    const bool small_joint = (ordinary_short || compact_short || short_adjoint(E)) &&
                             E.live() >= 32 * E.g.N &&
                             !E.active_tile_rows && !E.checkpoint;
    if (kga && jit_recv_adjoint && E.single_schedules() &&
        (sizeof(fp) == 8 ? double_joint : (E.g.N >= 2048 || small_joint)) &&
        (!E.halo.on || tile) && !E.alch && !E.repeated_weights && !gen_y00 && spline_w(E))
      kga = jit_recv_adjoint;
    if (kga && other_pitch(E)) kga = nullptr;  // (needs the general receiver and sender)
    const bool gx = ga_fixed(!spline_w(E));  // (fixed point; else float atomics)
    const bool ga = ga_take(E) && kga && Hv.needs_grad && !fz && !hx && k_recv(E) && !split_on(E, 'r') &&
                    (tile || (E.gv.n0 == 0 && E.gv.N == E.g.N && !E.geo_tiled)) && hi.H == Hv.data.p && Hv.grad.p;
    if (whole.on && !ga && Hv.needs_grad) E.whole_lists(E.gv.NH);
    if (tile && !ga && Hv.needs_grad) E.tile_lists(E.tiles[size_t(E.cur_tile)], 0, nullptr, true);  // (not planned)
    if (block_rows && !ga) not_blocked("backward");
    const bool joint_ga = ga && !gx && small_joint && kga == jit_recv_adjoint;
    // Keep the per-warp reduction throughout the two-block scheduling
    // range below. Choose on each launch because a model can change size.
    if (ga && kga == jit_recv_adjoint && jit_recv_block && (tile ? E.gv.N : E.g.N) > 12LL * E.n_sm &&
        E.live() >= 32 * E.g.N && (tile || !E.active_tile_rows) && !E.checkpoint) {
      kga = jit_recv_block;
      if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM80 joint block sums, N=%lld\n", (long long)E.g.N);
    }
    if (ga && !gx && mid_size(E) && spline_w(E) && recv_stage(false)) J = 2;
    // On dense SM100 rows four strided walks hide latency with half
    // the repeated gradient loads of eight. Each edge still has one owner.
    if (sm100 && ga && !gx && J == 8 && E.g.N > 6LL * E.n_sm && E.g.N <= 8LL * E.n_sm &&
        dense_binary(E) && spline_w(E) && recv_stage(false) == 32 && recv_threads(false) == 128) {
      J = 4;
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: SM100 dense receiver, J=4, N=%lld\n", static_cast<long long>(E.g.N));
    }
    // Two interleaved chunks share the receiver work across blocks on SM86.
    bool receiver_slabs = false;
    if (sm86_receiver && ga && !gx && ampere_slab_graph(E) && !E.halo.on && !E.alch &&
        !E.repeated_weights && !E.active_tile_rows && !E.checkpoint && nY == 16 && spline_w(E) &&
        recv_rb(false) == 8 && recv_stage(false) == 32 && recv_threads(false) == 128) {
      J = 2;
      receiver_slabs = recv_kmode(false) == 1 && recv_cpt(false) == 1;
    }
    // Two SM80 blocks can each cover half a typical shell in a single stage.
    // Additional blocks repeat the gradient loads, especially in fp64.
    if (sm80_receiver && ga && !gx && !E.halo.on && !E.alch && !E.repeated_weights &&
        !E.active_tile_rows && !E.checkpoint && c.C == 128 && nY == 16 && spline_w(E) &&
        recv_rb(false) == 8 && E.g.N >= 4LL * E.n_sm && E.live() >= 32 * E.g.N) {
      if constexpr (sizeof(fp) == 8) {
        if (E.g.N <= 768 && E.live() <= 96 * E.g.N && recv_stage(false) == 128 && host.ins.size() == 10)
          J = 2;
      } else if (E.g.N <= 12LL * E.n_sm && E.live() <= (joint_ga ? 96 : 64) * E.g.N &&
                 recv_stage(false) == 32) {
        J = 2;
      }
    }
    // On SM100 the 128-register paired receiver fits four blocks per SM.
    // Split the short final wave more finely just above four rows per SM.
    // For up to four rows, contiguous halves also cover dense shells.
    if (ga && !gx && recv_pair_shape(nY) && small_reverse(E) && E.gv.N <= 5LL * E.n_sm &&
        spline_w(E) && recv_stage(false) == 32 && recv_rb(false) == 8 && recv_threads(false) == 128)
      J = E.gv.N > 4LL * E.n_sm ? 4 : 2;
    // One block covers a typical shell in the packed mixed and fp64 receivers.
    // With enough rows to occupy SM100, splitting repeats gradient loads.
    if (ga && !gx && sm100 && spline_w(E) && c.C == 128 && nY == 16 &&
        E.gv.N >= 12LL * E.n_sm && E.live() <= 64 * E.g.N &&
        recv_rb(false) == 8 && recv_threads(false) == 128) {
      if (E.mixed && h16_jit && recv_stage(false) == 32) J = 1;
      if constexpr (sizeof(fp) == 8) {
        if (E.live() >= 32 * E.g.N && recv_stage(false) == 128 && recv_kmode(false) == 1 &&
            !E.halo.on && !E.alch) J = 1;
      }
    }
    bool gh = !ga && gh_path(E, Hv, fz, E.gv.N);
    if (!ga && E.gx_plan && Hv.needs_grad && E.gv.n0 == 0 && E.gv.N == E.g.N && env_flag("TM_DEBUG"))
      fprintf(stderr, "conv: fixed-point receiver pass planned but not taken: %s\n",
              gh ? "per-edge rows" : "sender kernels");  // (planner and backward disagree)
    if (gh) {
      const bool whole = E.gv.n0 == 0 && E.gv.N == E.g.N;
      const bool rp = E.row_ptr_h.size() == size_t(E.g.N + 1);
      if (whole && !E.chunks.empty() && rp) {
        for (const auto& ch : E.chunks)
          ghb.push_back({ch.n0, ch.n1, ch.nsnd, E.c_snodes.p + ch.snode_off, E.c_sptr.p + ch.sptr_off, E.c_sedges.p, 0, 0});
      } else if (!whole && E.gh_chunk > 0 && E.active_tile_rows > 0 && rp && E.gv.N > E.gh_chunk) {
        // a tile in receiver blocks of gh_chunk rows: the block lists come from the tile's own (kept lists: its slice
        // of the global array, lazy: local)
        const int64_t n0 = E.gv.n0, n1 = n0 + E.gv.N;
        const int32_t* sed = E.gv.send_edges32.p + (E.lazy_lists ? 0 : E.row_ptr_h[size_t(n0)]);
        std::vector<CudaEngineImpl::GhSub> subs;
        E.gh_sub_build(n0, n1, sed, E.gh_chunk, subs, E.gv.send_base);
        for (const auto& s : subs)
          ghb.push_back({s.n0 - n0, s.n1 - n0, s.ns, E.gs_snodes.p + s.snode_off, E.gs_sptr.p + s.sptr_off,
                         E.gs_sedges.p, 0, E.gv.send_base});
      } else {
        ghb.push_back({0, E.gv.N, E.gv.n_snd, E.gv.snodes.p, E.gv.send_ptr.p, E.gv.send_edges32.p, 0, E.gv.send_base});
      }
      for (auto& b : ghb) {
        int64_t ne = -1;
        if (rp) {
          b.e0 = E.row_ptr_h[size_t(E.gv.n0 + b.n0)];
          ne = E.row_ptr_h[size_t(E.gv.n0 + b.n1)] - b.e0;
        } else if (whole) {
          ne = E.gv.E;
        }
        if (ne < 0 || E.gh_edge.n < size_t(ne) * size_t(c.in_dim)) gh = false;  // (sized for other blocks: as before)
      }
    }
    // dE/dR in R's own buffer (TM_ATT_ALIAS): compute() aliased them because alias_ok predicted this path; the
    // sender kernels would read weights the receiver pass has overwritten
    if (const DValue& Wv = E.val(in[2]); Wv.grad.p && Wv.grad.p == Wv.data.p && Hv.needs_grad && !gh && !ga)
      throw std::logic_error("conv: dE/dR shares R's buffer (TM_ATT_ALIAS) but this call's receiver pass cannot take "
                             "the per-edge dE/dH path; set TM_ATT_ALIAS=0 and report this");
    // Count the final choice after checking each row buffer. A retained
    // allocation alone cannot tell which sender path this call selected.
    if (Hv.needs_grad) {
      if (ga && gx) ++E.sender_fixed;
      else if (ga) ++E.sender_atomic;
      else if (gh) ++E.sender_rows;
      else ++E.sender_other;
    }
    const auto loc = loc_run(E, hi.snd, hi.sp);  // (TM_CONV_LOC) for the receiver and sender passes
    // TM_CONV_GHSKIP (default on): with the location buffer, no dE/dH rows for edges past the cutoff (skin lists)
    const bool ghskip = gh && loc.first && conv_ghskip_env();
    const int32_t* const gh_lq = ghskip ? static_cast<const int32_t*>(loc.first) : nullptr;
    const int ghW = int(c.in_dim);
    // Receiver chunks have stable, ascending per-sender edges. Carry the sum
    // through the destination only when this backward starts it at zero.
    // A shared gradient, a tile or a halo may already hold a contribution.
    bool resume = false;
    if (gh && ghb.size() > 1 && !E.active_tile_rows && !E.halo.on && !E.checkpoint &&
        E.gv.N == E.g.N && E.gv.n0 == 0 && !E.chunks.empty()) {
      for (size_t i = 0; i < E.ops.size(); ++i)
        if (E.ops[i].get() == this && i < E.zero_before.size()) {
          for (const auto& [ptr, len] : E.zero_before[i])
            if (ptr == Hv.grad.p && len == E.g.N * ghW) resume = true;
          break;
        }
      // Small graphs move some zeros to the start of backward. Accept
      // those only if this op is the sole reader of H and no extra writer
      // or seed can have contributed to the gradient in the meantime.
      if (!resume && !E.lr && !E.alch && in[0] != E.E_id) {
        for (const auto& [ptr, len] : E.zero_init)
          if (ptr == Hv.grad.p && len == E.g.N * ghW) {
            int uses = 0;
            for (const auto& op : E.ops) {
              uses += int(std::count(op->in.begin(), op->in.end(), in[0]));
              if (op->bwd_grad_extra() == in[0]) ++uses;
            }
            resume = uses == 1;
            break;
          }
      }
      if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: chunked sender running sum %d\n", int(resume));
    }
    auto gh_sum = [&](const GhBlock& b) {  // dE/dH[s] += the rows of s's edges, in sender-list order
      const int Ci = int(c.C), tpb = 128;
      const int V = sizeof(fp) == 4 ? (Ci % 4 == 0 ? 4 : 1) : (Ci % 2 == 0 ? 2 : 1);
      if (b.ns <= 0) return;
      const dim3 grid(unsigned(b.ns), unsigned((ghW / V + tpb - 1) / tpb));
      fp* const base = E.gh_edge.p - (b.e0 - b.sb) * ghW;  // (row of id q: q + sb - e0)
      const int32_t* const lq = gh_lq ? gh_lq + b.sb : nullptr;  // (location of id q: global edge q + sb)
#define TM_GHSUM(VV, RESUME)                                                                                          \
  k_conv_gh_sum<VV, RESUME><<<grid, tpb, 0, E.stream>>>(E.gv.NH, ghW, Ci, b.sn, b.sptr, b.se, lq, base, c.ic_off, c.ic_d, \
                                                c.ic_m, Hv.grad.p)
      if (resume) {
        if (V == 4) TM_GHSUM(4, true);
        else if (V == 2) TM_GHSUM(2, true);
        else TM_GHSUM(1, true);
      } else {
        if (V == 4) TM_GHSUM(4, false);
        else if (V == 2) TM_GHSUM(2, false);
        else TM_GHSUM(1, false);
      }
#undef TM_GHSUM
    };
    if (!fz && !gh && !ga && l0_recv_on(E, Hv)) {  // scalar-input receiver (TM_CONV_L0); H needs no gradient: no sender pass
      E.dv_zero_y();
      long long Nn = E.gv.N, NHn = hi.NH;
      int Ci = int(c.C);
      // warps per receiver: about 48 warps per SM (each edge's sums stay in one warp, so J changes no result)
      static const int rj = int(env_int("TM_CONV_L0_RJ", 0));  // (A/B: a fixed J)
      int Jl = 1;
      if (rj > 0) Jl = rj;
      else {
        while (Jl < 16 && Nn * Jl < int64_t(E.n_sm) * 48) Jl *= 2;
        // On dense B200 scalar rows, fewer splits avoid repeating output-gradient loads.
        // Aim for 14 warps/SM rounded to an even split. Keep only the measured middle band.
        if (sm100 && E.sm100 && E.n_sm == 148 && auto_joint && auto_scalar_split() && !l0_bounds_off && loc.first && loc.second &&
            Nn > 0 && Nn < (E.mixed ? 300 : 200) && E.single_schedules() && Nn == E.g.N && NHn == Nn &&
            E.live() >= 32 * Nn && E.live() <= 144 * Nn && !E.halo.on && !E.alch && !E.repeated_weights &&
            !E.active_tile_rows && !E.geo_tiled && !E.y_tiled && !E.checkpoint &&
            l0_tile(nY) && host.ir_in.dim == Ci && host.ir_out.dim == 16 * Ci) {
          const int j = 2 * int((14LL * E.n_sm + Nn) / (2 * Nn));
          if (j == 10 || j == 12 || (j == 8 && Nn < 2LL * E.n_sm && short_sm100_rows(E))) {
            Jl = j;
            if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM100 scalar receiver, J=%d, N=%lld\n", Jl, Nn);
          }
        }
      }
      DSpline sp = spl(E);
      WSrc ws = wsrc(E);
      RowRange a_row = E.gv.rows(); const void* a_snd = hi.snd; const void* a_sp = hi.sp;
      const void* a_spr = E.gv.species.p;
      const void* a_r = E.gv.r.p; const void* a_Y = Yv.data.p; const void* a_H = hi.H;
      const void* a_GO = E.val(out).grad.p; void* a_gY = Yv.grad.p; void* a_gr = E.val(E.r_id).grad.p;
      const void* a_lq = loc.first; const void* a_lt = loc.second;
      void* args[] = {&Nn, &NHn, &Ci, &Jl, &sp, &ws, &a_row, &a_snd, &a_sp, &a_spr, &a_r, &a_Y, &a_H, &a_GO, &a_gY, &a_gr,
                      &a_lq, &a_lt};
      if (cuLaunchKernel(jit_recv_l0, unsigned((Nn * Jl + 3) / 4), 1, 1, 128, 1, 1, 0, E.stream, args, nullptr) !=
          CUDA_SUCCESS)
        throw cuda_detail::RuntimeError("NVRTC scalar-input receiver kernel launch failed");
      if (l0_calls[1]++ == 0 && env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: scalar-input receiver kernel in use (%d channels per lane)\n", l0_cpt());
      E.unmark();
      return;
    }
    if (CUfunction kr = fz ? jit_recv_fused : gh ? kgh : k_recv(E)) {  // NVRTC-specialised kernel
      long long Nn = E.gv.N, NHn = hi.NH;
      int Ci = int(c.C), Ji = J;
      DSpline sp = spl(E);
      WSrc ws = wsrc(E);
      RowRange a_row = E.gv.rows(); const void* a_snd = hi.snd; const void* a_sp = hi.sp;
      const void* a_spr = E.gv.species.p;
      const void* a_r = E.gv.r.p; const void* a_Y = Yv.data.p; const void* a_H = hi.H;
      const void* a_GO = E.val(out).grad.p; void* a_gY = Yv.grad.p; void* a_gr = E.val(E.r_id).grad.p;
      if (fz && J > 1) ghp.ensure(size_t(J) * size_t(E.gv.N) * size_t(c.in_dim));
      void* a_GH = Hv.grad.p; void* a_GHp = fz && J > 1 ? ghp.p : nullptr; const void* a_sym = symf.p;
      void* a_GE = nullptr;
      long long a_gn0 = 0;
      int a_ghz = ghskip ? 0 : 1;
      const void* a_lq = loc.first; const void* a_lt = loc.second;
      void* args[] = {&Nn, &NHn, &Ci, &Ji, &sp, &ws, &a_row, &a_snd, &a_sp, &a_spr, &a_r, &a_Y, &a_H, &a_GO, &a_gY, &a_gr,
                      &a_lq, &a_lt, &a_GH, &a_GHp, &a_sym};
      // TM_CONV_BWD_FUSE: the K-form kernels then take (vec, gvec) last; gvec set: this call's dE/dvec straight into
      // the engine's (dv_take), null: the dE/dY / dE/dr rows as before
      const bool dvk = !fz && dv_gen(!spline_w(E), nY);
      const void* a_vec = E.g.vec.p;
      void* a_gvec = dvk && !hx && dv_take(E) ? E.g_vec.p : nullptr;
      int a_dvset = a_gvec && E.dv_first ? 1 : 0;  // (the first fused writer sets dE/dvec: no read of the zeros)
      if (a_gvec) E.dv_first = false;
      void* args_dv[] = {&Nn, &NHn, &Ci, &Ji, &sp, &ws, &a_row, &a_snd, &a_sp, &a_spr, &a_r, &a_Y, &a_H, &a_GO, &a_gY,
                         &a_gr, &a_lq, &a_lt, &a_vec, &a_gvec, &a_dvset};
      const int rthreads = recv_threads(!spline_w(E));
      const unsigned sh = unsigned(recv_shmem(!spline_w(E), nY));
      const bool ordered = receiver_slabs && loc.order && jit_recv_ordered && !dvk;
      const bool joint = ga && !ordered && (kga == jit_recv_adjoint || kga == jit_recv_block);
      const CUfunction compact = kga == jit_recv_block ? jit_recv_block4 : jit_recv_adjoint4;
      // (the blocks of the last layer all write rows of the width that the first one chose)
      if (!block_last || !block_at) gy_compact = compact_gy_ok(E, short_compact);
      if (!basis_only && joint && compact && gy_compact) {
        // Splitting short rows twice balances the work without repeatedly
        // fetching the same output gradients. Larger graphs fill the device
        // with a single block per receiver.
        static const int long_split = env_int("TM_CONV_ROW_SPLIT", 2);
        if (E.sm100 && auto_joint && E.live() <= row_limit(E) * E.g.N && E.live() >= 32 * E.g.N)
          J = Ji = short_ternary(E) ? (E.mixed ? 3 : 5) : E.g.N < 2048 ? (E.live() > 96 * E.g.N ? long_split : 2) : 1;
        if (E.sm80 && !std::getenv("TM_RECV_COMPACT_GY"))
          J = Ji = short_adjoint(E) ? 4 : E.g.N <= 12LL * E.n_sm ? 2 : 1;
        // Four interleaved walks keep a 128-edge row within 32
        // records per block, including the inactive padding.
        if (padded && auto_joint) {
          J = Ji = 4;
          if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: padded receiver, J=4, N=%lld\n", Nn);
        }
        E.dv_y_stride = 4;
        if (kga == jit_recv_block) E.dv_y_zeroed = true;  // block overwrites the entire compact row
        if (E.y_tiled) ++E.tile_compact_calls;
        kga = compact;
        if (env_flag("TM_DEBUG")) {
          fprintf(stderr, "conv: compact joint gradient (%s), N=%lld\n", kga == jit_recv_block4 ? "block" : "warp", Nn);
          if (sm100_cubic) fprintf(stderr, "conv: SM100 projected cubic adjoint, N=%lld\n", Nn);
        }
      }
      // Each fp64 block loads the same 40 output gradients per channel.
      // At high occupancy one block per row can do all the reductions.
      if (joint && double_joint && E.sm100) {
        J = Ji = (tile ? E.gv.N : E.g.N) > 8LL * E.n_sm ? 1 : E.live() > 64 * E.g.N ? 4 : 2;
        if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM100 joint fp64 receiver, J=%d\n", J);
      }
      if (!a_gvec) {
        E.dv_zero_y();
        a_gY = Yv.grad.p;  // (whole rows may have needed a larger buffer, gy_room)
      }
      const bool single_warp = ordered && E.present.size() == 1;
      // A short shell fits in two stages. One warp per channel group
      // avoids fetching the same output gradient for both halves.
      if (single_warp && Nn < 512 && E.live() <= 48 * Nn) J = Ji = 1;
      if (receiver_slabs && env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: SM86 %s receiver, N=%lld\n", J == 1 ? "unsplit" : "split", Nn);
      auto launch = [&](CUfunction f, unsigned grid, void** a) {
        if (sh > 48 * 1024) cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(sh));
        dim3 blocks(grid);
        unsigned threads = unsigned(rthreads);
        if (single_warp || (receiver_slabs && E.present.size() == 3)) {
          // Keep one channel group hot across nearby receivers. The single-pair
          // table allows a larger tile when we visit edges in spline order.
          const unsigned rows = single_warp ? 2048 : 512;
          threads = single_warp ? 32 : 64;
          blocks = dim3(rows * J, 128 / threads, unsigned((Nn + rows - 1) / rows));
          if (env_flag("TM_DEBUG"))
            fprintf(stderr, "conv: SM86 receiver slabs, N=%lld, channels=%u\n", Nn, threads);
        }
        const CUresult rc = cuLaunchKernel(f, blocks.x, blocks.y, blocks.z, threads, 1, 1, sh, E.stream, a, nullptr);
        if (rc == CUDA_SUCCESS) return;
        const char* name = nullptr;
        cuGetErrorName(rc, &name);
        int regs = 0, maxt = 0;
        cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, f);
        cuFuncGetAttribute(&maxt, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f);
        throw cuda_detail::RuntimeError(
            "NVRTC receiver kernel launch failed: " + std::string(name ? name : "unknown error") + " (C " +
            std::to_string(c.C) + ", " + std::to_string(recv_cpt(!spline_w(E))) + " channels per thread, " +
            std::to_string(threads) + " threads per block, kernel max " + std::to_string(maxt) + ", " +
            std::to_string(regs) + " registers, " + std::to_string(sh) + " bytes of shared memory, NY " +
            std::to_string(nY) + ", " + (std::is_same_v<fp, double> ? "fp64" : "fp32") + ")");
      };
      if (ga && gx) {  // fixed point: integer sums (zeroed here), then added to dE/dH
        const int64_t n = NHn * c.in_dim;
        DBuf<unsigned long long>& gxb = E.gx_sum;
        DBuf<int>& gxf = gx_bad;  // (this conv's: compute reads it after the call, conv_gx_overflow)
        const int64_t words = gx_words() * n;
        if (int64_t(gxb.n) < words) {  // (conv_gx_prepare sized it for the plan)
          if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: fixed-point dE/dH sums not planned for this call: allocated\n");
          gxb.ensure(size_t(words));
          E.stale_graph();  // (a captured graph holds the old address)
        }
        if (!gxf.p) {  // (kept for the conv's life: a captured graph holds its address)
          gxf.ensure(1);
          E.stale_graph();
        }
        CK(cudaMemsetAsync(gxb.p, 0, sizeof(unsigned long long) * size_t(words), E.stream));
        CK(cudaMemsetAsync(gxf.p, 0, sizeof(int), E.stream));
        // E.g.E is the replay key's edge capacity. Active edges can
        // change under graph replay, the bound must cover every slot.
        void* a_GX = gxb.p; void* a_gxf = gxf.p;
        cuda_detail::Fixed32 fp32_sum{gxb.p, 0};
        if constexpr (sizeof(fp) == 4) fp32_sum.bound = cuda_detail::Fixed32::limit(E.g.E);
        void* sum_arg = sizeof(fp) == 4 ? static_cast<void*>(&fp32_sum) : static_cast<void*>(&a_GX);
        void* args_gx[] = {&Nn, &NHn, &Ci, &Ji, &sp, &ws, &a_row, &a_snd, &a_sp, &a_spr, &a_r, &a_Y, &a_H, &a_GO, &a_gY,
                           &a_gr, &a_lq, &a_lt, sum_arg, &a_gxf, &a_vec, &a_gvec, &a_dvset};
        each_block(E, Nn, a_row, a_spr, a_Y, true, [&] { launch(kga, unsigned(Nn * J), args_gx); });
        k_conv_gx_fin<<<nblocks(n, 256), 256, 0, E.stream>>>(n, gxb.p, gxf.p, Hv.grad.p, std::ldexp(1.0, -gx_k()),
                                                             std::ldexp(1.0, -gx_k() - 52));
        if (ga_calls++ == 0 && env_flag("TM_DEBUG"))
          fprintf(stderr, "conv: receiver pass adds dE/dH to the senders in fixed point (%s, TM_DETERMINISTIC=1; "
                          "float atomics: TM_CONV_ATOMIC=1; per-edge rows: TM_CONV_FIXED=0)\n",
                  sizeof(fp) == 4 ? "fp32" : "fp64");
        E.unmark();
        return;
      }
      if (ga) {
        // The ordered kernel takes the permutation instead of fused vector arguments.
        const void* edge_arg = ordered ? loc.order : a_vec;
        if (ordered) {
          kga = jit_recv_ordered;
          if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM86 ordered receiver, N=%lld\n", Nn);
        } else if (joint_ga && env_flag("TM_DEBUG")) {
          fprintf(stderr, "conv: small joint receiver, N=%lld\n", Nn);
        }
        // The paired receiver fits four blocks per SM. Fill a single
        // wave with three or two blocks per row. Just past 1.5 rows
        // per SM, five or four blocks use the second wave. Return to
        // two as a single wave fills up. Ji is the kernel's edge stride.
        if (short_sm100_rows(E) && recv_pair_shape(nY) && kga == jit_recv_ga && !joint && !ordered &&
            !dvk && spline_w(E) && rthreads == 128 && recv_kmode(false) == 1 && J == 8 && Ji == J &&
            NHn == Nn && loc.first && loc.second) {
          const int64_t sms = E.n_sm;
          J = Ji = 3 * Nn <= 4 * sms ? 3 : 2 * Nn <= 3 * sms ? 2 :
                   5 * Nn <= 8 * sms ? 5 : 3 * Nn <= 5 * sms ? 4 : 2;
          if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM100 angular receiver, J=%d, N=%lld\n", int(Ji), Nn);
        }
        // With two to 8/3 receivers per SM, three blocks per fp32 row
        // put 6–8 blocks per SM on the grid. The full joint adjoint
        // strides by Ji, so size the grid and the edge walks together.
        if (joint_ga && !ordered && kga == jit_recv_adjoint && sm80_receiver && E.n_sm == 108 &&
            sizeof(fp) == 4 && !E.mixed && Nn >= 2LL * E.n_sm && 3 * Nn <= 8LL * E.n_sm &&
            E.present.size() == 1 && E.live() <= 64 * Nn && nY == 16 && c.C == 128 &&
            rthreads == 128 && recv_stage(false) == 32 && recv_rb(false) == 8 &&
            J == 8 && Ji == J && !std::getenv("TM_RECV_COMPACT_GY") && !std::getenv("TM_RECV_RADIAL")) {
          J = Ji = 3;
          if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM80 fp32 joint receiver, J=3, N=%lld\n", Nn);
        }
        // The full-stride adjoint reads the split as a kernel argument.
        // Reduce redundant staging on short rows and match the launch grid.
        if (joint_ga && !ordered && kga == jit_recv_adjoint && short_adjoint(E) &&
            E.present.size() == 1 && nY == 16 && rthreads == 128 && recv_stage(false) == 32 &&
            recv_rb(false) == 8 && J == 8 && Ji == J && Nn >= 160 && Nn <= 2LL * E.n_sm && E.live() <= 64 * E.g.N) {
          J = Ji = 2;
          if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM80 short receiver, J=2, N=%lld\n", Nn);
        }
        // Change the grid and the interleaved edge stride together.
        if (short_compact && joint_ga && !ordered && kga == jit_recv_adjoint4 && rthreads == 128 &&
            recv_stage(false) == 32 && recv_rb(false) == 8) {
          if (E.sm100 && 2 * Nn > 3LL * E.n_sm && 5 * Nn <= 8LL * E.n_sm) J = Ji = 5;
          if (E.sm80 && E.live() > 64 * Nn) J = Ji = 4;
          if (E.sm80 && E.live() <= 64 * Nn && Nn >= 160 && Nn <= 2LL * E.n_sm) J = Ji = 2;
          if (E.sm80 && E.live() <= 64 * Nn && Nn < 160) J = Ji = 3;
          if (env_flag("TM_DEBUG"))
            fprintf(stderr, "conv: compact short receiver, N=%lld, J=%d\n", Nn, int(Ji));
        }
        if (joint && (!mixed_receiver || (sm100 && kga == jit_recv_adjoint4)) &&
            env_flag("TM_DEBUG") && env_on("TM_RECV_RADIAL"))
          fprintf(stderr, "conv: factored joint radial derivative, N=%lld\n", Nn);
        // Reuse the forward permutation only with the matching reduction and
        // derivative layout. Explicit schedules and spilled variants keep kga.
        if (joint && !dvk && sm80_receiver && E.n_sm == 108 && auto_joint && mode == Schedule::Auto &&
            sizeof(fp) == 4 && nY == 16 && c.C == 128 && host.ir_out.dim == 40 * c.C && rthreads == 128 &&
            recv_cpt(false) == 1 && recv_stage(false) == 32 && recv_rb(false) == 8 && NHn == Nn &&
            !E.y_tiled && !E.lr && !E.field_model && !E.regen_active && !E.g.counts_only &&
            loc.first && loc.second && loc.order && loc.order_t && E.live() >= 32 * Nn && Ji == J) {
          CUfunction sorted = nullptr;
          if (joint_ga && Nn >= 192 && Nn <= 768 && E.live() <= 96 * Nn && J >= 1 && J <= 4 && sh >= 3072) {
            if (kga == jit_recv_adjoint) sorted = jit_recv_sorted;
            if (kga == jit_recv_adjoint4) sorted = jit_recv_sorted4;
          }
          if (kga == jit_recv_block4 && !E.mixed && Nn >= 4096 && Nn <= 65536 &&
              E.live() <= 128 * Nn && J == 1 && sh >= 5120)
            sorted = jit_recv_sorted_block4;
          if (sorted) {
            const int64_t stride = E.ord_n;
            edge_arg = loc.order;
            a_snd = loc.order + stride;
            a_lq = loc.order + 2 * stride;
            a_lt = loc.order_t;
            kga = sorted;
            if (env_flag("TM_DEBUG")) fprintf(stderr, "conv: SM80 sorted receiver, N=%lld, J=%d\n", Nn, Ji);
          }
        }
        void* args_ga[] = {&Nn, &NHn, &Ci, &Ji, &sp, &ws, &a_row, &a_snd, &a_sp, &a_spr, &a_r, &a_Y, &a_H, &a_GO, &a_gY,
                           &a_gr, &a_lq, &a_lt, &a_GH, &edge_arg, &a_gvec, &a_dvset};
        each_block(E, Nn, a_row, a_spr, a_Y, true, [&] { launch(kga, unsigned(Nn * J), args_ga); });
        if (short_compact && mode == Schedule::Compact && joint && kga == jit_recv_adjoint4)
          E.fwd_schedule.applied_epoch = E.graph_epoch;
        if (ga_calls++ == 0 && env_flag("TM_DEBUG"))
          fprintf(stderr, "conv: receiver pass adds dE/dH to the senders atomically (the default; "
                          "identical runs: TM_DETERMINISTIC=1)\n");
        E.unmark();
        return;  // dE/dH is complete: no sender pass
      }
      if (gh) {
        void* args_gh[] = {&Nn, &NHn, &Ci, &Ji, &sp, &ws, &a_row, &a_snd, &a_sp, &a_spr, &a_r, &a_Y, &a_H, &a_GO, &a_gY,
                           &a_gr, &a_lq, &a_lt, &a_GE, &a_gn0, &a_ghz, &a_vec, &a_gvec, &a_dvset};
        // TM_HALO_OVERLAP: the boundary receivers' rows, then the ghost senders' sums (every edge of a ghost
        // sender has a boundary receiver); their reverse exchange runs while the interior receivers' rows and the
        // owned senders' sums compute. Each sender's sum keeps its order, so the bits are those of one block.
        const bool hxb = hx && ghb.size() == 1 && ghb[0].n0 == 0 && ghb[0].n1 == E.gv.N && E.gv.n0 == 0 &&
                         E.gv.N == E.g.N && E.gv.n_snd == E.g.N && !E.gv.snodes.p && E.gv.send_base == 0 &&
                         E.gv.send_ptr.p && hi.H == Hv.data.p && E.g.n_interior >= 0 && Hv.needs_grad;
        if (hxb) {
          const int64_t N = E.gv.N, nI = E.g.n_interior, nA = E.g.n_active;
          auto rows = [&](int64_t r0, int64_t r1) {
            a_GE = E.gh_edge.p;  // (whole graph: the rows of every edge, by global id)
            a_gn0 = r0;
            if (r1 > r0 && cuLaunchKernel(kr, unsigned((r1 - r0) * J), 1, 1, unsigned(rthreads), 1, 1, sh, E.stream,
                                          args_gh, nullptr) != CUDA_SUCCESS)
              throw cuda_detail::RuntimeError("NVRTC receiver kernel launch failed");
          };
          E.hx_iota.ensure(size_t(N));
          k_hx_iota<<<nblocks(N, 256), 256, 0, E.stream>>>(N, E.hx_iota.p);
          rows(nI, N);  // boundary receivers (ghost rows have no edges)
          GhBlock ghost{0, N, N - nA, E.hx_iota.p + nA, E.gv.send_ptr.p + nA, E.gv.send_edges32.p, 0, 0};
          gh_sum(ghost);
          E.halo_exchange(in[0], true, [&] {
            rows(0, nI);
            GhBlock own{0, N, nA, E.hx_iota.p, E.gv.send_ptr.p, E.gv.send_edges32.p, 0, 0};
            gh_sum(own);
          });
          ++E.hx_calls[1];
          E.hx_done = true;
          E.unmark();
          return;
        }
        for (const auto& b : ghb) {
          a_GE = E.gh_edge.p - b.e0 * ghW;
          a_gn0 = b.n0;
          if (b.n1 > b.n0) launch(kr, unsigned((b.n1 - b.n0) * J), args_gh);
          if (ghb.size() > 1) gh_sum(b);  // the next block reuses the rows
        }
      } else
      for (CUfunction f : fz ? std::vector<CUfunction>{kr} : pass_kernels(E, 'r', kr)) {
        launch(f, unsigned(E.gv.N * J), dvk ? args_dv : args);
        a_dvset = 0;  // (split kernels: the later ones add their paths' part)
      }
      if (fz && J > 1) {
        const int64_t nn = E.gv.N * c.in_dim;
        k_add_parts<<<nblocks(nn, 256), 256, 0, E.stream>>>(nn, J, ghp.p, Hv.grad.p, symf.p);
      }
    } else {
    E.dv_zero_y();
    const int Jp = J >= 8 ? 8 : J >= 4 ? 4 : J >= 2 ? 2 : 1;  // template instances
#define TM_LAUNCH_RECEIVER(JJ, PACKED)                                                                                       \
  k_conv_bwd_recv<JJ, PACKED><<<unsigned(E.gv.N * JJ), gen_rthreads, sh_recv, E.stream>>>(                              \
      E.gv.N, hi.NH, c, spl(E), wsrc(E), E.gv.rows(), hi.snd, hi.sp, E.gv.species.p, \
      E.gv.r.p, Yv.data.p, nY, hi.H, E.val(out).grad.p, Yv.grad.p, E.val(E.r_id).grad.p)
#if defined(__HIPCC__)
#define TM_RECV(JJ) TM_LAUNCH_RECEIVER(JJ, false)
#else
#define TM_RECV(JJ)                        \
    do {                                   \
      if (compact_cd_jit) {                \
        TM_LAUNCH_RECEIVER(JJ, true);      \
      } else {                             \
        TM_LAUNCH_RECEIVER(JJ, false);     \
      }                                    \
    } while (0)
#endif
    if (Jp == 8) TM_RECV(8);
    else if (Jp == 4) TM_RECV(4);
    else if (Jp == 2) TM_RECV(2);
    else TM_RECV(1);
#undef TM_LAUNCH_RECEIVER
#undef TM_RECV
    }
    E.unmark();
    if (Hv.needs_grad && E.gv.n_snd == 0) return;
    E.mark("  conv send pass");
    struct Unmark {
      CudaEngineImpl& e;
      ~Unmark() { e.unmark(); }
    } unmark_send{E};
    if (gh) {
      if (ghb.size() == 1) gh_sum(ghb[0]);
      return;
    }
    if (CUfunction ks = k_send(E); Hv.needs_grad && ks) {
      long long Nn = E.gv.N, NHn = E.gv.NH, n0 = E.gv.n0, NS = E.gv.n_snd;
      int Ci = int(c.C);
      DSpline sp = spl(E);
      WSrc ws = wsrc(E);
      const void* a_sn = E.gv.snodes.p;
      const void* a_sptr = E.gv.send_ptr.p; const void* a_se = E.gv.send_edges32.p; const void* a_rcv = E.gv.receiver.p;
      const void* a_vrow = E.gv.row_ptr.p;
      const void* a_sp = E.gv.species_all.p; const void* a_r = E.gv.r.p; const void* a_Y = Yv.data.p;
      const void* a_GO = E.val(out).grad.p; void* a_GH = Hv.grad.p;
      const void* a_skip = fz ? symf.p : nullptr;  // the fused receiver pass did this (if the graph is symmetric)
      const void* a_lq = loc.first; const void* a_lt = loc.second;
      long long sb = E.gv.send_base;  // (tile-local ids of lazy lists)
      void* args[] = {&Nn, &NHn, &n0, &NS, &a_sn, &Ci, &sp, &ws, &a_sptr, &a_se, &a_rcv, &a_vrow, &a_sp, &a_r, &a_Y, &a_GO,
                      &a_GH, &a_skip, &a_lq, &a_lt, &sb};
      const int slabs = int((c.C + 32 * send_cpt() - 1) / (32 * send_cpt()));
      const std::vector<CUfunction> kss = fz ? std::vector<CUfunction>{ks} : pass_kernels(E, 's', ks);
      auto launch = [&] {
        const long long warps = NS * slabs;
        for (CUfunction f : kss)
          if (warps && cuLaunchKernel(f, unsigned((warps + 3) / 4), 1, 1, 128, 1, 1, 0, E.stream, args, nullptr) !=
                           CUDA_SUCCESS)
            throw cuda_detail::RuntimeError("NVRTC sender kernel launch failed");
      };
      if (!E.chunks.empty() && E.gv.n0 == 0 && E.gv.N == E.g.N) {  // untiled, in receiver blocks
        for (const auto& ch : E.chunks) {
          NS = ch.nsnd;
          a_sn = E.c_snodes.p + ch.snode_off;
          a_sptr = E.c_sptr.p + ch.sptr_off;
          a_se = E.c_sedges.p;
          sb = 0;  // (the chunks' lists hold global ids)
          launch();
        }
      } else {
        launch();
      }
    } else if (Hv.needs_grad) {
      if (sender_launch(E).use_slabs(E.gv.n_snd, E.n_sm))
        k_conv_bwd_send<<<unsigned(E.gv.n_snd * c.slabs), 128, sh_send(), E.stream>>>(
            E.gv.N, E.gv.NH, E.gv.n0, E.gv.snodes.p, c, spl(E), wsrc(E), E.gv.send_ptr.p, E.gv.send_edges32.p, E.gv.send_base,
            E.gv.receiver.p, E.gv.row_ptr.p, E.gv.species_all.p, E.gv.r.p, Yv.data.p, nY, E.val(out).grad.p,
            Hv.grad.p);
      else
        k_conv_bwd_send_blk<<<unsigned(E.gv.n_snd), threads, sh_send_blk(), E.stream>>>(
            E.gv.N, E.gv.NH, E.gv.n0, E.gv.snodes.p, c, spl(E), wsrc(E), E.gv.send_ptr.p, E.gv.send_edges32.p, E.gv.send_base,
            E.gv.receiver.p, E.gv.row_ptr.p, E.gv.species_all.p, E.gv.r.p, Yv.data.p, nY, E.val(out).grad.p,
            Hv.grad.p);
    }
  }
};

}  // namespace

int conv_gw_full_input(const COp& op) {
  const auto* cv = dynamic_cast<const CConv*>(&op);
  return cv && cv->gw_full ? cv->in[2] : -1;
}

int conv_alias_input(CudaEngineImpl& E, const COp& op) {
  const auto* cv = dynamic_cast<const CConv*>(&op);
  return cv && cv->alias_ok(E) ? cv->in[2] : -1;
}

bool conv_loc_env() {
  static const bool on = env_on("TM_CONV_LOC");
  return on;
}
bool edge_share_env() {
  static const bool on = env_on("TM_EDGE_SHARE");
  return on;
}
bool conv_order_env() {
  static const bool on = env_on("TM_CONV_ORDER");
  return on;
}

// the default (fp32 #757, fp64 #746): the untiled backward adds dE/dH by atomics (its last bits vary between runs);
// TM_DETERMINISTIC=1 gives identical runs. By default fp32 keeps the per-edge rows and fp64 uses the
// fixed-point sums (conv_fixed_env, else the rows). TM_CONV_ATOMIC=0/1 overrides both (A/B runs, tests).
bool conv_atomic_on() {
  static const bool on = [] {
    const char* v = std::getenv("TM_CONV_ATOMIC");
    if (v && *v) return std::atoi(v) == 1;
    return !env_flag("TM_DETERMINISTIC");
  }();
  return on;
}
bool conv_ghskip_env() {
  static const bool on = env_on("TM_CONV_GHSKIP");
  return on;
}

bool conv_fixed_all(CudaEngineImpl& E) {
  bool any = false;
  for (const auto& op : E.ops)
    if (auto* cv = dynamic_cast<CConv*>(op.get()); cv && E.val(cv->in[0]).needs_grad) {
      if (!cv->fixed_planned(E)) return false;
      any = true;
    }
  return any;
}

bool conv_rows_only(CudaEngineImpl& E, int64_t N) {
  if (!conv_atomic_on()) return false;
  for (const auto& op : E.ops)
    if (auto* cv = dynamic_cast<CConv*>(op.get()); cv && !cv->rows_only(E, N)) return false;
  return true;
}

bool conv_whole_all(CudaEngineImpl& E) {
  if (E.gh_mode == 1 || !E.owned_view()) return false;
  for (const auto& op : E.ops)
    if (auto* cv = dynamic_cast<CConv*>(op.get()); cv && E.val(cv->in[0]).needs_grad && !cv->whole_planned(E)) return false;
  return true;
}

bool conv_tiles_atomic(CudaEngineImpl& E, int64_t rows) {
  if (!conv_atomic_on()) return false;  // (also where no conv's input needs a gradient: the forces' sums follow)
  for (const auto& op : E.ops)
    if (auto* cv = dynamic_cast<CConv*>(op.get()); cv && E.val(cv->in[0]).needs_grad && !cv->tiles_planned(E, rows)) return false;
  return true;
}

int64_t conv_gx_bytes(CudaEngineImpl& E, int64_t N) {
  if (!conv_fixed_all(E)) return 0;
  int64_t w = 0;  // the widest conv input that needs dE/dH
  for (const auto& op : E.ops)
    if (auto* cv = dynamic_cast<CConv*>(op.get()); cv && E.val(cv->in[0]).needs_grad) w = std::max<int64_t>(w, cv->c.in_dim);
  return CConv::gx_words() * N * w * int64_t(sizeof(unsigned long long));
}

// sized for this call when it takes the fixed-point passes (gx_plan), else freed; kept while the need is within
// [n, 1.5 n] of what it holds, so MD steps keep it (and the captured graph's pointers)
void conv_gx_prepare(CudaEngineImpl& E, int64_t N) {
  const int64_t need = E.gx_plan ? conv_gx_bytes(E, N) / int64_t(sizeof(unsigned long long)) : 0;
  if (need <= 0) {
    if (E.gx_sum.p) E.stale_graph();
    E.gx_sum = DBuf<unsigned long long>();
    return;
  }
  if (int64_t(E.gx_sum.n) >= need && int64_t(E.gx_sum.n) <= need + need / 2) return;
  E.gx_sum = DBuf<unsigned long long>();  // free before growing
  E.gx_sum.ensure(size_t(need));
  E.stale_graph();
}

// after a call (#766): whether a conv's fixed-point pass flagged an out-of-range or non-finite value (its
// dE/dH then NaN); such a conv takes the per-edge rows from then on (gx_over), and compute recomputes the call. Only
// convs still on the fixed point with a flag (so calls that may have taken it) wait for the stream.
bool conv_gx_overflow(CudaEngineImpl& E) {
  std::vector<CConv*> cs;
  for (const auto& op : E.ops)
    if (auto* cv = dynamic_cast<CConv*>(op.get()); cv && cv->gx_bad.p && !cv->gx_over) cs.push_back(cv);
  if (cs.empty()) return false;
  std::vector<int> f(cs.size(), 0);
  for (size_t i = 0; i < cs.size(); ++i)
    CK(cudaMemcpyAsync(&f[i], cs[i]->gx_bad.p, sizeof(int), cudaMemcpyDeviceToHost, E.stream));
  CK(cudaStreamSynchronize(E.stream));
  bool any = false;
  for (size_t i = 0; i < cs.size(); ++i)
    if (f[i]) {
      ++E.sender_overflows;
      cs[i]->gx_over = any = true;
      cs[i]->gx_bad = DBuf<int>();
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: fixed-point dE/dH out of range (large or non-finite contribution): this conv "
                        "takes the per-edge rows from now on, and the call is recomputed\n");
    }
  if (any) {
    E.drop_graph();  // (the captured graph holds the fixed-point passes)
    E.plan_key[0] = -1;
  }
  return any;
}

// TM_GX_DEFER (#746): conv_gx_overflow for compute_io, without a synchronisation of its own: the flags of the convs
// still on the fixed point are copied to pinned memory behind the call (their count; -1: more than the buffer holds,
// the caller takes conv_gx_overflow), and read once the caller's synchronisation has passed
int conv_gx_flags_enqueue(CudaEngineImpl& E) {
  constexpr int kMax = 64;
  E.gx_pending.clear();
  for (const auto& op : E.ops)
    if (auto* cv = dynamic_cast<CConv*>(op.get()); cv && cv->gx_bad.p && !cv->gx_over) E.gx_pending.push_back(cv);
  if (E.gx_pending.empty()) return 0;
  if (int(E.gx_pending.size()) > kMax) {
    E.gx_pending.clear();
    return -1;
  }
  if (!E.gx_flags_h) CK(cudaHostAlloc((void**)&E.gx_flags_h, kMax * sizeof(int), 0));
  for (size_t i = 0; i < E.gx_pending.size(); ++i)
    CK(cudaMemcpyAsync(E.gx_flags_h + i, static_cast<CConv*>(E.gx_pending[i])->gx_bad.p, sizeof(int),
                       cudaMemcpyDeviceToHost, E.stream));
  return int(E.gx_pending.size());
}
bool conv_gx_flags_read(CudaEngineImpl& E) {
  bool any = false;
  for (size_t i = 0; i < E.gx_pending.size(); ++i)
    if (E.gx_flags_h[i]) {
      auto* cv = static_cast<CConv*>(E.gx_pending[i]);
      ++E.sender_overflows;
      cv->gx_over = any = true;
      cv->gx_bad = DBuf<int>();
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "conv: fixed-point dE/dH out of range (large or non-finite contribution): this conv "
                        "takes the per-edge rows from now on, and the call is recomputed\n");
    }
  E.gx_pending.clear();
  if (any) {
    E.drop_graph();
    E.plan_key[0] = -1;
  }
  return any;
}

// Whether an untiled call with gradients on a large list keeps the ordered records in the memory of dE/dvec, which the
// backward pass overwrites: the receiver passes that read the records again run on at most 65,536 atoms, on SM80 and
// SM86 (TM_EDGE_SHARE).
static bool conv_order_shared(const CudaEngineImpl& E) {
  static const bool on = edge_share_env();
  if (!on || !conv_order_env() || E.g.E <= DGraph::scratch_limit || E.checkpoint || E.halo.on || E.alch) return false;
  if (E.g.N > 65536) return true;
  for (const auto& op : E.ops)
    if (const auto* cv = dynamic_cast<const CConv*>(op.get());
        cv && (cv->sm86_receiver || (cv->sm80_receiver && sizeof(fp) == 4))) return false;
  return true;
}

// untiled_grads: an untiled call with gradients, which allocates dE/dvec anyway
int64_t conv_loc_bytes(const CudaEngineImpl& E, int64_t edges, bool untiled_grads) {
  if (!conv_loc_env()) return 0;
  auto& Em = const_cast<CudaEngineImpl&>(E);
  for (const auto& op : E.ops)
    if (const auto* cv = dynamic_cast<const CConv*>(op.get()); cv && cv->loc_able(Em)) {
      const int64_t each = sizeof(int32_t) + 2 * sizeof(fp), order = 3 * sizeof(int32_t) + 2 * sizeof(fp);
      if (!conv_order_env()) return edges * each;
      if (untiled_grads && conv_order_shared(E)) return edges * (each + std::max<int64_t>(0, order - 24));
      return edges * (each + order);
    }
  return 0;
}

// One buffer for every conv: each pass locates its view's edges just before it runs. Alternating compositions
// can change the edge count by more than 1.5x every call. Retain small untiled buffers across switches (under
// 8 MiB including allocation slack, ordered locations and fp64). Larger and tiled buffers keep the 1.5x rule.
void conv_loc_prepare(CudaEngineImpl& E, int64_t Ne, bool tiled, bool grads) {
  const int64_t need = tiled ? E.tile_max_edges : Ne;
  const bool any = need > 0 && conv_loc_bytes(E, 1) != 0;
  const bool was = std::exchange(E.ord_shared, any && !tiled && (grads || E.g_vec.p) && conv_order_shared(E));
  if (!any) {
    if (E.loc_q.p) E.stale_graph();
    E.loc_q = DBuf<int32_t>();
    E.loc_t = DBuf<fp>();
    E.loc_o = DBuf<int32_t>();
    E.loc_ot = DBuf<fp>();
    return;
  }
  if (was == E.ord_shared && int64_t(E.loc_q.n) >= need &&
      ((!tiled && E.loc_q.n <= (size_t(1) << 17)) || int64_t(E.loc_q.n) <= need + need / 2))
    return;
  E.loc_q = DBuf<int32_t>();  // free before growing
  E.loc_t = DBuf<fp>();
  E.loc_o = DBuf<int32_t>();
  E.loc_ot = DBuf<fp>();
  E.loc_q.ensure(size_t(need));
  E.loc_t.ensure_exact(size_t(2 * E.loc_q.n));  // (loc_q.n has the headroom already)
  if (conv_order_env() && !E.ord_shared) {
    E.loc_o.ensure_exact(size_t(3 * E.loc_q.n));
    E.loc_ot.ensure_exact(size_t(2 * E.loc_q.n));
  }
  E.stale_graph();
}

std::unique_ptr<COp> make_cuda_conv_op(const std::string& kind, const Params& p) {
  if (kind == "conv") return std::make_unique<CConv>(p);
  return nullptr;
}

void preload_conv() {
  cudaFuncAttributes attr;
  (void)cudaFuncGetAttributes(&attr, k_sym_check);
}

}  // namespace TM_NS
}  // namespace turbomace
