// CUDA engine, edge stage: radial functions (spline tables or the exact radial MLP), edge_sum and node_div
// (density blocks), ZBL and the attention block's edge MLP (see cuda_engine_impl.cuh).

#include "cuda_engine_impl.cuh"
#include "turbomace/cuda_preload.hpp"
#include "cuda_kernels_common.cuh"

#include <limits>

namespace turbomace {
namespace TM_NS {
namespace {

// ============================================================================ kernels

// node_div over a whole feature value: nb blocks with (off, width) per node.
// One thread block per node; threads stride over the node's features (coalesced).
__global__ void k_node_div(int64_t N, int nb, const int64_t* boff, const int64_t* bw, fp a,
                           fp b, const fp* rho, const fp* x, fp* y) {
  const int64_t n = blockIdx.x;
  const fp inv = 1.0 / (a * rho[n] + b);
  for (int k = 0; k < nb; ++k) {
    const int64_t base = N * boff[k] + n * bw[k];
    for (int64_t q = threadIdx.x; q < bw[k]; q += blockDim.x) y[base + q] = x[base + q] * inv;
  }
}
__global__ void k_node_div_bwd(int64_t N, int nb, const int64_t* boff, const int64_t* bw, fp a,
                               fp b, const fp* rho, const fp* y, const fp* gy,
                               fp* gx, fp* grho, bool set_gx, bool set_grho = false) {
  __shared__ fp wsum[32];
  const int64_t n = blockIdx.x;
  const fp inv = 1.0 / (a * rho[n] + b);
  fp acc = 0;
  for (int k = 0; k < nb; ++k) {
    const int64_t base = N * boff[k] + n * bw[k];
    for (int64_t q = threadIdx.x; q < bw[k]; q += blockDim.x) {
      const fp g = gy[base + q];  // (read once: gx may be gy, scaled in place by a folded node_div)
      if (gx) gx[base + q] = (set_gx ? fp(0) : gx[base + q]) + g * inv;
      acc += g * y[base + q];
    }
  }
  if (!grho) return;  // uniform
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    fp t = 0;
    for (int w = 0; w < int(blockDim.x >> 5); ++w) t += wsum[w];  // fixed order: deterministic
    grho[n] = (set_grho ? fp(0) : grho[n]) + -a * t * inv;  // (set: from a zero in a register, the same bits)
  }
}

// Vectorised node_div (density follow-up, TM_NODE_DIV=0 for the kernels above): the block table is a
// kernel argument (no int64 loads per block), and the node's features move as 16-byte vectors (float4 / double2)
// when every block offset and width is a multiple of the vector width and the buffers are 16-byte aligned.
// The per-node sum of the backward is reduced in the same fixed order as k_node_div_bwd (per-thread partials,
// warp shuffle, warps in order), but each thread's partial covers V consecutive elements, so the rounding
// differs from the scalar kernel.
constexpr int kNdMaxBlocks = 8;
struct NdBlocks {
  int nb;
  int64_t off[kNdMaxBlocks], w[kNdMaxBlocks];  // in vectors of V elements
};
template <int V> struct NdVec;
template <> struct NdVec<4> { using T = float4; };
template <> struct NdVec<2> { using T = double2; };
__device__ __forceinline__ float4 nd_scale(float4 v, float s) { return make_float4(v.x * s, v.y * s, v.z * s, v.w * s); }
__device__ __forceinline__ double2 nd_scale(double2 v, double s) { return make_double2(v.x * s, v.y * s); }
__device__ __forceinline__ float nd_dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ double nd_dot(double2 a, double2 b) { return a.x * b.x + a.y * b.y; }
__device__ __forceinline__ float4 nd_fma(float4 g, float s, float4 c) {
  return make_float4(c.x + g.x * s, c.y + g.y * s, c.z + g.z * s, c.w + g.w * s);
}
__device__ __forceinline__ double2 nd_fma(double2 g, double s, double2 c) { return make_double2(c.x + g.x * s, c.y + g.y * s); }

template <int V>
__global__ void k_node_div_v(int64_t N, NdBlocks B, fp a, fp b, const fp* __restrict__ rho, const fp* x,
                             fp* y) {  // (x may be y: a folded node_div in place)
  using T = typename NdVec<V>::T;
  const int64_t n = blockIdx.x;
  const fp inv = fp(1) / (a * rho[n] + b);
  const T* xv = reinterpret_cast<const T*>(x);
  T* yv = reinterpret_cast<T*>(y);
  for (int k = 0; k < B.nb; ++k) {
    const int64_t base = N * B.off[k] + n * B.w[k];
    for (int64_t q = threadIdx.x; q < B.w[k]; q += blockDim.x) yv[base + q] = nd_scale(xv[base + q], inv);
  }
}
// The edge_sum backward of rho's producer, fused into the node_div backward (TM_NODE_DIV=2, the default, when
// rho has no other consumer and the plan is untiled): dE/dr[e] += dE/drho[n] * d(rho column)/dr for the node's
// edges, with the same dE/drho value and the same per-edge arithmetic as k_edge_sum's backward.
struct NdEdgeSum {
  const fp* Wm = nullptr;  // exact radial MLP: materialised value / d/dr ([E, n_out]); else the spline table
  const fp* dWm = nullptr;
  int64_t col = 0;
  RowRange rows{};
  const int32_t *snd = nullptr, *species = nullptr, *species_r = nullptr;
  const double* r = nullptr;
  fp* gr = nullptr;
};
template <int V, bool ES = false>
__global__ void k_node_div_bwd_v(int64_t N, NdBlocks B, fp a, fp b, const fp* __restrict__ rho, const fp* __restrict__ y,
                                 const fp* gy, fp* gx, fp* grho, bool set_gx, DSpline sp,  // (gx may be gy)
                                 NdEdgeSum es, bool set_grho = false) {
  using T = typename NdVec<V>::T;
  __shared__ fp wsum[32];
  __shared__ fp go_s;
  const int64_t n = blockIdx.x;
  const fp inv = fp(1) / (a * rho[n] + b);
  const T* yv = reinterpret_cast<const T*>(y);
  const T* gyv = reinterpret_cast<const T*>(gy);
  T* gxv = reinterpret_cast<T*>(gx);
  fp acc = 0;
  for (int k = 0; k < B.nb; ++k) {
    const int64_t base = N * B.off[k] + n * B.w[k];
    for (int64_t q = threadIdx.x; q < B.w[k]; q += blockDim.x) {
      const T g = gyv[base + q];
      if (gx) gxv[base + q] = set_gx ? nd_scale(g, inv) : nd_fma(g, inv, gxv[base + q]);
      if (grho) acc += nd_dot(g, yv[base + q]);
    }
  }
  if (!grho) return;  // uniform
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    fp t = 0;
    for (int w = 0; w < int(blockDim.x >> 5); ++w) t += wsum[w];  // fixed order: deterministic
    if constexpr (ES) go_s = fp(0) + -a * t * inv;  // as the zeroed rho gradient plus this op's term
    else grho[n] = (set_grho ? fp(0) : grho[n]) + -a * t * inv;
  }
  if constexpr (ES) {
    __syncthreads();
    const fp go = go_s;
    for (int64_t e = es.rows.begin[n] + threadIdx.x, last = es.rows.end[n]; e < last; e += blockDim.x) {
      if (es.Wm) {
        if (es.r[e] >= sp.r_cut) continue;
        es.gr[e] += go * es.dWm[e * sp.n_out + es.col];
        continue;
      }
      const fp* row;
      fp tt, ih;
      if (!sp.locate(es.species[es.snd[e]], es.species_r[n], es.r[e], row, tt, ih)) continue;
      es.gr[e] += go * sp.der(row, tt, ih, es.col);
    }
  }
}

// node_div forward with rho's edge_sum forward fused in (TM_NODE_DIV=2, untiled plans without checkpointing):
// warp 0 sums the node's edges exactly as k_edge_sum's warp does (lane stride, then the same shuffle tree), writes
// rho[n] and the other warps wait for 1 / (a rho + b).
template <int V>
__global__ void k_node_div_es_v(int64_t N, NdBlocks B, fp a, fp b, fp* __restrict__ rho, const fp* __restrict__ x,
                                fp* __restrict__ y, DSpline sp, NdEdgeSum es) {
  using T = typename NdVec<V>::T;
  __shared__ fp inv_s;
  const int64_t n = blockIdx.x;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    fp s = 0;
    for (int64_t e = es.rows.begin[n] + lane, last = es.rows.end[n]; e < last; e += 32) {
      if (es.Wm) {
        if (es.r[e] >= sp.r_cut) continue;
        s += es.Wm[e * sp.n_out + es.col];
        continue;
      }
      const fp* row;
      fp t, ih;
      if (!sp.locate(es.species[es.snd[e]], es.species_r[n], es.r[e], row, t, ih)) continue;
      s += sp.val(row, t, es.col);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) {
      rho[n] = s;
      inv_s = fp(1) / (a * s + b);
    }
  }
  __syncthreads();
  const fp inv = inv_s;
  const T* xv = reinterpret_cast<const T*>(x);
  T* yv = reinterpret_cast<T*>(y);
  for (int k = 0; k < B.nb; ++k) {
    const int64_t base = N * B.off[k] + n * B.w[k];
    for (int64_t q = threadIdx.x; q < B.w[k]; q += blockDim.x) yv[base + q] = nd_scale(xv[base + q], inv);
  }
}

// one warp per node: lanes stride over the node's edges, fixed-order shuffle sum (deterministic)
__device__ __forceinline__ fp warp_sum(fp s) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  return s;
}
// Wm/dWm (exact radial MLP): materialised [E, sp.n_out] values and d/dr instead of the table
__global__ void k_edge_sum(int64_t N, DSpline sp, const fp* Wm, const fp* dWm, int64_t col, RowRange rows,
                           const int32_t* snd, const int32_t* species, const int32_t* species_r,
                           const double* r, const fp* go, fp* rho, fp* gr) {
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  fp s = 0;
  for (int64_t e = rows.begin[n] + lane, last = rows.end[n]; e < last; e += 32) {
    if (Wm) {
      if (r[e] >= sp.r_cut) continue;
      if (go) gr[e] += go[n] * dWm[e * sp.n_out + col];
      else s += Wm[e * sp.n_out + col];
      continue;
    }
    const fp* row;
    fp t, ih;
    if (!sp.locate(species[snd[e]], species_r[n], r[e], row, t, ih)) continue;
    if (go) gr[e] += go[n] * sp.der(row, t, ih, col);
    else s += sp.val(row, t, col);
  }
  if (!go) {
    s = warp_sum(s);
    if (lane == 0) rho[n] = s;
  }
}
// TM_EDGE_SUM2 (#746): two edge_sum columns c1, c2 of one radial in one launch (fuse_edge_sums): each column's lanes,
// order and shuffle tree as k_edge_sum's, so the same rho bits; backward, dE/dr[e] += go2 R2' then += go1 R1' (the
// order the separate backwards added them in, the second layer's first)
__global__ void k_edge_sum2(int64_t N, DSpline sp, const fp* Wm, const fp* dWm, int64_t c1, int64_t c2,
                            RowRange rows, const int32_t* snd, const int32_t* species,
                            const int32_t* species_r, const double* r, const fp* go1, const fp* go2, fp* rho1,
                            fp* rho2, fp* gr) {
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  fp s1 = 0, s2 = 0;
  for (int64_t e = rows.begin[n] + lane, last = rows.end[n]; e < last; e += 32) {
    if (Wm) {
      if (r[e] >= sp.r_cut) continue;
      if (go1) {
        gr[e] += go2[n] * dWm[e * sp.n_out + c2];
        gr[e] += go1[n] * dWm[e * sp.n_out + c1];
      } else {
        s1 += Wm[e * sp.n_out + c1];
        s2 += Wm[e * sp.n_out + c2];
      }
      continue;
    }
    const fp* row;
    fp t, ih;
    if (!sp.locate(species[snd[e]], species_r[n], r[e], row, t, ih)) continue;
    if (go1) {
      gr[e] += go2[n] * sp.der(row, t, ih, c2);
      gr[e] += go1[n] * sp.der(row, t, ih, c1);
    } else {
      s1 += sp.val(row, t, c1);
      s2 += sp.val(row, t, c2);
    }
  }
  if (!go1) {
    s1 = warp_sum(s1);
    s2 = warp_sum(s2);
    if (lane == 0) {
      rho1[n] = s1;
      rho2[n] = s2;
    }
  }
}
// Alchemical edge weights w: rho_n = sum_e w_e R_e (forward, go null; the lanes' order of k_edge_sum); the
// backward adds go w_e dR_e/dr to dE/dr and go R_e to dE/dw_e (ga, float64; each edge has one receiver: no race)
__global__ void k_edge_sum_alch(int64_t N, DSpline sp, const fp* Wm, const fp* dWm, int64_t col,
                                RowRange rows, const int32_t* snd, const int32_t* species,
                                const int32_t* species_r, const double* r, const double* __restrict__ w,
                                const fp* go, fp* rho, fp* gr, double* ga) {
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  fp s = 0;
  for (int64_t e = rows.begin[n] + lane, last = rows.end[n]; e < last; e += 32) {
    fp v, d = 0;
    if (Wm) {
      if (r[e] >= sp.r_cut) continue;
      v = Wm[e * sp.n_out + col];
      if (go) d = dWm[e * sp.n_out + col];
    } else {
      const fp* row;
      fp t, ih;
      if (!sp.locate(species[snd[e]], species_r[n], r[e], row, t, ih)) continue;
      v = sp.val(row, t, col);
      if (go) d = sp.der(row, t, ih, col);
    }
    if (go) {
      gr[e] += go[n] * (fp(w[e]) * d);
      ga[e] += double(go[n]) * double(v);
    } else {
      s += fp(w[e]) * v;
    }
  }
  if (!go) {
    s = warp_sum(s);
    if (lane == 0) rho[n] = s;
  }
}

// Per species pair (TM_ZBL_TABLE): the screening length (two pow per active edge before), the radii sum and the
// prefactor, computed once by k_zbl_pairs with the expressions d_zbl evaluated per edge, so the same bits.
struct ZblPair {
  double a, rs, pre;
};
struct ZblParams {
  double c[4];
  double a_exp, a_pref, r_cut;
  int p;
  int skip;  // TM_ZBL_SKIP (default 1): return before the exponentials beyond the covalent radii (exact zeros)
  int nel;   // elements (rows of the pair table)
  int f32;   // TM_ZBL_F32 (#746; fp32 engines): the potential in float arithmetic (d_zbl_f32), not double
  int fast;  // TM_ZBL_FAST (#746; double arithmetic): u^p by multiplications, r / a once (rounding level)
  const double* radii;
  const double* Z;
  const ZblPair* pairs;  // nel x nel, or null: per-edge evaluation
};
__device__ void d_poly_cutoff(double r, double r_max, int p, double& f, double& df) {
  if (r >= r_max) {
    f = df = 0;
    return;
  }
  const double u = r / r_max, up = pow(u, double(p));
  const double c1 = (p + 1.0) * (p + 2.0) / 2.0, c2 = p * (p + 2.0), c3 = p * (p + 1.0) / 2.0;
  f = 1.0 - c1 * up + c2 * up * u - c3 * up * u * u;
  df = u == 0 ? 0.0 : (-c1 * p * up / u + c2 * (p + 1) * up - c3 * (p + 2) * up * u) / r_max;
}
__device__ __forceinline__ ZblPair d_zbl_pair(const ZblParams& z, int si, int ri) {
  const double Zu = z.Z[si], Zv = z.Z[ri];
  return {z.a_pref * 0.529 / (pow(Zu, z.a_exp) + pow(Zv, z.a_exp)), z.radii[si] + z.radii[ri], 0.5 * 14.3996 * Zu * Zv};
}
__global__ void k_zbl_pairs(ZblParams z, ZblPair* out) {
  const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < z.nel * z.nel) out[i] = d_zbl_pair(z, i / z.nel, i % z.nel);
}
// TM_ZBL_F32: the pair's potential and its derivative in float arithmetic (fp32 engines: as precise as the rest of
// the model; the double exponentials and pow were most of MACE-MPA-0's ZBL time on BaTiO3): the same expressions,
// u^p by multiplications; results change at fp32 rounding level. The cut-offs are tested in double as d_zbl's.
__device__ void d_zbl_f32(const ZblParams& z, const ZblPair& Q, double rd, double& V, double& dV) {
  const float B[4] = {3.2f, 0.9423f, 0.4028f, 0.2016f};
  const float r = float(rd), a = float(Q.a);
  float phi = 0, dphi = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float t = float(z.c[k]) * expf(-B[k] * r / a);
    phi += t;
    dphi += -B[k] / a * t;
  }
  float env = 0, denv = 0;
  if (rd < Q.rs) {
    const int p = z.p;
    const float rm = float(Q.rs), u = r / rm;
    float up = 1;
    for (int i = 0; i < p; ++i) up *= u;
    const float c1 = (p + 1.0f) * (p + 2.0f) / 2.0f, c2 = p * (p + 2.0f), c3 = p * (p + 1.0f) / 2.0f;
    env = 1.0f - c1 * up + c2 * up * u - c3 * up * u * u;
    denv = u == 0 ? 0.0f : (-c1 * p * up / u + c2 * (p + 1) * up - c3 * (p + 2) * up * u) / rm;
  }
  const float pre = float(Q.pre);
  V = double(pre * phi / r * env);
  dV = double(pre * ((dphi / r - phi / (r * r)) * env + phi / r * denv));
}
// A specialised launch with a prepared pair table never uses the
// per-edge fallback with its two powers of the atomic numbers.
template <bool TABLE = false>
__device__ void d_zbl(const ZblParams& z, int si, int ri, double r, double& V, double& dV) {
  V = dV = 0;
  if (r >= z.r_cut) return;
  const ZblPair P = (TABLE || z.pairs) ? z.pairs[si * z.nel + ri] : ZblPair{0, z.radii[si] + z.radii[ri], 0};
  if (z.skip && r >= P.rs) return;
  const double B[4] = {3.2, 0.9423, 0.4028, 0.2016};
  const ZblPair Q = (TABLE || z.pairs) ? P : d_zbl_pair(z, si, ri);
  if (z.f32) {
    d_zbl_f32(z, Q, r, V, dV);
    return;
  }
  if (z.fast) {  // (TM_ZBL_FAST: pow and four divisions were most of the double evaluation)
    const double ia = 1.0 / Q.a, x = r * ia;
    double phi = 0, dphi = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const double t = z.c[k] * exp(-B[k] * x);
      phi += t;
      dphi += -B[k] * ia * t;
    }
    double env = 0, denv = 0;
    if (r < Q.rs) {
      const int p = z.p;
      const double irs = 1.0 / Q.rs, u = r * irs;
      double up = 1;
      for (int i = 0; i < p; ++i) up *= u;
      const double c1 = (p + 1.0) * (p + 2.0) / 2.0, c2 = p * (p + 2.0), c3 = p * (p + 1.0) / 2.0;
      env = 1.0 - c1 * up + c2 * up * u - c3 * up * u * u;
      denv = u == 0 ? 0.0 : (-c1 * p * up / u + c2 * (p + 1) * up - c3 * (p + 2) * up * u) * irs;
    }
    const double ir = 1.0 / r, pre = Q.pre;
    V = pre * phi * ir * env;
    dV = pre * ((dphi * ir - phi * ir * ir) * env + phi * ir * denv);
    return;
  }
  const double a = Q.a;
  double phi = 0, dphi = 0;
  for (int k = 0; k < 4; ++k) {
    const double t = z.c[k] * exp(-B[k] * r / a);
    phi += t;
    dphi += -B[k] / a * t;
  }
  double env, denv;
  d_poly_cutoff(r, Q.rs, z.p, env, denv);
  const double pre = Q.pre;
  V = pre * phi / r * env;
  dV = pre * ((dphi / r - phi / (r * r)) * env + phi / r * denv);
}
// dv (TM_ZBL_DV_WARP, #746): as k_zbl_blk's, the forward stores every edge's dV/dr and the backward reads it (the
// same values, so the same bits): MACE-MPA-0's backward pass then reads 8 bytes per edge instead of evaluating the
// potential again (the exponentials of every pair inside its covalent radii: most of BaTiO3's edges)
__global__ void k_zbl(int64_t N, ZblParams z, RowRange rows, const int32_t* snd,
                      const int32_t* species, const int32_t* species_r, const double* r, const fp* go,
                      fp* o, fp* gr, double* dv = nullptr) {
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  fp s = 0;
  for (int64_t e = rows.begin[n] + lane, last = rows.end[n]; e < last; e += 32) {
    double V, dV;
    if (go && dv) {
      V = 0;
      dV = dv[e];
    } else {
      d_zbl(z, species[snd[e]], species_r[n], r[e], V, dV);
      if (!go && dv) dv[e] = dV;
    }
    if (go && (!z.skip || dV != 0)) gr[e] += go[n] * dV;
    s += V;
  }
  if (!go) {
    s = warp_sum(s);
    if (lane == 0) o[n] = s;
  }
}
// Alchemical edge weights w: each edge's pair energy times w_e, summed in float64 (forward, go null); the
// backward adds go w_e dV/dr to dE/dr and go V_e to dE/dw_e (ga). One warp per node, fixed order.
__global__ void k_zbl_alch(int64_t N, ZblParams z, RowRange rows, const int32_t* snd, const int32_t* species,
                           const int32_t* species_r, const double* r, const double* __restrict__ w, const fp* go,
                           fp* o, fp* gr, double* ga) {
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  double s = 0;
  for (int64_t e = rows.begin[n] + lane, last = rows.end[n]; e < last; e += 32) {
    double V, dV;
    d_zbl(z, species[snd[e]], species_r[n], r[e], V, dV);
    if (go) {
      gr[e] += fp(double(go[n]) * (w[e] * dV));
      ga[e] += double(go[n]) * V;
    } else {
      s += w[e] * V;
    }
  }
  if (!go) {
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) s += __shfl_down_sync(0xffffffffu, s, k);
    if (lane == 0) o[n] = fp(s);
  }
}

// One block of ZB threads per node (TM_ZBL_BLOCK, small graphs): thread t evaluates edges rows.begin[n] + t, + ZB, ... at once, the
// warp-per-node kernel above walks them 32 at a time (a ZBL evaluation is ~2 us of double-precision exp/pow, so its 3-4 serial
// rounds, each as slow as its slowest lane, were ~18 us at 135 atoms). The forward adds the values in the order of the
// warp kernel (lane l: its edges l, l + 32, ... in sequence, then the same shuffle tree), through shared memory: same bits.
constexpr int ZB = 128;
// dv (TM_ZBL_DV): the forward stores every edge's dV/dr and the backward reads it instead of evaluating the
// potential again (the same values, so the same bits)
__global__ void __launch_bounds__(ZB) k_zbl_blk(int64_t N, ZblParams z, RowRange rows, const int32_t* snd,
                                                const int32_t* species, const int32_t* species_r, const double* r,
                                                const fp* go, fp* o, fp* gr, double* dv = nullptr) {
  const int64_t n = blockIdx.x;
  const int t = threadIdx.x;
  const int64_t e0 = rows.begin[n], e1 = rows.end[n];
  if (go) {
    for (int64_t e = e0 + t; e < e1; e += ZB) {
      double V, dV;
      if (dv) dV = dv[e];
      else d_zbl(z, species[snd[e]], species_r[n], r[e], V, dV);
      if (!z.skip || dV != 0) gr[e] += go[n] * dV;
    }
    return;
  }
  __shared__ double sv[ZB];
  fp s = 0;
  for (int64_t c = e0; c < e1; c += ZB) {
    double V = 0, dV;
    if (c + t < e1) {
      d_zbl(z, species[snd[c + t]], species_r[n], r[c + t], V, dV);
      if (dv) dv[c + t] = dV;
    }
    sv[t] = V;
    __syncthreads();
    if (t < 32) {
#pragma unroll
      for (int j = 0; j < ZB / 32; ++j)
        if (c + 32 * j + t < e1) s += sv[32 * j + t];
    }
    __syncthreads();
  }
  if (t < 32) {
    s = warp_sum(s);
    if (t == 0) o[n] = s;
  }
}

// TM_ZBL_ES (#746; 0 off): the ZBL op's forward in the TM_EDGE_SUM2 forward of MACE-MPA-0's two densities (k_edge_sum2
// with the pair energy: one walk over the edges, row pointers, senders, species and distances read once, not twice).
// Each sum keeps its lanes, order and shuffle tree (k_edge_sum2's, k_zbl's), so rho and the pair energies have the
// same bits; dv (TM_ZBL_DV) is stored for every edge as k_zbl stores it. Backward (TM_ZBL_BWD_ES, #746; 0 off), zgo
// set: dE/dr[e] += go2 R2' then += go1 R1' (k_edge_sum2's order), then += zgo dV (k_zbl's term, dV read from the
// forward's dv) in the same launch, before the conv basis's backward adds its terms instead of after: dE/dr changes at
// rounding level. BWD is a template argument: the backward has no potential code (fewer registers).

// zbl_active: whether d_zbl evaluates the potential at all (else V = dV = 0 exactly): within the cutoff and, with
// TM_ZBL_SKIP, within the pair's covalent radii (d_zbl's tests)
__device__ __forceinline__ bool zbl_active(const ZblParams& z, int si, int ri, double r) {
  if (r >= z.r_cut) return false;
  return !z.skip || r < (z.pairs ? z.pairs[si * z.nel + ri].rs : z.radii[si] + z.radii[ri]);
}
// dv_act (with the backward fused too, TM_ZBL_BWD_ES): dv is stored and read only for the edges where the potential is
// evaluated (zbl_active; the others' dV is an exact zero, skipped by k_zbl's backward too): MACE-MPA-0 on silicon
// stores and reads no dv at all.
// Rank the first and second half of a receiver in opposite directions.
// The low byte breaks ties by input order, including inactive edges.
__device__ __forceinline__ void sort_density_keys(unsigned (&keys)[2], int lane) {
#pragma unroll
  for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
    for (int gap = width / 2; gap; gap /= 2) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const unsigned other = __shfl_xor_sync(0xffffffff, keys[j], gap);
        const bool descending = ((lane + 32 * j) & width) != 0;
        const bool high = descending != ((lane & gap) != 0);
        keys[j] = high ? max(keys[j], other) : min(keys[j], other);
      }
    }
  }
  {
    const unsigned low = min(keys[0], keys[1]);
    keys[1] = max(keys[0], keys[1]);
    keys[0] = low;
#pragma unroll
    for (int gap = 16; gap; gap /= 2) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const unsigned other = __shfl_xor_sync(0xffffffff, keys[j], gap);
        keys[j] = lane & gap ? max(keys[j], other) : min(keys[j], other);
      }
    }
  }
}

// Both density schedules can populate k_conv_loc's ordered records.
// The two-warp backward can also consume cached per-edge records.
using ZLoc2 = std::conditional_t<std::is_same_v<fp, float>, float2, double2>;
struct ZLoc {
  int* q;
  ZLoc2* t;
  int* ord;
  ZLoc2* ot;
  int os;
  int element = -1;  // sole prepared species in the single-element density pass
};
// Only the split forward needs a second descriptor. Ordinary launches keep
// the smaller argument list, including the density backward.
struct SplitLoc : ZLoc {
  DSpline conv;
};
// Rank (row, original index) stably. Skin edges sort last and rows
// longer than 256 keep their input order, as in k_conv_loc.
__device__ __forceinline__ void rank_density_locations(ZLoc loc, const unsigned* loc_keys, const int32_t* snd,
                                                       int first, int deg, int start, int stride) {
  for (int i = start; i < deg; i += stride) {
    int rank = i;
    if (deg <= 256) {
      const unsigned ki = loc_keys[i];
      rank = 0;
      for (int j = 0; j < (deg + 3) / 4; ++j) {
        const uint4 kv = reinterpret_cast<const uint4*>(loc_keys)[j];
        rank += (kv.x < ki) + (kv.y < ki) + (kv.z < ki) + (kv.w < ki);
      }
    }
    const int e = first + i, p = first + rank;
    loc.ord[p] = e;
    loc.ord[p + loc.os] = snd[e];
    loc.ord[p + 2 * loc.os] = loc.q[e];
    loc.ot[p] = loc.t[e];
  }
}

template <bool BWD, bool TWO = false, bool LOC = false, bool SINGLE = false, bool PACKED = false,
          bool TABLE5 = false, bool SPLIT = false>
__global__ void k_edge_sum2_zbl(int64_t N, DSpline sp, const fp* Wm, const fp* dWm, int64_t c1, int64_t c2,
                                RowRange rows, const int32_t* snd, const int32_t* species,
                                const int32_t* species_r, const double* r, const fp* go1, const fp* go2, fp* rho1,
                                fp* rho2, fp* gr, ZblParams z, fp* zo, const fp* zgo, double* dv, int dv_act,
                                std::conditional_t<SPLIT, SplitLoc, ZLoc> loc) {
  // (BWD: go1 set and dv stored, no evaluation of the potential: separate code, fewer registers)
  const int64_t n = TWO ? int64_t(blockIdx.x) : (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  fp s1 = 0, s2 = 0, sz = 0;
  // The packed launch checks the ZBL settings on the
  // host. Keep the spline descriptor read-only apart from the grid flag.
  if constexpr (PACKED) {
    if constexpr (TABLE5) z.p = 5;
    z.f32 = sizeof(fp) == 4;
    z.fast = z.skip = 1;
    c1 = 0;
    c2 = 1;
  }
  // The location writer needs the same descriptor as convolution. Avoid
  // copying the entire descriptor to local memory by leaving it read-only.
  if constexpr (SINGLE && !LOC) sp.pseg = nullptr;  // one shared grid
  const bool second = TWO && threadIdx.x >= 32;
  // For shells up to 64 edges each warp loads at most one edge per lane.
  // Retain the serial lane sum on longer rows, including dense outliers.
  const int64_t first = rows.begin[n], last = rows.end[n];
  const bool two = TWO && (BWD || last - first <= 64);
  const int64_t start = second && !two ? last : first + (two ? int(threadIdx.x) : lane);
  double tail_v = 0;
  __shared__ __align__(16) unsigned loc_buffer[LOC && !BWD ? (TWO ? 256 : 4 * 256) : 1];
  unsigned* loc_keys = loc_buffer;
  // One row per block (two warps) or four independent rows per block.
  if constexpr (LOC && !BWD && !TWO) loc_keys += 256 * (threadIdx.x >> 5);
  const int deg = int(last - first);
  if constexpr (LOC && !BWD) {
    const int i = TWO ? int(threadIdx.x) : lane;
    if (deg <= 256 && i < 3 && deg + i < 256) loc_keys[deg + i] = 0xffffffffu;
  }
  for (int64_t e = start; e < last; e += two ? 64 : 32) {
    const int ri = SINGLE ? loc.element : species_r[n];
    const int si = SINGLE ? ri : species[snd[e]];
    const double re = r[e];
    fp g = 0;  // (BWD: dE/dr[e] in a register, its additions in k_edge_sum2's and k_zbl's order)
    bool gw = false;
    if (!BWD) {  // the pair energy first: every edge, as k_zbl (the densities' loop may skip edges past the cutoff)
      double V, dV;
      d_zbl<TABLE5>(z, si, ri, re, V, dV);
      if (dv && (!dv_act || zbl_active(z, si, ri, re))) dv[e] = dV;
      // The block ZBL kernel rounds V to double through shared memory
      // before adding it to the fp accumulator. Keep that rounding even
      // for long rows where a lane can visit several active pairs.
      if (second) tail_v = V;
      else if constexpr (TWO) sz = fp(__dadd_rn(double(sz), V));
      else sz += V;
    }
    if (!SINGLE && !PACKED && Wm) {
      if (re < sp.r_cut) {
        if (BWD) {
          g = gr[e];
          g += go2[n] * dWm[e * sp.n_out + c2];
          g += go1[n] * dWm[e * sp.n_out + c1];
          gw = true;
        } else {
          s1 += Wm[e * sp.n_out + c1];
          s2 += Wm[e * sp.n_out + c2];
        }
      }
    } else {
      const fp* row;
      fp t, ih;
      bool active;
      if constexpr (!LOC) {
        active = sp.locate(si, ri, re, row, t, ih);
      } else {
        long long q = -1;
        if constexpr (BWD) {
          q = loc.q[e];
          const ZLoc2 tt = loc.t[e];
          t = tt.x;
          ih = tt.y;
        } else {
          t = ih = 0;
          if constexpr (SPLIT) {
            if (!loc.conv.locate_q(si, ri, re, q, t, ih)) q = -1;
          } else if (!sp.locate_q(si, ri, re, q, t, ih)) q = -1;
          loc.q[e] = int(q);
          loc.t[e] = ZLoc2{t, ih};
          if (deg <= 256)
            loc_keys[e - first] = ((q < 0 ? 0xffffffu : unsigned(q)) << 8) | unsigned(e - first);
        }
        if constexpr (SPLIT) {
          // Only the final convolution can consume the cached (q, t, ih).
          active = sp.locate(si, ri, re, row, t, ih);
        } else {
          active = q >= 0;
          if (active) row = sp.table + q * 4 * sp.n_out;
        }
      }
      if (active) {
        if (BWD) {
          g = gr[e];
          g += go2[n] * sp.der(row, t, ih, c2);
          g += go1[n] * sp.der(row, t, ih, c1);
          gw = true;
        } else {
          s1 += sp.val(row, t, c1);
          s2 += sp.val(row, t, c2);
        }
      }
    }
    if (BWD && (!dv_act || zbl_active(z, si, ri, re))) {  // k_zbl's backward term (from the stored dv)
      const double dV = dv[e];
      if (!z.skip || dV != 0) {
        if (!gw) g = gr[e];
        g += zgo[n] * dV;
        gw = true;
      }
    }
    if (BWD && gw) gr[e] = g;
  }
  if (!BWD) {
    if constexpr (TWO) {
      __shared__ fp a[32], b[32];
      __shared__ double v[32];
      if (second) {
        a[lane] = s1;
        b[lane] = s2;
        v[lane] = tail_v;
      }
      __syncthreads();
      if constexpr (LOC)
        rank_density_locations(loc, loc_keys, snd, int(first), deg, int(threadIdx.x), 64);
      if (second) return;
      if (two && first + lane + 32 < last) {
        s1 += a[lane];
        s2 += b[lane];
        sz += v[lane];
      }
    } else if constexpr (LOC) {
      __syncwarp();
      if (deg <= 64) {
        // Sort two registers per lane. Padding follows every real edge,
        // even when all remaining edges are outside the cutoff.
        unsigned keys[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = lane + 32 * j;
          keys[j] = i < deg ? loc_keys[i] : 0xffffffffu;
        }
        sort_density_keys(keys, lane);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int i = lane + 32 * j;
          if (i >= deg) continue;
          const int e = int(first) + int(keys[j] & 255u), p = int(first) + i;
          const int row = int(keys[j] >> 8);
          loc.ord[p] = e;
          loc.ord[p + loc.os] = snd[e];
          loc.ord[p + 2 * loc.os] = row == 0xffffff ? -1 : row;
          loc.ot[p] = loc.t[e];
        }
      } else {
        rank_density_locations(loc, loc_keys, snd, int(first), deg, lane, 32);
      }
    }
    s1 = warp_sum(s1);
    s2 = warp_sum(s2);
    sz = warp_sum(sz);
    if (lane == 0) {
      rho1[n] = s1;
      rho2[n] = s2;
      zo[n] = sz;
    }
  }
}

// ---------------------------------------------------------------- edge MLP (Att block)
struct BasisDev {
  int basis, n_basis, cut_p, transform, apply_cutoff;
  fp prefactor, gcoeff, cut_rmax, tq, tp, ta, talpha;
  const fp* bw;
  const fp* radii;
};
__device__ void d_basis(const BasisDev& B, double r, int s, int t, fp* f, fp* df) {
  double c, dc;
  d_poly_cutoff(r, B.cut_rmax, B.cut_p, c, dc);
  fp x = r, dx = 1;
  if (B.transform == 1) {
    const fp r0 = 0.5 * (B.radii[s] + B.radii[t]), u = r / r0;
    const fp A = B.ta * pow(u, B.tq), Bq = 1 + pow(u, B.tq - B.tp);
    const fp dA = B.ta * B.tq * pow(u, B.tq - 1) / r0;
    const fp dB = (B.tq - B.tp) * pow(u, B.tq - B.tp - 1) / r0;
    const fp fq = A / Bq, dfq = (dA * Bq - A * dB) / (Bq * Bq);
    x = 1 / (1 + fq);
    dx = -dfq * x * x;
  } else if (B.transform == 2) {
    const fp r0 = B.radii[s] + B.radii[t];
    const fp p0 = 0.75 * r0, p1 = (4.0 / 3.0) * r0, m = 0.5 * (p0 + p1);
    const fp al = B.talpha / (p1 - p0), th = tanh(al * (r - m)), sx = 0.5 * (1 + th);
    x = p0 + (r - p0) * sx;
    dx = sx + (r - p0) * 0.5 * al * (1 - th * th);
  }
  if (B.basis == 0) {
    for (int k = 0; k < B.n_basis; ++k) {
      const fp w = B.bw[k], wx = w * x;
      fp b, db;
      if (fabs(wx) < 1e-6) {
        b = B.prefactor * w * (1 - wx * wx / 6);
        db = B.prefactor * w * (-w * wx / 3);
      } else {
        b = B.prefactor * sin(wx) / x;
        db = B.prefactor * (w * cos(wx) * x - sin(wx)) / (x * x);
      }
      f[k] = b;
      df[k] = db;
    }
  } else if (B.basis == 1) {
    for (int k = 0; k < B.n_basis; ++k) {
      const fp d = x - B.bw[k];
      f[k] = exp(B.gcoeff * d * d);
      df[k] = 2 * B.gcoeff * d * f[k];
    }
  } else {
    fp T0 = 1, T1 = x, U0 = 1, U1 = 2 * x;
    for (int n = 1; n <= B.n_basis; ++n) {
      f[n - 1] = T1;
      df[n - 1] = n * U0;
      const fp T2 = 2 * x * T1 - T0, U2 = 2 * x * U1 - U0;
      T0 = T1; T1 = T2; U0 = U1; U1 = U2;
    }
  }
  for (int k = 0; k < B.n_basis; ++k) {
    const fp b = f[k], db = df[k] * dx;
    if (B.apply_cutoff) {
      f[k] = b * c;
      df[k] = db * c + b * dc;
    } else {
      df[k] = db;
    }
  }
}
__global__ void k_mlp_feats(int64_t E, BasisDev B, const int32_t* snd, const int32_t* rcv,
                            const int32_t* species, const double* r, fp* F, fp* dF,
                            fp* cut, fp* dcut) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  d_basis(B, r[e], species[snd[e]], species[rcv[e]], F + e * B.n_basis, dF + e * B.n_basis);
  double c, dc;
  d_poly_cutoff(r[e], B.cut_rmax, B.cut_p, c, dc);
  cut[e] = c;
  dcut[e] = dc;
}
__global__ void k_mlp_addnodes(int64_t E, int64_t H, const int32_t* snd, const int32_t* rcv,
                               const fp* A, const fp* Bn, fp* Z) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= E * H) return;
  const int64_t e = i / H, k = i % H;
  Z[i] += A[int64_t(snd[e]) * H + k] + Bn[int64_t(rcv[e]) * H + k];
}
__global__ void k_mlp_out(int64_t E, int64_t K, fp r_max, int apply_cutoff, const double* r,
                          const fp* cut, const fp* Hl, fp* R) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= E * K) return;
  const int64_t e = i / K;
  const fp m = r[e] < r_max ? (apply_cutoff ? 1.0 : cut[e]) : 0.0;
  R[i] = m * Hl[i];
}
// G = mask * GR; dE/dr += dcut * <GR, Hl> (when the cutoff multiplies the output)
__global__ void k_mlp_gout(int64_t E, int64_t K, fp r_max, int apply_cutoff, const double* r,
                           const fp* cut, const fp* dcut, const fp* GR,
                           const fp* Hl, fp* G, fp* gr) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  const bool on = r[e] < r_max;
  const fp m = on ? (apply_cutoff ? 1.0 : cut[e]) : 0.0;
  fp acc = 0;
  for (int64_t k = 0; k < K; ++k) {
    G[e * K + k] = m * GR[e * K + k];
    acc += GR[e * K + k] * Hl[e * K + k];
  }
  if (on && !apply_cutoff) gr[e] += dcut[e] * acc;
}
__global__ void k_mlp_dact(int64_t n, int fn, fp cst, const fp* Z, fp* G) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) G[i] *= cst * d_dact(fn, Z[i]);
}
__global__ void k_mlp_gr(int64_t E, int nb, const fp* gF, const fp* dF, fp* gr) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  fp acc = 0;
  for (int k = 0; k < nb; ++k) acc += gF[e * nb + k] * dF[e * nb + k];
  gr[e] += acc;
}
// ---- lean edge MLP (att, TM_ATT_MLP=0 disables): the output layer's GEMM writes R directly. The output mask
// m_e (0 past r_max, cut(r) when the cutoff multiplies the output) scales the last hidden activation's rows
// instead of the [E, K] output, so neither the [E, K] pre-activation, its copy nor the [E, K] gradients exist.
__device__ __forceinline__ fp mlp_mask(double r, fp r_max, int apply_cutoff, fp c) {
  return r < r_max ? (apply_cutoff ? fp(1) : c) : fp(0);
}
// Z (+)= A[snd] + B[rcv] (when A), then H = mask * cst * act(Z) (mask when `masked`; act < 0: identity)
__global__ void k_mlp_act_fused(int64_t E, int64_t H, const int32_t* snd, const int32_t* rcv, const fp* A,
                                const fp* Bn, int fn, fp cst, int masked, fp r_max, int apply_cutoff,
                                const double* r, const fp* cut, fp* Z, fp* Hs) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= E * H) return;
  const int64_t e = i / H, k = i % H;
  fp z = Z[i];
  if (A) {
    z += A[int64_t(snd[e]) * H + k] + Bn[int64_t(rcv[e]) * H + k];
    Z[i] = z;
  }
  fp h = fn >= 0 ? cst * d_act(fn, z) : z;
  if (masked) h = mlp_mask(r[e], r_max, apply_cutoff, cut[e]) * h;
  Hs[i] = h;
}
// P = dE/d(masked last hidden activation) = GR W_out^T [E, w]: G = mask * P * cst * act'(Z), and (cutoff on the
// output) dE/dr += dcut * <P, cst * act(Z)> (= dcut * <GR, unmasked output>). One warp per edge.
__global__ void k_mlp_gact_last(int64_t E, int w, int fn, fp cst, fp r_max, int apply_cutoff, const double* r,
                                const fp* cut, const fp* dcut, const fp* P, const fp* Z, fp* G, fp* gr) {
  const int64_t e = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (e >= E) return;
  const bool on = r[e] < r_max;
  const fp m = on ? (apply_cutoff ? fp(1) : cut[e]) : fp(0);
  const bool want = on && !apply_cutoff;
  fp acc = 0;
  for (int k = lane; k < w; k += 32) {
    const int64_t i = e * w + k;
    const fp p = P[i], z = Z[i];
    if (want) acc += p * (fn >= 0 ? cst * d_act(fn, z) : z);
    fp g = m * p;
    if (fn >= 0) g *= cst * d_dact(fn, z);
    G[i] = g;
  }
  if (want) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) gr[e] += dcut[e] * acc;
  }
}
// gA[n] += sum over edges sent by n; gB[n] += sum over edges received by n
__global__ void k_mlp_gnodes(int64_t N, int64_t H, const int64_t* send_ptr, const int32_t* send_edges, int64_t sbase,
                             const int64_t* row_ptr, const fp* G, fp* gA, fp* gB) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * H) return;
  const int64_t n = i / H, k = i % H;
  if (gA) {
    fp a = 0;
    for (int64_t q = send_ptr[n]; q < send_ptr[n + 1]; ++q) a += G[(sbase + send_edges[q]) * H + k];
    gA[i] += a;
  }
  if (gB) {
    fp b = 0;
    for (int64_t e = row_ptr[n]; e < row_ptr[n + 1]; ++e) b += G[e * H + k];
    gB[i] += b;
  }
}
// ---------------------------------------------------------------- exact radial MLP
// radial="exact", or the fallback when the spline tables exceed the budget: the radial MLP of RadialOp::exact
// evaluated per edge on the device, in forward mode in r. A [2 Ne, w] activation holds the values in rows
// [0, Ne) and their d/dr in rows [Ne, 2 Ne), so one GEMM per layer carries both. The result is materialised
// as Wm = R[E, n_out] and dWm = dR/dr for the conv's materialised-weight path and edge_sum.
__device__ __forceinline__ fp warp_allsum(fp v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// layer input: [basis (with the cutoff when apply_cutoff), src[Z_s], tgt[Z_t]] and its d/dr (pair inputs are
// constant in r)
__global__ void k_rex_in(int64_t Ne, BasisDev B, const int32_t* snd, const int32_t* rcv, const int32_t* species,
                         const double* r, int pw, const fp* src, const fp* tgt, int w, fp* X,
                         const int64_t* row_ptr, int64_t nrow, const int32_t* species_r, int64_t ebase) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= Ne) return;
  // without a receiver array (tiled geometry): the receiver is the view row holding global edge ebase + e
  const int s = species[snd[e]], t = rcv ? species[rcv[e]] : species_r[csr_row(row_ptr, nrow, ebase + e)];
  fp* h = X + e * w;
  fp* d = X + (Ne + e) * w;
  d_basis(B, r[e], s, t, h, d);
  for (int k = 0; k < pw; ++k) {
    h[B.n_basis + k] = src[s * pw + k];
    h[B.n_basis + pw + k] = tgt[t * pw + k];
    d[B.n_basis + k] = d[B.n_basis + pw + k] = 0;
  }
}
struct RexLayerDev {
  const fp *b, *lng, *lnb;  // bias, LayerNorm scale and shift (each optional)
  fp eps, cst;
  int act;
};
// The output cutoff folded into the input rows of a group's last (plain linear) layer, so that its GEMM writes the
// final weights: fold 1 zeroes rows past r_cut (the basis carries the cutoff), fold 2 multiplies by
// the cutoff c(r) in forward mode (x' = c x, dx' = c dx + c' x), as k_rex_out does after the layer.
struct RexFold {
  const double* r = nullptr;
  double r_cut = 0;
  int cut_p = 0, mode = 0;  // 0 none, 1 zero past r_cut, 2 multiply by the cutoff
};
__device__ __forceinline__ void rex_fold(const RexFold& F, int64_t e, fp& v, fp& dv) {
  if (!F.mode) return;
  const double re = F.r[e];
  if (re >= F.r_cut) {
    v = dv = 0;
  } else if (F.mode == 2) {
    double c, dc;
    d_poly_cutoff(re, F.r_cut, F.cut_p, c, dc);
    dv = dv * fp(c) + v * fp(dc);
    v = v * fp(c);
  }
}
// bias and activation (no LayerNorm) with their forward-mode derivatives, in place on Z: one thread per element
// (der 0: the values only, rows [Ne, 2 Ne) are neither read nor written; TM_REX_VALUES)
__global__ void k_rex_act(int64_t Ne, int w, RexLayerDev L, RexFold F, fp* Z, int der) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= Ne * w) return;
  const int64_t e = i / w;
  const int o = int(i - e * w);
  fp v = Z[i] + (L.b ? L.b[o] : fp(0)), dv = der ? Z[Ne * w + i] : fp(0);
  if (L.act >= 0) {
    dv = L.cst * d_dact(L.act, v) * dv;
    v = L.cst * d_act(L.act, v);
  }
  rex_fold(F, e, v, dv);
  Z[i] = v;
  if (der) Z[Ne * w + i] = dv;
}
// bias, LayerNorm and activation with their forward-mode derivatives, in place on Z (one warp per edge)
__global__ void k_rex_layer(int64_t Ne, int w, RexLayerDev L, RexFold F, fp* Z, int der) {
  const int64_t e = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (e >= Ne) return;
  fp* z = Z + e * w;
  fp* dz = der ? Z + (Ne + e) * w : nullptr;  // (der 0: values only)
  fp mu = 0, dmu = 0, inv = 1, cov = 0;
  if (L.lng) {
    for (int o = lane; o < w; o += 32) {
      mu += z[o] + (L.b ? L.b[o] : fp(0));
      if (der) dmu += dz[o];
    }
    mu = warp_allsum(mu) / w;
    dmu = warp_allsum(dmu) / w;
    fp var = 0;
    for (int o = lane; o < w; o += 32) {
      const fp c = z[o] + (L.b ? L.b[o] : fp(0)) - mu;
      var += c * c;
      if (der) cov += c * (dz[o] - dmu);
    }
    var = warp_allsum(var) / w;
    cov = warp_allsum(cov) / w;
    inv = fp(1) / sqrt(var + L.eps);
  }
  for (int o = lane; o < w; o += 32) {
    fp v = z[o] + (L.b ? L.b[o] : fp(0)), dv = der ? dz[o] : fp(0);
    if (L.lng) {
      const fp xh = (v - mu) * inv;
      const fp dxh = (dv - dmu) * inv - xh * cov * inv * inv;
      v = xh * L.lng[o] + L.lnb[o];
      dv = dxh * L.lng[o];
    }
    if (L.act >= 0) {
      dv = L.cst * d_dact(L.act, v) * dv;
      v = L.cst * d_act(L.act, v);
    }
    rex_fold(F, e, v, dv);
    z[o] = v;
    if (der) dz[o] = dv;
  }
}
// a group's columns: post tanh(x^2), the output cutoff (when the basis carries none), zero past r_cut
__global__ void k_rex_out(int64_t Ne, int w, int ncol, int64_t col, int64_t n_out, int post, int apply_cutoff,
                          int cut_p, double r_cut, const double* r, const fp* X, fp* Wm, fp* dWm) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= Ne * ncol) return;
  const int64_t e = i / ncol, o = i % ncol;
  fp v = X[e * w + o], dv = dWm ? X[(Ne + e) * w + o] : fp(0);  // (dWm null: values only)
  if (post == 1) {
    const fp tt = tanh(v * v);
    dv = (1 - tt * tt) * 2 * v * dv;
    v = tt;
  }
  const double re = r[e];
  if (!apply_cutoff) {
    double c, dc;
    d_poly_cutoff(re, r_cut, cut_p, c, dc);
    dv = dv * fp(c) + v * fp(dc);
    v = v * fp(c);
  }
  if (re >= r_cut) v = dv = 0;  // inactive edge (Verlet skin), as RadialOp::eval
  Wm[e * n_out + col + o] = v;
  if (dWm) dWm[e * n_out + col + o] = dv;
}

#include "cuda_table_device.cuh"
#include "cuda_bspline_table.cuh"

// ============================================================================ ops

// MPA-0 uses two density columns of the same spline. Pack their eight
// coefficients together so a warp reading different intervals fetches one
// 32-byte sector per active lane instead of two. Keep the original table
// for convolutions, small graphs and all other consumers.
constexpr int kDensity0 = 512, kDensity1 = 1793;
__global__ void k_pack_density(DSpline s, int rows, fp* dst) {
  const int q = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (q >= rows) return;
  const fp* row = s.table + q * 4 * s.n_out;
  for (int j = 0; j < 2; ++j) {
    fp* v = dst + 8 * q + 4 * j;
    s.coef(row, j ? (s.n_out == 514 ? 513 : kDensity1) : kDensity0, v[0], v[1], v[2], v[3]);
  }
}

// Six coefficients per column. Feed the existing materialised-weight consumers,
// including per-view replay. No cubic kernel ever receives a quintic row.
template <bool Paired, int Width = 32>
__global__ void k_quintic_weights(DSpline sp, int64_t ne, int64_t e0, int64_t width, int64_t col,
                                  const int32_t* sender, const int32_t* receiver, const int32_t* species,
                                  const int64_t* ptr, int64_t nrow, const int32_t* local, const double* r,
                                  fp* weights, fp* derivatives) {
  const int64_t e = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / Width;
  if (e >= ne) return;
  const int s = species[sender[e0 + e]];
  const int t = receiver ? species[receiver[e0 + e]] : local[csr_row(ptr, nrow, e0 + e)];
  long long q;
  fp u, ih;
  const bool active = sp.locate_q(s, t, r[e0 + e], q, u, ih);
  for (int64_t j = threadIdx.x % Width; j < width; j += Width) {
    fp v = 0, d = 0;
    if (active) {
      const fp* src = sp.table + (q * sp.n_out + col + j) * 6;
      fp a[6];
      if constexpr (Paired) {
        // Quintic tables have no prefix. Each column is three naturally
        // aligned pairs even when a view starts on an odd column.
        using Pair = std::conditional_t<std::is_same_v<fp, float>, float2, double2>;
        const auto* pairs = reinterpret_cast<const Pair*>(src);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const Pair p = pairs[k];
          a[2 * k] = p.x;
          a[2 * k + 1] = p.y;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 6; ++k) a[k] = src[k];
      }
      v = a[0] + u * (a[1] + u * (a[2] + u * (a[3] + u * (a[4] + u * a[5]))));
      if (derivatives)
        d = ih * (a[1] + u * (2 * a[2] + u * (3 * a[3] + u * (4 * a[4] + u * 5 * a[5]))));
    }
    weights[e * width + j] = v;
    if (derivatives) derivatives[e * width + j] = d;
  }
}

struct CRadial : COp {
  bool quintic = false;
  bool bspline = false;  // the conv kernels read quintic B-spline rows (DeviceSpline::bspline)
  const bool paired_quintic = env_on("TM_CUDA_QUINTIC_PAIRS");
  const bool wide_quintic = env_on("TM_CUDA_QUINTIC_WIDE");
  DBuf<fp> density;
  bool dv_self() const override { return true; }  // (no backward: the convs take the distances' gradient)
  CudaRadial R;
  const char* radial_mode(size_t& bytes) const override {
    // R.exact also covers materialised quintic weights. Only the exact MLP lacks a table.
    bytes = R.table.n * sizeof(fp);
    return !R.host.use_spline ? "exact" : bspline ? "bspline" : quintic ? "quintic" : "cubic";
  }
#ifndef __HIPCC__
  TbPrevious previous;
#endif
  // Host builds only. Keep reusable fp32 rows in upload order, as on Metal.
  std::unique_ptr<float[]> host_rows;
  size_t host_count = 0;
  void prepare_host(CudaEngineImpl& E, bool use_five, bool prune = false) {
    // Keep the earlier parallel layout conversion independently selectable
    // from the legacy serial path, which also zero-fills a second vector.
    const bool direct = std::is_same_v<fp, float> && env_on("TM_TABLE_PAR") && env_on("TM_TABLE_DIRECT");
    std::unique_ptr<float[]> next;
    size_t count = 0;
    if (direct) {
      R.host.float_buffer = [&](int64_t n) {
        count = size_t(n);
        next.reset(new float[count]);
        return next.get();
      };
    }
    try {
      R.host.prepare_tables(E.n_elements, E.opt, E.present, E.spline_err, std::is_same_v<fp, float>,
                            RadialOp::pair_grid_enabled(), true, false, false, nullptr, use_five, prune);
    } catch (...) {
      R.host.float_buffer = nullptr;
      R.host.table_cache.valid = false;
      throw;
    }
    R.host.float_buffer = nullptr;
    host_rows = std::move(next);
    host_count = count;
    R.host.float_rows = host_rows.get();
  }
  // exact mode: device copies of the MLP and the basis. The forward-mode activations [2 chunk, max_width] (twice:
  // input and output of a layer) live in the engine's shared E.rex_scratch, evaluated chunk by chunk of edges
  struct DLayer {
    DBuf<fp> W, b, lng, lnb;
    RexLayerDev L{};
  };
  struct DGroup {
    std::vector<DLayer> layers;
    DBuf<fp> src, tgt;
  };
  std::vector<DGroup> dg;
  BasisDev B{};
  DBuf<fp> bw, radii;
  bool uploaded = false;
  explicit CRadial(const Params& p) : R(p) { R.owner = this; }
  size_t workspace_bytes() const override {
    return (R.Wm.n + R.dWm.n + R.Vm.n + R.dVm.n + density.n) * sizeof(fp);
  }
  // edges per chunk of the forward: the two activation buffers stay within 1 GiB (TM_REX_CHUNK: edges, for tests).
  // 1 GiB chunks cost a few percent at most against none; smaller chunks cost more.
  static int64_t chunk_edges(int64_t mw) {
    static const int64_t env = env_int("TM_REX_CHUNK", 0);
    if (env > 0) return env;
    return std::max<int64_t>(1024, (int64_t(1) << 30) / (4 * std::max<int64_t>(mw, 1) * int64_t(sizeof(fp))));
  }
  void declare(CudaEngineImpl& E) override {
    auto& v = E.val(out);
    v.kind = Kind::Edge;
    v.cols = 0;
    v.provider = &R;
  }
  void upload_exact() {
    if (uploaded) return;
    const RadialOp& h = R.host;
    if (!h.bw.empty()) bw.upload(h.bw);
    if (!h.radii.empty()) radii.upload(h.radii);
    B.basis = h.basis; B.n_basis = int(h.n_basis); B.cut_p = h.cut_p; B.transform = h.transform;
    B.apply_cutoff = h.apply_cutoff; B.prefactor = h.prefactor; B.gcoeff = h.gcoeff;
    B.cut_rmax = h.cut_rmax; B.tq = h.tq; B.tp = h.tp; B.ta = h.ta;
    B.talpha = h.talpha; B.bw = bw.p; B.radii = radii.p;
    dg.clear();
    dg.resize(h.groups.size());
    for (size_t g = 0; g < h.groups.size(); ++g) {
      const Group& G = h.groups[g];
      if (G.pair_inputs) {
        dg[g].src.upload(G.src);
        dg[g].tgt.upload(G.tgt);
      }
      dg[g].layers.resize(G.layers.size());
      for (size_t j = 0; j < G.layers.size(); ++j) {
        const Layer& L = G.layers[j];
        DLayer& D = dg[g].layers[j];
        D.W.upload(L.W);
        if (!L.b.empty()) D.b.upload(L.b);
        if (!L.ln_g.empty()) {
          D.lng.upload(L.ln_g);
          D.lnb.upload(L.ln_b);
        }
        D.L.b = L.b.empty() ? nullptr : D.b.p;
        D.L.lng = L.ln_g.empty() ? nullptr : D.lng.p;
        D.L.lnb = L.ln_g.empty() ? nullptr : D.lnb.p;
        D.L.eps = fp(L.ln_eps);
        D.L.cst = fp(L.cst);
        D.L.act = L.act;
      }
    }
    uploaded = true;  // only after every upload that can throw: a failed upload leaves the next call to retry
  }
  // After projection pruning the second convolution needs only 256 of
  // its 1280 columns. Keep grid selection and error checks on the complete
  // table. Only the physical row stride changes for inference.
  int64_t pack_pruned_rows(CudaEngineImpl& E, int64_t pitch) {
    if (sizeof(fp) != 4 || E.mixed || E.alch || R.host.per_pair || pitch != 1792 ||
        R.table.n % (4 * pitch) != 0) return pitch;
    int scalar = 0, angular = 0;
    for (const auto& op : E.ops) {
      if (std::find(op->in.begin(), op->in.end(), out) == op->in.end()) continue;
      int64_t lo = 0, hi = 0;
      bool high = false;
      if (op->in.size() != 3 || op->in[2] != out || op->in[0] == out || op->in[1] == out ||
          !op->conv_columns(lo, hi, high)) return pitch;
      if (high && lo == 512 && hi == 768) ++angular;
      else if (!high && lo == 0 && hi == 512) ++scalar;
      else return pitch;
    }
    if (scalar != 1 || angular != 1) return pitch;

    const size_t rows = R.table.n / (4 * pitch);
    int l2 = 0;
    CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, E.device));
    if (l2 <= 0 || rows * 256 * 4 * sizeof(fp) <= size_t(l2)) return pitch;
    // One extra 128-byte line breaks the 4 KiB stride multiple while
    // retaining aligned loads. Both tables must fit during the copy.
    constexpr size_t width = 768, stride = width + 8;
    const size_t count = rows * 4 * stride;
    if (int64_t((R.table.n + count) * sizeof(fp)) > E.opt.spline_mem_budget) return pitch;
    DBuf<fp> packed;
    try {
      packed.ensure_exact(count);
    } catch (const cuda_detail::OutOfMemory&) {
      return pitch;
    }
    CK(cudaMemcpy2DAsync(packed.p, 4 * stride * sizeof(fp), R.table.p, 4 * pitch * sizeof(fp),
                         4 * width * sizeof(fp), rows, cudaMemcpyDeviceToDevice, E.stream));
    R.table = std::move(packed);
    if (env_flag("TM_DEBUG")) fprintf(stderr, "spline (device): packed 768 columns at stride 776\n");
    return stride;
  }
  // Quintic B-spline tables (common/bspline_grid.hpp) for the kernels that read cubic tables, 8 times (fp32) to 6-12
  // times (fp64) smaller. TM_BSPLINE: unset = when the cubic tables exceed the memory budget, 1 = always, 0 = never.
  // Rows are padded to whole cache lines. The prefix aligns column 513 of the MPA-0 tables, as for the cubic rows.
  // False, with nothing kept, when they exceed the budget too.
  // old: the rows of the B-spline build `before`, if the operation held one
  bool prepare_bspline(CudaEngineImpl& E, turbomace::bspline::Build& before, DBuf<fp>& old) {
    const int64_t line = 128 / int64_t(sizeof(fp)), pre = R.host.n_out == 1794 ? line - 1 : 0;
    R.table = DBuf<fp>();
    R.host.bs_build = std::move(before);
    host_rows.reset();
    R.host.float_rows = nullptr;
    bs_prefix = int(pre);
    if (env_on("TM_TABLE_DEVICE")) {
      try {
        for (double tol : turbomace::bspline::targets(E.opt.spline_tol, sizeof(fp) == 4))
          if (build_bspline_device<fp>(E, R.host, tol, E.spline_err, R.table, std::move(old), line, pre)) return true;
        R.host.bspl = false;
        return false;
      } catch (const cuda_detail::OutOfMemory&) {  // its scratch did not fit: the host build
        R.table = DBuf<fp>();
        if (env_flag("TM_DEBUG")) fprintf(stderr, "radial: device table build out of memory, building on the host\n");
      }
    }
    Options opt = E.opt;
    opt.spline_mem_budget = std::max<int64_t>(0, opt.spline_mem_budget - pre * int64_t(sizeof(fp)));
    if (!R.host.prepare_bspline(E.n_elements, opt, E.present, E.spline_err, sizeof(fp) == 4, line)) {
      R.host.bspl = false;
      return false;
    }
    const auto& t = R.host.table;
    std::unique_ptr<fp[]> rows(new fp[t.size() + size_t(pre)]());
    std::copy(t.begin(), t.end(), rows.get() + pre);
    R.table.ensure_exact(t.size() + size_t(pre));
    R.table.upload(rows.get(), t.size() + size_t(pre));
    decltype(R.host.table)().swap(R.host.table);
    return true;
  }
  int bs_prefix = 0;
  void prepare(CudaEngineImpl& E) override {
    // fp64 planes (TM_SPLINE_PLANES, default on; W3): row q holds [n_out] (a, b) pairs, then [n_out] (c, d) pairs
    static const bool planes_env = env_on("TM_SPLINE_PLANES");
    const bool planes = std::is_same_v<fp, double> && planes_env;
    int prefix = 0;
    int64_t pitch = R.host.n_out;
    density = DBuf<fp>();
    bool use_five = false, automatic = false;
    int short_lo = 0, short_hi = 0;
    turbomace::bspline::Build held;
    DBuf<fp> held_rows;
    if (R.host.bspl) {
      held = std::move(R.host.bs_build);
      held_rows = std::move(R.table);
      R.table = DBuf<fp>();
      R.host.drop_bspline();
    }
    bspline = false;
    // The tables are built on the GPU by default, straight into the device layout (cuda_table_device.cuh; not
    // bit-identical to the host build). TM_TABLE_DEVICE=0: the host build (A/B and fallback). Read at every
    // preparation, so a test can build both in one process.
    const char* force = std::getenv("TM_CUDA_QUINTIC");
    automatic = E.opt.spline && !(force && *force);
    use_five = E.opt.spline && !automatic && env_on("TM_CUDA_QUINTIC");
    const bool prune = automatic && E.opt.spline_mem_budget > 0 && env_on("TM_CUDA_GRID_PRUNE");
    bool dev = false;
    const int bmode = automatic ? CudaRadial::bspline_rows() : 0;
    if (bmode == 1) bspline = prepare_bspline(E, held, held_rows);
    // in place of cubic tables over the budget
    auto smaller = [&] {
      if (bmode != -1) return false;
      const std::string over = R.host.fallback_notice;
      bspline = prepare_bspline(E, held, held_rows);
      if (bspline) {
        R.host.bspl_notice =
            (over.empty() ? "the cubic spline tables would exceed the spline memory budget of " +
                                std::to_string(E.opt.spline_mem_budget / 1048576) + " MB"
                          : over.substr(0, over.find(": falling back"))) +
            ": using quintic B-spline tables instead (" + std::to_string(R.table.n * sizeof(fp) / 1048576) +
            " MB, the same tolerance).";
      } else {
        R.host.use_spline = false;
        if (!over.empty()) R.host.fallback_notice = over;
      }
      return bspline;
    };
    TbPrevious reuse = std::exchange(previous, TbPrevious{});
    if (!bspline && env_on("TM_TABLE_DEVICE") && E.opt.spline) {
      host_rows.reset();
      R.host.float_rows = nullptr;
      host_count = 0;
      DBuf<fp> old;
      if (reuse.ns && env_on("TM_TABLE_INCR")) old = std::move(R.table);
      else R.table = DBuf<fp>();
      try {
        // MPA-0 convolution starts at column 513. Align its first 16-byte vector
        // to 128 bytes in every row (and in both fp64 planes). Only the stored
        // stride changes. The builder still fits and tests 1794 logical columns.
        if (R.host.n_out == 1794 && (planes || sizeof(fp) == 4) &&
            (E.sm80 || E.sm100 || (sizeof(fp) == 4 && !E.mixed))) {
          pitch = 1800;
          prefix = int(112 / sizeof(fp));
        }
        if (planes) {
          const auto cols = compact_cd_columns(E, out, R.host.n_out);
          short_lo = cols.first;
          short_hi = cols.second;
        }
        const int initial_prefix = prefix;
        const int64_t initial_pitch = pitch;
        auto build = [&] {
          auto attempt = [&] {
            return build_tables_device<fp>(E, R.host, E.spline_err, R.table, planes, prefix, pitch, reuse, old,
                                           use_five, short_lo, short_hi, prune);
          };
          if (!attempt()) return false;
          if (automatic && !use_five && !R.host.use_spline && E.opt.spline_mem_budget) {
            old = DBuf<fp>();
            reuse = TbPrevious{};
            if (smaller()) return true;
            use_five = true;
            return attempt();
          }
          return true;
        };
        try {
          dev = build();
        } catch (const cuda_detail::OutOfMemory&) {
          if (!old.p && !reuse.ns) throw;
          // Never require two resident tables to prepare a larger element set.
          old = DBuf<fp>();
          R.table = DBuf<fp>();
          reuse = TbPrevious{};
          prefix = initial_prefix;
          pitch = initial_pitch;
          dev = build();
        }
        if (dev && R.host.use_spline && R.host.per_pair && env_on("TM_TABLE_INCR"))
          previous = std::move(reuse);
        if (dev && R.host.use_spline && pitch != R.host.n_out && env_flag("TM_DEBUG"))
          fprintf(stderr, "spline (device): padded MPA-0 row to %lld columns\n", (long long)pitch);
      } catch (const cuda_detail::OutOfMemory&) {  // its scratch did not fit: the host build
        R.table = DBuf<fp>();
        if (env_flag("TM_DEBUG")) fprintf(stderr, "radial: device table build out of memory, building on the host\n");
      }
    }
    // incremental: preserve the previous host rows through the fill, then upload the new table once.
    if (!dev && !bspline) {
      prepare_host(E, use_five, prune && !use_five);
      if (automatic && !use_five && !R.host.use_spline && E.opt.spline_mem_budget && !smaller()) {
        use_five = true;
        prepare_host(E, true);
      }
    }
    if (bspline) {  // (its own layout, and no rows to reuse)
      dev = true;
      reuse = previous = TbPrevious{};
    }
    quintic = use_five && R.host.use_spline;
    if (dev && R.host.use_spline && !quintic && !bspline && !prefix) pitch = pack_pruned_rows(E, pitch);
    if (env_flag("TM_DEBUG") || env_flag("TM_PROFILE"))
      fprintf(stderr, "CUDA radial: %s, %lld coefficient bytes\n",
              quintic ? "quintic" : bspline ? "bspline" : R.host.use_spline ? "cubic" : "exact",
              R.host.use_spline ? (long long)((dev ? R.table.n : host_rows ? host_count : R.host.table.size()) * sizeof(fp)) : 0LL);
    if (std::string n = R.host.fallback_notice; !n.empty()) {  // the CPU's slowdown figure does not apply here
      if (const size_t at = n.find(RadialOp::kExactCostCpu), close = n.find(')', at);
          at != std::string::npos && close != std::string::npos) {
        char mem[320];
        snprintf(mem, sizeof mem,
                 "about 2x on MACE-OMAT-0 medium on an A100, and it keeps the radial weights and their r "
                 "derivatives of every edge on the GPU in an untiled call: %.1f KB per edge for this radial "
                 "function; tiled calls hold them for one tile at a time)",
                 2.0 * double(R.host.n_out) * double(sizeof(fp)) / 1024.0);
        n.replace(at, close + 1 - at, mem);
      }
      E.notify(n);
    }
    if (bspline && !R.host.bspl_notice.empty()) E.notify(R.host.bspl_notice);
    R.host.bspl_notice.clear();
    if (!R.host.accuracy_notice.empty()) E.notify(R.host.accuracy_notice);
    if (!R.host.storage_notice.empty()) E.notify(R.host.storage_notice);
    const bool exact = !R.host.use_spline;
    // The planner and weight consumers use R.exact for graph- or tile-sized
    // weights. Quintic interpolation and the exact MLP share that layout.
    if ((exact || quintic) != R.exact) E.plan_key[0] = -1;
    R.exact = exact || quintic;
    DSpline& s = R.sp;
    s = DSpline{};
    ++R.filled;
    if (bspline) {
      prefix = bs_prefix;
      pitch = R.host.bs_stride / 4;
      short_lo = short_hi = 0;
    }
    s.n_out = dev && !exact ? pitch : R.host.n_out;
    s.n_el = R.host.n_el;
    s.r_cut = R.host.cut_rmax;
    if (exact) {
      R.table = DBuf<fp>();
      upload_exact();
      return;
    }
    R.Wm = DBuf<fp>();
    R.dWm = DBuf<fp>();
    R.Vm = DBuf<fp>();
    R.dVm = DBuf<fp>();
    R.lazy = false;
    R.v_stamp = -1;
    s.cstride = bspline ? 1 : planes ? 2 : 4;
    s.cdoff = bspline ? R.host.bs_pitch : planes ? 2 * s.n_out : 2;
    if (dev && short_hi > short_lo) {
      s.short_lo = short_lo;
      s.short_hi = short_hi;
      s.n_out -= DSpline::saved(short_lo, short_hi) / 4;
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "spline (device): compact fp64 columns [%d, %d), %zu bytes\n",
                short_lo, short_hi, R.table.n * sizeof(fp));
    }
    if (!dev && host_rows) {
      const auto start = std::chrono::steady_clock::now();
      if (R.table.n != host_count) R.table = DBuf<fp>();
      R.table.ensure_exact(host_count);
      CK(cudaMemcpy(R.table.p, host_rows.get(), host_count * sizeof(float), cudaMemcpyHostToDevice));
      if (env_flag("TM_PROFILE"))
        fprintf(stderr, "spline tables: direct fp32 upload %.1f ms (%.0f MB)\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(),
                double(host_count) * sizeof(float) / 1048576.0);
    } else if (!dev) {  // host rows are [nk][n_out]; the device keeps [n_out][4] (one vector load per column; fp64: planes)
      const auto t_il0 = std::chrono::steady_clock::now();
      const int nk = quintic ? 6 : 4;
      const int64_t no = R.host.n_out, rows = no ? int64_t(R.host.table.size()) / (nk * no) : 0;
      auto dix = [no, planes, nk](int64_t q, int64_t c, int k) -> size_t {
        if (nk == 6) return size_t((q * no + c) * nk + k);
        return planes ? size_t(q * 4 * no + (k >> 1) * 2 * no + c * 2 + (k & 1)) : size_t((q * no + c) * 4 + k);
      };
      // TM_TABLE_PAR=0 (A/B): the serial interleave into a zeroed vector plus the converting copy of
      // DBuf::upload(vector). Default: one uninitialised device-typed buffer filled by the rows in parallel
      // (MACE-OMAT-0 medium, three elements: 871 MB in fp32, three serial passes before).
      static const bool par = env_on("TM_TABLE_PAR");
      if (par) {
        const size_t n = R.host.table.size();
        std::unique_ptr<fp[]> il(new fp[n]);
        const auto* src = R.host.table.data();
        fp* dst = il.get();
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t q = 0; q < rows; ++q)
          for (int64_t c = 0; c < no; ++c)
            for (int k = 0; k < nk; ++k) dst[dix(q, c, k)] = fp(src[size_t((q * nk + k) * no + c)]);
        const auto converted = std::chrono::steady_clock::now();
        R.table.upload(il.get(), n);
        if (env_flag("TM_PROFILE"))
          fprintf(stderr, "spline tables: host layout %.3f ms, upload %.3f ms\n",
                  std::chrono::duration<double, std::milli>(converted - t_il0).count(),
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - converted).count());
      } else {
        std::vector<std::decay_t<decltype(R.host.table[0])>> il(R.host.table.size());
        for (int64_t q = 0; q < rows; ++q)
          for (int64_t c = 0; c < no; ++c)
            for (int k = 0; k < nk; ++k) il[dix(q, c, k)] = R.host.table[size_t((q * nk + k) * no + c)];
        R.table.upload(il);
      }
      if (env_flag("TM_PROFILE"))
        fprintf(stderr, "spline tables: device layout + upload %.1f ms (%.0f MB)\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_il0).count(),
                double(R.host.table.size()) * sizeof(fp) / 1048576.0);
    }
    // One summary per host preparation without TM_PROFILE's per-op device events.
    if (!dev && env_flag("TM_TABLE_TRACE")) {
      const size_t count = host_rows ? host_count : R.host.table.size();
      const size_t width = size_t(R.host.n_out) * (quintic ? 6 : 4);
      fprintf(stderr, "HOST_TABLE %s rows %zu columns %lld bytes %zu capacity %zu direct %d\n",
              quintic ? "quintic" : "cubic", width ? count / width : 0, (long long)R.host.n_out,
              count * sizeof(fp), R.table.n * sizeof(fp), int(bool(host_rows)));
    }
    R.pair_table.upload(R.host.pair_table);
    s.table = dev && prefix ? R.table.p + prefix : R.table.p;
    const bool split = pitch == 514 && R.host.transform == TRANSFORM_AGNESI &&
                       env_int("TM_GRID_STEPS", 1) == 3;
    if (!quintic && !bspline && E.sm100 && dev && (split || (pitch == 1800 && R.host.n_out == 1794 && prefix))) {
      const int64_t rows = int64_t(R.table.n - prefix) / (4 * s.n_out);
      // Limit the auxiliary copy to 1 MiB and honour the table budget.
      constexpr int64_t max_rows = (1 << 20) / (8 * sizeof(fp));
      if (rows > 0 && rows <= max_rows && int64_t((R.table.n + 8 * rows) * sizeof(fp)) <= E.opt.spline_mem_budget) {
        try {
          density.ensure_exact(size_t(8 * rows));
        } catch (const cuda_detail::OutOfMemory&) {
          // The original columns remain available.
        }
        if (density.p) {
          k_pack_density<<<unsigned((rows + 127) / 128), 128, 0, E.stream>>>(s, int(rows), density.p);
          CK(cudaGetLastError());
        }
      }
    }
    if (dev && prefix && env_flag("TM_DEBUG"))
      fprintf(stderr, "spline (device): %d leading scalars for aligned channel loads\n", prefix);
    s.pair_table = R.pair_table.p;
    s.n_int = R.host.n_int;
    s.seg_len = R.host.seg_len;
    s.inv_seg_len = R.host.inv_seg_len;
    for (int k = 0; k <= RadialOp::kSeg; ++k) s.seg_start[k] = R.host.seg_start[k];
    for (int k = 0; k < RadialOp::kSeg; ++k) {
      s.seg_n[k] = R.host.seg_n[k];
      s.seg_inv_h[k] = R.host.seg_inv_h[k];
    }
    if (R.host.per_pair) {
      static_assert(sizeof(RadialOp::PairSeg) == sizeof(double2));
      R.pseg.upload(reinterpret_cast<const double2*>(R.host.pseg_rec.data()), R.host.pseg_rec.size());
      s.pseg = R.pseg.p;
      s.pseg_len = R.host.pseg_len;
      s.inv_pseg_len = R.host.inv_pseg_len;
      s.nsp = R.host.nsp;
    }
  }
  // A group is "direct" (TM_REX_DIRECT=0 disables) when it has at least two layers, its last layer is
  // a plain linear map (no bias, LayerNorm or activation) and it has no post function: the output cutoff is folded
  // into the previous layer's rows (RexFold) and the last GEMM writes straight into Wm/dWm, so neither the
  // [2 chunk, ncol] layer output in the scratch nor the k_rex_out pass over it remain, and the scratch only holds
  // the hidden widths (much larger chunks in the same 1 GiB).
  static bool direct_on() {
    static const bool on = env_on("TM_REX_DIRECT");
    return on;
  }
  static bool direct(const Group& G) {
    if (!direct_on() || G.layers.size() < 2 || G.post != 0) return false;
    const Layer& L = G.layers.back();
    return L.b.empty() && L.ln_g.empty() && L.act < 0 && L.n_out == G.ncol;
  }
  // widest activation a chunk keeps in the scratch
  static int64_t scratch_width(const RadialOp& h) {
    if (!direct_on()) return h.max_width;
    int64_t mw = 1;
    for (const Group& G : h.groups) {
      mw = std::max(mw, h.n_basis + 2 * G.pair_w);
      for (size_t j = 0; j < G.layers.size(); ++j)
        if (j + 1 < G.layers.size() || !direct(G)) mw = std::max(mw, G.layers[j].n_out);
    }
    return mw;
  }
  void forward(CudaEngineImpl& E) override {
    ++R.stamp;  // new geometry: per-view weights held from an earlier call are stale
    if (!R.exact) return;
    // a tiled call (TM_REX_VIEW): the consumers materialise their own groups per view (rex_view)
    R.lazy = rex_view_on() && !E.tsegs.empty();
    if (R.lazy) {
      R.Wm = DBuf<fp>();
      R.dWm = DBuf<fp>();
      return;
    }
    R.Vm = DBuf<fp>();
    R.dVm = DBuf<fp>();
    const int64_t Ne = E.gv.E, no = R.host.n_out;
    if (Ne == 0) return;
    if (!E.gv.r.p || !E.gv.receiver.p)
      throw std::runtime_error("exact radial MLP: graph-sized edge geometry is not available");
    R.Wm.ensure(size_t(Ne * no));
    R.dWm.ensure(size_t(Ne * no));
    // Only backward consumers read the derivatives. Keep their workspace
    // stable when alternating energy-only and gradient graph replays.
    const bool der = !quintic || E.grads_now || !values_on();
    run(E, 0, Ne, R.Wm.p, R.dWm.p, no, 0, 0, dg.size(), der);
  }
  // groups covering columns [c0, c1): the first and one past the last, and the column range they span
  void groups_of(int64_t c0, int64_t c1, size_t& g0, size_t& g1, int64_t& lo, int64_t& hi) const {
    const auto& gs = R.host.groups;
    g0 = gs.size();
    g1 = 0;
    lo = R.host.n_out;
    hi = 0;
    for (size_t g = 0; g < gs.size(); ++g)
      if (gs[g].col < c1 && gs[g].col + gs[g].ncol > c0) {
        g0 = std::min(g0, g);
        g1 = g + 1;
      }
    for (size_t g = g0; g < g1; ++g) {
      lo = std::min(lo, gs[g].col);
      hi = std::max(hi, gs[g].col + gs[g].ncol);
    }
  }
  // per-view weights: columns [c0, c1) widened to whole groups, for the edges of the current view
  WSrc view(CudaEngineImpl& E, int64_t c0, int64_t c1) {
    size_t g0, g1;
    int64_t lo, hi;
    groups_of(c0, c1, g0, g1, lo, hi);
    const bool full = E.gv.n0 == 0 && E.gv.N == E.g.N;
    const int64_t e0 = full ? 0 : E.row_ptr_h[size_t(E.gv.n0)];
    const int64_t ne = (full ? E.g.E : E.row_ptr_h[size_t(E.gv.n0 + E.gv.N)]) - e0;
    const int64_t w = std::max<int64_t>(hi - lo, 0);
    // the tiled forward pass needs the values only (TM_REX_VALUES=0: values and dW/dr, as the backward passes)
    const bool der = !(E.rex_values && values_on());
    if (!(R.v_stamp == R.stamp && R.v_e0 == e0 && R.v_ne == ne && R.v_c0 == lo && R.v_c1 == hi && (R.v_der || !der))) {
      R.Vm.ensure(size_t(std::max<int64_t>(ne * w, 1)));
      R.dVm.ensure(size_t(std::max<int64_t>(ne * w, 1)));
      if (ne > 0 && w > 0) {
        if (!E.gv.r.p || !E.gv.sender.p)
          throw std::runtime_error("exact radial MLP: the view's edge geometry is not available");
        run(E, e0, ne, R.Vm.p, R.dVm.p, w, lo, g0, g1, der);
      }
      R.v_der = der;
      R.v_stamp = R.stamp;
      R.v_e0 = e0;
      R.v_ne = ne;
      R.v_c0 = lo;
      R.v_c1 = hi;
    }
    WSrc ws;
    ws.Wm = R.Vm.p - (e0 * w + lo);  // (global edge id, absolute column, as the materialised Wm)
    ws.dWm = R.v_der ? R.dVm.p - (e0 * w + lo) : nullptr;
    ws.wstride = w;
    return ws;
  }
  // the MLP's GEMMs: fp32 on the 3xTF32 tensor-core kernel (tc_gemm, TM_REX_TC), else cuBLAS
  static void rgemm(CudaEngineImpl& E, int64_t m, int64_t n, int64_t k, const fp* A, const fp* B, fp* C, int64_t ldc) {
    if (!tc_gemm(E, m, n, k, A, B, C, ldc)) E.gemm(false, false, m, n, k, 1.0, A, k, B, n, 0.0, C, ldc);
  }
  static bool values_on() {
    static const bool on = env_on("TM_REX_VALUES");
    return on;
  }
  // The MLP of groups [g0, g1) for global edges [ebase, ebase + Ne) of the view, written as Wm[(e - ebase) * ld + col -
  // coff] (and dWm) for absolute columns col; der false: the values only (GEMMs over the value rows, no dWm)
  void run(CudaEngineImpl& E, int64_t ebase, int64_t Ne, fp* Wm, fp* dWm, int64_t ld, int64_t coff, size_t g0,
           size_t g1, bool der) {
    if (quintic) {
      // SM80 benefits only when also evaluating derivatives. On SM100,
      // use the wider launch for fp32 storage in either output mode.
      const bool wide_device = (E.sm80 && der) || (E.sm100 && sizeof(fp) == 4);
      const bool wide = wide_device && paired_quintic && wide_quintic && ld == 1794;
      const auto kernel = wide ? k_quintic_weights<true, 128>
                          : paired_quintic ? k_quintic_weights<true> : k_quintic_weights<false>;
      kernel<<<nblocks(Ne * (wide ? 128 : 32), 128), 128, 0, E.stream>>>(
          R.sp, Ne, ebase, ld, coff, E.gv.sender.p, E.gv.receiver.p, E.gv.species_all.p,
          E.gv.row_ptr.p, E.gv.N, E.gv.species.p, E.gv.r.p, Wm, der ? dWm : nullptr);
      CK(cudaGetLastError());
      return;
    }
    const int64_t mw = scratch_width(R.host);
    const int64_t chunk = std::min(Ne, chunk_edges(mw)), half = 2 * chunk * mw;
    // groups without pair inputs share one basis input [2 chunk, n_basis] (TM_REX_DIRECT=0: per group, as before)
    const int64_t nb = R.host.n_basis, shared_in = direct_on() ? 2 * chunk * nb : 0;
    E.rex_scratch.ensure(size_t(2 * half + shared_in));
    fp* const P = E.rex_scratch.p;
    fp* const Q = E.rex_scratch.p + half;
    fp* const Bin = E.rex_scratch.p + 2 * half;
    for (int64_t k = 0; k < Ne; k += chunk) {
      const int64_t n = std::min(chunk, Ne - k), e0 = ebase + k;  // global edges [e0, e0 + n)
      const double* r = E.gv.r.p + e0;
      fp* const Wo = Wm + k * ld - coff;  // (row of the chunk's first edge, absolute columns)
      fp* const dWo = dWm + k * ld - coff;
      bool have_in = false;
      for (size_t g = g0; g < g1; ++g) {
        const Group& G = R.host.groups[g];
        const bool dir = direct(G);
        int w = int(R.host.n_basis + 2 * G.pair_w);
        const bool share = shared_in && G.pair_w == 0 && !G.layers.empty();
        fp* const in = share ? Bin : P;
        if (!share || !have_in)
          k_rex_in<<<nblocks(n, 128), 128, 0, E.stream>>>(
              n, B, E.gv.sender.p + e0, E.gv.receiver.p ? E.gv.receiver.p + e0 : nullptr, E.gv.species_all.p, r,
              int(G.pair_w), dg[g].src.p, dg[g].tgt.p, w, in, E.gv.row_ptr.p, E.gv.N, E.gv.species.p, e0);
        have_in = have_in || share;
        fp* x = in;
        fp* z = Q;
        const size_t nl = G.layers.size();
        for (size_t j = 0; j < nl; ++j) {
          const int wo = int(G.layers[j].n_out);
          const Layer& L = G.layers[j];
          if (dir && j + 1 == nl) {  // values into Wm, d/dr into dWm (row stride ld)
#ifdef __HIPCC__
            // Nested events isolate only the GEMMs writing directly to the two
            // graph-sized outputs. Staged groups are timed separately below.
            E.mark("  radial Wm");
#endif
            rgemm(E, n, wo, w, x, dg[g].layers[j].W.p, Wo + G.col, ld);
#ifdef __HIPCC__
            E.unmark();
            if (der) E.mark("  radial dWm");
#endif
            if (der) rgemm(E, n, wo, w, x + n * w, dg[g].layers[j].W.p, dWo + G.col, ld);
#ifdef __HIPCC__
            if (der) E.unmark();
#endif
            break;
          }
#ifdef __HIPCC__
          if (j + 1 == nl) E.mark("  radial staged final");
#endif
          rgemm(E, der ? 2 * n : n, wo, w, x, dg[g].layers[j].W.p, z, wo);
          RexFold F;
          if (dir && j + 2 == nl) {  // input of the last layer
            F.r = r;
            F.r_cut = R.host.cut_rmax;
            F.cut_p = R.host.cut_p;
            F.mode = R.host.apply_cutoff ? 1 : 2;
          }
          if (!L.ln_g.empty() || !direct_on())
            k_rex_layer<<<nblocks(n * 32, 128), 128, 0, E.stream>>>(n, wo, dg[g].layers[j].L, F, z, der ? 1 : 0);
          else if (!L.b.empty() || L.act >= 0 || F.mode)  // nothing to do for a plain linear layer
            k_rex_act<<<nblocks(n * wo, 256), 256, 0, E.stream>>>(n, wo, dg[g].layers[j].L, F, z, der ? 1 : 0);
          x = z;  // the next layer's output goes to the other buffer (never the shared input)
          z = z == P ? Q : P;
          w = wo;
        }
        if (!dir)
          k_rex_out<<<nblocks(n * G.ncol, 256), 256, 0, E.stream>>>(
              n, w, int(G.ncol), G.col, ld, G.post, R.host.apply_cutoff, R.host.cut_p, R.host.cut_rmax, r, x, Wo,
              der ? dWo : nullptr);
#ifdef __HIPCC__
        // The staged path includes the final layer, activation and output scatter.
        if (!dir && nl) E.unmark();
#endif
      }
    }
  }
};

struct CEdgeSum : COp {
  int64_t col;
  const CudaRadial* split_conv = nullptr;
  explicit CEdgeSum(const Params& p) : col(p.i("col")) {}
  void prepare(CudaEngineImpl& E) override {  // (per-view weights: the planner sizes the widest column range)
    rex_register(*static_cast<CudaRadial*>(E.val(in[0]).provider), col, col + 1);
    split_conv = nullptr;
    if (!split_density(E) || env_int("TM_GRID_STEPS", 1) != 3) return;
    // bench.split_radial places both providers before the first density.
    // Recheck on species changes, and require one unambiguous second table.
    for (auto& op : E.ops) {
      auto* p = dynamic_cast<CRadial*>(op.get());
      if (!p || p->R.host.n_out != 1280) continue;
      if (split_conv || p->R.exact || !p->R.sp.table || p->R.sp.r_cut != rad(E).sp.r_cut ||
          p->R.sp.n_el != rad(E).sp.n_el || p->R.host.transform != TRANSFORM_AGNESI) {
        split_conv = nullptr;
        return;
      }
      split_conv = &p->R;
    }
  }
  const CudaRadial& rad(CudaEngineImpl& E) const { return *static_cast<CudaRadial*>(E.val(in[0]).provider); }
  const fp* wm(CudaEngineImpl& E) const { return rad(E).exact ? rad(E).Wm.p : nullptr; }
  const fp* dwm(CudaEngineImpl& E) const { return rad(E).exact ? rad(E).dWm.p : nullptr; }
  // the weights k_edge_sum reads: graph-sized Wm/dWm (untiled), this view's (TM_REX_VIEW; the table's n_out
  // is the row stride), or none (spline)
  std::pair<DSpline, WSrc> weights(CudaEngineImpl& E) const {
    auto& R = *static_cast<CudaRadial*>(E.val(in[0]).provider);
    DSpline s = R.sp;
    WSrc w;
    if (R.exact && R.lazy) {
      w = rex_view(E, R, col, col + 1);
      s.n_out = w.wstride;
    } else if (R.exact) {
      w.Wm = R.Wm.p;
      w.dWm = R.dWm.p;
    }
    return {s, w};
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
  }
  void forward(CudaEngineImpl& E) override;  // after CNodeDiv (its consumer may do this forward)
  bool bwd_done = false;  // set by the consuming node_div when it did this backward (fused, this call only)
  // TM_EDGE_SUM2 (fuse_edge_sums): pair, the edge_sum of the same radial placed right after this one; this one's
  // forward computes both (pair->fwd_done), the pair's backward both (bwd_done here)
  CEdgeSum* pair = nullptr;
  CEdgeSum* lead = nullptr;  // (on the pair: the first one)
  bool fwd_done = false, fused_now = false;
  // TM_ZBL_ES: the ZBL op whose forward this (first) op's k_edge_sum2 does this call (set by CZbl::forward, which
  // runs before; zo its output, zdv the stored dV/dr); zgo (TM_ZBL_BWD_ES): its dE/do, the pair's backward adding
  // its term (zbl_bwd_done then tells CZbl::backward)
  // zreq: asked by the ZBL op this call (consumed by this op's forward); zfwd: this call's launch did it
  bool zreq = false, zfwd = false, zbl_bwd = false, zbl_bwd_done = false;
  int zout = -1;  // the ZBL op's output (its gradient read at the backward)
  ZblParams zp{};
  fp* zo = nullptr;
  double* zdv = nullptr;
  bool fixed_packed(bool packed) const {
    return !two_warps && packed && zp.f32 == (sizeof(fp) == 4) && zp.fast && zp.skip;
  }
  ZLoc locations(CudaEngineImpl& E, bool bwd, bool packed = false, const CudaRadial* second = nullptr) const {
    // Mirror CConv::loc_run for one complete spline view. Do not publish
    // partial records or overwrite another provider's cache in backward.
    static const bool automatic = !std::getenv("TM_CONV_LOC") && !std::getenv("TM_CONV_ORDER") &&
                                  !std::getenv("TM_FUSE");
    const bool joined = !bwd && fixed_packed(packed) && zp.pairs && zp.p == 5;
    if (!automatic || (!second && !joined && (sizeof(fp) != 4 || !two_warps)) || !conv_loc_env() || !conv_order_env() ||
        E.gv.n0 || E.gv.N != E.g.N || E.geo_tiled || E.gv.E <= 0 || E.loc_q.n < size_t(E.gv.E) ||
        E.loc_q.n > size_t(INT32_MAX / 3) || E.loc_t.n < 2 * E.loc_q.n || (!bwd && !E.ord))
      return {};
    const auto& R = second ? *second : rad(E);
    if (R.exact || (!second && R.host.n_out != 1794) || R.table.n / (4 * R.sp.n_out) >= 0xffffffu) return {};
    auto& k = E.loc_key;
    const bool hit = k.seq == E.loc_seq && k.R == &R && k.snd == E.gv.sender.p &&
                     k.sp == E.gv.species_all.p && k.q == E.loc_q.p;
    if (bwd != hit) return {};
    if (!bwd) k = {E.loc_seq, &R, E.gv.sender.p, E.gv.species_all.p, E.loc_q.p};
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "zbl: density %s convolution locations\n", bwd ? "reads" : "writes");
    // (the backward pass reads the edges' own locations only)
    return {E.loc_q.p, reinterpret_cast<ZLoc2*>(E.loc_t.p), E.ord, reinterpret_cast<ZLoc2*>(E.ord_t), int(E.ord_n)};
  }
  // Only the density pair reads the compact rows. The interval index and
  // interpolation parameters are identical to those of the full table.
  bool packed_density(CudaEngineImpl& E, DSpline& s, int64_t c1, int64_t c2) const {
    if (!E.sm100 || (E.gv.N < 4096 && !small_packed) || c1 != kDensity0) return false;
    if (c2 != kDensity1 && !(c2 == 513 && rad(E).host.n_out == 514)) return false;
    const auto& R = rad(E);
    if (R.exact || !R.owner) return false;
    const auto& density = static_cast<const CRadial*>(R.owner)->density;
    if (!density.p) return false;
    // The full fp64 table can have two planes. The copy always interleaves
    // all four coefficients for each column, regardless of source layout.
    s.table = density.p;
    s.cstride = 4;
    s.cdoff = 2;
    s.n_out = 2;
    s.short_lo = s.short_hi = 0;
    if (env_flag("TM_DEBUG")) fprintf(stderr, "zbl: packed density columns on SM100\n");
    return true;
  }
  // The experimental split export keeps the two density columns next to
  // each other after the first convolution.
  bool split_density(CudaEngineImpl& E) const {
    if (!E.sm100 || col != kDensity0 || !pair || pair->col != kDensity0 + 1) return false;
    const auto& R = rad(E);
    return !R.exact && R.host.n_out == kDensity0 + 2 && R.host.transform == TRANSFORM_AGNESI && R.sp.table;
  }
  // E.present contains every species used by this graph. An expanded
  // element set invalidates preparation and CUDA graph replay together.
  bool single_density(CudaEngineImpl& E, bool packed, ZLoc& loc) const {
    if (E.present.size() != 1 || (loc.q && !packed)) return false;
    if (!packed && (sizeof(fp) != 4 || E.mixed || E.gv.N < 4096 || !split_density(E) || rad(E).sp.pseg))
      return false;
    loc.element = E.present.front();
    if (env_flag("TM_DEBUG")) fprintf(stderr, "zbl: single-element density pass on SM100\n");
    return true;
  }
  template <bool BWD>
  auto density_kernel(CudaEngineImpl& E, bool packed, ZLoc& loc) const {
    const bool single = !two_warps && single_density(E, packed, loc);
    if (fixed_packed(packed)) {
      if (env_flag("TM_DEBUG")) fprintf(stderr, "zbl: fixed packed density columns on SM100\n");
      // Only the forward evaluates the polynomial. Keep its multiplication order.
      if constexpr (!BWD) {
        if (zp.pairs && zp.p == 5) {
          if (env_flag("TM_DEBUG")) fprintf(stderr, "zbl: packed pair table with p=5 on SM100\n");
          if (loc.q) {
            if (single) return k_edge_sum2_zbl<false, false, true, true, true, true>;
            return k_edge_sum2_zbl<false, false, true, false, true, true>;
          }
          if (single) return k_edge_sum2_zbl<false, false, false, true, true, true>;
          return k_edge_sum2_zbl<false, false, false, false, true, true>;
        }
      }
      if (single) return k_edge_sum2_zbl<BWD, false, false, true, true>;
      return k_edge_sum2_zbl<BWD, false, false, false, true>;
    }
    if (single) return k_edge_sum2_zbl<BWD, false, false, true>;
    if (loc.q) return k_edge_sum2_zbl<BWD, true, true>;
    return two_warps ? k_edge_sum2_zbl<BWD, true> : k_edge_sum2_zbl<BWD>;
  }
  bool small_packed = false;  // automatic SM100 short-list density and ZBL fusion
  bool two_warps = false;  // this call's paired density and ZBL launch on SM80 or SM100
  bool zdv_act = false;  // (dv of the active edges only: the backward fused too)
  // this op's forward will launch k_edge_sum2 for both columns (CEdgeSum::forward's choice)
  bool pair_fwd_now(CudaEngineImpl& E);
  bool pair_ok(CudaEngineImpl& E) const {  // untiled, no checkpoint replays, plain edge weights, adjacent ops
    if (!pair || E.alch || E.active_tile_rows > 0 || E.checkpoint || E.halo.on) return false;
    auto& R = *static_cast<CudaRadial*>(E.val(in[0]).provider);
    if (R.exact && R.lazy) return false;
    return order >= 0 && pair->order == order + 1 && pair->in[0] == in[0];
  }
  void backward(CudaEngineImpl& E) override {
    if (bwd_done) {
      bwd_done = false;
      return;
    }
    // both backwards (the first's runs next: done), unless a folded node_div did the first's (bwd_done there)
    if (lead && lead->fused_now && !lead->bwd_done) {
      lead->fused_now = false;
      const auto ew = weights(E);
      const fp* zgo = lead->zfwd && lead->zbl_bwd && lead->zout >= 0 ? E.val(lead->zout).grad.p : nullptr;
      if (zgo && lead->zdv) {  // (TM_ZBL_BWD_ES: and the ZBL op's backward, from its stored dv)
        ZLoc loc = lead->locations(E, true);
        DSpline sp = ew.first;
        const bool packed = lead->packed_density(E, sp, lead->col, col);
        auto kernel = lead->density_kernel<true>(E, packed, loc);
        const unsigned grid = lead->two_warps ? unsigned(E.gv.N) : nblocks(E.gv.N * 32, 128);
        kernel<<<grid, lead->two_warps ? 64 : 128, 0, E.stream>>>(
            E.gv.N, sp, ew.second.Wm, ew.second.dWm, packed ? 0 : lead->col, packed ? 1 : col,
            E.gv.rows(), E.gv.sender.p, E.gv.species_all.p, E.gv.species.p, E.gv.r.p,
            E.val(lead->out).grad.p, E.val(out).grad.p, nullptr, nullptr,
            E.val(E.r_id).grad.p, lead->zp, nullptr, zgo, lead->zdv, lead->zdv_act ? 1 : 0, loc);
        lead->zbl_bwd_done = true;
        lead->bwd_done = true;
        return;
      }
      k_edge_sum2<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(
          E.gv.N, ew.first, ew.second.Wm, ew.second.dWm, lead->col, col, E.gv.rows(), E.gv.sender.p,
          E.gv.species_all.p, E.gv.species.p, E.gv.r.p, E.val(lead->out).grad.p, E.val(out).grad.p, nullptr, nullptr,
          E.val(E.r_id).grad.p);
      lead->bwd_done = true;
      return;
    }
    const auto ew = weights(E);
    if (E.alch) {  // alchemical edge weights
      k_edge_sum_alch<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(
          E.gv.N, ew.first, ew.second.Wm, ew.second.dWm, col, E.gv.rows(), E.gv.sender.p, E.gv.species_all.p,
          E.gv.species.p, E.gv.r.p, E.alch_we.p, E.val(out).grad.p, nullptr, E.val(E.r_id).grad.p, E.alch_ge.p);
      return;
    }
    k_edge_sum<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(
        E.gv.N, ew.first, ew.second.Wm, ew.second.dWm, col, E.gv.rows(), E.gv.sender.p, E.gv.species_all.p,
        E.gv.species.p, E.gv.r.p, E.val(out).grad.p, nullptr, E.val(E.r_id).grad.p);
  }
};

struct CNodeDiv : COp {
  fp a, b;
  DBuf<int64_t> boff, bw;
  int nb = 0;
  explicit CNodeDiv(const Params& p) : a(p.f("a")), b(p.f("b")) {}
  void bwd_reads(std::vector<int>& v) const override {
    v.push_back(in[1]);
    v.push_back(out);
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = E.val(in[0]).ir;
    std::vector<int64_t> o, w;
    for (size_t k = 0; k < E.val(in[0]).ir.b.size(); ++k) {
      o.push_back(E.val(in[0]).ir.b[k].off);
      w.push_back(E.val(in[0]).ir.block_dim(int(k)));
    }
    nb = int(o.size());
    boff.upload(o);
    bw.upload(w);
    // vectorised kernels when every block offset and width is a multiple of the vector width
    static const bool vec_on = [] { const char* v = std::getenv("TM_NODE_DIV"); return !(v && std::string(v) == "0"); }();
    vb.nb = 0;
    bool ok = vec_on && nb <= kNdMaxBlocks;
    for (int k = 0; ok && k < nb; ++k) ok = o[size_t(k)] % kV == 0 && w[size_t(k)] % kV == 0;
    if (ok) {
      vb.nb = nb;
      for (int k = 0; k < nb; ++k) {
        vb.off[k] = o[size_t(k)] / kV;
        vb.w[k] = w[size_t(k)] / kV;
      }
    }
  }
  static constexpr int kV = std::is_same_v<fp, float> ? 4 : 2;
  // rho's producer when its backward can run inside this op's backward: TM_NODE_DIV unset or 2, rho made by an
  // edge_sum and read by no other op, an untiled plan (one view of the graph for both ops) and no halo
  CEdgeSum* fused_edge_sum(CudaEngineImpl& E);
  // the same for the forward: also no checkpoint replay (a replayed edge_sum must compute rho itself) and the
  // vectorised kernel's alignment
  CEdgeSum* fuse_fwd(CudaEngineImpl& E) {
    if (!vb.nb || E.checkpoint || !al(E.val(in[0]).data.p) || !al(E.val(out).data.p)) return nullptr;
    return fused_edge_sum(E);
  }
  static NdEdgeSum es_args(CudaEngineImpl& E, const CEdgeSum& es) {
    NdEdgeSum p;
    p.Wm = es.wm(E);
    p.dWm = es.dwm(E);
    p.col = es.col;
    p.rows = E.gv.rows();
    p.snd = E.gv.sender.p;
    p.species = E.gv.species_all.p;
    p.species_r = E.gv.species.p;
    p.r = E.gv.r.p;
    p.gr = E.val(E.r_id).grad.p;
    return p;
  }
  NdBlocks vb{};
  static bool al(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
  // y = x / (a rho + b) (x may be y: a folded node_div in place); es: rho's edge_sum forward done here too
  void run_fwd(CudaEngineImpl& E, const fp* x, fp* y, CEdgeSum* es) {
    if (vb.nb && al(x) && al(y)) {
      if (es) {
        k_node_div_es_v<kV><<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, vb, a, b, E.val(in[1]).data.p, x, y,
                                                                     spline_of(E, es->in[0]), es_args(E, *es));
        return;
      }
      k_node_div_v<kV><<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, vb, a, b, E.val(in[1]).data.p, x, y);
      return;
    }
    k_node_div<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, nb, boff.p, bw.p, a, b,
                                                          E.val(in[1]).data.p, x, y);
  }
  // dE/drho (or rho's edge_sum backward, fused) from y and gy; gx (when not null) set to or increased by gy / (a rho
  // + b); gx may be gy (in place)
  // set_grho: dE/drho is set, not added to (its first writer, TM_ZERO_FOLD; a folded node_div only)
  void run_bwd(CudaEngineImpl& E, const fp* y, const fp* gy, fp* gx, bool set_gx, bool set_grho = false) {
    DValue& Rho = E.val(in[1]);
    if (vb.nb && al(y) && al(gy) && (!gx || al(gx))) {
      CEdgeSum* es = fused_edge_sum(E);
      if (es && Rho.needs_grad) {
        k_node_div_bwd_v<kV, true><<<unsigned(E.gv.N), 128, 0, E.stream>>>(
            E.gv.N, vb, a, b, Rho.data.p, y, gy, gx, Rho.grad.p, set_gx, spline_of(E, es->in[0]), es_args(E, *es));
        es->bwd_done = true;
        return;
      }
      k_node_div_bwd_v<kV><<<unsigned(E.gv.N), 128, 0, E.stream>>>(
          E.gv.N, vb, a, b, Rho.data.p, y, gy, gx, Rho.needs_grad ? Rho.grad.p : nullptr, set_gx, DSpline{},
          NdEdgeSum{}, set_grho);
      return;
    }
    k_node_div_bwd<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, nb, boff.p, bw.p, a, b, Rho.data.p, y, gy, gx,
                                                              Rho.needs_grad ? Rho.grad.p : nullptr, set_gx, set_grho);
  }
  void forward(CudaEngineImpl& E) override {
    if (E.gv.N == 0) return;
    const fp* x = E.val(in[0]).data.p;
    fp* y = E.val(out).data.p;
    run_fwd(E, x, y, vb.nb && al(x) && al(y) ? fuse_fwd(E) : nullptr);
  }
  void backward(CudaEngineImpl& E) override {
    DValue& X = E.val(in[0]);
    if (E.gv.N == 0) return;
    run_bwd(E, E.val(out).data.p, E.val(out).grad.p, X.needs_grad ? X.grad.p : nullptr, ovw(0));
  }
  bool may_overwrite(int q) const override { return q == 0 && in[0] != in[1]; }
};

CEdgeSum* CNodeDiv::fused_edge_sum(CudaEngineImpl& E) {
  static const bool on = [] { const char* v = std::getenv("TM_NODE_DIV"); return !v || std::string(v) != "1"; }();
  // (alchemical edge weights: the edge_sum op runs its weighted kernels itself)
  if (!on || !E.tsegs.empty() || E.alch) return nullptr;
  CEdgeSum* es = nullptr;
  int uses = 0;
  for (auto& op : E.ops) {
    if (op->out == in[1]) es = dynamic_cast<CEdgeSum*>(op.get());
    for (int v : op->in) uses += v == in[1];
  }
  return uses == 1 ? es : nullptr;
}

// A node_div folded into the linear that makes its input (TM_LIN_DIV): its kernels, run in place
struct NdFold : NodeDivFold {
  std::unique_ptr<CNodeDiv> nd;
  void forward_inplace(CudaEngineImpl& E, fp* y) override {
    if (fwd_by_consumer) return;  // (TM_SYMCON_DIVF: y's reader scales x as it reads it)
    if (E.gv.N > 0) nd->run_fwd(E, y, y, nullptr);
  }
  void backward(CudaEngineImpl& E, const fp* y, fp* g, bool scale_g, bool set_grho) override {
    if (by_consumer) {  // (done by y's reader this call: dE/drho set, dE/dy scaled; rho's edge_sum does its own backward)
      by_consumer = false;
      return;
    }
    if (!y_kept && E.gv.N > 0) throw std::logic_error("node_div: the plan did not keep its output for this backward");
    if (E.gv.N > 0) nd->run_bwd(E, y, g, scale_g ? g : nullptr, true, set_grho);
  }
};

}  // namespace

// node_div(x, rho) with x = linear(...) read by nothing else becomes the linear itself: it reads rho as a second
// input and writes y = x / (a rho + b) in x's place, its output kernels multiplying by 1 / (a rho + b) (the
// node_div's arithmetic, so the same bits; others: the node_div kernel in place), which saves the node_div's pass
// over x and y (two of the forward's three passes over the density-normalised messages; MACE-MPA-0, MP-0b3). The
// backward adds dE/drho and scales dE/dy to dE/dx in place before the linear's own backward, as the node_div did.
// The node_div's readers read x instead; its output is left unused (DValue::folded). rho's producer (the
// edge_sum) moves before the linear when it reads only values made before it. In program order, before any plan.
void fold_node_divs(CudaEngineImpl& E) {
  static const bool on = env_on("TM_LIN_DIV");
  if (!on) return;
  auto& ops = E.ops;
  bool any = false;
  for (auto& op : ops) any = any || dynamic_cast<CNodeDiv*>(op.get()) != nullptr;
  if (!any) return;
  // program order (a tiled plan may have moved ops): the next plan orders them again
  E.reorder_ops(false);
  E.plan_key[0] = -1;
  E.stale_graph();
  auto listed = [](const std::vector<int>& v, int k) { return std::find(v.begin(), v.end(), k) != v.end(); };
  bool changed = false;
  for (int j = 0; j < int(ops.size()); ++j) {
    auto* nd = dynamic_cast<CNodeDiv*>(ops[size_t(j)].get());
    if (!nd || nd->in.size() != 2 || nd->out < 0) continue;
    const int m = nd->in[0], rho = nd->in[1], o = nd->out;
    if (m == rho || listed(E.out_values, o) || listed(E.grad_out_values, o) || listed(E.out_values, m) ||
        listed(E.grad_out_values, m))
      continue;
    int li = -1, ri = -1, uses = 0;
    for (int i = 0; i < int(ops.size()); ++i) {
      if (ops[size_t(i)]->out == m) li = i;
      if (ops[size_t(i)]->out == rho) ri = i;
      for (int v : ops[size_t(i)]->in) uses += v == m;
    }
    if (li < 0 || li > j || ri < 0 || ri > j || uses != 1) continue;
    if (ops[size_t(li)]->tag != "linear" && ops[size_t(li)]->tag != "elem_linear") continue;
    bool early = true;  // rho's producer can run before the linear
    if (ri > li)
      for (int v : ops[size_t(ri)]->in)
        for (int i = li; i < int(ops.size()); ++i) early = early && ops[size_t(i)]->out != v;
    if (!early) continue;
    auto f = std::make_unique<NdFold>();
    NdFold* fr = f.get();
    f->a = nd->a;
    f->b = nd->b;
    f->rho = rho;
    std::unique_ptr<NodeDivFold> fb = std::move(f);
    if (!ops[size_t(li)]->fold_node_div(fb)) continue;
    fr->nd.reset(static_cast<CNodeDiv*>(ops[size_t(j)].release()));
    ops.erase(ops.begin() + j);
    ops[size_t(li)]->in.push_back(rho);
    if (ri > li) {
      auto p = std::move(ops[size_t(ri)]);
      ops.erase(ops.begin() + ri);
      ops.insert(ops.begin() + li, std::move(p));
    }
    for (auto& op : ops)
      for (int& v : op->in)
        if (v == o) v = m;
    DValue& V = E.val(o);
    V.folded = true;
    V.needs_grad = false;
    V.kind = Kind::NodeFeat;
    V.ir = Irreps{};
    V.data = Slot{};
    V.grad = Slot{};
    changed = true;
    --j;  // (the op after the node_div is at j now)
  }
  if (changed)
    for (size_t i = 0; i < ops.size(); ++i) ops[i]->order = int(i);
}

// TM_EDGE_SUM2 (#746; 0 off): two edge_sum ops of one radial (MACE-MPA-0's densities of both layers) in one launch
// each way: the later one is moved right after the first (it reads only the radial, made before both), whose
// forward computes both, and the later one's backward (now just before the first's) does both. Before any plan.
void fuse_edge_sums(CudaEngineImpl& E) {
  static const bool on = env_on("TM_EDGE_SUM2");
  if (!on) return;
  E.reorder_ops(false);
  auto& ops = E.ops;
  for (int i = 0; i < int(ops.size()); ++i) {
    auto* a = dynamic_cast<CEdgeSum*>(ops[size_t(i)].get());
    if (!a || a->pair || a->lead) continue;
    int pi = -1;  // the radial's producer
    for (int k = 0; k < int(ops.size()); ++k)
      if (ops[size_t(k)]->out == a->in[0]) pi = k;
    if (pi > i) continue;
    for (int j = i + 1; j < int(ops.size()); ++j) {
      auto* b = dynamic_cast<CEdgeSum*>(ops[size_t(j)].get());
      if (!b || b->pair || b->lead || b->in.size() != 1 || b->in[0] != a->in[0]) continue;
      if (j != i + 1) {
        auto p = std::move(ops[size_t(j)]);
        ops.erase(ops.begin() + j);
        ops.insert(ops.begin() + i + 1, std::move(p));
        E.plan_key[0] = -1;
        E.stale_graph();
      }
      a->pair = b;
      b->lead = a;
      break;
    }
  }
  for (size_t k = 0; k < ops.size(); ++k) ops[k]->order = int(k);
}

namespace {

bool CEdgeSum::pair_fwd_now(CudaEngineImpl& E) {
  if (fwd_done || lead) return false;
  for (auto& op : E.ops)  // the consuming node_div computes rho itself (TM_NODE_DIV=2)
    if (auto* nd = dynamic_cast<CNodeDiv*>(op.get()); nd && nd->in[1] == out && nd->fuse_fwd(E) == this) return false;
  if (!pair_ok(E)) return false;
  for (auto& op : E.ops)  // (neither may be the node_div's)
    if (auto* nd = dynamic_cast<CNodeDiv*>(op.get()); nd && nd->in[1] == pair->out) return false;
  return true;
}

void CEdgeSum::forward(CudaEngineImpl& E) {
  bwd_done = false;
  fused_now = false;
  zbl_bwd_done = false;
  const bool zf = zreq;  // (set by the ZBL op for this call only)
  zreq = false;
  zfwd = false;
  if (fwd_done) {  // (the first of the pair computed this one too)
    fwd_done = false;
    return;
  }
  const bool pf = pair_fwd_now(E);
  if (zf && !pf) throw std::runtime_error("edge_sum: the ZBL op left its forward (TM_ZBL_ES) to a launch that does not run");
  for (auto& op : E.ops)  // the consuming node_div computes rho itself (TM_NODE_DIV=2)
    if (auto* nd = dynamic_cast<CNodeDiv*>(op.get()); nd && nd->in[1] == out && nd->fuse_fwd(E) == this) return;
  const auto ew = weights(E);
  if (pair_ok(E)) {
    bool nd_pair = false;  // (neither may be the node_div's)
    for (auto& op : E.ops)
      if (auto* nd = dynamic_cast<CNodeDiv*>(op.get()); nd && nd->in[1] == pair->out) nd_pair = true;
    if (!nd_pair && zf) {  // (TM_ZBL_ES: and the ZBL op's forward)
      DSpline sp = ew.first;
      const bool packed = packed_density(E, sp, col, pair->col);
      const bool dual = split_conv && zp.pairs && zp.p == 5 && E.gv.N >= (sizeof(fp) == 4 ? 64 : 512) &&
                        !E.repeated_weights && !E.alch && !E.halo.on && (fixed_packed(packed) || !packed);
      const auto* second = dual ? split_conv : nullptr;
      ZLoc loc = locations(E, false, packed, second);
      auto launch = [&](auto kernel, auto records) {
        const unsigned grid = two_warps ? unsigned(E.gv.N) : nblocks(E.gv.N * 32, 128);
        kernel<<<grid, two_warps ? 64 : 128, 0, E.stream>>>(
            E.gv.N, sp, ew.second.Wm, ew.second.dWm, packed ? 0 : col, packed ? 1 : pair->col,
            E.gv.rows(), E.gv.sender.p, E.gv.species_all.p, E.gv.species.p, E.gv.r.p,
            nullptr, nullptr, E.val(out).data.p, E.val(pair->out).data.p,
            nullptr, zp, zo, nullptr, zdv, zdv_act ? 1 : 0, records);
      };
      if (second && loc.q) {
        const bool single = E.present.size() == 1;
        if (single) loc.element = E.present.front();
        if (env_flag("TM_DEBUG")) fprintf(stderr, "zbl: independent convolution grid on SM100\n");
        auto kernel = single ? k_edge_sum2_zbl<false, false, true, true, false, false, true>
                             : k_edge_sum2_zbl<false, false, true, false, false, false, true>;
        if (two_warps)
          kernel = single ? k_edge_sum2_zbl<false, true, true, true, false, false, true>
                          : k_edge_sum2_zbl<false, true, true, false, false, false, true>;
        else if (packed)
          kernel = single ? k_edge_sum2_zbl<false, false, true, true, true, true, true>
                          : k_edge_sum2_zbl<false, false, true, false, true, true, true>;
        launch(kernel, SplitLoc{loc, second->sp});
      } else {
        auto kernel = density_kernel<false>(E, packed, loc);
        launch(kernel, loc);
      }
      pair->fwd_done = true;
      fused_now = true;
      zfwd = true;  // (kept for the backward)
      return;
    }
    if (!nd_pair) {
      k_edge_sum2<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(
          E.gv.N, ew.first, ew.second.Wm, ew.second.dWm, col, pair->col, E.gv.rows(), E.gv.sender.p,
          E.gv.species_all.p, E.gv.species.p, E.gv.r.p, nullptr, nullptr, E.val(out).data.p, E.val(pair->out).data.p,
          nullptr);
      pair->fwd_done = true;
      fused_now = true;
      return;
    }
  }
  if (E.alch) {  // alchemical edge weights
    k_edge_sum_alch<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(
        E.gv.N, ew.first, ew.second.Wm, ew.second.dWm, col, E.gv.rows(), E.gv.sender.p, E.gv.species_all.p,
        E.gv.species.p, E.gv.r.p, E.alch_we.p, nullptr, E.val(out).data.p, nullptr, nullptr);
    return;
  }
  k_edge_sum<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(
      E.gv.N, ew.first, ew.second.Wm, ew.second.dWm, col, E.gv.rows(), E.gv.sender.p, E.gv.species_all.p,
      E.gv.species.p, E.gv.r.p, nullptr, E.val(out).data.p, nullptr);
}

struct CZbl : COp {
  ZblParams z{};
  DBuf<double> radii, Z;
  DBuf<ZblPair> pairs;
  explicit CZbl(const Params& p) {
    const auto& c = p.reals("c");
    for (int k = 0; k < 4; ++k) z.c[k] = c[k];
    z.p = int(p.i("p"));
    z.a_exp = p.f("a_exp");
    z.a_pref = p.f("a_prefactor");
    z.skip = env_on("TM_ZBL_SKIP");
    z.f32 = std::is_same_v<fp, float> && env_on("TM_ZBL_F32") ? 1 : 0;
    z.fast = env_on("TM_ZBL_FAST") ? 1 : 0;
    radii.upload(p.reals("radii"));
    Z.upload(p.reals("Z"));
    z.radii = radii.p;
    z.Z = Z.p;
    z.nel = int(p.reals("Z").size());
    if (env_on("TM_ZBL_TABLE") && z.nel > 0) {  // the per-pair table (TM_ZBL_TABLE=0: per edge, A/B, same bits)
      pairs.ensure(size_t(z.nel) * size_t(z.nel));
      k_zbl_pairs<<<unsigned((z.nel * z.nel + 127) / 128), 128>>>(z, pairs.p);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      z.pairs = pairs.p;
    }
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
    z.r_cut = E.r_max;
  }
  // TM_ZBL_BLOCK: 0 the warp-per-node kernel, 1 the block-per-node kernel always, default it up to 4096 nodes (A/B, bit-identical)
  static bool use_block(int64_t N) {
    static const int mode = [] {
      const char* v = std::getenv("TM_ZBL_BLOCK");
      return v && *v ? std::atoi(v) : -1;
    }();
    return mode == 1 || (mode < 0 && N <= 4096);
  }
  // the stored dV/dr: a whole untiled graph whose buffer zbl_dv_prepare sized
  static double* dv_buf(CudaEngineImpl& E) {
    const bool full = E.gv.n0 == 0 && E.gv.N == E.g.N;
    return full && E.g.E > 0 && int64_t(E.zbl_dv.n) >= E.g.E ? E.zbl_dv.p : nullptr;
  }
  // TM_ZBL_ES: the TM_EDGE_SUM2 pair (its first op) that runs after this op and before every reader of its output,
  // on warp-kernel sizes or on moderate-degree SM80 and SM100 graphs.
  bool fuse_medium = false, sm80_pair = false, sm100_pair = false;
  bool small_split = false;
  void prepare(CudaEngineImpl& E) override {
    const bool automatic = !std::getenv("TM_ZBL_BLOCK") && !env_flag("TM_DETERMINISTIC");
    // Preserve the original dispatch for explicit fusion or precision controls.
    fuse_medium = automatic && E.sm100;
    const bool pair_auto = automatic &&
                !std::getenv("TM_ZBL_ES") && !std::getenv("TM_ZBL_BWD_ES") && !std::getenv("TM_EDGE_SUM2") &&
                !std::getenv("TM_ZBL_DV") && !std::getenv("TM_ZBL_DV_WARP") && !std::getenv("TM_ZBL_SKIP") &&
                !std::getenv("TM_ZBL_FAST") && !std::getenv("TM_ZBL_F32") && !std::getenv("TM_ZBL_TABLE") &&
                !std::getenv("TM_NODE_DIV");
    sm80_pair = pair_auto && E.sm80;
    sm100_pair = pair_auto && E.sm100 && !std::getenv("TM_CONV_LOC") &&
                 !std::getenv("TM_CONV_ORDER") && !std::getenv("TM_FUSE");
    small_split = sm100_pair && sizeof(fp) == 4 && env_int("TM_GRID_STEPS", 1) == 3;
  }
  // Keep the small-graph policy and all explicit tuning overrides.
  // The wider density launch requires one complete, untiled view.
  bool sm80_extended(CudaEngineImpl& E) const {
    if (!sm80_pair || E.gv.N <= 768 || E.gv.N != E.g.N || E.geo_tiled || E.repeated_weights ||
        E.halo.on || E.alch || E.active_tile_rows || E.checkpoint)
      return false;
    const int64_t edges = E.skin_rows ? E.live() : E.gv.E;  // (a tile counts its own)
    const bool in_range = E.gv.N >= 1536 && E.gv.N <= 4096;
    constexpr int64_t degree_limit = 64;
    return in_range && edges >= 32 * E.gv.N && edges <= degree_limit * E.gv.N &&
           !std::getenv("TM_CONV_LOC") && !std::getenv("TM_CONV_ORDER") && !std::getenv("TM_FUSE");
  }
  CEdgeSum* es_now = nullptr;
  CEdgeSum* es_target(CudaEngineImpl& E) {
    static const bool on = env_on("TM_ZBL_ES");
    const int64_t edges = E.skin_rows ? E.live() : E.gv.E;  // (a tile counts its own)
    // SM100: the paired density kernel also handles mixed models, whose density
    // columns are fp32. Fusing saves two ZBL launches even on small fp32 graphs.
    // Keep the block kernel for standalone ZBL and all explicit settings.
    const int64_t min_nodes = std::is_same_v<fp, float> ? 64 : 3LL * E.n_sm;
    // On SM80 the second warp loads edges 32-63 while the first loads
    // edges 0-31. Individual rows can exceed the mean degree window.
    const bool small = sm80_pair && E.gv.N >= (sizeof(fp) == 4 ? 64 : 384) && E.gv.N <= 768 &&
                       E.gv.N == E.g.N && !E.geo_tiled && !E.repeated_weights && !E.halo.on &&
                       !E.active_tile_rows && !E.checkpoint;
    // A second warp can cover the next shell of dense 32-bit graphs.
    const int max_degree = small && sizeof(fp) == 4 ? 96 : 64;
    const bool medium = ((fuse_medium && E.gv.N >= min_nodes) || small) &&
                        edges >= 32 * E.gv.N && edges <= max_degree * E.gv.N;
    // A wide Verlet skin can put small systems over 64 neighbours per atom.
    // Use one warp per receiver for these rows and for small fp64 graphs
    // below the two-warp threshold. Keep the previous split-table policy.
    const bool compact = !medium && sm100_pair && !small_split && E.gv.N >= 64 &&
                         E.gv.N < 1024 && E.gv.N == E.g.N && !E.geo_tiled && !E.repeated_weights &&
                         !E.halo.on && !E.active_tile_rows && !E.checkpoint &&
                         edges >= 32 * E.gv.N &&
                         (edges <= 96 * E.gv.N ||
                          (sizeof(fp) == 4 && E.gv.N > 4LL * E.n_sm && edges <= 128 * E.gv.N));
    // Complement the small packed pass for complete 1794-column MPA-0
    // graphs with longer fp32 or mixed neighbour lists.
    const bool wide_mpa = !medium && sm100_pair && sizeof(fp) == 4 &&
                          E.gv.N >= 1024 && E.gv.N <= 4096 && E.gv.N == E.g.N &&
                          !E.geo_tiled && !E.repeated_weights && !E.halo.on &&
                          !E.active_tile_rows && !E.checkpoint &&
                          edges > 64 * E.gv.N && edges <= 96 * E.gv.N;
    // A small split export can use one pass even with a longer skin.
    const bool wide_split = small_split && E.gv.N >= 64 && E.gv.N < 512 &&
                            edges > 64 * E.gv.N && edges <= 96 * E.gv.N &&
                            E.gv.N == E.g.N && !E.geo_tiled && !E.repeated_weights;
    if (!on || E.alch || E.gv.N == 0 || (use_block(E.gv.N) && !medium && !compact && !wide_mpa && !wide_split && !sm80_extended(E)))
      return nullptr;
    int me = -1, first_reader = int(E.ops.size());
    for (int i = 0; i < int(E.ops.size()); ++i) {
      if (E.ops[size_t(i)].get() == this) me = i;
      for (int v : E.ops[size_t(i)]->in)
        if (v == out) first_reader = std::min(first_reader, i);
    }
    for (int i = me + 1; me >= 0 && i < first_reader; ++i)
      if (auto* es = dynamic_cast<CEdgeSum*>(E.ops[size_t(i)].get()); es && es->pair && es->pair_fwd_now(E)) {
        es->small_packed = compact && !es->rad(E).exact && es->rad(E).host.n_out == 1794;
        if (compact) {
          if (es->small_packed) return es;
          continue;
        }
        // Only a verified second table can consume the extra indices.
        if (small_split && E.gv.N < 512 && es->split_conv) return es;
        if (!use_block(E.gv.N) || (!es->rad(E).exact && es->rad(E).host.n_out == 1794)) return es;
        if (wide_split || wide_mpa) continue;
        if (sm100_pair && E.gv.N >= 512 && es->split_density(E)) return es;
      }
    return nullptr;
  }
  void forward(CudaEngineImpl& E) override {
    es_now = nullptr;
    if (E.alch) {  // alchemical edge weights
      if (E.gv.N > 0)
        k_zbl_alch<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(E.gv.N, z, E.gv.rows(), E.gv.sender.p,
                                                                    E.gv.species_all.p, E.gv.species.p, E.gv.r.p,
                                                                    E.alch_we.p, nullptr, E.val(out).data.p, nullptr,
                                                                    nullptr);
      return;
    }
    if (CEdgeSum* es = es_target(E)) {  // (TM_ZBL_ES: that op's launch computes this op's output)
      static const bool bwd_on = env_on("TM_ZBL_BWD_ES");
      es->zreq = true;
      // A second warp overlaps the two halves of a shell. With enough
      // receivers the existing single-warp launch fills the device.
      const bool short_pair = sm100_pair && E.gv.N == E.g.N && !E.geo_tiled && !E.repeated_weights &&
                              (sizeof(fp) == 4 ? E.gv.N <= (E.mixed ? 1024 : 2048)
                                               : E.gv.N <= 4LL * E.n_sm);
      es->two_warps = !es->small_packed && (sm80_pair || short_pair) && use_block(E.gv.N);
      es->zout = out;
      es->zp = z;
      es->zo = E.val(out).data.p;
      es->zdv = dv_buf(E);
      es->zbl_bwd = bwd_on && E.grads_now && E.val(out).grad.p && es->zdv;
      es->zdv_act = es->zbl_bwd;
      es_now = es;
      if (es->two_warps && env_flag("TM_DEBUG"))
        fprintf(stderr, "zbl: two warps per density pair on %s, N=%lld\n", E.sm100 ? "SM100" : "SM80",
                (long long)E.gv.N);
      static bool said = false;
      if (!said && env_flag("TM_DEBUG")) fprintf(stderr, "zbl: the forward in the edge_sum pair's launch (TM_ZBL_ES)\n");
      said = true;
      return;
    }
    if (E.gv.N > 0 && use_block(E.gv.N)) {
      k_zbl_blk<<<unsigned(E.gv.N), ZB, 0, E.stream>>>(E.gv.N, z, E.gv.rows(), E.gv.sender.p, E.gv.species_all.p,
                                                       E.gv.species.p, E.gv.r.p, nullptr, E.val(out).data.p, nullptr,
                                                       dv_buf(E));
      return;
    }
    k_zbl<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(E.gv.N, z, E.gv.rows(), E.gv.sender.p,
                                                     E.gv.species_all.p, E.gv.species.p, E.gv.r.p, nullptr,
                                                     E.val(out).data.p, nullptr, dv_buf(E));
  }
  void backward(CudaEngineImpl& E) override {
    if (es_now && es_now->zbl_bwd_done) {  // (TM_ZBL_BWD_ES: the edge_sum pair's backward added this op's term)
      es_now->zbl_bwd_done = false;
      return;
    }
    // (the forward stored dv of the active edges only, for a fused backward that did not run: evaluate again, the same
    // values)
    double* dv = es_now && es_now->zdv_act ? nullptr : dv_buf(E);
    if (E.alch) {
      if (E.gv.N > 0)
        k_zbl_alch<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(E.gv.N, z, E.gv.rows(), E.gv.sender.p,
                                                                    E.gv.species_all.p, E.gv.species.p, E.gv.r.p,
                                                                    E.alch_we.p, E.val(out).grad.p, nullptr,
                                                                    E.val(E.r_id).grad.p, E.alch_ge.p);
      return;
    }
    if (E.gv.N > 0 && use_block(E.gv.N)) {
      k_zbl_blk<<<unsigned(E.gv.N), ZB, 0, E.stream>>>(E.gv.N, z, E.gv.rows(), E.gv.sender.p, E.gv.species_all.p,
                                                       E.gv.species.p, E.gv.r.p, E.val(out).grad.p, nullptr,
                                                       E.val(E.r_id).grad.p, dv);
      return;
    }
    k_zbl<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(E.gv.N, z, E.gv.rows(), E.gv.sender.p,
                                                     E.gv.species_all.p, E.gv.species.p, E.gv.r.p,
                                                     E.val(out).grad.p, nullptr, E.val(E.r_id).grad.p, dv);
  }
};

struct CEdgeMlp : COp {
  RadialOp host;  // basis parameters
  BasisDev B{};
  DBuf<fp> bw, radii;
  std::vector<DBuf<fp>> W;
  std::vector<int64_t> width;
  std::vector<int> act;
  std::vector<fp> cst;
  int64_t nb, K;
  fp r_max;
  DBuf<fp> F, dF, cut, dcut, G, Gp, gF;
  std::vector<DBuf<fp>> Z, Hs;
  size_t workspace_bytes() const override {
    size_t n = F.n + dF.n + cut.n + dcut.n + G.n + Gp.n + gF.n + Hb.n;
    for (const auto& b : Z) n += b.n;
    for (const auto& b : Hs) n += b.n;
    return n * sizeof(fp);
  }
  explicit CEdgeMlp(const Params& p) : host(p) {
    nb = host.n_basis;
    K = p.i("n_out");
    r_max = p.f("r_max");
    const auto& a = p.ints("mlp_acts");
    const auto& c = p.reals("mlp_csts");
    for (size_t j = 0; j < a.size(); ++j) {
      const std::string key = j == 0 ? "w_r" : "w" + std::to_string(j);
      DBuf<fp> w;
      w.upload(p.reals(key));
      W.push_back(std::move(w));
      width.push_back(p.shape.at(key)[1]);
      act.push_back(int(a[j]));
      cst.push_back(c[j]);
    }
    Z.resize(W.size());
    Hs.resize(W.size());
    if (!host.bw.empty()) bw.upload(host.bw);
    if (!host.radii.empty()) radii.upload(host.radii);
    B.basis = host.basis; B.n_basis = int(nb); B.cut_p = host.cut_p; B.transform = host.transform;
    B.apply_cutoff = host.apply_cutoff; B.prefactor = host.prefactor; B.gcoeff = host.gcoeff;
    B.cut_rmax = host.cut_rmax; B.tq = host.tq; B.tp = host.tp; B.ta = host.ta;
    B.talpha = host.talpha; B.bw = bw.p; B.radii = radii.p;
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::Edge;
    E.val(out).cols = K;
  }
  // lean path (att): last layer linear and at least one hidden layer; TM_ATT_MLP=0 keeps the old path (A/B)
  DBuf<fp> Hb;  // the current hidden activation (masked for the last hidden layer)
  bool lean() const {
    static const bool on = env_on("TM_ATT_MLP");
    return on && W.size() >= 2 && act.back() < 0;
  }
  void forward_lean(CudaEngineImpl& E) {
    const int64_t Ne = E.gv.E;
    const size_t L = W.size();
    F.ensure(Ne * nb); dF.ensure(Ne * nb); cut.ensure(Ne); dcut.ensure(Ne);
    k_mlp_feats<<<nblocks(Ne, 128), 128, 0, E.stream>>>(Ne, B, E.gv.sender.p, E.gv.receiver.p,
                                                        E.gv.species.p, E.gv.r.p, F.p, dF.p, cut.p, dcut.p);
    int64_t maxh = 0;
    for (size_t j = 0; j + 1 < L; ++j) maxh = std::max(maxh, width[j]);
    Hb.ensure(Ne * maxh);
    for (size_t j = 0; j + 1 < L; ++j) {
      const int64_t w = width[j];
      Z[j].ensure(Ne * w);
      if (j == 0) E.gemm(false, false, Ne, w, nb, 1.0, F.p, nb, W[0].p, w, 0.0, Z[0].p, w);
      else E.gemm(false, false, Ne, w, width[j - 1], 1.0, Hb.p, width[j - 1], W[j].p, w, 0.0, Z[j].p, w);
      k_mlp_act_fused<<<nblocks(Ne * w, 256), 256, 0, E.stream>>>(
          Ne, w, E.gv.sender.p, E.gv.receiver.p, j == 0 ? E.val(in[1]).data.p : nullptr,
          j == 0 ? E.val(in[2]).data.p : nullptr, act[j], cst[j], j + 2 == L ? 1 : 0, r_max, B.apply_cutoff,
          E.gv.r.p, cut.p, Z[j].p, Hb.p);
    }
    E.gemm(false, false, Ne, K, width[L - 2], 1.0, Hb.p, width[L - 2], W[L - 1].p, K, 0.0, E.val(out).data.p, K);
  }
  void backward_lean(CudaEngineImpl& E) {
    const int64_t Ne = E.gv.E;
    const size_t L = W.size();
    fp* gr = E.val(E.r_id).grad.p;
    int64_t maxh = 0;
    for (size_t j = 0; j + 1 < L; ++j) maxh = std::max(maxh, width[j]);
    // dE/dz lives in Hb (the forward activations are not read again) and Gp: no third [E, max hidden] buffer
    Hb.ensure(Ne * maxh);
    Gp.ensure(Ne * maxh);
    fp* g = Hb.p;
    fp* gp = Gp.p;
    const int64_t wl = width[L - 2];
    // P = GR W_out^T into Gp, then G = mask * P * act'
    E.gemm(false, true, Ne, wl, K, 1.0, E.val(out).grad.p, K, W[L - 1].p, K, 0.0, Gp.p, wl);
    k_mlp_gact_last<<<nblocks(Ne * 32, 256), 256, 0, E.stream>>>(Ne, int(wl), act[L - 2], cst[L - 2], r_max,
                                                                B.apply_cutoff, E.gv.r.p, cut.p, dcut.p, Gp.p,
                                                                Z[L - 2].p, g, gr);
    for (size_t j = L - 2; j > 0; --j) {
      E.gemm(false, true, Ne, width[j - 1], width[j], 1.0, g, width[j], W[j].p, width[j], 0.0, gp, width[j - 1]);
      std::swap(g, gp);
      if (act[j - 1] >= 0)
        k_mlp_dact<<<nblocks(Ne * width[j - 1], 256), 256, 0, E.stream>>>(Ne * width[j - 1], act[j - 1],
                                                                          cst[j - 1], Z[j - 1].p, g);
    }
    backward_tail(E, g);
  }
  // From dE/dz1: the basis derivative and deterministic endpoint gradient gathers.
  void backward_tail(CudaEngineImpl& E, const fp* g) {
    const int64_t Ne = E.gv.E, N = E.gv.N;
    fp* gr = E.val(E.r_id).grad.p;
    gF.ensure(Ne * nb);
    E.gemm(false, true, Ne, nb, width[0], 1.0, g, width[0], W[0].p, width[0], 0.0, gF.p, nb);
    k_mlp_gr<<<nblocks(Ne, 128), 128, 0, E.stream>>>(Ne, int(nb), gF.p, dF.p, gr);
    DValue& Av = E.val(in[1]);
    DValue& Bv = E.val(in[2]);
    if (N && (Av.needs_grad || Bv.needs_grad))
      k_mlp_gnodes<<<nblocks(N * width[0], 256), 256, 0, E.stream>>>(
          N, width[0], E.gv.send_ptr.p, E.gv.send_edges32.p, E.gv.send_base, E.gv.row_ptr.p, g,
          Av.needs_grad ? Av.grad.p : nullptr, Bv.needs_grad ? Bv.grad.p : nullptr);
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t Ne = E.gv.E;
    if (Ne == 0) return;
    if (lean()) return forward_lean(E);
    F.ensure(Ne * nb); dF.ensure(Ne * nb); cut.ensure(Ne); dcut.ensure(Ne);
    k_mlp_feats<<<nblocks(Ne, 128), 128, 0, E.stream>>>(Ne, B, E.gv.sender.p, E.gv.receiver.p,
                                                        E.gv.species.p, E.gv.r.p, F.p, dF.p, cut.p, dcut.p);
    const size_t L = W.size();
    Z[0].ensure(Ne * width[0]);
    E.gemm(false, false, Ne, width[0], nb, 1.0, F.p, nb, W[0].p, width[0], 0.0, Z[0].p, width[0]);
    k_mlp_addnodes<<<nblocks(Ne * width[0], 256), 256, 0, E.stream>>>(
        Ne, width[0], E.gv.sender.p, E.gv.receiver.p, E.val(in[1]).data.p, E.val(in[2]).data.p, Z[0].p);
    for (size_t j = 0; j < L; ++j) {
      const int64_t n = Ne * width[j];
      Hs[j].ensure(n);
      if (act[j] >= 0)
        launch_act(n, act[j], cst[j], Z[j].p, Hs[j].p, E.stream);
      else
        CK(cudaMemcpyAsync(Hs[j].p, Z[j].p, n * sizeof(fp), cudaMemcpyDeviceToDevice, E.stream));
      if (j + 1 < L) {
        Z[j + 1].ensure(Ne * width[j + 1]);
        E.gemm(false, false, Ne, width[j + 1], width[j], 1.0, Hs[j].p, width[j], W[j + 1].p,
               width[j + 1], 0.0, Z[j + 1].p, width[j + 1]);
      }
    }
    k_mlp_out<<<nblocks(Ne * K, 256), 256, 0, E.stream>>>(Ne, K, r_max, B.apply_cutoff, E.gv.r.p,
                                                          cut.p, Hs[L - 1].p, E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t Ne = E.gv.E;
    if (Ne == 0) return;
    if (lean()) return backward_lean(E);
    const size_t L = W.size();
    fp* gr = E.val(E.r_id).grad.p;
    int64_t maxw = 0;
    for (auto w : width) maxw = std::max(maxw, w);
    G.ensure(Ne * maxw);
    Gp.ensure(Ne * maxw);
    k_mlp_gout<<<nblocks(Ne, 128), 128, 0, E.stream>>>(Ne, K, r_max, B.apply_cutoff, E.gv.r.p, cut.p,
                                                       dcut.p, E.val(out).grad.p, Hs[L - 1].p, G.p, gr);
    for (size_t j = L; j-- > 0;) {
      if (act[j] >= 0)
        k_mlp_dact<<<nblocks(Ne * width[j], 256), 256, 0, E.stream>>>(Ne * width[j], act[j], cst[j],
                                                                      Z[j].p, G.p);
      if (j == 0) break;
      E.gemm(false, true, Ne, width[j - 1], width[j], 1.0, G.p, width[j], W[j].p, width[j], 0.0,
             Gp.p, width[j - 1]);
      std::swap(G, Gp);
    }
    backward_tail(E, G.p);
  }
};

}  // namespace

bool radial_exact(const COp& op) {
  const auto* p = dynamic_cast<const CRadial*>(&op);
  return p && p->R.exact;
}
int64_t rex_need(const CudaEngineImpl& E, int64_t Ne) {
  int64_t per_edge = 0, scratch = 0;
  for (const auto& op : E.ops)
    if (const auto* p = dynamic_cast<const CRadial*>(op.get()); p && p->R.exact) {
      const int64_t mw = CRadial::scratch_width(p->R.host);
      per_edge += 2 * p->R.host.n_out;
      const int64_t ch = std::min(Ne, CRadial::chunk_edges(mw));
      scratch = std::max(scratch, 4 * ch * mw + (CRadial::direct_on() ? 2 * ch * p->R.host.n_basis : 0));
    }
  return (Ne * per_edge + scratch) * int64_t(sizeof(fp));
}
int64_t rex_held(const CudaEngineImpl& E, std::map<std::string, int64_t>* report) {
  // These are retained capacities. Wm/dWm and the tile views also occur in
  // op_workspaces. Keep the planner's aggregate inclusive of shared scratch.
  int64_t w = 0, dw = 0, v = 0, dv = 0;
  for (const auto& op : E.ops)
    if (const auto* p = dynamic_cast<const CRadial*>(op.get())) {
      w += int64_t(p->R.Wm.n);
      dw += int64_t(p->R.dWm.n);
      v += int64_t(p->R.Vm.n);
      dv += int64_t(p->R.dVm.n);
    }
  const int64_t bytes = sizeof(fp);
  if (report) {
    (*report)["radial_graph_weights"] = w * bytes;
    (*report)["radial_graph_derivatives"] = dw * bytes;
    (*report)["radial_view_weights"] = v * bytes;
    (*report)["radial_view_derivatives"] = dv * bytes;
  }
  return (w + dw + v + dv + int64_t(E.rex_scratch.n)) * bytes;
}

bool rex_view_on() {
  static const bool on = env_on("TM_REX_VIEW");
  return on;
}
// Per provider, budget the widest consumer over its largest view; untiled consumers retain graph-sized weights.
int64_t rex_view_need(const CudaEngineImpl& E, int64_t Ne, int64_t edges) {
  if (!rex_view_on() || E.tsegs.empty()) return rex_need(E, Ne);
  int64_t weights = 0, scratch = 0;
  for (const auto& op : E.ops)
    if (const auto* p = dynamic_cast<const CRadial*>(op.get()); p && p->R.exact) {
      const int64_t mw = CRadial::scratch_width(p->R.host);
      const int64_t view_edges = p->R.view_full ? Ne : edges;
      weights += 2 * view_edges * (p->R.span ? p->R.span : p->R.host.n_out);
      const int64_t ch = std::min(view_edges, CRadial::chunk_edges(mw));
      scratch = std::max(scratch, 4 * ch * mw + (CRadial::direct_on() ? 2 * ch * p->R.host.n_basis : 0));
    }
  return (weights + scratch) * int64_t(sizeof(fp));
}
WSrc rex_view(CudaEngineImpl& E, CudaRadial& R, int64_t c0, int64_t c1) {
  return static_cast<CRadial*>(R.owner)->view(E, c0, c1);
}
void rex_register(CudaRadial& R, int64_t c0, int64_t c1) {
  size_t g0, g1;
  int64_t lo, hi;
  static_cast<const CRadial*>(R.owner)->groups_of(c0, c1, g0, g1, lo, hi);
  R.span = std::max(R.span, hi - lo);
}

// The distance from which every edge op of the model gives exactly zero, values and derivatives (#756): the radial
// functions' cutoffs (spline tables and the exact MLP), the edge MLPs' and ZBL's, and the model's. Skin-list slots at
// or past it are dead: k_geom leaves their vec and Y rows (finite, from an earlier call or the zeroed allocation) and
// k_dvec writes zero dE/dvec. Convs read Y only through weights from one of these ops; +inf when another op reads
// r or Y (nothing is skipped).
double edge_dead_radius(const CudaEngineImpl& E) {
  double r = std::max(E.r_max_d, double(E.r_max));
  for (const auto& op : E.ops) {
    if (const auto* p = dynamic_cast<const CRadial*>(op.get())) {
      r = std::max({r, p->R.host.cut_rmax, p->R.sp.r_cut});
    } else if (const auto* m = dynamic_cast<const CEdgeMlp*>(op.get())) {
      r = std::max({r, double(m->r_max), m->host.cut_rmax});
    } else if (const auto* z = dynamic_cast<const CZbl*>(op.get())) {
      r = std::max(r, z->z.r_cut);
    } else if (!dynamic_cast<const CEdgeSum*>(op.get()) && op->tag != "conv") {
      for (int v : op->in)
        if (v == E.r_id || v == E.Y_id) return std::numeric_limits<double>::infinity();
    }
  }
  return r;
}

// Exact radial functions and the edge MLPs evaluate every stored edge into arrays of their own.
bool radial_rows_only(const CudaEngineImpl& E) {
  for (const auto& op : E.ops) {
    if (const auto* p = dynamic_cast<const CRadial*>(op.get()); p ? p->R.exact : false) return false;
    if (dynamic_cast<const CEdgeMlp*>(op.get())) return false;
  }
  return true;
}

// TM_ZBL_DV: ZBL's per-edge dV/dr buffer for untiled graphs on the block kernel's sizes (before the arena,
// outside capture; a new address makes the captured graph stale)
// TM_ZBL_DV_WARP (#746; 0 off): the warp-per-node kernel's sizes too (8 bytes per edge, in the untiled memory need)
static bool zbl_dv_on(const CudaEngineImpl& E, int64_t N) {
  static const bool on = env_on("TM_ZBL_DV");
  static const bool warp_on = env_int("TM_ZBL_DV_WARP", 1) != 0;
  if (!on || (!warp_on && !CZbl::use_block(N))) return false;
  for (auto& op : E.ops)
    if (dynamic_cast<CZbl*>(op.get())) return true;
  return false;
}
int64_t zbl_dv_bytes(const CudaEngineImpl& E, int64_t N, int64_t Ne) {
  return Ne > 0 && zbl_dv_on(E, N) ? Ne * int64_t(sizeof(double)) : 0;
}
void zbl_dv_prepare(CudaEngineImpl& E, int64_t N, int64_t Ne, bool tiled) {
  if (!zbl_dv_on(E, N) || tiled || Ne <= 0) {
    if (E.zbl_dv.p) {
      E.zbl_dv = DBuf<double>();
      E.stale_graph();
    }
    return;
  }
  if (int64_t(E.zbl_dv.n) >= Ne) return;
  E.zbl_dv = DBuf<double>();
  E.zbl_dv.ensure(size_t(Ne));
  E.stale_graph();
}

std::unique_ptr<COp> make_cuda_radial_op(const std::string& kind, const Params& p) {
  if (kind == "radial") return std::make_unique<CRadial>(p);
  if (kind == "edge_sum") return std::make_unique<CEdgeSum>(p);
  if (kind == "node_div") return std::make_unique<CNodeDiv>(p);
  if (kind == "zbl") return std::make_unique<CZbl>(p);
  if (kind == "edge_mlp") return std::make_unique<CEdgeMlp>(p);
  return nullptr;
}

void preload_radial() {
  cudaFuncAttributes attr;
  (void)cudaFuncGetAttributes(&attr, k_edge_sum);
}

}  // namespace TM_NS
}  // namespace turbomace
