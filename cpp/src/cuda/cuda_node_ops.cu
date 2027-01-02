// CUDA engine, node ops: species embedding, (element-dependent) linear maps, add, activations, gates, the
// NonLinear block's nl_gate, energy readout and node inputs (see cuda_engine_impl.cuh).

#include "cuda_engine_impl.cuh"
#include "turbomace/cuda_preload.hpp"
#include "cuda_kernels_common.cuh"

#include <cmath>

namespace turbomace {
namespace TM_NS {

static bool auto_mx_basis();

namespace {

// ============================================================================ kernels

// ---------------------------------------------------------------- simple node ops
template <bool Reset = false>
__global__ void k_embed(int64_t N, int64_t D, const int32_t* species, const fp* table, fp* o, int* error = nullptr,
                        const double* src = nullptr, double* dst = nullptr, int64_t words = 0) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (Reset) {
    if (!i) *error = 0;
    // The next launch consumes the positions and optional cell. Copy
    // padding as bytes, without reading its contents as a floating value.
    if (src && i < words) memcpy(dst + i, src + i, sizeof(double));
  }
  if (i >= N * D) return;
  const int64_t n = i / D, d = i % D;
  o[i] = table[int64_t(species[n]) * D + d];
}
__global__ void k_bias(int64_t N, int mul, const fp* b, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N * mul) y[i] += b[i % mul];
}
// a bias per element (CLinear::ebias, #760): row n of an l = 0 block gets the row of its species
__global__ void k_bias_elem(int64_t N, int mul, const fp* b, const int32_t* species, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N * mul) y[i] += b[int64_t(species[i / mul]) * mul + i % mul];
}
__global__ void k_axpy(int64_t n, fp a, const fp* x, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}
__global__ void k_add(int64_t n, const fp* a, const fp* b, fp* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = a[i] + b[i];
}
__global__ void k_act(int64_t n, int fn, fp cst, const fp* x, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = cst * d_act(fn, x[i]);
}
// ow (TM_ZERO_FOLD): the first writer of a gradient sets it, from a zero in a register instead of a zeroing
// launch before it (the same fma with a zero addend: the same bits)
__global__ void k_act_bwd(int64_t n, int fn, fp cst, const fp* x, const fp* gy,
                          fp* gx, int ow) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) gx[i] = (ow ? fp(0) : gx[i]) + gy[i] * cst * d_dact(fn, x[i]);
}
__global__ void k_axpy_ow(int64_t n, fp a, const fp* x, fp* y, int ow) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (ow ? fp(0) : y[i]) + a * x[i];
}
// add's backward, both input gradients in one pass (TM_ADD_BWD2): each as k_axpy_ow with a = 1, so the same bits
__global__ void k_add_bwd(int64_t n, const fp* gy, fp* g0, int ow0, fp* g1, int ow1) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const fp v = gy[i];
  g0[i] = (ow0 ? fp(0) : g0[i]) + v;
  g1[i] = (ow1 ? fp(0) : g1[i]) + v;
}
// TM_ZERO_FOLD=0: add and activation gradients are zeroed before their first writer as before (A/B, same bits)
bool zero_fold() {
  static const bool on = env_on("TM_ZERO_FOLD");
  return on;
}

// gate: thread per (node, gated channel); scalars handled by thread u < ns
struct GateDev {
  int ns, S0, n_g, fs, fg;
  fp cs, cg;
  const int64_t *in_off, *out_off;
  const int32_t *d, *mul, *goff;
};
__global__ void k_gate(int64_t N, GateDev G, const fp* x, const fp* gy, fp* y,
                       fp* gx) {
  const int64_t n = blockIdx.x;
  const fp* s = x + n * G.S0;
  for (int u = threadIdx.x; u < G.ns; u += blockDim.x) {
    if (!gy) y[n * G.ns + u] = G.cs * d_act(G.fs, s[u]);
    else gx[n * G.S0 + u] += gy[n * G.ns + u] * G.cs * d_dact(G.fs, s[u]);
  }
  for (int k = 0; k < G.n_g; ++k) {
    const int64_t d = G.d[k], mul = G.mul[k];
    const fp* xb = x + N * G.in_off[k] + n * d * mul;
    for (int64_t u = threadIdx.x; u < mul; u += blockDim.x) {
      const fp z = s[G.ns + G.goff[k] + u];
      const fp a = G.cg * d_act(G.fg, z);
      if (!gy) {
        fp* yb = y + N * G.out_off[k] + n * d * mul;
        for (int64_t m = 0; m < d; ++m) yb[m * mul + u] = xb[m * mul + u] * a;
      } else {
        const fp* gyb = gy + N * G.out_off[k] + n * d * mul;
        fp* gxb = gx + N * G.in_off[k] + n * d * mul;
        fp acc = 0;
        for (int64_t m = 0; m < d; ++m) {
          gxb[m * mul + u] += gyb[m * mul + u] * a;
          acc += gyb[m * mul + u] * xb[m * mul + u];
        }
        gx[n * G.S0 + G.ns + G.goff[k] + u] += acc * G.cg * d_dact(G.fg, z);
      }
    }
  }
}

// nl_gate: the NonLinear block's node_div -> add -> gate in one pass, y = gate(x) with
// x = m1 / (a rho + b) + res; res holds only some of x's blocks (r_off: its block offset per gated block, -1 none;
// r0: for x's scalar block 0). One thread block per node, threads over channels as k_gate.
struct NlGateDev {
  int64_t r0;
  const int64_t* r_off;
  fp a, b;
};
__global__ void k_nl_gate(int64_t N, GateDev G, NlGateDev R, const fp* m1, const fp* rho, const fp* res, fp* y) {
  const int64_t n = blockIdx.x;
  const fp inv = 1.0 / (R.a * rho[n] + R.b);
  const fp* s = m1 + n * G.S0;
  const fp* s_r = R.r0 >= 0 ? res + N * R.r0 + n * G.S0 : nullptr;
  for (int u = threadIdx.x; u < G.ns; u += blockDim.x) {
    const fp x = s_r ? s[u] * inv + s_r[u] : s[u] * inv;
    y[n * G.ns + u] = G.cs * d_act(G.fs, x);
  }
  for (int k = 0; k < G.n_g; ++k) {
    const int64_t d = G.d[k], mul = G.mul[k];
    const fp* xb = m1 + N * G.in_off[k] + n * d * mul;
    const fp* qb = R.r_off[k] >= 0 ? res + N * R.r_off[k] + n * d * mul : nullptr;
    fp* yb = y + N * G.out_off[k] + n * d * mul;
    for (int64_t u = threadIdx.x; u < mul; u += blockDim.x) {
      const int64_t q = G.ns + G.goff[k] + u;
      const fp z = s_r ? s[q] * inv + s_r[q] : s[q] * inv;
      const fp a = G.cg * d_act(G.fg, z);
      if (qb)
        for (int64_t m = 0; m < d; ++m) yb[m * mul + u] = (xb[m * mul + u] * inv + qb[m * mul + u]) * a;
      else
        for (int64_t m = 0; m < d; ++m) yb[m * mul + u] = (xb[m * mul + u] * inv) * a;
    }
  }
}
// backward: dE/dm1 = dE/dx / (a rho + b), dE/dres = dE/dx, dE/drho = -a / (a rho + b) sum dE/dx m1 / (a rho + b);
// set_*: the first writer overwrites instead of accumulating (every element is written exactly once)
__global__ void k_nl_gate_bwd(int64_t N, GateDev G, NlGateDev R, const fp* m1, const fp* rho, const fp* res,
                              const fp* gy, fp* gm, fp* gr, fp* grho, bool set_m, bool set_r, bool set_rho) {
  __shared__ fp wsum[32];
  const int64_t n = blockIdx.x;
  const fp inv = 1.0 / (R.a * rho[n] + R.b);
  const fp* s = m1 + n * G.S0;
  const fp* s_r = R.r0 >= 0 ? res + N * R.r0 + n * G.S0 : nullptr;
  fp* gs = gm ? gm + n * G.S0 : nullptr;
  fp* gs_r = s_r && gr ? gr + N * R.r0 + n * G.S0 : nullptr;
  fp racc = 0;
  for (int u = threadIdx.x; u < G.ns; u += blockDim.x) {
    const fp xm = s[u] * inv;
    const fp gx = gy[n * G.ns + u] * G.cs * d_dact(G.fs, s_r ? xm + s_r[u] : xm);
    racc += gx * xm;
    if (gs) gs[u] = (set_m ? fp(0) : gs[u]) + gx * inv;
    if (gs_r) gs_r[u] = (set_r ? fp(0) : gs_r[u]) + gx;
  }
  for (int k = 0; k < G.n_g; ++k) {
    const int64_t d = G.d[k], mul = G.mul[k];
    const fp* xb = m1 + N * G.in_off[k] + n * d * mul;
    const fp* qb = R.r_off[k] >= 0 ? res + N * R.r_off[k] + n * d * mul : nullptr;
    const fp* gyb = gy + N * G.out_off[k] + n * d * mul;
    fp* gmb = gm ? gm + N * G.in_off[k] + n * d * mul : nullptr;
    fp* grb = qb && gr ? gr + N * R.r_off[k] + n * d * mul : nullptr;
    for (int64_t u = threadIdx.x; u < mul; u += blockDim.x) {
      const int64_t q = G.ns + G.goff[k] + u;
      const fp zm = s[q] * inv;
      const fp z = s_r ? zm + s_r[q] : zm;
      const fp a = G.cg * d_act(G.fg, z);
      fp acc = 0;
      for (int64_t m = 0; m < d; ++m) {
        const int64_t i = m * mul + u;
        const fp xm = xb[i] * inv;
        const fp gx = gyb[i] * a;
        acc += gyb[i] * (qb ? xm + qb[i] : xm);
        racc += gx * xm;
        if (gmb) gmb[i] = (set_m ? fp(0) : gmb[i]) + gx * inv;
        if (grb) grb[i] = (set_r ? fp(0) : grb[i]) + gx;
      }
      const fp gz = acc * G.cg * d_dact(G.fg, z);
      racc += gz * zm;
      if (gs) gs[q] = (set_m ? fp(0) : gs[q]) + gz * inv;
      if (gs_r) gs_r[q] = (set_r ? fp(0) : gs_r[q]) + gz;
    }
  }
  if (!grho) return;  // uniform
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) racc += __shfl_down_sync(0xffffffffu, racc, o);
  if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = racc;
  __syncthreads();
  if (threadIdx.x == 0) {
    fp t = 0;
    for (int w = 0; w < int(blockDim.x >> 5); ++w) t += wsum[w];  // fixed order: deterministic
    grho[n] = (set_rho ? fp(0) : grho[n]) + -R.a * t * inv;
  }
}

__global__ void k_energy_final(int64_t N, double scale, double shift, const double* e0,
                               const int32_t* species, fp* o, double* final) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < N) {
    final[n] = e0[species[n]] + scale * double(o[n]) + shift;
    o[n] = fp(final[n]);
  }
}
__global__ void k_energy_add(int64_t N, const fp* x, fp* o, double* final) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < N) {
    final[n] += double(x[n]);
    o[n] = fp(final[n]);
  }
}
// TM_ENERGY_FUSE: the energy op in one kernel each way (the same per-element arithmetic as the launches it replaces:
// memset 0, one axpy (y += 1 * x, an fma with an exact product) per scaled input in order, k_energy_final, one
// k_energy_add per further input; backward: all inputs' axpy). The residual add's backward (two axpy) is not fused: fusing it
// makes the NVRTC symcon kernels slower (cause unknown), so those stay.
constexpr int kEnergyMaxIn = 8;
// TM_ENERGY_FUSE=0: the separate axpy / energy launches (A/B, bit-identical)
inline int energy_fuse_mask() {  // bit 0 forward, 1 the energy op's backward
  static const int mask = [] {
    const char* v = std::getenv("TM_ENERGY_FUSE");
    return v && *v ? std::atoi(v) : 3;
  }();
  return mask;
}
struct EnergyFwdArgs {
  const fp* x[kEnergyMaxIn];
  int n_in, n_scaled;
};
__global__ void k_energy_fwd(int64_t N, EnergyFwdArgs a, double scale, double shift, const double* e0,
                             const int32_t* species, fp* o, double* final) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= N) return;
  fp acc = 0;
  for (int k = 0; k < a.n_scaled; ++k) acc += fp(1) * a.x[k][n];
  double f = e0[species[n]] + scale * double(acc) + shift;
  fp ov = fp(f);
  for (int k = a.n_scaled; k < a.n_in; ++k) {
    f += double(a.x[k][n]);
    ov = fp(f);
  }
  final[n] = f;
  o[n] = ov;
}
struct EnergyBwdArgs {
  fp* y[kEnergyMaxIn];
  fp a[kEnergyMaxIn];
  int ow[kEnergyMaxIn];  // TM_ZERO_FOLD: set instead of add (the first writer of that gradient)
  int n;
};
__global__ void k_energy_bwd(int64_t N, EnergyBwdArgs a, const fp* x) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N) return;
  for (int k = 0; k < a.n; ++k) a.y[k][i] = (a.ow[k] ? fp(0) : a.y[k][i]) + a.a[k] * x[i];
}
__global__ void k_node_input(int64_t N, int64_t D, const int64_t* node_perm, const double* src,
                             fp* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * D) return;
  const int64_t j = i / D, k = i % D;
  dst[i] = src[node_perm[j] * D + k];
}
// a MACEField's field input: node j's 1x1o row is its system's external field (V/Angstrom)
__global__ void k_field_input(int64_t N, const int32_t* system, const double* field, fp* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= 3 * N) return;
  const int64_t j = i / 3, c = i % 3;
  dst[i] = fp(field[3 * int64_t(system[j]) + c]);
}
// one row per system (the joint embedding of per-system features): row of node j is src[system[j]]
__global__ void k_node_input_sys(int64_t N, int64_t D, const int32_t* system, const double* src, fp* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * D) return;
  const int64_t j = i / D, k = i % D;
  dst[i] = fp(src[int64_t(system[j]) * D + k]);
}

// ---------------------------------------------------------------- small-row linear (TM_LIN_SMALL, W3 round 5)
// One launch per linear (forward or backward) covering every output block, element range and path: a CTA owns a
// TM x 32 tile of one output segment (block x element range) and sums all its paths into registers, so the result
// is written once (bias added, or added to the gradient). Operand chunks are staged through registers into shared
// memory, the next chunk's loads issued before the current chunk's multiply-adds, so a small linear costs about one
// global-memory round trip per chunk instead of cuBLAS's per-k-tile latency (51 sgemm launches of 6-9 us each at
// 64 atoms). KS groups of warps split each chunk's k range (TM = 32 / KS rows per CTA, so small graphs get KS times
// more CTAs) and their partial sums are added in group order through shared memory. fp32 uses FMAs (2 x 4 outputs
// per thread), fp64 the DMMA m8n8k4 tensor-core instruction (IEEE fp64, like cuBLAS's dgemm kernels on sm_80).
// Each output is a sum in a fixed order that depends only on KS, which is chosen from the whole graph's node count.
// A two-stage register prefetch was slower (more registers, fewer CTAs per SM), and so were more k groups.
// Round 7 (lin-64): fp32 threads own 4 x 4 outputs (RM 4: A rows read as float4 along k, 8 shared-memory reads per 64
// FMAs instead of 12 per 32; TM = 16 RM / KS rows per CTA), the K chunk is halved (KCD 2: 64 fp32 / 32 fp64, half the
// registers and shared memory, the second half of K loads while the first is multiplied) and KS is chosen for at most
// TM_LIN_SMALL_CTA (2) CTAs per SM: a CTA's life is ~4 us of load latency and one wave of CTAs is cheaper than two
// (the old rule of 8 per SM ran 2 waves at 3-4 resident CTAs per SM). TM_LIN_SMALL_RM=2, _KCD=1, _CTA=8 give the old shape.
namespace lsm {
constexpr int TN = 32, NT = 128;
constexpr int VW = 16 / int(sizeof(fp));   // elements per 16-byte vector
constexpr int KC0 = 512 / int(sizeof(fp));  // largest K chunk: 128 fp32, 64 fp64 (16 KB per operand tile)
constexpr int MAXSEG = 24, MAXTERM = 48;
struct Term {
  const fp* x;  // rows of K contiguous values
  const fp* w;  // forward: [K, cols] row-major; transposed (backward): [cols, K]
  int K, pad;  // k_lin_mx: the weight exponent, or the FP32 readout's number of K groups
};
struct Seg {
  fp* y;  // rows x cols, row-major
  const fp* bias;
  const fp* rs;  // scale (Args::scale): rho of the segment's first node; row r belongs to node r / rd
  int rows, cols, cta0, t0, nt, pad;
  int rd, ref;  // ref (k_lin_mx): the rows of a tile are multiplied as their differences from its first row
};
struct Args {
  // scale (a folded node_div): forward, the outputs times 1 / (sa rho + sb); backward (k_lin_tc2 only), the rows of
  // dE/dy as they are read
  int nseg, trans, acc, scale;
  int wt, pad_wt;  // wt (TM_LIN_WT): a backward's weights already transposed, [K, cols] like a forward's (k_lin_small, big)
  fp sa, sb;
  Seg s[MAXSEG];
  Term t[MAXTERM];
  int64_t hoff;  // k_lin_mx: the weights' low halves, this many halves after the high ones (Term::w), and as many after
                 // those the rests of the weights of segments with Seg::ref
  const int* dsh;  // k_lin_mx: non-null, the weights' exponents on the device (Term::pad indexes it; mx_gemms)
  int fix;         // k_lin_mx: each fragment's bias correction (TM_MX_FIX, mx_fix; -1 by the kernel's KS)
};
template <class T> struct Vec;
template <> struct Vec<float> { using T = float4; };
template <> struct Vec<double> { using T = double2; };
using V = Vec<fp>::T;
}  // namespace lsm

// TM_LIN_WT: nb blocks of a [R, C] row-major weight transposed to [C, R] (a backward's B operand read like a forward's)
__global__ void k_lin_wt(int64_t n, int R, int C, const fp* __restrict__ src, fp* __restrict__ dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t rc = int64_t(R) * C, b = i / rc, q = i % rc;
  dst[b * rc + (q % C) * R + q / C] = src[i];
}

// In a fat binary every kernel must have a symbol on every target. For SM75
// the Ampere-only entry points below trap if an invalid dispatch reaches
// them. The checked runtime paths use the cuBLAS fallback on that device.
// one m8n8k4 fp64 tensor-core step (sm_80); the float overload is never called
__device__ __forceinline__ void lsm_dmma(double& c0, double& c1, double a, double b) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0, %1}, {%2}, {%3}, {%0, %1};"
               : "+d"(c0), "+d"(c1) : "d"(a), "d"(b));
}
__device__ __forceinline__ void lsm_dmma(float&, float&, float, float) {}

// SC: a folded node_div's scale in the output (forward); a template flag, so other launches keep their code
// DB (TM_LIN_SMALL_DB, #746; KS 1 only): two shared-memory stages, one barrier per chunk (the next chunk is stored
// into the other stage while this one is multiplied), for the short chunks (KCD 4, 8) that give the large linears of
// mid-size graphs more resident CTAs per SM. Each output's sum keeps its order (k ascending, terms in order), so the
// bits do not depend on KCD or DB while KS is 1.
// Full fixes K and the output width at 128. Tail keeps the row checks
// for partial fp32 tiles while retaining the same packed column arithmetic.
template <int KS, int KCD, int RM, bool SC = false, bool DB = false, bool Full = false, bool Tail = false,
          bool Square = false, bool Separate = false>
__device__ __forceinline__ void lin_small_pass(const lsm::Args& a, int pass) {
  using namespace lsm;
  constexpr bool F64 = sizeof(fp) == 8;  // fp64: DMMA m8n8k4 tensor-core multiply-adds (exact fp64 FMAs)
  // For a complete 64 x 64 fp32 tile, assign each thread eight rows
  // and four columns. The same A tile serves twice as many columns.
  static_assert(!Square || (!F64 && Full && !Tail && KS == 1 && RM == 4));
  constexpr int RMA = F64 ? 2 : Square ? 8 : RM;
  constexpr int TN = Square ? 64 : lsm::TN;
  constexpr int TM = 16 * (F64 ? 2 : RM) / KS;
  constexpr int KC = KC0 / KCD;         // K chunk (KCD 2: half the registers and shared memory, two stages for K = 128)
  constexpr int AV = TM * KC / VW / NT;   // A vectors per thread
  constexpr int BV = KC * TN / VW / NT;   // B vectors per thread (8)
  constexpr int KG = KC / KS;             // k per group and chunk
  constexpr int AS = KC + (F64 ? 4 : VW);  // row strides chosen against bank conflicts of the fragment reads
  constexpr int BS = TN + (F64 ? 4 : 0);
  constexpr int NS = DB ? 2 : 1;          // shared-memory stages
  static_assert(!Tail || (Full && !F64));
  static_assert(!DB || KS == 1, "two stages: no k groups");
  static_assert(KS == 1 || KS * TM * TN <= KC * BS, "partials fit in the B tile");
  static_assert(KG >= 8, "k per group and chunk");
  static_assert(NS * (TM * (KC + (F64 ? 4 : VW)) * sizeof(fp) + KC * BS * sizeof(fp)) <= 48 * 1024, "static shared memory");
  __shared__ __align__(16) fp As_[NS][TM][AS];
  __shared__ __align__(16) fp Bs_[NS][KC][BS];
  int st = 0;  // the stage store() writes and compute() reads
  // Segment offsets count 32-column tiles. Every full segment starts
  // at an even offset, so a square block owns two adjacent tiles.
  constexpr int step = Square ? 2 : 1;
  const int b = int(blockIdx.x) * step;
  int si = 0;
  while (si + 1 < a.nseg && a.s[si + 1].cta0 <= b) ++si;
  Seg S = a.s[si];
  if constexpr (Separate) {
    if (pass >= S.nt) return;  // uniform within a block
    S.t0 += pass;
    S.nt = 1;
  }
  if constexpr (Full) S.cols = 128;
  const int tiles_n = (S.cols + TN - 1) / TN;
  const int local = (b - S.cta0) / step;
  const int r0 = local / tiles_n * TM, c0 = local % tiles_n * TN;
  const int tid = int(threadIdx.x), lane = tid % 32, warp = tid / 32;
  // fp32: KS groups of NT/KS threads, each thread 2 rows x 4 columns. fp64: warp = (k group, 8-row group), each
  // thread the m8n8k4 accumulator pairs of four 8 x 8 column tiles.
  const int g = F64 ? warp / (4 / KS) : tid / (NT / KS);
  const int tc = tid % (NT / KS) % (TN / 4), tr = tid % (NT / KS) / (TN / 4), rw = warp % (4 / KS);
  auto orow = [&](int i, int j) { return F64 ? rw * 8 + lane / 4 : RMA * tr + i; };
  auto ocol = [&](int i, int j) { return F64 ? 8 * j + 2 * (lane % 4) + i : 4 * tc + j; };
  fp acc[RMA][4];
#pragma unroll
  for (int i = 0; i < RMA; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = fp(0);
  V ra[AV], rb[BV];
  const V vz = {};
  auto load = [&](int ti, int k0) {
    Term T = a.t[ti];
    if constexpr (Full) T.K = 128;
#pragma unroll
    for (int j = 0; j < AV; ++j) {  // A: row = idx / (KC/VW), vector kv = idx % (KC/VW)
      const int idx = tid + NT * j, row = idx / (KC / VW), k = k0 + idx % (KC / VW) * VW;
      const bool valid = (Full && !Tail) || (r0 + row < S.rows && (Full || k < T.K));
      ra[j] = valid ? *reinterpret_cast<const V*>(T.x + int64_t(r0 + row) * T.K + k) : vz;
    }
    if (Full || !a.trans || a.wt) {
#pragma unroll
      for (int j = 0; j < BV; ++j) {  // B [K, cols]: k = idx / (TN/VW), column vector idx % (TN/VW)
        const int idx = tid + NT * j, k = k0 + idx / (TN / VW), c = c0 + idx % (TN / VW) * VW;
        rb[j] = (Full || (k < T.K && c < S.cols)) ? *reinterpret_cast<const V*>(T.w + int64_t(k) * S.cols + c) : vz;
      }
    } else {
#pragma unroll
      for (int j = 0; j < BV; ++j) {  // B^T [cols, K]: column i = idx % TN, k vector idx / TN
        const int idx = tid + NT * j, c = c0 + idx % TN, k = k0 + idx / TN * VW;
        rb[j] = (Full || (k < T.K && c < S.cols)) ? *reinterpret_cast<const V*>(T.w + int64_t(c) * T.K + k) : vz;
      }
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int j = 0; j < AV; ++j) {
      const int idx = tid + NT * j;
      *reinterpret_cast<V*>(&As_[st][idx / (KC / VW)][idx % (KC / VW) * VW]) = ra[j];
    }
    if (Full || !a.trans || a.wt) {
#pragma unroll
      for (int j = 0; j < BV; ++j) {
        const int idx = tid + NT * j;
        *reinterpret_cast<V*>(&Bs_[st][idx / (TN / VW)][idx % (TN / VW) * VW]) = rb[j];
      }
    } else {
#pragma unroll
      for (int j = 0; j < BV; ++j) {
        const int idx = tid + NT * j, c = idx % TN, k = idx / TN * VW;
        const fp* v = reinterpret_cast<const fp*>(&rb[j]);
#pragma unroll
        for (int q = 0; q < VW; ++q) Bs_[st][k + q][c] = v[q];
      }
    }
  };
  auto compute = [&](int kc) {  // this group's k range of the chunk; past kc the tiles hold zeros
    const int kb = g * KG, ke = min(kb + KG, (kc + 7) & ~7);
    for (int k8 = kb; k8 < ke; k8 += 8) {
      if constexpr (F64) {
#pragma unroll
        for (int kk = 0; kk < 8; kk += 4) {
          const int k = k8 + kk + lane % 4;
          const fp av = As_[st][rw * 8 + lane / 4][k];
#pragma unroll
          for (int j = 0; j < 4; ++j) lsm_dmma(acc[0][j], acc[1][j], av, Bs_[st][k][8 * j + lane / 4]);
        }
      } else {
#pragma unroll
        for (int kk = 0; kk < 8; kk += 4) {  // A rows and B rows as 16-byte shared-memory reads
          const int k = k8 + kk;
          float av[RMA][4];
#pragma unroll
          for (int i = 0; i < RMA; ++i) {
            const float4 t = *reinterpret_cast<const float4*>(&As_[st][RMA * tr + i][k]);
            av[i][0] = t.x; av[i][1] = t.y; av[i][2] = t.z; av[i][3] = t.w;
          }
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 bv = *reinterpret_cast<const float4*>(&Bs_[st][k + q][4 * tc]);
#pragma unroll
            for (int i = 0; i < RMA; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && __CUDACC_VER_MAJOR__ >= 13
              // Each packed FMA updates two independent columns in the original k order.
              if constexpr (Full) {
                asm("{ .reg .b64 p, q, r, s, t; mov.b64 p, {%4,%4}; mov.b64 q, {%5,%6}; mov.b64 r, {%0,%1}; "
                    "fma.rn.f32x2 r, p, q, r; mov.b64 s, {%7,%8}; mov.b64 t, {%2,%3}; "
                    "fma.rn.f32x2 t, p, s, t; mov.b64 {%0,%1}, r; mov.b64 {%2,%3}, t; }"
                    : "+f"(acc[i][0]), "+f"(acc[i][1]), "+f"(acc[i][2]), "+f"(acc[i][3])
                    : "f"(av[i][q]), "f"(bv.x), "f"(bv.y), "f"(bv.z), "f"(bv.w));
              } else
#endif
              {
                acc[i][0] = fma(av[i][q], bv.x, acc[i][0]);
                acc[i][1] = fma(av[i][q], bv.y, acc[i][1]);
                acc[i][2] = fma(av[i][q], bv.z, acc[i][2]);
                acc[i][3] = fma(av[i][q], bv.w, acc[i][3]);
              }
            }
          }
        }
      }
    }
  };
  // stages (term, k chunk) in order; the next stage's operands are loaded into registers while one is multiplied
  const int tend = S.t0 + S.nt;
  auto adv = [&](int& ti, int& k0) {
    if (ti >= tend) return;
    k0 += KC;
    if (k0 >= (Full ? 128 : a.t[ti].K)) { ++ti; k0 = 0; }
  };
  int t0 = S.t0, k00 = 0;
  if (t0 < tend) load(t0, k00);
  while (t0 < tend) {
    const int kc = min(KC, a.t[t0].K - k00);
    if (!DB) __syncthreads();  // the previous chunk's multiply-adds are done (DB: they read the other stage)
    store();
    __syncthreads();
    adv(t0, k00);
    if (t0 < tend) load(t0, k00);  // in flight during the multiply-adds below
    compute(Full ? KC : kc);
    if (DB) st ^= 1;
  }
  if constexpr (Full && !F64 && KS > 1) {
    // Each lane owns four adjacent columns. Move each partial as one vector,
    // retaining the scalar path's k-group order for each accumulator.
    auto* red = reinterpret_cast<float4*>(&Bs_[0][0][0]);
    constexpr int stride = TM * TN / 4;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < RMA; ++i)
      red[g * stride + orow(i, 0) * (TN / 4) + tc] =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    __syncthreads();
    if (g == 0)
#pragma unroll
      for (int i = 0; i < RMA; ++i)
#pragma unroll
        for (int q = 1; q < KS; ++q) {
          const float4 v = red[q * stride + orow(i, 0) * (TN / 4) + tc];
          acc[i][0] += v.x;
          acc[i][1] += v.y;
          acc[i][2] += v.z;
          acc[i][3] += v.w;
        }
  } else if (KS > 1) {  // partial sums of the k groups, added in group order
    fp* red = &Bs_[0][0][0];  // [KS][TM][TN]
    __syncthreads();
#pragma unroll
    for (int i = 0; i < RMA; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) red[(g * TM + orow(i, j)) * TN + ocol(i, j)] = acc[i][j];
    __syncthreads();
    if (g == 0)
#pragma unroll
      for (int i = 0; i < RMA; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int o = orow(i, j) * TN + ocol(i, j);
          fp v = red[o];
#pragma unroll
          for (int q = 1; q < KS; ++q) v += red[q * TM * TN + o];
          acc[i][j] = v;
        }
  }
  if (g != 0) return;
#pragma unroll
  for (int i = 0; i < RMA; ++i) {
    fp inv = fp(1);  // (SC: once per row, orow does not depend on j; the node_div's arithmetic)
    if constexpr (SC)
      if (r0 + orow(i, 0) < S.rows) inv = fp(1) / (a.sa * S.rs[(r0 + orow(i, 0)) / S.rd] + a.sb);
    if constexpr (Full && !F64) {
      const int r = r0 + orow(i, 0), c = c0 + ocol(i, 0);
      if (Tail && r >= S.rows) continue;
      auto* yp = reinterpret_cast<float4*>(S.y + int64_t(r) * S.cols + c);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (S.bias) acc[i][j] += S.bias[c + j];
        if constexpr (SC) acc[i][j] *= inv;
      }
      if (a.acc) {
        const float4 v = *yp;
        acc[i][0] = v.x + acc[i][0];
        acc[i][1] = v.y + acc[i][1];
        acc[i][2] = v.z + acc[i][2];
        acc[i][3] = v.w + acc[i][3];
      }
      *yp = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
      continue;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = r0 + orow(i, j), c = c0 + ocol(i, j);
      if (!Full && (r >= S.rows || c >= S.cols)) continue;
      fp v = acc[i][j];
      if (S.bias) v += S.bias[c];
      if constexpr (SC) v = v * inv;
      fp* yp = S.y + int64_t(r) * S.cols + c;
      *yp = (a.acc || (Separate && pass)) ? *yp + v : v;
    }
  }
}

template <int KS, int KCD, int RM, bool SC = false, bool DB = false, bool Full = false, bool Tail = false,
          bool Square = false, bool Separate = false>
__global__ void __launch_bounds__(lsm::NT) k_lin_small(const __grid_constant__ lsm::Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  // The two reverse maps must finish their own K reductions before
  // addition. Keep the scalar tiles in one block across both passes.
  lin_small_pass<KS, KCD, RM, SC, DB, Full, Tail, Square, Separate>(a, 0);
  if constexpr (Separate) {
    static_assert(!Full && !SC && !DB);
    __syncthreads();
    lin_small_pass<KS, KCD, RM, SC, DB, Full, Tail, Square, Separate>(a, 1);
  }
#endif
}

// ---------------------------------------------------------------- narrow linear (TM_LIN_NARROW)
// Linears with a multiplicity that is not a multiple of the 16-byte vector width (the readouts' 1x0e outputs: 128 -> 1
// and 16 -> 1, cuBLAS's gemv / dot + reduce / k = 1 gemm launches before), small graphs: the segments and terms of
// k_lin_small, L lanes per output element. Lane l sums k = l, l + L, ... of every term in term order, then an xor
// tree (L = 32) adds the lanes; then the bias, then the accumulation. Outputs are numbered segment by segment
// (s.cta0 is the segment's first output).
template <int L>
__global__ void __launch_bounds__(128) k_lin_narrow(const __grid_constant__ lsm::Args a, int64_t total) {
  using namespace lsm;
  const int64_t o = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / L;
  const int lane = int(threadIdx.x) % L;
  if (o >= total) return;
  int si = 0;
  while (si + 1 < a.nseg && a.s[si + 1].cta0 <= o) ++si;
  const Seg S = a.s[si];
  const int64_t q = o - S.cta0;
  const int r = int(q / S.cols), c = int(q % S.cols);
  fp v = 0;
  for (int ti = S.t0; ti < S.t0 + S.nt; ++ti) {
    const Term T = a.t[ti];
    const fp* xr = T.x + int64_t(r) * T.K;
    if (!a.trans)
      for (int k = lane; k < T.K; k += L) v = fma(xr[k], T.w[int64_t(k) * S.cols + c], v);
    else
      for (int k = lane; k < T.K; k += L) v = fma(xr[k], T.w[int64_t(c) * T.K + k], v);
  }
  if (L == 32) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  }
  if (lane) return;
  if (S.bias) v += S.bias[c];
  fp* yp = S.y + int64_t(r) * S.cols + c;
  *yp = a.acc ? *yp + v : v;
}

// ---------------------------------------------------------------- tensor-core linear for large graphs (TM_LIN_TC)
// The same segments/terms as k_lin_small (one launch per linear and pass, paths summed in registers) on the TF32
// tensor cores with 3xTF32 error compensation: each fp32 operand is split x = hi + lo (hi = x rounded to TF32, lo =
// the exact remainder rounded to TF32) and a product is hi*hi + hi*lo + lo*hi (the lo*lo term, ~2^-22 relative, is
// dropped), accumulated in fp32 in the order small terms first. That keeps fp32 accuracy at 3 tensor-core MMAs
// instead of the SIMT FMAs cuBLAS sgemm uses. A CTA owns 64 x 64 outputs of one segment; 4 warps of 32 x 32;
// K chunks of 32 through shared memory with a two-stage cp.async pipeline. Each output is one sum in a fixed order
// (terms in order, k ascending) that depends on nothing but its row and column, so tiles and replays agree bit for bit.
namespace lsm {
constexpr int TCM = 64, TCN = 64, TCK = 32, TCAS = TCK + 4, TCBS = TCN + 8;
}
__device__ __forceinline__ void tc_cp16(void* dst, const void* src, bool ok) {
  const unsigned d = unsigned(__cvta_generic_to_shared(dst));
  const int sz = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(sz));
}
__device__ __forceinline__ unsigned tc_tf32(float x) {
  unsigned r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ void tc_split(float x, unsigned& hi, unsigned& lo) {
  hi = tc_tf32(x);
  lo = tc_tf32(x - __uint_as_float(hi));
}
__device__ __forceinline__ void tc_mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool ON, int CH, bool SC = false>  // SC: as k_lin_small's
__global__ void __launch_bounds__(128) k_lin_tc(const __grid_constant__ lsm::Args a) {  // CH: k8 steps per fp32 add
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  if constexpr (ON) {
    using namespace lsm;
    __shared__ __align__(16) float As[2][TCM * TCAS];
    __shared__ __align__(16) float Bs[2][TCK * TCBS];  // forward [k][n] stride TCBS; backward [n][k] stride TCAS (same size)
    const int b = int(blockIdx.x);
    int si = 0;
    while (si + 1 < a.nseg && a.s[si + 1].cta0 <= b) ++si;
    const Seg S = a.s[si];
    const int tiles_n = (S.cols + TCN - 1) / TCN;
    const int r0 = (b - S.cta0) / tiles_n * TCM, c0 = (b - S.cta0) % tiles_n * TCN;
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
    const bool tr = a.trans != 0;
    const int tend = S.t0 + S.nt;
    int nst = 0;
    for (int ti = S.t0; ti < tend; ++ti) nst += (a.t[ti].K + TCK - 1) / TCK;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
    int lt = S.t0, lk = 0;
    auto issue = [&](int buf) {
      const Term T = a.t[lt];
#pragma unroll
      for (int j = 0; j < 4; ++j) {  // A: 64 rows x 8 vectors
        const int idx = tid + 128 * j, row = idx >> 3, kv = (idx & 7) * 4, k = lk + kv;
        const bool ok = r0 + row < S.rows && k < T.K;
        tc_cp16(&As[buf][row * TCAS + kv], ok ? T.x + int64_t(r0 + row) * T.K + k : T.x, ok);
      }
      if (!tr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // B [k][n]: 32 k x 16 vectors
          const int idx = tid + 128 * j, kk = idx >> 4, cv = (idx & 15) * 4, k = lk + kk, c = c0 + cv;
          const bool ok = k < T.K && c < S.cols;
          tc_cp16(&Bs[buf][kk * TCBS + cv], ok ? T.w + int64_t(k) * S.cols + c : T.w, ok);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // B^T [n][k]: 64 n x 8 vectors (W is [cols, K])
          const int idx = tid + 128 * j, n = idx >> 3, kv = (idx & 7) * 4, k = lk + kv, c = c0 + n;
          const bool ok = k < T.K && c < S.cols;
          tc_cp16(&Bs[buf][n * TCAS + kv], ok ? T.w + int64_t(c) * T.K + k : T.w, ok);
        }
      }
      lk += TCK;
      if (lk >= T.K) { ++lt; lk = 0; }
    };
    if (nst > 0) {
      issue(0);
      asm volatile("cp.async.commit_group;");
    }
    for (int s = 0; s < nst; ++s) {
      if (s + 1 < nst) {
        issue((s + 1) & 1);
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
      } else {
        asm volatile("cp.async.wait_group 0;");
      }
      __syncthreads();
      const float* A = As[s & 1];
      const float* B = Bs[s & 1];
#pragma unroll
      for (int kb = 0; kb < TCK; kb += 8 * CH) {
        // the tensor cores truncate when they accumulate: CH k8 steps are summed in a fresh fragment, which is then
        // added to the running sum with a rounded fp32 add
        float tmp[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) tmp[mt][nt][q] = 0.f;
#pragma unroll
        for (int j = 0; j < CH; ++j) {
          const int k8 = kb + 8 * j;
          unsigned ah[2][4], al[2][4];
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            const int rb = (wm * 32 + mt * 16 + g) * TCAS + k8 + t;
            tc_split(A[rb], ah[mt][0], al[mt][0]);
            tc_split(A[rb + 8 * TCAS], ah[mt][1], al[mt][1]);
            tc_split(A[rb + 4], ah[mt][2], al[mt][2]);
            tc_split(A[rb + 8 * TCAS + 4], ah[mt][3], al[mt][3]);
          }
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            float b0, b1;
            const int n = wn * 32 + nt * 8 + g;
            if (!tr) {
              b0 = B[(k8 + t) * TCBS + n];
              b1 = B[(k8 + t + 4) * TCBS + n];
            } else {
              b0 = B[n * TCAS + k8 + t];
              b1 = B[n * TCAS + k8 + t + 4];
            }
            unsigned bh0, bl0, bh1, bl1;
            tc_split(b0, bh0, bl0);
            tc_split(b1, bh1, bl1);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
              tc_mma(tmp[mt][nt], al[mt], bh0, bh1);
              tc_mma(tmp[mt][nt], ah[mt], bl0, bl1);
              tc_mma(tmp[mt][nt], ah[mt], bh0, bh1);
            }
          }
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] += tmp[mt][nt][q];
      }
      __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col = c0 + wn * 32 + nt * 8 + 2 * t;
        if (col >= S.cols) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = r0 + wm * 32 + mt * 16 + g + 8 * h;
          if (row >= S.rows) continue;
          float v0 = acc[mt][nt][2 * h], v1 = acc[mt][nt][2 * h + 1];
          if (S.bias) {
            v0 += S.bias[col];
            v1 += S.bias[col + 1];
          }
          if constexpr (SC) {  // a folded node_div: its arithmetic
            const float inv = float(1) / (a.sa * S.rs[row / S.rd] + a.sb);
            v0 = v0 * inv;
            v1 = v1 * inv;
          }
          float2* yp = reinterpret_cast<float2*>(S.y + int64_t(row) * S.cols + col);
          if (a.acc) {
            const float2 o = *yp;
            v0 += o.x;
            v1 += o.y;
          }
          *yp = make_float2(v0, v1);
        }
      }
  }
#endif
}

// ---- k_lin_tc2 (TM_LIN_TC2): the same arithmetic as k_lin_tc, bit for bit, in a tile shape and instruction order the
// tensor pipe keeps busier. A CTA owns 128 x 64 outputs, 8 warps of 32 x 32 (two CTAs per SM, 128 registers); K chunks
// of 32 through a two-stage cp.async pipeline; the TF32 rounding is integer arithmetic (x + 0x1000 & ~0x1fff is
// cvt.rna.tf32 for every finite value and the infinities, and runs on the integer pipe, not the conversion unit); and
// the three MMAs of a k8 step are issued breadth first over the warp's eight 16 x 8 tiles (the tiles' dependent chains
// interleave, where lo*hi, hi*lo, hi*hi back to back on one tile wait for each other's results), the MMA without
// `volatile` so the compiler may schedule the fragment adds between them. Each output is still one fp32 sum in the same
// order (terms, k ascending, per k8 the three products into a fresh fragment, then one rounded add).
namespace lsm {
constexpr int T2M = 128, T2N = 64, T2K = 32, T2AS = T2K + 4, T2BS = T2N + 8, T2THREADS = 256;
constexpr int T2A_FLOATS = T2M * T2AS, T2B_FLOATS = (T2K * T2BS > T2N * T2AS ? T2K * T2BS : T2N * T2AS);
constexpr int T2_SMEM = 4 * 2 * (T2A_FLOATS + T2B_FLOATS);
}
__device__ __forceinline__ unsigned tc_tf32i(float x) { return (__float_as_uint(x) + 0x1000u) & 0xffffe000u; }
__device__ __forceinline__ void tc_split_i(float x, unsigned& hi, unsigned& lo) {
  hi = tc_tf32i(x);
  lo = tc_tf32i(x - __uint_as_float(hi));
}
__device__ __forceinline__ void tc_mma_free(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// SC (a folded node_div; template flags, so other launches keep their code): 1, the outputs times 1 / (a rho + b)
// (forward); 2, each A row times it before it is split (backward), the node_div's product, so the same bits as
// reading dE/dx scaled by its kernel
template <bool ON, int SC = 0>
__global__ void __launch_bounds__(lsm::T2THREADS, 2) k_lin_tc2(const __grid_constant__ lsm::Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  if constexpr (ON) {
    using namespace lsm;
    constexpr int MT = 2, NT = 4, ST = 2;
    extern __shared__ __align__(16) float sm2[];
    float* As = sm2;
    float* Bs = sm2 + ST * T2A_FLOATS;
    const int b = int(blockIdx.x);
    int si = 0;
    while (si + 1 < a.nseg && a.s[si + 1].cta0 <= b) ++si;
    const Seg S = a.s[si];
    const int tiles_n = (S.cols + T2N - 1) / T2N;
    const int r0 = (b - S.cta0) / tiles_n * T2M, c0 = (b - S.cta0) % tiles_n * T2N;
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
    const bool tr = a.trans != 0;
    const int tend = S.t0 + S.nt;
    int nst = 0;
    for (int ti = S.t0; ti < tend; ++ti) nst += (a.t[ti].K + T2K - 1) / T2K;
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
    float rsc[MT][2];  // (SC == 2) the scales of this thread's A rows
    if constexpr (SC == 2) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = r0 + wm * 32 + mt * 16 + g + 8 * h;
          rsc[mt][h] = row < S.rows ? float(1) / (a.sa * S.rs[row / S.rd] + a.sb) : 0.f;
        }
    }
    int lt = S.t0, lk = 0;
    auto issue = [&](int buf) {
      const Term T = a.t[lt];
      float* Ad = As + buf * T2A_FLOATS;
      float* Bd = Bs + buf * T2B_FLOATS;
#pragma unroll
      for (int j = 0; j < T2M * 8 / T2THREADS; ++j) {  // A: 128 rows x 8 vectors
        const int idx = tid + T2THREADS * j, row = idx >> 3, kv = (idx & 7) * 4, k = lk + kv;
        const bool ok = r0 + row < S.rows && k < T.K;
        tc_cp16(&Ad[row * T2AS + kv], ok ? T.x + int64_t(r0 + row) * T.K + k : T.x, ok);
      }
      if (!tr) {
#pragma unroll
        for (int j = 0; j < T2K * T2N / 4 / T2THREADS; ++j) {  // B [k][n]: 32 k x 16 vectors
          const int idx = tid + T2THREADS * j, kk = idx >> 4, cv = (idx & 15) * 4, k = lk + kk, c = c0 + cv;
          const bool ok = k < T.K && c < S.cols;
          tc_cp16(&Bd[kk * T2BS + cv], ok ? T.w + int64_t(k) * S.cols + c : T.w, ok);
        }
      } else {
#pragma unroll
        for (int j = 0; j < T2N * 8 / T2THREADS; ++j) {  // B^T [n][k]: 64 n x 8 vectors (W is [cols, K])
          const int idx = tid + T2THREADS * j, n = idx >> 3, kv = (idx & 7) * 4, k = lk + kv, c = c0 + n;
          const bool ok = k < T.K && c < S.cols;
          tc_cp16(&Bd[n * T2AS + kv], ok ? T.w + int64_t(c) * T.K + k : T.w, ok);
        }
      }
      lk += T2K;
      if (lk >= T.K) { ++lt; lk = 0; }
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
      if (s < nst) issue(s);
      asm volatile("cp.async.commit_group;");
    }
    for (int s = 0; s < nst; ++s) {
      asm volatile("cp.async.wait_group %0;" ::"n"(ST - 2));
      __syncthreads();  // stage s landed; every warp is done with the stage the next load overwrites
      if (s + ST - 1 < nst) issue((s + ST - 1) % ST);
      asm volatile("cp.async.commit_group;");
      const float* A = As + (s % ST) * T2A_FLOATS;
      const float* B = Bs + (s % ST) * T2B_FLOATS;
#pragma unroll
      for (int kb = 0; kb < T2K; kb += 8) {
        unsigned ah[MT][4], al[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int rb = (wm * 32 + mt * 16 + g) * T2AS + kb + t;
          if constexpr (SC == 2) {
            const float s0 = rsc[mt][0], s1 = rsc[mt][1];
            tc_split_i(A[rb] * s0, ah[mt][0], al[mt][0]);
            tc_split_i(A[rb + 8 * T2AS] * s1, ah[mt][1], al[mt][1]);
            tc_split_i(A[rb + 4] * s0, ah[mt][2], al[mt][2]);
            tc_split_i(A[rb + 8 * T2AS + 4] * s1, ah[mt][3], al[mt][3]);
          } else {
            tc_split_i(A[rb], ah[mt][0], al[mt][0]);
            tc_split_i(A[rb + 8 * T2AS], ah[mt][1], al[mt][1]);
            tc_split_i(A[rb + 4], ah[mt][2], al[mt][2]);
            tc_split_i(A[rb + 8 * T2AS + 4], ah[mt][3], al[mt][3]);
          }
        }
        unsigned bh[NT][2], bl[NT][2];
        float tmp[MT][NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int n = wn * 32 + nt * 8 + g;
          float b0, b1;
          if (!tr) {
            b0 = B[(kb + t) * T2BS + n];
            b1 = B[(kb + t + 4) * T2BS + n];
          } else {
            b0 = B[n * T2AS + kb + t];
            b1 = B[n * T2AS + kb + t + 4];
          }
          tc_split_i(b0, bh[nt][0], bl[nt][0]);
          tc_split_i(b1, bh[nt][1], bl[nt][1]);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) tmp[mt][nt][q] = 0.f;
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) tc_mma_free(tmp[mt][nt], al[mt], bh[nt][0], bh[nt][1]);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) tc_mma_free(tmp[mt][nt], ah[mt], bl[nt][0], bl[nt][1]);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) tc_mma_free(tmp[mt][nt], ah[mt], bh[nt][0], bh[nt][1]);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] += tmp[mt][nt][q];
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int col = c0 + wn * 32 + nt * 8 + 2 * t;
        if (col >= S.cols) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = r0 + wm * 32 + mt * 16 + g + 8 * h;
          if (row >= S.rows) continue;
          float v0 = acc[mt][nt][2 * h], v1 = acc[mt][nt][2 * h + 1];
          if (S.bias) {
            v0 += S.bias[col];
            v1 += S.bias[col + 1];
          }
          if constexpr (SC == 1) {  // a folded node_div: its arithmetic
            const float inv = float(1) / (a.sa * S.rs[row / S.rd] + a.sb);
            v0 = v0 * inv;
            v1 = v1 * inv;
          }
          float2* yp = reinterpret_cast<float2*>(S.y + int64_t(row) * (S.pad ? S.pad : S.cols) + col);  // pad: row stride (tc_gemm)
          if (a.acc) {
            const float2 o = *yp;
            v0 += o.x;
            v1 += o.y;
          }
          *yp = make_float2(v0, v1);
        }
      }
  }
#endif
}

// Short graphs have relatively few output tiles. Keep the ordinary
// 64 x 32 tile and FP32 FMA order, staging 16 input channels at a time.
// Consecutive lanes in a warp fetch four adjacent output columns each.
// Each lane accumulates four rows spaced 16 apart so the shared reads
// from a group of rows map to distinct banks.
template <bool SC, int IN = 128, int C = 128>
__global__ void __launch_bounds__(lsm::NT) k_lin_short_staged(const __grid_constant__ lsm::Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  if constexpr (sizeof(fp) == 4) {
    using namespace lsm;
    constexpr int N = TN, M = 64, T = NT, K = 16, R = 4;
    static_assert(T == 128 && N == 32 && C % N == 0 && IN % K == 0 && IN >= 3 * K);
    const int b = int(blockIdx.x);
    int si = 0;
    while (si + 1 < a.nseg && a.s[si + 1].cta0 <= b) ++si;
    const Seg S = a.s[si];
    const int local = b - S.cta0;
    const int r0 = local / (C / N) * M, c0 = local % (C / N) * N;
    const int tid = int(threadIdx.x), row = tid / 8, col = tid % 8 * 4;
    auto rr = [&](int i) { return row + i * (M / R); };
    float acc[R][4] = {};
    auto product = [&](int i, float x, float4 y) {
      acc[i][0] = fma(x, y.x, acc[i][0]);
      acc[i][1] = fma(x, y.y, acc[i][1]);
      acc[i][2] = fma(x, y.z, acc[i][2]);
      acc[i][3] = fma(x, y.w, acc[i][3]);
    };

    {
      constexpr int A = K + 4, AV = M * K / (T * 4), BV = K * N / (T * 4);
      static_assert(AV == 2 && BV == 1);
      static_assert(4 * (M * A + K * N) * sizeof(float) <= 48 * 1024);
      __shared__ __align__(16) float xs[4][M][A];
      __shared__ __align__(16) float ws[4][K][N];
      auto issue = [&](int chunk) {
        const Term L = a.t[S.t0 + chunk / (IN / K)];
        const int k0 = chunk % (IN / K) * K, stage = chunk & 3;
#pragma unroll
        for (int j = 0; j < AV; ++j) {
          const int idx = tid + T * j, r = idx / (K / 4), k = idx % (K / 4) * 4;
          const bool live = r0 + r < S.rows;
          const auto* src = live ? L.x + int64_t(r0 + r) * IN + k0 + k : L.x;
          tc_cp16(&xs[stage][r][k], src, live);
        }
#pragma unroll
        for (int j = 0; j < BV; ++j) {
          const int idx = tid + T * j, k = idx / (N / 4), c = idx % (N / 4) * 4;
          tc_cp16(&ws[stage][k][c], L.w + (k0 + k) * C + c0 + c, true);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      };
      // Each term spans at least three chunks. At loop entry, three
      // chunks are in flight until the tail. The wait releases the
      // oldest. The barrier also retires readers of the preceding slot
      // before issue() wraps to it. Drain every copy in the last two.
      const int chunks = S.nt * (IN / K);
      issue(0);
      issue(1);
      issue(2);
#pragma unroll 4
      for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 2 < chunks) asm volatile("cp.async.wait_group 2;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (chunk + 3 < chunks) issue(chunk + 3);
        const int stage = chunk & 3;
#pragma unroll
        for (int k = 0; k < K; k += 4) {
          float4 xv[R];
#pragma unroll
          for (int i = 0; i < R; ++i)
            xv[i] = *reinterpret_cast<const float4*>(&xs[stage][rr(i)][k]);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 y = *reinterpret_cast<const float4*>(&ws[stage][k + q][col]);
#pragma unroll
            for (int i = 0; i < R; ++i) {
              const float4 x = xv[i];
              product(i, q == 0 ? x.x : q == 1 ? x.y : q == 2 ? x.z : x.w, y);
            }
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const int r = r0 + rr(i), c = c0 + col;
      if (r >= S.rows) continue;
      float inv = 1.f;
      if constexpr (SC) inv = 1.f / (a.sa * S.rs[r / S.rd] + a.sb);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (S.bias) acc[i][j] += S.bias[c + j];
        if constexpr (SC) acc[i][j] *= inv;
      }
      float4* dst = reinterpret_cast<float4*>(S.y + int64_t(r) * C + c);
      if (a.acc) {
        const float4 v = *dst;
        acc[i][0] = v.x + acc[i][0]; acc[i][1] = v.y + acc[i][1];
        acc[i][2] = v.z + acc[i][2]; acc[i][3] = v.w + acc[i][3];
      }
      *dst = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
  }
#endif
}

// ---------------------------------------------------------------- large-graph linears without TF32 (TM_LIN_BIG, #763)
// The segments and terms of k_lin_small (one launch per linear and pass, the paths into an output summed in registers,
// written once) in large tiles for graphs above the small-row limit, where these linears ran one cuBLAS GEMM per path
// and element range, the paths after the first accumulated through C (beta 1): fp64 always, fp32 with TM_LIN_TC=0.
// Each output is one sum in a fixed order (terms in order, k ascending) that depends on nothing but its row and
// column, so tiles, graph replays and runs agree bit for bit.
// fp64, k_lin_dmma: the DMMA m8n8k4 tensor-core instruction (IEEE fp64 FMAs, as cuBLAS's sm80 dgemm kernels): a CTA
// owns 64 x BN outputs, warps of 32 x 32 (16 m8n8k4 accumulator tiles), K chunks of 16 through a DS-stage cp.async
// pipeline. fp32, k_lin_simt: plain FMAs (cuBLAS sgemm's arithmetic, no tensor cores): a CTA owns 128 x BN outputs,
// a thread 8 x 8 (rows 4 ty + i and 64 + 4 ty + i, columns 4 tx + j and BN/2 + 4 tx + j), K chunks of 8 staged
// through registers into double-buffered shared memory (A transposed, so the 8 row values are two 16-byte reads).
// SC as k_lin_tc2's: 1, the outputs times 1 / (a rho + b) (forward); 2, the A rows times it as they are read (backward).
namespace lsm {
constexpr int DM = 64, DK = 16, DAS = DK + 4;  // fp64 tile rows, K chunk, A row stride (doubles)
template <int BN> constexpr int d_bs() { return BN + 4; }   // forward B row stride
// A full tile has B in forward orientation. At BN=64, omitting the unused transposed
// layout reduces three stages from 61440 to 56832 bytes, allowing four CTAs on SM100.
template <int BN, bool Full = false> constexpr int d_stage() {
  constexpr int b = DK * d_bs<BN>();
  return DM * DAS + (Full || b > BN * DAS ? b : BN * DAS);
}
// SM100 fixed K=64, 128 or 192 processes four, eight or twelve chunks per
// term. Four stages let the compiler unroll with constant shared offsets.
constexpr int d_stages(bool fixed) { return fixed ? 4 : 3; }
template <int BN, bool Full = false> constexpr int d_smem(bool fixed = false) {
  return d_stages(fixed) * d_stage<BN, Full>() * 8;
}
constexpr int SM_ = 128, SK = 8;  // fp32 SIMT tile rows, K chunk
}
// SM100: the complete 64-column tiles can skip the cp.async padding predicates
// and store bounds. Check each species segment independently of graph size.
static bool dmma_full(const lsm::Args& a) {
  if (a.trans && !a.wt) return false;
  for (int i = 0; i < a.nseg; ++i) {
    const auto& s = a.s[i];
    if (s.rows % lsm::DM || s.cols % 64) return false;
    for (int j = 0; j < s.nt; ++j)
      if (a.t[s.t0 + j].K % lsm::DK) return false;
  }
  return true;
}
template <int BN, int SC, bool Full = false, int K = 0, int N = 0, bool Multi = false,
          bool ShareScale = false>
__global__ void __launch_bounds__(BN * 2) k_lin_dmma(const __grid_constant__ lsm::Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  if constexpr (sizeof(fp) == 8) {
    using namespace lsm;
    constexpr bool Fixed = K != 0;
    static_assert((!K && !N && !Multi) || (K && N && K % DK == 0 && N % BN == 0));
    constexpr int NTH = BN * 2, WN = BN / 32;  // warps: 2 x WN, 32 x 32 each
    constexpr int BS = d_bs<BN>(), STG = d_stage<BN, Full || Fixed>(), DS = d_stages(Fixed);
    extern __shared__ __align__(16) double smd[];
    const int b = int(blockIdx.x);
    int si = 0;
    while (si + 1 < a.nseg && a.s[si + 1].cta0 <= b) ++si;
    Seg S = a.s[si];
    if constexpr (Fixed) S.cols = N;
    const int tiles_n = (S.cols + BN - 1) / BN;
    const int r0 = (b - S.cta0) / tiles_n * DM, c0 = (b - S.cta0) % tiles_n * BN;
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN, g = lane >> 2, t = lane & 3;
    const bool tr = !Full && !Fixed && a.trans != 0 && !a.wt;
    const int tend = S.t0 + S.nt;
    int nst = Fixed ? (K / DK) * (Multi ? S.nt : 1) : 0;
    if constexpr (!Fixed)
      for (int ti = S.t0; ti < tend; ++ti) nst += (a.t[ti].K + DK - 1) / DK;
    double acc[4][4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = 0.0;
    double rsc[4];  // (SC == 2) the scales of this thread's A rows
    if constexpr (SC == 2) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int row = r0 + wm * 32 + mi * 8 + g;
        rsc[mi] = Full || row < S.rows ? double(1) / (a.sa * S.rs[row / S.rd] + a.sb) : 0.0;
      }
    }
    int lt = S.t0, lk = 0;
    auto issue = [&](int buf, int chunk) {
      // Multi-term sums traverse the same chunks in order. Deriving both
      // indices from the chunk removes a loop-carried term boundary test.
      if constexpr (Multi) {
        lt = S.t0 + chunk / (K / DK);
        lk = (chunk % (K / DK)) * DK;
      }
      Term T = a.t[lt];
      if constexpr (Fixed) T.K = K;
      double* Ad = smd + buf * STG;
      double* Bd = Ad + DM * DAS;
#pragma unroll
      for (int j = 0; j < DM * DK / 2 / NTH; ++j) {  // A: 64 rows x 8 vectors of 2
        const int idx = tid + NTH * j, row = idx >> 3, kv = (idx & 7) * 2, k = lk + kv;
        const bool ok = Full || (r0 + row < S.rows && k < T.K);
        tc_cp16(&Ad[row * DAS + kv], ok ? T.x + int64_t(r0 + row) * T.K + k : T.x, ok);
      }
      if (!tr) {
#pragma unroll
        for (int j = 0; j < DK * BN / 2 / NTH; ++j) {  // B [k][n]: 16 k x BN/2 vectors
          const int idx = tid + NTH * j, kk = idx / (BN / 2), cv = idx % (BN / 2) * 2, k = lk + kk, c = c0 + cv;
          const bool ok = Full || Fixed || (k < T.K && c < S.cols);
          tc_cp16(&Bd[kk * BS + cv], ok ? T.w + int64_t(k) * S.cols + c : T.w, ok);
        }
      } else {
#pragma unroll
        for (int j = 0; j < BN * DK / 2 / NTH; ++j) {  // B^T [n][k]: BN n x 8 vectors (W is [cols, K])
          const int idx = tid + NTH * j, n = idx >> 3, kv = (idx & 7) * 2, k = lk + kv, c = c0 + n;
          const bool ok = Full || Fixed || (k < T.K && c < S.cols);
          tc_cp16(&Bd[n * DAS + kv], ok ? T.w + int64_t(c) * T.K + k : T.w, ok);
        }
      }
      if constexpr (!Multi) lk += DK;
      if (!Fixed && lk >= T.K) { ++lt; lk = 0; }
    };
#pragma unroll
    for (int s = 0; s < DS - 1; ++s) {
      if (s < nst) issue(s, s);
      asm volatile("cp.async.commit_group;");
    }
#pragma unroll (Fixed ? K / DK : 1)
    for (int s = 0; s < nst; ++s) {
      asm volatile("cp.async.wait_group %0;" ::"n"(DS - 2));
      __syncthreads();  // stage s landed; every warp is done with the stage the next load overwrites
      if (s + DS - 1 < nst) issue((s + DS - 1) % DS, s + DS - 1);
      asm volatile("cp.async.commit_group;");
      const double* A = smd + (s % DS) * STG;
      const double* B = A + DM * DAS;
#pragma unroll
      for (int kb = 0; kb < DK; kb += 4) {
        double af[4], bf[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          af[mi] = A[(wm * 32 + mi * 8 + g) * DAS + kb + t];
          if constexpr (SC == 2) af[mi] *= rsc[mi];
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          const int n = wn * 32 + nj * 8 + g;
          bf[nj] = tr ? B[n * DAS + kb + t] : B[(kb + t) * BS + n];
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) lsm_dmma(acc[mi][nj][0], acc[mi][nj][1], af[mi], bf[nj]);
      }
    }
    asm volatile("cp.async.wait_group 0;");
    // Each warp writes 32 rows. Four lanes share each output row and
    // visit four groups of eight rows. On complete SM100 tiles compute
    // one reciprocal per lane, then broadcast it to each group of four.
    // A partial tile could skip lanes before the shuffle.
    static_assert(!ShareScale || (SC == 1 && Full && N == 128 && (K == 64 || (K == 128 && Multi))));
    double reciprocal = 1.0;
    if constexpr (ShareScale) reciprocal = double(1) / (a.sa * S.rs[(r0 + wm * 32 + lane) / S.rd] + a.sb);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int row = r0 + wm * 32 + mi * 8 + g;
      if (!Full && row >= S.rows) continue;
      double inv = 1.0;
      if constexpr (ShareScale) inv = __shfl_sync(0xffffffffu, reciprocal, mi * 8 + g);
      else if constexpr (SC == 1) inv = double(1) / (a.sa * S.rs[row / S.rd] + a.sb);  // a folded node_div: its arithmetic
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        const int col = c0 + wn * 32 + nj * 8 + 2 * t;
        if (!Full && !Fixed && col >= S.cols) continue;
        double v0 = acc[mi][nj][0], v1 = acc[mi][nj][1];
        if (S.bias) {
          v0 += S.bias[col];
          v1 += S.bias[col + 1];
        }
        if constexpr (SC == 1) {
          v0 = v0 * inv;
          v1 = v1 * inv;
        }
        double2* yp = reinterpret_cast<double2*>(S.y + int64_t(row) * S.cols + col);
        if (a.acc) {
          const double2 o = *yp;
          v0 += o.x;
          v1 += o.y;
        }
        *yp = make_double2(v0, v1);
      }
    }
  }
#endif
}
// Only the common SM100 widths justify unrolling a whole term. Non-multiple
// row counts still need predicated A loads and output stores. The K and N
// axes always contain whole tiles and use the forward [K,N] weight layout.
template <bool Full>
static auto dmma_special(int k, int n, int sc, bool single) -> decltype(&k_lin_dmma<64, 0>) {
  if (k == 128 && n == 128 && single) {
    if (sc == 0) return k_lin_dmma<64, 0, Full, 128, 128>;
    if constexpr (Full) return sc == 2 ? k_lin_dmma<64, 2, true, 128, 128> : k_lin_dmma<64, 1, true, 128, 128>;
  }
  if (sc == 2) return nullptr;
  if (!single) {
    if (k == 128 && n == 128)
      return sc ? k_lin_dmma<64, 1, Full, 128, 128, true> : k_lin_dmma<64, 0, Full, 128, 128, true>;
    return nullptr;
  }
  if (k == 192 && n == 128) return sc ? k_lin_dmma<64, 1, Full, 192, 128> : k_lin_dmma<64, 0, Full, 192, 128>;
  if (k == 128 && n == 192 && !sc) return k_lin_dmma<64, 0, Full, 128, 192>;
  if (k == 64 && n == 128) return sc ? k_lin_dmma<64, 1, Full, 64, 128> : k_lin_dmma<64, 0, Full, 64, 128>;
  if (k == 128 && n == 64 && !sc) return k_lin_dmma<64, 0, Full, 128, 64>;
  return nullptr;
}

// Select one kernel for the entire launch. Every segment and every term
// must match the same leading dimensions, including the final species.
static auto dmma_kernel(const lsm::Args& a, int sc, bool sm100, int64_t nodes, int& smem) {
  const bool full = sm100 && dmma_full(a);
  auto general = full ? (sc == 2 ? k_lin_dmma<64, 2, true> : sc ? k_lin_dmma<64, 1, true> : k_lin_dmma<64, 0, true>)
                      : (sc == 2 ? k_lin_dmma<64, 2> : sc ? k_lin_dmma<64, 1> : k_lin_dmma<64, 0>);
  smem = full ? lsm::d_smem<64, true>() : lsm::d_smem<64>();
  if (!sm100 || (a.trans && !a.wt)) return general;
  const int k = a.t[0].K, n = a.s[0].cols;
  bool single = true;
  for (int i = 0; i < a.nseg; ++i) {
    const auto& seg = a.s[i];
    if (seg.cols != n || seg.nt < 1) return general;
    single &= seg.nt == 1;
    for (int j = 0; j < seg.nt; ++j)
      if (a.t[seg.t0 + j].K != k) return general;
  }
  auto specialized = full ? dmma_special<true>(k, n, sc, single) : dmma_special<false>(k, n, sc, single);
  if (!specialized) return general;
  smem = lsm::d_smem<64, true>(true);
  // Sharing the reciprocal costs extra shuffles on short calls. Keep
  // the existing small-graph and partial-species kernels.
  if (full && sc == 1 && nodes >= 4096 && n == 128) {
    if (single && k == 64) return k_lin_dmma<64, 1, true, 64, 128, false, true>;
    if (!single && k == 128) return k_lin_dmma<64, 1, true, 128, 128, true, true>;
  }
  return specialized;
}
// K and N both nonzero specialise the channel dimensions with [K,N] weights.
// Single-term basis products and the masked multi-term path admit a partial row tile.
// Partial masks rows without changing how many terms contribute to a segment.
// Packed FMAs update two adjacent output columns independently, preserving each
// accumulator's original order through K and across the terms in its segment.
template <int BN, int SC, int K = 0, int N = 0, bool Basis = false, bool Trim = false, bool Partial = false>
__global__ void __launch_bounds__(BN * 2) k_lin_simt(const __grid_constant__ lsm::Args a) {
  if constexpr (sizeof(fp) == 4) {
    using namespace lsm;
    constexpr int NTH = BN * 2, TX = BN / 8;           // 128 / 8 = 16 thread rows, BN / 8 thread columns
    constexpr int AL = SM_ * SK / 4 / NTH, BL = SK * BN / 4 / NTH;  // float4 loads per thread and chunk
    constexpr int AP = SM_ + 4;                         // As row stride (k major)
    __shared__ __align__(16) float As[2][SK][AP];
    __shared__ __align__(16) float Bs[2][SK][BN + 4];  // (+4: the transposed stores of two k halves miss each other's banks)
    const int b = int(blockIdx.x);
    int si = 0;
    while (si + 1 < a.nseg && a.s[si + 1].cta0 <= b) ++si;
    static_assert((!K && !N) || (K && N && K % (2 * SK) == 0 && N % BN == 0));
    Seg S = a.s[si];
    if constexpr (N) S.cols = N;
    const int tiles_n = (S.cols + BN - 1) / BN;
    const int r0 = (b - S.cta0) / tiles_n * SM_, c0 = (b - S.cta0) % tiles_n * BN;
    const int tid = int(threadIdx.x), tx = tid % TX, ty = tid / TX;
    const bool tr = !K && a.trans != 0 && !a.wt;
    const int tend = S.t0 + S.nt;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    float4 ra[AL], rb[BL];
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    int lt = S.t0, lk = 0;
    auto load = [&]() {
      Term T = a.t[lt];
      if constexpr (K) T.K = K;
#pragma unroll
      for (int j = 0; j < AL; ++j) {  // A: 128 rows x 2 vectors
        const int idx = tid + NTH * j, row = idx >> 1, k = lk + (idx & 1) * 4;
        ra[j] = (K ? (!(Basis || Partial) || r0 + row < S.rows) : (r0 + row < S.rows && k < T.K))
                    ? *reinterpret_cast<const float4*>(T.x + int64_t(r0 + row) * T.K + k) : z4;
      }
      if (!tr) {
#pragma unroll
        for (int j = 0; j < BL; ++j) {  // B [k][n]: 8 k x BN/4 vectors
          const int idx = tid + NTH * j, kk = idx / (BN / 4), c = c0 + idx % (BN / 4) * 4, k = lk + kk;
          rb[j] = (K || (k < T.K && c < S.cols)) ? *reinterpret_cast<const float4*>(T.w + int64_t(k) * S.cols + c) : z4;
        }
      } else {
#pragma unroll
        for (int j = 0; j < BL; ++j) {  // B^T [n][k]: BN n x 2 vectors (W is [cols, K])
          const int idx = tid + NTH * j, n = idx >> 1, k = lk + (idx & 1) * 4, c = c0 + n;
          rb[j] = k < T.K && c < S.cols ? *reinterpret_cast<const float4*>(T.w + int64_t(c) * T.K + k) : z4;
        }
      }
      lk += SK;
      if (!Basis && lk >= T.K) { ++lt; lk = 0; }
    };
    auto store = [&](int buf) {
#pragma unroll
      for (int j = 0; j < AL; ++j) {
        const int idx = tid + NTH * j, row = idx >> 1, k = (idx & 1) * 4;
        As[buf][k][row] = ra[j].x;
        As[buf][k + 1][row] = ra[j].y;
        As[buf][k + 2][row] = ra[j].z;
        As[buf][k + 3][row] = ra[j].w;
      }
      if (!tr) {
#pragma unroll
        for (int j = 0; j < BL; ++j) {
          const int idx = tid + NTH * j;
          *reinterpret_cast<float4*>(&Bs[buf][idx / (BN / 4)][idx % (BN / 4) * 4]) = rb[j];
        }
      } else {
#pragma unroll
        for (int j = 0; j < BL; ++j) {
          const int idx = tid + NTH * j, n = idx >> 1, k = (idx & 1) * 4;
          Bs[buf][k][n] = rb[j].x;
          Bs[buf][k + 1][n] = rb[j].y;
          Bs[buf][k + 2][n] = rb[j].z;
          Bs[buf][k + 3][n] = rb[j].w;
        }
      }
    };
    float rsc[8];  // (SC == 2) the scales of this thread's rows
    if constexpr (SC == 2) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = r0 + (i < 4 ? 4 * ty + i : SM_ / 2 + 4 * ty + i - 4);
        rsc[i] = row < S.rows ? float(1) / (a.sa * S.rs[row / S.rd] + a.sb) : 0.f;
      }
    }
    int nst = 0;
    // Preflight checks all four segments. Preserve full row strides and the
    // scalar product. Angular forward writes zeros for the second N tile,
    // and its backward needs only the first 40 terms of each K sum.
    if constexpr (Trim) nst = si == 0 ? K / SK : K == 128 ? 40 / SK : (c0 == 0 ? K / SK : 0);
    else if constexpr (K) nst = (K / SK) * (Basis ? 1 : S.nt);
    else {
      for (int ti = S.t0; ti < tend; ++ti) nst += (a.t[ti].K + SK - 1) / SK;
    }
    if (nst) load();
    constexpr int U = Basis ? 4 : K ? 2 : 1;
#pragma unroll U
    for (int s = 0; s < nst; ++s) {
      const int buf = s & 1;
      store(buf);
      __syncthreads();  // (two buffers: the stores of chunk s + 1 go to the other one, read by nobody now)
      if (s + 1 < nst) load();  // in flight during the multiply-adds below
#pragma unroll
      for (int k = 0; k < SK; ++k) {
        const float4 a0 = *reinterpret_cast<const float4*>(&As[buf][k][4 * ty]);
        const float4 a1 = *reinterpret_cast<const float4*>(&As[buf][k][SM_ / 2 + 4 * ty]);
        const float4 b0 = *reinterpret_cast<const float4*>(&Bs[buf][k][4 * tx]);
        const float4 b1 = *reinterpret_cast<const float4*>(&Bs[buf][k][BN / 2 + 4 * tx]);
        float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        if constexpr (SC == 2)
#pragma unroll
          for (int i = 0; i < 8; ++i) av[i] *= rsc[i];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && __CUDACC_VER_MAJOR__ >= 13
          if constexpr (K) {
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
              asm("{ .reg .b64 p, q, r; mov.b64 p, {%2,%2}; mov.b64 q, {%3,%4}; mov.b64 r, {%0,%1}; "
                  "fma.rn.f32x2 r, p, q, r; mov.b64 {%0,%1}, r; }"
                  : "+f"(acc[i][j]), "+f"(acc[i][j + 1]) : "f"(av[i]), "f"(bv[j]), "f"(bv[j + 1]));
            }
          } else
#endif
          {
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = r0 + (i < 4 ? 4 * ty + i : SM_ / 2 + 4 * ty + i - 4);
      if ((!K || Basis || Partial) && row >= S.rows) continue;
      float inv = 1.f;
      if constexpr (SC == 1) inv = float(1) / (a.sa * S.rs[row / S.rd] + a.sb);  // a folded node_div: its arithmetic
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = c0 + h * (BN / 2) + 4 * tx;
        if (!K && col >= S.cols) continue;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[j] = acc[i][4 * h + j];
          if (S.bias) v[j] += S.bias[col + j];
          if constexpr (SC == 1) v[j] = v[j] * inv;
        }
        float4* yp = reinterpret_cast<float4*>(S.y + int64_t(row) * S.cols + col);
        if (a.acc) {
          const float4 o = *yp;
          v[0] += o.x;
          v[1] += o.y;
          v[2] += o.z;
          v[3] += o.w;
        }
        *yp = make_float4(v[0], v[1], v[2], v[3]);
      }
    }
  }
}

template <int K = 0, int N = 0>
static auto simt_scale(int sc) {
  return sc == 2 ? k_lin_simt<64, 2, K, N> : sc ? k_lin_simt<64, 1, K, N> : k_lin_simt<64, 0, K, N>;
}

// One kernel covers a whole launch. Every participating species range and
// every path into its output must agree on the channel dimensions.
static auto simt_kernel(const lsm::Args& a, int sc, const CudaEngineImpl& E, bool basis = false) {
  static const bool tune = !std::getenv("TM_LIN_BIG_BN");
  // Use the existing fixed channels and row masks for large single-system
  // SM80 launches too. Keep the crossover with cuBLAS and explicit tuning.
  static const bool large = env_on("TM_SM80_LARGE_LINEAR");
  const bool bulk = large && E.single_schedules() && E.g.N >= 4096 && E.g.N <= 65536;
  const bool ampere = E.sm80 && ((E.g.N >= 1024 && E.g.N <= 2048) || bulk) && !E.active_tile_rows &&
                      !E.halo.on && !E.alch && !E.repeated_weights && !E.checkpoint &&
                      !E.tf32 && auto_mx_basis();
  if (E.mixed || (!E.sm100 && !ampere) || !tune || (a.trans && !a.wt)) return simt_scale(sc);
  const int k = a.t[0].K, n = a.s[0].cols;
  bool full = true, single = true;
  for (int i = 0; i < a.nseg; ++i) {
    const auto& seg = a.s[i];
    full &= seg.rows % lsm::SM_ == 0;
    single &= seg.nt == 1;
    if (seg.cols != n || !seg.nt) return simt_scale(sc);
    for (int j = 0; j < seg.nt; ++j)
      if (a.t[seg.t0 + j].K != k) return simt_scale(sc);
  }
  if (basis && !full && !sc && single) {
    if (k == 64 && n == 128) return k_lin_simt<64, 0, 64, 128, true>;
    if (k == 128 && n == 64) return k_lin_simt<64, 0, 128, 64, true>;
    if (k == 192 && n == 128) return k_lin_simt<64, 0, 192, 128, true>;
    if (k == 128 && n == 192) return k_lin_simt<64, 0, 128, 192, true>;
    if (k == 128 && n == 128) return k_lin_simt<64, 0, 128, 128, true>;
  }
  // Row alignment is independent of channel alignment. A short segment needs
  // masked loads and stores only. Keep every term and its original K traversal.
  if (!full && !sc && k == 128 && n == 128)
    return single ? k_lin_simt<64, 0, 128, 128, true>
                  : k_lin_simt<64, 0, 128, 128, false, false, true>;
  if (!full) return simt_scale(sc);
  if (k == 128 && n == 128) return simt_scale<128, 128>(sc);
  if (k == 128 && n == 64) return simt_scale<128, 64>(sc);
  if (k == 64 && n == 128) return simt_scale<64, 128>(sc);
  if (k == 128 && n == 192) return simt_scale<128, 192>(sc);
  if (k == 192 && n == 128) return simt_scale<192, 128>(sc);
  return simt_scale(sc);
}

// ---------------------------------------------------------------- mixed-precision linear (#746, precision="mixed")
// k_lin_mx: the segments and terms of k_lin_tc2 on the fp16 tensor cores (m16n8k16), each fp32 operand split into
// two fp16 halves, x = hi + lo, a product lo*hi + hi*lo + hi*hi (the lo*lo term, ~2^-22 relative, dropped): about
// 22 bits of each operand, as 3xTF32, at half its tensor-core work. The weights are split once, at preparation
// (CLinear::mx_prepare), scaled per block (path, element) by the power of two that puts its largest |w| in [2^14,
// 2^15) (Term::pad holds that exponent), and stored for each direction as [cols][K] (k contiguous: the MMA's B
// fragment), the low halves Args::hoff halves after the high ones. The A rows are split in registers, each row
// scaled per k16 step by the power of two that puts its largest |x| there in [2^14, 2^15) (the quad of lanes
// sharing the row finds it), so a row's precision follows its own size, not the system's largest value (one close
// contact cannot coarsen the rest). Each k16 step's three products go into a fresh fragment, which is unscaled into
// the fp32 sum with one rounded FMA: the tensor cores' truncating adds then see the sum of 16 products only, and the
// fragment is first rounded up in magnitude when its last bit is odd (TM_MX_FIX), which takes the truncation's bias
// (about -0.7 ulp per fragment, toward zero: it adds up over atoms in the energy and over edges in the stress). Tiles
// of 128 x BN outputs, 8 warps of 32 x BN/2 or 16 x BN, K chunks of 32 through a two-stage cp.async pipeline. Each output is
// one sum in a fixed order (terms in order, k ascending) that depends on nothing but its row and column.
// SC as k_lin_tc2's: 1, the outputs times 1 / (a rho + b) (forward); 2, the A rows times it as they are read.
namespace lsm {
enum class MxReadout { None, Forward, Backward };
constexpr int MXM = 128, MXK = 32, MXAS = MXK + 8, MXBS = MXK + 8;  // rows per CTA, K chunk, smem row strides
template <int BN, int Rows = MXM> constexpr int mx_stage() {
  return Rows * MXAS * 4 + 2 * BN * MXBS * 2;  // bytes per stage
}
template <int BN, int Rows = MXM> constexpr int mx_smem() { return 2 * mx_stage<BN, Rows>(); }
constexpr int MXREF = 2 * MXM * 8;  // and bytes for Seg::ref after the stages
}  // namespace lsm
// TM_MX_FIX=0: no rounding correction of the fragments (k_lin_mx); 1 (default) +1 ulp where the last bit is odd
// (+1/2 on average), 2 +1 ulp and +1 more where odd (+3/2), 3 +1, 4 +2, 5 +5/2 (fragments of more products,
// TM_MX_K32; unset: by KS, 4 there: the energy and stress errors against fp64 closest to the k16 steps')
inline int mx_fix() {
  static const int v = int(env_int("TM_MX_FIX", -1));
  return v < 0 ? -1 : v > 5 ? 1 : v;
}
inline bool mx_k32() {  // TM_MX_K32 (default 1): k_lin_mx's row scales and fragments per 32-wide K chunk (KS = 2); 0: per k16
  static const bool on = env_int("TM_MX_K32", 1) != 0;
  return on;
}
__device__ __forceinline__ void mx_split(float x0, float x1, unsigned& hi, unsigned& lo) {  // (x0 the low half)
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(x1), "f"(x0));
  float h0, h1;
  asm("{\n .reg .f16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;\n}" : "=f"(h0), "=f"(h1) : "r"(hi));
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(x1 - h1), "f"(x0 - h0));
}
__device__ __forceinline__ float2 mx_floats(unsigned h) {  // the two fp16 values of a word
  float2 f;
  asm("{\n .reg .f16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;\n}" : "=f"(f.x), "=f"(f.y) : "r"(h));
  return f;
}
__device__ __forceinline__ void mx_mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float mx_pow2(int e) { return __uint_as_float(unsigned(e + 127) << 23); }  // e in [-126, 127]
// the scale exponent of a row part whose largest |value| is m: m 2^s in [2^14, 2^15); clamped so that the scale and
// the unscale (with the weights' exponent, in [-20, 25]) stay normal floats (m = 0: any)
__device__ __forceinline__ int mx_shift(float m) {
  const int e = int((__float_as_uint(m) >> 23) & 0xffu);  // biased: m in [2^(e - 127), 2^(e - 126))
  return 141 - min(max(e, 40), 230);
}
// Full K32 chunks with the default rounding correction have neither a
// partial second MMA nor a variable low-bit mask. Keep the row scales.
// Fixed K,N require complete channel tiles and masked accesses on partial
// row tiles. Multi advances both the load and compute indices at each
// term boundary so that each term reads its own weights and scale.
// Separate: the leading products (hi*hi) and the cross terms of a chunk have a fragment each, added with one rounded
// add at its end. 1, mixed precision: the leading one is corrected by +1 ulp. 2, plain fp32 (split_linears): by +3/4 ulp on
// average (+1 unless the last two bits are 0), which is what its two truncating MMAs lose, so the sums have no bias.
// Seg::ref (with 2), the rows of scalars. The atoms of an element have nearly the same scalar features, in a crystal above
// all, so a truncated product makes nearly the same error for each, which adds up in the energy and the pressure. Here
// the first row of a tile is multiplied once, in fp64 and with the weights' rests (what their two halves leave), and the
// other rows as their differences from it, which are small and no longer alike.
template <int BN, int SC, int KS = 1, bool Full = false, int K = 0, int N = 0, bool Multi = false,
          bool WideWarp = false, bool BasisTrim = false, int Separate = 0, bool Angular = false,
          int Rows = lsm::MXM, lsm::MxReadout Pair = lsm::MxReadout::None>
__global__ void __launch_bounds__(2 * Rows, 2) k_lin_mx(const __grid_constant__ lsm::Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  __trap();
#else
  if constexpr (sizeof(fp) == 4) {
    using namespace lsm;
    // B200: a full-width warp scales and splits each A fragment once per CTA. Pair the two
    // adjacent FP32 unscale FMAs below to offset the extra weight reads, preserving the sum order.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && __CUDACC_VER_MAJOR__ >= 13
    constexpr bool wide = Full;
#else
    constexpr bool wide = WideWarp || Separate == 2;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr bool rolled = WideWarp;
#else
    constexpr bool rolled = wide;
#endif
    constexpr int MT = wide ? 1 : 2, WN = wide ? BN : BN / 2, NT = WN / 8, ST = 2;
    static_assert(Rows == 128 || (Rows == 64 && Full && BN == 64));
    constexpr int Threads = 2 * Rows;
    constexpr int A_STAGE = Rows * MXAS, B_STAGE = BN * MXBS;  // floats, halves
    extern __shared__ __align__(16) unsigned char smx[];
    float* As = reinterpret_cast<float*>(smx);
    uint16_t* Bs = reinterpret_cast<uint16_t*>(smx + ST * A_STAGE * 4);  // per stage: hi [BN][MXBS], lo [BN][MXBS]
    const int b = int(blockIdx.x);
    static_assert(Pair == MxReadout::None ||
                  (Rows == 64 && Threads == lsm::NT && BN == 64 && WideWarp && !Multi && !SC &&
                   Full && K == 128 && N == 128));
    if constexpr (Pair == MxReadout::Forward) {
      // The FP32 readout follows the two mixed segments. Each readout
      // block covers eight rows, with four K groups and its own bias.
      if (b >= a.s[2].cta0) {
        lin_small_pass<4, 2, 2>(a, 0);
        return;
      }
    }
    int si = 0;
    while (si + 1 < a.nseg && a.s[si + 1].cta0 <= b) ++si;
    Seg S = a.s[si];
    if constexpr (K) S.cols = N;
    const int tiles_n = (S.cols + BN - 1) / BN;
    const int r0 = (b - S.cta0) / tiles_n * Rows, c0 = (b - S.cta0) % tiles_n * BN;
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = wide ? warp : warp >> 1, wn = wide ? 0 : warp & 1, g = lane >> 2, t = lane & 3;
    const int tend = S.t0 + S.nt;
    static_assert(!K || (Full && K % MXK == 0 && N % BN == 0));
    int nst = (K / MXK) * (Multi ? S.nt : 1);
    // The scalar segment keeps its full K. Angular backward needs two K32 chunks
    // for 40 live channels. Angular forward can skip the second N tile altogether.
    if constexpr (Angular) {
      static_assert(K && !Multi && BN == 64 && MXK == 32);
      if (si != 0) nst = K == 128 ? 2 : (c0 == 0 ? K / MXK : 0);
    }
    if constexpr (!K)
      for (int ti = S.t0; ti < tend; ++ti) nst += (a.t[ti].K + MXK - 1) / MXK;
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
    // the fragments' bias correction (Args::fix; -1: by KS): + (last bit & fodd) + fone ulp
    static_assert(Separate != 2 || (Full && KS == 2));
    const int fx = Separate ? 3 : Full ? 4 : a.fix < 0 ? (KS == 2 ? 4 : 1) : a.fix;
    const unsigned fodd = fx == 1 || fx == 2 || fx == 5 ? 1u : 0u, fone = fx >= 4 ? 2u : fx >= 2 ? 1u : 0u;
    float rsc[MT][2];  // (SC == 2) the scales of this thread's A rows
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = r0 + (wm * MT + mt) * 16 + g + 8 * h;
        rsc[mt][h] = SC == 2 && row < S.rows ? float(1) / (a.sa * S.rs[row / S.rd] + a.sb) : 1.f;
      }
    const float rs0 = Separate == 2 && SC == 2 ? float(1) / (a.sa * S.rs[r0 / S.rd] + a.sb) : 1.f;  // of row r0
    double* part = reinterpret_cast<double*>(Bs + ST * 2 * B_STAGE);  // (Seg::ref) per thread, of the first row's product
    int lt = S.t0, lk = 0;  // the next chunk to load
    int ct = S.t0, ck = 0;  // the chunk being multiplied (its term's weight exponent)
    auto issue = [&](int buf) {
      Term T = a.t[lt];
      if constexpr (K) T.K = K;
      float* Ad = As + buf * A_STAGE;
      uint16_t* Bh = Bs + buf * 2 * B_STAGE;
      const uint16_t* wh = reinterpret_cast<const uint16_t*>(T.w);
#pragma unroll
      for (int j = 0; j < Rows * 8 / Threads; ++j) {  // A: eight vectors of four per row
        const int idx = tid + Threads * j, row = idx >> 3, kv = (idx & 7) * 4, k = lk + kv;
        const bool ok = r0 + row < S.rows && (K || k < T.K);
        tc_cp16(&Ad[row * MXAS + kv], ok ? T.x + int64_t(r0 + row) * T.K + k : T.x, ok);
      }
#pragma unroll
      for (int j = 0; j < 2 * BN * 4 / Threads; ++j) {  // B hi, then lo: BN n x 4 vectors of 8 halves each
        const int idx = tid + Threads * j, half = idx / (BN * 4), q = idx % (BN * 4), n = q >> 2, kv = (q & 3) * 8;
        const int k = lk + kv, c = c0 + n;
        const bool ok = K || (k < T.K && c < S.cols);
        const uint16_t* src = wh + (half ? a.hoff : 0) + int64_t(c) * T.K + k;
        tc_cp16(&Bh[half * B_STAGE + n * MXBS + kv], ok ? src : wh, ok);
      }
      lk += MXK;
      if ((!K || Multi) && lk >= T.K) { ++lt; lk = 0; }
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
      if (s < nst) issue(s);
      asm volatile("cp.async.commit_group;");
    }
    // A full-width SM80 warp accumulates 128 columns here. Keep one K32
    // chunk live to bound register use, and so do the split products of plain fp32. Basis products still unroll two.
#pragma unroll (Separate == 2 || (BN == 128 && rolled) ? 1 : (BasisTrim ? 2 : (K ? K / MXK : 1)))
    for (int s = 0; s < nst; ++s) {
      asm volatile("cp.async.wait_group %0;" ::"n"(ST - 2));
      __syncthreads();  // stage s landed; every warp is done with the stage the next load overwrites
      if (s + ST - 1 < nst) issue((s + ST - 1) % ST);
      asm volatile("cp.async.commit_group;");
      const float* A = As + (s % ST) * A_STAGE;
      const uint16_t* Bh = Bs + (s % ST) * 2 * B_STAGE;
      const int wsh = a.dsh ? a.dsh[a.t[ct].pad] : a.t[ct].pad, kc = a.t[ct].K - ck;  // (k past the term's K: zeros in both tiles)
      if constexpr (Separate == 2) {
        if (S.ref) {  // the first row's product: each thread takes Q channels of one column
          constexpr int Q = MXK * BN / Threads;
          const int n = tid % BN, k0 = tid / BN * Q;
          const uint16_t* rest = reinterpret_cast<const uint16_t*>(a.t[ct].w) + 2 * a.hoff + int64_t(c0 + n) * a.t[ct].K + ck;
          const float un = mx_pow2(-wsh);
          double y = s ? part[tid] : 0.;
          float yr = 0.f;
#pragma unroll
          for (int k = k0; k < k0 + Q; k += 2) {
            const float2 x = *reinterpret_cast<const float2*>(A + k);
            const float2 h = mx_floats(*reinterpret_cast<const unsigned*>(Bh + n * MXBS + k));
            const float2 l = mx_floats(*reinterpret_cast<const unsigned*>(Bh + B_STAGE + n * MXBS + k));
            const float2 d = mx_floats(c0 + n < S.cols ? *reinterpret_cast<const unsigned*>(rest + k) : 0u);
            const float x0 = (SC == 2 ? x.x * rs0 : x.x) * un, x1 = (SC == 2 ? x.y * rs0 : x.y) * un;
            y = fma(double(x0), double(h.x + l.x), y);  // (h + l is exact)
            y = fma(double(x1), double(h.y + l.y), y);
            yr = fmaf(x1, d.y, fmaf(x0, d.x, yr));
          }
          part[tid] = y + double(yr);
        }
      }
      ck += MXK;
      if ((!K || Multi) && ck >= (K ? K : a.t[ct].K)) { ++ct; ck = 0; }
#pragma unroll
      for (int kb = 0; kb < MXK; kb += 16 * KS) {
        if (!Full && kb >= kc) break;
        // KS k16 steps share each row's scale and one fragment per output (KS = 2, TM_MX_K32: half the scale
        // searches, bias corrections and unscaling FMAs; a step past the term's K is skipped)
        const bool two = Full || (KS == 2 && kb + 16 < kc);
        unsigned ah[KS][MT][4], al[KS][MT][4];
        float u[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float2 v[KS][4];
          float m0, m1;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const float* ar = A + ((wm * MT + mt) * 16 + g) * MXAS + kb + 16 * ks + 2 * t;
            v[ks][0] = *reinterpret_cast<const float2*>(ar);
            v[ks][1] = *reinterpret_cast<const float2*>(ar + 8 * MXAS);
            v[ks][2] = *reinterpret_cast<const float2*>(ar + 8);
            v[ks][3] = *reinterpret_cast<const float2*>(ar + 8 * MXAS + 8);
            if constexpr (SC == 2) {  // the node_div's product first (its bits), then the exact power-of-two scale
              v[ks][0].x *= rsc[mt][0]; v[ks][0].y *= rsc[mt][0]; v[ks][2].x *= rsc[mt][0]; v[ks][2].y *= rsc[mt][0];
              v[ks][1].x *= rsc[mt][1]; v[ks][1].y *= rsc[mt][1]; v[ks][3].x *= rsc[mt][1]; v[ks][3].y *= rsc[mt][1];
            }
            if constexpr (Separate == 2) {
              if (S.ref) {
                const float* fr = A + kb + 16 * ks + 2 * t;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                  float2 r = *reinterpret_cast<const float2*>(fr + 8 * h);
                  if constexpr (SC == 2) r.x *= rs0, r.y *= rs0;
#pragma unroll
                  for (int q = 2 * h; q < 2 * h + 2; ++q) v[ks][q].x -= r.x, v[ks][q].y -= r.y;
                }
              }
            }
            const float a0 = fmaxf(fmaxf(fabsf(v[ks][0].x), fabsf(v[ks][0].y)), fmaxf(fabsf(v[ks][2].x), fabsf(v[ks][2].y)));
            const float a1 = fmaxf(fmaxf(fabsf(v[ks][1].x), fabsf(v[ks][1].y)), fmaxf(fabsf(v[ks][3].x), fabsf(v[ks][3].y)));
            m0 = ks ? fmaxf(m0, a0) : a0;
            m1 = ks ? fmaxf(m1, a1) : a1;
          }
          m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
          m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
          m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
          m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
          const int s0 = mx_shift(m0), s1 = mx_shift(m1);
          const float f0 = mx_pow2(s0), f1 = mx_pow2(s1);
          u[mt][0] = mx_pow2(-(s0 + wsh));
          u[mt][1] = mx_pow2(-(s1 + wsh));
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            mx_split(v[ks][0].x * f0, v[ks][0].y * f0, ah[ks][mt][0], al[ks][mt][0]);
            mx_split(v[ks][1].x * f1, v[ks][1].y * f1, ah[ks][mt][1], al[ks][mt][1]);
            mx_split(v[ks][2].x * f0, v[ks][2].y * f0, ah[ks][mt][2], al[ks][mt][2]);
            mx_split(v[ks][3].x * f1, v[ks][3].y * f1, ah[ks][mt][3], al[ks][mt][3]);
          }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int n = wn * WN + nt * 8 + g;
          // Split-fp16 fp32 opt-in: keep both cross terms away from the
          // larger high product until a rounded fp32 add at the end of K32.
          float tmp[MT][4], high[MT][4] = {};
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) tmp[mt][q] = 0.f;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            if (ks && !two) break;
            const uint16_t* bp = Bh + n * MXBS + kb + 16 * ks + 2 * t;
            const unsigned bh0 = *reinterpret_cast<const unsigned*>(bp);
            const unsigned bh1 = *reinterpret_cast<const unsigned*>(bp + 8);
            const unsigned bl0 = *reinterpret_cast<const unsigned*>(bp + B_STAGE);
            const unsigned bl1 = *reinterpret_cast<const unsigned*>(bp + B_STAGE + 8);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) mx_mma(tmp[mt], al[ks][mt], bh0, bh1);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) mx_mma(tmp[mt], ah[ks][mt], bl0, bl1);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if constexpr (Separate) mx_mma(high[mt], ah[ks][mt], bh0, bh1);
              else mx_mma(tmp[mt], ah[ks][mt], bh0, bh1);
            }
          }
          if (fx) {  // the MMAs truncate (toward zero): +1/2 ulp on average takes that bias out of the sums
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const unsigned b = __float_as_uint(Separate ? high[mt][q] : tmp[mt][q]);
                const unsigned add = Separate == 2 ? unsigned((b & 3u) != 0) : (b & fodd) + fone;
                const float corrected = __uint_as_float(b + add);
                tmp[mt][q] = Separate ? corrected + tmp[mt][q] : corrected;
              }
          }
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && __CUDACC_VER_MAJOR__ >= 13
            if constexpr (wide) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int q = 2 * h;
                asm("{ .reg .b64 x, f, c;\n"
                    "mov.b64 x, {%2,%3}; mov.b64 f, {%4,%4}; mov.b64 c, {%0,%1};\n"
                    "fma.rn.f32x2 c, x, f, c; mov.b64 {%0,%1}, c; }"
                    : "+f"(acc[mt][nt][q]), "+f"(acc[mt][nt][q + 1])
                    : "f"(tmp[mt][q]), "f"(tmp[mt][q + 1]), "f"(u[mt][h]));
              }
              continue;
            }
#endif
            acc[mt][nt][0] = fmaf(tmp[mt][0], u[mt][0], acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(tmp[mt][1], u[mt][0], acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(tmp[mt][2], u[mt][1], acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(tmp[mt][3], u[mt][1], acc[mt][nt][3]);
          }
        }
      }
    }
    asm volatile("cp.async.wait_group 0;");
    const float2* fy = nullptr;  // (Seg::ref) the first row's outputs, each as a sum of two floats
    if constexpr (Separate == 2) {
      if (S.ref) {
        float2* sum = reinterpret_cast<float2*>(smx);
        __syncthreads();
        if (tid < BN) {
          double y = part[tid];
#pragma unroll
          for (int p = 1; p < Threads / BN; ++p) y += part[tid + p * BN];
          const float h = float(y);
          sum[tid] = make_float2(h, float(y - double(h)));
        }
        __syncthreads();
        fy = sum;
      }
    }
    if constexpr (Pair == MxReadout::Backward) {
      // Only the scalar feature receives both gradients. Finish the
      // 20-term FP32 dot product before adding it to the mixed product.
      if (si == 0) {
        const Term readout = a.t[2];
        // Four groups split the dot at 16. With one or two groups
        // all 20 terms belong to the first group.
        const bool split = readout.pad == 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = r0 + wm * 16 + g + 8 * h;
          if (row >= S.rows) continue;
          const fp* dz = readout.x + row * 20;
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const fp* wt = readout.w + c0 + nt * 8 + 2 * t;
            float x = 0.f, y = 0.f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
              const float2 w = *reinterpret_cast<const float2*>(wt + k * 128);
              x = fmaf(dz[k], w.x, x);
              y = fmaf(dz[k], w.y, y);
            }
            float vx = split ? 0.f : x, vy = split ? 0.f : y;
#pragma unroll
            for (int k = 16; k < 20; ++k) {
              const float2 w = *reinterpret_cast<const float2*>(wt + k * 128);
              vx = fmaf(dz[k], w.x, vx);
              vy = fmaf(dz[k], w.y, vy);
            }
            acc[0][nt][2 * h] += split ? x + vx : vx;
            acc[0][nt][2 * h + 1] += split ? y + vy : vy;
          }
        }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int col = c0 + wn * WN + nt * 8 + 2 * t;
        if (!K && col >= S.cols) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = r0 + (wm * MT + mt) * 16 + g + 8 * h;
          if (row >= S.rows) continue;
          float v0 = acc[mt][nt][2 * h], v1 = acc[mt][nt][2 * h + 1];
          if constexpr (Separate == 2) {
            if (S.ref) {
              const float2 f0 = fy[col - c0], f1 = fy[col - c0 + 1];
              v0 = (v0 + f0.y) + f0.x;
              v1 = (v1 + f1.y) + f1.x;
            }
          }
          if (S.bias) {
            v0 += S.bias[col];
            v1 += S.bias[col + 1];
          }
          if constexpr (SC == 1) {  // a folded node_div: its arithmetic
            const float inv = float(1) / (a.sa * S.rs[row / S.rd] + a.sb);
            v0 = v0 * inv;
            v1 = v1 * inv;
          }
          float2* yp = reinterpret_cast<float2*>(S.y + int64_t(row) * (S.pad ? S.pad : S.cols) + col);
          if (a.acc) {
            const float2 o = *yp;
            v0 += o.x;
            v1 += o.y;
          }
          *yp = make_float2(v0, v1);
        }
      }
  }
#endif
}

// One block per element. Split each weight once and populate both packed layouts.
// rest: what the two halves leave of the weights too, which may have a second fp32 part, w2.
__global__ void k_mx_elem_pack(const float* w, int ki, int ko, int64_t hoff, uint16_t* hf, uint16_t* hb, int* shifts,
                               bool rest, const float* w2) {
  const int64_t n = int64_t(ki) * ko, base = blockIdx.x * n;
  const int t = threadIdx.x;
  __shared__ float maxima[256];
  float m = 0;
  for (int64_t i = t; i < n; i += 256) m = fmaxf(m, fabsf(w[base + i]));
  maxima[t] = m;
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (t < stride) maxima[t] = fmaxf(maxima[t], maxima[t + stride]);
    __syncthreads();
  }
  const int sh = maxima[0] > 0 ? min(max(mx_shift(maxima[0]), -20), 25) : 0;
  if (t == 0) shifts[blockIdx.x] = sh;
  for (int64_t i = t; i < n; i += 256) {
    const float v = w[base + i] * mx_pow2(sh);
    unsigned short h, l;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l) : "f"(v - f));
    const int64_t j = (i % ko) * ki + i / ko;
    hf[base + j] = hb[base + i] = h;
    hf[hoff + base + j] = hb[hoff + base + i] = l;
    if (rest) {
      float g;
      asm("cvt.f32.f16 %0, %1;" : "=f"(g) : "h"(l));
      const float more = w2 ? w2[base + i] * mx_pow2(sh) : 0.f;
      asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v - f - g + more));
      hf[2 * hoff + base + j] = hb[2 * hoff + base + i] = h;
    }
  }
}

// mx_split_b: a row-major B [k][n] as k_lin_mx's weights: [n][k] fp16 halves (high, then the low ones hoff halves
// later, and with `rest` what they leave after those), scaled by the power of two (*sh) that puts its largest |value|
// in [2^14, 2^15). k_mx_bmax: the largest |B|
// as float bits; k_mx_bsplit: the halves, and the exponent (from that maximum, in every thread; one writes it)
__global__ void k_mx_bmax(int64_t n, const float* __restrict__ B, unsigned* __restrict__ m) {
  unsigned v = 0;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x)
    v = max(v, __float_as_uint(fabsf(B[i])));
  for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) atomicMax(m, v);
}
__global__ void k_mx_bsplit(int64_t k, int64_t n, const float* __restrict__ B, const unsigned* __restrict__ m,
                            uint16_t* __restrict__ w, int64_t hoff, int* __restrict__ sh, bool rest) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // output index: column c, then k
  const float mf = __uint_as_float(*m);
  const int e = mf > 0 ? int((*m >> 23) & 0xffu) - 126 : 0;  // mf in [2^(e - 1), 2^e)
  const int s = mf > 0 ? min(max(15 - e, -20), 25) : 0;
  if (i == 0) *sh = s;
  if (i >= k * n) return;
  const int64_t c = i / k, kk = i - c * k;
  const float v = B[kk * n + c] * mx_pow2(s);
  unsigned short h, l;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
  float hf;
  asm("cvt.f32.f16 %0, %1;" : "=f"(hf) : "h"(h));
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l) : "f"(v - hf));
  w[i] = h;
  w[hoff + i] = l;
  if (rest) {
    float lf;
    asm("cvt.f32.f16 %0, %1;" : "=f"(lf) : "h"(l));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v - hf - lf));
    w[2 * hoff + i] = h;
  }
}
}  // namespace (tc_gemm has external linkage: cuda_radial.cu calls it)

bool ampere_linear_image() {
  return cuda_detail::ampere_image(k_lin_small<1, 2, 4>);
}

// Plain row-major fp32 GEMM C[m, n] (row stride ldc) = A[m, k] B[k, n] on k_lin_tc2 (3xTF32, for the exact radial
// MLP; fp32 with TM_REX_TC=1 only, since #747). False when it does not apply (fp64, TM_REX_TC unset or 0, engine.tf32, k or n not a multiple of 4, unaligned
// pointers, more rows than one segment holds); the caller then uses cuBLAS.
bool tc_gemm(CudaEngineImpl& E, int64_t m, int64_t n, int64_t k, const fp* A, const fp* B, fp* C, int64_t ldc) {
  if (E.blas_linears) return false;
  static const bool on = env_flag("TM_REX_TC");  // (off by default since #747: the MMA's sums truncate)
  if constexpr (sizeof(fp) != 4) return false;
  if (!on || E.tf32 || m <= 0 || n <= 0 || k % 4 || n % 4 || ldc % 2 || ldc > INT32_MAX || m > INT32_MAX ||
      ((uintptr_t(A) | uintptr_t(B)) & 15) || (uintptr_t(C) & 7))
    return false;
  const int64_t ncta = (m + lsm::T2M - 1) / lsm::T2M * ((n + lsm::T2N - 1) / lsm::T2N);
  if (ncta > INT32_MAX) return false;
  lsm::Args a{};
  a.nseg = 1;
  a.s[0].y = C;
  a.s[0].rows = int(m);
  a.s[0].cols = int(n);
  a.s[0].pad = ldc == n ? 0 : int(ldc);
  a.s[0].nt = 1;
  a.t[0].x = A;
  a.t[0].w = B;
  a.t[0].K = int(k);
  CK(cudaFuncSetAttribute(k_lin_tc2<sizeof(fp) == 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, lsm::T2_SMEM));
  k_lin_tc2<sizeof(fp) == 4><<<unsigned(ncta), lsm::T2THREADS, lsm::T2_SMEM, E.stream>>>(a);
  return true;
}

// ---------------------------------------------------------------- products on tcgen05 (cuda_tc5.hpp)
// Plain fp32 on data-centre Blackwell cards. The products of k_lin_simt: each launch's segments and terms go to the
// kernel as they are, if all of its matrices have been packed, else to k_lin_simt. TM_LIN_TC5: 0 off, 2 at any size;
// by default from TM_LIN_TC5_N atoms. A choice of another kernel (TM_LIN_TC, TM_LIN_BIG) turns them off.
void tc5_card(CudaEngineImpl& E) {
  if (sizeof(fp) != 4 || E.blas_linears || env_int("TM_LIN_TC5", 1) == 0 || std::getenv("TM_LIN_TC") ||
      std::getenv("TM_LIN_BIG") || size_t(std::max(tc5::shared_bytes(128), tc5::shared_bytes(192))) > E.max_shared) return;
  const std::string arch = nvrtc_architecture(E.device);
  // (the a: the features of this capability alone. The other Blackwell cards, 12.0 and 12.1, have no tcgen05)
  if (arch == "--gpu-architecture=sm_100" || arch == "--gpu-architecture=sm_103") E.tc5.arch = arch + "a";
}
bool tc5_wanted(const CudaEngineImpl& E) {
  return sizeof(fp) == 4 && !E.tc5.arch.empty() && !E.mixed && !E.tf32 && !(E.tc5.tried && !E.tc5.ready);
}
bool tc5_on(const CudaEngineImpl& E) {
  static const bool any = env_int("TM_LIN_TC5", 1) == 2;
  static const int64_t from = env_int("TM_LIN_TC5_N", 512);
  return E.tc5.ready && tc5_wanted(E) && (any || E.g.N >= from);
}
static std::array<std::string, 3> tc5_programs() {
  return {tc5::program(128, false), tc5::program(128, true), tc5::program(192, false)};
}
void tc5_prefetch(CudaEngineImpl& E) {
  const char* jit = std::getenv("TM_JIT");
  if (!tc5_wanted(E) || E.tc5.tried || (jit && std::string(jit) == "0")) return;
  for (const auto& source : tc5_programs())
    cuda_detail::NvrtcPrefetch::get().submit(&E, source, "tc5.cu", E.tc5.arch, nullptr, "tcgen05 linear");
}
void tc5_prepare(CudaEngineImpl& E) {
  const char* jit = std::getenv("TM_JIT");
  if (!tc5_wanted(E) || E.tc5.tried) return;
  E.tc5.tried = true;
  if (jit && std::string(jit) == "0") return;
  const auto sources = tc5_programs();
  for (int i = 0; i < 3; ++i) {
    auto load = [&](const std::vector<char>& cubin) {
      return E.tc5.module[i].load(cubin.data()) == CUDA_SUCCESS &&
             cuModuleGetFunction(&E.tc5.kernel[i], E.tc5.module[i], "tc5_linear") == CUDA_SUCCESS &&
             cuFuncSetAttribute(E.tc5.kernel[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                tc5::shared_bytes(i == 2 ? 192 : 128)) == CUDA_SUCCESS;
    };
    if (!cuda_detail::compile_and_load(sources[size_t(i)], "tc5.cu", E.tc5.arch, "tcgen05 linear", nullptr, load)) return;
  }
  E.tc5.ready = true;
  if (env_flag("TM_DEBUG")) fprintf(stderr, "linear: tcgen05 kernels ready (%s)\n", E.tc5.arch.c_str());
}

// One block per input i of 128 outputs of a matrix: its weights over the factor, a power of two that puts the largest
// in [2^WTOP, 2 2^WTOP), as three fp16 numbers
template <class T>
__global__ void k_tc5_pack(const T* __restrict__ B, int k, int n, int trans, unsigned char* __restrict__ w,
                           float* __restrict__ f) {
  constexpr int part = tc5::COLS * 128;  // bytes
  __shared__ int top;
  const int nc = (n + 127) / 128, o = threadIdx.x, i = blockIdx.x % k, c = blockIdx.x / k % nc;
  const int64_t m = blockIdx.x / k / nc, unit = m * nc + c;
  const int col = c * 128 + o;
  const T* M = B + m * k * n;
  const double v = col < n ? double(trans ? M[int64_t(col) * k + i] : M[int64_t(i) * n + col]) : 0.;
  if (o == 0) top = -10000;
  __syncthreads();
  if (v != 0) atomicMax(&top, ilogb(v));
  __syncthreads();
  const int e = top == -10000 ? 0 : min(max(top - tc5::WTOP, -110), 110);
  if (o == 0) f[unit * k + i] = scalbnf(1.f, e);
  const double s = scalbn(v, -e), h = rint(s), t = rint((s - h) * 4096) / 4096;
  const float parts[3] = {float(h), float(t), float(s - h - t)};
  unsigned char* p = w + (unit * ((k + 63) / 64) + i / 64) * tc5::HALF + o * 128 + (((i & 63) * 2) ^ ((o & 7) << 4));
  for (int q = 0; q < 3; ++q) {
    unsigned short b;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(b) : "f"(parts[q]));
    *reinterpret_cast<unsigned short*>(p + q * part) = b;
  }
}
template <class T>
void tc5_pack(CudaEngineImpl& E, const T* B, int64_t nb, int64_t k, int64_t n, bool trans, unsigned char* w, float* f) {
  const int64_t blocks = nb * ((n + 127) / 128) * k;
  if (blocks <= 0) return;
  CK(cudaMemsetAsync(w, 0, size_t(nb * tc5_bytes(k, n)), E.stream));  // (the inputs up to a multiple of 64)
  k_tc5_pack<<<unsigned(blocks), 128, 0, E.stream>>>(B, int(k), int(n), trans ? 1 : 0, w, f);
  CK(cudaGetLastError());
}
template void tc5_pack(CudaEngineImpl&, const double*, int64_t, int64_t, int64_t, bool, unsigned char*, float*);
template void tc5_pack(CudaEngineImpl&, const float*, int64_t, int64_t, int64_t, bool, unsigned char*, float*);

// The products of a on the tcgen05 kernel; false: nothing launched
static bool tc5_products(CudaEngineImpl& E, const lsm::Args& a) {
  if constexpr (sizeof(fp) != 4) {
    return false;
  } else {
    if (!tc5_on(E) || !a.nseg) return false;
    // back: y = x W^T with W as it is (a.wt: with the transposed copy); rows: the node_div scales the rows of x
    const bool back = a.trans && !a.wt, rows = a.scale == 2 || (a.scale && a.trans);
    if (a.scale && !rows && a.acc) return false;
    bool single = true, wide = false;
    for (int i = 0; i < a.nseg; ++i) {
      const auto& s = a.s[i];
      if (s.nt <= 0) return false;
      int terms = 0;
      for (int j = s.t0; j < s.t0 + s.nt; ++j) {
        const auto& t = a.t[j];
        const auto it = E.tc5.packs.find({t.w, back});
        if (it == E.tc5.packs.end() || it->second.k != t.K || it->second.n != s.cols || t.K % 4 || (uintptr_t(t.x) & 15))
          return false;
        terms += (t.K + 127) / 128;
        single &= s.nt == 1 && (t.K <= 128 || t.K == 192);
        wide |= t.K == 192;
      }
      if (terms > tc5::MAXTERM) return false;
    }
    wide &= single;
    const int top = wide ? 192 : 128;  // inputs per term
    const CUfunction kernel = E.tc5.kernel[wide ? 2 : single && !a.acc ? 0 : 1];
    tc5::Args A{};
    int nterm = 0;
    int64_t tiles = 0;
    auto flush = [&] {
      if (!A.nseg) return;
      A.ncta = int(std::min<int64_t>(E.n_sm, tiles));
      A.acc = a.acc;
      A.scaled = rows ? 2 : a.scale;
      A.sa = a.sa;
      A.sb = a.sb;
      void* args[] = {&A};
      if (cuLaunchKernel(kernel, unsigned(A.ncta), 1, 1, tc5::THREADS, 1, 1, unsigned(tc5::shared_bytes(top)), E.stream, args,
                         nullptr) != CUDA_SUCCESS)
        throw cuda_detail::RuntimeError("tcgen05 linear kernel launch failed");
      A.nseg = nterm = 0;
      tiles = 0;
    };
    for (int i = 0; i < a.nseg; ++i) {
      const auto& s = a.s[i];
      int terms = 0;
      for (int j = s.t0; j < s.t0 + s.nt; ++j) terms += (a.t[j].K + top - 1) / top;
      for (int c = 0; c * 128 < s.cols; ++c) {
        if (A.nseg == tc5::MAXSEG || nterm + terms > tc5::MAXTERM) flush();
        auto& S = A.s[A.nseg++];
        S.y = reinterpret_cast<float*>(s.y) + c * 128;  // (fp is float here; the fp64 engine compiles this too)
        S.bias = s.bias ? reinterpret_cast<const float*>(s.bias) + c * 128 : nullptr;
        S.rs = a.scale ? reinterpret_cast<const float*>(s.rs) : nullptr;
        S.rows = s.rows;
        S.cols = std::min(128, s.cols - c * 128);
        S.stride = s.cols;
        S.t0 = nterm;
        S.nt = terms;
        S.rd = std::max(1, s.rd);
        tiles += (s.rows + tc5::rows_per_tile(top) - 1) / tc5::rows_per_tile(top);
        for (int j = s.t0; j < s.t0 + s.nt; ++j) {
          const auto& t = a.t[j];
          const auto& P = E.tc5.packs.find({t.w, back})->second;
          for (int k0 = 0; k0 < t.K; k0 += top) {
            auto& T = A.t[nterm++];
            T.x = reinterpret_cast<const float*>(t.x) + k0;
            T.w = P.w + (int64_t(c) * ((t.K + 63) / 64) + k0 / 64) * tc5::HALF;
            T.f = P.f + int64_t(c) * t.K + k0;
            T.stride = t.K;
            T.k = std::min(top, t.K - k0);
          }
        }
      }
    }
    flush();
    return true;
  }
}

// Row-major GEMMs in one launch (the conv basis products, #763): each distinct C[m, n] (row stride n) is overwritten by
// the sum over the entries naming it of A[m, k] B[k, n], those entries' products summed in registers in entry order.
// fp64 on k_lin_dmma; fp32 on k_lin_simt (plain FMAs, #747), or k_lin_tc2 with TM_REX_TC=1 (an entry alone in its C:
// tc_gemm's bits); TM_LIN_BIG=0: neither (cuBLAS). False when it does not apply (nothing launched); the caller then
// makes its own GEMMs.
bool lin_gemms(CudaEngineImpl& E, const std::vector<LinGemm>& g, const LinScale* sc, bool dry, bool trim40) {
  if (E.blas_linears) return false;
  static const bool rex = env_flag("TM_REX_TC");
  static const int big = int(env_int("TM_LIN_BIG", -1));
  constexpr bool F64 = sizeof(fp) == 8;
  constexpr int Q = F64 ? 2 : 4;  // k and n in whole 16-byte vectors
  if (F64 ? big == 0 : E.tf32 || (!rex && big == 0)) return false;
  // (scale: k_lin_dmma, and k_lin_simt in fp32 (#746), not the 3xTF32 kernel)
  if (sc && ((!F64 && rex) || sc->N <= 0 || !sc->rs || (sc->mode != 1 && sc->mode != 2))) return false;
  for (const auto& e : g)
    if (sc && (e.n0 < 0 || e.nodes < 0 || e.m % (e.nodes ? e.nodes : sc->N))) return false;
  std::vector<const fp*> cs;
  for (const auto& e : g) {
    if (e.m <= 0 || e.n <= 0 || e.k <= 0 || e.k % Q || e.n % Q || e.m > INT32_MAX || e.n > INT32_MAX ||
        e.k > INT32_MAX || ((uintptr_t(e.A) | uintptr_t(e.B) | uintptr_t(e.C)) & 15))
      return false;
    if (std::find(cs.begin(), cs.end(), e.C) == cs.end()) cs.push_back(e.C);
  }
  for (const fp* c : cs)  // the entries of one C agree on its shape
    for (const auto& e : g)
      for (const auto& f : g)
        if (e.C == c && f.C == c && (e.m != f.m || e.n != f.n)) return false;
  // TM_BASIS_SMALL (#746; 0 off): fp32 small graphs (at most 768 nodes, the small-row linears' limit) take
  // k_lin_small's 32-column tiles with a k split (more CTAs than k_lin_simt's 128 x 64 tiles: Si 512 has ~1 per SM)
  static const bool small_on = env_on("TM_BASIS_SMALL");
  const bool smk = !F64 && !rex && small_on && (!sc || sc->mode == 1) && E.g.N <= 768;
  int ks = 1;
  if (smk) {
    int64_t c32 = 0;
    for (const fp* c : cs) {
      const auto& e = *std::find_if(g.begin(), g.end(), [&](const LinGemm& f) { return f.C == c; });
      c32 += (e.m + 31) / 32 * ((e.n + lsm::TN - 1) / lsm::TN);
    }
    while (ks < 4 && c32 * ks * 2 / 4 <= int64_t(E.n_sm) * 2) ks *= 2;  // (run_small's choice, 4-row tiles)
  }
  const int TMr = smk ? 64 / ks : F64 ? lsm::DM : rex ? lsm::T2M : lsm::SM_;
  const int TNc = smk ? lsm::TN : F64 || !rex ? 64 : lsm::T2N;
  lsm::Args a{};
  int64_t ncta = 0;
  auto flush = [&]() {
    if (!a.nseg) return;
    if (!rex && tc5_on(E)) {
      if (sc) {
        a.scale = sc->mode;
        a.sa = sc->a;
        a.sb = sc->b;
      }
      if (tc5_products(E, a)) {
        a = lsm::Args{};
        ncta = 0;
        return;
      }
      a.scale = 0;
    }
    if (smk) {
      if (sc) {
        a.scale = 1;
        a.sa = sc->a;
        a.sb = sc->b;
      }
      auto kf = sc ? (ks == 4 ? k_lin_small<4, 2, 4, true> : ks == 2 ? k_lin_small<2, 2, 4, true> : k_lin_small<1, 2, 4, true>)
                   : (ks == 4 ? k_lin_small<4, 2, 4, false> : ks == 2 ? k_lin_small<2, 2, 4, false> : k_lin_small<1, 2, 4, false>);
      // The basis projection has the same 64 x 32 tile as the unsplit
      // small-row linear, with 64 input columns per active element. Check
      // every contributing term before specialising either direction.
      static const bool staged = env_on("TM_SM80_SHORT_LINEAR") && !std::getenv("TM_BASIS_SMALL") &&
                                 !env_flag("TM_DETERMINISTIC") && auto_mx_basis();
      if (staged && E.sm80 && !E.mixed && !sc && ks == 1 && E.single_schedules() && E.g.N >= 192 &&
          !E.halo.on && !E.alch && !E.active_tile_rows && !E.geo_tiled && !E.checkpoint &&
          !E.repeated_weights && !E.gv.n0 && E.g.N == E.gv.N) {
        const int k = a.t[0].K, n = a.s[0].cols;
        bool fixed = true;
        for (int i = 0; i < a.nseg; ++i) {
          const auto& seg = a.s[i];
          fixed &= seg.cols == n && seg.nt > 0;
          for (int j = 0; j < seg.nt; ++j) fixed &= a.t[seg.t0 + j].K == k;
        }
        if (fixed && k == 192 && n == 128) kf = k_lin_short_staged<false, 192, 128>;
        if (fixed && k == 128 && n == 192) kf = k_lin_short_staged<false, 128, 192>;
        if (fixed && E.g.N >= 384 && k == 64 && n == 128) kf = k_lin_short_staged<false, 64, 128>;
        if (fixed && E.g.N >= 384 && k == 128 && n == 64) kf = k_lin_short_staged<false, 128, 64>;
        if (env_flag("TM_DEBUG") && kf != k_lin_small<1, 2, 4, false>)
          fprintf(stderr, "SM80 staged basis, N=%lld, K=%d, columns=%d\n", (long long)E.g.N, k, n);
      }
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13
      if constexpr (!F64) {
        // Two 64-channel sender bases give 128 inputs. Use the same
        // row-guarded product for the reverse map when it also fits.
        if (!sc && ks == 1 && E.sm100 && !E.mixed) {
          bool fixed = true;
          for (int i = 0; i < a.nseg; ++i) {
            fixed &= a.s[i].cols == 128;
            for (int j = 0; j < a.s[i].nt; ++j) fixed &= a.t[a.s[i].t0 + j].K == 128;
          }
          if (fixed) kf = k_lin_small<1, 4, 4, false, false, true, true>;
        }
      }
#endif
      kf<<<unsigned(ncta), lsm::NT, 0, E.stream>>>(a);
    } else if constexpr (F64) {
      if (sc) {
        a.scale = 1;
        a.sa = sc->a;
        a.sb = sc->b;
      }
      int smem;
      auto kf = dmma_kernel(a, sc ? sc->mode : 0, E.sm100, E.gv.N, smem);
      CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      kf<<<unsigned(ncta), 128, size_t(smem), E.stream>>>(a);
    } else if (rex) {
      CK(cudaFuncSetAttribute(k_lin_tc2<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, lsm::T2_SMEM));
      k_lin_tc2<true><<<unsigned(ncta), lsm::T2THREADS, lsm::T2_SMEM, E.stream>>>(a);
    } else {
      auto kf = simt_kernel(a, sc ? sc->mode : 0, E, true);
      if (trim40 && E.sm100 && !E.mixed && !sc && a.nseg == 4) {
        const int k = a.t[0].K, n = a.s[0].cols;
        bool fixed = true;
        for (int i = 0; i < 4; ++i)
          fixed &= a.s[i].nt == 1 && a.s[i].cols == n && a.t[a.s[i].t0].K == k;
        if (fixed && k == 64 && n == 128) kf = k_lin_simt<64, 0, 64, 128, true, true>;
        if (fixed && k == 128 && n == 64) kf = k_lin_simt<64, 0, 128, 64, true, true>;
        if (fixed && k == 192 && n == 128) kf = k_lin_simt<64, 0, 192, 128, true, true>;
        if (fixed && k == 128 && n == 192) kf = k_lin_simt<64, 0, 128, 192, true, true>;
      }
      if (sc) {
        a.scale = 1;
        a.sa = sc->a;
        a.sb = sc->b;
      }
      kf<<<unsigned(ncta), 128, 0, E.stream>>>(a);
    }
    a = lsm::Args{};
    ncta = 0;
  };
  for (const fp* c : cs) {
    int nt = 0;
    for (const auto& e : g) nt += e.C == c;
    if (nt > lsm::MAXTERM) return false;  // (only before the first launch: checked for every C first)
    const auto& e = *std::find_if(g.begin(), g.end(), [&](const LinGemm& f) { return f.C == c; });
    if (dry && (e.m + TMr - 1) / TMr * ((e.n + TNc - 1) / TNc) > INT32_MAX) return false;
  }
  if (dry) return true;
  for (const fp* c : cs) {
    int nt = 0;
    for (const auto& e : g) nt += e.C == c;
    const int64_t m = std::find_if(g.begin(), g.end(), [&](const LinGemm& e) { return e.C == c; })->m;
    const int64_t n = std::find_if(g.begin(), g.end(), [&](const LinGemm& e) { return e.C == c; })->n;
    const int64_t nc = (m + TMr - 1) / TMr * ((n + TNc - 1) / TNc);
    int nterm = 0;
    for (int i = 0; i < a.nseg; ++i) nterm += a.s[i].nt;
    if (a.nseg == lsm::MAXSEG || nterm + nt > lsm::MAXTERM || ncta + nc > INT32_MAX) flush();
    if (nc > INT32_MAX) return false;  // (nothing of this C launched)
    nterm = 0;
    for (int i = 0; i < a.nseg; ++i) nterm += a.s[i].nt;
    lsm::Seg& sg = a.s[a.nseg++];
    sg.y = const_cast<fp*>(c);
    sg.rows = int(m);
    sg.cols = int(n);
    sg.cta0 = int(ncta);
    sg.t0 = nterm;
    sg.nt = nt;
    const LinGemm& e0 = *std::find_if(g.begin(), g.end(), [&](const LinGemm& e) { return e.C == c; });
    sg.rd = sc ? int(m / (e0.nodes ? e0.nodes : sc->N)) : 1;
    sg.rs = sc ? sc->rs + e0.n0 : nullptr;  // (the entries of one C: one node range)
    for (const auto& e : g)
      if (e.C == c) {
        lsm::Term& t = a.t[nterm++];
        t.x = e.A;
        t.w = e.B;
        t.K = int(e.k);
      }
    ncta += nc;
  }
  flush();
  return true;
}

void mx_split_b(CudaEngineImpl& E, const fp* B, int64_t k, int64_t n, uint16_t* w, int64_t hoff, unsigned* amax,
                int* sh, bool rest) {
  if constexpr (sizeof(fp) == 4) {
    CK(cudaMemsetAsync(amax, 0, sizeof(unsigned), E.stream));
    const int64_t kn = k * n;
    const float* Bf = reinterpret_cast<const float*>(B);  // (fp is float here; the fp64 engine compiles this too)
    k_mx_bmax<<<unsigned(std::min<int64_t>((kn + 255) / 256, 2 * int64_t(E.n_sm))), 256, 0, E.stream>>>(kn, Bf, amax);
    k_mx_bsplit<<<unsigned((kn + 255) / 256), 256, 0, E.stream>>>(k, n, Bf, amax, w, hoff, sh, rest);
    CK(cudaGetLastError());
  }
}

static bool mx_full(const lsm::Args& a, int nterm) {
  if (!mx_k32() || (a.fix >= 0 && a.fix != 4)) return false;
  for (int i = 0; i < nterm; ++i)
    if (a.t[i].K % lsm::MXK) return false;
  return true;
}

// Keep explicit linear, mixed and basis tuning on the general SM80 kernel.
static bool auto_mx_basis() {
  static const bool automatic = [] {
    if (linear_tc_override()) return false;
    for (const char* key : {
             "TM_MX_BASIS_MIN", "TM_MX_BBWD", "TM_MX_BFWD", "TM_MX_BN", "TM_MX_E64",
             "TM_MX_FIX", "TM_MX_H16", "TM_MX_K32", "TM_MX_LIN", "TM_CONV_BASIS",
             "TM_CONV_BASIS_ELEM", "TM_CONV_BASIS_FLOOR", "TM_CONV_BASIS_FOLD", "TM_CONV_BASIS_J",
             "TM_CONV_BASIS_KIND", "TM_CONV_BASIS_MB", "TM_CONV_BASIS_MIN", "TM_CONV_BASIS_SEG",
             "TM_CONV_BASIS_ZMAX", "TM_LIN_BIG", "TM_LIN_BIG_BN", "TM_LIN_BIG_N", "TM_LIN_BIG_SUM",
             "TM_LIN_COMPOSE", "TM_LIN_COMPOSE_DIV", "TM_LIN_DIV", "TM_LIN_EMBED", "TM_LIN_NARROW",
             "TM_LIN_SMALL", "TM_LIN_SMALL_CTA", "TM_LIN_SMALL_DB", "TM_LIN_SMALL_KCD", "TM_LIN_SMALL_N",
             "TM_LIN_SMALL_RM", "TM_LIN_SMALL_SK", "TM_LIN_TC2", "TM_LIN_TC2_N",
             "TM_LIN_TC_CHAIN", "TM_LIN_WT"})
      if (std::getenv(key)) return false;
    return true;
  }();
  return automatic;
}

// A full-width warp shares the activation split across all 64 output columns.
// Keep the same per-row scales, K32 traversal, correction and accumulation order.
template <int K, int N>
static auto mx_basis_narrow(bool ampere) {
  return ampere ? k_lin_mx<64, 0, 2, true, K, N, false, true, true> : k_lin_mx<64, 0, 2, true, K, N>;
}

// Narrow mixed-precision crossover for single-element shells. Keep the
// general mixed schedule for explicit tuning, views and padded dense lists.
static bool sm80_short_products(const CudaEngineImpl& E, int first = 128, int last = 288) {
  static const bool automatic = env_on("TM_SM80_MIXED_PRODUCT") && !std::getenv("TM_CONV_ATOMIC") &&
                                !std::getenv("TM_SM80_SHORT_LINEAR") && !env_flag("TM_DETERMINISTIC") &&
                                conv_atomic_on() && auto_mx_basis();
  return automatic && sizeof(fp) == 4 && E.sm80 && E.n_sm == 108 && E.mixed && !E.tf32 && E.opt.spline &&
         E.g.N >= first && E.g.N <= last && E.single_schedules() &&
         !E.gv.n0 && E.gv.N == E.g.N && E.present.size() == 1 &&
         E.live() >= 32 * E.g.N && E.live() <= 64 * E.g.N && !E.halo.on && !E.repeated_weights && !E.active_tile_rows &&
         !E.geo_tiled && !E.y_tiled && !E.energy_tiled && !E.checkpoint && !E.alch && !E.lr && !E.field_model &&
         !E.g.counts_only && !E.regen_active && E.tsegs.empty() && E.inputs.empty() && E.out_values.empty() &&
         E.grad_out_values.empty() && !rex_need(E, 1);
}

bool mx_gemms(CudaEngineImpl& E, const std::vector<MxGemm>& g, int64_t hoff, const int* dsh, bool trim40) {
  if (E.blas_linears) return false;
  if constexpr (sizeof(fp) != 4) {
    return false;
  } else {
    std::vector<fp*> cs;
    for (const auto& e : g) {
      if (e.m <= 0 || e.n <= 0 || e.k <= 0 || e.k % 8 || e.n % 8 || e.m > INT32_MAX || e.n > INT32_MAX ||
          e.k > INT32_MAX || ((uintptr_t(e.A) | uintptr_t(e.B)) & 15) || (uintptr_t(e.C) & 7))
        return false;
      if (std::find(cs.begin(), cs.end(), e.C) == cs.end()) cs.push_back(e.C);
    }
    for (fp* c : cs)  // the entries of one C agree on its shape
      for (const auto& e : g)
        for (const auto& f : g)
          if (e.C == c && f.C == c && (e.m != f.m || e.n != f.n)) return false;
    for (fp* c : cs) {
      int nt = 0;
      for (const auto& e : g) nt += e.C == c;
      if (nt > lsm::MAXTERM) return false;
    }
    // plain fp32 (split_linears) has the kernels of whole K32 chunks alone
    if (!E.mixed && (!mx_k32() || std::any_of(g.begin(), g.end(), [](const auto& e) { return e.k % lsm::MXK != 0; })))
      return false;
    // Only one term per output permits constant K traversal. Validate every
    // species segment. Wide output tiles need enough rows for occupancy.
    const int k0 = g.empty() ? 0 : int(g.front().k), n0 = g.empty() ? 0 : int(g.front().n);
    const bool short_basis = sm80_short_products(E) && cs.size() == 4 &&
                             ((k0 == 64 && n0 == 128) || (k0 == 128 && n0 == 64));
    const bool ampere = short_basis || (E.sm80 && E.mixed && E.gv.N >= 512 && auto_mx_basis());
    const bool fixed = (E.sm100 || ampere) && mx_k32() && (mx_fix() < 0 || mx_fix() == 4) &&
                       g.size() == cs.size() && std::all_of(g.begin(), g.end(), [&](const auto& e) {
                         return e.k == k0 && e.n == n0;
                       });
    const bool half_rows = short_basis && fixed;
    const int rows = half_rows ? 64 : lsm::MXM;
    const bool angular = trim40 && fixed && E.sm100 && E.mixed && cs.size() == 4;
    const bool wide = !angular && E.sm100 && fixed && E.gv.N >= 8192 && n0 == 128 && (k0 == 64 || k0 == 192);
    int64_t full_tiles = 0;  // of 128 rows by 128 columns
    for (fp* c : cs) {
      const auto& f = *std::find_if(g.begin(), g.end(), [&](const MxGemm& e) { return e.C == c; });
      full_tiles += f.n % 128 ? 0 : (f.m + 127) / 128 * (f.n / 128);
    }
    const int width = wide || (!E.mixed && n0 % 128 == 0 && full_tiles >= 2 * int64_t(E.n_sm)) ? 128 : 64;
    lsm::Args a{};
    a.hoff = hoff;
    a.dsh = dsh;
    a.fix = mx_fix();
    int64_t ncta = 0;
    auto flush = [&]() {
      if (!a.nseg) return;
      int terms = 0;
      for (int i = 0; i < a.nseg; ++i) terms += a.s[i].nt;
      const bool full = mx_full(a, terms);
      auto kf = full ? k_lin_mx<64, 0, 2, true> : mx_k32() ? k_lin_mx<64, 0, 2> : k_lin_mx<64, 0, 1>;
      if (fixed && n0 == 128 && k0 == 64)
        kf = wide ? k_lin_mx<128, 0, 2, true, 64, 128> : mx_basis_narrow<64, 128>(ampere);
      if (fixed && n0 == 128 && k0 == 192)
        kf = wide ? k_lin_mx<128, 0, 2, true, 192, 128> : mx_basis_narrow<192, 128>(ampere);
      if (fixed && E.g.N <= 768 && n0 == 128 && k0 == 128) kf = mx_basis_narrow<128, 128>(ampere);
      if (fixed && n0 == 64 && k0 == 128) kf = mx_basis_narrow<128, 64>(ampere);
      if (fixed && n0 == 192 && k0 == 128) kf = mx_basis_narrow<128, 192>(ampere);
      if (angular && a.nseg == 4) {
        if (k0 == 64 && n0 == 128) kf = k_lin_mx<64, 0, 2, true, 64, 128, false, false, false, false, true>;
        if (k0 == 192 && n0 == 128) kf = k_lin_mx<64, 0, 2, true, 192, 128, false, false, false, false, true>;
        if (k0 == 128 && n0 == 64) kf = k_lin_mx<64, 0, 2, true, 128, 64, false, false, false, false, true>;
        if (k0 == 128 && n0 == 192) kf = k_lin_mx<64, 0, 2, true, 128, 192, false, false, false, false, true>;
      }
      if (half_rows) {
        kf = k0 == 64 ? k_lin_mx<64, 0, 2, true, 64, 128, false, true, true, false, false, 64>
                      : k_lin_mx<64, 0, 2, true, 128, 64, false, true, true, false, false, 64>;
        if (env_flag("TM_DEBUG")) fprintf(stderr, "SM80 short mixed basis product, N=%lld\n", (long long)E.g.N);
      }
      const bool precise = !E.mixed;
      if (precise) kf = width == 128 ? k_lin_mx<128, 0, 2, true, 0, 0, false, false, false, 2>
                                      : k_lin_mx<64, 0, 2, true, 0, 0, false, false, false, 2>;
      const int sm = (half_rows ? lsm::mx_smem<64, 64>() : width == 128 ? lsm::mx_smem<128>() : lsm::mx_smem<64>()) +
                     (precise ? lsm::MXREF : 0);
      CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
      kf<<<unsigned(ncta), 2 * rows, size_t(sm), E.stream>>>(a);
      a.nseg = 0;
      ncta = 0;
    };
    for (fp* c : cs) {
      int nt = 0;
      for (const auto& e : g) nt += e.C == c;
      const auto& f = *std::find_if(g.begin(), g.end(), [&](const MxGemm& e) { return e.C == c; });
      const int64_t nc = (f.m + rows - 1) / rows * ((f.n + width - 1) / width);
      int nterm = 0;
      for (int i = 0; i < a.nseg; ++i) nterm += a.s[i].nt;
      if (a.nseg == lsm::MAXSEG || nterm + nt > lsm::MAXTERM || ncta + nc > INT32_MAX) flush(), nterm = 0;
      if (nc > INT32_MAX) return false;  // (only the first C can fail here: checked before anything launched)
      lsm::Seg& sg = a.s[a.nseg++];
      sg = lsm::Seg{};
      sg.y = c;
      sg.rows = int(f.m);
      sg.cols = int(f.n);
      sg.cta0 = int(ncta);
      sg.t0 = nterm;
      sg.nt = nt;
      sg.rd = 1;
      sg.ref = f.ref;
      for (const auto& e : g)
        if (e.C == c) {
          lsm::Term& t = a.t[nterm++];
          t.x = e.A;
          t.w = reinterpret_cast<const fp*>(e.B);
          t.K = int(e.k);
          t.pad = e.slot;
        }
      ncta += nc;
    }
    flush();
    return true;
  }
}

namespace {

// ============================================================================ ops
struct CEmbed : COp {
  Irreps ir;
  DBuf<fp> table;
  explicit CEmbed(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) {
    table.upload(p.reals("table"));
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t n = E.gv.N * ir.dim;
    if (n)
      k_embed<false><<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, ir.dim, E.gv.species.p, table.p,
                                                     E.val(out).data.p);
  }
};

struct CLinear : COp {
  struct Window {  // the rows of a block of receivers (COp::block_rows)
    int64_t r0 = 0, r1 = 0;
  };
  struct Layout {  // of node values stored per irreps block: [rows from r0][2l+1][mul]
    int64_t rows = 0, r0 = 0;
    int64_t at(int64_t off, int64_t row, int64_t dim) const { return rows * off + (row - r0) * dim; }
  };
  // of the side away from the convolution, for a block's rows `part` of the side next to it
  Layout far_side(const CudaEngineImpl& E, const Layout& part) const { return block_last ? part : Layout{E.gv.N, 0}; }
  Irreps ir_in, ir_out;
  std::vector<std::pair<int, int>> paths;
  std::vector<DBuf<fp>> W;
  std::vector<std::pair<int, DBuf<fp>>> bias;
  bool per_elem;
  // a bias per element on output block ebias_block (l = 0), [n_elements][mul]: an elem_linear of the species embedding
  // added to this linear's output, folded in by fuse_node_ops (#760)
  DBuf<fp> ebias;
  int ebias_block = -1;
  std::vector<double> ebias_h;  // its float64 table (compose_linears pushes it through the readers; then freed)
  // no TF32 (fuse_node_ops: the elem_linear that carries the linear readout, which the separate ops computed
  // in full fp32): cuBLAS above the small-row limit
  bool trim40 = false;
  // A single map for all nonscalar outputs of the leading projection.
  // Classify before W_h is released, in the precision of the device
  // weights. An arbitrarily small nonzero column is still live.
  std::vector<int32_t> projected_order;
  void projection_columns() {
    projected_order.clear();
    if (sizeof(fp) != 4 || per_elem || fold || paths.size() != 4 || W_h.size() != 4 ||
        ir_in.b.size() != 4 || ir_out.b.size() != 4) return;
    bool active[128] = {};
    for (int p = 0; p < 4; ++p) {
      if (paths[p] != std::make_pair(p, p) || ir_in.b[p].mul != 128 || ir_out.b[p].mul != 128 ||
          ir_in.b[p].l != p || ir_out.b[p].l != p || W_h[p].size() != 128 * 128) return;
      if (!p) continue;
      for (int j = 0; j < 128; ++j)
        for (int i = 0; i < 128 && !active[j]; ++i)
          active[j] = nonzero_in_fp32(W_h[p][i * 128 + j]);
    }
    if (std::count(active, active + 128, true) > 40) return;
    for (bool keep : {true, false})
      for (int j = 0; j < 128; ++j)
        if (active[j] == keep) projected_order.push_back(j);
  }
  bool zero_tail() const {
    if (per_elem || fold || paths.size() != 4 || W_h.size() != 4 || ir_in.b.size() != 4 || ir_out.b.size() != 4)
      return false;
    for (int b = 0; b < 4; ++b) {
      if (paths[b].first != b || paths[b].second != b || ir_in.b[b].mul != 128 || ir_out.b[b].mul != 128 ||
          ir_out.b[b].l != b || W_h[b].size() != 128 * 128) return false;
      if (b)
        for (int row = 0; row < 128; ++row)
          for (int col = 40; col < 128; ++col)
            if (nonzero_in_fp32(W_h[b][128 * row + col])) return false;
    }
    return true;
  }
  int split_mode = 0;  // TM_LIN_TC for split_linears
  std::vector<std::vector<float>> W_rest;  // what fp32 leaves of the weights of scalars, per path (keep_rest)
  void keep_rest(const CudaEngineImpl& E) {  // (before W_h is freed)
    if (sizeof(fp) != 4 || !split_linears(E, split_mode) || W_h.size() != paths.size()) return;
    W_rest.assign(paths.size(), {});
    for (size_t k = 0; k < paths.size(); ++k)
      if (!ir_in.b[size_t(paths[k].first)].l)
        for (double w : W_h[k]) W_rest[k].push_back(float(w - double(float(w))));
  }
  bool fp32_exact = false;
  std::function<bool(CudaEngineImpl&, bool)> fold_hook;  // (linear_fold) true: a conv did this call's work
  std::vector<std::vector<double>> W_h;  // the program's float64 weights (compose_linears; then freed)
  CLinear(const Params& p, bool elem) : per_elem(elem) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    const auto& pp = p.ints("paths");
    for (size_t k = 0; k < pp.size() / 2; ++k) {
      paths.push_back({int(pp[2 * k]), int(pp[2 * k + 1])});
      DBuf<fp> w;
      w.upload(p.reals("w" + std::to_string(k)));
      W.push_back(std::move(w));
      W_h.push_back(p.reals("w" + std::to_string(k)));
    }
    if (p.has("bias_blocks"))
      for (auto bo : p.ints("bias_blocks")) {
        DBuf<fp> b;
        b.upload(p.reals("b" + std::to_string(bo)));
        bias.push_back({int(bo), std::move(b)});
      }
    // the small-row kernel needs every multiplicity a multiple of its 16-byte vector width (the narrow kernel not)
    set_ok();
    nw_mode = int(env_int("TM_LIN_NARROW", -1));
    const char* v = std::getenv("TM_LIN_SMALL");
    ls_mode = v ? std::atoi(v) : -1;
    const char* vn = std::getenv("TM_LIN_SMALL_N");
    // (fp32: 768, the TF32 kernel from there; 1280 before #751, 6% slower per call at 1000 atoms)
    ls_max_n = vn ? int64_t(std::atoll(vn)) : int64_t(sizeof(fp) == 4 ? 768 : 512);
    const char* vc = std::getenv("TM_LIN_SMALL_CTA");
    ls_cta = vc ? std::max(1, std::atoi(vc)) : 2;
    const char* vk = std::getenv("TM_LIN_SMALL_KCD");
    ls_kcd = vk && std::atoi(vk) == 1 ? 1 : 2;
    ls_sk = int(env_int("TM_LIN_SMALL_SK", -1));
    ls_db = int(env_int("TM_LIN_SMALL_DB", -1));
    const char* vr = std::getenv("TM_LIN_SMALL_RM");
    ls_rm = vr && std::atoi(vr) == 2 ? 2 : 4;
    const char* vt = std::getenv("TM_LIN_TC");
    // TM_LIN_TC=3 asks for compensated split-fp16 on SM80 and SM100 fp32 linears, the default of an A100.
    // Treat it as unset for the TF32 and mixed-precision policies.
    split_mode = vt ? std::atoi(vt) : -1;
    if (split_mode == 3) vt = nullptr;
    tc_mode = vt ? std::atoi(vt) : 0;
    mx_tc = vt ? std::atoi(vt) : -1;
    const char* vh = std::getenv("TM_LIN_TC_CHAIN");
    tc_chain = vh ? std::atoi(vh) : 1;
    const char* v2 = std::getenv("TM_LIN_TC2");
    tc2_mode = v2 ? std::atoi(v2) : -1;
    const char* v2n = std::getenv("TM_LIN_TC2_N");
    tc2_min_n = v2n ? int64_t(std::atoll(v2n)) : int64_t(0);
    big_mode = int(env_int("TM_LIN_BIG", -1));
    big_bn = int(env_int("TM_LIN_BIG_BN", 0));
    big_max_n = env_int("TM_LIN_BIG_N", 16384);
    big_sum = int(env_int("TM_LIN_BIG_SUM", sizeof(fp) == 8 ? 1 : 0));
  }
  void set_ok() {  // (also after compose_linears changed the irreps and paths)
    ls_ok = nw_ok = true;
    sum_fwd = sum_bwd = false;
    for (const Irreps* ir : {&ir_in, &ir_out})
      for (const auto& B : ir->b) ls_ok = ls_ok && B.mul % lsm::VW == 0;
    for (size_t b = 0; b < std::max(ir_in.b.size(), ir_out.b.size()); ++b) {  // paths per block within one launch
      int ni = 0, no = 0;
      for (const auto& pq : paths) ni += pq.first == int(b), no += pq.second == int(b);
      nw_ok = nw_ok && ni <= lsm::MAXTERM && no <= lsm::MAXTERM;
      sum_bwd = sum_bwd || ni > 1;
      sum_fwd = sum_fwd || no > 1;
    }
    ls_ok = ls_ok && nw_ok;
  }
  // Mixed precision (E.mixed, #746): the kernel of this linear above the small-row limit, chosen at preparation:
  // 0 none (not mixed: the fp32 choices below), 1 split-fp16 (k_lin_mx), 2 3xTF32 (k_lin_tc2), 3 no tensor cores
  // (k_lin_simt). TM_MX_LIN (tuning and error attribution): one letter per linear in op order (TM_DEBUG lists
  // them), h 1, t 2, s 3; linears past its end take its last letter.
  bool mid_linear = false;
  bool sm100_projection = false;
  int mx_kind = 0;
  DBuf<uint16_t> mx_w[2];             // fp16 weight halves per direction (forward W^T, backward W): [blocks][cols][K]
  std::vector<int64_t> mx_off;        // per path: its first block's offset (halves); the low halves mx_hoff later
  std::vector<std::vector<int>> mx_sh;  // [path][block]: the block's scale exponent
  int64_t mx_hoff = 0;
  bool mx_ref = false;  // plain fp32: scalars with lsm::Seg::ref, the rests of their weights 2 mx_hoff after the high halves
  const float* rest_of(size_t k, int64_t n) const {
    return k < W_rest.size() && W_rest[k].size() == size_t(n) ? W_rest[k].data() : nullptr;
  }
  // the halves that these take, nb blocks of weights for each path: up to the last path of scalars
  int64_t rest_halves(int64_t nb) const {
    int64_t end = 0;
    for (size_t k = 0; mx_ref && k < paths.size(); ++k) {
      const auto &in = ir_in.b[size_t(paths[k].first)], &out = ir_out.b[size_t(paths[k].second)];
      if (!in.l) end = std::max(end, mx_off[k] + nb * in.mul * out.mul);
    }
    return end;
  }
  int mx_bn = 0;  // TM_MX_BN: k_lin_mx's output columns per CTA (64, 128; 0: by the graph's size)
  static uint16_t mx_half(float f) {  // float -> fp16 bits, round to nearest even (no overflow: |f| < 2^15 here)
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u, ax = x & 0x7fffffffu;
    if (ax < 0x33000001u) return uint16_t(sign);  // below half the smallest subnormal (2^-25 ties to 0)
    const int e = int(ax >> 23);
    const uint32_t m = (ax & 0x7fffffu) | 0x800000u;
    if (e < 113) {  // an fp16 subnormal: m 2^(e - 150) in units of 2^-24
      const int sh = 126 - e;
      uint32_t r = m >> sh;
      const uint32_t rem = m & ((1u << sh) - 1), hf = 1u << (sh - 1);
      if (rem > hf || (rem == hf && (r & 1u))) ++r;
      return uint16_t(sign | r);
    }
    uint32_t r = (uint32_t(e - 112) << 10) | ((m >> 13) & 0x3ffu);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;  // (a carry moves into the exponent)
    return uint16_t(sign | r);
  }
  static float mx_float(uint16_t h) {
    const int e = (h >> 10) & 0x1f, m = h & 0x3ff;
    const float v = e ? std::ldexp(float(m | 0x400), e - 25) : std::ldexp(float(m), -24);
    return (h & 0x8000u) ? -v : v;
  }
  void prepare(CudaEngineImpl& E) override {
    // Turing has no TF32, FP64 MMA or asynchronous shared-memory loads.
    // Keep the original cuBLAS weights even if a tuning flag forces a fast path.
    if (E.blas_linears) return;
    linear_sm100 = !E.mixed && E.sm100;
    if (sizeof(fp) == 8 && linear_sm100 && !std::getenv("TM_LIN_BIG_N")) big_max_n = 32768;
    prepare_wt(E);  // TM_LIN_WT
    prepare_tc5(E);
    mx_kind = 0;  // mixed precision: this linear's kernel and weights
    // Automatic small-row specialisations on SM100. Keep explicit tuning
    // overrides on the general path, including for the mixed crossover.
    const bool auto_linear = mx_tc < 0 && ls_mode < 0 && !std::getenv("TM_LIN_SMALL_N") &&
                             !std::getenv("TM_MX_LIN") && !std::getenv("TM_LIN_SMALL_SK") && ls_db < 0 &&
                             !std::getenv("TM_LIN_SMALL_RM") && !std::getenv("TM_LIN_SMALL_CTA") &&
                             !std::getenv("TM_LIN_SMALL_KCD");
    mid_linear = ls_ok && auto_linear && E.sm100;
    // For the shared scalar/vector projection, half splitting can amplify
    // force errors on mixed-species graphs. Keep both weight layouts so a
    // subsequent call with a different graph can return to the old kernel.
    sm100_projection = mid_linear && E.mixed && E.opt.spline && !per_elem && !fp32_exact &&
        !fold && !fold_hook && bias.empty() && paths.size() == 2 &&
        paths[0] == std::make_pair(0, 0) && paths[1] == std::make_pair(1, 1) &&
        ir_in.b.size() == 2 && ir_out.b.size() == 2 && auto_mx_basis() &&
        env_on("TM_SM100_MIXED_PROJECTION");
    if (sm100_projection)
      for (const auto* ir : {&ir_in, &ir_out})
        sm100_projection &= ir->b[0].l == 0 && ir->b[0].mul == 128 &&
                            ir->b[1].l == 1 && ir->b[1].mul == 128;
    // On A100 the earlier crossover applies only in mixed precision. Plain
    // fp32 keeps its usual cutoff and can specialise complete 128-column tiles.
    const bool sm80_auto = sizeof(fp) == 4 && auto_linear && conv_atomic_on() &&
                 !std::getenv("TM_CONV_ATOMIC") && !std::getenv("TM_LIN_SMALL") &&
                 !std::getenv("TM_LIN_SMALL_DB") && !std::getenv("TM_LIN_NARROW") &&
                 !std::getenv("TM_LIN_WT") && !linear_tc_override() && !std::getenv("TM_LIN_TC_CHAIN") &&
                 !std::getenv("TM_LIN_TC2") && !std::getenv("TM_LIN_TC2_N") && !std::getenv("TM_LIN_BIG") &&
                 !std::getenv("TM_LIN_BIG_BN") && !std::getenv("TM_LIN_BIG_N") && !std::getenv("TM_LIN_BIG_SUM") &&
                 !std::getenv("TM_MX_BN") && !std::getenv("TM_MX_FIX") && !std::getenv("TM_MX_K32") &&
                 E.sm80;
    sm80_mixed = sm80_auto && E.mixed;
    sm80_full = sm80_auto && !E.mixed;
    // Recompute after fusion on every prepare. Keep the embedding and
    // exact readout out of the compensated product even at large N.
    sm80_density_tc = sm80_full && ls_ok && !fp32_exact && auto_mx_basis();
    if (sm80_density_tc) {
      for (const Irreps* ir : {&ir_in, &ir_out})
        for (const auto& b : ir->b) sm80_density_tc &= b.mul == 128;
      bool density = false;
      for (const auto& op : E.ops) {
        if (radial_exact(*op) || (op->tag == "embed" && op->out == in[0])) {
          sm80_density_tc = false;
          break;
        }
        const auto* linear = dynamic_cast<const CLinear*>(op.get());
        if (linear && linear->fold) density = true;
      }
      sm80_density_tc &= density;
    }
    // On B200 these products still have too few rows for the large tiles
    // at 1,024 atoms. Preserve the deterministic reduction and overrides.
    if (mid_linear && linear_sm100 && sizeof(fp) == 4 && big_mode < 0 &&
        !std::getenv("TM_LIN_BIG_BN") && !std::getenv("TM_LIN_BIG_N") &&
        !std::getenv("TM_LIN_BIG_SUM") && conv_atomic_on()) {
      bool fixed = true;
      for (const Irreps* ir : {&ir_in, &ir_out})
        for (const auto& b : ir->b) fixed &= b.mul == 128;
      ls_max_n = fixed ? 1024 : 768;
      // Keep the SM100 fp32 products on SIMT through 32k rows. This
      // avoids the first large SGEMM loading a new library kernel.
      big_max_n = 32768;
    }
    if (sizeof(fp) != 4 || !ls_ok) return;
    if (!E.mixed && (!split_linears(E, split_mode) || !auto_linear || E.tf32 || fp32_exact ||
                     big_mode >= 0 || std::getenv("TM_LIN_BIG_BN") || std::getenv("TM_LIN_BIG_N") ||
                     std::getenv("TM_LIN_BIG_SUM") || std::getenv("TM_MX_BN") || std::getenv("TM_MX_FIX") ||
                     std::getenv("TM_MX_K32"))) return;
    // The fused readout always needs fp32 arithmetic. For its single
    // narrow output block the small-row FMA kernel avoids the only
    // remaining SGEMM on these mixed graphs, including its cold setup.
    if (mid_linear && fp32_exact && conv_atomic_on() && paths.size() == 1 &&
        ir_out.b.size() == 1 && ir_out.b[0].mul == 20 && big_mode < 0 &&
        !std::getenv("TM_LIN_BIG_N") && !std::getenv("TM_LIN_BIG_BN") &&
        !std::getenv("TM_LIN_BIG_SUM"))
      ls_max_n = 32768;
    int index = 0;  // this linear's position among the linears
    for (const auto& op : E.ops) {
      if (op.get() == this) break;
      if (dynamic_cast<const CLinear*>(op.get())) ++index;
    }
    static const std::string kinds = [] {
      const char* v = std::getenv("TM_MX_LIN");
      return std::string(v && *v ? v : "h");
    }();
    const char c = kinds[std::min(size_t(index), kinds.size() - 1)];
    mx_kind = c == 't' ? 2 : c == 's' || mx_tc == 0 ? 3 : 1;  // (TM_LIN_TC=0 set: no tensor cores)
    // a linear of the species embedding: its rows are per-element constants, so a tensor-core product would make the
    // same rounding error on every atom of an element, and it would not average out (MACE-MPA-0 BaTiO3 energy error
    // 2.3e-7 -> 4.8e-8 eV/atom without). Unless TM_MX_LIN names it: the float32 kernels.
    if (!std::getenv("TM_MX_LIN"))
      for (const auto& op : E.ops)
        if (op->out == in[0] && op->tag == "embed") mx_kind = 3;
    for (const Irreps* ir : {&ir_in, &ir_out})
      for (const auto& B : ir->b)
        if (B.mul % (E.mixed ? 8 : lsm::MXK))  // (k_lin_mx loads its weights 8 halves at a time)
          mx_kind = mx_kind == 1 ? 3 : mx_kind;
    if (!E.mixed && mx_kind != 1) {  // retain normal fp32 dispatch for embeddings and non-aligned channels
      mx_kind = 0;
      return;
    }
    mx_ref = !E.mixed;
    mx_bn = int(env_int("TM_MX_BN", 0));
    int optin = 0;  // (the 128-column tile takes 80 KB of shared memory: devices with less take the 64-column one)
    CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, E.device));
    if (optin < lsm::mx_smem<128>() + lsm::MXREF) mx_bn = 64;
    // A shared matrix is a single block of weights. Packing it here also
    // avoids copying the original weights back for each non-element path.
    if (mx_kind == 1 && E.sm100 && E.n_elements >= 8 && !paths.empty()) {
      const int nb = per_elem ? E.n_elements : 1;
      mx_off.assign(paths.size(), 0);
      mx_hoff = 0;
      for (size_t k = 0; k < paths.size(); ++k) {
        mx_off[k] = mx_hoff;
        mx_hoff += int64_t(nb) * ir_in.b[size_t(paths[k].first)].mul * ir_out.b[size_t(paths[k].second)].mul;
      }
      mx_w[0].ensure_exact(size_t(2 * mx_hoff + rest_halves(nb)));
      mx_w[1].ensure_exact(size_t(2 * mx_hoff + rest_halves(nb)));
      DBuf<int> shifts;
      shifts.ensure_exact(nb * paths.size());
      std::vector<DBuf<float>> w2(paths.size());
      mx_sh.assign(paths.size(), std::vector<int>(nb));
      for (size_t k = 0; k < paths.size(); ++k) {
        const int ki = ir_in.b[size_t(paths[k].first)].mul, ko = ir_out.b[size_t(paths[k].second)].mul;
        const bool rest = mx_ref && !ir_in.b[size_t(paths[k].first)].l;
        const int64_t n = int64_t(nb) * ki * ko;
        if (rest && rest_of(k, n)) w2[k].upload(rest_of(k, n), size_t(n));
        k_mx_elem_pack<<<nb, 256, 0, E.stream>>>(reinterpret_cast<const float*>(W[k].p), ki, ko, mx_hoff,
            mx_w[0].p + mx_off[k], mx_w[1].p + mx_off[k], shifts.p + k * nb, rest, w2[k].p);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(mx_sh[k].data(), shifts.p + k * nb, nb * sizeof(int), cudaMemcpyDeviceToHost, E.stream));
      }
      CK(cudaStreamSynchronize(E.stream));
    } else if (mx_kind == 1) {
      const int64_t nb = per_elem ? E.n_elements : 1;
      std::vector<std::vector<float>> wv(paths.size());
      int64_t total = 0;
      mx_off.assign(paths.size(), 0);
      for (size_t k = 0; k < paths.size(); ++k) {
        const int64_t blk = int64_t(ir_in.b[size_t(paths[k].first)].mul) * ir_out.b[size_t(paths[k].second)].mul;
        wv[k].resize(size_t(nb * blk));
        CK(cudaMemcpy(wv[k].data(), W[k].p, wv[k].size() * sizeof(float), cudaMemcpyDeviceToHost));
        mx_off[k] = total;
        total += nb * blk;
      }
      mx_hoff = total;
      std::vector<uint16_t> hf(size_t(2 * total + rest_halves(nb))), hb(hf.size());
      mx_sh.assign(paths.size(), {});
      for (size_t k = 0; k < paths.size(); ++k) {
        const int ki = ir_in.b[size_t(paths[k].first)].mul, ko = ir_out.b[size_t(paths[k].second)].mul;
        const int64_t blk = int64_t(ki) * ko;
        const bool rest = mx_ref && !ir_in.b[size_t(paths[k].first)].l;
        const float* w2 = rest ? rest_of(k, nb * blk) : nullptr;
        for (int64_t e = 0; e < nb; ++e) {
          const float* w = wv[k].data() + e * blk;
          double m = 0;
          for (int64_t i = 0; i < blk; ++i) m = std::max(m, std::abs(double(w[i])));
          int ex = 0;
          if (m > 0) std::frexp(m, &ex);  // m in [2^(ex-1), 2^ex)
          const int sh = m > 0 ? std::clamp(15 - ex, -20, 25) : 0;
          mx_sh[k].push_back(sh);
          for (int i = 0; i < ki; ++i)
            for (int o = 0; o < ko; ++o) {
              const float v = std::ldexp(w[int64_t(i) * ko + o], sh);  // exact (a power of two, no overflow)
              const uint16_t h = mx_half(v), l = mx_half(v - mx_float(h));
              const int64_t base = mx_off[k] + e * blk;
              hf[size_t(base + int64_t(o) * ki + i)] = h;  // forward: [ko][ki] (k = input channel contiguous)
              hf[size_t(total + base + int64_t(o) * ki + i)] = l;
              hb[size_t(base + int64_t(i) * ko + o)] = h;  // backward: [ki][ko] (k = output channel contiguous)
              hb[size_t(total + base + int64_t(i) * ko + o)] = l;
              if (rest)
                hf[size_t(2 * total + base + int64_t(o) * ki + i)] = hb[size_t(2 * total + base + int64_t(i) * ko + o)] =
                    mx_half(v - mx_float(h) - mx_float(l) +
                            (w2 ? std::ldexp(w2[e * blk + int64_t(i) * ko + o], sh) : 0.f));
            }
        }
      }
      mx_w[0].upload(hf.data(), hf.size());
      mx_w[1].upload(hb.data(), hb.size());
    }
    if (env_flag("TM_DEBUG")) {
      std::string io;
      for (const auto& B : ir_in.b) io += std::to_string(B.mul) + "x" + std::to_string(B.l) + " ";
      io += "->";
      for (const auto& B : ir_out.b) io += " " + std::to_string(B.mul) + "x" + std::to_string(B.l);
      fprintf(stderr, "mixed linear %d (%s%s, %zu paths, %s): %s\n", index, tag.c_str(), per_elem ? ", per element" : "",
              paths.size(), io.c_str(),
              fp32_exact ? "fp32 exact" : mx_kind == 1 ? "split-fp16" : mx_kind == 2 ? "3xTF32" : "no tensor cores");
    }
  }
  // Small-row path (TM_LIN_SMALL, k_lin_small). TM_LIN_SMALL=0 off, 1 forced; default: while the whole graph has
  // at most TM_LIN_SMALL_N nodes (E.g.N, so tiles and checkpoint replays take the same path as an untiled call)
  bool ls_ok = false;
  int ls_mode = -1;
  int64_t ls_max_n = 768;
  int ls_cta = 2;  // CTAs per SM the k split aims for (TM_LIN_SMALL_CTA)
  int ls_kcd = 2;  // K chunk divisor (TM_LIN_SMALL_KCD)
  int ls_rm = 4;   // rows per thread, fp32 (TM_LIN_SMALL_RM)
  int ls_sk = -1;  // K chunk divisor with one k group (TM_LIN_SMALL_SK; -1 default)
  int ls_db = -1;  // two shared-memory stages with it (TM_LIN_SMALL_DB; -1 default)
  int tc_chain = 1;  // TM_LIN_TC_CHAIN: k8 steps per rounded fp32 add (1, 2, 4)
  // TM_LIN_TC (fp32): 0 (the default since #747), the linears without TF32 (k_lin_small, k_lin_simt, cuBLAS SGEMM);
  // 1, the 3xTF32 tensor-core kernels above the small-row limit (the default before; 4-8% faster per call from 4096
  // atoms, but their truncating MMA sums give MACE-MP-0 ~4x the energy and ~2x the stress error against fp64 there);
  // 2, forced at any size
  int tc_mode = 0;
  // mixed precision (#746) reads TM_LIN_TC as set, not plain fp32's default: tensor cores on unless it is 0, and 1
  // takes them on small graphs too (-1: unset). Mixed keeps its tensor cores whatever plain fp32's default is.
  int mx_tc = -1;
  int tc2_mode = -1;      // TM_LIN_TC2: 0 the 64 x 64 tile kernel, 1 forced 128 x 64; default from tc2_min_n nodes
  int64_t tc2_min_n = 0;  // TM_LIN_TC2_N
  // TM_LIN_BIG (#763): the large-tile kernels without TF32 (k_lin_dmma in fp64, k_lin_simt in fp32 with TM_LIN_TC=0)
  // take the graphs above the small-row limit, which ran one cuBLAS GEMM per path and element range: 0 off (cuBLAS),
  // 1 forced at any size, default from TM_LIN_SMALL_N to TM_LIN_BIG_N nodes (32768 in fp64 on SM100,
  // otherwise 16384: on A100 they are ~10% faster
  // than the GEMMs at 4096 atoms, as fast at 20480 and up to 4% slower at 32768, where cuBLAS keeps them).
  // TM_LIN_BIG_BN: their output columns per CTA (64, the default, faster in both precisions on A100; or 128)
  // TM_LIN_BIG_SUM (#764; 0 off, 1 on; default on in fp64): above TM_LIN_BIG_N too, a direction in which some block
  // sums more than one path (the second layer's message linear forward: ten paths into four output blocks) takes the
  // large-tile kernel, which sums the paths in one pass as symmetrix's one GEMM per l over the stacked blocks, where
  // cuBLAS reads and writes the output once per path; a direction with one path per block (that linear's backward)
  // keeps cuBLAS there. (fp32 with TM_LIN_TC=0: as fast as the GEMMs at 32,768 atoms on an A100 and a ~10% larger
  // force error against fp64, its longer fp32 sums: off by default)
  int big_mode = -1, big_bn = 0, big_sum = 1;
  bool linear_sm100 = false;
  bool sm80_mixed = false, sm80_full = false;
  // Keep the established small-row arithmetic on dense graphs. The
  // earlier mixed crossover amplified energy errors in compressed cells.
  static bool early_mixed(const CudaEngineImpl& E) {
    return E.live() <= 64 * E.g.N;
  }
  // Use the fixed 128-column FMA loop with row masks on short mixed
  // graphs. Keep the general kernel for other channel layouts and views.
  bool short_linear(const CudaEngineImpl& E) const {
    static const bool enabled = env_on("TM_SM80_SHORT_LINEAR");
    if (!enabled || !sm80_mixed || !E.mixed || !ls_ok || fp32_exact || mx_kind != 1 ||
        E.g.N < 64 || E.g.N >= 256 || !E.single_schedules() || E.gv.N != E.g.N || E.gv.n0 ||
        E.halo.on || E.alch || E.repeated_weights || E.active_tile_rows || E.geo_tiled || E.checkpoint ||
        E.live() < 32 * E.g.N || E.live() > 128 * E.g.N || !auto_mx_basis()) return false;
    for (const Irreps* ir : {&ir_in, &ir_out})
      for (const auto& b : ir->b)
        if (b.mul != 128) return false;
    return true;
  }
  bool small_rows(const CudaEngineImpl& E) const {
    constexpr int64_t sm80_mixed_min_rows = 256;
    // Halo, replay and tiling state can change after model preparation.
    return E.g.N <= ls_max_n && !(sm80_mixed && E.g.N >= sm80_mixed_min_rows && early_mixed(E) &&
                                 !E.halo.on &&
                                 !E.alch && !E.repeated_weights && !E.active_tile_rows && !E.checkpoint);
  }
  int64_t big_max_n = 16384;  // 32768 on SM100 in fp64
  bool sum_fwd = false, sum_bwd = false;  // (set_ok) some output (input) block is written by more than one path
  bool sm80_density_tc = false;
  // Recheck graph properties on each call, including transitions to a
  // tiled schedule. The same choice determines both the grid and kernel.
  bool big(const CudaEngineImpl& E) const {
    if (sm80_density_tc && E.g.N >= 4096 && E.g.N <= 65536 && E.single_schedules() &&
        E.present.size() == 1 && E.live() >= 32 * E.g.N && E.live() <= 64 * E.g.N && split_rows(E))
      return false;
    return sizeof(fp) == 8 || tc_mode == 0;
  }
  // A prepared split weight does not force its use. Keep the normal
  // small-row and SIMT schedules whenever this call is ineligible.
  bool split_rows(const CudaEngineImpl& E) const {
    return !E.tf32 && E.g.N > 1024 && !small_rows(E) && !E.halo.on && !E.alch &&
           !E.repeated_weights && !E.active_tile_rows && !E.checkpoint;
  }
  // A moderate amount of padding can put ordinary graphs above the
  // early crossover. Guard the two passes separately: a dense forward
  // through 768 atoms stays on the original small-row kernel. Above
  // 768 the linear already uses tensor cores, but the high and low
  // products need separate sums on compressed systems.
  bool medium_mixed_rows(const CudaEngineImpl& E) const {
    return mid_linear && (E.g.N >= 512 ||
           (E.g.N >= 2LL * E.n_sm && E.single_schedules() && E.present.size() == 3 &&
            E.live() > 64 * E.g.N && E.live() <= 80 * E.g.N));
  }
  bool padded_mixed(const CudaEngineImpl& E, bool bwd) const {
    return mx_kind == 1 && E.mixed && (sm80_mixed || (medium_mixed_rows(E) && conv_atomic_on())) &&
           E.g.N >= 256 && E.g.N <= 1024 && E.live() > 64 * E.g.N &&
           E.live() <= (bwd || E.g.N > 768 ? 128 : 80) * E.g.N &&
           !E.halo.on && !E.alch && !E.repeated_weights && !E.active_tile_rows && !E.checkpoint;
  }
  // The reverse pass has ten independent output blocks. Its grid fills
  // earlier than the four sums in the forward pass.
  bool short_message(const CudaEngineImpl& E, bool bwd) const {
    if (!sm80_mixed || mx_kind != 1 || fp32_exact || per_elem || !ls_ok || !sum_fwd || sum_bwd ||
        E.g.N < (bwd ? 192 : 2 * E.n_sm) || E.g.N >= 256 || paths.size() != 10 ||
        ir_in.b.size() != 10 || ir_out.b.size() != 4 || ir_in.dim != 40 * 128 || ir_out.dim != 16 * 128 ||
        !sm80_short_products(E)) return false;
    for (const Irreps* ir : {&ir_in, &ir_out})
      for (const auto& b : ir->b)
        if (b.mul != 128) return false;
    return true;
  }
  bool use_tc(const CudaEngineImpl& E, const void* x, const void* y, bool bwd = false) const {
    if (E.blas_linears) return false;
    if (!ls_ok || ((uintptr_t(x) | uintptr_t(y)) & 15)) return false;
    if (tc5_w[bwd ? 1 : 0].p && tc5_on(E)) return true;
    if (mx_kind && !E.mixed && split_rows(E)) return true;
    if (mx_kind && E.mixed) {
      return !fp32_exact && (mx_tc >= 1 || !small_rows(E) || short_message(E, bwd) || padded_mixed(E, bwd) ||
                             (mid_linear && E.g.N >= 512 && early_mixed(E)));
    }
    if (big(E))
      return big_mode != 0 && (big_mode == 1 || (E.g.N > ls_max_n && (E.g.N <= big_max_n ||
                                                                       (big_sum && (bwd ? sum_bwd : sum_fwd)))));
    if (fp32_exact) return false;  // (TF32 below: the big kernels above run without it)
    return tc_mode == 2 || E.g.N > ls_max_n;
  }
  bool tc2_on(const CudaEngineImpl& E) const {  // the TF32 path takes the 128 x 64 kernel (the large-tile ones: like it,
    if (big(E) || mx_kind) return true;          // they scale the rows of a folded node_div's dE/dy as they read them)
    return tc_chain == 1 && tc2_mode != 0 && (tc2_mode == 1 || E.g.N >= tc2_min_n);
  }
  bool use_small(const CudaEngineImpl& E, const void* x, const void* y) const {
    if (E.blas_linears) return false;
    if (!ls_ok || ls_mode == 0 || ((uintptr_t(x) | uintptr_t(y)) & 15)) return false;
    return ls_mode == 1 || small_rows(E);
  }
  // TM_LIN_NARROW: linears the small-row kernel cannot take for their multiplicities (the readouts' 1x0e), on
  // the graphs it would take: 0 off (cuBLAS), 1 any size, default up to TM_LIN_SMALL_N nodes
  bool nw_ok = false;
  int nw_mode = -1;
  bool use_narrow(const CudaEngineImpl& E) const {
    if (E.blas_linears) return false;
    if (ls_ok || !nw_ok || nw_mode == 0 || ls_mode == 0) return false;
    return nw_mode == 1 || small_rows(E);
  }
  // one segment per output block (forward) or input block (backward) and element range, its terms the paths into it
  // rs (forward, not narrow): the outputs of node n times 1 / (a rho_n + b) of the folded node_div (rho = rs)
  // win: only its rows. The convolution's side (x in the forward, y in the backward) holds no others.
  void run_small(CudaEngineImpl& E, bool bwd, const fp* x, fp* y, bool accumulate, bool tc = false,
                 bool narrow = false, const fp* rs = nullptr, CLinear* extra = nullptr, const Window* win = nullptr) {
    const int64_t N = E.gv.N;
    const Layout part = win ? Layout{win->r1 - win->r0, win->r0} : Layout{N, 0}, other = far_side(E, part);
    const Layout &lx = bwd ? other : part, &ly = bwd ? part : other;
    std::vector<std::pair<int64_t, int64_t>> rng;  // node ranges and their element
    std::vector<int> rel;
    if (!per_elem && !(ebias.p && !bwd)) {
      rng.push_back({0, N});
      rel.push_back(0);
    } else {  // (a per-element bias: segments per element range too, with the shared weights)
      const auto& ep = E.gv.elem_ptr_h;  // range e holds element e % n_elements (ghost ranges follow)
      for (size_t e = 0; e + 1 < ep.size(); ++e)
        if (ep[e + 1] > ep[e]) {
          rng.push_back({ep[e], ep[e + 1]});
          rel.push_back(int(e % size_t(E.n_elements)));
        }
    }
    if (win)
      for (auto& r : rng) r = {std::max(r.first, win->r0), std::min(r.second, win->r1)};
    const auto& ep = E.gv.elem_ptr_h;
    const int element = extra ? int(std::upper_bound(ep.begin(), ep.end(), int64_t(0)) - ep.begin()) - 1 : 0;
    lsm::Args A{};
    A.trans = bwd ? 1 : 0;
    A.acc = accumulate ? 1 : 0;
    // Check the live graph, not the padded edge count or the layer index.
    // split_rows excludes small graphs (through 1024), halos and tiles.
    const bool compensate = sm100_projection && tc && mx_kind == 1 && E.mixed &&
        E.single_schedules() && E.gv.N == E.g.N && !E.gv.n0 && !E.geo_tiled && split_rows(E) &&
        std::any_of(ep.begin(), ep.end(), [N](int64_t offset) { return offset > 0 && offset < N; });
    const int mk = compensate ? 2 : (tc && mx_kind && (E.mixed || split_rows(E)) ? mx_kind : 0);
    const bool mx = mk == 1;                  // k_lin_mx
    const bool bg = tc && !mx && (mk ? mk == 3 : big(E));  // k_lin_dmma / k_lin_simt
    // (TM_LIN_WT; never k_lin_mx: bg and !tc are both false there)
    const bool use_wt = bwd && !narrow && (bg || !tc) && Wt.size() == W.size();
    A.wt = use_wt ? 1 : 0;
    const bool tc2 = tc && !mx && !bg && tc2_on(E);       // the 128 x 64 kernel
    const int bbn = big_bn == 128 ? 128 : 64;
    const int bbm = sizeof(fp) == 8 ? lsm::DM : lsm::SM_;
    int mbn = mx_bn == 64 || mx_bn == 128 ? mx_bn : 128;  // k_lin_mx's columns per CTA
    if (mx && mx_bn != 64 && mx_bn != 128) {  // default: 128 while that fills two CTAs per SM (from E.g.N, like the rows)
      int64_t c128 = 0;
      for (const auto& B : (bwd ? ir_in : ir_out).b) c128 += (E.g.N * (2 * B.l + 1) + 127) / 128 * ((B.mul + 127) / 128);
      mbn = c128 >= 2 * int64_t(E.n_sm) ? 128 : 64;
    }
    if (mx) A.hoff = mx_hoff, A.fix = mx_fix();
    if (rs && (bwd ? tc2 || bg || mx : !narrow && !accumulate)) {
      A.scale = 1;
      A.sa = fold->a;
      A.sb = fold->b;
    }
    // k groups: the most (up to 4) keeping the whole graph's CTAs within ls_cta per SM (from E.g.N, like the rows)
    int64_t c32 = 0;
    const Irreps& ir_c = bwd ? ir_in : ir_out;
    for (const auto& B : ir_c.b) c32 += (E.g.N * (2 * B.l + 1) + 31) / 32 * ((B.mul + lsm::TN - 1) / lsm::TN);
    int ks = 1;
    int rm = sizeof(fp) == 4 && ls_rm == 4 ? 4 : 2;  // rows per thread (fp32 register tile)
    auto pick_ks = [&] {
      ks = 1;
      while (ks < 4 && c32 * ks * 2 / rm <= int64_t(E.n_sm) * ls_cta) ks *= 2;
    };
    pick_ks();
    // a graph too small to fill the GPU even with 4 k groups (tiny channel counts): the 2-row tile has twice the CTAs
    if (rm == 4 && ks == 4 && c32 * ks * 2 / rm * 2 <= int64_t(E.n_sm) * ls_cta) {
      rm = 2;
      pick_ks();
    }
    const int kcd = rm == 4 ? 2 : ls_kcd;  // (the 4-row tile needs the half chunk to fit shared memory)
    const int tm = 16 * rm / ks;
    int ncta = 0, nterm = 0;
    int64_t nout = 0;  // narrow: outputs so far (a segment's first output in cta0)
    int kmax = 0;
    auto flush = [&]() {
      if (narrow && A.nseg && nout) {
        if (kmax >= 32)
          k_lin_narrow<32><<<unsigned((nout * 32 + 127) / 128), 128, 0, E.stream>>>(A, nout);
        else
          k_lin_narrow<1><<<unsigned((nout + 127) / 128), 128, 0, E.stream>>>(A, nout);
        A.nseg = 0;
        nout = 0;
        nterm = 0;
        kmax = 0;
        return;
      }
      const bool scf = A.scale && !A.trans, scb = A.scale && A.trans;  // (a folded node_div; scb: tc2 and big only)
      if (A.nseg && ncta && mx) {
        const int sc = scb ? 2 : scf ? 1 : 0;
        auto select = [&](auto steps, auto full) {
          constexpr int K = decltype(steps)::value;
          constexpr bool F = decltype(full)::value;
          return mbn == 128 ? (sc == 2 ? k_lin_mx<128, 2, K, F> : sc ? k_lin_mx<128, 1, K, F> : k_lin_mx<128, 0, K, F>)
                            : (sc == 2 ? k_lin_mx<64, 2, K, F> : sc ? k_lin_mx<64, 1, K, F> : k_lin_mx<64, 0, K, F>);
        };
        auto kf = mx_full(A, nterm) ? select(std::integral_constant<int, 2>{}, std::true_type{})
                  : mx_k32() ? select(std::integral_constant<int, 2>{}, std::false_type{})
                             : select(std::integral_constant<int, 1>{}, std::false_type{});
        // On SM80 a warp can consume all 64 output columns of a small tile.
        // The two half-width warps would scale and split the same input twice.
        const bool message = short_message(E, bwd);
        if (message && env_flag("TM_DEBUG"))
          fprintf(stderr, "SM80 short mixed message, N=%lld, bwd=%d\n", (long long)E.g.N, int(bwd));
        const bool ampere_mx = sm80_mixed && (E.g.N >= 256 || message) && E.g.N <= 768 &&
                               (early_mixed(E) || (bwd && E.live() <= 128 * E.g.N)) &&
                               !E.halo.on &&
                               !E.alch && !E.repeated_weights && !E.active_tile_rows && !E.checkpoint;
        // When the graph already fills two CTAs per SM at 128 columns,
        // specialise complete 128x128 channel blocks without changing the
        // tile width, the treatment of partial row tiles or the K32 sum.
        const bool wide_mx = mid_linear && !mx_bn && mbn == 128;
        bool half_rows = false;
        const bool small_mx = (mid_linear || ampere_mx) && mbn == 64 && E.g.N <= 1024;
        // Reuse each scaled activation across all 128 output columns on SM80.
        const bool rolled_mx = sm80_mixed && !mx_bn && mbn == 128 && E.g.N >= 1536 &&
                               !E.halo.on && !E.alch && !E.repeated_weights && !E.active_tile_rows &&
                               !E.checkpoint && auto_mx_basis();
        const bool separate = !bwd && (message || padded_mixed(E, false)) && mx_full(A, nterm);
        bool fixed = true, single = true;
        const bool precise = !E.mixed;
        for (int i = 0; i < A.nseg; ++i) {
          fixed &= A.s[i].cols == 128;
          single &= A.s[i].nt == 1;
        }
        for (int i = 0; i < nterm; ++i) fixed &= A.t[i].K == 128;
        const bool short_tile = fixed && small_mx && sc == 0 && E.mixed && !mx_bn &&
                                medium_mixed_rows(E) && E.g.N <= 768 && !E.halo.on && !E.alch &&
                                !E.repeated_weights && !E.active_tile_rows && !E.checkpoint;
        // On A100 a four-warp tile exposes more parallel work for the
        // four message sums. Keep both the existing K32 correction
        // and the linear's density scale whenever it owns that scale.
        const bool short_sum = ampere_mx && fixed && mbn == 64 && !mx_bn && !per_elem && !fp32_exact &&
                               !bwd && !single && sum_fwd && !sum_bwd && paths.size() == 10 && nterm == 10 &&
                               A.nseg == 4 && ir_in.dim == 40 * 128 && ir_out.dim == 16 * 128 &&
                               E.g.N >= 224 && sm80_short_products(E) && mx_full(A, nterm);
        if (extra) {
          half_rows = true;
          kf = bwd ? k_lin_mx<64, 0, 2, true, 128, 128, false, true, false, false, false, 64, lsm::MxReadout::Backward>
                   : k_lin_mx<64, 0, 2, true, 128, 128, false, true, false, false, false, 64, lsm::MxReadout::Forward>;
          if (env_flag("TM_DEBUG"))
            fprintf(stderr, "SM80 mixed siblings, N=%lld, bwd=%d, ks=%d\n", (long long)N, int(bwd), ks);
        } else if (short_sum) {
          half_rows = true;
          auto forward = [&](auto scale) {
            constexpr int S = decltype(scale)::value;
            return separate ? k_lin_mx<64, S, 2, true, 128, 128, true, true, false, true, false, 64>
                            : k_lin_mx<64, S, 2, true, 128, 128, true, true, false, false, false, 64>;
          };
          kf = scf ? forward(std::true_type{}) : forward(std::false_type{});
          if (env_flag("TM_DEBUG"))
            fprintf(stderr, "SM80 mixed message tile, N=%lld, scale=%d\n", (long long)N, sc);
        } else if (precise) {  // split fp32: full chunks only (prepare)
          auto split = [&](auto columns) {
            constexpr int BN = decltype(columns)::value;
            return sc == 2 ? k_lin_mx<BN, 2, 2, true, 0, 0, false, false, false, 2>
                   : sc    ? k_lin_mx<BN, 1, 2, true, 0, 0, false, false, false, 2>
                           : k_lin_mx<BN, 0, 2, true, 0, 0, false, false, false, 2>;
          };
          if (fixed && mbn == 128 && sc == 0)
            kf = k_lin_mx<128, 0, 2, true, 128, 128, true, false, false, 2>;
          else
            kf = mbn == 128 ? split(std::integral_constant<int, 128>{}) : split(std::integral_constant<int, 64>{});
        } else if (separate && !short_tile) {
          // Sum the two cross terms separately from the leading product.
          // Mixing all three in the K32 accumulator magnifies energy errors.
          if (mbn == 64)
            kf = sc ? k_lin_mx<64, 1, 2, true, 0, 0, false, true, false, true>
                    : k_lin_mx<64, 0, 2, true, 0, 0, false, true, false, true>;
          else
            kf = sc ? k_lin_mx<128, 1, 2, true, 0, 0, false, false, false, true>
                    : k_lin_mx<128, 0, 2, true, 0, 0, false, false, false, true>;
        } else if ((wide_mx || small_mx || rolled_mx) && sc == 0 && mx_full(A, nterm)) {
          if (fixed && rolled_mx)
            kf = k_lin_mx<128, 0, 2, true, 128, 128, true, true>;
          else if (fixed && wide_mx)
            kf = single ? k_lin_mx<128, 0, 2, true, 128, 128> : k_lin_mx<128, 0, 2, true, 128, 128, true>;
          else if (short_tile) {
            // On SM100, four warps per CTA expose more independent work in
            // the early mixed window. Keep two columns of CTAs per segment
            // and the same K32 arithmetic, including on partial row tiles.
            half_rows = true;
            if (separate)
              kf = single ? k_lin_mx<64, 0, 2, true, 128, 128, false, false, false, true, false, 64>
                          : k_lin_mx<64, 0, 2, true, 128, 128, true, false, false, true, false, 64>;
            else
              kf = single ? k_lin_mx<64, 0, 2, true, 128, 128, false, false, false, false, false, 64>
                          : k_lin_mx<64, 0, 2, true, 128, 128, true, false, false, false, false, 64>;
          } else if (fixed && ampere_mx)
            kf = single ? k_lin_mx<64, 0, 2, true, 128, 128, false, true>
                        : k_lin_mx<64, 0, 2, true, 128, 128, true, true>;
          else if (fixed)
            kf = single ? k_lin_mx<64, 0, 2, true, 128, 128> : k_lin_mx<64, 0, 2, true, 128, 128, true>;
        }
        if (half_rows) {
          ncta = 0;
          for (int i = 0; i < A.nseg; ++i) {
            auto& seg = A.s[i];
            seg.cta0 = ncta;
            // The appended FP32 readout is a single column of 8-row tiles.
            ncta += seg.cols == 20 ? (seg.rows + 7) / 8 : 2 * ((seg.rows + 63) / 64);
          }
        }
        const int smem = (half_rows ? lsm::mx_smem<64, 64>()
                                    : mbn == 128 ? lsm::mx_smem<128>() : lsm::mx_smem<64>()) + (precise ? lsm::MXREF : 0);
        CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));  // (above 48 KB)
        kf<<<unsigned(ncta), half_rows ? 128 : 256, size_t(smem), E.stream>>>(A);
      } else if (A.nseg && ncta && bg) {
        const int sc = scb ? 2 : scf ? 1 : 0;
        if constexpr (sizeof(fp) == 8) {
          int smem = lsm::d_smem<128>();
          auto kf = bbn == 128 ? (sc == 2 ? k_lin_dmma<128, 2> : sc ? k_lin_dmma<128, 1> : k_lin_dmma<128, 0>)
                               : dmma_kernel(A, sc, linear_sm100, E.gv.N, smem);
          CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));  // (above 48 KB)
          kf<<<unsigned(ncta), unsigned(2 * bbn), size_t(smem), E.stream>>>(A);
        } else {
          if (tc5_products(E, A)) {
            A.nseg = ncta = nterm = 0;
            return;
          }
          auto kf = bbn == 128 ? (sc == 2 ? k_lin_simt<128, 2> : sc ? k_lin_simt<128, 1> : k_lin_simt<128, 0>)
                               : simt_kernel(A, sc, E);
          kf<<<unsigned(ncta), unsigned(2 * bbn), 0, E.stream>>>(A);
        }
      } else if (A.nseg && ncta && tc && tc2) {
        if (compensate && env_flag("TM_DEBUG"))
          fprintf(stderr, "linear: SM100 mixed projection 3xTF32, N=%lld, backward=%d\n", (long long)E.g.N, int(bwd));
        if (sm80_density_tc && env_flag("TM_DEBUG"))
          fprintf(stderr, "linear: SM80 compensated density, N=%lld, backward=%d\n", (long long)E.g.N, int(bwd));
        constexpr bool F32 = sizeof(fp) == 4;
        auto kf = scb ? k_lin_tc2<F32, 2> : scf ? k_lin_tc2<F32, 1> : k_lin_tc2<F32, 0>;
        CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, lsm::T2_SMEM));  // (above 48 KB; per device)
        kf<<<unsigned(ncta), lsm::T2THREADS, lsm::T2_SMEM, E.stream>>>(A);
      } else if (A.nseg && ncta && tc) {
        auto pick = [&](auto sc) {
          constexpr bool SC = decltype(sc)::value, F32 = sizeof(fp) == 4;
          return tc_chain == 4 ? k_lin_tc<F32, 4, SC> : tc_chain == 2 ? k_lin_tc<F32, 2, SC> : k_lin_tc<F32, 1, SC>;
        };
        auto kf = scf ? pick(std::true_type{}) : pick(std::false_type{});
        kf<<<unsigned(ncta), 128, 0, E.stream>>>(A);
      } else if (A.nseg && ncta) {
        auto pick = [&](auto sc) {
          constexpr bool SC = decltype(sc)::value;
          constexpr int R = sizeof(fp) == 4 ? 4 : 2;
          // TM_LIN_SMALL_SK (#746): with one k group and at least 4 CTAs per SM (the large linears of ~512-atom
          // graphs), K chunks of KC0 / SK (default 4: 32 fp32 / 16 fp64, more resident CTAs per SM; 2 off) and
          // TM_LIN_SMALL_DB (default fp64 only) two shared-memory stages; the same bits as the default chunks
          const int sk = ls_sk >= 0 ? ls_sk : (ncta >= 4 * E.n_sm ? 4 : 2);
          const bool db = ls_db >= 0 ? ls_db != 0 : sizeof(fp) == 8;
          // Check the channel dimensions and final row tile separately
          // across every species segment, including split-K launches.
          const bool fp64_tile = sizeof(fp) == 8 && E.g.N >= 3LL * E.n_sm && ks == 1 && sk == 4;
          const bool fp32_tile = sizeof(fp) == 4 && linear_sm100 && rm == 4;
          const bool ampere = sm80_full && rm == 4 && E.g.N >= 256 && E.g.N <= 768 &&
                              !E.halo.on && !E.alch && !E.repeated_weights && !E.active_tile_rows && !E.checkpoint;
          // A masked final row tile is also profitable on short FP32 graphs.
          // Keep the selected tile height and K partition on both passes.
          static const bool short_rows = env_on("TM_SM80_SHORT_LINEAR");
          const bool masked_fp32 = short_rows && sm80_full && E.g.N >= 64 && E.g.N <= 768 &&
                                   E.single_schedules() && !E.gv.n0 && E.gv.N == E.g.N && !E.halo.on && !E.alch &&
                                   !E.repeated_weights && !E.active_tile_rows && !E.geo_tiled && !E.checkpoint;
          const bool masked = rm == 4 && !extra && (masked_fp32 || short_linear(E));
          if ((masked || ampere || (mid_linear && (fp64_tile || fp32_tile))) && (!A.trans || A.wt)) {
            bool fixed = true, full = true;
            for (int u = 0; u < A.nseg; ++u) {
              fixed &= A.s[u].cols == 128;
              full &= A.s[u].rows % tm == 0;
            }
            for (int u = 0; u < nterm; ++u)
              if (A.t[u].K != 128) fixed = false;
            if constexpr (sizeof(fp) == 4) {
              // Preserve every K partition and the final accumulation order.
              if (masked && fixed) {
                if (env_flag("TM_DEBUG"))
                  fprintf(stderr, "SM80 masked linear, N=%lld, ks=%d, bwd=%d\n", (long long)N, ks, int(bwd));
                if (ks == 4) return k_lin_small<4, 2, 4, SC, false, true, true>;
                if (ks == 2) return k_lin_small<2, 2, 4, SC, false, true, true>;
                if (ks == 1 && (masked_fp32 || (N >= 192 && E.live() <= 96 * E.g.N))) {
                  // The first three copies are issued before the loop.
                  // Empty terms still need the ordinary bias-only path.
                  bool populated = true;
                  for (int u = 0; u < A.nseg; ++u) populated &= A.s[u].nt > 0;
                  if (populated) {
                    if (env_flag("TM_DEBUG"))
                      fprintf(stderr, "SM80 staged linear, N=%lld, bwd=%d\n", (long long)N, int(bwd));
                    return k_lin_short_staged<SC>;
                  }
                }
                return k_lin_small<1, 4, 4, SC, false, true, true>;
              }
            }
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13
            if constexpr (sizeof(fp) == 4 && !SC) {
              if (!ampere && fixed && !full && ks == 1) return k_lin_small<1, 4, 4, false, false, true, true>;
              if (!ampere && fixed && !full && ks == 2) return k_lin_small<2, 2, 4, false, false, true, true>;
            }
#endif
            if (fixed && full) {
              if constexpr (sizeof(fp) == 8) {
                return k_lin_small<1, 4, 2, SC, true, true>;
              } else {
                // SM80 uses scalar FMAs, with the same K groups and
                // accumulation order as the general kernel.
#if !defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ < 13
                if (ampere)
#endif
                {
                  if (linear_sm100 && ks == 1 && E.g.N >= 512 && E.g.N <= 1024 && ncta >= 2 * E.n_sm &&
                      !E.halo.on && !E.alch && !E.repeated_weights && !E.active_tile_rows && !E.checkpoint) {
                    ncta /= 2;
                    return k_lin_small<1, 4, 4, SC, true, true, false, true>;
                  }
                  if (ks == 4) return k_lin_small<4, 2, 4, SC, false, true>;
                  if (ks == 2) return k_lin_small<2, 2, 4, SC, false, true>;
                  return k_lin_small<1, 4, 4, SC, false, true>;
                }
              }
            }
          }
          if (ks == 1 && sk > 2 && (rm == 4 || sizeof(fp) == 8))
            return db ? (sk == 8 ? k_lin_small<1, 8, R, SC, true> : k_lin_small<1, 4, R, SC, true>)
                      : (sk == 8 ? k_lin_small<1, 8, R, SC, false> : k_lin_small<1, 4, R, SC, false>);
          return rm == 4 ? (ks == 4 ? k_lin_small<4, 2, 4, SC> : ks == 2 ? k_lin_small<2, 2, 4, SC> : k_lin_small<1, 2, 4, SC>)
               : kcd == 2 ? (ks == 4 ? k_lin_small<4, 2, 2, SC> : ks == 2 ? k_lin_small<2, 2, 2, SC> : k_lin_small<1, 2, 2, SC>)
                          : (ks == 4 ? k_lin_small<4, 1, 2, SC> : ks == 2 ? k_lin_small<2, 1, 2, SC> : k_lin_small<1, 1, 2, SC>);
        };
        auto kf = scf ? pick(std::true_type{}) : pick(std::false_type{});
        if constexpr (sizeof(fp) == 4)
          if (extra && bwd) {
            constexpr bool no = false;
            kf = rm == 2 ? k_lin_small<4, 2, 2, no, no, no, no, no, true>
               : ks == 4 ? k_lin_small<4, 2, 4, no, no, no, no, no, true>
               : ks == 2 ? k_lin_small<2, 2, 4, no, no, no, no, no, true>
                         : k_lin_small<1, 2, 4, no, no, no, no, no, true>;
          }
        kf<<<unsigned(ncta), lsm::NT, 0, E.stream>>>(A);
      }
      A.nseg = 0;
      ncta = 0;
      nterm = 0;
    };
    const Irreps& ir_y = bwd ? ir_in : ir_out;
    const Irreps& ir_x = bwd ? ir_out : ir_in;
    const bool extra_term = extra && bwd && !mx;
    for (size_t by = 0; by < ir_y.b.size(); ++by) {
      const auto& By = ir_y.b[by];
      const int64_t d = 2 * By.l + 1;
      int np = 0;
      for (const auto& pq : paths) np += (bwd ? pq.first : pq.second) == int(by);
      if (bwd && np == 0 && accumulate) continue;  // the backward leaves input blocks no path reads alone
      if (bwd && np == 0 && tc) {  // overwriting (TM_ZERO_FOLD): such a block is zeroed
        CK(cudaMemsetAsync(y + ly.rows * By.off, 0, sizeof(fp) * size_t(ly.rows * d * By.mul), E.stream));
        continue;
      }  // (the small-row and narrow kernels write zeros for a segment without terms)
      const fp* bp = nullptr;
      if (!bwd)
        for (auto& bb : bias)
          if (bb.first == int(by)) bp = bb.second.p;
      for (size_t r = 0; r < rng.size(); ++r) {
        const int64_t a0 = rng[r].first, rows = (rng[r].second - a0) * d;
        if (rows <= 0) continue;
        if (A.nseg == lsm::MAXSEG || nterm + np > lsm::MAXTERM) flush();
        lsm::Seg& s = A.s[A.nseg++];
        s.y = y + ly.at(By.off, a0, d * By.mul);
        s.bias = !bwd && ebias.p && int(by) == ebias_block ? ebias.p + int64_t(rel[r]) * By.mul : bp;
        s.rs = rs ? rs + a0 : nullptr;
        s.rd = int(d);
        s.ref = mx && mx_ref && d == 1 && np > 0;
        s.rows = int(rows);
        s.cols = By.mul;
        s.cta0 = narrow ? int(nout) : ncta;
        s.t0 = nterm;
        s.nt = np + (extra_term && !by ? 1 : 0);
        nout += rows * By.mul;
        ncta += mx ? int((rows + lsm::MXM - 1) / lsm::MXM) * ((By.mul + mbn - 1) / mbn)
              : bg ? int((rows + bbm - 1) / bbm) * ((By.mul + bbn - 1) / bbn)
              : tc2 ? int((rows + lsm::T2M - 1) / lsm::T2M) * ((By.mul + lsm::T2N - 1) / lsm::T2N)
              : tc ? int((rows + lsm::TCM - 1) / lsm::TCM) * ((By.mul + lsm::TCN - 1) / lsm::TCN)
                   : int((rows + tm - 1) / tm) * ((By.mul + lsm::TN - 1) / lsm::TN);
        for (size_t k = 0; k < paths.size(); ++k) {
          auto [bi, bo] = paths[k];
          if ((bwd ? bi : bo) != int(by)) continue;
          const auto& Bx = ir_x.b[size_t(bwd ? bo : bi)];
          lsm::Term& t = A.t[nterm++];
          t.x = x + lx.at(Bx.off, a0, d * Bx.mul);
          t.w = (use_wt ? Wt[k].p : W[k].p) +
                (per_elem ? int64_t(rel[r]) * ir_in.b[size_t(bi)].mul * ir_out.b[size_t(bo)].mul : 0);
          t.K = Bx.mul;
          if (mx) {  // the fp16 weight halves of this direction and block, and the block's exponent
            const int64_t blk = int64_t(ir_in.b[size_t(bi)].mul) * ir_out.b[size_t(bo)].mul;
            t.w = reinterpret_cast<const fp*>(mx_w[bwd ? 1 : 0].p + mx_off[k] + (per_elem ? int64_t(rel[r]) * blk : 0));
            t.pad = mx_sh[k][per_elem ? size_t(rel[r]) : 0];
          }
          kmax = std::max(kmax, t.K);
        }
        if (extra_term && !by) {
          auto& entry = A.t[nterm++];
          entry.x = E.val(extra->out).grad.p;
          entry.K = 20;
          entry.w = (use_wt ? extra->Wt[0].p : extra->W[0].p) + element * 128 * 20;
        }
      }
    }
    if (extra && !bwd) {
      auto& seg = A.s[A.nseg++];
      seg.y = E.val(extra->out).data.p;
      seg.bias = extra->ebias.p ? extra->ebias.p + element * 20 : nullptr;
      seg.rd = 1;
      seg.rows = int(N);
      seg.cols = 20;
      seg.cta0 = ncta;
      seg.t0 = nterm;
      seg.nt = 1;
      ncta += int((N + tm - 1) / tm);
      auto& entry = A.t[nterm++];
      entry.x = x;
      entry.K = 128;
      entry.w = extra->W[0].p + element * 128 * 20;
    } else if (extra && mx) {
      // K=20 is an independent FP32 dot, outside both K32 segments.
      auto& entry = A.t[2];
      entry.x = E.val(extra->out).grad.p;
      entry.K = 20;
      entry.w = extra->Wt[0].p + element * 128 * 20;
      entry.pad = ks;
    }
    flush();
  }
  // The weights for the tcgen05 kernel (tc5_pack) per path and element, from the program's float64 weights where they
  // are at hand: three fp16 numbers hold more bits than fp32, so that the product has no rounding error of a weight,
  // which is the same for all atoms. Forward (inputs of ir_in), backward (inputs of ir_out).
  DBuf<unsigned char> tc5_w[2];
  DBuf<float> tc5_f[2];
  bool tc5_room(CudaEngineImpl& E, const std::vector<std::pair<int, int>>& io, const Irreps& in, const Irreps& outs) {
    int64_t w[2] = {}, f[2] = {};
    for (const auto& [i, o] : io)
      for (int d = 0; d < 2; ++d) {
        const int64_t k = d ? outs.b[size_t(o)].mul : in.b[size_t(i)].mul, n = d ? in.b[size_t(i)].mul : outs.b[size_t(o)].mul;
        w[d] += tc5_blocks(E) * tc5_bytes(k, n);
        f[d] += tc5_blocks(E) * tc5_factors(k, n);
      }
    size_t avail, total;
    CK(cudaMemGetInfo(&avail, &total));
    if (!w[0] || size_t(w[0] + w[1]) > avail / 4) return false;
    for (int d = 0; d < 2; ++d) {
      tc5_w[d].ensure_exact(size_t(w[d]));
      tc5_f[d].ensure_exact(size_t(f[d]));
    }
    return true;
  }
  int64_t tc5_blocks(const CudaEngineImpl& E) const { return per_elem ? E.n_elements : 1; }
  // path p's place in direction d: its inputs and outputs, and where its first matrix begins
  struct Tc5At {
    int64_t k, n, w, f;
  };
  Tc5At tc5_at(const CudaEngineImpl& E, const std::vector<std::pair<int, int>>& io, const Irreps& in, const Irreps& outs,
               size_t p, int d) const {
    Tc5At a{};
    for (size_t q = 0; q <= p; ++q) {
      const int64_t ki = in.b[size_t(io[q].first)].mul, ko = outs.b[size_t(io[q].second)].mul;
      a.k = d ? ko : ki;
      a.n = d ? ki : ko;
      if (q == p) break;
      a.w += tc5_blocks(E) * tc5_bytes(a.k, a.n);
      a.f += tc5_blocks(E) * tc5_factors(a.k, a.n);
    }
    return a;
  }
  template <class T>
  void tc5_pack_path(CudaEngineImpl& E, const std::vector<std::pair<int, int>>& io, const Irreps& in, const Irreps& outs,
                     size_t p, const T* weights) {
    for (int d = 0; d < 2; ++d) {
      const auto a = tc5_at(E, io, in, outs, p, d);
      tc5_pack(E, weights, tc5_blocks(E), a.k, a.n, d == 1, tc5_w[d].p + a.w, tc5_f[d].p + a.f);
    }
  }
  void tc5_host_weights(CudaEngineImpl& E) {  // (compose_linears, before it drops W_h)
    if (!tc5_wanted(E) || !ls_ok || fp32_exact || W_h.empty() || W_h.size() != paths.size() ||
        !tc5_room(E, paths, ir_in, ir_out)) return;
    DBuf<double> tmp;
    for (size_t p = 0; p < paths.size(); ++p) {
      tmp.ensure(W_h[p].size());
      CK(cudaMemcpyAsync(tmp.p, W_h[p].data(), W_h[p].size() * sizeof(double), cudaMemcpyHostToDevice, E.stream));
      tc5_pack_path(E, paths, ir_in, ir_out, p, tmp.p);
      CK(cudaStreamSynchronize(E.stream));
    }
  }
  void prepare_tc5(CudaEngineImpl& E) {  // (from prepare, after prepare_wt)
    bool whole = !W.empty();
    for (size_t p = 0; p < W.size(); ++p) {
      const int64_t n = tc5_blocks(E) * ir_in.b[size_t(paths[p].first)].mul * ir_out.b[size_t(paths[p].second)].mul;
      whole = whole && n && int64_t(W[p].n) >= n;
    }
    if (!tc5_wanted(E) || !E.tc5.ready || !ls_ok || fp32_exact || !whole) {
      for (int d = 0; d < 2; ++d) tc5_w[d] = {}, tc5_f[d] = {};
      return;
    }
    if (!tc5_w[0].p) {
      if (!tc5_room(E, paths, ir_in, ir_out)) return;
      for (size_t p = 0; p < paths.size(); ++p) tc5_pack_path(E, paths, ir_in, ir_out, p, W[p].p);
    }
    for (size_t p = 0; p < paths.size(); ++p)
      for (int d = 0; d < 2; ++d) {
        const auto a = tc5_at(E, paths, ir_in, ir_out, p, d);
        for (int64_t e = 0; e < tc5_blocks(E); ++e) {
          const CudaEngineImpl::Tc5::Pack pack{tc5_w[d].p + a.w + e * tc5_bytes(a.k, a.n),
                                               tc5_f[d].p + a.f + e * tc5_factors(a.k, a.n), a.k, a.n};
          E.tc5.packs[{W[p].p + e * a.k * a.n, d == 1}] = pack;
          if (d && Wt.size() == W.size()) E.tc5.packs[{Wt[p].p + e * a.k * a.n, false}] = pack;
        }
      }
  }
  // TM_LIN_WT (#746; 0 off): W transposed once in prepare, so the backward of the small-row and large-tile kernels
  // reads its B operand rows along the output columns as the forward does (16-byte loads along a row of W^T, not
  // one 16-byte piece from each of 32 rows): the same values in the same order, so the same bits
  std::vector<DBuf<fp>> Wt;
  void prepare_wt(CudaEngineImpl& E) {  // (from prepare)
    static const bool wt_on = env_on("TM_LIN_WT");
    Wt.clear();
    if (!wt_on || !ls_ok) return;
    Wt.resize(W.size());
    for (size_t k = 0; k < W.size(); ++k) {
      const int R = ir_in.b[size_t(paths[k].first)].mul, C = ir_out.b[size_t(paths[k].second)].mul;
      const int64_t n = (per_elem ? int64_t(E.n_elements) : 1) * R * C;  // (W[k].n has upload's headroom)
      if (!n || int64_t(W[k].n) < n) {
        Wt.clear();
        return;
      }
      Wt[k].ensure_exact(size_t(n));
      k_lin_wt<<<nblocks(n, 256), 256, 0, E.stream>>>(n, R, C, W[k].p, Wt[k].p);
    }
    CK(cudaGetLastError());
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
  }
  // a node_div folded into this linear (fold_node_divs): input 1 is its rho, the output is the node_div's
  std::unique_ptr<NodeDivFold> fold;
  bool fold_node_div(std::unique_ptr<NodeDivFold>& f) override {
    if (fold || in.size() != 1) return false;
    fold = std::move(f);
    return true;
  }
  NodeDivFold* div_fold() const override { return fold.get(); }
  void bwd_reads(std::vector<int>& v) const override {
    if (!fold) return;
    if (fold->y_kept) v.push_back(out);  // (the node_div's backward reads y and rho)
    v.push_back(fold->rho);
  }
  bool bwd_out_first() const override { return fold != nullptr; }  // (the node_div's backward, then the products)
  // The composed readout and the next interaction both project the same
  // features. On a single element the weights are constant over the graph.
  // Join adjacent projections in one descriptor, keeping their distinct
  // output views. The reverse reads both upstream gradients
  // and adds their independently reduced scalar contributions in order.
  CLinear* sibling(CudaEngineImpl& E, bool reverse) {
    if (E.blas_linears) return nullptr;
    if constexpr (sizeof(fp) != 4) return nullptr;
    if (in.size() != 1 || ir_in.dim != 512 || (ir_out.dim != 20 && ir_out.dim != 512) ||
        E.gv.N < 1 || E.gv.N > 768 || E.gv.N != E.g.N || E.gv.n0 || !E.single_schedules() ||
        !conv_atomic_on() || E.checkpoint || E.replaying || E.active_tile_rows ||
        E.halo.on || E.alch || E.repeated_weights || E.regen_active || !E.tsegs.empty() ||
        E.g.counts_only || !E.last_grads || E.lr || E.energy_tiled) return nullptr;
    if (ls_rm != 4 || ls_kcd != 2) return nullptr;
    // Two FP32 projections require matching K partitions. The mixed
    // projection and its FP32 readout keep separate partitions.
    const bool mixed_pair = sm80_mixed && sm80_short_products(E, 256, 512);
    if (!mixed_pair && !reverse &&
        8 * ((E.g.N + 31) / 32 + (3 * E.g.N + 31) / 32) > int64_t(E.n_sm) * ls_cta)
      return nullptr;
    const auto& ep = E.gv.elem_ptr_h;
    if (ep.size() != size_t(E.n_elements + 1) || ep.back() != E.gv.N ||
        std::any_of(ep.begin(), ep.end(), [&](int64_t v) { return v != 0 && v != E.gv.N; })) return nullptr;
    const size_t i = size_t(std::find_if(E.ops.begin(), E.ops.end(), [&](const auto& op) {
      return op.get() == this;
    }) - E.ops.begin());
    const size_t j = i + size_t(per_elem);
    if (!j || j >= E.ops.size() || j >= E.zero_before.size() ||
        !E.zero_before[j - 1].empty() || !E.zero_before[j].empty()) return nullptr;
    auto* u = dynamic_cast<CLinear*>(E.ops[j - 1].get());
    auto* p = dynamic_cast<CLinear*>(E.ops[j].get());
    if (!u || !p || !u->per_elem || p->per_elem || p->in != u->in || u->ir_out.dim != 20 ||
        u->ir_out.b.size() != 1 || u->ir_out.b[0].l || u->paths.size() != 1 || p->paths.size() != 2 ||
        u->paths[0] != std::make_pair(0, 0) || p->paths[0] != std::make_pair(0, 0) ||
        p->paths[1] != std::make_pair(1, 1) || u->fold || p->fold || u->fold_hook || p->fold_hook ||
        !u->bias.empty() || !p->bias.empty() || (u->ebias.p && u->ebias_block != 0)) return nullptr;
    for (const auto* ir : {&u->ir_in, &p->ir_in, &p->ir_out})
      if (ir->b.size() != 2 || ir->b[0].l || ir->b[0].mul != 128 ||
          ir->b[1].l != 1 || ir->b[1].mul != 128) return nullptr;

    const auto& x = E.val(in[0]);
    const auto& z = E.val(u->out);
    const auto& y = E.val(p->out);
    auto ptr = [&](const auto& v) { return reverse ? v.grad.p : v.data.p; };
    auto alias = [&](const auto& a, const auto& b) {
      const std::less<const fp*> lt;
      return lt(ptr(a), ptr(b) + E.gv.N * b.width()) && lt(ptr(b), ptr(a) + E.gv.N * a.width());
    };
    if (!ptr(x) || !ptr(z) || !ptr(y) || alias(x, z) || alias(y, z) || alias(x, y) ||
        u->use_tc(E, ptr(x), ptr(z), reverse)) return nullptr;
    const bool tc = p->use_tc(E, ptr(x), ptr(y), reverse);
    if (mixed_pair) {
      if (!tc || !u->sm80_mixed || !p->sm80_mixed || p->mx_kind != 1 || p->mx_bn ||
          (p->ebias.p && p->ebias_block != 0) ||
          p->fp32_exact || !u->fp32_exact || !u->ls_ok || u->W.size() != 1 || !u->W[0].p ||
          (uintptr_t(ptr(z)) & 15) || !mx_k32() || mx_fix() >= 0) return nullptr;
    } else if (tc || !u->use_small(E, ptr(x), ptr(z)) || !p->use_small(E, ptr(x), ptr(y))) return nullptr;
    if (reverse && (!p->ovw(0) || u->ovw(0) || !x.needs_grad || !y.needs_grad || !z.needs_grad ||
                    u->Wt.size() != 1 || p->Wt.size() != 2)) return nullptr;
    return u;
  }
  // In blocks of rows with the convolution that writes x (COp::block_rows)
  bool takes_rows() const override { return !fold_hook && may_overwrite(0); }
  bool rows_scaled = false;  // the blocks' backward divides by the folded node_div's a rho + b
  void forward_rows(CudaEngineImpl& E, int64_t r0, int64_t r1) override {
    if (fold && (r0 == 0 || block_last)) fold->consumer_fwd(E);
    const Window win{r0, r1};
    const fp* x = E.val(in[0]).data.p;
    fp* y = E.val(out).data.p;
    const fp* rs = fold && !fold->fwd_by_consumer ? E.val(fold->rho).data.p : nullptr;
    if (use_tc(E, x, y)) run_small(E, false, x, y, false, true, false, rs, nullptr, &win);
    else if (use_small(E, x, y)) run_small(E, false, x, y, false, false, false, rs, nullptr, &win);
    else if (use_narrow(E)) run_small(E, false, x, y, false, false, true, nullptr, nullptr, &win);
    else forward_blas(E, x, y, &win);
  }
  void backward_rows(CudaEngineImpl& E, int64_t r0, int64_t r1) override {
    const Window win{r0, r1};
    const fp* gy = E.val(out).grad.p;
    fp* gx = E.val(in[0]).grad.p;
    const fp* rs = rows_scaled ? E.val(fold->rho).data.p : nullptr;
    if (use_tc(E, gy, gx, true)) run_small(E, true, gy, gx, false, true, false, rs, nullptr, &win);
    else if (use_small(E, gy, gx)) run_small(E, true, gy, gx, false, false, false, nullptr, nullptr, &win);
    else if (use_narrow(E)) run_small(E, true, gy, gx, false, false, true, nullptr, nullptr, &win);
    else backward_blas(E, gy, gx, &win);
  }
  void forward(CudaEngineImpl& E) override {
    if (block_rows) {  // the convolution had the products done
      const fp* x = E.val(in[0]).data.p;
      fp* y = E.val(out).data.p;
      if (fold && E.gv.N > 0 && !use_tc(E, x, y) && !use_small(E, x, y)) fold->forward_inplace(E, y);
      return;
    }
    if (fold) fold->consumer_fwd(E);  // (TM_SYMCON_DIVF: when true, y's reader does the node_div; x written unscaled)
    if (fold_hook && fold_hook(E, false)) return;
    if (auto* u = sibling(E, false)) {
      if (u != this) {
        const fp* src = E.val(in[0]).data.p;
        fp* dst = E.val(out).data.p;
        run_small(E, false, src, dst, false, use_tc(E, src, dst, false), false, nullptr, u);
      }
      return;
    }
    const int64_t N = E.gv.N;
    const fp* x = E.val(in[0]).data.p;
    fp* y = E.val(out).data.p;
    const fp* rs = fold && !fold->fwd_by_consumer ? E.val(fold->rho).data.p : nullptr;
    if (N > 0 && use_tc(E, x, y)) {
      run_small(E, false, x, y, false, true, false, rs);
      return;
    }
    if (N > 0 && use_small(E, x, y)) {
      run_small(E, false, x, y, false, false, false, rs);
      return;
    }
    if (N > 0 && use_narrow(E)) {
      run_small(E, false, x, y, false, false, true);
      if (fold) fold->forward_inplace(E, y);
      return;
    }
    forward_blas(E, x, y);
    if (fold) fold->forward_inplace(E, y);
  }
  void forward_blas(CudaEngineImpl& E, const fp* x, fp* y, const Window* win = nullptr) {
    const Layout lx = win ? Layout{win->r1 - win->r0, win->r0} : Layout{E.gv.N, 0}, ly = far_side(E, lx);
    const int64_t r0 = lx.r0, N = lx.rows;  // these rows
    // the first path into an output block overwrites it (beta 0); blocks no path writes are zeroed
    std::vector<char> written(ir_out.b.size(), 0);
    for (size_t k = 0; k < paths.size(); ++k) written[size_t(paths[k].second)] = 1;  // (element ranges cover all rows)
    for (size_t b = 0; b < ir_out.b.size(); ++b)
      if (!written[b])
        CK(cudaMemsetAsync(y + ly.at(ir_out.b[b].off, r0, ir_out.block_dim(int(b))), 0,
                           sizeof(fp) * N * ir_out.block_dim(int(b)), E.stream));
    std::vector<char> first(ir_out.b.size(), 1);
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const double beta = first[size_t(bo)] ? 0.0 : 1.0;
      first[size_t(bo)] = 0;
      if (!per_elem) {
        E.gemm(false, false, N * d, Bo.mul, Bi.mul, 1.0, x + N * Bi.off, Bi.mul, W[k].p, Bo.mul,
               beta, y + ly.at(Bo.off, r0, d * Bo.mul), Bo.mul);
      } else {
        const auto& ep = E.gv.elem_ptr_h;  // range e holds element e % n_elements (ghost ranges follow)
        for (size_t e = 0; e + 1 < ep.size(); ++e) {
          const int64_t a = std::max(ep[e], r0), b = std::min(ep[e + 1], r0 + N);
          if (b <= a) continue;
          E.gemm(false, false, (b - a) * d, Bo.mul, Bi.mul, 1.0, x + lx.at(Bi.off, a, d * Bi.mul),
                 Bi.mul, W[k].p + int64_t(e % size_t(E.n_elements)) * Bi.mul * Bo.mul, Bo.mul, beta,
                 y + ly.at(Bo.off, a, d * Bo.mul), Bo.mul);
        }
      }
    }
    for (auto& bb : bias) {
      const auto& Bo = ir_out.b[bb.first];
      k_bias<<<nblocks(N * Bo.mul, 256), 256, 0, E.stream>>>(N, Bo.mul, bb.second.p,
                                                             y + ly.at(Bo.off, r0, Bo.mul));
    }
    if (ebias.p && N) {
      const auto& Bo = ir_out.b[size_t(ebias_block)];
      k_bias_elem<<<nblocks(N * Bo.mul, 256), 256, 0, E.stream>>>(N, Bo.mul, ebias.p, E.gv.species.p + r0,
                                                                  y + ly.at(Bo.off, r0, Bo.mul));
    }
  }
  void backward(CudaEngineImpl& E) override {
    if (fold_hook && fold_hook(E, true)) return;
    if (auto* u = sibling(E, true)) {
      if (u != this) {
        const fp* src = E.val(out).grad.p;
        fp* dst = E.val(in[0]).grad.p;
        run_small(E, true, src, dst, false, use_tc(E, src, dst, true), false, nullptr, u);
      }
      return;
    }
    DValue& X = E.val(in[0]);
    const int64_t N = E.gv.N;
    const fp* gy = E.val(out).grad.p;
    fp* gx = X.grad.p;
    // the folded node_div's backward first: dE/drho, and dE/dy scaled to the dE/dx this linear reads, in place, or
    // (TM_LIN_DIV unset or 2, the 128 x 64 TF32 kernel) as that kernel reads it, saving the pass that writes it
    static const bool rows_bwd = env_int("TM_LIN_DIV", 2) >= 2;
    // (by_consumer: y's reader did the node_div's backward, dE/dy already scaled; TM_SYMCON_DIV)
    const bool byc = fold && fold->by_consumer;
    const bool sc_rows = fold && !byc && rows_bwd && X.needs_grad && N > 0 && use_tc(E, gy, gx, true) && tc2_on(E);
    if (fold) fold->backward(E, E.val(out).data.p, E.val(out).grad.p, X.needs_grad && !sc_rows, ovw(1));
    if (!X.needs_grad) return;
    if (block_rows) {  // the products run in the convolution's backward
      rows_scaled = sc_rows;
      return;
    }
    if (N > 0 && use_tc(E, gy, gx, true)) {
      run_small(E, true, gy, gx, !ovw(0), true, false, sc_rows ? E.val(fold->rho).data.p : nullptr);
      return;
    }
    if (N > 0 && use_small(E, gy, gx)) {
      run_small(E, true, gy, gx, !ovw(0));
      return;
    }
    if (N > 0 && use_narrow(E)) {
      run_small(E, true, gy, gx, !ovw(0), false, true);
      return;
    }
    backward_blas(E, gy, gx);
  }
  void backward_blas(CudaEngineImpl& E, const fp* gy, fp* gx, const Window* win = nullptr) {
    const Layout lx = win ? Layout{win->r1 - win->r0, win->r0} : Layout{E.gv.N, 0}, ly = far_side(E, lx);
    const int64_t r0 = lx.r0, N = lx.rows;  // these rows
    const bool set = win || ovw(0);
    std::vector<char> first(ir_in.b.size(), set ? 1 : 0);  // overwrite: the first path into a block sets it
    if (set && !all_hit()) {  // (TM_ZERO_FOLD) and blocks no path reads are zeroed
      std::vector<char> hit(ir_in.b.size(), 0);
      for (const auto& pq : paths) hit[size_t(pq.first)] = 1;
      for (size_t b = 0; b < ir_in.b.size(); ++b)
        if (!hit[b])
          CK(cudaMemsetAsync(gx + N * ir_in.b[b].off, 0, sizeof(fp) * size_t(N * ir_in.block_dim(int(b))), E.stream));
    }
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const double beta = first[size_t(bi)] ? 0.0 : 1.0;
      first[size_t(bi)] = 0;
      if (!per_elem) {
        E.gemm(false, true, N * d, Bi.mul, Bo.mul, 1.0, gy + ly.at(Bo.off, r0, d * Bo.mul), Bo.mul, W[k].p, Bo.mul,
               beta, gx + N * Bi.off, Bi.mul);
      } else {
        const auto& ep = E.gv.elem_ptr_h;  // range e holds element e % n_elements (ghost ranges follow)
        for (size_t e = 0; e + 1 < ep.size(); ++e) {
          const int64_t a = std::max(ep[e], r0), b = std::min(ep[e + 1], r0 + N);
          if (b <= a) continue;
          E.gemm(false, true, (b - a) * d, Bi.mul, Bo.mul, 1.0, gy + ly.at(Bo.off, a, d * Bo.mul),
                 Bo.mul, W[k].p + int64_t(e % size_t(E.n_elements)) * Bi.mul * Bo.mul, Bo.mul, beta,
                 gx + lx.at(Bi.off, a, d * Bi.mul), Bi.mul);
        }
      }
    }
  }
  // every input block is the source of some path, or (TM_ZERO_FOLD) the backward zeroes the others itself
  // (a folded node_div's rho, input 1: its backward sets dE/drho, TM_ZERO_FOLD, instead of a zeroing launch before it)
  bool may_overwrite(int q) const override {
    if (q == 1 && fold) return zero_fold();
    if (q != 0) return false;
    return zero_fold() || all_hit();
  }
  bool all_hit() const {
    std::vector<char> hit(ir_in.b.size(), 0);
    for (const auto& pq : paths) hit[size_t(pq.first)] = 1;
    return std::all_of(hit.begin(), hit.end(), [](char c) { return c != 0; });
  }
};

struct CAdd : COp {
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = E.val(in[0]).kind;
    E.val(out).ir = E.val(in[0]).ir;
    E.val(out).cols = E.val(in[0]).cols;
  }
  int64_t size(CudaEngineImpl& E) { return E.gv.N * E.val(out).width(); }
  void forward(CudaEngineImpl& E) override {
    const int64_t n = size(E);
    k_add<<<nblocks(n, 256), 256, 0, E.stream>>>(n, E.val(in[0]).data.p, E.val(in[1]).data.p,
                                                 E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t n = size(E);
    static const bool two = env_on("TM_ADD_BWD2");
    if (two && in[0] != in[1] && E.val(in[0]).needs_grad && E.val(in[1]).needs_grad) {
      if (n)
        k_add_bwd<<<nblocks(n, 256), 256, 0, E.stream>>>(n, E.val(out).grad.p, E.val(in[0]).grad.p, ovw(0) ? 1 : 0,
                                                         E.val(in[1]).grad.p, ovw(1) ? 1 : 0);
      return;
    }
    for (int k = 0; k < 2; ++k)
      if (E.val(in[k]).needs_grad)
        k_axpy_ow<<<nblocks(n, 256), 256, 0, E.stream>>>(n, 1.0, E.val(out).grad.p,
                                                         E.val(in[k]).grad.p, ovw(k) ? 1 : 0);
  }
  bool may_overwrite(int) const override { return zero_fold() && in[0] != in[1]; }
};

struct CAct : COp {
  int fn;
  fp cst;
  explicit CAct(const Params& p) : fn(int(p.i("fn"))), cst(p.f("cst")) {}
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = E.val(in[0]).ir;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t n = E.gv.N * E.val(out).width();
    k_act<<<nblocks(n, 256), 256, 0, E.stream>>>(n, fn, cst, E.val(in[0]).data.p, E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    if (!E.val(in[0]).needs_grad) return;
    const int64_t n = E.gv.N * E.val(out).width();
    k_act_bwd<<<nblocks(n, 256), 256, 0, E.stream>>>(n, fn, cst, E.val(in[0]).data.p,
                                                     E.val(out).grad.p, E.val(in[0]).grad.p, ovw(0) ? 1 : 0);
  }
  bool may_overwrite(int q) const override { return zero_fold() && q == 0; }
};

struct CGate : COp {
  Irreps ir_in, ir_out;
  GateDev G{};
  DBuf<int64_t> in_off, out_off;
  DBuf<int32_t> d, mul, goff;
  explicit CGate(const Params& p) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    G.ns = int(p.i("n_scalars"));
    G.S0 = ir_in.b[0].mul;
    G.fs = int(p.ints("acts")[0]);
    G.fg = int(p.ints("acts")[1]);
    G.cs = p.reals("csts")[0];
    G.cg = p.reals("csts")[1];
    std::vector<int64_t> io, oo;
    std::vector<int32_t> vd, vm, vg;
    const auto& gg = p.ints("gated");
    for (size_t k = 0; k + 2 < gg.size(); k += 3) {
      io.push_back(ir_in.b[gg[k]].off);
      oo.push_back(ir_out.b[gg[k + 1]].off);
      vd.push_back(2 * ir_in.b[gg[k]].l + 1);
      vm.push_back(ir_in.b[gg[k]].mul);
      vg.push_back(int32_t(gg[k + 2]));
    }
    G.n_g = int(vd.size());
    in_off.upload(io); out_off.upload(oo); d.upload(vd); mul.upload(vm); goff.upload(vg);
    G.in_off = in_off.p; G.out_off = out_off.p; G.d = d.p; G.mul = mul.p; G.goff = goff.p;
  }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
  }
  void forward(CudaEngineImpl& E) override {
    if (E.gv.N)
      k_gate<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, G, E.val(in[0]).data.p, nullptr,
                                                    E.val(out).data.p, nullptr);
  }
  void backward(CudaEngineImpl& E) override {
    if (E.gv.N && E.val(in[0]).needs_grad)
      k_gate<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, G, E.val(in[0]).data.p,
                                                    E.val(out).grad.p, nullptr, E.val(in[0]).grad.p);
  }
};

struct CNlGate : CGate {
  NlGateDev R{};
  std::vector<int64_t> res_blocks;
  DBuf<int64_t> r_off;
  std::vector<int> gated_in;  // x block of each gated entry
  explicit CNlGate(const Params& p) : CGate(p), res_blocks(p.ints("res_blocks")) {
    R.a = p.f("a");
    R.b = p.f("b");
    const auto& gg = p.ints("gated");
    std::vector<char> cov(ir_in.b.size(), 0);
    cov[0] = 1;
    for (size_t k = 0; k + 2 < gg.size(); k += 3) {
      gated_in.push_back(int(gg[k]));
      cov[size_t(gg[k])] = 1;
    }
    for (int64_t rb : res_blocks)
      if (rb < 0 || rb >= int64_t(ir_in.b.size())) throw std::runtime_error("nl_gate: res block out of range");
    if (ir_in.b[0].l != 0 || !std::all_of(cov.begin(), cov.end(), [](char c) { return c != 0; }))
      throw std::runtime_error("nl_gate: every non-scalar input block must be gated");
  }
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }
  bool may_overwrite(int) const override { return in[0] != in[1] && in[0] != in[2] && in[1] != in[2]; }
  void declare(CudaEngineImpl& E) override {
    CGate::declare(E);
    const Irreps& im = E.val(in[0]).ir;
    const Irreps& ir = E.val(in[2]).ir;
    bool ok = im.b.size() == ir_in.b.size() && ir.b.size() == res_blocks.size();
    for (size_t k = 0; ok && k < im.b.size(); ++k) ok = im.b[k].mul == ir_in.b[k].mul && im.b[k].l == ir_in.b[k].l;
    for (size_t j = 0; ok && j < res_blocks.size(); ++j)
      ok = ir.b[j].mul == ir_in.b[size_t(res_blocks[j])].mul && ir.b[j].l == ir_in.b[size_t(res_blocks[j])].l;
    if (!ok) throw std::runtime_error("nl_gate: input irreps do not match the gate");
    std::vector<int64_t> roff_of(ir_in.b.size(), -1);  // x block -> res block offset
    for (size_t j = 0; j < res_blocks.size(); ++j) roff_of[size_t(res_blocks[j])] = ir.b[j].off;
    R.r0 = roff_of[0];
    std::vector<int64_t> ro;
    for (int bi : gated_in) ro.push_back(roff_of[size_t(bi)]);
    r_off.upload(ro);
    R.r_off = r_off.p;
  }
  void forward(CudaEngineImpl& E) override {
    if (E.gv.N)
      k_nl_gate<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, G, R, E.val(in[0]).data.p, E.val(in[1]).data.p,
                                                       E.val(in[2]).data.p, E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    DValue &M = E.val(in[0]), &Rh = E.val(in[1]), &Rs = E.val(in[2]);
    if (!E.gv.N || !(M.needs_grad || Rh.needs_grad || Rs.needs_grad)) return;
    k_nl_gate_bwd<<<unsigned(E.gv.N), 128, 0, E.stream>>>(
        E.gv.N, G, R, M.data.p, Rh.data.p, Rs.data.p, E.val(out).grad.p, M.needs_grad ? M.grad.p : nullptr,
        Rs.needs_grad ? Rs.grad.p : nullptr, Rh.needs_grad ? Rh.grad.p : nullptr, ovw(0), ovw(2), ovw(1));
  }
};

struct CEnergy : COp {
  double scale, shift;
  int64_t n_scaled;
  DBuf<double> e0;
  explicit CEnergy(const Params& p)
      : scale(p.f("scale")), shift(p.f("shift")), n_scaled(p.i("n_scaled")) {
    e0.upload(p.reals("e0"));
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    fp* o = E.val(out).data.p;
    if ((energy_fuse_mask() & 1) && N && in.size() <= size_t(kEnergyMaxIn)) {
      EnergyFwdArgs a{};
      a.n_in = int(in.size());
      a.n_scaled = int(n_scaled);
      for (size_t k = 0; k < in.size(); ++k) a.x[k] = E.val(in[k]).data.p;
      k_energy_fwd<<<nblocks(N, 256), 256, 0, E.stream>>>(N, a, scale, shift, e0.p, E.gv.species.p, o,
                                                          E.final_node_energy.p + E.gv.n0);
      return;
    }
    CK(cudaMemsetAsync(o, 0, sizeof(fp) * N, E.stream));
    for (int64_t k = 0; k < n_scaled; ++k)
      k_axpy<<<nblocks(N, 256), 256, 0, E.stream>>>(N, 1.0, E.val(in[k]).data.p, o);
    if (N) k_energy_final<<<nblocks(N, 256), 256, 0, E.stream>>>(
        N, scale, shift, e0.p, E.gv.species.p, o, E.final_node_energy.p + E.gv.n0);
    for (size_t k = size_t(n_scaled); k < in.size(); ++k)
      if (N) k_energy_add<<<nblocks(N, 256), 256, 0, E.stream>>>(
          N, E.val(in[k]).data.p, o, E.final_node_energy.p + E.gv.n0);
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    if ((energy_fuse_mask() & 2) && N) {
      for (size_t k0 = 0; k0 < in.size(); k0 += kEnergyMaxIn) {
        EnergyBwdArgs a{};
        for (size_t k = k0; k < std::min(in.size(), k0 + size_t(kEnergyMaxIn)); ++k)
          if (E.val(in[k]).needs_grad) {
            a.y[a.n] = E.val(in[k]).grad.p;
            a.ow[a.n] = ovw(int(k)) ? 1 : 0;
            a.a[a.n++] = fp(int64_t(k) < n_scaled ? scale : 1.0);
          }
        if (a.n) k_energy_bwd<<<nblocks(N, 256), 256, 0, E.stream>>>(N, a, E.val(out).grad.p);
      }
      return;
    }
    for (size_t k = 0; k < in.size(); ++k)
      if (E.val(in[k]).needs_grad)
        k_axpy_ow<<<nblocks(N, 256), 256, 0, E.stream>>>(
            N, int64_t(k) < n_scaled ? scale : 1.0, E.val(out).grad.p, E.val(in[k]).grad.p, ovw(int(k)) ? 1 : 0);
  }
  // (an input that appears twice is not overwritten: try_overwrite needs one use)
  bool may_overwrite(int) const override { return zero_fold(); }
};

// ---------------------------------------------------------------- fused readout (#760, TM_FUSE bit 0)
// The last layer's tail and both readouts in one op (fuse_node_ops): a MACE program's
//   h2 = P(x) + S(h),  e1 = W2 act(W1 h2 + b1) + b2,  e0 = L0(h),  E_node = e0s[z] + scale (e0 + e1) + shift
// (P the product linear of the last layer, S its element-dependent skip linear, h the previous layer's features, L0 the
// first readout) becomes U = [S W1 | L0](h) (an elem_linear, before the last layer's conv) and this op, which reads x
// and U: z = x (P W1) + U[:H] + b1, e1 = sum_h w2[h] act(z_h) + b2, e0 = U[H]. Its backward writes dE/dx and dE/dU
// (dz and dE/de0), from which the elem_linear's backward adds dE/dh. P W1 and S W1 are composed once in float64, so
// the energy differs from the separate ops by rounding only. One 32-lane group per node (kRoNodes per CTA): lane l
// holds x[k] for k = l, l + 32, ..., sums its share of z for every h (A padded to HB columns, HB = 16 or 32 >= H),
// and a halving exchange (the values split between lane pairs at offsets 16, 8, ...) leaves z_h for h = l HB / 32
// in lane l, in a fixed order (the same bits from run to run).
constexpr int kRoMaxIn = 4;
struct ReadoutDev {
  const fp* A;   // [K][HB]: P W1, zero-padded
  const fp* b1;  // [H] or null
  const fp* w2;  // [H]
  fp b2, cst;  // the second linear's bias, the activation's constant
  int fn, K, H, UW;
  // the energy op's inputs in its order (k_energy_fwd / k_energy_bwd): kind 0 e0 (U[H]), 1 e1, 2 another node
  // value ex[k] (pair repulsion; its gradient gx[k], overwritten where ow[k]); the first n_scaled are scaled
  int n_in, n_scaled, kind[kRoMaxIn], ow[kRoMaxIn];
  fp a[kRoMaxIn];  // dE_node/d input (k_energy_bwd's factors: scale or 1)
  const fp* ex[kRoMaxIn];
  fp* gx[kRoMaxIn];
  double scale, shift;
  const double* e0;
};
constexpr int kRoNodes = 4, kRoThreads = 32 * kRoNodes;
// a row of A (HB values, 16-byte aligned) into registers, 16 bytes per load
template <int HB> __device__ __forceinline__ void ro_row(const fp* Ar, fp (&r)[HB]) {
  using V = std::conditional_t<sizeof(fp) == 4, float4, double2>;
  constexpr int W = int(sizeof(V) / sizeof(fp));
#pragma unroll
  for (int q = 0; q < HB; q += W) {
    const V t = reinterpret_cast<const V*>(Ar)[q / W];
    memcpy(&r[q], &t, sizeof(V));
  }
}
// row k of A from sA, A transposed in shared memory ([HB][K + 1]: lane l reads column k = l + 32 i, consecutive words),
// else from global memory (16-byte loads of the row: 32 rows apart per warp, so HB * sizeof(fp) / 16 L1 wavefronts of
// 32 lines each, which bound the kernel)
template <int HB>
__device__ __forceinline__ void ro_get(const fp* Ag, const fp* sA, int K, int k, fp (&r)[HB]) {
  if (sA) {
#pragma unroll
    for (int q = 0; q < HB; ++q) r[q] = sA[q * (K + 1) + k];
  } else {
    ro_row<HB>(Ag + int64_t(k) * HB, r);
  }
}
// one node of k_readout (lane l of its 32-lane group); sA: A transposed in shared memory, or null.
// E64 (mixed precision, #746): the forward's e1 and the energy's sum of its scaled inputs in double, not fp32 (a
// crystal's atoms share one rounding there, which does not average out over them)
// MODE 0 the forward, 1 the backward, 2 both (TM_RO_FB, #746: the forward then its backward with the energy's seed
// dE/dE_node = 1, z computed once; the same expressions, so the same bits as 0 then 1)
template <int HB, int MODE, bool E64 = false>
__device__ __forceinline__ void ro_node(int64_t n, int l, const ReadoutDev& a, const fp* sA, const int32_t* species,
                                        const fp* P, const fp* U, fp* o, double* final, const fp* gE, fp* gP, fp* gU,
                                        int owP, int owU) {
  fp v[HB];
#pragma unroll
  for (int q = 0; q < HB; ++q) v[q] = 0;
  for (int k = l; k < a.K; k += 32) {
    const fp x = P[n * a.K + k];
    fp ar[HB];
    ro_get<HB>(a.A, sA, a.K, k, ar);
#pragma unroll
    for (int q = 0; q < HB; ++q) v[q] = fma(x, ar[q], v[q]);
  }
  constexpr int stages = HB == 32 ? 5 : 4;  // (log2 HB; constant bounds keep v in registers)
#pragma unroll
  for (int st = 0; st < stages; ++st) {
    const int c = HB >> st, o = 16 >> st;
    const bool up = (l & o) != 0;
#pragma unroll
    for (int i = 0; i < HB / 2; ++i)
      if (i < c / 2) {
        const fp send = up ? v[i] : v[i + c / 2], keep = up ? v[i + c / 2] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
      }
  }
  constexpr int o_rest = HB == 32 ? 0 : 32 / HB;  // offsets still to sum (lanes holding the same h)
#pragma unroll
  for (int o = o_rest / 2; o > 0; o >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
  const int h = l / (32 / HB);  // (the exchange leaves h's sum in lanes h * 32 / HB, ...)
  const bool mine = h < a.H && (l & (o_rest ? o_rest - 1 : 0)) == 0;  // one lane per h
  fp z = 0;
  if (h < a.H) {
    z = v[0] + U[n * a.UW + h];
    if (a.b1) z += a.b1[h];
  }
  if (MODE != 1) {
    using T = std::conditional_t<E64, double, fp>;
    T t = mine ? T(a.cst) * T(d_act(a.fn, z)) * T(a.w2[h]) : T(0);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (l == 0) {
      const T e1 = t + T(a.b2);
      const T el = U[n * a.UW + a.H];
      auto val = [&](int k) { return a.kind[k] == 0 ? el : a.kind[k] == 1 ? e1 : T(a.ex[k][n]); };
      T acc = 0;  // (as k_energy_fwd; constant indices keep the arguments out of local memory)
#pragma unroll
      for (int k = 0; k < kRoMaxIn; ++k)
        if (k < a.n_scaled) acc += T(1) * val(k);
      double f = a.e0[species[n]] + a.scale * double(acc) + a.shift;
      fp ov = fp(f);
#pragma unroll
      for (int k = 0; k < kRoMaxIn; ++k)
        if (k >= a.n_scaled && k < a.n_in) {
          f += double(val(k));
          ov = fp(f);
        }
      final[n] = f;
      o[n] = ov;
    }
    if (MODE == 0) return;
  }
  fp a1 = 0, a0 = 0;  // e1's and e0's factors
  const fp g = MODE == 2 ? fp(1) : gE[n];
#pragma unroll
  for (int k = 0; k < kRoMaxIn; ++k)
    if (k < a.n_in) {
      if (a.kind[k] == 1) a1 = a.a[k];
      if (a.kind[k] == 0) a0 = a.a[k];
      if (a.kind[k] == 2 && a.gx[k] && l == k) {  // (k_energy_bwd)
        fp* y = a.gx[k] + n;
        *y = (a.ow[k] ? fp(0) : *y) + a.a[k] * g;
      }
    }
  const fp ge = a1 * g;
  const fp dzl = h < a.H ? ge * a.w2[h] * a.cst * d_dact(a.fn, z) : fp(0);
  if (mine) {
    fp* g = gU + n * a.UW + h;
    *g = owU ? dzl : *g + dzl;
  }
  if (l >= a.H && l < a.UW) {  // dE/de0, then U's padding columns
    const fp e = l == a.H ? a0 * g : fp(0);
    fp* g = gU + n * a.UW + l;
    *g = owU ? e : *g + e;
  }
  fp dz[HB];  // every h's dz, from lane h * 32 / HB
#pragma unroll
  for (int q = 0; q < HB; ++q) dz[q] = __shfl_sync(0xffffffffu, dzl, q * (32 / HB));
  for (int k = l; k < a.K; k += 32) {
    fp ar[HB];
    ro_get<HB>(a.A, sA, a.K, k, ar);
    fp s = 0;
#pragma unroll
    for (int q = 0; q < HB; ++q) s = fma(ar[q], dz[q], s);
    fp* g = gP + n * a.K + k;
    *g = owP ? s : *g + s;
  }
}
// SM (TM_RO_SMEM, #746): A transposed into shared memory once per CTA and the CTA's groups loop over nodes (one wave
// of CTAs); the same arithmetic per node, so the same bits. Else one node per group, A from global memory.
template <int HB, int MODE, bool SM, bool E64 = false>
__global__ void __launch_bounds__(kRoThreads) k_readout(int64_t N, ReadoutDev a, const int32_t* species,
                                                        const fp* P, const fp* U, fp* o, double* final,
                                                        const fp* gE, fp* gP, fp* gU, int owP, int owU) {
  const int j = int(threadIdx.x) / 32, l = int(threadIdx.x) % 32;
  if constexpr (SM) {
    extern __shared__ __align__(16) unsigned char ro_sm[];
    fp* sA = reinterpret_cast<fp*>(ro_sm);
#pragma unroll 4
    for (int i = int(threadIdx.x); i < a.K * HB; i += int(blockDim.x))  // (row stride K + 1: no bank conflicts)
      sA[(i % HB) * (a.K + 1) + i / HB] = a.A[i];
    __syncthreads();
    // (whole 32-lane groups per node: no block-wide barrier follows)
    for (int64_t n = int64_t(blockIdx.x) * kRoNodes + j; n < N; n += int64_t(gridDim.x) * kRoNodes)
      ro_node<HB, MODE, E64>(n, l, a, sA, species, P, U, o, final, gE, gP, gU, owP, owU);
  } else {
    const int64_t n = int64_t(blockIdx.x) * kRoNodes + j;
    if (n >= N) return;  // (whole 32-lane groups: no block-wide barrier follows)
    ro_node<HB, MODE, E64>(n, l, a, nullptr, species, P, U, o, final, gE, gP, gU, owP, owU);
  }
}

struct CReadout : COp {
  ReadoutDev d{};
  DBuf<fp> A, b1, w2;
  DBuf<double> e0;
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
  }
  void bwd_reads(std::vector<int>& v) const override {
    v.push_back(in[0]);
    v.push_back(in[1]);
    // TM_RO_FB: the forward may run the backward, so the planner keeps every value the forward reads or writes alive
    // until the backward (no gradient this backward writes may then share its buffer; fb_ok checks it)
    static const bool fb = env_on("TM_RO_FB");
    if (fb) {
      v.push_back(out);
      for (size_t q = 2; q < in.size(); ++q) v.push_back(in[q]);
    }
  }
  int slot[kRoMaxIn] = {-1, -1, -1, -1};  // the energy input k's position in in[] (kind 2)
  ReadoutDev args(CudaEngineImpl& E, bool bwd) const {
    ReadoutDev a = d;
    for (int k = 0; k < d.n_in; ++k)
      if (d.kind[k] == 2) {
        DValue& V = E.val(in[size_t(slot[k])]);
        a.ex[k] = V.data.p;
        a.gx[k] = bwd && V.needs_grad ? V.grad.p : nullptr;
        a.ow[k] = bwd && ovw(slot[k]) ? 1 : 0;
      }
    a.A = A.p;
    a.b1 = b1.p;
    a.w2 = w2.p;
    a.e0 = e0.p;
    return a;
  }
  int hb() const { return d.H <= 16 ? 16 : 32; }
  mutable int ro_occ[5] = {0, 0, 0, 0, 0};  // forward, backward, forward E64, both, both E64
  bool fb_done = false;  // TM_RO_FB: this call's forward ran the backward too
  // the kernel for this op and pass, its grid and its shared memory: with A in shared memory (TM_RO_SMEM, when it fits
  // in 48 KB) one wave of CTAs, each looping over node groups. MODE as ro_node (2: grouped as the backward)
  template <int MODE, bool E64 = false>
  void launch(CudaEngineImpl& E, int64_t N, const ReadoutDev& ra, const fp* o_or_gE, fp* o, double* final, fp* gP,
              fp* gU, int owP, int owU) const {
    static const bool sm_on = env_on("TM_RO_SMEM");
    const size_t smem = size_t(d.K + 1) * size_t(hb()) * sizeof(fp);
    const int64_t groups = (N + kRoNodes - 1) / kRoNodes;
    using K = void (*)(int64_t, ReadoutDev, const int32_t*, const fp*, const fp*, fp*, double*, const fp*, fp*, fp*,
                       int, int);
    constexpr bool BWD = MODE != 0;
    const K ks = hb() == 16 ? k_readout<16, MODE, true, E64> : k_readout<32, MODE, true, E64>;
    int& per_sm = ro_occ[MODE == 2 ? (E64 ? 4 : 3) : BWD ? 1 : E64 ? 2 : 0];  // resident CTAs per SM of the shared-memory kernel
    if (sm_on && smem <= 48 * 1024 && per_sm == 0) {
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, ks, kRoThreads, smem));
      per_sm = std::max(per_sm, 1);
    }
    // more groups than one wave of CTAs (smaller graphs: one node per group, without the staging)
    bool sm = sm_on && smem <= 48 * 1024 && groups > int64_t(E.n_sm) * per_sm;
    int64_t grid = sm ? int64_t(E.n_sm) * per_sm : groups;
    // TM_RO_SMALL_G: on smaller graphs A is staged once per CTA too, G node groups per CTA (default 2 for the fp64
    // backward, 1.8x faster at Si 512 on an A100; slower in fp32 and in the forward); the same arithmetic per node
    static const int64_t ro_g = env_int("TM_RO_SMALL_G", -1);
    const int64_t g_small = ro_g >= 0 ? ro_g : (BWD && sizeof(fp) == 8 ? 2 : 0);
    if (!sm && sm_on && smem <= 48 * 1024 && g_small > 1) {
      sm = true;
      grid = (groups + g_small - 1) / g_small;
    }
    const K kf = sm ? ks : (hb() == 16 ? k_readout<16, MODE, false, E64> : k_readout<32, MODE, false, E64>);
    kf<<<unsigned(grid), kRoThreads, sm ? smem : 0, E.stream>>>(N, ra, E.gv.species.p, E.val(in[0]).data.p,
                                                               E.val(in[1]).data.p, o, final, MODE == 1 ? o_or_gE : nullptr,
                                                               gP, gU, owP, owU);
  }
  // TM_SYMLIN: this op's shape and arguments for the symmetric contraction's fused kernels (CSymcon::ro_find)
  bool ro_shape(CudaEngineImpl& E, SymRoShape& r) const override {
    static const bool e64 = env_int("TM_MX_E64", 1) != 0;
    r.K = d.K;
    r.H = d.H;
    r.UW = d.UW;
    r.HB = hb();
    r.fn = d.fn;
    r.n_in = d.n_in;
    r.n_scaled = d.n_scaled;
    for (int k = 0; k < kSymRoMaxIn; ++k) r.kind[k] = k < d.n_in ? d.kind[k] : 0;
    r.e64 = E.mixed && e64;
    return d.n_in <= kSymRoMaxIn && d.H <= r.HB && d.UW <= 32 && d.H < d.UW && in.size() >= 2 && in[0] != in[1];
  }
  void ro_args(CudaEngineImpl& E, bool bwd, SymRoArgs& r) const override {
    if (bwd && (!E.val(in[0]).needs_grad || !E.val(in[1]).needs_grad))
      throw std::runtime_error("fused readout: both inputs need gradients");
    const ReadoutDev a = args(E, bwd);
    r = SymRoArgs{};
    r.A = a.A;
    r.b1 = a.b1;
    r.w2 = a.w2;
    r.U = E.val(in[1]).data.p;
    r.o = bwd ? nullptr : E.val(out).data.p;
    r.fin = bwd ? nullptr : E.final_node_energy.p + E.gv.n0;
    r.e0 = a.e0;
    r.gE = bwd ? E.val(out).grad.p : nullptr;
    r.gU = bwd ? E.val(in[1]).grad.p : nullptr;
    for (int k = 0; k < kSymRoMaxIn; ++k) {
      r.ex[k] = k < d.n_in ? a.ex[k] : nullptr;
      r.gx[k] = k < d.n_in ? a.gx[k] : nullptr;
      r.a[k] = a.a[k];
      r.ow[k] = a.ow[k];
    }
    r.b2 = a.b2;
    r.cst = a.cst;
    r.scale = a.scale;
    r.shift = a.shift;
    r.owU = bwd && ovw(1) ? 1 : 0;
  }
  // TM_RO_FB (#746; 0 off): the forward also runs the backward when nothing comes between them: this op is the last
  // forward and the first backward one, its gradient seed is the energy's plain 1 (no halo, long-range, alchemical,
  // tiled or checkpointed call), and the backward overwrites every gradient it writes, none of which a zeroing pass
  // clears before it (own gradient buffers, zero_init, zero_before). One launch less, z computed once, the same bits.
  bool fb_ok(CudaEngineImpl& E) const {
    static const bool on = env_on("TM_RO_FB");
    if (!on || !E.last_grads || out != E.E_id || E.halo.on || E.lr || E.alch || E.repeated_weights ||
        E.active_tile_rows > 0 ||
        E.checkpoint || E.energy_tiled || E.ops.empty() || E.ops.back().get() != this)
      return false;
    // (TM_SYMLIN takes precedence: when the contraction's kernels do this op's forward or backward, they save two
    // launches to this one; both at once would run the backward twice)
    if (ro_by && (ro_by->ro_fused(E, false) || ro_by->ro_fused(E, true))) return false;
    const size_t i = E.ops.size() - 1;
    if (i >= E.zero_before.size() || !E.zero_before[i].empty() ||
        (i < E.replay_before.size() && !E.replay_before[i].empty()))
      return false;
    auto planned = [&](int q) {  // gradient q: overwritten here, not an own buffer, outside every zero_init region
      const DValue& V = E.val(in[size_t(q)]);
      if (!ovw(q) || !V.grad.p || V.grad.p == V.grad.own.p) return false;
      const fp* b = V.grad.p;
      const fp* e = b + E.gv.N * V.width();
      for (const auto& [p, n] : E.zero_init)
        if (p < e && b < p + n) return false;
      return true;
    };
    if (!E.val(in[0]).needs_grad || !E.val(in[1]).needs_grad || !planned(0) || !planned(1)) return false;
    for (int k = 0; k < d.n_in; ++k)
      if (d.kind[k] == 2 && E.val(in[size_t(slot[k])]).needs_grad && !planned(slot[k])) return false;
    // planned buffers share arena ranges by lifetime: a gradient first written in the backward may lie where the
    // forward's output or inputs were. One kernel writes both here, so every value the forward part reads or writes
    // (the energy, x, U, the other energy inputs) must be apart from every gradient (a gradient on its own input's
    // rows, as the backward alone allows, is apart from the other values too)
    const int64_t N = E.gv.N;
    struct R {
      const fp* b;
      const fp* e;
      int q;  // the input (-1: the output)
    };
    std::vector<R> data, grads;
    data.push_back({E.val(out).data.p, E.val(out).data.p + N, -1});
    for (int q = 0; q < int(in.size()); ++q) {
      const DValue& V = E.val(in[size_t(q)]);
      data.push_back({V.data.p, V.data.p + N * V.width(), q});
      if (V.needs_grad && V.grad.p) grads.push_back({V.grad.p, V.grad.p + N * V.width(), q});
    }
    for (const R& g : grads)
      for (const R& x : data) {
        const bool own_rows = x.q == g.q && x.b == g.b;  // (x and dE/dx in place, row for row)
        if (!own_rows && x.b < g.e && g.b < x.e) {
          static bool said = false;
          if (!said && env_flag("TM_DEBUG")) {
            said = true;
            fprintf(stderr, "readout: the backward stays apart (TM_RO_FB: a gradient shares the forward's buffers)\n");
          }
          return false;
        }
      }
    return true;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    fb_done = false;
    if (!N) return;
    if (ro_by && ro_by->ro_fused(E, false)) return;  // (TM_SYMLIN: the contraction's kernel did it)
    static const bool e64 = env_int("TM_MX_E64", 1) != 0;
    fb_done = fb_ok(E);
    if (fb_done) {
      static bool said = false;
      if (!said && env_flag("TM_DEBUG")) {
        said = true;
        fprintf(stderr, "readout: the forward runs the backward (TM_RO_FB)\n");
      }
      if (E.mixed && e64)
        launch<2, true>(E, N, args(E, true), nullptr, E.val(out).data.p, E.final_node_energy.p + E.gv.n0,
                        E.val(in[0]).grad.p, E.val(in[1]).grad.p, 1, 1);
      else
        launch<2>(E, N, args(E, true), nullptr, E.val(out).data.p, E.final_node_energy.p + E.gv.n0,
                  E.val(in[0]).grad.p, E.val(in[1]).grad.p, 1, 1);
      return;
    }
    if (E.mixed && e64)
      launch<0, true>(E, N, args(E, false), nullptr, E.val(out).data.p, E.final_node_energy.p + E.gv.n0, nullptr,
                      nullptr, 0, 0);
    else
      launch<0>(E, N, args(E, false), nullptr, E.val(out).data.p, E.final_node_energy.p + E.gv.n0, nullptr,
                nullptr, 0, 0);
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    if (fb_done) {  // (the forward ran it: TM_RO_FB)
      fb_done = false;
      return;
    }
    if (!N) return;
    if (!E.val(in[0]).needs_grad || !E.val(in[1]).needs_grad)
      throw std::runtime_error("fused readout: both inputs need gradients");
    if (ro_by && ro_by->ro_fused(E, true)) return;  // (TM_SYMLIN: the contraction's backward kernel does it)
    launch<1>(E, N, args(E, true), E.val(out).grad.p, nullptr, nullptr, E.val(in[0]).grad.p, E.val(in[1]).grad.p,
                 ovw(0) ? 1 : 0, ovw(1) ? 1 : 0);
  }
  // x and U: every element, either way; the other energy inputs as the energy op
  bool may_overwrite(int q) const override { return q == 0 || q == 1 || zero_fold(); }
};

struct CNodeInput : COp {
  Irreps ir;
  explicit CNodeInput(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) {}
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
  }
  void forward(CudaEngineImpl& E) override {
    auto it = E.inputs.find(out);
    const bool per_sys = it != E.inputs.end() && it->second.per_system;
    // per-atom rows cover the graph's nodes (NH; the view's rows when untiled), per-system rows its systems
    if (it == E.inputs.end() || it->second.n != (per_sys ? E.g.S : E.gv.NH) * ir.dim)
      throw std::runtime_error("node_input: missing or wrong-size input");
    const int64_t n = E.gv.N * ir.dim;
    if (n && per_sys)
      k_node_input_sys<<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, ir.dim, E.g.system.p + E.gv.n0,
                                                              it->second.p, E.val(out).data.p);
    else if (n)
      k_node_input<<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, ir.dim, E.gv.node_perm.p,
                                                          it->second.p, E.val(out).data.p);
  }
};

// The uniform external electric field of each atom's system as a 1x1o vector per atom, the input of a MACEField model's
// field blocks (on the CPU here). The field is staged in E.field_dev by field_prepare before the pipeline.
// The value always needs a gradient: add_grad_output keeps it, and its sum over a system's atoms is dE/dfield.
struct CFieldInput : COp {
  explicit CFieldInput(const Params&) {}
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = Irreps::from({1, 1, -1});
    E.val(out).needs_grad = true;
    E.field_model = true;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t n = 3 * E.gv.N;
    if (!n) return;
    if (!E.field_dev.p || int64_t(E.field_dev.n) < 3 * E.g.S)
      throw std::runtime_error("field_input: the external field was not staged (field_prepare)");
    k_field_input<<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, E.g.system.p + E.gv.n0, E.field_dev.p,
                                                          E.val(out).data.p);
  }
};

}  // namespace

// ============================================================================ op fusion (#760)
namespace {
std::vector<double> fuse_download(const fp* p, size_t n) {
  std::vector<fp> h(n);
  if (n) CK(cudaMemcpy(h.data(), p, n * sizeof(fp), cudaMemcpyDeviceToHost));
  return std::vector<double>(h.begin(), h.end());
}
// composed weights that are subnormal in this precision are zero, as add_op flushes the program's parameters
void fuse_flush(std::vector<double>& v) {
  for (auto& x : v)
    if (std::abs(x) < double(std::numeric_limits<fp>::min())) x = 0.0;
}
// a linear the rewrites can read as plain matrices: no folded node_div, no conv hook, one input
CLinear* fuse_linear(COp* op) {
  auto* L = dynamic_cast<CLinear*>(op);
  if (!L || L->fold || L->fold_hook || L->ebias.p || L->in.size() != 1) return nullptr;
  return L;
}
bool same_ir(const Irreps& a, const Irreps& b) {
  if (a.b.size() != b.b.size()) return false;
  for (size_t k = 0; k < a.b.size(); ++k)
    if (a.b[k].mul != b.b[k].mul || a.b[k].l != b.b[k].l || a.b[k].p != b.b[k].p) return false;
  return true;
}
bool scalar_block(const Irreps& ir, int b) { return b >= 0 && b < int(ir.b.size()) && ir.b[size_t(b)].l == 0; }
// the weights of path k for element e, [mul_in][mul_out]
std::vector<double> fuse_weights(const CLinear& L, size_t k, int e) {
  const auto [bi, bo] = L.paths[k];
  const size_t n = size_t(L.ir_in.b[size_t(bi)].mul) * size_t(L.ir_out.b[size_t(bo)].mul);
  return fuse_download(L.W[k].p + (L.per_elem ? size_t(e) * n : 0), n);
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Fold a single element-specific embedding path on device. Its source
// table and weights already hold the feature-precision inputs. Preserve
// the original inner product order and download only the resulting bias.
static __global__ void k_prepare_embedding_bias(const fp* table, const fp* w, double* out) {
  const int e = blockIdx.x, c = threadIdx.x;
  double v = 0.;
  for (int i = 0; i < 128; ++i) {
    const double x = table[e * 128 + i], y = w[(e * 128 + i) * 128 + c];
    v = __dadd_rn(v, __dmul_rn(x, y));
  }
  out[e * 128 + c] = v;
}

// Build [S W1 | L0] directly from the feature-precision device weights,
// avoiding a separate synchronous download for every element.
template <bool Fuse>
static __global__ void k_prepare_readout(int n, int ks, int kh, int h, int uw, const fp* s,
                                        const fp* w1, const fp* l0, double* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int row = i / uw, q = i % uw;
  double v = 0.;
  if (q < h) {
    for (int c = 0; c < kh; ++c) {
      const double x = s[row * kh + c], y = w1[c * h + q];
      if constexpr (Fuse) v = __fma_rn(x, y, v);
      else v = __dadd_rn(v, __dmul_rn(x, y));
    }
  } else if (q == h) {
    v = l0[row % ks];
  }
  out[i] = v;
}
#if defined(__FP_FAST_FMA)
constexpr bool host_fma = true;
#else
constexpr bool host_fma = false;
#endif
#endif
}  // namespace

// TM_FUSE (bit mask, default 3; 0 runs the program's ops as given, bit-identical to before #760):
// bit 0, the last layer's tail and the readouts as one elem_linear and one fused readout op (CReadout);
// bit 1, an element-dependent linear of the species embedding added to a linear's output (MACE's first skip
// connection) as that linear's per-element bias (CLinear::ebias, a table computed once in float64).
// Both remove launches and passes at every size; the results differ from the separate ops by rounding only.
void fuse_node_ops(CudaEngineImpl& E) {
  static const int mask = int(env_int("TM_FUSE", 7));
  if (!(mask & 3)) return;
  auto& ops = E.ops;
  E.reorder_ops(false);  // program order
  auto listed = [&](int v) {
    const auto& a = E.out_values;
    const auto& b = E.grad_out_values;
    return std::find(a.begin(), a.end(), v) != a.end() || std::find(b.begin(), b.end(), v) != b.end();
  };
  auto producer = [&](int v) -> int {
    for (int i = 0; i < int(ops.size()); ++i)
      if (ops[size_t(i)]->out == v) return i;
    return -1;
  };
  auto readers = [&](int v) {
    int r = 0;
    for (auto& op : ops)
      for (int u : op->in) r += u == v;
    return r;
  };
  auto drop_value = [&](int v) {  // as fold_node_divs leaves a folded value: never computed or planned
    DValue& V = E.val(v);
    V.folded = true;
    V.needs_grad = false;
    V.kind = Kind::NodeFeat;
    V.ir = Irreps{};
    V.data = Slot{};
    V.grad = Slot{};
  };
  // the only reader of v is op i (and v is no requested output)
  auto sole = [&](int v) { return v >= 0 && readers(v) == 1 && !listed(v); };
  bool changed = false;

  // ---- bit 0: the readout tail
  for (int ie = 0; (mask & 1) && ie < int(ops.size()); ++ie) {
    auto* En = dynamic_cast<CEnergy*>(ops[size_t(ie)].get());
    if (!En || En->tag != "energy" || En->in.size() < 2 || En->in.size() > size_t(kRoMaxIn) || En->out != E.E_id)
      continue;
    if (std::set<int>(En->in.begin(), En->in.end()).size() != En->in.size()) break;
    // which input is the linear readout (L0: h -> 1x0e) and which the MLP's (L2 act L1); others pass through
    const int nin = int(En->in.size());
    int il = -1, im = -1;
    for (int q = 0; q < nin && il < 0; ++q) {
      const int p = producer(En->in[size_t(q)]);
      CLinear* L = p >= 0 ? fuse_linear(ops[size_t(p)].get()) : nullptr;
      if (L && L->tag == "linear" && L->bias.empty() && L->paths.size() == 1 && L->ir_out.b.size() == 1 &&
          L->ir_out.b[0].mul == 1 && L->ir_out.b[0].l == 0 && scalar_block(L->ir_in, L->paths[0].first)) {
        // (the MLP's last linear has the same shape: the linear readout is the one whose input is not an act)
        const int pa = producer(L->in[0]);
        if (pa < 0 || ops[size_t(pa)]->tag != "act") il = q;
      }
    }
    if (il < 0) break;
    for (int q = 0; q < nin && im < 0; ++q) {
      const int p = q == il ? -1 : producer(En->in[size_t(q)]);
      CLinear* L = p >= 0 ? fuse_linear(ops[size_t(p)].get()) : nullptr;
      const int pa = L ? producer(L->in[0]) : -1;
      if (pa >= 0 && ops[size_t(pa)]->tag == "act") im = q;
    }
    if (im < 0) break;
    const int iL0 = producer(En->in[size_t(il)]), iL2 = producer(En->in[size_t(im)]);
    CLinear* L0 = fuse_linear(ops[size_t(iL0)].get());
    CLinear* L2 = fuse_linear(ops[size_t(iL2)].get());
    if (!L2 || L2->tag != "linear" || L2->paths.size() != 1 || L2->ir_out.b.size() != 1 || L2->ir_out.b[0].mul != 1 ||
        L2->ir_in.b.size() != 1 || L2->ir_in.b[0].l != 0 || L2->ir_out.b[0].l != 0)
      break;
    const int iA = producer(L2->in[0]);
    auto* Ac = iA >= 0 ? dynamic_cast<CAct*>(ops[size_t(iA)].get()) : nullptr;
    if (!Ac || Ac->tag != "act") break;
    const int iL1 = producer(Ac->in[0]);
    CLinear* L1 = iL1 >= 0 ? fuse_linear(ops[size_t(iL1)].get()) : nullptr;
    if (!L1 || L1->tag != "linear" || L1->paths.size() != 1 || L1->ir_out.b.size() != 1 || L1->ir_out.b[0].l != 0 ||
        !scalar_block(L1->ir_in, L1->paths[0].first))
      break;
    const int H = L1->ir_out.b[0].mul, UW = (H + 1 + 3) / 4 * 4;
    if (H < 1 || UW > 32 || L2->ir_in.b[0].mul != H) break;
    const int iAdd = producer(L1->in[0]);
    if (iAdd < 0 || ops[size_t(iAdd)]->tag != "add" || ops[size_t(iAdd)]->in.size() != 2) break;
    // the add's inputs: P (a linear of x, the last layer's product) and S (a linear of h, L0's input)
    const int h = L0->in[0];
    int iP = -1, iS = -1;
    for (int q = 0; q < 2; ++q) {
      const int p = producer(ops[size_t(iAdd)]->in[size_t(q)]);
      CLinear* L = p >= 0 ? fuse_linear(ops[size_t(p)].get()) : nullptr;
      if (!L) continue;
      if (L->in[0] == h && iS < 0) iS = p;
      else if (L->in[0] != h && iP < 0) iP = p;
    }
    if (iP < 0 || iS < 0) break;
    CLinear* P = fuse_linear(ops[size_t(iP)].get());
    CLinear* S = fuse_linear(ops[size_t(iS)].get());
    const int bh = L1->paths[0].first, b0 = L0->paths[0].first;  // h2's scalar block, h's scalar block
    const int x = P->in[0];
    if (P->tag != "linear" || P->per_elem || !P->bias.empty() || !S->bias.empty() || P->paths.size() != 1 ||
        P->paths[0].second != bh || P->ir_in.b.size() != 1 || P->ir_in.b[0].l != 0 || S->paths.size() != 1 ||
        S->paths[0].first != b0 || S->paths[0].second != bh || !same_ir(S->ir_in, L0->ir_in) ||
        !same_ir(P->ir_out, L1->ir_in) || !same_ir(S->ir_out, L1->ir_in) || !same_ir(E.val(h).ir, L0->ir_in) ||
        !same_ir(E.val(x).ir, P->ir_in))
      break;
    const int K = P->ir_in.b[0].mul, Kh = L1->ir_in.b[size_t(bh)].mul, Ks = L0->ir_in.b[size_t(b0)].mul;
    if (K > 512 || !E.val(x).needs_grad || !E.val(h).needs_grad || x == h) break;
    const int v_add = ops[size_t(iAdd)]->out, v_l1 = L1->out, v_a = Ac->out;
    bool ok = sole(L0->out) && sole(L2->out) && sole(v_a) && sole(v_l1) && sole(v_add) && sole(P->out) &&
              sole(S->out);
    if (!ok) break;
    // composed weights (float64)
    const std::vector<double> wp = fuse_weights(*P, 0, 0), w1 = fuse_weights(*L1, 0, 0), wl0 = fuse_weights(*L0, 0, 0),
                              w2 = fuse_weights(*L2, 0, 0);
    const int HB = H <= 16 ? 16 : 32;  // (k_readout's padded row)
    std::vector<double> A(size_t(K) * size_t(HB), 0.0);
    for (int k = 0; k < K; ++k)
      for (int c = 0; c < Kh; ++c)
        for (int q = 0; q < H; ++q) A[size_t(k) * HB + q] += wp[size_t(k) * Kh + c] * w1[size_t(c) * H + q];
    const int nel = E.n_elements;
    std::vector<double> M(size_t(nel) * Ks * UW, 0.0);
    bool packed = false;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (E.sm100 && S->per_elem && nel >= 8 && nel <= 128 && Ks == 128 && Kh == 128 && H == 16) {
      DBuf<double> tmp;
      tmp.ensure_exact(M.size());
      k_prepare_readout<host_fma><<<unsigned((M.size() + 255) / 256), 256, 0, E.stream>>>(
          int(M.size()), Ks, Kh, H, UW, S->W[0].p, L1->W[0].p, L0->W[0].p, tmp.p);
      CK(cudaGetLastError());
      CK(cudaMemcpyAsync(M.data(), tmp.p, M.size() * sizeof(double), cudaMemcpyDeviceToHost, E.stream));
      CK(cudaStreamSynchronize(E.stream));
      packed = true;
    }
#endif
    if (!packed) {
      for (int e = 0; e < nel; ++e) {
        const std::vector<double> ws = fuse_weights(*S, 0, S->per_elem ? e : 0);
        double* m = M.data() + size_t(e) * Ks * UW;
        for (int k = 0; k < Ks; ++k) {
          for (int c = 0; c < Kh; ++c)
            for (int q = 0; q < H; ++q) m[size_t(k) * UW + q] += ws[size_t(k) * Kh + c] * w1[size_t(c) * H + q];
          m[size_t(k) * UW + H] = wl0[size_t(k)];
        }
      }
    }
    fuse_flush(A);
    fuse_flush(M);
    // U = [S W1 | L0](h): an elem_linear on h's scalar block, in S's place (before the last layer's conv)
    Params pu;
    std::vector<int64_t> fl;
    for (const auto& B : L0->ir_in.b) fl.insert(fl.end(), {int64_t(B.mul), int64_t(B.l), int64_t(B.p)});
    pu.I["irreps_in"] = fl;
    pu.I["irreps_out"] = {int64_t(UW), 0, 1};
    pu.I["paths"] = {int64_t(b0), 0};
    pu.F["w0"] = std::move(M);
    auto ra = make_cuda_node_op("elem_linear", pu);
    if (auto* rl = dynamic_cast<CLinear*>(ra.get())) rl->fp32_exact = true;
    ra->tag = "elem_linear";
    ra->in = {h};
    ra->out = S->out;
    const int rb_in_u = S->out;
    auto rb = std::make_unique<CReadout>();
    rb->tag = "readout";
    rb->in = {x, S->out};
    rb->d.n_in = nin;
    rb->d.n_scaled = int(En->n_scaled);
    for (int q = 0; q < nin; ++q) {
      rb->d.kind[q] = q == il ? 0 : q == im ? 1 : 2;
      rb->d.a[q] = fp(int64_t(q) < En->n_scaled ? En->scale : 1.0);
      if (rb->d.kind[q] == 2) {
        rb->slot[q] = int(rb->in.size());
        rb->in.push_back(En->in[size_t(q)]);
      }
    }
    rb->out = En->out;
    rb->d.fn = Ac->fn;
    rb->d.cst = Ac->cst;
    rb->d.K = K;
    rb->d.H = H;
    rb->d.UW = UW;
    rb->d.scale = En->scale;
    rb->d.shift = En->shift;
    rb->d.b2 = 0;
    for (auto& bb : L2->bias) rb->d.b2 = fuse_download(bb.second.p, 1)[0];
    for (auto& bb : L1->bias) rb->b1.upload(fuse_download(bb.second.p, size_t(H)));
    rb->A.upload(A);
    rb->w2.upload(w2);
    {
      std::vector<double> e0(std::min(En->e0.n, size_t(nel)));  // (DBuf.n: the capacity)
      if (!e0.empty()) CK(cudaMemcpy(e0.data(), En->e0.p, e0.size() * sizeof(double), cudaMemcpyDeviceToHost));
      rb->e0.upload(e0);
    }
    const std::vector<int> gone = {P->out, v_add, L0->out, v_l1, v_a, L2->out};
    const std::set<int> drop = {iP, iAdd, iL0, iL1, iA, iL2};
    ops[size_t(iS)] = std::move(ra);
    ops[size_t(ie)] = std::move(rb);
    std::vector<std::unique_ptr<COp>> kept;
    for (int i = 0; i < int(ops.size()); ++i)
      if (!drop.count(i)) kept.push_back(std::move(ops[size_t(i)]));
    ops = std::move(kept);
    for (int v : gone) drop_value(v);
    const int u = rb_in_u;
    E.val(u).ir = Irreps{};
    for (auto& op : ops)
      if (op->out == u || op->out == E.E_id) op->declare(E);  // U: UW x 0e
    E.val(u).needs_grad = true;
    if (env_flag("TM_DEBUG")) fprintf(stderr, "fuse: readout tail as one elem_linear and a fused readout (K %d, H %d)\n", K, H);
    changed = true;
    break;
  }

  // ---- bit 1: y = P(x) + S(embed) -> P(x) with a per-element bias S(embed row of the species)
  for (int ia = 0; (mask & 2) && ia < int(ops.size()); ++ia) {
    COp& ad = *ops[size_t(ia)];
    if (ad.tag != "add" || ad.in.size() != 2 || ad.in[0] == ad.in[1] || listed(ad.out)) continue;
    int iP = -1, iS = -1, iEm = -1;
    for (int q = 0; q < 2; ++q) {
      const int p = producer(ad.in[size_t(q)]);
      CLinear* L = p >= 0 ? fuse_linear(ops[size_t(p)].get()) : nullptr;
      if (!L) continue;
      const int pe = producer(L->in[0]);
      if (pe >= 0 && ops[size_t(pe)]->tag == "embed" && dynamic_cast<CEmbed*>(ops[size_t(pe)].get()) && iS < 0) {
        iS = p;
        iEm = pe;
      } else if (L->tag == "linear" && !L->per_elem && iP < 0) {
        iP = p;
      }
    }
    if (iP < 0 || iS < 0) {
      if (env_flag("TM_DEBUG")) {
        std::string t;
        for (int u : ad.in) {
          const int p = producer(u);
          t += p < 0 ? std::string(" -") : " " + ops[size_t(p)]->tag + (fuse_linear(ops[size_t(p)].get()) ? "" : "*");
        }
        fprintf(stderr, "fuse: add not folded (inputs from%s)\n", t.c_str());
      }
      continue;
    }
    CLinear* P = fuse_linear(ops[size_t(iP)].get());
    CLinear* S = fuse_linear(ops[size_t(iS)].get());
    auto* Em = static_cast<CEmbed*>(ops[size_t(iEm)].get());
    const char* why = !sole(P->out) || !sole(S->out) ? "other readers" : !P->bias.empty() ? "the linear has a bias"
                      : !same_ir(P->ir_out, S->ir_out) || !same_ir(E.val(ad.out).ir, P->ir_out) ? "irreps differ"
                      : !same_ir(S->ir_in, Em->ir) || S->paths.empty() ? "not the embedding's linear" : nullptr;
    if (why) {
      if (env_flag("TM_DEBUG")) fprintf(stderr, "fuse: embedding linear not folded (%s)\n", why);
      continue;
    }
    const int ob = S->paths[0].second;
    bool ok = scalar_block(P->ir_out, ob);
    for (const auto& [bi, bo] : S->paths) ok = ok && bo == ob && scalar_block(S->ir_in, bi);
    for (const auto& bb : S->bias) ok = ok && bb.first == ob;
    const int nel = E.n_elements, D = int(Em->ir.dim), mo = P->ir_out.b[size_t(ob)].mul;
    if (!ok || int64_t(Em->table.n) < int64_t(nel) * D) {  // (DBuf.n: the capacity)
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "fuse: embedding linear not folded (%s)\n", ok ? "embedding table size" : "not scalar blocks");
      continue;
    }
    std::vector<double> tab(size_t(nel) * mo, 0.0);
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (E.sm100 && S->per_elem && S->paths.size() == 1 && S->bias.empty() && D == 128 && mo == 128 &&
        nel >= 8 && nel <= 128 && S->ir_in.b.size() == 1 && S->W[0].n >= size_t(nel) * 128 * 128) {
      DBuf<double> tmp;
      tmp.ensure_exact(tab.size());
      k_prepare_embedding_bias<<<nel, 128, 0, E.stream>>>(Em->table.p, S->W[0].p, tmp.p);
      CK(cudaGetLastError());
      CK(cudaMemcpyAsync(tab.data(), tmp.p, tab.size() * sizeof(double), cudaMemcpyDeviceToHost, E.stream));
      CK(cudaStreamSynchronize(E.stream));
      if (env_flag("TM_PROFILE")) fprintf(stderr, "CUDA prepared embedding bias directly\n");
    } else
#endif
    {
      const std::vector<double> T = fuse_download(Em->table.p, size_t(nel) * size_t(D));
      for (int e = 0; e < nel; ++e) {
        double* t = tab.data() + size_t(e) * mo;
        for (size_t k = 0; k < S->paths.size(); ++k) {
          const auto& Bi = S->ir_in.b[size_t(S->paths[k].first)];
          const std::vector<double> w = fuse_weights(*S, k, S->per_elem ? e : 0);
          for (int c = 0; c < mo; ++c) {
            double s = 0;
            for (int i = 0; i < Bi.mul; ++i) s += T[size_t(e) * D + size_t(Bi.off) + size_t(i)] * w[size_t(i) * mo + c];
            t[c] += s;
          }
        }
        for (const auto& bb : S->bias) {
          const std::vector<double> b = fuse_download(bb.second.p, size_t(mo));
          for (int c = 0; c < mo; ++c) t[c] += b[size_t(c)];
        }
      }
    }
    fuse_flush(tab);
    P->ebias.upload(tab);
    P->ebias_block = ob;
    P->ebias_h = tab;
    const int old_p = P->out, old_s = S->out, h0 = S->in[0];
    P->out = ad.out;
    std::set<int> drop = {ia, iS};
    if (readers(h0) == 1 && !listed(h0)) drop.insert(iEm);  // (S was the embedding's only reader)
    std::vector<std::unique_ptr<COp>> kept;
    for (int i = 0; i < int(ops.size()); ++i)
      if (!drop.count(i)) kept.push_back(std::move(ops[size_t(i)]));
    ops = std::move(kept);
    drop_value(old_p);
    drop_value(old_s);
    if (drop.count(iEm)) drop_value(h0);
    if (env_flag("TM_DEBUG")) fprintf(stderr, "fuse: embedding linear as a per-element bias (%d columns)\n", mo);
    changed = true;
    ia = -1;  // (indices moved: look again)
  }
  if (!changed) return;
  for (size_t i = 0; i < ops.size(); ++i) ops[i]->order = int(i);
  E.plan_key[0] = -1;
  E.stale_graph();
}

// The terminal scalar projection's consumer can run both passes in
// place. The hook declines requests for intermediates and incompatible
// schedules, leaving the usual linear dispatch intact.
bool linear_readout_bind(COp& op, std::function<bool(CudaEngineImpl&, bool)> hook) {
  auto* L = dynamic_cast<CLinear*>(&op);
  if (!L || L->fold || L->per_elem || L->fold_hook || L->in.size() != 1 || !L->bias.empty() || L->ebias.p ||
      L->ir_in.b.size() != 2 || L->ir_out.b.size() != 1 || L->paths.size() != 2 ||
      L->paths[0] != std::make_pair(0, 0) || L->paths[1] != std::make_pair(1, 0)) return false;
  for (const auto* ir : {&L->ir_in, &L->ir_out})
    for (const auto& b : ir->b)
      if (b.mul != 128 || b.l != 0) return false;
  L->fold_hook = std::move(hook);
  return true;
}

bool linear_readout_args(CudaEngineImpl& E, COp& op, const fp** weights) {
  auto* L = dynamic_cast<CLinear*>(&op);
  if (!L || L->W.size() != 2 || L->Wt.size() != 2 || L->ls_kcd != 2 || L->fold || L->per_elem ||
      L->in.size() != 1 || !L->bias.empty() || L->ebias.p) return false;
  const auto& X = E.val(L->in[0]);
  const auto& Y = E.val(L->out);
  if (L->use_tc(E, X.data.p, Y.data.p) || L->use_tc(E, Y.grad.p, X.grad.p, true) ||
      !L->use_small(E, X.data.p, Y.data.p) || !L->use_small(E, Y.grad.p, X.grad.p)) return false;
  // Upper bound the CTA count of either pass before the split. Both
  // must select four K groups and 64-column chunks in run_small.
  const int64_t ct = (E.g.N + 31) / 32 * 8;
  if (ct * 2 > int64_t(E.n_sm) * L->ls_cta) return false;
  for (int k = 0; k < 2; ++k) {
    weights[k] = L->W[k].p;
    weights[2 + k] = L->Wt[k].p;
    if (!weights[k] || !weights[2 + k]) return false;
  }
  return true;
}

const int32_t* linear_projection_columns(const COp& op) {
  const auto* l = dynamic_cast<const CLinear*>(&op);
  return l && l->projected_order.size() == 128 ? l->projected_order.data() : nullptr;
}

bool linear_trim40(const COp& op) {
  const auto* l = dynamic_cast<const CLinear*>(&op);
  return l && l->trim40;
}

bool linear_fold(COp& op, LinearFoldView& f, std::function<bool(CudaEngineImpl&, bool)> hook) {
  auto* L = dynamic_cast<CLinear*>(&op);
  // (an elem_linear when the conv basis can take its per-element weights, TM_CONV_BASIS_ELEM, #746; 0 off)
  static const bool elem_on = env_int("TM_CONV_BASIS_ELEM", 1) != 0;
  if (!L || (L->per_elem && (!elem_on || L->fp32_exact)) || !L->bias.empty() || L->ebias.p ||
      L->in.size() != (L->fold ? 2u : 1u))
    return false;
  f.per_elem = L->per_elem;
  f.trim40 = L->trim40;
  f.taken = [L] { return L->in.size() != (L->fold ? 2u : 1u); };
  f.div_fwd = [L](CudaEngineImpl& E, fp* y) {
    if (L->fold) L->fold->forward_inplace(E, y);
  };
  f.div_bwd = [L](CudaEngineImpl& E, bool scale_g) {  // (as CLinear::backward: g scaled in place, or by the products)
    if (L->fold) L->fold->backward(E, E.val(L->out).data.p, E.val(L->out).grad.p, scale_g, L->ovw(1));
  };
  f.div_scale = [L](CudaEngineImpl& E, LinScale& sc) {
    // (TM_SYMCON_DIV: dE/dy already scaled, no second scale; TM_SYMCON_DIVF: the forward leaves the scale to y's reader)
    if (!L->fold || L->fold->by_consumer || L->fold->fwd_by_consumer) return false;
    sc.rs = E.val(L->fold->rho).data.p;
    sc.a = L->fold->a;
    sc.b = L->fold->b;
    return true;
  };
  f.ir_in = &L->ir_in;
  f.ir_out = &L->ir_out;
  f.paths = L->paths;
  f.W.clear();
  for (const auto& w : L->W) f.W.push_back(w.p);
  L->fold_hook = std::move(hook);
  return true;
}

// TM_LIN_COMPOSE (#763; 0 off): a plain linear P (no per-element weights, bias, folded node_div or hook) whose
// output is read only by linears and elem_linears (as their one input) and is no output of the call is composed
// into them: each reader R reads P's input instead, with the weights W_P W_R of every path pair through P's output
// blocks (float64 products of the program's weights, rounded once; per element for an elem_linear), and P goes.
// P's products and its pass over the features are saved, forward and backward (MACE-MPA-0: the first layer's
// product linear into the second layer's up and skip linears and the first readout). A linear of a conv's output
// stays (the conv basis may fold it). In program order, before any plan and before the convs' preparation.
// A per-element bias on P's output (#760's CLinear::ebias: MACE-MP-0's first skip connection, after fuse_node_ops)
// goes through the readers too (#764): each reader that takes a path out of P's bias block (at most one; its output
// block is then a scalar block) gets the per-element bias b_P W_R on that output block, added to its own per-element
// bias there (one per linear: a reader with one on another block keeps P) and its shared bias there (moved into the
// table), all in float64 and rounded once. MACE-MP-0: the first product linear goes into the second layer's up
// linear and the readout tail's elem_linear, as symmetrix composes them (its H1).
static bool elem_bias(const CLinear& L) { return L.ebias.p != nullptr; }

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Compose large element batches at load time. Preserve path and reduction order.
// Match the host GCC build's default contraction on FMA and non-FMA targets.
template <bool Fuse>
static __global__ void k_compose_elements(int n, int mi, int mm, int mo, const double* p, const double* r, double* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int c = i % mo, row = i / mo, a = row % mi, e = row / mi;
  double v = out[i];
  for (int m = 0; m < mm; ++m) {
    const double x = p[a * mm + m], y = r[(e * mm + m) * mo + c];
    if constexpr (Fuse) v = __fma_rn(x, y, v);
    else v = __dadd_rn(v, __dmul_rn(x, y));
  }
  out[i] = v;
}

static bool compose_elements(CudaEngineImpl& E, size_t ne, size_t mi, size_t mm, size_t mo,
                             const double* p, const double* r, double* out) {
  if (!E.sm100 || ne < 8 || ne > 128 || mi > 256 || mm > 256 || mo > 256 || ne * mi * mm * mo < 8388608)
    return false;
  const size_t np = mi * mm, nr = ne * mm * mo, n = ne * mi * mo;
  const size_t bytes = (np + nr + n) * sizeof(double);
  size_t free_bytes, total;
  CK(cudaMemGetInfo(&free_bytes, &total));
  if (bytes > free_bytes / 2) return false;
  DBuf<double> tmp;
  tmp.ensure_exact(np + nr + n);
  double* dp = tmp.p;
  double* dr = dp + np;
  double* dst = dr + nr;
  CK(cudaMemcpyAsync(dp, p, np * sizeof(double), cudaMemcpyHostToDevice, E.stream));
  CK(cudaMemcpyAsync(dr, r, nr * sizeof(double), cudaMemcpyHostToDevice, E.stream));
  CK(cudaMemcpyAsync(dst, out, n * sizeof(double), cudaMemcpyHostToDevice, E.stream));
  k_compose_elements<host_fma><<<unsigned((n + 255) / 256), 256, 0, E.stream>>>(
      int(n), int(mi), int(mm), int(mo), dp, dr, dst);
  CK(cudaGetLastError());
  CK(cudaMemcpyAsync(out, dst, n * sizeof(double), cudaMemcpyDeviceToHost, E.stream));
  CK(cudaStreamSynchronize(E.stream));
  return true;
}

// Once the node_div is folded into an element linear its weights cannot
// feed a further composition. For one product per destination, write the
// final device storage directly instead of staging through a host matrix.
template <bool Fuse, class Out = fp>
static __global__ void k_fold_product(const double* p, const double* r, Out* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int e = i / (128 * 128), a = (i / 128) % 128, c = i % 128;
  double v = 0.;
  for (int m = 0; m < 128; ++m) {
    const double x = p[a * 128 + m], y = r[(e * 128 + m) * 128 + c];
    if constexpr (Fuse) v = __fma_rn(x, y, v);
    else v = __dadd_rn(v, __dmul_rn(x, y));
  }
  out[i] = fabs(v) < double(std::numeric_limits<Out>::min()) ? Out(0) : Out(v);
}

static bool fold_products(CudaEngineImpl& E, const CLinear& P, CLinear& R, size_t nel) {
  if (!E.sm100 || nel < 8 || nel > 128 || P.paths.empty() || P.paths.size() != R.paths.size()) return false;
  std::vector<std::pair<int, int>> paths;
  std::vector<std::pair<size_t, size_t>> products;
  for (size_t kp = 0; kp < P.paths.size(); ++kp)
    for (size_t kr = 0; kr < R.paths.size(); ++kr) {
      const auto [bi, bm] = P.paths[kp];
      if (R.paths[kr].first != bm) continue;
      const int bo = R.paths[kr].second;
      if (P.ir_in.b[size_t(bi)].mul != 128 || P.ir_out.b[size_t(bm)].mul != 128 ||
          R.ir_out.b[size_t(bo)].mul != 128 ||
          std::find(paths.begin(), paths.end(), std::make_pair(bi, bo)) != paths.end())
        return false;
      paths.emplace_back(bi, bo);
      products.emplace_back(kp, kr);
    }
  if (products.size() != R.paths.size()) return false;
  constexpr size_t n = 128 * 128;
  const size_t tmp_bytes = sizeof(fp) == sizeof(double) ? 0 : (1 + nel) * n * sizeof(double);
  size_t avail, total;
  CK(cudaMemGetInfo(&avail, &total));
  if (tmp_bytes + nel * n * products.size() * sizeof(fp) > avail / 2) return false;
  DBuf<double> tmp;
  if (tmp_bytes) tmp.ensure_exact(tmp_bytes / sizeof(double));
  std::vector<DBuf<fp>> weights(products.size());
  DBuf<double> exact;  // (the products unrounded, for the tcgen05 kernel)
  const bool tc5 = tc5_wanted(E) && size_t(E.n_elements) == nel && R.per_elem && !R.fp32_exact &&
                   R.tc5_room(E, paths, P.ir_in, R.ir_out);
  if (tc5) exact.ensure_exact(nel * n);
  for (size_t k = 0; k < products.size(); ++k) {
    const auto [kp, kr] = products[k];
    weights[k].ensure_exact(nel * n);
    const double *p, *r;
    if constexpr (sizeof(fp) == sizeof(double)) {
      p = reinterpret_cast<const double*>(P.W[kp].p);
      r = reinterpret_cast<const double*>(R.W[kr].p);
    } else {
      // The source model is double precision even in mixed and fp32 modes.
      CK(cudaMemcpyAsync(tmp.p, P.W_h[kp].data(), n * sizeof(double), cudaMemcpyHostToDevice, E.stream));
      CK(cudaMemcpyAsync(tmp.p + n, R.W_h[kr].data(), nel * n * sizeof(double), cudaMemcpyHostToDevice, E.stream));
      p = tmp.p;
      r = tmp.p + n;
    }
    k_fold_product<host_fma><<<unsigned(nel * n / 256), 256, 0, E.stream>>>(p, r, weights[k].p);
    CK(cudaGetLastError());
    if (tc5) {
      k_fold_product<host_fma><<<unsigned(nel * n / 256), 256, 0, E.stream>>>(p, r, exact.p);
      R.tc5_pack_path(E, paths, P.ir_in, R.ir_out, k, exact.p);
    }
  }
  CK(cudaStreamSynchronize(E.stream));
  R.W = std::move(weights);
  R.W_h.clear();
  R.paths = std::move(paths);
  R.ir_in = P.ir_in;
  if (env_flag("TM_PROFILE")) fprintf(stderr, "CUDA prepared %zu folded products directly\n", R.paths.size());
  return true;
}
#endif

// TM_LIN_COMPOSE_DIV (#746; 0 off): a linear P with a folded node_div (fold_node_divs; no per-element weights, bias or
// hook) whose output is read by one elem_linear R alone (one input, no bias, nothing folded) and is no output of the
// call is composed into R: R reads P's input with the weights W_P W_R[e] of every path pair through P's output blocks
// (float64 products of the program's weights, rounded once) and takes P's node_div, y = x W_P W_R[e] / (a rho + b):
// a per-node scale commutes with a linear map without bias, so that is P's output / (a rho + b) through R's weights,
// and dE/drho, summed over R's output instead of P's, is the same value. P goes. MACE-MPA-0: the first layer's message
// linear and its element-dependent skip linear (symmetrix's A0 weights) as one per-element linear of the conv output,
// one product per path instead of two, forward and backward. Called by compose_linears (program order, before any plan
// and before the convs' preparation: the conv basis can fold R, TM_CONV_BASIS_FOLD).
static void compose_div_linears(CudaEngineImpl& E) {
  static const bool on = env_int("TM_LIN_COMPOSE_DIV", 1) != 0;
  if (!on) return;
  auto& ops = E.ops;
  const size_t nel = size_t(std::max(E.n_elements, 1));
  auto listed = [](const std::vector<int>& v, int k) { return std::find(v.begin(), v.end(), k) != v.end(); };
  auto reader = [&](int v) {  // the one op reading v, or -1
    int r = -1, n = 0;
    for (int i = 0; i < int(ops.size()); ++i)
      for (int u : ops[size_t(i)]->in)
        if (u == v) r = i, ++n;
    return n == 1 ? r : -1;
  };
  auto pair = [&](int j, CLinear*& P, CLinear*& R) {
    P = dynamic_cast<CLinear*>(ops[size_t(j)].get());
    R = nullptr;
    if (!P || !P->fold || P->fold_hook || P->per_elem || !P->bias.empty() || elem_bias(*P) || P->in.size() != 2 ||
        P->in[0] == P->out || P->W_h.size() != P->paths.size() || listed(E.out_values, P->out) ||
        listed(E.grad_out_values, P->out))
      return false;
    const int i = reader(P->out);
    if (i < 0) return false;
    R = dynamic_cast<CLinear*>(ops[size_t(i)].get());
    if (!R || !R->per_elem || R->fold || R->fold_hook || !R->bias.empty() || elem_bias(*R) || R->fp32_exact ||
        R->in.size() != 1 || R->in[0] != P->out || R->W_h.size() != R->paths.size() || !same_ir(P->ir_out, R->ir_out))
      return false;  // (same output irreps: the node_div's block table is P's output's)
    for (size_t k = 0; k < P->paths.size(); ++k)
      if (P->W_h[k].size() != size_t(P->ir_in.b[size_t(P->paths[k].first)].mul) *
                                  size_t(P->ir_out.b[size_t(P->paths[k].second)].mul))
        return false;
    for (size_t k = 0; k < R->paths.size(); ++k)
      if (R->W_h[k].size() != nel * size_t(R->ir_in.b[size_t(R->paths[k].first)].mul) *
                                  size_t(R->ir_out.b[size_t(R->paths[k].second)].mul))
        return false;
    return true;
  };
  bool any = false;
  for (int j = 0; !any && j < int(ops.size()); ++j) {
    CLinear *P, *R;
    any = pair(j, P, R);
  }
  if (!any) return;
  E.reorder_ops(false);  // program order (a tiled plan may have moved ops); the next plan orders them again
  for (int j = 0; j < int(ops.size()); ++j) {
    CLinear *P, *R;
    if (!pair(j, P, R)) continue;
    const int v = P->out;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (!fold_products(E, *P, *R, nel))
#endif
    {
      std::vector<std::pair<int, int>> np;
      std::vector<std::vector<double>> nw;
      for (size_t kp = 0; kp < P->paths.size(); ++kp)
        for (size_t kr = 0; kr < R->paths.size(); ++kr) {
          const auto [bi, bm] = P->paths[kp];
          if (R->paths[kr].first != bm) continue;
          const int bo = R->paths[kr].second;
          const size_t MI = size_t(P->ir_in.b[size_t(bi)].mul), MM = size_t(P->ir_out.b[size_t(bm)].mul),
                       MO = size_t(R->ir_out.b[size_t(bo)].mul);
          size_t q = 0;
          while (q < np.size() && np[q] != std::make_pair(bi, bo)) ++q;
          if (q == np.size()) {
            np.push_back({bi, bo});
            nw.emplace_back(nel * MI * MO, 0.0);
          }
          const double* wp = P->W_h[kp].data();
          const double* weights = R->W_h[kr].data();
          double* product = nw[q].data();
#if defined(__CUDACC__) && !defined(__HIPCC__)
          if (compose_elements(E, nel, MI, MM, MO, wp, weights, product)) continue;
#endif
          // Each species owns a separate matrix. Keep the path order and
          // the summation order within each output entry unchanged.
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (nel >= 8 && nel * MI * MM * MO >= 8388608)
#endif
          for (size_t e = 0; e < nel; ++e) {
            const double* wr = weights + e * MM * MO;
            double* o = product + e * MI * MO;
            for (size_t a = 0; a < MI; ++a)
              for (size_t m = 0; m < MM; ++m) {
                const double f = wp[a * MM + m];
                for (size_t c = 0; c < MO; ++c) o[a * MO + c] += f * wr[m * MO + c];
              }
          }
        }
      for (auto& w : nw) fuse_flush(w);
      R->ir_in = P->ir_in;
      R->paths = np;
      R->W_h = std::move(nw);
      R->W.clear();
      for (const auto& w : R->W_h) {
        DBuf<fp> d;
        d.upload(w);
        R->W.push_back(std::move(d));
      }
    }
    R->set_ok();  // (compose_div_linears)
    R->in = P->in;  // (x, rho)
    R->fold = std::move(P->fold);
    DValue& V = E.val(v);  // never computed (as a folded node_div's output)
    V.folded = true;
    V.needs_grad = false;
    V.kind = Kind::NodeFeat;
    V.ir = Irreps{};
    V.data = Slot{};
    V.grad = Slot{};
    if (env_flag("TM_DEBUG")) fprintf(stderr, "linears: a linear with a folded node_div composed into its elem_linear\n");
    ops.erase(ops.begin() + j);
    --j;
  }
  for (size_t i = 0; i < ops.size(); ++i) ops[i]->order = int(i);
  E.plan_key[0] = -1;
  E.stale_graph();
}

void compose_linears(CudaEngineImpl& E) {
  static const bool on = env_int("TM_LIN_COMPOSE", 1) != 0;
  auto& ops = E.ops;
  const size_t nel = size_t(std::max(E.n_elements, 1));
  auto listed = [](const std::vector<int>& v, int k) { return std::find(v.begin(), v.end(), k) != v.end(); };
  auto readers = [&](int v) {
    std::vector<int> r;
    for (int i = 0; i < int(ops.size()); ++i)
      if (listed(ops[size_t(i)]->in, v)) r.push_back(i);
    return r;
  };
  auto lin = [&](int i) {  // a linear with nothing folded into it, reading one value, its float64 weights kept
    auto* L = dynamic_cast<CLinear*>(ops[size_t(i)].get());
    if (!L || L->fold || L->fold_hook || L->in.size() != 1 || L->W_h.size() != L->paths.size()) return (CLinear*)nullptr;
    if (elem_bias(*L) && (L->ebias_block < 0 || L->ebias_block >= int(L->ir_out.b.size()) ||
                          L->ebias_h.size() != nel * size_t(L->ir_out.b[size_t(L->ebias_block)].mul)))
      return (CLinear*)nullptr;  // (a per-element bias without its float64 table)
    return L;
  };
  // R's paths out of P's per-element bias block (ob), or -1 when R cannot take that bias
  auto bias_path = [&](const CLinear& R, int ob, int& kr) {
    kr = -1;
    for (size_t k = 0; k < R.paths.size(); ++k)
      if (R.paths[k].first == ob) {
        if (kr >= 0) return false;  // (two output blocks: one per-element bias per linear)
        kr = int(k);
      }
    if (kr < 0) return true;  // (no path out of it: nothing to add)
    const int bo = R.paths[size_t(kr)].second;
    if (R.ir_out.b[size_t(bo)].l != 0) return false;
    return !elem_bias(R) || R.ebias_block == bo;
  };
  auto candidate = [&](int j) {  // P = ops[j] composes into its readers
    CLinear* P = lin(j);
    if (!P || P->per_elem || !P->bias.empty() || P->in[0] == P->out || listed(E.out_values, P->out) ||
        listed(E.grad_out_values, P->out))
      return false;
    for (const auto& op : ops)  // (a conv's output: the conv basis folds the linear reading it, TM_CONV_BASIS_FOLD)
      if (op->out == P->in[0] && op->tag == "conv") return false;
    const auto rs = readers(P->out);
    if (rs.empty()) return false;
    for (int i : rs) {
      CLinear* R = lin(i);
      if (!R) return false;
      for (size_t k = 0; k < R->paths.size(); ++k) {  // (an elem_linear: [elements][mul_in][mul_out] per path)
        const size_t mm = size_t(R->ir_in.b[size_t(R->paths[k].first)].mul) *
                          size_t(R->ir_out.b[size_t(R->paths[k].second)].mul);
        if (!mm || R->W_h[k].size() % mm || (!R->per_elem && R->W_h[k].size() != mm)) return false;
        if (R->per_elem && R->W_h[k].size() != nel * mm && elem_bias(*P)) return false;
      }
      int kr;
      if (elem_bias(*P) && !bias_path(*R, P->ebias_block, kr)) return false;
    }
    return true;
  };
  bool any = false;
  for (int j = 0; on && !any && j < int(ops.size()); ++j) any = candidate(j);
  if (any) {
    E.reorder_ops(false);  // program order (a tiled plan may have moved ops); the next plan orders them again
    for (int j = 0; j < int(ops.size()); ++j) {
      if (!candidate(j)) continue;
      CLinear* P = lin(j);
      const int v = P->out, x = P->in[0];
      for (int i : readers(v)) {
        CLinear* R = lin(i);
        // P's per-element bias through R (before R's paths change): b_P[e] W_R[e] on R's output block bo
        int kb = -1, bo = -1;
        std::vector<double> tab;
        if (elem_bias(*P) && bias_path(*R, P->ebias_block, kb) && kb >= 0) {
          bo = R->paths[size_t(kb)].second;
          const size_t MM = size_t(P->ir_out.b[size_t(P->ebias_block)].mul), MO = size_t(R->ir_out.b[size_t(bo)].mul);
          tab = elem_bias(*R) ? R->ebias_h : std::vector<double>(nel * MO, 0.0);
          for (auto it = R->bias.begin(); it != R->bias.end(); ++it)
            if (it->first == bo) {  // (the shared bias on that block joins the table: one bias per segment)
              const std::vector<double> b = fuse_download(it->second.p, MO);
              for (size_t e = 0; e < nel; ++e)
                for (size_t c = 0; c < MO; ++c) tab[e * MO + c] += b[c];
              R->bias.erase(it);
              break;
            }
          for (size_t e = 0; e < nel; ++e) {
            const double* bp = P->ebias_h.data() + e * MM;
            const double* wr = R->W_h[size_t(kb)].data() + (R->per_elem ? e * MM * MO : 0);
            double* t = tab.data() + e * MO;
            for (size_t m = 0; m < MM; ++m)
              for (size_t c = 0; c < MO; ++c) t[c] += bp[m] * wr[m * MO + c];
          }
          fuse_flush(tab);
        }
        std::vector<std::pair<int, int>> np;
        std::vector<std::vector<double>> nw;
        for (size_t kp = 0; kp < P->paths.size(); ++kp)
          for (size_t kr = 0; kr < R->paths.size(); ++kr) {
            const auto [bi, bm] = P->paths[kp];
            if (R->paths[kr].first != bm) continue;
            const int bo2 = R->paths[kr].second;
            const size_t MI = size_t(P->ir_in.b[size_t(bi)].mul), MM = size_t(P->ir_out.b[size_t(bm)].mul),
                         MO = size_t(R->ir_out.b[size_t(bo2)].mul);
            const size_t ne = R->W_h[kr].size() / (MM * MO);
            size_t q = 0;
            while (q < np.size() && np[q] != std::make_pair(bi, bo2)) ++q;
            if (q == np.size()) {
              np.push_back({bi, bo2});
              nw.emplace_back(ne * MI * MO, 0.0);
            }
            const double* wp = P->W_h[kp].data();
#if defined(__CUDACC__) && !defined(__HIPCC__)
            if (compose_elements(E, ne, MI, MM, MO, wp, R->W_h[kr].data(), nw[q].data())) continue;
#endif
            for (size_t e = 0; e < ne; ++e) {
              const double* wr = R->W_h[kr].data() + e * MM * MO;
              double* o = nw[q].data() + e * MI * MO;
              for (size_t a = 0; a < MI; ++a)
                for (size_t m = 0; m < MM; ++m) {
                  const double f = wp[a * MM + m];
                  for (size_t c = 0; c < MO; ++c) o[a * MO + c] += f * wr[m * MO + c];
                }
            }
          }
        R->ir_in = P->ir_in;
        R->paths = np;
        R->W_h = std::move(nw);
        R->W.clear();
        for (const auto& w : R->W_h) {
          DBuf<fp> d;
          d.upload(w);
          R->W.push_back(std::move(d));
        }
        if (bo >= 0) {
          R->ebias.upload(tab);
          R->ebias_block = bo;
          R->ebias_h = std::move(tab);
        }
        R->set_ok();
        R->in[0] = x;
      }
      DValue& V = E.val(v);  // never computed (as a folded node_div's output)
      V.folded = true;
      V.needs_grad = false;
      V.kind = Kind::NodeFeat;
      V.ir = Irreps{};
      V.data = Slot{};
      V.grad = Slot{};
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "linears: a linear composed into its readers%s\n", elem_bias(*P) ? " (with its per-element bias)" : "");
      ops.erase(ops.begin() + j);
      --j;
    }
    for (size_t i = 0; i < ops.size(); ++i) ops[i]->order = int(i);
    E.plan_key[0] = -1;
    E.stale_graph();
  }
  compose_div_linears(E);
  // the readout tail's elem_linear U with a per-element bias (the first product linear's, through U's weights): its
  // column H, the first readout e0 = L0(h), then holds a per-element energy constant, which an fp32 table would round
  // once for every node of the element (a bias in the energy that grows with N); it moves to CReadout's float64 e0s
  for (auto& op : ops) {
    auto* rb = dynamic_cast<CReadout*>(op.get());
    if (!rb || rb->in.size() < 2) continue;
    CLinear* U = nullptr;
    for (auto& o2 : ops)
      if (o2->out == rb->in[1]) U = dynamic_cast<CLinear*>(o2.get());
    const size_t UW = size_t(rb->d.UW), H = size_t(rb->d.H);
    if (!U || !elem_bias(*U) || U->ebias_block != 0 || U->ir_out.b.size() != 1 || size_t(U->ir_out.b[0].mul) != UW ||
        U->ebias_h.size() != nel * UW || H >= UW)
      continue;
    int q0 = -1;
    for (int k = 0; k < rb->d.n_in; ++k)
      if (rb->d.kind[k] == 0) q0 = k;
    if (q0 < 0) continue;
    const double f = q0 < rb->d.n_scaled ? rb->d.scale : 1.0;
    std::vector<double> e0(nel, 0.0);
    const size_t have = std::min(rb->e0.n, nel);  // (DBuf.n: the capacity)
    if (have) CK(cudaMemcpy(e0.data(), rb->e0.p, have * sizeof(double), cudaMemcpyDeviceToHost));
    for (size_t e = 0; e < nel; ++e) {
      e0[e] += f * U->ebias_h[e * UW + H];
      U->ebias_h[e * UW + H] = 0.0;
    }
    rb->e0.upload(e0);
    U->ebias.upload(U->ebias_h);
    if (env_flag("TM_DEBUG")) fprintf(stderr, "linears: the first readout's per-element constant into the energy shifts\n");
  }
  // TM_LIN_EMBED (#764; 0 off, 1 on; on by default, in fp32 too since #746): a linear of the species embedding (MACE's
  // first up linear, scalars in and out) is a per-species constant: an embedding of the table T W (+ its biases;
  // float64, rounded once), a gather per node in place of a GEMM over the nodes. The conv basis takes an embedding
  // input as it takes embed -> linear. In fp32 the GEMM's rounding of that constant reached every atom of a species
  // alike and changed with the kernel (k_lin_small to 768 rows, then the large tiles): MACE-MPA-0 Si energy against
  // fp64 +1e-8 eV/atom at 512 atoms, +1.9e-7 from 4,096. Rounded once it is +6-7e-8 at every size, MACE-MP-0's
  // stress error 5-9x lower, MACE-MPA-0 BaTiO3's energy 10x lower, its stress 4x higher (3e-7; symmetrix 7e-7).
  static const bool emb_on = env_int("TM_LIN_EMBED", 1) != 0;
  bool emb_any = false;
  for (int j = 0; emb_on && j < int(ops.size()); ++j) {
    CLinear* L = lin(j);
    if (!L || listed(E.out_values, L->out) || listed(E.grad_out_values, L->out) || L->ir_out.b.size() != 1 ||
        L->ir_out.b[0].l != 0)
      continue;
    int ie = -1;
    for (int i = 0; i < int(ops.size()); ++i)
      if (ops[size_t(i)]->out == L->in[0]) ie = i;
    auto* Em = ie >= 0 ? dynamic_cast<CEmbed*>(ops[size_t(ie)].get()) : nullptr;
    if (!Em || Em->tag != "embed" || E.val(L->in[0]).needs_grad || Em->ir.b.size() != L->ir_in.b.size()) continue;
    bool ok = int64_t(Em->table.n) >= int64_t(nel) * Em->ir.dim;  // (DBuf.n: the capacity)
    for (size_t b = 0; ok && b < Em->ir.b.size(); ++b)
      ok = Em->ir.b[b].mul == L->ir_in.b[b].mul && Em->ir.b[b].l == 0 && L->ir_in.b[b].l == 0;
    for (size_t k = 0; ok && k < L->paths.size(); ++k)
      ok = L->W_h[k].size() == size_t(L->ir_in.b[size_t(L->paths[k].first)].mul) * size_t(L->ir_out.b[0].mul) *
                                   (L->per_elem ? nel : 1);
    if (!ok) continue;
    const size_t D = size_t(Em->ir.dim), MO = size_t(L->ir_out.b[0].mul);
    const std::vector<double> T = fuse_download(Em->table.p, nel * D);
    std::vector<double> tab(nel * MO, 0.0);
    for (size_t e = 0; e < nel; ++e) {
      double* t = tab.data() + e * MO;
      for (size_t k = 0; k < L->paths.size(); ++k) {
        const auto& Bi = L->ir_in.b[size_t(L->paths[k].first)];
        const double* w = L->W_h[k].data() + (L->per_elem ? e * size_t(Bi.mul) * MO : 0);
        for (int i = 0; i < Bi.mul; ++i) {
          const double x = T[e * D + size_t(Bi.off) + size_t(i)];
          for (size_t c = 0; c < MO; ++c) t[c] += x * w[size_t(i) * MO + c];
        }
      }
      for (const auto& bb : L->bias) {
        const std::vector<double> b = fuse_download(bb.second.p, MO);
        for (size_t c = 0; c < MO; ++c) t[c] += b[c];
      }
      if (elem_bias(*L))
        for (size_t c = 0; c < MO; ++c) t[c] += L->ebias_h[e * MO + c];
    }
    fuse_flush(tab);
    Params pe;
    pe.I["irreps_out"] = {int64_t(MO), 0, int64_t(L->ir_out.b[0].p)};
    pe.F["table"] = tab;
    auto g = make_cuda_node_op("embed", pe);
    g->tag = "embed";
    g->in = Em->in;
    g->out = L->out;
    g->order = L->order;
    const int h0 = L->in[0];
    ops[size_t(j)] = std::move(g);
    int nr = 0;
    for (auto& op : ops)
      for (int u : op->in) nr += u == h0;
    if (nr == 0 && !listed(E.out_values, h0) && !listed(E.grad_out_values, h0)) {  // (the embedding's only reader)
      ops.erase(ops.begin() + ie);
      DValue& V = E.val(h0);
      V.folded = true;
      V.needs_grad = false;
      V.kind = Kind::NodeFeat;
      V.ir = Irreps{};
      V.data = Slot{};
      V.grad = Slot{};
      if (ie < j) --j;
    }
    if (env_flag("TM_DEBUG")) fprintf(stderr, "linears: a linear of the species embedding as an embedding (%d columns)\n", int(MO));
    emb_any = true;
  }
  if (emb_any) {
    for (size_t i = 0; i < ops.size(); ++i) ops[i]->order = int(i);
    E.plan_key[0] = -1;
    E.stale_graph();
  }
  for (auto& op : ops)  // (the float64 weights and bias tables serve only this pass)
    if (auto* L = dynamic_cast<CLinear*>(op.get())) {
      if constexpr (sizeof(fp) == 4) {
        // Graph-only calls can repeat this pass after releasing the host weights.
        if (!L->W_h.empty()) {
          L->projection_columns();
          L->keep_rest(E);
          L->trim40 = E.sm100 && env_flag("TM_PACK_ANGULAR") && L->zero_tail();
        }
      }
#if !defined(__HIPCC__)
      L->tc5_host_weights(E);
#endif
      std::vector<std::vector<double>>().swap(L->W_h);
      std::vector<double>().swap(L->ebias_h);
    }
}

void field_prepare(CudaEngineImpl& E, int64_t S) {
  std::vector<double> h = E.sysin.field;
  if (int64_t(h.size()) != 3 * S) h.assign(size_t(3 * std::max<int64_t>(S, 1)), 0.0);  // none given: zero field
  if (E.field_dev.p && h == E.field_host) return;
  CK(cudaDeviceSynchronize());  // the previous call (or a replayed graph) may still read the buffer
  const double* was = E.field_dev.p;
  E.field_dev.ensure(h.size());
  CK(cudaMemcpy(E.field_dev.p, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice));
  E.field_host = std::move(h);
  if (E.field_dev.p != was) ++E.lr_epoch;  // a captured graph holds the old address: capture again
}

void grad_system_sums(const CudaEngineImpl& E, int id, int64_t S, double* out) {
  const auto& o = E.grad_out_values;
  if (std::find(o.begin(), o.end(), id) == o.end())
    throw std::invalid_argument("grad_system_sums: value " + std::to_string(id) + " is not a gradient output");
  const DValue& v = E.values.at(size_t(id));
  const int64_t N = E.g.N, w = v.width();
  if (!E.outputs_ready || !E.last_grads || !v.needs_grad || !v.grad.p || int64_t(v.grad.n) < N * w)
    throw std::runtime_error("grad_system_sums: no gradient (the last call ran no backward pass)");
  if (S != E.g.S) throw std::invalid_argument("grad_system_sums: S differs from the last call's system count");
  std::fill(out, out + S * w, 0.0);
  if (!N || !w) return;
  CK(cudaSetDevice(E.device));
  CK(cudaStreamSynchronize(E.stream));
  std::vector<fp> gr(static_cast<size_t>(N * w));
  std::vector<int32_t> sys(static_cast<size_t>(N));
  CK(cudaMemcpy(gr.data(), v.grad.p, gr.size() * sizeof(fp), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(sys.data(), E.g.system.p, sys.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  std::vector<int64_t> base, stride;
  node_columns(v.kind == Kind::NodeFeat ? &v.ir : nullptr, w, N, {}, base, stride);
  for (int64_t j = 0; j < N; ++j) {  // serial in the internal node order: deterministic
    const int64_t s = sys[size_t(j)];
    if (s < 0 || s >= S) throw std::runtime_error("grad_system_sums: system index out of range");
    for (int64_t c = 0; c < w; ++c) out[s * w + c] += double(gr[size_t(base[size_t(c)] + j * stride[size_t(c)])]);
  }
}

void launch_act(int64_t n, int fn, fp cst, const fp* x, fp* y, cudaStream_t st) {
  k_act<<<nblocks(n, 256), 256, 0, st>>>(n, fn, cst, x, y);
}

// On a short, untiled graph the first embedding is independent of the
// geometry. Run it in place of the separate geometry error reset.
bool embed_reset(CudaEngineImpl& E, COp* op, const double* src, double* dst, int64_t words) {
  const auto* emb = dynamic_cast<CEmbed*>(op);
  if (!emb || emb->ir.dim != 128 || !emb->table.p || !E.val(emb->out).data.p) return false;
  const int64_t n = E.gv.N * emb->ir.dim;
  if (src && (words <= 0 || words > n)) return false;
  k_embed<true><<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, emb->ir.dim, E.gv.species.p, emb->table.p,
                                                       E.val(emb->out).data.p, E.geometry_error.p, src, dst, words);
  return true;
}

std::unique_ptr<COp> make_cuda_node_op(const std::string& kind, const Params& p) {
  if (kind == "embed") return std::make_unique<CEmbed>(p);
  if (kind == "linear") return std::make_unique<CLinear>(p, false);
  if (kind == "elem_linear") return std::make_unique<CLinear>(p, true);
  if (kind == "add") return std::make_unique<CAdd>();
  if (kind == "act") return std::make_unique<CAct>(p);
  if (kind == "gate") return std::make_unique<CGate>(p);
  if (kind == "nl_gate") return std::make_unique<CNlGate>(p);
  if (kind == "energy") return std::make_unique<CEnergy>(p);
  if (kind == "node_input") return std::make_unique<CNodeInput>(p);
  if (kind == "field_input") return std::make_unique<CFieldInput>(p);
  return nullptr;
}

// Called only on a short-lived loader thread. Querying attributes makes the
// driver load the code objects without launching a kernel or touching weights.
// A failed hint leaves the regular checked launch responsible for diagnostics.
void preload_modules(int device) {
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
      major != 10 || minor != 0 || cudaSetDevice(device) != cudaSuccess) return;
  cudaFuncAttributes attr;
  (void)cudaFuncGetAttributes(&attr, k_embed<false>);
  preload_graph();
  preload_engine();
  preload_conv();
  preload_radial();
}

}  // namespace TM_NS
}  // namespace turbomace
