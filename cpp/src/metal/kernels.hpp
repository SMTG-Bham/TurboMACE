#pragma once
// Metal Shading Language source of the Metal backend, compiled at engine start-up with
// newLibraryWithSource (no offline Metal toolchain needed). It mirrors the generic kernels of
// cpp/src/cuda/cuda_engine.cu in float32: one threadgroup per node (or (node, 32-channel slab)), one
// thread per channel, fixed-order reductions so results are deterministic.
//
// Conventions shared with metal_engine.mm:
//   * all index arrays are int32 (CSR pointers included); feature buffers are block-major [N, 2l+1, mul];
//   * small per-op tables (conv paths, CG entries, ...) live in one int table `tab` and one float table
//     `ftab`; the structs below hold offsets into them;
//   * spline rows are located on the host in float64: loc_idx[e] is the table row (-1 beyond the cutoff),
//     loc_t[e] the position inside the interval and loc_ih[e] the inverse interval length;
//   * struct members are 4-byte int/float only, so the host mirrors have no padding surprises.

namespace turbomace::metal_src {

inline const char* const kCommon = R"MSL(
#include <metal_stdlib>
using namespace metal;
typedef float fp;

inline fp d_act(int fn, fp x) {
  switch (fn) {
    case 1: return x / (1.0f + exp(-x));
    case 2: return tanh(x);
    case 3: return fabs(x);
    case 4: return 1.0f / (1.0f + exp(-x));
    default: return x;
  }
}
inline fp d_dact(int fn, fp x) {
  switch (fn) {
    case 1: {
      const fp s = 1.0f / (1.0f + exp(-x));
      return s * (1.0f + x * (1.0f - s));
    }
    case 2: {
      const fp t = tanh(x);
      return 1.0f - t * t;
    }
    case 3: return x > 0 ? 1.0f : (x < 0 ? -1.0f : 0.0f);
    case 4: {
      const fp s = 1.0f / (1.0f + exp(-x));
      return s * (1.0f - s);
    }
    default: return 1.0f;
  }
}

)MSL"
#include "spline_msl.inc"
R"MSL(
inline fp simd_tree_sum(fp s) {  // fixed-order shuffle tree (deterministic)
  for (ushort o = 16; o > 0; o >>= 1) s += simd_shuffle_down(s, o);
  return s;
}


// ---------------------------------------------------------------- elementwise
kernel void k_zero(device fp* p [[buffer(0)]], constant long& n [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  if (long(i) < n) p[i] = 0.0f;
}
// C[m,n] = alpha A[m,k] op(B) + beta C (row-major, leading dimensions in elements), one thread per element of C:
// the GEMMs with few output columns or a short inner dimension (readouts, their gradients), where an MPS GEMM costs
// 15-110 us of GPU time (113 us for a single output column at any m on an M1 Max).
kernel void k_gemm_small(constant long& m [[buffer(0)]], constant int& n [[buffer(1)]], constant int& k [[buffer(2)]],
                         constant fp& alpha [[buffer(3)]], constant fp& beta [[buffer(4)]],
                         device const fp* A [[buffer(5)]], constant long& lda [[buffer(6)]],
                         device const fp* B [[buffer(7)]], constant long& ldb [[buffer(8)]],
                         constant int& tB [[buffer(9)]], device fp* C [[buffer(10)]], constant long& ldc [[buffer(11)]],
                         uint gi [[thread_position_in_grid]]) {
  const long i = long(gi) / n;
  const int j = int(long(gi) - i * n);
  if (i >= m) return;
  device const fp* a = A + i * lda;
  fp acc = 0.0f;
  if (tB) {
    device const fp* b = B + long(j) * ldb;
    for (int q = 0; q < k; ++q) acc = fma(a[q], b[q], acc);
  } else {
    for (int q = 0; q < k; ++q) acc = fma(a[q], B[long(q) * ldb + j], acc);
  }
  fp r = alpha * acc;
  if (beta != 0.0f) r = fma(beta, C[i * ldc + j], r);
  C[i * ldc + j] = r;
}
// One launch per linear layer and pass (TM_METAL_LIN_FUSED, see MLinear): every irreps block, element range and
// path. A segment is one output block (backward: input block) over one element range, rows x cols row-major at
// Y + y; its terms are the paths into it, each rows x K at X + x times a K x cols weight at W + w (the backward
// uses the pre-transposed weights, so both passes are the same product). A threadgroup (4 simdgroups) owns a
// 32 x 32 (k_lin_fused) or 64 x 32 (k_lin_fused_64) tile of one segment and sums all its terms in simdgroup 8x8
// matrices, operands staged through threadgroup memory 64 / 32 k at a time (zero padded at the edges; the next
// chunk's loads are issued before the current chunk's multiply-adds); the tile is written once, plus the bias
// (forward) or plus the existing gradient (acc, backward).
struct LinSeg { int y, rows, cols, bias, t0, nt; };
struct LinTerm { int x, w, K; };
struct LinTile { int seg, row0, col0; };
// TM x TN output tile, KC k per staged chunk, 128 threads as 2 x 2 simdgroups of (TM / 2) x (TN / 2)
template <int TM, int TN, int KC>
inline void lin_fused_load(device const fp* X, device const fp* W, LinTerm q, LinSeg s, LinTile t, int k0, uint tid,
                           thread fp* va, thread fp* vb) {
  constexpr int NA = TM * KC / 128, NB = KC * TN / 128, SA = 128 / KC, SB = 128 / TN;
  const int ka = int(tid) % KC, ra0 = int(tid) / KC, cb = int(tid) % TN, kb0 = int(tid) / TN;
  const bool ka_ok = k0 + ka < q.K, cb_ok = t.col0 + cb < s.cols;
  device const fp* x = X + q.x + long(t.row0 + ra0) * q.K + (k0 + ka);
  for (int j = 0; j < NA; ++j) va[j] = (ka_ok && t.row0 + ra0 + SA * j < s.rows) ? x[long(SA * j) * q.K] : 0.0f;
  device const fp* w = W + q.w + long(k0 + kb0) * s.cols + (t.col0 + cb);
  for (int j = 0; j < NB; ++j) vb[j] = (cb_ok && k0 + kb0 + SB * j < q.K) ? w[long(SB * j) * s.cols] : 0.0f;
}
template <int TM, int TN, int KC>
inline void lin_fused(device const fp* X, device fp* Y, device const fp* W, device const LinSeg* segs,
                      device const LinTerm* terms, device const LinTile* tiles, int acc, uint tg, uint tid, uint sg,
                      threadgroup fp* smem) {
  constexpr int NA = TM * KC / 128, NB = KC * TN / 128, SA = 128 / KC, SB = 128 / TN;
  constexpr int MR = TM / 16, NR = TN / 16;  // 8x8 accumulators per simdgroup
  threadgroup fp* As = smem;
  threadgroup fp* Bs = smem + TM * KC;
  const LinTile t = tiles[tg];
  const LinSeg s = segs[t.seg];
  const int sr = int(sg) >> 1, sc = int(sg) & 1;
  const int ka = int(tid) % KC, ra0 = int(tid) / KC, cb = int(tid) % TN, kb0 = int(tid) / TN;
  fp va[NA], vb[NB];
  simdgroup_float8x8 c[MR][NR];
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  // the (term, k chunk) steps in order; operands of the next step are loaded while the current one is multiplied
  int ti = s.t0, k0 = 0;
  const int tend = s.t0 + s.nt;
  if (ti < tend) lin_fused_load<TM, TN, KC>(X, W, terms[ti], s, t, k0, tid, va, vb);
  while (ti < tend) {
    for (int j = 0; j < NA; ++j) As[(ra0 + SA * j) * KC + ka] = va[j];
    for (int j = 0; j < NB; ++j) Bs[(kb0 + SB * j) * TN + cb] = vb[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    k0 += KC;
    if (k0 >= terms[ti].K) {
      k0 = 0;
      ++ti;
    }
    if (ti < tend) lin_fused_load<TM, TN, KC>(X, W, terms[ti], s, t, k0, tid, va, vb);
    for (int kk = 0; kk < KC; kk += 8) {
      simdgroup_float8x8 a[MR], b[NR];
      for (int i = 0; i < MR; ++i) simdgroup_load(a[i], As + (sr * (TM / 2) + 8 * i) * KC + kk, KC);
      for (int j = 0; j < NR; ++j) simdgroup_load(b[j], Bs + kk * TN + sc * (TN / 2) + 8 * j, TN);
      for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j) simdgroup_store(c[i][j], smem + (sr * (TM / 2) + 8 * i) * TN + sc * (TN / 2) + 8 * j, TN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = int(tid); i < TM * TN; i += 128) {
    const int r = t.row0 + i / TN, cc = t.col0 + i % TN;
    if (r >= s.rows || cc >= s.cols) continue;
    device fp* y = Y + s.y + long(r) * s.cols + cc;
    fp v = smem[i];
    if (s.bias >= 0) v += W[s.bias + cc];
    if (acc) v += *y;
    *y = v;
  }
}
#define TM_LIN_FUSED_KERNEL(name, TM, TN, KC)                                                                        \
  kernel void name(device const fp* X [[buffer(0)]], device fp* Y [[buffer(1)]], device const fp* W [[buffer(2)]],   \
                   device const LinSeg* segs [[buffer(3)]], device const LinTerm* terms [[buffer(4)]],              \
                   device const LinTile* tiles [[buffer(5)]], constant int& acc [[buffer(6)]],                     \
                   uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],             \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                                                    \
    threadgroup fp smem[TM * KC + KC * TN];                                                                          \
    lin_fused<TM, TN, KC>(X, Y, W, segs, terms, tiles, acc, tg, tid, sg, smem);                                      \
  }
TM_LIN_FUSED_KERNEL(k_lin_fused, 32, 32, 64)     // small graphs: more threadgroups
TM_LIN_FUSED_KERNEL(k_lin_fused_64, 64, 32, 32)  // larger graphs: less operand traffic per multiply-add
kernel void k_fill(constant long& n [[buffer(0)]], constant fp& v [[buffer(1)]],
                   device fp* y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (long(i) < n) y[i] = v;
}
kernel void k_axpy(constant long& n [[buffer(0)]], constant fp& a [[buffer(1)]],
                   device const fp* x [[buffer(2)]], device fp* y [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
  if (long(i) < n) y[i] += a * x[i];
}
kernel void k_add(constant long& n [[buffer(0)]], device const fp* a [[buffer(1)]],
                  device const fp* b [[buffer(2)]], device fp* o [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
  if (long(i) < n) o[i] = a[i] + b[i];
}
kernel void k_embed(constant long& N [[buffer(0)]], constant long& D [[buffer(1)]],
                    device const int* species [[buffer(2)]], device const fp* table [[buffer(3)]],
                    device fp* o [[buffer(4)]], uint gi [[thread_position_in_grid]]) {
  const long i = long(gi);
  if (i >= N * D) return;
  const long n = i / D, d = i % D;
  o[i] = table[long(species[n]) * D + d];
}
kernel void k_bias(constant long& N [[buffer(0)]], constant int& mul [[buffer(1)]],
                   device const fp* b [[buffer(2)]], device fp* y [[buffer(3)]],
                   uint gi [[thread_position_in_grid]]) {
  const long i = long(gi);
  if (i < N * mul) y[i] += b[i % mul];
}
kernel void k_act(constant long& n [[buffer(0)]], constant int& fn [[buffer(1)]],
                  constant fp& cst [[buffer(2)]], device const fp* x [[buffer(3)]],
                  device fp* y [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (long(i) < n) y[i] = cst * d_act(fn, x[i]);
}
kernel void k_act_bwd(constant long& n [[buffer(0)]], constant int& fn [[buffer(1)]],
                      constant fp& cst [[buffer(2)]], device const fp* x [[buffer(3)]],
                      device const fp* gy [[buffer(4)]], device fp* gx [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
  if (long(i) < n) gx[i] += gy[i] * cst * d_dact(fn, x[i]);
}

// ---------------------------------------------------------------- gate (threadgroup per node)
struct GateDev {
  int ns, S0, n_g, fs, fg;
  fp cs, cg;
};
kernel void k_gate(constant long& N [[buffer(0)]], constant GateDev& G [[buffer(1)]],
                   device const int* in_off [[buffer(2)]], device const int* out_off [[buffer(3)]],
                   device const int* gd [[buffer(4)]], device const int* gmul [[buffer(5)]],
                   device const int* goff [[buffer(6)]], device const fp* x [[buffer(7)]],
                   device const fp* gy [[buffer(8)]], device fp* y [[buffer(9)]],
                   device fp* gx [[buffer(10)]], constant int& bwd [[buffer(11)]],
                   uint n_ [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                   uint B [[threads_per_threadgroup]]) {
  const long n = long(n_);
  device const fp* s = x + n * G.S0;
  for (int u = int(tid); u < G.ns; u += int(B)) {
    if (!bwd) y[n * G.ns + u] = G.cs * d_act(G.fs, s[u]);
    else gx[n * G.S0 + u] += gy[n * G.ns + u] * G.cs * d_dact(G.fs, s[u]);
  }
  for (int k = 0; k < G.n_g; ++k) {
    const long d = gd[k], mul = gmul[k];
    device const fp* xb = x + N * in_off[k] + n * d * mul;
    for (long u = tid; u < mul; u += B) {
      const fp z = s[G.ns + goff[k] + u];
      const fp a = G.cg * d_act(G.fg, z);
      if (!bwd) {
        device fp* yb = y + N * out_off[k] + n * d * mul;
        for (long m = 0; m < d; ++m) yb[m * mul + u] = xb[m * mul + u] * a;
      } else {
        device const fp* gyb = gy + N * out_off[k] + n * d * mul;
        device fp* gxb = gx + N * in_off[k] + n * d * mul;
        fp acc = 0;
        for (long m = 0; m < d; ++m) {
          gxb[m * mul + u] += gyb[m * mul + u] * a;
          acc += gyb[m * mul + u] * xb[m * mul + u];
        }
        gx[n * G.S0 + G.ns + goff[k] + u] += acc * G.cg * d_dact(G.fg, z);
      }
    }
  }
}

// ---------------------------------------------------------------- nl_gate (threadgroup per node)
// The NonLinear block's node_div -> add -> gate chain in one pass: y = gate(x), x = m / (a rho + b) + res, where res
// holds only some of x's blocks (roff[k] = its row offset for gated block k, r0off for block 0, -1 when absent).
// x is never stored; the backward recomputes it. Gradients accumulate (+=), like every Metal backward.
struct NlGateDev {
  int ns, S0, n_g, fs, fg, r0off, gm, gr, grho;
  fp cs, cg, a, b;
};
kernel void k_nl_gate(constant long& N [[buffer(0)]], constant NlGateDev& G [[buffer(1)]],
                      device const int* in_off [[buffer(2)]], device const int* out_off [[buffer(3)]],
                      device const int* gd [[buffer(4)]], device const int* gmul [[buffer(5)]],
                      device const int* goff [[buffer(6)]], device const int* roff [[buffer(7)]],
                      device const fp* m [[buffer(8)]], device const fp* rho [[buffer(9)]],
                      device const fp* res [[buffer(10)]], device fp* y [[buffer(11)]],
                      uint n_ [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint B [[threads_per_threadgroup]]) {
  const long n = long(n_);
  const fp inv = 1.0f / (G.a * rho[n] + G.b);
  device const fp* m0 = m + n * G.S0;
  device const fp* q0 = G.r0off >= 0 ? res + N * G.r0off + n * G.S0 : nullptr;
  for (int u = int(tid); u < G.ns; u += int(B)) {
    const fp x = q0 ? m0[u] * inv + q0[u] : m0[u] * inv;
    y[n * G.ns + u] = G.cs * d_act(G.fs, x);
  }
  for (int k = 0; k < G.n_g; ++k) {
    const long d = gd[k], mul = gmul[k], w = d * mul;
    device const fp* xb = m + N * in_off[k] + n * w;
    device const fp* qb = roff[k] >= 0 ? res + N * roff[k] + n * w : nullptr;
    device fp* yb = y + N * out_off[k] + n * w;
    for (long u = tid; u < mul; u += B) {
      const long zi = G.ns + goff[k] + u;
      const fp z = q0 ? m0[zi] * inv + q0[zi] : m0[zi] * inv;
      const fp ag = G.cg * d_act(G.fg, z);
      for (long mm = 0; mm < d; ++mm) {
        const fp xm = xb[mm * mul + u] * inv;
        yb[mm * mul + u] = (qb ? xm + qb[mm * mul + u] : xm) * ag;
      }
    }
  }
}
kernel void k_nl_gate_bwd(constant long& N [[buffer(0)]], constant NlGateDev& G [[buffer(1)]],
                          device const int* in_off [[buffer(2)]], device const int* out_off [[buffer(3)]],
                          device const int* gd [[buffer(4)]], device const int* gmul [[buffer(5)]],
                          device const int* goff [[buffer(6)]], device const int* roff [[buffer(7)]],
                          device const fp* m [[buffer(8)]], device const fp* rho [[buffer(9)]],
                          device const fp* res [[buffer(10)]], device const fp* gy [[buffer(11)]],
                          device fp* gm [[buffer(12)]], device fp* grho [[buffer(13)]], device fp* gres [[buffer(14)]],
                          uint n_ [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                          uint B [[threads_per_threadgroup]]) {
  threadgroup fp wsum[32];
  const long n = long(n_);
  const fp inv = 1.0f / (G.a * rho[n] + G.b);
  device const fp* m0 = m + n * G.S0;
  device const fp* q0 = G.r0off >= 0 ? res + N * G.r0off + n * G.S0 : nullptr;
  const bool gr0 = G.gr && q0;
  fp racc = 0;  // sum of dE/dx * m / (a rho + b): dE/drho = -a racc / (a rho + b)
  for (int u = int(tid); u < G.ns; u += int(B)) {
    const fp mi = m0[u] * inv;
    const fp g = gy[n * G.ns + u] * G.cs * d_dact(G.fs, q0 ? mi + q0[u] : mi);
    if (G.gm) gm[n * G.S0 + u] += g * inv;
    if (gr0) gres[N * G.r0off + n * G.S0 + u] += g;
    racc += g * mi;
  }
  for (int k = 0; k < G.n_g; ++k) {
    const long d = gd[k], mul = gmul[k], w = d * mul;
    device const fp* xb = m + N * in_off[k] + n * w;
    device const fp* qb = roff[k] >= 0 ? res + N * roff[k] + n * w : nullptr;
    device const fp* gyb = gy + N * out_off[k] + n * w;
    device fp* gmb = gm + N * in_off[k] + n * w;
    device fp* grb = gres + N * max(roff[k], 0) + n * w;  // used only when roff[k] >= 0
    const bool grk = G.gr && qb;
    for (long u = tid; u < mul; u += B) {
      const long zi = G.ns + goff[k] + u;
      const fp mz = m0[zi] * inv;
      const fp z = q0 ? mz + q0[zi] : mz;
      const fp ag = G.cg * d_act(G.fg, z);
      fp ac = 0;
      for (long mm = 0; mm < d; ++mm) {
        const long q = mm * mul + u;
        const fp xm = xb[q] * inv;
        const fp g = gyb[q] * ag;
        ac += gyb[q] * (qb ? xm + qb[q] : xm);
        racc += g * xm;
        if (G.gm) gmb[q] += g * inv;
        if (grk) grb[q] += g;
      }
      const fp gz = ac * G.cg * d_dact(G.fg, z);
      if (G.gm) gm[n * G.S0 + zi] += gz * inv;
      if (gr0) gres[N * G.r0off + n * G.S0 + zi] += gz;
      racc += gz * mz;
    }
  }
  if (!G.grho) return;  // uniform
  racc = simd_tree_sum(racc);
  if ((tid & 31) == 0) wsum[tid >> 5] = racc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    fp t = 0;
    for (uint ww = 0; ww < (B >> 5); ++ww) t += wsum[ww];  // fixed order: deterministic
    grho[n] += -G.a * t * inv;
  }
}

// ---------------------------------------------------------------- node_div
kernel void k_node_div(constant long& N [[buffer(0)]], constant int& nb [[buffer(1)]],
                       device const int* boff [[buffer(2)]], device const int* bw [[buffer(3)]],
                       constant fp& a [[buffer(4)]], constant fp& b [[buffer(5)]],
                       device const fp* rho [[buffer(6)]], device const fp* x [[buffer(7)]],
                       device fp* y [[buffer(8)]], uint n_ [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]], uint B [[threads_per_threadgroup]]) {
  const long n = long(n_);
  const fp inv = 1.0f / (a * rho[n] + b);
  for (int k = 0; k < nb; ++k) {
    const long base = N * boff[k] + n * bw[k];
    for (long q = tid; q < bw[k]; q += B) y[base + q] = x[base + q] * inv;
  }
}
kernel void k_node_div_bwd(constant long& N [[buffer(0)]], constant int& nb [[buffer(1)]],
                           device const int* boff [[buffer(2)]], device const int* bw [[buffer(3)]],
                           constant fp& a [[buffer(4)]], constant fp& b [[buffer(5)]],
                           device const fp* rho [[buffer(6)]], device const fp* y [[buffer(7)]],
                           device const fp* gy [[buffer(8)]], device fp* gx [[buffer(9)]],
                           device fp* grho [[buffer(10)]], constant int& has_gx [[buffer(11)]],
                           constant int& has_grho [[buffer(12)]],
                           uint n_ [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]], uint B [[threads_per_threadgroup]]) {
  threadgroup fp wsum[32];
  const long n = long(n_);
  const fp inv = 1.0f / (a * rho[n] + b);
  fp acc = 0;
  for (int k = 0; k < nb; ++k) {
    const long base = N * boff[k] + n * bw[k];
    for (long q = tid; q < bw[k]; q += B) {
      if (has_gx) gx[base + q] += gy[base + q] * inv;
      acc += gy[base + q] * y[base + q];
    }
  }
  if (!has_grho) return;  // uniform
  acc = simd_tree_sum(acc);
  if ((tid & 31) == 0) wsum[tid >> 5] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    fp t = 0;
    for (uint w = 0; w < (B >> 5); ++w) t += wsum[w];  // fixed order: deterministic
    grho[n] += -a * t * inv;
  }
}

// Vectorised node_div (#497, as the CUDA engine's; TM_NODE_DIV=0 for the kernels above): the block table is a kernel
// argument, and the node's features move as float4 when every block offset and width is a multiple of 4 and the
// buffers are 16-byte aligned. The forward is the same arithmetic per element. The backward's per-node sum is
// reduced in the same fixed order (per-thread partials, simdgroup tree, simdgroups in order), but each thread's
// partial covers 4 consecutive elements, so its rounding differs from k_node_div_bwd.
struct NdBlocksDev {
  int nb;
  int off[8], w[8];  // in float4 vectors
};
kernel void k_node_div_v(constant long& N [[buffer(0)]], constant NdBlocksDev& Bk [[buffer(1)]],
                         constant fp& a [[buffer(2)]], constant fp& b [[buffer(3)]],
                         device const fp* rho [[buffer(4)]], device const float4* x [[buffer(5)]],
                         device float4* y [[buffer(6)]], uint n_ [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]], uint B [[threads_per_threadgroup]]) {
  const long n = long(n_);
  const fp inv = 1.0f / (a * rho[n] + b);
  for (int k = 0; k < Bk.nb; ++k) {
    const long base = N * Bk.off[k] + n * Bk.w[k];
    for (long q = tid; q < Bk.w[k]; q += B) y[base + q] = x[base + q] * inv;
  }
}
// node_div forward with rho's edge_sum forward fused in (TM_NODE_DIV=2, the default, when rho has no other reader
// and there is no halo): simdgroup 0 sums the node's edges exactly as k_edge_sum's simdgroup does (lane stride, then
// the same shuffle tree), writes rho[n], and the threadgroup waits for 1 / (a rho + b).
kernel void k_node_div_es_v(constant long& N [[buffer(0)]], constant NdBlocksDev& Bk [[buffer(1)]],
                            constant fp& a [[buffer(2)]], constant fp& b [[buffer(3)]], device fp* rho [[buffer(4)]],
                            device const float4* x [[buffer(5)]], device float4* y [[buffer(6)]],
                            constant long& n_out [[buffer(7)]], constant long& col [[buffer(8)]],
                            device const fp* table [[buffer(9)]], device const int* row_ptr [[buffer(10)]],
                            device const int* loc_idx [[buffer(11)]], device const fp* loc_t [[buffer(12)]],
                            uint n_ [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                            uint B [[threads_per_threadgroup]]) {
  threadgroup fp inv_s;
  const long n = long(n_);
  if (tid < 32) {
    fp s = 0;
    for (int e = row_ptr[n] + int(tid); e < row_ptr[n + 1]; e += 32) {
      const int li = loc_idx[e];
      if (li < 0) continue;
      device const fp* row = table + ulong(li) * 4 * ulong(n_out);
      s += sp_val(row, loc_t[e], col, n_out);
    }
    s = simd_tree_sum(s);
    if (tid == 0) {
      rho[n] = s;
      inv_s = 1.0f / (a * s + b);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const fp inv = inv_s;
  for (int k = 0; k < Bk.nb; ++k) {
    const long base = N * Bk.off[k] + n * Bk.w[k];
    for (long q = tid; q < Bk.w[k]; q += B) y[base + q] = x[base + q] * inv;
  }
}
// es = 1: rho's edge_sum backward fused in (TM_NODE_DIV=2): dE/dr[e] += dE/drho[n] d(rho column)/dr for the node's
// edges, with the same dE/drho value (the zeroed rho gradient plus this op's term) and the same per-edge arithmetic
// as k_edge_sum's backward.
kernel void k_node_div_bwd_v(constant long& N [[buffer(0)]], constant NdBlocksDev& Bk [[buffer(1)]],
                             constant fp& a [[buffer(2)]], constant fp& b [[buffer(3)]],
                             device const fp* rho [[buffer(4)]], device const float4* y [[buffer(5)]],
                             device const float4* gy [[buffer(6)]], device float4* gx [[buffer(7)]],
                             device fp* grho [[buffer(8)]], constant int& has_gx [[buffer(9)]],
                             constant int& has_grho [[buffer(10)]], constant int& es [[buffer(11)]],
                             constant long& n_out [[buffer(12)]], constant long& col [[buffer(13)]],
                             device const fp* table [[buffer(14)]], device const int* row_ptr [[buffer(15)]],
                             device const int* loc_idx [[buffer(16)]], device const fp* loc_t [[buffer(17)]],
                             device const fp* loc_ih [[buffer(18)]], device fp* gr [[buffer(19)]],
                             uint n_ [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                             uint B [[threads_per_threadgroup]]) {
  threadgroup fp wsum[32];
  threadgroup fp go_s;
  const long n = long(n_);
  const fp inv = 1.0f / (a * rho[n] + b);
  fp acc = 0;
  for (int k = 0; k < Bk.nb; ++k) {
    const long base = N * Bk.off[k] + n * Bk.w[k];
    for (long q = tid; q < Bk.w[k]; q += B) {
      const float4 g = gy[base + q];
      if (has_gx) gx[base + q] += g * inv;
      if (has_grho) {
        const float4 v = y[base + q];
        acc += g.x * v.x + g.y * v.y + g.z * v.z + g.w * v.w;
      }
    }
  }
  if (!has_grho) return;  // uniform
  acc = simd_tree_sum(acc);
  if ((tid & 31) == 0) wsum[tid >> 5] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    fp t = 0;
    for (uint w = 0; w < (B >> 5); ++w) t += wsum[w];  // fixed order: deterministic
    const fp g0 = grho[n] + -a * t * inv;
    grho[n] = g0;
    go_s = g0;
  }
  if (!es) return;  // uniform
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const fp go = go_s;
  for (int e = row_ptr[n] + int(tid); e < row_ptr[n + 1]; e += int(B)) {
    const int li = loc_idx[e];
    if (li < 0) continue;
    device const fp* row = table + ulong(li) * 4 * ulong(n_out);
    gr[e] += go * sp_der(row, loc_t[e], loc_ih[e], col, n_out);
  }
}

// ---------------------------------------------------------------- edge_sum (simdgroup per node)
kernel void k_edge_sum(constant long& N [[buffer(0)]], constant long& n_out [[buffer(1)]],
                       constant long& col [[buffer(2)]], device const fp* table [[buffer(3)]],
                       device const int* row_ptr [[buffer(4)]], device const int* loc_idx [[buffer(5)]],
                       device const fp* loc_t [[buffer(6)]], device const fp* loc_ih [[buffer(7)]],
                       device const fp* go [[buffer(8)]], device fp* rho [[buffer(9)]],
                       device fp* gr [[buffer(10)]], constant int& bwd [[buffer(11)]],
                       uint gid [[thread_position_in_grid]]) {
  const long n = long(gid >> 5);
  const int lane = int(gid & 31);
  if (n >= N) return;
  fp s = 0;
  for (int e = row_ptr[n] + lane; e < row_ptr[n + 1]; e += 32) {
    const int li = loc_idx[e];
    if (li < 0) continue;
    device const fp* row = table + ulong(li) * 4 * ulong(n_out);
    if (bwd) gr[e] += go[n] * sp_der(row, loc_t[e], loc_ih[e], col, n_out);
    else s += sp_val(row, loc_t[e], col, n_out);
  }
  if (!bwd) {
    s = simd_tree_sum(s);
    if (lane == 0) rho[n] = s;
  }
}

// ---------------------------------------------------------------- ZBL
struct ZblDev {
  fp c[4];
  fp a_exp, a_pref, r_cut;
  int p;
};
inline void d_poly_cutoff(fp r, fp r_max, int p, thread fp& f, thread fp& df) {
  if (r >= r_max) {
    f = 0;
    df = 0;
    return;
  }
  const fp pf = fp(p);
  const fp u = r / r_max, up = pow(u, pf);
  const fp c1 = (pf + 1.0f) * (pf + 2.0f) / 2.0f, c2 = pf * (pf + 2.0f), c3 = pf * (pf + 1.0f) / 2.0f;
  f = 1.0f - c1 * up + c2 * up * u - c3 * up * u * u;
  df = u == 0 ? 0.0f : (-c1 * pf * up / u + c2 * (pf + 1.0f) * up - c3 * (pf + 2.0f) * up * u) / r_max;
}
inline void d_zbl(constant ZblDev& z, device const fp* radii, device const fp* Zs, int si, int ri, fp r,
                  thread fp& V, thread fp& dV) {
  V = 0;
  dV = 0;
  if (r >= z.r_cut) return;
  const fp B[4] = {3.2f, 0.9423f, 0.4028f, 0.2016f};
  const fp Zu = Zs[si], Zv = Zs[ri];
  const fp a = z.a_pref * 0.529f / (pow(Zu, z.a_exp) + pow(Zv, z.a_exp));
  fp phi = 0, dphi = 0;
  for (int k = 0; k < 4; ++k) {
    const fp t = z.c[k] * exp(-B[k] * r / a);
    phi += t;
    dphi += -B[k] / a * t;
  }
  fp env, denv;
  d_poly_cutoff(r, radii[si] + radii[ri], z.p, env, denv);
  const fp pre = 0.5f * 14.3996f * Zu * Zv;
  V = pre * phi / r * env;
  dV = pre * ((dphi / r - phi / (r * r)) * env + phi / r * denv);
}
kernel void k_zbl(constant long& N [[buffer(0)]], constant ZblDev& z [[buffer(1)]],
                  device const fp* radii [[buffer(2)]], device const fp* Zs [[buffer(3)]],
                  device const int* row_ptr [[buffer(4)]], device const int* snd [[buffer(5)]],
                  device const int* species [[buffer(6)]], device const fp* r [[buffer(7)]],
                  device const fp* go [[buffer(8)]], device fp* o [[buffer(9)]],
                  device fp* gr [[buffer(10)]], constant int& bwd [[buffer(11)]],
                  uint gid [[thread_position_in_grid]]) {
  const long n = long(gid >> 5);
  const int lane = int(gid & 31);
  if (n >= N) return;
  fp s = 0;
  for (int e = row_ptr[n] + lane; e < row_ptr[n + 1]; e += 32) {
    fp V, dV;
    d_zbl(z, radii, Zs, species[snd[e]], species[n], r[e], V, dV);
    if (bwd) gr[e] += go[n] * dV;
    s += V;
  }
  if (!bwd) {
    s = simd_tree_sum(s);
    if (lane == 0) o[n] = s;
  }
}

kernel void k_energy_final(constant long& N [[buffer(0)]], constant fp& scale [[buffer(1)]],
                           device fp* o [[buffer(2)]],
                           uint gi [[thread_position_in_grid]]) {
  const long n = long(gi);
  if (n < N) o[n] *= scale;
}

// ---------------------------------------------------------------- edge MLP (Att block)
struct BasisDev {
  int basis, n_basis, cut_p, transform, apply_cutoff;
  fp prefactor, gcoeff, cut_rmax, tq, tp, ta, talpha;
};
inline void d_basis(constant BasisDev& B, device const fp* bw, device const fp* radii, fp r, int s, int t,
                    device fp* f, device fp* df) {
  fp c, dc;
  d_poly_cutoff(r, B.cut_rmax, B.cut_p, c, dc);
  fp x = r, dx = 1;
  if (B.transform == 1) {
    const fp r0 = 0.5f * (radii[s] + radii[t]), u = r / r0;
    const fp A = B.ta * pow(u, B.tq), Bq = 1.0f + pow(u, B.tq - B.tp);
    const fp dA = B.ta * B.tq * pow(u, B.tq - 1.0f) / r0;
    const fp dB = (B.tq - B.tp) * pow(u, B.tq - B.tp - 1.0f) / r0;
    const fp fq = A / Bq, dfq = (dA * Bq - A * dB) / (Bq * Bq);
    x = 1.0f / (1.0f + fq);
    dx = -dfq * x * x;
  } else if (B.transform == 2) {
    const fp r0 = radii[s] + radii[t];
    const fp p0 = 0.75f * r0, p1 = (4.0f / 3.0f) * r0, m = 0.5f * (p0 + p1);
    const fp al = B.talpha / (p1 - p0), th = tanh(al * (r - m)), sx = 0.5f * (1.0f + th);
    x = p0 + (r - p0) * sx;
    dx = sx + (r - p0) * 0.5f * al * (1.0f - th * th);
  }
  if (B.basis == 0) {
    for (int k = 0; k < B.n_basis; ++k) {
      const fp w = bw[k], wx = w * x;
      fp b, db;
      if (fabs(wx) < 1e-6f) {
        b = B.prefactor * w * (1.0f - wx * wx / 6.0f);
        db = B.prefactor * w * (-w * wx / 3.0f);
      } else {
        b = B.prefactor * sin(wx) / x;
        db = B.prefactor * (w * cos(wx) * x - sin(wx)) / (x * x);
      }
      f[k] = b;
      df[k] = db;
    }
  } else if (B.basis == 1) {
    for (int k = 0; k < B.n_basis; ++k) {
      const fp d = x - bw[k];
      f[k] = exp(B.gcoeff * d * d);
      df[k] = 2.0f * B.gcoeff * d * f[k];
    }
  } else {
    fp T0 = 1, T1 = x, U0 = 1, U1 = 2.0f * x;
    for (int n = 1; n <= B.n_basis; ++n) {
      f[n - 1] = T1;
      df[n - 1] = fp(n) * U0;
      const fp T2 = 2.0f * x * T1 - T0, U2 = 2.0f * x * U1 - U0;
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
kernel void k_mlp_feats(constant long& E [[buffer(0)]], constant BasisDev& B [[buffer(1)]],
                        device const fp* bw [[buffer(2)]], device const fp* radii [[buffer(3)]],
                        device const int* snd [[buffer(4)]], device const int* rcv [[buffer(5)]],
                        device const int* species [[buffer(6)]], device const fp* r [[buffer(7)]],
                        device fp* F [[buffer(8)]], device fp* dF [[buffer(9)]],
                        device fp* cut [[buffer(10)]], device fp* dcut [[buffer(11)]],
                        uint gi [[thread_position_in_grid]]) {
  const long e = long(gi);
  if (e >= E) return;
  d_basis(B, bw, radii, r[e], species[snd[e]], species[rcv[e]], F + e * B.n_basis, dF + e * B.n_basis);
  fp c, dc;
  d_poly_cutoff(r[e], B.cut_rmax, B.cut_p, c, dc);
  cut[e] = c;
  dcut[e] = dc;
}
kernel void k_mlp_addnodes(constant long& E [[buffer(0)]], constant long& H [[buffer(1)]],
                           device const int* snd [[buffer(2)]], device const int* rcv [[buffer(3)]],
                           device const fp* A [[buffer(4)]], device const fp* Bn [[buffer(5)]],
                           device fp* Z [[buffer(6)]], uint gi [[thread_position_in_grid]]) {
  if (long(gi) >= E * H) return;
  const uint e = gi / uint(H), k = gi - e * uint(H);  // 32-bit: the grid position is a uint
  Z[gi] += A[long(snd[e]) * H + k] + Bn[long(rcv[e]) * H + k];
}
kernel void k_mlp_out(constant long& E [[buffer(0)]], constant long& K [[buffer(1)]],
                      constant fp& r_max [[buffer(2)]], constant int& apply_cutoff [[buffer(3)]],
                      device const fp* r [[buffer(4)]], device const fp* cut [[buffer(5)]],
                      device const fp* Hl [[buffer(6)]], device fp* R [[buffer(7)]],
                      uint gi [[thread_position_in_grid]]) {
  if (long(gi) >= E * K) return;
  const uint e = gi / uint(K);  // 32-bit: the grid position is a uint (64-bit division is slow)
  const fp m = r[e] < r_max ? (apply_cutoff ? 1.0f : cut[e]) : 0.0f;
  R[gi] = m * Hl[gi];
}
// the lean edge MLP (#508): the cutoff mask on the last hidden layer, X [E, H] -> Y, so that the last GEMM writes
// R = (m * H) W straight into the edge value
kernel void k_mlp_mask(constant long& E [[buffer(0)]], constant long& H [[buffer(1)]],
                       constant fp& r_max [[buffer(2)]], constant int& apply_cutoff [[buffer(3)]],
                       device const fp* r [[buffer(4)]], device const fp* cut [[buffer(5)]],
                       device const fp* X [[buffer(6)]], device fp* Y [[buffer(7)]],
                       uint gi [[thread_position_in_grid]]) {
  if (long(gi) >= E * H) return;
  const uint e = gi / uint(H);
  const fp m = r[e] < r_max ? (apply_cutoff ? 1.0f : cut[e]) : 0.0f;
  Y[gi] = m * X[gi];
}
// its backward, one simdgroup per edge: G = dE/d(m H) W^T [E, H] (from the GEMM) becomes dE/dH = m G, and
// dE/dm = sum_k H G (unmasked H) feeds dE/dr through the cutoff derivative
kernel void k_mlp_gmask(constant long& E [[buffer(0)]], constant long& H [[buffer(1)]],
                        constant fp& r_max [[buffer(2)]], constant int& apply_cutoff [[buffer(3)]],
                        device const fp* r [[buffer(4)]], device const fp* cut [[buffer(5)]],
                        device const fp* dcut [[buffer(6)]], device const fp* Hh [[buffer(7)]],
                        device fp* G [[buffer(8)]], device fp* gr [[buffer(9)]],
                        uint gi [[thread_position_in_grid]]) {
  const long e = long(gi >> 5);
  const int lane = int(gi & 31);
  if (e >= E) return;  // uniform across the simdgroup
  const bool on = r[e] < r_max;
  const fp m = on ? (apply_cutoff ? 1.0f : cut[e]) : 0.0f;
  fp acc = 0;
  for (long k = lane; k < H; k += 32) {
    const long i = e * H + k;
    acc += Hh[i] * G[i];
    G[i] = m * G[i];
  }
  acc = simd_tree_sum(acc);
  if (lane == 0 && on && !apply_cutoff) gr[e] += dcut[e] * acc;
}
kernel void k_mlp_gout(constant long& E [[buffer(0)]], constant long& K [[buffer(1)]],
                       constant fp& r_max [[buffer(2)]], constant int& apply_cutoff [[buffer(3)]],
                       device const fp* r [[buffer(4)]], device const fp* cut [[buffer(5)]],
                       device const fp* dcut [[buffer(6)]], device const fp* GR [[buffer(7)]],
                       device const fp* Hl [[buffer(8)]], device fp* G [[buffer(9)]],
                       device fp* gr [[buffer(10)]], uint gi [[thread_position_in_grid]]) {
  const long e = long(gi);
  if (e >= E) return;
  const bool on = r[e] < r_max;
  const fp m = on ? (apply_cutoff ? 1.0f : cut[e]) : 0.0f;
  fp acc = 0;
  for (long k = 0; k < K; ++k) {
    G[e * K + k] = m * GR[e * K + k];
    acc += GR[e * K + k] * Hl[e * K + k];
  }
  if (on && !apply_cutoff) gr[e] += dcut[e] * acc;
}
kernel void k_mlp_dact(constant long& n [[buffer(0)]], constant int& fn [[buffer(1)]],
                       constant fp& cst [[buffer(2)]], device const fp* Z [[buffer(3)]],
                       device fp* G [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (long(i) < n) G[i] *= cst * d_dact(fn, Z[i]);
}
kernel void k_mlp_gr(constant long& E [[buffer(0)]], constant int& nb [[buffer(1)]],
                     device const fp* gF [[buffer(2)]], device const fp* dF [[buffer(3)]],
                     device fp* gr [[buffer(4)]], uint gi [[thread_position_in_grid]]) {
  const long e = long(gi);
  if (e >= E) return;
  fp acc = 0;
  for (int k = 0; k < nb; ++k) acc += gF[e * nb + k] * dF[e * nb + k];
  gr[e] += acc;
}
kernel void k_mlp_gnodes(constant long& N [[buffer(0)]], constant long& H [[buffer(1)]],
                         device const int* send_ptr [[buffer(2)]], device const int* send_edges [[buffer(3)]],
                         device const int* row_ptr [[buffer(4)]], device const fp* G [[buffer(5)]],
                         device fp* gA [[buffer(6)]], device fp* gB [[buffer(7)]],
                         constant int& has_a [[buffer(8)]], constant int& has_b [[buffer(9)]],
                         uint gi [[thread_position_in_grid]]) {
  const long i = long(gi);
  if (i >= N * H) return;
  const long n = i / H, k = i % H;
  if (has_a) {
    fp a = 0;
    for (int q = send_ptr[n]; q < send_ptr[n + 1]; ++q) a += G[long(send_edges[q]) * H + k];
    gA[i] += a;
  }
  if (has_b) {
    fp b = 0;
    for (int e = row_ptr[n]; e < row_ptr[n + 1]; ++e) b += G[long(e) * H + k];
    gB[i] += b;
  }
}

// ---------------------------------------------------------------- convolution
struct ConvDev {
  int n_ins, C, nT, nco, nci, slabs, n_in_blk, in_dim, J, use_wm;
  int wstride;
  int o_in_off, o_out_off, o_wcol, o_d1, o_d2, o_sh_off, o_q0, o_eM, o_em1, o_em2;
  int o_tptr, o_pm2, o_comp_ptr, o_grp_k, o_grp_t0, o_grp_t1, o_tm1;
  int o_ic_off, o_ic_d, o_ic_m, o_oc_off, o_oc_d, o_oc_m;
  int o_sk_ptr, o_sm1, o_sg_ptr, o_sord_t, o_sord_M, o_ib_off, o_ib_d;
  int f_ecg, f_pcg;
};

// Per-edge T[t] = sum_p pcg[p] * Y[pm2[p]]: the CG-times-harmonic terms shared by all channels.
inline void conv_stage_T(constant ConvDev& c, device const int* tab, device const fp* ftab,
                         device const fp* Ye, threadgroup fp* Ts, int u, int B) {
  device const int* tptr = tab + c.o_tptr;
  device const int* pm2 = tab + c.o_pm2;
  device const fp* pcg = ftab + c.f_pcg;
  for (int t = u; t < c.nT; t += B) {
    fp a = 0;
    for (int p = tptr[t]; p < tptr[t + 1]; ++p) a += pcg[p] * Ye[pm2[p]];
    Ts[t] = a;
  }
}

// Forward. A threadgroup is (node n, 32-channel slab); lane = channel, simdgroup = owner of a subset of the
// output components (cid % 4 == simdgroup), so accumulators never conflict. Barriers separate staging
// from consumption and stop the next edge from overwriting the single-buffered inputs.
kernel void k_conv_fwd(constant long& N [[buffer(0)]], constant ConvDev& c [[buffer(1)]],
                       device const int* tab [[buffer(2)]], device const fp* ftab [[buffer(3)]],
                       device const fp* table [[buffer(4)]], constant long& n_out [[buffer(5)]],
                       device const int* row_ptr [[buffer(6)]], device const int* snd [[buffer(7)]],
                       device const int* loc_idx [[buffer(8)]], device const fp* loc_t [[buffer(9)]],
                       device const fp* Wm [[buffer(10)]], device const fp* Y [[buffer(11)]],
                       constant int& nY [[buffer(12)]], device const fp* H [[buffer(13)]],
                       device fp* O [[buffer(14)]], threadgroup fp* sm [[threadgroup(0)]],
                       uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
  const long n = long(bid) / c.slabs;
  const int slab = int(bid) % c.slabs;
  const int lane = int(tid & 31), wid = int(tid >> 5), B = 128;
  const int C = c.C;
  const int u = slab * 32 + lane;
  const bool ok = u < C;
  const int nco = c.nco, nci = c.nci;
  device const int* wcol = tab + c.o_wcol;
  device const int* ic_off = tab + c.o_ic_off;
  device const int* ic_d = tab + c.o_ic_d;
  device const int* ic_m = tab + c.o_ic_m;
  device const int* oc_off = tab + c.o_oc_off;
  device const int* oc_d = tab + c.o_oc_d;
  device const int* oc_m = tab + c.o_oc_m;
  device const int* comp_ptr = tab + c.o_comp_ptr;
  device const int* grp_k = tab + c.o_grp_k;
  device const int* grp_t0 = tab + c.o_grp_t0;
  device const int* grp_t1 = tab + c.o_grp_t1;
  device const int* tm1 = tab + c.o_tm1;
  threadgroup fp* acc = sm;                // [nco][32]
  threadgroup fp* Tbuf = acc + nco * 32;   // [2][nT]
  threadgroup fp* hs = Tbuf + 2 * c.nT;    // [nci][32]
  threadgroup fp* wsm = hs + nci * 32;     // [n_ins][32]
  for (int i = int(tid); i < nco * 32; i += B) acc[i] = 0;
  int par = 0;
  for (int e = row_ptr[n]; e < row_ptr[n + 1]; ++e) {
    device const fp* row = nullptr;
    fp t = 0;
    const long s = snd[e];
    if (!c.use_wm) {
      const int li = loc_idx[e];
      if (li < 0) continue;  // uniform across the threadgroup
      row = table + ulong(li) * 4 * ulong(n_out);
      t = loc_t[e];
    }
    threadgroup fp* Ts = Tbuf + par * c.nT;
    conv_stage_T(c, tab, ftab, Y + long(e) * nY, Ts, int(tid), B);
    if (ok) {
      for (int cc = wid; cc < nci; cc += 4)
        hs[cc * 32 + lane] = H[N * ic_off[cc] + (s * ic_d[cc] + ic_m[cc]) * long(C) + u];
      for (int k = wid; k < c.n_ins; k += 4)
        wsm[k * 32 + lane] = c.use_wm ? Wm[long(e) * c.wstride + wcol[k] + u] : sp_val(row, t, wcol[k] + u, n_out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    par ^= 1;
    for (int cid = wid; cid < nco; cid += 4) {
      fp a = 0;
      for (int g = comp_ptr[cid]; g < comp_ptr[cid + 1]; ++g) {
        fp o = 0;
        for (int q = grp_t0[g]; q < grp_t1[g]; ++q) o += Ts[q] * hs[tm1[q] * 32 + lane];
        a += wsm[grp_k[g] * 32 + lane] * o;
      }
      acc[cid * 32 + lane] += a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // all warps finished reading hs/wsm
  }
  if (ok) {
    for (int cid = wid; cid < nco; cid += 4)
      O[N * oc_off[cid] + (n * oc_d[cid] + oc_m[cid]) * long(C) + u] = acc[cid * 32 + lane];
  }
}

// Receiver pass of the backward: dE/dY[e] and dE/dr[e]. A threadgroup is (node, chunk): the node's edges
// are split round-robin over J chunks. Each thread keeps its channel's share of (gY[0..nY), gr) in a shared
// column; the channel sum is a simd shuffle tree followed by a fixed-order sum over simdgroups.
kernel void k_conv_bwd_recv(constant long& N [[buffer(0)]], constant ConvDev& c [[buffer(1)]],
                            device const int* tab [[buffer(2)]], device const fp* ftab [[buffer(3)]],
                            device const fp* table [[buffer(4)]], constant long& n_out [[buffer(5)]],
                            device const int* row_ptr [[buffer(6)]], device const int* snd [[buffer(7)]],
                            device const int* loc_idx [[buffer(8)]], device const fp* loc_t [[buffer(9)]],
                            device const fp* loc_ih [[buffer(10)]], device const fp* Wm [[buffer(11)]],
                            device fp* gWm [[buffer(12)]], constant int& has_gwm [[buffer(13)]],
                            device const fp* Y [[buffer(14)]], constant int& nY [[buffer(15)]],
                            device const fp* H [[buffer(16)]], device const fp* GO [[buffer(17)]],
                            device fp* gY [[buffer(18)]], device fp* gr [[buffer(19)]],
                            threadgroup fp* sm [[threadgroup(0)]],
                            uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                            uint Bu [[threads_per_threadgroup]]) {
  const int J = c.J;
  const long n = long(bid) / J;
  const int chunk = int(bid) % J;
  const int u = int(tid), B = int(Bu);
  const int nw = B >> 5, lane = u & 31, wid = u >> 5;
  const int C = c.C;
  const int nv = nY + 1;
  device const int* in_off = tab + c.o_in_off;
  device const int* out_off = tab + c.o_out_off;
  device const int* wcol = tab + c.o_wcol;
  device const int* d1 = tab + c.o_d1;
  device const int* d2 = tab + c.o_d2;
  device const int* sh_off = tab + c.o_sh_off;
  device const int* q0 = tab + c.o_q0;
  device const int* eM = tab + c.o_eM;
  device const int* em1 = tab + c.o_em1;
  device const int* em2 = tab + c.o_em2;
  device const fp* ecg = ftab + c.f_ecg;
  threadgroup fp* col = sm + u;  // col[k * B]
  threadgroup fp* part = sm + long(nv) * B;
  int par = 0;
  for (int e = row_ptr[n] + chunk; e < row_ptr[n + 1]; e += J) {
    device const fp* row = nullptr;
    fp t = 0, ih = 0;
    const long s = snd[e];
    if (!c.use_wm) {
      const int li = loc_idx[e];
      if (li < 0) continue;  // uniform across the threadgroup
      row = table + ulong(li) * 4 * ulong(n_out);
      t = loc_t[e];
      ih = loc_ih[e];
    }
    for (int k = 0; k < nv; ++k) col[k * B] = 0;
    fp grp = 0;
    if (u < C) {
      device const fp* Ye = Y + long(e) * nY;
      for (int k = 0; k < c.n_ins; ++k) {
        const long wc = wcol[k] + u;
        const fp w = c.use_wm ? Wm[long(e) * c.wstride + wc] : sp_val(row, t, wc, n_out);
        const fp dw = c.use_wm ? 0.0f : sp_der(row, t, ih, wc, n_out);
        device const fp* hb = H + N * in_off[k] + s * d1[k] * C + u;
        device const fp* gob = GO + N * out_off[k] + n * d2[k] * C + u;
        fp gw = 0;
        for (int q = q0[k]; q < q0[k + 1]; ++q) {
          const fp hg = hb[long(em1[q]) * C] * gob[long(eM[q]) * C];
          const int m2 = sh_off[k] + em2[q];
          gw += ecg[q] * Ye[m2] * hg;
          col[m2 * B] += ecg[q] * hg * w;
        }
        if (c.use_wm) {
          if (has_gwm) gWm[long(e) * c.wstride + wc] += gw;  // thread-exclusive column
        } else {
          grp += gw * dw;
        }
      }
    }
    col[nY * B] = grp;
    threadgroup fp* pp = part + par * (nv * nw);
    for (int k = 0; k < nv; ++k) {
      fp v = col[k * B];
      v = simd_tree_sum(v);
      if (lane == 0) pp[k * nw + wid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = u; k < nv; k += B) {
      fp v = 0;
      for (int w_ = 0; w_ < nw; ++w_) v += pp[k * nw + w_];
      if (k < nY) gY[long(e) * nY + k] += v;
      else gr[e] += v;
    }
    par ^= 1;
  }
}

// Sender pass of the backward when the receiver pass stored dE/dh per edge (he[e][comp][u]): a plain
// fixed-order sum over the edges of each sender, no spline table or CG work.
kernel void k_conv_gather_he(constant long& N [[buffer(0)]], constant ConvDev& c [[buffer(1)]],
                             device const int* tab [[buffer(2)]], device const int* send_ptr [[buffer(3)]],
                             device const int* send_edges [[buffer(4)]], device const int* loc_idx [[buffer(5)]],
                             device const fp* he [[buffer(6)]], device fp* GH [[buffer(7)]],
                             uint gid [[thread_position_in_grid]]) {
  const long wid = long(gid) >> 5;
  const int lane = int(gid & 31);
  const long s = wid / c.slabs;
  if (s >= N) return;
  const int C = c.C, nci = c.nci;
  const int u = int(wid % c.slabs) * 32 + lane;
  if (u >= C) return;
  device const int* ic_off = tab + c.o_ic_off;
  device const int* ic_d = tab + c.o_ic_d;
  device const int* ic_m = tab + c.o_ic_m;
  for (int cc = 0; cc < nci; ++cc) {
    fp v = 0;
    for (int q = send_ptr[s]; q < send_ptr[s + 1]; ++q) {
      const int e = send_edges[q];
      if (loc_idx[e] < 0) continue;
      v += he[(long(e) * nci + cc) * C + u];
    }
    GH[N * ic_off[cc] + (s * ic_d[cc] + ic_m[cc]) * long(C) + u] += v;
  }
}

// Sender pass of the backward (dE/dH, a gather over the edges grouped by sender), one threadgroup per node:
// every thread owns a channel and the whole per-node accumulator lives in threadgroup memory.
kernel void k_conv_bwd_send_blk(constant long& N [[buffer(0)]], constant ConvDev& c [[buffer(1)]],
                                device const int* tab [[buffer(2)]], device const fp* ftab [[buffer(3)]],
                                device const fp* table [[buffer(4)]], constant long& n_out [[buffer(5)]],
                                device const int* send_ptr [[buffer(6)]], device const int* send_edges [[buffer(7)]],
                                device const int* rcv [[buffer(8)]], device const int* loc_idx [[buffer(9)]],
                                device const fp* loc_t [[buffer(10)]], device const fp* Wm [[buffer(11)]],
                                device const fp* Y [[buffer(12)]], constant int& nY [[buffer(13)]],
                                device const fp* GO [[buffer(14)]], device fp* GH [[buffer(15)]],
                                threadgroup fp* acc [[threadgroup(0)]],  // [in_dim] then Ts[2][nT]
                                uint s_ [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                                uint Bu [[threads_per_threadgroup]]) {
  const long s = long(s_);
  const int u = int(tid), B = int(Bu);
  const int C = c.C;
  device const int* in_off = tab + c.o_in_off;
  device const int* out_off = tab + c.o_out_off;
  device const int* wcol = tab + c.o_wcol;
  device const int* d2 = tab + c.o_d2;
  device const int* sk_ptr = tab + c.o_sk_ptr;
  device const int* sm1 = tab + c.o_sm1;
  device const int* sg_ptr = tab + c.o_sg_ptr;
  device const int* sord_t = tab + c.o_sord_t;
  device const int* sord_M = tab + c.o_sord_M;
  device const int* ib_off = tab + c.o_ib_off;
  device const int* ib_d = tab + c.o_ib_d;
  threadgroup fp* Tbuf = acc + c.in_dim;
  for (int k = u; k < c.in_dim; k += B) acc[k] = 0;
  int par = 0;
  for (int q0 = send_ptr[s]; q0 < send_ptr[s + 1]; ++q0) {
    const int e = send_edges[q0];
    const long n = rcv[e];
    device const fp* row = nullptr;
    fp t = 0;
    if (!c.use_wm) {
      const int li = loc_idx[e];
      if (li < 0) continue;  // uniform
      row = table + ulong(li) * 4 * ulong(n_out);
      t = loc_t[e];
    }
    threadgroup fp* Ts = Tbuf + par * c.nT;
    conv_stage_T(c, tab, ftab, Y + long(e) * nY, Ts, u, B);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    par ^= 1;
    if (u < C) {
      for (int k = 0; k < c.n_ins; ++k) {
        const fp w = c.use_wm ? Wm[long(e) * c.wstride + wcol[k] + u] : sp_val(row, t, wcol[k] + u, n_out);
        device const fp* gob = GO + N * out_off[k] + n * d2[k] * C + u;
        threadgroup fp* gh = acc + in_off[k] + u;
        for (int g = sk_ptr[k]; g < sk_ptr[k + 1]; ++g) {
          fp o = 0;
          for (int q = sg_ptr[g]; q < sg_ptr[g + 1]; ++q) o += Ts[sord_t[q]] * gob[long(sord_M[q]) * C];
          gh[long(sm1[g]) * C] += w * o;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (u < C) {
    for (int b = 0; b < c.n_in_blk; ++b) {
      const long w_ = long(ib_d[b]) * C;
      device fp* dst = GH + N * ib_off[b] + s * w_;
      for (long k = u; k < w_; k += C) dst[k] += acc[ib_off[b] + k];
    }
  }
}

// Sender pass for small systems: a threadgroup is (sender, 32-channel slab); each simdgroup takes every 4th
// edge of the sender and keeps its own accumulators, the 4 partials are summed in fixed order at the end.
kernel void k_conv_bwd_send(constant long& N [[buffer(0)]], constant ConvDev& c [[buffer(1)]],
                            device const int* tab [[buffer(2)]], device const fp* ftab [[buffer(3)]],
                            device const fp* table [[buffer(4)]], constant long& n_out [[buffer(5)]],
                            device const int* send_ptr [[buffer(6)]], device const int* send_edges [[buffer(7)]],
                            device const int* rcv [[buffer(8)]], device const int* loc_idx [[buffer(9)]],
                            device const fp* loc_t [[buffer(10)]], device const fp* Wm [[buffer(11)]],
                            device const fp* Y [[buffer(12)]], constant int& nY [[buffer(13)]],
                            device const fp* GO [[buffer(14)]], device fp* GH [[buffer(15)]],
                            threadgroup fp* sm [[threadgroup(0)]],
                            uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
  const long s = long(bid) / c.slabs;
  const int slab = int(bid) % c.slabs;
  const int lane = int(tid & 31), wid = int(tid >> 5);
  const int C = c.C, nci = c.nci;
  const int u = slab * 32 + lane;
  const bool ok = u < C;
  device const int* out_off = tab + c.o_out_off;
  device const int* in_off = tab + c.o_in_off;
  device const int* wcol = tab + c.o_wcol;
  device const int* d2 = tab + c.o_d2;
  device const int* sk_ptr = tab + c.o_sk_ptr;
  device const int* sm1 = tab + c.o_sm1;
  device const int* sg_ptr = tab + c.o_sg_ptr;
  device const int* sord_t = tab + c.o_sord_t;
  device const int* sord_M = tab + c.o_sord_M;
  device const int* ic_off = tab + c.o_ic_off;
  device const int* ic_d = tab + c.o_ic_d;
  device const int* ic_m = tab + c.o_ic_m;
  threadgroup fp* wbase = sm + long(wid) * (2 * c.nT + long(c.n_ins) * 32);
  threadgroup fp* wsm = wbase + 2 * c.nT;
  threadgroup fp* part = sm + long(4) * (2 * c.nT + long(c.n_ins) * 32);  // [4][nci][32]
  threadgroup fp* acc = part + long(wid) * nci * 32;
  for (int i = 0; i < nci; ++i) acc[i * 32 + lane] = 0;
  int par = 0;
  for (int q0 = send_ptr[s] + wid; q0 < send_ptr[s + 1]; q0 += 4) {
    const int e = send_edges[q0];
    const long n = rcv[e];
    device const fp* row = nullptr;
    fp t = 0;
    if (!c.use_wm) {
      const int li = loc_idx[e];
      if (li < 0) continue;
      row = table + ulong(li) * 4 * ulong(n_out);
      t = loc_t[e];
    }
    threadgroup fp* Ts = wbase + par * c.nT;
    conv_stage_T(c, tab, ftab, Y + long(e) * nY, Ts, lane, 32);
    if (ok)
      for (int k = 0; k < c.n_ins; ++k)
        wsm[k * 32 + lane] = c.use_wm ? Wm[long(e) * c.wstride + wcol[k] + u] : sp_val(row, t, wcol[k] + u, n_out);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    par ^= 1;
    if (ok) {
      for (int k = 0; k < c.n_ins; ++k) {
        const fp w = wsm[k * 32 + lane];
        device const fp* gob = GO + N * out_off[k] + n * d2[k] * C + u;
        threadgroup fp* gh = acc + (in_off[k] / C) * 32 + lane;
        for (int g = sk_ptr[k]; g < sk_ptr[k + 1]; ++g) {
          fp o = 0;
          for (int q = sg_ptr[g]; q < sg_ptr[g + 1]; ++q) o += Ts[sord_t[q]] * gob[long(sord_M[q]) * C];
          gh[long(sm1[g]) * 32] += w * o;
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);  // Ts / wsm are reused by the next edge of this simdgroup
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ok) {
    for (int cc = wid; cc < nci; cc += 4) {
      fp v = 0;
      for (int w_ = 0; w_ < 4; ++w_) v += part[(w_ * nci + cc) * 32 + lane];
      GH[N * ic_off[cc] + (s * ic_d[cc] + ic_m[cc]) * long(C) + u] += v;
    }
  }
}
)MSL";

// Symmetric contraction kernels. Compiled per op with SYM_NCOMP / SYM_NSTORE / SYM_MAXD defined (sizes of the
// thread-private arrays).
inline const char* const kSymcon = R"MSL(
struct SymDev { int C, n_comp, agnostic; };
struct SymBlockDev { int L, n_store, out_off, P; };

inline void sym_gather(constant SymDev& d, device const int* comp_off, device const int* comp_d,
                       device const int* comp_m, device const fp* in, long N, long n, int u, thread fp* X) {
  for (int i = 0; i < d.n_comp; ++i)
    X[i] = in[N * comp_off[i] + (n * comp_d[i] + comp_m[i]) * long(d.C) + u];
}

kernel void k_symcon_fwd(constant long& N [[buffer(0)]], constant SymDev& d [[buffer(1)]],
                         constant SymBlockDev& b [[buffer(2)]], device const int* comp_off [[buffer(3)]],
                         device const int* comp_d [[buffer(4)]], device const int* comp_m [[buffer(5)]],
                         device const int* el_slot [[buffer(6)]], device const int* species [[buffer(7)]],
                         device const int* parent [[buffer(8)]], device const int* last [[buffer(9)]],
                         device const int* pM [[buffer(10)]], device const int* pmono [[buffer(11)]],
                         device const fp* coef [[buffer(12)]], device const fp* in [[buffer(13)]],
                         device fp* O [[buffer(14)]], uint n_ [[threadgroup_position_in_grid]],
                         uint u_ [[thread_position_in_threadgroup]]) {
  const long n = long(n_);
  const int u = int(u_);
  if (u >= d.C) return;
  fp X[SYM_NCOMP], V[SYM_NSTORE], acc[SYM_MAXD];
  sym_gather(d, comp_off, comp_d, comp_m, in, N, n, u, X);
  for (int i = 0; i < b.n_store; ++i) V[i] = parent[i] < 0 ? X[last[i]] : V[parent[i]] * X[last[i]];
  const int dd = 2 * b.L + 1;
  for (int M = 0; M < dd; ++M) acc[M] = 0;
  const int slot = el_slot[d.agnostic ? 0 : species[n]];
  device const fp* cf = coef + long(slot) * b.P * d.C + u;
  for (long q = 0; q < b.P; ++q) {
    const int mo = pmono[q];
    fp v;
    if (mo < b.n_store) v = V[mo];
    else v = parent[mo] < 0 ? X[last[mo]] : V[parent[mo]] * X[last[mo]];
    acc[pM[q]] += cf[q * d.C] * v;
  }
  device fp* o = O + N * b.out_off + n * dd * long(d.C) + u;
  for (int M = 0; M < dd; ++M) o[M * long(d.C)] = acc[M];
}

kernel void k_symcon_bwd(constant long& N [[buffer(0)]], constant SymDev& d [[buffer(1)]],
                         constant SymBlockDev& b [[buffer(2)]], device const int* comp_off [[buffer(3)]],
                         device const int* comp_d [[buffer(4)]], device const int* comp_m [[buffer(5)]],
                         device const int* el_slot [[buffer(6)]], device const int* species [[buffer(7)]],
                         device const int* parent [[buffer(8)]], device const int* last [[buffer(9)]],
                         device const int* pM [[buffer(10)]], device const int* pmono [[buffer(11)]],
                         device const fp* coef [[buffer(12)]], device const fp* in [[buffer(13)]],
                         device const fp* GO [[buffer(14)]], device fp* GX [[buffer(15)]],
                         uint n_ [[threadgroup_position_in_grid]], uint u_ [[thread_position_in_threadgroup]]) {
  const long n = long(n_);
  const int u = int(u_);
  if (u >= d.C) return;
  fp X[SYM_NCOMP], V[SYM_NSTORE], GV[SYM_NSTORE], gx[SYM_NCOMP], go[SYM_MAXD];
  sym_gather(d, comp_off, comp_d, comp_m, in, N, n, u, X);
  for (int i = 0; i < b.n_store; ++i) {
    V[i] = parent[i] < 0 ? X[last[i]] : V[parent[i]] * X[last[i]];
    GV[i] = 0;
  }
  for (int i = 0; i < d.n_comp; ++i) gx[i] = 0;
  const int dd = 2 * b.L + 1;
  device const fp* gob = GO + N * b.out_off + n * dd * long(d.C) + u;
  for (int M = 0; M < dd; ++M) go[M] = gob[M * long(d.C)];
  const int slot = el_slot[d.agnostic ? 0 : species[n]];
  device const fp* cf = coef + long(slot) * b.P * d.C + u;
  for (long q = 0; q < b.P; ++q) {
    const int mo = pmono[q];
    const fp gv = cf[q * d.C] * go[pM[q]];
    if (mo < b.n_store) {
      GV[mo] += gv;
    } else if (parent[mo] < 0) {
      gx[last[mo]] += gv;
    } else {
      gx[last[mo]] += gv * V[parent[mo]];
      GV[parent[mo]] += gv * X[last[mo]];
    }
  }
  for (int i = b.n_store - 1; i >= 0; --i) {
    if (parent[i] < 0) {
      gx[last[i]] += GV[i];
    } else {
      gx[last[i]] += GV[i] * V[parent[i]];
      GV[parent[i]] += GV[i] * X[last[i]];
    }
  }
  for (int i = 0; i < d.n_comp; ++i)
    GX[N * comp_off[i] + (n * comp_d[i] + comp_m[i]) * long(d.C) + u] += gx[i];
}
)MSL";


// Device-resident geometry and reductions for the zero-copy path (torch MPS tensors, float32 in and out).
// Prepended with the generated spherical-harmonics source (kSph). Energy sums are compensated (two-sum),
// everything is a fixed-order reduction.
inline const char* const kDevice = R"MSL(
#include <metal_stdlib>
using namespace metal;
typedef float fp;

struct SplineLoc {
  float r_cut, seg_len, inv_seg_len;
  int n_el, n_int;
  int seg_start[33];
  int seg_n[32];
  float seg_inv_h[32];
  int nsp;  // per-pair grids (#508): segments per pair, 0 = the shared grid
  float pseg_len, inv_pseg_len;
};
struct PairSegF {  // [ordered pair][segment]: 1/h, first row, intervals
  float inv_h;
  int start, n, pad;
};

kernel void k_geom(constant long& E [[buffer(0)]], constant int& L [[buffer(1)]], constant int& nY [[buffer(2)]],
                   device const float* pos [[buffer(3)]], device const float* shifts [[buffer(4)]],
                   device const int* node_perm [[buffer(5)]], device const int* edge_perm [[buffer(6)]],
                   device const int* snd [[buffer(7)]], device const int* rcv [[buffer(8)]],
                   device float* vec [[buffer(9)]], device float* unit [[buffer(10)]],
                   device float* rbuf [[buffer(11)]], device float* Y [[buffer(12)]],
                   uint gi [[thread_position_in_grid]]) {
  const long e = long(gi);
  if (e >= E) return;
  const int ue = edge_perm[e];
  const int s = node_perm[snd[e]], t = node_perm[rcv[e]];
  float v[3];
  for (int k = 0; k < 3; ++k) v[k] = pos[3 * t + k] - pos[3 * s + k] + shifts[3 * ue + k];
  const float len = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  const float inv = len > 0 ? 1.0f / len : 0.0f;
  for (int k = 0; k < 3; ++k) {
    vec[3 * e + k] = v[k];
    unit[3 * e + k] = v[k] * inv;
  }
  rbuf[e] = len;
  float Yl[49];
  turbomace::sph::eval<float>(L, v[0] * inv, v[1] * inv, v[2] * inv, Yl);
  for (int k = 0; k < nY; ++k) Y[e * nY + k] = Yl[k];
}

// location of every edge in the spline tables (float32 version of the host routine)
kernel void k_locate(constant long& E [[buffer(0)]], constant SplineLoc& sp [[buffer(1)]],
                     device const int* pair_table [[buffer(2)]], device const int* snd [[buffer(3)]],
                     device const int* rcv [[buffer(4)]], device const int* species [[buffer(5)]],
                     device const float* rbuf [[buffer(6)]], device int* loc_idx [[buffer(7)]],
                     device float* loc_t [[buffer(8)]], device float* loc_ih [[buffer(9)]],
                     device const PairSegF* pseg [[buffer(10)]], uint gi [[thread_position_in_grid]]) {
  const long e = long(gi);
  if (e >= E) return;
  loc_idx[e] = -1;
  loc_t[e] = 0.0f;
  loc_ih[e] = 0.0f;
  const float r = rbuf[e];
  if (r >= sp.r_cut) return;
  if (sp.nsp > 0) {  // per-pair grids: the pair's own intervals per segment (absolute rows)
    const int st = species[snd[e]] * sp.n_el + species[rcv[e]];
    if (pair_table[st] < 0) return;
    int sg = int(r * sp.inv_pseg_len);
    if (sg >= sp.nsp) sg = sp.nsp - 1;
    const PairSegF q = pseg[st * sp.nsp + sg];
    const float x = max(0.0f, (r - float(sg) * sp.pseg_len) * q.inv_h);
    int i = int(x);
    if (i >= q.n) i = q.n - 1;
    loc_t[e] = x - float(i);
    loc_ih[e] = q.inv_h;
    loc_idx[e] = q.start + i;
    return;
  }
  int sg = int(r * sp.inv_seg_len);
  if (sg >= 32) sg = 31;
  const float x = max(0.0f, (r - float(sg) * sp.seg_len) * sp.seg_inv_h[sg]);
  int i = int(x);
  if (i >= sp.seg_n[sg]) i = sp.seg_n[sg] - 1;
  const int tab = pair_table[species[snd[e]] * sp.n_el + species[rcv[e]]];
  if (tab < 0) return;
  loc_t[e] = x - float(i);
  loc_ih[e] = sp.seg_inv_h[sg];
  loc_idx[e] = tab * sp.n_int + sp.seg_start[sg] + i;
}

kernel void k_dvec(constant long& E [[buffer(0)]], constant int& L [[buffer(1)]], constant int& nY [[buffer(2)]],
                   device const float* unit [[buffer(3)]], device const float* rbuf [[buffer(4)]],
                   device const float* gY [[buffer(5)]], device const float* gr [[buffer(6)]],
                   device float* gvec [[buffer(7)]], uint gi [[thread_position_in_grid]]) {
  const long e = long(gi);
  if (e >= E) return;
  float Yb[49], G[147];
  float o[3] = {0.0f, 0.0f, 0.0f};
  const float r = rbuf[e];
  if (r > 0) {
    turbomace::sph::eval_grad<float>(L, unit[3 * e], unit[3 * e + 1], unit[3 * e + 2], 1.0f / r, Yb, G);
    for (int k = 0; k < nY; ++k) {
      const float w = gY[e * nY + k];
      o[0] += w * G[3 * k];
      o[1] += w * G[3 * k + 1];
      o[2] += w * G[3 * k + 2];
    }
    for (int k = 0; k < 3; ++k) o[k] += gr[e] * unit[3 * e + k];
  }
  for (int k = 0; k < 3; ++k) gvec[3 * e + k] = o[k];
}

kernel void k_forces(constant long& N [[buffer(0)]], device const int* row_ptr [[buffer(1)]],
                     device const int* send_ptr [[buffer(2)]], device const int* send_edges [[buffer(3)]],
                     device const int* node_perm [[buffer(4)]], device const float* gvec [[buffer(5)]],
                     device float* forces [[buffer(6)]], uint gi [[thread_position_in_grid]]) {
  const long j = long(gi);
  if (j >= N) return;
  float f[3] = {0.0f, 0.0f, 0.0f};
  for (int e = row_ptr[j]; e < row_ptr[j + 1]; ++e)
    for (int k = 0; k < 3; ++k) f[k] -= gvec[3 * e + k];
  for (int q = send_ptr[j]; q < send_ptr[j + 1]; ++q) {
    const int e = send_edges[q];
    for (int k = 0; k < 3; ++k) f[k] += gvec[3 * e + k];
  }
  const long u = node_perm[j];
  for (int k = 0; k < 3; ++k) forces[3 * u + k] = f[k];
}

// Per-atom virials (#513, as the CPU engine): half of each edge's symmetrised vec (x) dE/dvec to its sender and half
// to its receiver, [N][9] in user order; the atoms sum to the virial.
inline void atom_virial_half(thread float* W, device const float* vec, device const float* gvec, int e) {
  for (int a = 0; a < 3; ++a)
    for (int b = a; b < 3; ++b) {  // each pair once: exactly symmetric whatever the compiler contracts
      const float w = 0.25f * (vec[3 * e + a] * gvec[3 * e + b] + vec[3 * e + b] * gvec[3 * e + a]);
      W[3 * a + b] += w;
      if (b != a) W[3 * b + a] += w;
    }
}
kernel void k_atom_virial(constant long& N [[buffer(0)]], device const int* row_ptr [[buffer(1)]],
                          device const int* send_ptr [[buffer(2)]], device const int* send_edges [[buffer(3)]],
                          device const int* node_perm [[buffer(4)]], device const float* vec [[buffer(5)]],
                          device const float* gvec [[buffer(6)]], device float* out [[buffer(7)]],
                          uint gi [[thread_position_in_grid]]) {
  const long j = long(gi);
  if (j >= N) return;
  float W[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int e = row_ptr[j]; e < row_ptr[j + 1]; ++e) atom_virial_half(W, vec, gvec, e);
  for (int q = send_ptr[j]; q < send_ptr[j + 1]; ++q) atom_virial_half(W, vec, gvec, send_edges[q]);
  const long u = node_perm[j];
  for (int k = 0; k < 9; ++k) out[9 * u + k] = W[k];
}

kernel void k_node_scatter(constant long& N [[buffer(0)]], device const int* node_perm [[buffer(1)]],
                           device const float* src [[buffer(2)]], device float* dst [[buffer(3)]],
                           device const int* species [[buffer(4)]], device const float* offset_hi [[buffer(5)]],
                           device const float* offset_lo [[buffer(6)]],
                           uint gi [[thread_position_in_grid]]) {
  if (long(gi) < N) dst[node_perm[gi]] = offset_hi[species[gi]] + (src[gi] + offset_lo[species[gi]]);
}

// per-system energy: threadgroup of 256 per system over its nodes, compensated (hi, lo) sums
kernel void k_sys_energy(device const int* ptr [[buffer(0)]], device const int* nodes [[buffer(1)]],
                         device const float* node_e [[buffer(2)]], device float* energy [[buffer(3)]],
                         device const int* species [[buffer(4)]], device const float* offset_hi [[buffer(5)]],
                         device const float* offset_lo [[buffer(6)]],
                         uint s [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
  threadgroup float2 sh[256];
  float hi = 0, lo = 0;
  for (int q = ptr[s] + int(t); q < ptr[s + 1]; q += 256) {
    const int n = nodes[q], el = species[n];
    const float terms[3] = {offset_hi[el], offset_lo[el], node_e[n]};
    for (int k = 0; k < 3; ++k) {
      const float v = terms[k], sm = hi + v, bb = sm - hi;
      lo += (hi - (sm - bb)) + (v - bb);
      hi = sm;
    }
  }
  sh[t] = float2(hi, lo);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = 128; o > 0; o >>= 1) {
    if (t < o) {
      const float2 a = sh[t], b = sh[t + o];
      const float sm = a.x + b.x, bb = sm - a.x;
      sh[t] = float2(sm, a.y + b.y + ((a.x - (sm - bb)) + (b.x - bb)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) energy[s] = sh[0].x + sh[0].y;
}

kernel void k_sys_virial(device const int* ptr [[buffer(0)]], device const int* edges [[buffer(1)]],
                         device const float* vec [[buffer(2)]], device const float* gvec [[buffer(3)]],
                         device float* virial [[buffer(4)]], uint s [[threadgroup_position_in_grid]],
                         uint t [[thread_position_in_threadgroup]]) {
  threadgroup float sh[9 * 256];
  float W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int q = ptr[s] + int(t); q < ptr[s + 1]; q += 256) {
    const int e = edges[q];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) W[3 * a + b] += vec[3 * e + a] * gvec[3 * e + b];
  }
  for (int k = 0; k < 9; ++k) sh[k * 256 + t] = W[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = 128; o > 0; o >>= 1) {
    if (t < o)
      for (int k = 0; k < 9; ++k) sh[k * 256 + t] += sh[k * 256 + t + o];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t < 9) {
    const int a = int(t) / 3, b = int(t) % 3;
    virial[9 * s + 3 * a + b] = 0.5f * (sh[(3 * a + b) * 256] + sh[(3 * b + a) * 256]);
  }
}
)MSL";

// Exact radial MLP (radial="exact", or the fallback when the spline tables exceed the budget): compiled after
// kCommon (d_basis, d_poly_cutoff, d_act). Forward mode in r, as RadialOp::exact on the host: a chunk of m edges
// keeps [2m, width] activations, rows [0, m) the values and rows [m, 2m) their d/dr, so one GEMM per layer
// (MPS, on the host side) maps both. The last kernel writes row e of the per-edge table as (value, d/dr, 0, 0)
// per column; with loc = (e, t = 0, 1/h = 1) the spline consumers read exactly these.
inline const char* const kRadialExact = R"MSL(
struct RexLayerDev {
  int n_out, has_b, has_ln, act;
  fp cst, eps;
};
struct RexOutDev {
  int ld, ncol, col, post;
};
// The polynomial cutoff of d_poly_cutoff in a form without cancellation near r_max (there the expanded
// 1 - c1 u^p + c2 u^(p+1) - c3 u^(p+2) loses about 3 digits in float32, which the spline tables, built in
// float64, never see): f = (1-u)^3 sum_{k<p} C(k+2,2) u^k, df/du = -p(p+1)(p+2)/2 u^(p-1) (1-u)^2.
inline void rex_cutoff(fp r, fp r_max, int p, thread fp& f, thread fp& df) {
  if (!(r < r_max)) {
    f = 0;
    df = 0;
    return;
  }
  const fp u = r / r_max, w = 1.0f - u;
  fp q = 0;
  for (int k = p - 1; k >= 0; --k) q = q * u + 0.5f * fp(k + 1) * fp(k + 2);
  fp upm1 = 1;
  for (int k = 1; k < p; ++k) upm1 *= u;
  f = w * w * w * q;
  df = -0.5f * fp(p) * fp(p + 1) * fp(p + 2) * upm1 * w * w / r_max;
}

// basis (cutoff included when apply_cutoff) and the per-element pair inputs, which do not depend on r
kernel void k_rex_in(constant long& m [[buffer(0)]], constant long& e0 [[buffer(1)]],
                     constant BasisDev& B [[buffer(2)]], device const fp* bw [[buffer(3)]],
                     device const fp* radii [[buffer(4)]], device const int* snd [[buffer(5)]],
                     device const int* rcv [[buffer(6)]], device const int* species [[buffer(7)]],
                     device const fp* r [[buffer(8)]], constant int& pw [[buffer(9)]],
                     device const fp* src [[buffer(10)]], device const fp* tgt [[buffer(11)]],
                     device fp* H [[buffer(12)]], constant int& cut_in [[buffer(13)]],
                     uint gi [[thread_position_in_grid]]) {
  const long i = long(gi);
  if (i >= m) return;
  const long e = e0 + i;
  const int w = B.n_basis + 2 * pw;
  const int s = species[snd[e]], t = species[rcv[e]];
  device fp* hv = H + i * w;
  device fp* hd = H + (m + i) * w;
  d_basis(B, bw, radii, r[e], s, t, hv, hd);  // B.apply_cutoff = 0: the raw basis
  if (cut_in) {  // the cutoff applied here, with rex_cutoff
    fp c, dc;
    rex_cutoff(r[e], B.cut_rmax, B.cut_p, c, dc);
    for (int k = 0; k < B.n_basis; ++k) {
      hd[k] = hd[k] * c + hv[k] * dc;
      hv[k] *= c;
    }
  }
  for (int k = 0; k < pw; ++k) {
    hv[B.n_basis + k] = src[long(s) * pw + k];
    hv[B.n_basis + pw + k] = tgt[long(t) * pw + k];
    hd[B.n_basis + k] = 0.0f;
    hd[B.n_basis + pw + k] = 0.0f;
  }
}

// bias and activation of a layer without LayerNorm, in place on the GEMM output Z [2m, n]
kernel void k_rex_act(constant long& m [[buffer(0)]], constant RexLayerDev& Ld [[buffer(1)]],
                      device const fp* b [[buffer(2)]], device fp* Z [[buffer(3)]],
                      uint gi [[thread_position_in_grid]]) {
  const long i = long(gi), n = Ld.n_out;
  if (i >= m * n) return;
  const fp v = Z[i] + (Ld.has_b ? b[i % n] : 0.0f);
  if (Ld.act >= 0) {
    Z[m * n + i] *= Ld.cst * d_dact(Ld.act, v);
    Z[i] = Ld.cst * d_act(Ld.act, v);
  } else {
    Z[i] = v;
  }
}

// bias, LayerNorm (with its forward-mode derivative) and activation: one thread per edge
kernel void k_rex_ln(constant long& m [[buffer(0)]], constant RexLayerDev& Ld [[buffer(1)]],
                     device const fp* b [[buffer(2)]], device const fp* g [[buffer(3)]],
                     device const fp* beta [[buffer(4)]], device fp* Z [[buffer(5)]],
                     uint gi [[thread_position_in_grid]]) {
  const long i = long(gi);
  if (i >= m) return;
  const int n = Ld.n_out;
  device fp* zv = Z + i * n;
  device fp* zd = Z + (m + i) * n;
  fp mu = 0, dmu = 0;
  for (int o = 0; o < n; ++o) {
    if (Ld.has_b) zv[o] += b[o];
    mu += zv[o];
    dmu += zd[o];
  }
  mu /= fp(n);
  dmu /= fp(n);
  fp var = 0, cov = 0;
  for (int o = 0; o < n; ++o) {
    var += (zv[o] - mu) * (zv[o] - mu);
    cov += (zv[o] - mu) * (zd[o] - dmu);
  }
  var /= fp(n);
  cov /= fp(n);
  const fp inv = 1.0f / sqrt(var + Ld.eps);
  for (int o = 0; o < n; ++o) {
    const fp xh = (zv[o] - mu) * inv;
    const fp dxh = (zd[o] - dmu) * inv - xh * cov * inv * inv;
    const fp v = xh * g[o] + beta[o], d = dxh * g[o];
    if (Ld.act >= 0) {
      zv[o] = Ld.cst * d_act(Ld.act, v);
      zd[o] = Ld.cst * d_dact(Ld.act, v) * d;
    } else {
      zv[o] = v;
      zd[o] = d;
    }
  }
}

// a group's columns: tanh(x^2) post-map, the cutoff when the basis did not take it, zero beyond the cutoff
kernel void k_rex_out(constant long& m [[buffer(0)]], constant long& e0 [[buffer(1)]],
                      constant RexOutDev& O [[buffer(2)]], constant BasisDev& B [[buffer(3)]],
                      constant long& n_out [[buffer(4)]], device const fp* r [[buffer(5)]],
                      device const fp* H [[buffer(6)]], device float4* table [[buffer(7)]],
                      uint gi [[thread_position_in_grid]]) {
  const long i = long(gi);
  if (i >= m * O.ncol) return;
  const long q = i / O.ncol, o = i % O.ncol, e = e0 + q;
  fp v = H[q * O.ld + o], d = H[(m + q) * O.ld + o];
  if (O.post == 1) {
    const fp tt = tanh(v * v);
    d = (1.0f - tt * tt) * 2.0f * v * d;
    v = tt;
  }
  if (!B.apply_cutoff) {
    fp c, dc;
    rex_cutoff(r[e], B.cut_rmax, B.cut_p, c, dc);
    d = d * c + v * dc;
    v = v * c;
  }
  if (!(r[e] < B.cut_rmax)) v = d = 0.0f;
  table[ulong(e) * ulong(n_out) + ulong(O.col + o)] = float4(v, d, 0.0f, 0.0f);
}

// every edge inside the cutoff reads its own row at t = 0
kernel void k_rex_loc(constant long& E [[buffer(0)]], constant fp& r_cut [[buffer(1)]],
                      device const fp* r [[buffer(2)]], device int* loc_idx [[buffer(3)]],
                      device fp* loc_t [[buffer(4)]], device fp* loc_ih [[buffer(5)]],
                      uint gi [[thread_position_in_grid]]) {
  const long e = long(gi);
  if (e >= E) return;
  const bool on = r[e] < r_cut;
  loc_idx[e] = on ? int(e) : -1;
  loc_t[e] = 0.0f;
  loc_ih[e] = on ? 1.0f : 0.0f;
}
)MSL";

}  // namespace turbomace::metal_src
