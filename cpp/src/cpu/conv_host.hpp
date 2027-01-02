#pragma once
// Equivariant convolution (channelwise "uvu" tensor product + neighbour sum),
// with the radial weights evaluated on the fly per edge (never materialised).
//
//   m[n][out][M][u] = sum_{e in row n} sum_ins sum_{(M,m1,m2)} cg * H[snd][in][m1][u]
//                                                   * Y[e][m2] * R[e][w_off+u]
//
// CPU schedule: the CG entries of an instruction are grouped by (M, m1) ("pairs"); per edge the
// scalar T[p] = sum_{m2} cg * Y[m2] is formed once per pair, and the channel loops (length C, a
// compile-time constant for the common widths) then run over pairs, grouped by output component
// so that each output row is read and written once per edge and instruction.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>
#ifdef TM_PROFILE_CONV
#include <chrono>
#include <vector>
#endif

#include "row_loops.hpp"
#include "ops_common.hpp"
#include "simd.hpp"
#include "turbomace/env.hpp"
#if (defined(__AVX__) || defined(__SSE2__)) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace turbomace::simd {
// Helpers of the instruction-level receiver kernel (recv_block).
// Broadcast from a vector initialiser: one broadcast instruction (splat's element loop compiles to a chain of
// inserts, five shuffles per value).
template <class T, size_t... I>
__attribute__((always_inline)) inline typename Vec<T>::v bcast_(T x, std::index_sequence<I...>) {
  return typename Vec<T>::v{((void)I, x)...};
}
template <class T>
__attribute__((always_inline)) inline typename Vec<T>::v bcast(T x) {
  return bcast_<T>(x, std::make_index_sequence<Vec<T>::W>{});
}
// hsum (same pairwise tree over the lanes), always inlined: the kernels call it once per pair
template <class T, class V>
__attribute__((always_inline)) inline T hsum_inl(V x) {
#if defined(__AVX512DQ__) && !defined(__CUDACC__)
  // GCC can scalarise the last stages for 16 floats. Keep the same
  // half-against-half addition order down to the last pair of lanes.
  if constexpr (sizeof(V) == 64 && sizeof(T) == 4) {
    const __m256 a = _mm256_add_ps(_mm512_castps512_ps256(x), _mm512_extractf32x8_ps(x, 1));
    const __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    return _mm_cvtss_f32(_mm_add_ss(c, _mm_movehdup_ps(c)));
  }
#endif
  constexpr int W = sizeof(V) / sizeof(T);
  T t[W];
  for (int i = 0; i < W; ++i) t[i] = x[i];
  for (int n = W / 2; n >= 1; n /= 2)
    for (int i = 0; i < n; ++i) t[i] += t[i + n];
  return t[0];
}
// Keep a loaded vector in a register (GCC, x86 with AVX; elsewhere a no-op): the compiler otherwise folds the
// load into each use as a memory operand, two loads for a row that is read twice per chunk.
template <class Vv>
__attribute__((always_inline)) inline Vv in_reg(Vv x) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__AVX__)
  __asm__("" : "+v"(x));
#endif
  return x;
}
}  // namespace turbomace::simd

namespace turbomace {
TM_PREC_BEGIN

// Materialised weights read in place. TM_CONV_INPLACE=0: copy each edge's row into scratch (and zero-fill
// the unused d/dr row of an edge value) as before; bit-identical, the kernels read the same values.
inline bool conv_inplace() {
  static const bool v = env_on_prefix("TM_CONV_INPLACE");
  return v;
}

// Per-edge convolution weights: a radial function evaluated on the fly, or a
// materialised edge value (feature-dependent weights, e.g. the Att block).
struct WeightSource {
  const RadialFn* R = nullptr;
  Value* V = nullptr;
  int64_t col0, ncol;
  double rcut = std::numeric_limits<double>::infinity();  // edges with r >= rcut have zero weights (skin): skipped
  // in-place rows: edge e's weights are W0 + e * ws, its d/dr dW0 + e * ws (null: not stored)
  const real* W0 = nullptr;
  const real* dW0 = nullptr;
  int64_t ws = 0;
  bool blk = false;  // the radial function keeps blocks of edges (exact radial MLP): rows read in its block
  WeightSource(Engine& eng, int id, int64_t c0, int64_t nc, const Graph* g = nullptr) : col0(c0), ncol(nc) {
    Value& v = eng.val(id);
    if (v.provider) {
      R = static_cast<const RadialFn*>(v.provider);
      static const bool skip = env_on_prefix("TM_CONV_SKIP");
      if (skip) rcut = R->cutoff();
    } else V = &v;
    if (g && conv_inplace()) {
      if (R) {  // exact radial weights materialised by the radial op's forward
        const real* d = nullptr;
        if (const real* w = R->materialised_rows(*g, ws, &d)) {
          W0 = w + col0;
          dW0 = d ? d + col0 : nullptr;
        } else {
          blk = R->has_blocks(*g);
        }
      } else {
        W0 = V->data.data() + col0;
        ws = V->cols;
      }
    }
  }
  inline bool active(const Graph& g, int64_t e) const { return g.r[e] < rcut; }
  // Edge e's weights: a pointer into the materialised rows, or w after evaluating into it (spline, per-edge exact,
  // TM_CONV_INPLACE=0)
  inline const real* row(const Graph& g, int64_t e, real* w) const {
    if (W0) return W0 + e * ws;
    if (blk)
      if (const real* p = R->block_row(g, e, col0, ncol, false, nullptr)) return p;
    get(g, e, w, nullptr);
    return w;
  }
  // The same with d/dr for add_grad: *dwp is the d/dr row (radial), or null for an edge value, whose add_grad does
  // not read it. A radial source without stored d/dr evaluates into w and dw.
  inline const real* row_d(const Graph& g, int64_t e, real* w, real* dw, const real** dwp) const {
    if (W0 && (dW0 || !R)) {
      *dwp = dW0 ? dW0 + e * ws : nullptr;
      return W0 + e * ws;
    }
    if (blk)
      if (const real* p = R->block_row(g, e, col0, ncol, true, dwp)) return p;
    get(g, e, w, dw);
    *dwp = dw;
    return w;
  }
  inline void get(const Graph& g, int64_t e, real* w, real* dw) const {
    if (R) {
      R->eval(g, e, col0, ncol, w, dw);
    } else {
      std::memcpy(w, V->data.data() + e * V->cols + col0, size_t(ncol) * sizeof(real));
      if (dw) std::fill(dw, dw + ncol, real(0));
    }
  }
  // dE/dweights of edge e: chain to dE/dr (radial) or store (materialised; `set`: the gradient was not zeroed and
  // this writes every column)
  inline void add_grad(int64_t e, const real* gw, const real* dw, real* gr, bool set = false) const {
    if (R) {
      gr[e] += dot8(gw, dw, ncol);
    } else if (V->needs_grad) {
      real* dst = V->grad.data() + e * V->cols + col0;
      if (set) std::memcpy(dst, gw, size_t(ncol) * sizeof(real));
      else
        for (int64_t c = 0; c < ncol; ++c) dst[c] += gw[c];
    }
  }
  // The sender pass holds one of these: a radial function that evaluates a block of edges at once (exact radial
  // MLP) then takes its blocks from the sender's edge list instead of the receiver's row
  struct SenderOrder {
    const RadialFn* R;
    explicit SenderOrder(const RadialFn* r) : R(r) {
      if (R) R->sender_order(true);
    }
    ~SenderOrder() {
      if (R) R->sender_order(false);
    }
    SenderOrder(const SenderOrder&) = delete;
    SenderOrder& operator=(const SenderOrder&) = delete;
  };
};

// Chunk of nodes per dynamic-schedule grab in the conv node loops (TM_CONV_CHUNK).
// Default: about 16 chunks per thread, between 1 and 4 nodes (n / (16 threads)). Small graphs (40-320 atoms on
// 16 threads) take one node per grab, so no thread waits on a short tail (chunks of 4 left 40 nodes as 10 chunks
// for 16 threads); large graphs keep 4, since one node per grab is slightly slower there. TM_CONV_CHUNK=n > 0
// forces n nodes. The schedule never changes results.
inline int conv_chunk(int64_t n_nodes) {
  static const int forced = [] {
    const int x = int(env_int("TM_CONV_CHUNK", 0));
    return x > 0 ? x : 0;
  }();
  if (forced) return forced;
  const int64_t c = n_nodes / (16 * int64_t(tm_max_threads()));
  return int(c < 1 ? 1 : c > 4 ? 4 : c);
}

// TURBOMACE_PROFILE_CONV builds (TM_PROFILE_CONV; a diagnostic, it slows the conv): per-thread lap clocks
// in the node loops split the conv's time into spline evaluation, receiver groups, dE/dY scatter and the sender
// part; at the end of a parallel loop each part's thread time / threads is added to the engine profile
// (Engine::add_profile_part) and the rest of the loop's wall time (idle threads, scheduling) as "other".
// Without the option the TM_PC* macros are empty.
#ifdef TM_PROFILE_CONV
struct ConvProf {
  enum Part { FwdSpline, FwdProducts, Spline, Recv, Scatter, Sender, NParts };
  struct alignas(64) Slot {
    double ms[NParts];
    int64_t n[NParts];  // clock reads charged to the part (their cost is subtracted at the end)
  };
  std::vector<Slot> t;
  std::chrono::steady_clock::time_point r0;
  double read_ms = -1;  // cost of one clock read, measured once
  void begin() {
    if (read_ms < 0) {
      const int k = 4096;
      const auto a = std::chrono::steady_clock::now();
      for (int i = 0; i < k; ++i) (void)std::chrono::steady_clock::now();
      read_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / k;
    }
    t.assign(size_t(tm_max_threads()), Slot{});
    r0 = std::chrono::steady_clock::now();
  }
  void end(Engine& eng, bool fwd) {
    static const char* const names[NParts] = {"conv fwd: spline", "conv fwd: products", "conv bwd: spline",
                                             "conv bwd: receiver groups", "conv bwd: dE/dY scatter",
                                             "conv bwd: sender"};
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
    double sum = 0, clock = 0;
    for (int k = 0; k < NParts; ++k) {
      double v = 0, c = 0;
      for (const Slot& s : t) v += s.ms[k], c += double(s.n[k]) * read_ms;
      v = std::max(0.0, v - c) / double(t.size());
      c /= double(t.size());
      if (v > 0) eng.add_profile_part(names[k], v);
      sum += v;
      clock += c;
    }
    eng.add_profile_part(fwd ? "conv fwd: clock reads" : "conv bwd: clock reads", clock);
    eng.add_profile_part(fwd ? "conv fwd: other" : "conv bwd: other", wall - sum - clock);
  }
};
inline ConvProf& conv_prof() {
  static ConvProf p;
  return p;
}
#define TM_PC_REGION_BEGIN conv_prof().begin()
#define TM_PC_REGION_END(fwd) conv_prof().end(eng, fwd)
#define TM_PC_BEGIN                                               \
  ConvProf::Slot& pc_s = conv_prof().t[size_t(tm_thread_id())]; \
  auto pc_t = std::chrono::steady_clock::now()
#define TM_PC(k)                                                                             \
  do {                                                                                       \
    const auto pc_n = std::chrono::steady_clock::now();                                      \
    pc_s.ms[ConvProf::k] += std::chrono::duration<double, std::milli>(pc_n - pc_t).count(); \
    ++pc_s.n[ConvProf::k];                                                                   \
    pc_t = pc_n;                                                                             \
  } while (0)
#else
#define TM_PC_REGION_BEGIN (void)0
#define TM_PC_REGION_END(fwd) (void)0
#define TM_PC_BEGIN (void)0
#define TM_PC(k) (void)0
#endif

// Explicit-SIMD conv kernels (TM_CONV_SIMD=0: the previous auto-vectorised sender loops and two horizontal sums
// per receiver dot product, A/B; results differ at rounding level)
inline bool conv_simd() {
  static const bool v = env_on_prefix("TM_CONV_SIMD");
  return v;
}

// Sender kernel for one input component m1: NP pairs (g[i] = dE/dout row of the pair's M, t[i]) give
//   gm += wb * sum_i t[i] g[i]
// in one pass over the channels (the sum in pair order); before, groups of 4+ pairs went through a scratch row.
template <int NP>
inline void send_group(const real* const* gq, const real* t, const real* __restrict wb, real* __restrict gm,
                       int64_t Cn) {
  using V = simd::Vec<real>;
  constexpr int W = V::W;
  typename V::v tv[NP];
  for (int i = 0; i < NP; ++i) tv[i] = simd::splat<real>(t[i]);
  int64_t u = 0;
  for (; u + W <= Cn; u += W) {
    auto sum = tv[0] * simd::load(gq[0] + u);
    for (int i = 1; i < NP; ++i) sum += tv[i] * simd::load(gq[i] + u);
    simd::store(gm + u, simd::load(gm + u) + simd::load(wb + u) * sum);
  }
  for (; u < Cn; ++u) {
    real sum = t[0] * gq[0][u];
    for (int i = 1; i < NP; ++i) sum += t[i] * gq[i][u];
    gm[u] += wb[u] * sum;
  }
}

// The same for an input component with more than 8 pairs (an output block with l >= 4, e.g. max_ell = 4), the
// number of pairs at run time: one pass over the channels with the sum in a register, in pair order.
// TM_CONV_SENDN=0: the previous path for those components (the sum formed in a scratch row, one pass over the
// channels per pair, then a pass that adds it; A/B, bit-identical).
inline bool conv_sendn() {
  static const bool v = env_on_prefix("TM_CONV_SENDN");
  return v;
}
inline void send_group_n(const real* const* gq, const real* t, int np, const real* __restrict wb,
                         real* __restrict gm, int64_t Cn) {
  using V = simd::Vec<real>;
  constexpr int W = V::W;
  int64_t u = 0;
  // The scratch-row path's operations exactly: the sum from zero, one explicit multiply-add per pair (simd::madd)
  for (; u + W <= Cn; u += W) {
    auto sum = simd::zero<real>();
    for (int i = 0; i < np; ++i) sum = simd::vmadd(simd::bcast<real>(t[i]), simd::load(gq[i] + u), sum);
    simd::store(gm + u, simd::vmadd(simd::load(wb + u), sum, simd::load(gm + u)));
  }
  for (; u < Cn; ++u) {
    real sum = 0;
    for (int i = 0; i < np; ++i) sum = simd::madd(t[i], gq[i][u], sum);
    gm[u] = simd::madd(wb[u], sum, gm[u]);
  }
}

// 64-byte aligned per-thread scratch memory
struct ScratchBuf {
  std::vector<real> v;
  real* p = nullptr;
  void resize(size_t n) {
    v.resize(n + 64);
    p = reinterpret_cast<real*>((reinterpret_cast<uintptr_t>(v.data()) + 63) & ~uintptr_t(63));
  }
  void zero(size_t n) { std::fill(p, p + n, real(0)); }
};

// Receiver-pass kernel for one output component: NP pairs (h[i], t[i]) feed the same grad-output row go.
//   gw += go * sum_i t[i] h[i];   gt[i] = sum_u wb * go * h[i]
// Explicit SIMD with two accumulator chains per dot product and fixed-order reductions.
template <int NP>
inline void recv_group(const real* __restrict go, const real* const* h, const real* t,
                       const real* __restrict wb, real* __restrict gwb, real* gt, int64_t Cn, bool one_hsum) {
  using V = simd::Vec<real>;
  constexpr int W = V::W;
  typename V::v tv[NP], d[NP][2];
  for (int i = 0; i < NP; ++i) {
    tv[i] = simd::splat<real>(t[i]);
    d[i][0] = d[i][1] = simd::zero<real>();
  }
  int64_t u = 0;
  for (; u + 2 * W <= Cn; u += 2 * W)
    for (int c = 0; c < 2; ++c) {
      const int64_t o = u + c * W;
      const auto gl = simd::load(go + o);
      const auto wg = simd::load(wb + o) * gl;
      typename V::v hv[NP];
      for (int i = 0; i < NP; ++i) hv[i] = simd::load(h[i] + o);
      auto sum = tv[0] * hv[0];
      for (int i = 1; i < NP; ++i) sum += tv[i] * hv[i];
      simd::store(gwb + o, simd::load(gwb + o) + gl * sum);
      for (int i = 0; i < NP; ++i) d[i][c] += wg * hv[i];
    }
  for (; u + W <= Cn; u += W) {
    const auto gl = simd::load(go + u);
    const auto wg = simd::load(wb + u) * gl;
    typename V::v hv[NP];
    for (int i = 0; i < NP; ++i) hv[i] = simd::load(h[i] + u);
    auto sum = tv[0] * hv[0];
    for (int i = 1; i < NP; ++i) sum += tv[i] * hv[i];
    simd::store(gwb + u, simd::load(gwb + u) + gl * sum);
    for (int i = 0; i < NP; ++i) d[i][0] += wg * hv[i];
  }
  real r[NP];
  if (one_hsum)  // one horizontal sum per pair (the two chains added lane by lane first)
    for (int i = 0; i < NP; ++i) r[i] = simd::hsum<real>(d[i][0] + d[i][1]);
  else
    for (int i = 0; i < NP; ++i) r[i] = simd::hsum<real>(d[i][0]) + simd::hsum<real>(d[i][1]);
  for (; u < Cn; ++u) {
    const real gl = go[u], wg = wb[u] * gl;
    real sum = t[0] * h[0][u];
    for (int i = 1; i < NP; ++i) sum += t[i] * h[i][u];
    gwb[u] += gl * sum;
    for (int i = 0; i < NP; ++i) r[i] += wg * h[i][u];
  }
  for (int i = 0; i < NP; ++i) gt[i] = r[i];
}

// Instruction-level receiver kernel. TM_CONV_RECV=0: one recv_group call per output component and a zero
// fill of dE/dweights per edge, as before (A/B; results differ at rounding level).
inline bool conv_recv() {
  static const bool v = env_on_prefix("TM_CONV_RECV");
  return v;
}

// Complete unrolling of the constant loops of recv_block. GCC 13 unrolls a constant loop that is not inside
// another loop only after the pass that turns the kernel's small arrays into registers; left alone it zeroed
// and reloaded the accumulators through the stack. GCC only: nvcc's front end warns about the pragma, and the
// other compilers keep their own heuristics.
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#define TM_CONV_UNROLL _Pragma("GCC unroll 16")
#else
#define TM_CONV_UNROLL
#endif

// One block of an instruction's receiver work. The pairs (M, m1) of an instruction are grouped by "hub": the
// output component M (its dE/dout row) or the input component m1 (its feature row), whichever the instruction
// has fewer of; the rows of the other side are the hub's "partners". A block is NH hubs with NP partners each:
//   gw   += sum_h x[h] * sum_i t[h,i] * y[h,i]     dE/dweights
//   r[k]  = sum_u wb * x[h] * y[h,i]               dE/dT of pair k = (h, i)
// Per hub and vector that is 2 + 2 NP multiplications, so fewer hubs mean less arithmetic: an l = 0 input with
// 7 output components is one hub with 7 partners (16 instead of 28). The channel chunk (one vector) is the outer
// loop and the hubs the inner one: the weights are loaded once per chunk, dE/dweights stays in a register across
// the hubs and is stored once (ST: the block is the first writer of its columns, so it is not read either), and
// each row is loaded once into a register for its two uses. Blocks of up to 3 pairs keep two accumulator chains
// per dot product (the FMA latency would bind one chain); larger ones keep one, at most kRecvMaxPairs = 10
// accumulators, which with the 5 working registers fit the 16 vector registers of x86-64-v3 (the broadcast
// coefficients then are memory operands). hub, part: element offsets of the rows from xb, yb; pid: pair ids.
template <int NH, int NP, bool ST, class V>
void recv_block(const real* xb, const real* yb, const int32_t* hub, const int32_t* part, const int32_t* pid,
                const real* T, const real* __restrict wb, real* __restrict gwb, real* gt, int64_t Cn) {
  typedef typename V::v vec;
  constexpr int W = V::W, NK = NH * NP, NC = NK <= 3 ? 2 : 1;
  const real* x[NH];
  const real* y[NK];
  real ts[NK];
  vec tv[NK], d[NK][NC];
  TM_CONV_UNROLL
  for (int h = 0; h < NH; ++h) x[h] = xb + hub[h];
  TM_CONV_UNROLL
  for (int k = 0; k < NK; ++k) {
    y[k] = yb + part[k];
    ts[k] = T[pid[k]];
    tv[k] = V::bcast(ts[k]);
    TM_CONV_UNROLL
    for (int c = 0; c < NC; ++c) d[k][c] = V::zero();
  }
  // whole vectors, in steps of NC: vector c of a step goes to accumulator chain c (the last step may be short)
  constexpr bool wide = sizeof(vec) == 64;  // dispatched only for whole pairs of vectors
  const int64_t nv = wide ? Cn : Cn & ~int64_t(W - 1);
  for (int64_t u = 0; u < nv; u += NC * W) {
    TM_CONV_UNROLL
    for (int c = 0; c < NC; ++c) {
      const int64_t o = u + c * W;
      if (!wide && o >= nv) break;
      const vec wv = V::load(wb + o);
      vec gw = ST ? V::zero() : V::load(gwb + o);
      TM_CONV_UNROLL
      for (int h = 0; h < NH; ++h) {
        const vec xv = simd::in_reg(V::load(x[h] + o));
        const vec wx = wv * xv;
        vec yv = simd::in_reg(V::load(y[h * NP] + o));
        vec s = tv[h * NP] * yv;
        d[h * NP][c] += wx * yv;
        TM_CONV_UNROLL
        for (int i = 1; i < NP; ++i) {
          const int k = h * NP + i;
          yv = simd::in_reg(V::load(y[k] + o));
          s += tv[k] * yv;
          d[k][c] += wx * yv;
        }
        gw += xv * s;
      }
      V::store(gwb + o, gw);
    }
  }
  real r[NK];
  TM_CONV_UNROLL
  for (int k = 0; k < NK; ++k) {
    vec dk = d[k][0];
    TM_CONV_UNROLL
    for (int c = 1; c < NC; ++c) dk += d[k][c];  // the chains added lane by lane, then one horizontal sum
    r[k] = simd::hsum_inl<real>(dk);
  }
  const int tail = wide ? 0 : int(Cn & (W - 1));  // the channels after the last whole vector
  for (int q = 0; q < tail; ++q) {
    const int64_t u = nv + q;
    const real wv = wb[u];
    real gw = ST ? real(0) : gwb[u];
    TM_CONV_UNROLL
    for (int h = 0; h < NH; ++h) {
      const real xv = x[h][u], wx = wv * xv;
      real s = ts[h * NP] * y[h * NP][u];
      r[h * NP] += wx * y[h * NP][u];
      TM_CONV_UNROLL
      for (int i = 1; i < NP; ++i) {
        const int k = h * NP + i;
        s += ts[k] * y[k][u];
        r[k] += wx * y[k][u];
      }
      gw += xv * s;
    }
    gwb[u] = gw;
  }
  TM_CONV_UNROLL
  for (int k = 0; k < NK; ++k) gt[pid[k]] = r[k];
}
#undef TM_CONV_UNROLL

using RecvFn = void (*)(const real*, const real*, const int32_t*, const int32_t*, const int32_t*, const real*,
                        const real*, real*, real*, int64_t);
constexpr int kRecvMaxPairs = 10;    // pairs (accumulators) of a block
constexpr int kRecvMaxPartners = 8;  // partners of one hub in a block
// the kernel of an (nh, np) block: every shape with nh * np <= kRecvMaxPairs and np <= kRecvMaxPartners
template <bool ST, class V>
inline RecvFn recv_block_fn(int nh, int np) {
  switch (nh * 16 + np) {
#define TM_RECV_SHAPE(H, P) \
  case H * 16 + P: return &recv_block<H, P, ST, V>;
    TM_RECV_SHAPE(1, 1) TM_RECV_SHAPE(2, 1) TM_RECV_SHAPE(3, 1) TM_RECV_SHAPE(4, 1) TM_RECV_SHAPE(5, 1)
    TM_RECV_SHAPE(6, 1) TM_RECV_SHAPE(7, 1) TM_RECV_SHAPE(8, 1) TM_RECV_SHAPE(9, 1) TM_RECV_SHAPE(10, 1)
    TM_RECV_SHAPE(1, 2) TM_RECV_SHAPE(2, 2) TM_RECV_SHAPE(3, 2) TM_RECV_SHAPE(4, 2) TM_RECV_SHAPE(5, 2)
    TM_RECV_SHAPE(1, 3) TM_RECV_SHAPE(2, 3) TM_RECV_SHAPE(3, 3)
    TM_RECV_SHAPE(1, 4) TM_RECV_SHAPE(2, 4)
    TM_RECV_SHAPE(1, 5) TM_RECV_SHAPE(2, 5)
    TM_RECV_SHAPE(1, 6) TM_RECV_SHAPE(1, 7) TM_RECV_SHAPE(1, 8)
#undef TM_RECV_SHAPE
    default: return nullptr;
  }
}

// One-pass backward (TM_CONV_ONEPASS, default on): the whole backward of the reverse edge e' = (s <- n) of an edge
// of node n, done in n's task. The hubs are input components m1 (rows of H[n]); the partners are output components
// M (rows of GO[s], the adjoint of e''s receiver). Per hub and vector the sum s = sum_i t[i] go[M_i] serves three
// uses:
//   gw    += h[m1] * s                       dE/dweights of e'
//   gh[m1] += w * s                          dE/dH[n] through e' (n's own row: written in its task)
//   r[k]   = sum_u w h[m1] go[M_k]           dE/dT of pair k of e'
// recv_block computes the first and third; the second is today's sender term (send_instr), which forms the same
// s again. Hubs of one row may repeat in a block (pieces of a hub), so gh is not restrict.
// Every multiply-add is simd::vmadd / simd::madd (one rounding with FMA whatever GCC contracts), as in recv_block,
// so the bits do not depend on the code around a call (the channel count a template constant or not).
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#define TM_OP_UNROLL _Pragma("GCC unroll 16")
#else
#define TM_OP_UNROLL
#endif
template <int NH, int NP, bool ST, class V>
void op_block(const real* xb, const real* yb, const int32_t* hub, const int32_t* part, const int32_t* pid,
              const real* T, const real* __restrict wb, real* __restrict gwb, real* gt, real* ghb, int64_t Cn) {
  typedef typename V::v vec;
  constexpr int W = V::W, NK = NH * NP, NC = NK <= 3 ? 2 : 1;
  const real* x[NH];
  real* gh[NH];
  const real* y[NK];
  real ts[NK];
  vec tv[NK], d[NK][NC];
  TM_OP_UNROLL
  for (int h = 0; h < NH; ++h) {
    x[h] = xb + hub[h];
    gh[h] = ghb + hub[h];
  }
  TM_OP_UNROLL
  for (int k = 0; k < NK; ++k) {
    y[k] = yb + part[k];
    ts[k] = T[pid[k]];
    tv[k] = V::bcast(ts[k]);
    TM_OP_UNROLL
    for (int c = 0; c < NC; ++c) d[k][c] = V::zero();
  }
  constexpr bool wide = sizeof(vec) == 64;  // dispatched only for whole pairs of vectors
  const int64_t nv = wide ? Cn : Cn & ~int64_t(W - 1);
  for (int64_t u = 0; u < nv; u += NC * W) {
    TM_OP_UNROLL
    for (int c = 0; c < NC; ++c) {
      const int64_t o = u + c * W;
      if (!wide && o >= nv) break;
      const vec wv = V::load(wb + o);
      vec gw = ST ? V::zero() : V::load(gwb + o);
      TM_OP_UNROLL
      for (int h = 0; h < NH; ++h) {
        const vec xv = simd::in_reg(V::load(x[h] + o));
        const vec wx = wv * xv;
        vec yv = simd::in_reg(V::load(y[h * NP] + o));
        vec s = tv[h * NP] * yv;
        d[h * NP][c] = simd::vmadd(wx, yv, d[h * NP][c]);
        TM_OP_UNROLL
        for (int i = 1; i < NP; ++i) {
          const int k = h * NP + i;
          yv = simd::in_reg(V::load(y[k] + o));
          s = simd::vmadd(tv[k], yv, s);
          d[k][c] = simd::vmadd(wx, yv, d[k][c]);
        }
        gw = simd::vmadd(xv, s, gw);
        V::store(gh[h] + o, simd::vmadd(wv, s, V::load(gh[h] + o)));
      }
      V::store(gwb + o, gw);
    }
  }
  real r[NK];
  TM_OP_UNROLL
  for (int k = 0; k < NK; ++k) {
    vec dk = d[k][0];
    TM_OP_UNROLL
    for (int c = 1; c < NC; ++c) dk += d[k][c];
    r[k] = simd::hsum_inl<real>(dk);
  }
  const int tail = wide ? 0 : int(Cn & (W - 1));
  for (int q = 0; q < tail; ++q) {
    const int64_t u = nv + q;
    const real wv = wb[u];
    real gw = ST ? real(0) : gwb[u];
    TM_OP_UNROLL
    for (int h = 0; h < NH; ++h) {
      const real xv = x[h][u], wx = wv * xv;
      real s = ts[h * NP] * y[h * NP][u];
      r[h * NP] = simd::madd(wx, y[h * NP][u], r[h * NP]);
      TM_OP_UNROLL
      for (int i = 1; i < NP; ++i) {
        const int k = h * NP + i;
        s = simd::madd(ts[k], y[k][u], s);
        r[k] = simd::madd(wx, y[k][u], r[k]);
      }
      gw = simd::madd(xv, s, gw);
      gh[h][u] = simd::madd(wv, s, gh[h][u]);
    }
    gwb[u] = gw;
  }
  TM_OP_UNROLL
  for (int k = 0; k < NK; ++k) gt[pid[k]] = r[k];
}
#undef TM_OP_UNROLL
using OpFn = void (*)(const real*, const real*, const int32_t*, const int32_t*, const int32_t*, const real*,
                      const real*, real*, real*, real*, int64_t);
template <bool ST, class V>
inline OpFn op_block_fn(int nh, int np) {
  switch (nh * 16 + np) {
#define TM_OP_SHAPE(H, P) \
  case H * 16 + P: return &op_block<H, P, ST, V>;
    TM_OP_SHAPE(1, 1) TM_OP_SHAPE(2, 1) TM_OP_SHAPE(3, 1) TM_OP_SHAPE(4, 1) TM_OP_SHAPE(5, 1)
    TM_OP_SHAPE(6, 1) TM_OP_SHAPE(7, 1) TM_OP_SHAPE(8, 1) TM_OP_SHAPE(9, 1) TM_OP_SHAPE(10, 1)
    TM_OP_SHAPE(1, 2) TM_OP_SHAPE(2, 2) TM_OP_SHAPE(3, 2) TM_OP_SHAPE(4, 2) TM_OP_SHAPE(5, 2)
    TM_OP_SHAPE(1, 3) TM_OP_SHAPE(2, 3) TM_OP_SHAPE(3, 3)
    TM_OP_SHAPE(1, 4) TM_OP_SHAPE(2, 4)
    TM_OP_SHAPE(1, 5) TM_OP_SHAPE(2, 5)
    TM_OP_SHAPE(1, 6) TM_OP_SHAPE(1, 7) TM_OP_SHAPE(1, 8)
#undef TM_OP_SHAPE
    default: return nullptr;
  }
}
// One-pass backward of the fused conv (TM_CONV_ONEPASS=0: the receiver kernel and the sender term per edge, as
// before; the results differ in rounding only).
inline bool conv_onepass() {
  static const bool v = env_on_prefix("TM_CONV_ONEPASS");
  return v;
}

// Instruction-level forward kernel. TM_CONV_FWD=0: the previous loops (weighted inputs h * w written to a
// scratch row per input component, then one auto-vectorised pass over the channels per output component; A/B,
// bit-identical).
inline bool conv_fwd() {
  static const bool v = env_on_prefix("TM_CONV_FWD");
  return v;
}

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#define TM_CONV_FWD_UNROLL _Pragma("GCC unroll 16")
#else
#define TM_CONV_FWD_UNROLL
#endif

// One block of an instruction's forward work, the channel chunk (one vector) outermost: the weights are loaded
// once per chunk, the weighted inputs x = h * w are formed in registers (never written to scratch), and each
// accumulator row is loaded and stored once per chunk. NH hubs with NP partners each.
//  MODE kFwdByM: hubs are output components (rows of the accumulator ab), partners input components (rows of hb):
//    s = t0 x0, s += t1 x1 (, s += t2 x2), a[M] += s   NP = 2, 3: the sum of the previous loops, in the same order
//    a[M] += t_i x_i, i = 0, 1, ...                    NP = 1 or >= 4: one term at a time, as the previous loops
//  so results are bit-identical to the previous loops. Both write each step with simd::vmadd/madd ("a + t x", fused
//  in the x86 FMA builds) or a plain addition ("s = t x; a + s", not fused), so they do not depend on where a compiler
//  would contract (GCC 15 fused the two kernels differently). An input row used by several hubs is weighted once per
//  hub (one multiplication more per pair, against two loads and a store per row saved).
//  MODE kFwdShared: the same sums, but every hub of the block has the same partner rows (given once, part[0..NP)):
//  each weighted input is formed once per chunk and kept in a register across the hubs.
//  MODE kFwdByM1 (every output component of the instruction has a single pair): hubs are input components,
//  weighted once per chunk, partners the output rows they feed: a[M] += t x, again bit-identical.
// hub, part: element offsets of the rows (component * C); pid: pair ids. The accumulator rows of two hubs of one
// block may coincide (pieces of a hub with more than kRecvMaxPartners pairs), so ab is not restrict.
enum { kFwdByM = 0, kFwdByM1 = 1, kFwdShared = 2 };
template <int NH, int NP, int MODE>
void fwd_block(const real* hb, real* ab, const int32_t* hub, const int32_t* part, const int32_t* pid,
               const real* T, const real* __restrict wb, int64_t Cn) {
  using V = simd::Vec<real>;
  typedef typename V::v vec;
  constexpr bool BYM1 = MODE == kFwdByM1;
  constexpr int W = V::W, NK = NH * NP;
  const real* x[NH];  // hub rows
  const real* y[NK];  // partner rows
  real ts[NK];
  vec tv[NK];
  TM_CONV_FWD_UNROLL
  for (int h = 0; h < NH; ++h) x[h] = (BYM1 ? hb : ab) + hub[h];
  TM_CONV_FWD_UNROLL
  for (int k = 0; k < NK; ++k) {
    y[k] = (BYM1 ? ab : hb) + part[MODE == kFwdShared ? k % NP : k];
    ts[k] = T[pid[k]];
    tv[k] = simd::bcast<real>(ts[k]);
  }
  const int64_t nv = Cn & ~int64_t(W - 1);
  for (int64_t o = 0; o < nv; o += W) {
    const vec wv = simd::load(wb + o);
    if constexpr (MODE == kFwdShared) {
      vec xs[NP];
      TM_CONV_FWD_UNROLL
      for (int i = 0; i < NP; ++i) xs[i] = simd::load(y[i] + o) * wv;
      TM_CONV_FWD_UNROLL
      for (int h = 0; h < NH; ++h) {
        real* p = const_cast<real*>(x[h]) + o;
        vec a = simd::load(p);
        if constexpr (NP == 2 || NP == 3) {
          vec s = tv[h * NP] * xs[0];
          TM_CONV_FWD_UNROLL
          for (int i = 1; i < NP; ++i) s = simd::vmadd(tv[h * NP + i], xs[i], s);
          a = a + s;
        } else {
          TM_CONV_FWD_UNROLL
          for (int i = 0; i < NP; ++i) a = simd::vmadd(tv[h * NP + i], xs[i], a);
        }
        simd::store(p, a);
      }
      continue;
    }
    TM_CONV_FWD_UNROLL
    for (int h = 0; h < NH; ++h) {
      if constexpr (BYM1) {
        const vec xv = simd::load(x[h] + o) * wv;
        TM_CONV_FWD_UNROLL
        for (int i = 0; i < NP; ++i) {
          real* p = const_cast<real*>(y[h * NP + i]) + o;
          simd::store(p, simd::vmadd(tv[h * NP + i], xv, simd::load(p)));
        }
      } else {
        real* p = const_cast<real*>(x[h]) + o;
        vec a = simd::load(p);
        if constexpr (NP == 2 || NP == 3) {
          vec s = tv[h * NP] * (simd::load(y[h * NP] + o) * wv);
          TM_CONV_FWD_UNROLL
          for (int i = 1; i < NP; ++i) s = simd::vmadd(tv[h * NP + i], simd::load(y[h * NP + i] + o) * wv, s);
          a = a + s;
        } else {
          TM_CONV_FWD_UNROLL
          for (int i = 0; i < NP; ++i) a = simd::vmadd(tv[h * NP + i], simd::load(y[h * NP + i] + o) * wv, a);
        }
        simd::store(p, a);
      }
    }
  }
  for (int64_t u = nv; u < Cn; ++u) {  // the channels after the last whole vector
    const real wu = wb[u];
    TM_CONV_FWD_UNROLL
    for (int h = 0; h < NH; ++h) {
      if constexpr (BYM1) {
        const real xu = x[h][u] * wu;
        TM_CONV_FWD_UNROLL
        for (int i = 0; i < NP; ++i) {
          real* p = const_cast<real*>(y[h * NP + i]) + u;
          *p = simd::madd(ts[h * NP + i], xu, *p);
        }
      } else {
        real* p = const_cast<real*>(x[h]) + u;
        real a = *p;
        if constexpr (NP == 2 || NP == 3) {
          real s = ts[h * NP] * (y[h * NP][u] * wu);
          TM_CONV_FWD_UNROLL
          for (int i = 1; i < NP; ++i) s = simd::madd(ts[h * NP + i], y[h * NP + i][u] * wu, s);
          a = a + s;
        } else {
          TM_CONV_FWD_UNROLL
          for (int i = 0; i < NP; ++i) a = simd::madd(ts[h * NP + i], y[h * NP + i][u] * wu, a);
        }
        *p = a;
      }
    }
  }
}
#undef TM_CONV_FWD_UNROLL

using FwdFn = void (*)(const real*, real*, const int32_t*, const int32_t*, const int32_t*, const real*, const real*,
                       int64_t);
// the kernel of an (nh, np) block: the shapes of recv_block_fn (nh * np <= kRecvMaxPairs, np <= kRecvMaxPartners)
template <int MODE>
inline FwdFn fwd_block_fn(int nh, int np) {
  switch (nh * 16 + np) {
#define TM_FWD_SHAPE(H, P) \
  case H * 16 + P: return &fwd_block<H, P, MODE>;
    TM_FWD_SHAPE(1, 1) TM_FWD_SHAPE(2, 1) TM_FWD_SHAPE(3, 1) TM_FWD_SHAPE(4, 1) TM_FWD_SHAPE(5, 1)
    TM_FWD_SHAPE(6, 1) TM_FWD_SHAPE(7, 1) TM_FWD_SHAPE(8, 1) TM_FWD_SHAPE(9, 1) TM_FWD_SHAPE(10, 1)
    TM_FWD_SHAPE(1, 2) TM_FWD_SHAPE(2, 2) TM_FWD_SHAPE(3, 2) TM_FWD_SHAPE(4, 2) TM_FWD_SHAPE(5, 2)
    TM_FWD_SHAPE(1, 3) TM_FWD_SHAPE(2, 3) TM_FWD_SHAPE(3, 3)
    TM_FWD_SHAPE(1, 4) TM_FWD_SHAPE(2, 4)
    TM_FWD_SHAPE(1, 5) TM_FWD_SHAPE(2, 5)
    TM_FWD_SHAPE(1, 6) TM_FWD_SHAPE(1, 7) TM_FWD_SHAPE(1, 8)
#undef TM_FWD_SHAPE
    default: return nullptr;
  }
}

// ---------------------------------------------------------------- edge-tiled forward kernel
// The forward pass in tiles of a node's edges. Per
// instruction and channel chunk (two vectors) the accumulator rows of the instruction's output block stay in
// registers across the tile's edges, loaded and stored once per tile instead of once per edge; the weights of an
// edge on the spline path are evaluated from its table row in registers where they are used (no scratch row), and
// the pair coefficients T of the tile are formed for all its edges at once.
// TM_CONV_TILE: 0 the per-edge fwd_block path; 1 the tiled kernel with the per-edge path's sums: an output
// row with 2 or 3 pairs adds their sum, formed first (as fwd_block and the loops before it), every other row adds
// one term at a time, so results are bit-identical; 2 the tiled kernel adding one term at a time everywhere
// (rounding-level against 0 and 1). Unset: the build's default (kConvTileDefault). TM_CONV_TILE_EDGES=n: edges per tile
// (default 8 in fp64, 16 in fp32; 1-64; any value gives the same bits).
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#define TM_CONV_TILE_UNROLL _Pragma("GCC unroll 64")
#else
#define TM_CONV_TILE_UNROLL
#endif
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
// v3 and v4 builds: one term at a time, slightly faster per call than the order-keeping kernel (1); results
// differ from TM_CONV_TILE=0/1 at rounding level
constexpr int kConvTileDefault = 2;
#elif defined(__x86_64__)
// base build (a 32-byte vector is two SSE registers): faster per call in fp32, and in fp64 as tile_f2d converts the
// packed rows with cvtps2pd
constexpr int kConvTileDefault = 1;
#elif defined(__aarch64__)
// arm64 (NEON with FMA): the forward conv is faster per call in fp32 and fp64, so on in both
constexpr int kConvTileDefault = 1;
#else
constexpr int kConvTileDefault = 0;  // other targets: not measured
#endif
inline int conv_tile_mode() {
  static const int v = [] {
    const char* s = std::getenv("TM_CONV_TILE");
    if (!s || !*s) return kConvTileDefault;
    const int x = std::atoi(s);
    return x == 1 || x == 2 ? x : 0;
  }();
  return v;
}
inline int conv_tile_edges() {
  static const int v = [] {
    const int x = int(env_int("TM_CONV_TILE_EDGES", 0));
    return x > 0 ? std::min(x, 64) : (sizeof(real) == 8 ? 8 : 16);
  }();
  return v;
}

enum { kTileRows = 0, kTileSpline = 1 };
struct TileArgs {
  const real* const* hb;  // [ne] the sender's rows of the instruction's input block
  const void* const* wp;  // [ne] kTileRows: the edge's weights; kTileSpline: its table row
  const real* tf;         // [ne] kTileSpline: t in the edge's interval
  int64_t woff;           // the instruction's first weight column from wp[j]
  int64_t n_out;          // kTileSpline: columns of a table row
  const real* T;          // pair coefficients of the tile, T[(M * D1 + m1) * tep + j]
  int64_t tep;
  const int8_t* rows;     // run-time pattern (MASK 0): per output component M, rows[M * (D1 + 1)] pairs and their m1
  real* ab;               // the node's accumulator rows of the instruction's output block
  int64_t Cn;
  int ne;
  bool first;   // the accumulators start from zero (the first instruction that writes the block)
  bool packed;  // kTileSpline in fp64: packed rows, else rows of four real arrays (TM_SPLINE_PACK=0)
  bool ilv;     // kTileSpline in fp32: interleaved rows (RadialOp::build_ilv), chunks [4][16] of columns
};
using TileFn = void (*)(const TileArgs&);

// W floats from p as a vector of doubles (D = double). With AVX one vcvtps2pd from memory (GCC 13's
// __builtin_convertvector of a may_alias vector makes the fp64 kernel markedly slower)
template <class D>
__attribute__((always_inline)) inline typename simd::Vec<D>::v tile_f2d(const float* p) {
#if defined(__AVX__) && TM_SIMD_BYTES == 32 && !defined(__CUDACC__)
  return (typename simd::Vec<D>::v)_mm256_cvtps_pd(_mm_loadu_ps(p));  // one vcvtps2pd from memory
#elif defined(__SSE2__) && defined(__GNUC__) && TM_SIMD_BYTES == 32 && !defined(__CUDACC__)
  // base build (SSE2): two cvtps2pd of two floats each, loaded as 8 bytes (no read past p[3]); the conversion is
  // exact, so the values are those of the other branches
  const __m128d lo = _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
  const __m128d hi = _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 2))));
  return (typename simd::Vec<D>::v)__builtin_shufflevector(lo, hi, 0, 1, 2, 3);
#elif defined(__GNUC__) && !defined(__CUDACC__)
  typedef float vf __attribute__((vector_size(TM_SIMD_BYTES / 2), aligned(4), may_alias));
  return __builtin_convertvector(*reinterpret_cast<const vf*>(p), typename simd::Vec<D>::v);
#else
  typename simd::Vec<D>::v r;
  for (int i = 0; i < simd::Vec<D>::W; ++i) r[i] = D(p[i]);
  return r;
#endif
}
// Vector types shared by the tiled forward and instruction-level backward kernels.
// Only the backward dE/dT dot products reduce across lanes and change rounding with width.
template <class T>
struct TileYT {
  typedef typename simd::Vec<T>::v v;
  static constexpr int W = simd::Vec<T>::W;
  static __attribute__((always_inline)) inline v load(const T* p) { return simd::load(p); }
  static __attribute__((always_inline)) inline void store(T* p, v x) { simd::store(p, x); }
  static __attribute__((always_inline)) inline v bcast(T x) { return simd::bcast<T>(x); }
  static __attribute__((always_inline)) inline v zero() { return simd::zero<T>(); }
  template <class D = T>
  static __attribute__((always_inline)) inline v f2d(const float* p) { return tile_f2d<D>(p); }  // T = double
};
using TileY = TileYT<real>;
#if defined(__AVX512F__) && !defined(__CUDACC__)
#define TM_CONV_TILE_ZMM_BUILD 1
template <class T>
struct TileZT {
  typedef T v __attribute__((vector_size(64)));
  typedef T vu __attribute__((vector_size(64), aligned(sizeof(T)), may_alias));
  static constexpr int W = 64 / int(sizeof(T));
  static __attribute__((always_inline)) inline v load(const T* p) { return *reinterpret_cast<const vu*>(p); }
  static __attribute__((always_inline)) inline void store(T* p, v x) { *reinterpret_cast<vu*>(p) = x; }
  static __attribute__((always_inline)) inline v bcast(T x) {
    if constexpr (sizeof(T) == 8) return (v)_mm512_set1_pd(x);
    else return (v)_mm512_set1_ps(x);
  }
  static __attribute__((always_inline)) inline v zero() {
    v z = {};
    return z;
  }
  template <class D = T>
  static __attribute__((always_inline)) inline v f2d(const float* p) {  // T = double: one vcvtps2pd from memory
    return (v)_mm512_cvtps_pd(_mm256_loadu_ps(p));
  }
};
using TileZ = TileZT<real>;
inline bool conv_bwd_zmm(int64_t channels) {
  static const bool on = env_on_prefix("TM_CONV_BWD_ZMM");
  return on && channels >= 64 && channels % (2 * TileZ::W) == 0;
}
#endif
// TM_CONV_TILE_ZMM (v4 module only): 1 the tiled forward on chunks of two 64-byte vectors, 0 two of the build's 32-byte
// vectors. An op whose channel count is not a multiple of the 64-byte chunk (16 in fp64, 32 in fp32) keeps the 32-byte
// kernel. One 64-byte vector per chunk is no faster than two.
inline bool conv_tile_zmm() {
  static const bool v = env_int("TM_CONV_TILE_ZMM", 1) != 0;
  return v;
}

// The weights of an edge at n channels (whole vectors) from its B-spline row p, whose six rows lie st apart: the sums
// of RadialOp::bspline_eval with the interval's weights b. With DER also dR/dr, with the weights b + 6, into w + n. The
// kernels then read the weights from w. In a loop of their own the interval's weights stay in registers, and the six
// rows are read once for all components.
template <bool DER, class VT>
__attribute__((noinline)) void bspline_fill(const real* p, int64_t st, const real* b, real* w, int64_t n, const real* const* next = nullptr,
                                            int count = 0) {
  typedef typename VT::v vec;
  constexpr bool fp64 = std::is_same_v<real, double>;
  constexpr int W = VT::W, N = fp64 ? 6 : 5;
  constexpr int order[2][6] = {{4, 0, 3, 1, 2, 0}, {2, 3, 1, 4, 0, 5}};
  vec c[N], d[N];
  TM_CONV_TILE_UNROLL
  for (int i = 0; i < N; ++i) {
    c[i] = VT::bcast(b[order[fp64][i]]);
    if constexpr (DER) d[i] = VT::bcast(b[6 + order[fp64][i]]);
  }
  const real* row[N];  // fp32: the third row, plus the differences of the others from it
  TM_CONV_TILE_UNROLL
  for (int i = 0; i < N; ++i) row[i] = p + order[fp64][i] * st + (fp64 ? 0 : st / 2);
  for (int64_t o = 0; o < n; o += W) {
    for (int i = 0; i < count; ++i) __builtin_prefetch(next[i] + o);
    vec v = simd::in_reg(VT::load(row[0] + o)), x = c[0] * v, y;
    if constexpr (DER) y = d[0] * v;
    TM_CONV_TILE_UNROLL
    for (int i = 1; i < N; ++i) {
      v = simd::in_reg(VT::load(row[i] + o));
      x = simd::vmadd(c[i], v, x);
      if constexpr (DER) y = simd::vmadd(d[i], v, y);
    }
    if constexpr (!fp64) x = VT::load(p + 2 * st + o) + x;
    VT::store(w + o, x);
    if constexpr (DER) VT::store(w + n + o, y);
  }
}
using FillFn = void (*)(const real*, int64_t, const real*, real*, int64_t, const real* const*, int);
inline int fill_pf() { static const int v = int(env_int("TM_PF", 0)); return v; }

// the cubic from a packed fp64 row: double A, B; float C, D (only instantiated in fp64)
template <int NV, class VT>
__attribute__((always_inline)) inline void tile_w_packed(const TileArgs& a, int j, int64_t o, typename VT::v* w) {
  constexpr int W = VT::W;
  const typename VT::v tv = VT::bcast(a.tf[j]);
  const int64_t n = a.n_out;
  const unsigned char* P = static_cast<const unsigned char*>(a.wp[j]);
  const real* A = reinterpret_cast<const real*>(P) + a.woff + o;
  const float* Cf = reinterpret_cast<const float*>(P + 16 * n) + a.woff + o;
  TM_CONV_TILE_UNROLL
  for (int v = 0; v < NV; ++v)
    w[v] = simd::vmadd(tv, simd::vmadd(tv, simd::vmadd(tv, VT::f2d(Cf + n + v * W), VT::f2d(Cf + v * W)),
                                       VT::load(A + n + v * W)),
                       VT::load(A + v * W));
}

// Edge j's weights at channel o of the instruction, NV vectors: loaded (kTileRows), or the cubic of spline_eval
// from the table row, A + t (B + t (C + t D)) with the same explicit multiply-adds, so the same values
template <int NV, int WSRC, class VT>
__attribute__((always_inline)) inline void tile_w(const TileArgs& a, int j, int64_t o, typename VT::v* w) {
  constexpr int W = VT::W;
  if constexpr (WSRC == kTileSpline) {
    bool packed = false;
    if constexpr (std::is_same_v<real, double>) packed = a.packed;  // packed fp64 rows (else TM_SPLINE_PACK=0)
    if (packed) {
      if constexpr (std::is_same_v<real, double>) tile_w_packed<NV, VT>(a, j, o, w);
    } else if (std::is_same_v<real, float> && a.ilv) {  // interleaved: column c's A at (c/16*4)*16 + c%16, B 16 on
      constexpr int64_t Q = 16;
      static_assert(Q % W == 0, "a vector must not straddle a chunk of the interleaved row");
      const typename VT::v tv = VT::bcast(a.tf[j]);
      const real* R = static_cast<const real*>(a.wp[j]);
      TM_CONV_TILE_UNROLL
      for (int v = 0; v < NV; ++v) {
        const int64_t c = a.woff + o + v * W;
        const real* A = R + (c / Q * 4) * Q + c % Q;
        w[v] = simd::vmadd(tv, simd::vmadd(tv, simd::vmadd(tv, VT::load(A + 3 * Q), VT::load(A + 2 * Q)),
                                           VT::load(A + Q)),
                           VT::load(A));
      }
    } else {
      const typename VT::v tv = VT::bcast(a.tf[j]);
      const int64_t n = a.n_out;
      const real* A = static_cast<const real*>(a.wp[j]) + a.woff + o;
      TM_CONV_TILE_UNROLL
      for (int v = 0; v < NV; ++v)
        w[v] = simd::vmadd(tv, simd::vmadd(tv, simd::vmadd(tv, VT::load(A + 3 * n + v * W), VT::load(A + 2 * n + v * W)),
                                           VT::load(A + n + v * W)),
                           VT::load(A + v * W));
    }
  } else {
    const real* q = static_cast<const real*>(a.wp[j]) + a.woff + o;
    TM_CONV_TILE_UNROLL
    for (int v = 0; v < NV; ++v) w[v] = VT::load(q + v * W);
  }
}

// ---------------------------------------------------------------- backward kernel on the spline rows
// One block of an instruction's backward with the weights and their derivatives evaluated from the edge's table row
// in registers. TM_CONV_BWD_ROWS=0: both are first written to scratch rows, recv_block or op_block writes dE/dweights
// to a third, and a last pass multiplies it by dR/dr (the results differ in rounding only). The block is that of
// recv_block, or of op_block when SEND (the hubs are input components and their dE/dH goes to ghb).
//   a.gr += gw * (B + t (2 C + 3 t D))   lane by lane: the block's part of dE/dr, without the interval's 1 / h
// Default: on for x86 with FMA, and in fp32 for the x86 base build. In fp64 the base build has too few registers: the
// weights of an instruction of several blocks are evaluated in each, which cost more than the scratch rows saved.
// Other CPUs keep the scratch rows (not measured there).
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__FMA__)
constexpr bool kConvBwdRows = true;
#else
constexpr bool kConvBwdRows = sizeof(real) == 4;
#endif
#else
constexpr bool kConvBwdRows = false;
#endif
inline bool conv_bwd_rows() {
  static const bool v = env_int("TM_CONV_BWD_ROWS", kConvBwdRows ? 1 : 0) != 0;
  return v;
}
struct RowRef {
  const void* row;  // the edge's table row
  real t[12];  // cubic rows: t; B-spline rows: the weights of the value and of dR/dr, six each (spline_row_d)
  bool plain;  // a cubic row of four arrays of n_out reals, else the default layout of the precision
  int64_t n_out, woff;  // columns of a cubic row, reals from one B-spline row to the next; the slot of the
                        // instruction's first weight
};
struct RowArgs : RowRef {
  alignas(64) real gr[64 / sizeof(real)];  // dE/dr in lanes (a kernel's vector)
};
// An edge in the backward: its row, and the node s whose features it reads.
struct RowEdge : RowArgs {
  real inv_h;
  int64_t e, s;
};
// The same of an edge that waits for its passes, with its row of dE/dH (-1: none), and the number of edges from this one on
// that go through the kernels together.
struct PartEdge : RowRef {
  real inv_h;
  int64_t e, s;
  int32_t slot, run;
};
template <class Edge>
constexpr int64_t kEdgeStride = sizeof(Edge) / sizeof(real);  // from one edge's t to the next one's in an array
static_assert(sizeof(RowEdge) % sizeof(real) == 0 && sizeof(PartEdge) % sizeof(real) == 0);
// Value and derivative at channels [o, o + W). CubicRow: the derivative in t.
template <class VT>
struct CubicRow {
  typedef typename VT::v vec;
  const RowRef& a;
  const vec tv, t3, two;
  explicit __attribute__((always_inline)) CubicRow(const RowRef& args)
      : a(args), tv(VT::bcast(args.t[0])), t3(VT::bcast(3 * args.t[0])), two(VT::bcast(real(2))) {}
  __attribute__((always_inline)) inline void eval(int64_t o, vec& w, vec& dw) const {
    constexpr bool fp64 = std::is_same_v<real, double>;
    constexpr uint64_t Q = 16;  // interleaved fp32 row: chunks of 16 columns, each [A, B, C, D][16]
    const uint64_t c = uint64_t(a.woff + o);
    const int64_t step = a.plain || fp64 ? a.n_out : int64_t(Q);  // from a column's A to its B
    const real* p = static_cast<const real*>(a.row) + (a.plain || fp64 ? c : c / Q * 4 * Q + c % Q);
    const vec A = VT::load(p), B = VT::load(p + step);
    vec C, D;
    if (fp64 && !a.plain) {  // packed fp64 row: double A, B; float C, D
      if constexpr (fp64) {
        const float* q = reinterpret_cast<const float*>(static_cast<const real*>(a.row) + 2 * a.n_out) + c;
        C = VT::f2d(q);
        D = VT::f2d(q + a.n_out);
      }
    } else {
      C = VT::load(p + 2 * step);
      D = VT::load(p + 3 * step);
    }
    w = simd::vmadd(tv, simd::vmadd(tv, simd::vmadd(tv, D, C), B), A);
    dw = simd::vmadd(tv, simd::vmadd(two, C, t3 * D), B);
  }
};
// A row of n_out weights and after it their derivatives (bspline_fill).
template <class VT>
struct ReadyRow {
  typedef typename VT::v vec;
  const real* const p;
  const int64_t n;
  explicit __attribute__((always_inline)) ReadyRow(const RowRef& a) : p(static_cast<const real*>(a.row)), n(a.n_out) {}
  __attribute__((always_inline)) inline void eval(int64_t o, vec& w, vec& dw) const {
    w = simd::in_reg(VT::load(p + o));
    dw = VT::load(p + n + o);
  }
};
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#define TM_ROW_UNROLL _Pragma("GCC unroll 16")
#else
#define TM_ROW_UNROLL
#endif
template <int NH, int NP, bool SEND, class V, class Row>
void row_block(const real* xb, const real* yb, const int32_t* hub, const int32_t* part, const int32_t* pid,
               const real* T, RowArgs& a, real* gt, real* ghb, int64_t Cn) {
  typedef typename V::v vec;
  constexpr int W = V::W, NK = NH * NP, NC = NK <= 3 ? 2 : 1;
  const real* x[NH];
  real* gh[NH];
  const real* y[NK];
  vec tk[NK], d[NK][NC], gr[NC];
  TM_ROW_UNROLL
  for (int h = 0; h < NH; ++h) {
    x[h] = xb + hub[h];
    if constexpr (SEND) gh[h] = ghb + hub[h];
  }
  TM_ROW_UNROLL
  for (int k = 0; k < NK; ++k) {
    y[k] = yb + part[k];
    tk[k] = V::bcast(T[pid[k]]);
    TM_ROW_UNROLL
    for (int c = 0; c < NC; ++c) d[k][c] = V::zero();
  }
  TM_ROW_UNROLL
  for (int c = 0; c < NC; ++c) gr[c] = V::zero();
  const Row row(a);
  for (int64_t u = 0; u < Cn; u += NC * W) {  // whole pairs of vectors
    TM_ROW_UNROLL
    for (int c = 0; c < NC; ++c) {
      const int64_t o = u + c * W;
      vec w, dw;
      row.eval(o, w, dw);
      vec gw;
      TM_ROW_UNROLL
      for (int h = 0; h < NH; ++h) {
        const vec xv = simd::in_reg(V::load(x[h] + o));
        const vec wx = w * xv;
        vec yv = simd::in_reg(V::load(y[h * NP] + o));
        vec s = tk[h * NP] * yv;
        d[h * NP][c] = simd::vmadd(wx, yv, d[h * NP][c]);
        TM_ROW_UNROLL
        for (int i = 1; i < NP; ++i) {
          const int k = h * NP + i;
          yv = simd::in_reg(V::load(y[k] + o));
          s = simd::vmadd(tk[k], yv, s);
          d[k][c] = simd::vmadd(wx, yv, d[k][c]);
        }
        gw = h == 0 ? xv * s : simd::vmadd(xv, s, gw);
        if constexpr (SEND) V::store(gh[h] + o, simd::vmadd(w, s, V::load(gh[h] + o)));
      }
      gr[c] = simd::vmadd(gw, dw, gr[c]);
    }
  }
  TM_ROW_UNROLL
  for (int k = 0; k < NK; ++k) {
    vec dk = d[k][0];
    TM_ROW_UNROLL
    for (int c = 1; c < NC; ++c) dk += d[k][c];
    gt[pid[k]] = simd::hsum_inl<real>(dk);
  }
  TM_ROW_UNROLL
  for (int c = 1; c < NC; ++c) gr[0] += gr[c];
  V::store(a.gr, V::load(a.gr) + gr[0]);
}
#if defined(TM_CONV_TILE_ZMM_BUILD)
// gt[k] = the sum of the lanes of d[k], four vectors at a time.
template <int N>
__attribute__((always_inline)) inline void lane_sums(const TileZ::v* d, real* gt) {
  TM_ROW_UNROLL
  for (int k = 0; k < N; k += 4) {
    const auto at = [&](int i) { return k + i < N ? d[k + i] : TileZ::zero(); };
    const int left = std::min(4, N - k);
    if constexpr (sizeof(real) == 4) {
      const __m512 a = (__m512)at(0), b = (__m512)at(1), c = (__m512)at(2), e = (__m512)at(3);
      const __m512 ab = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
      const __m512 ce = _mm512_add_ps(_mm512_unpacklo_ps(c, e), _mm512_unpackhi_ps(c, e));
      const __m512 q = _mm512_add_ps(_mm512_shuffle_ps(ab, ce, 0x44), _mm512_shuffle_ps(ab, ce, 0xee));
      const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(q),
                                     _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(q), 1)));
      const __m128 r = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
      _mm_mask_storeu_ps(gt + k, __mmask8((1 << left) - 1), r);
    } else {
      const __m512d a = (__m512d)at(0), b = (__m512d)at(1), c = (__m512d)at(2), e = (__m512d)at(3);
      const __m512d ab = _mm512_add_pd(_mm512_unpacklo_pd(a, b), _mm512_unpackhi_pd(a, b));
      const __m512d ce = _mm512_add_pd(_mm512_unpacklo_pd(c, e), _mm512_unpackhi_pd(c, e));
      const __m512d q = _mm512_add_pd(_mm512_shuffle_f64x2(ab, ce, 0x44), _mm512_shuffle_f64x2(ab, ce, 0xee));
      // q: [a b | a b | c e | c e]
      const __m512d r = _mm512_add_pd(q, _mm512_shuffle_f64x2(q, q, 0xb1));
      _mm256_mask_storeu_pd(gt + k, __mmask8((1 << left) - 1),
                            _mm512_castpd512_pd256(_mm512_shuffle_f64x2(r, r, 0x08)));
    }
  }
}
// The backward of one edge and instruction (row_block) with all its pairs (M, m1) in one pass over the channels, so
// that the radial weights are formed once: dE/dT and after it dE/dr into gt and, when SEND, the sender term into gh.
// Bit M D1 + m1 of MASK: the instruction has that pair. The pairs are numbered by M, then m1.
template <int D1, int D2, uint64_t MASK, bool SEND, class V, class Row>
__attribute__((noinline)) void pass_instr(const real* h, const real* go, const real* T, const RowRef& a, real* gt,
                                          real* gh, int64_t Cn) {
  typedef typename V::v vec;
  constexpr int W = V::W, NK = __builtin_popcountll(MASK);
  vec d[NK + 1];
  TM_ROW_UNROLL
  for (int k = 0; k <= NK; ++k) d[k] = V::zero();
  const Row row(a);
  for (int64_t o = 0; o < Cn; o += W) {
    vec w, dw, x[D1], wx[D1], s[D1];
    row.eval(o, w, dw);
    TM_ROW_UNROLL
    for (int m = 0; m < D1; ++m) {
      x[m] = simd::in_reg(V::load(h + m * Cn + o));
      wx[m] = w * x[m];
    }
    TM_ROW_UNROLL
    for (int M = 0; M < D2; ++M) {
      const vec y = simd::in_reg(V::load(go + M * Cn + o));
      TM_ROW_UNROLL
      for (int m = 0; m < D1; ++m) {
        if (!(MASK >> (M * D1 + m) & 1)) continue;
        const int k = __builtin_popcountll(MASK & ((uint64_t(1) << (M * D1 + m)) - 1));
        bool first = true;
        TM_ROW_UNROLL
        for (int q = 0; q < M; ++q) first = first && !(MASK >> (q * D1 + m) & 1);
        s[m] = first ? V::bcast(T[k]) * y : simd::vmadd(V::bcast(T[k]), y, s[m]);
        d[k] = simd::vmadd(wx[m], y, d[k]);
      }
    }
    vec gw = x[0] * s[0];
    TM_ROW_UNROLL
    for (int m = 1; m < D1; ++m) gw = simd::vmadd(x[m], s[m], gw);
    d[NK] = simd::vmadd(gw, dw, d[NK]);
    if constexpr (SEND) {
      TM_ROW_UNROLL
      for (int m = 0; m < D1; ++m) V::store(gh + m * Cn + o, simd::vmadd(w, s[m], V::load(gh + m * Cn + o)));
    }
  }
  lane_sums<NK + 1>(d, gt);
}
using PassFn = void (*)(const real*, const real*, const real*, const RowRef&, real*, real*, int64_t);
// The kernels [SEND] of a pattern of the foundation models (a scalar or vector sender), or null.
template <class V, class Row>
inline std::array<PassFn, 2> pass_fns(int d1, int d2, uint64_t mask) {
#define TM_PASS(D1, D2, MASK)                  \
  if (d1 == D1 && d2 == D2 && mask == MASK##ull) \
    return {&pass_instr<D1, D2, MASK##ull, false, V, Row>, &pass_instr<D1, D2, MASK##ull, true, V, Row>};
  TM_PASS(1, 1, 0x1) TM_PASS(1, 3, 0x7) TM_PASS(1, 5, 0x1F) TM_PASS(1, 7, 0x7F)
  TM_PASS(3, 1, 0x7) TM_PASS(3, 3, 0x111) TM_PASS(3, 3, 0x1FF) TM_PASS(3, 5, 0x5DDD) TM_PASS(3, 5, 0x7FFF)
  TM_PASS(3, 7, 0x17FFFD)
#undef TM_PASS
  return {nullptr, nullptr};
}
#endif
#undef TM_ROW_UNROLL
using RowFn = void (*)(const real*, const real*, const int32_t*, const int32_t*, const int32_t*, const real*,
                       RowArgs&, real*, real*, int64_t);
template <bool SEND, class V, class Row = CubicRow<V>>
inline RowFn row_block_fn(int nh, int np) {
  switch (nh * 16 + np) {
#define TM_ROW_SHAPE(H, P) \
  case H * 16 + P: return &row_block<H, P, SEND, V, Row>;
    TM_ROW_SHAPE(1, 1) TM_ROW_SHAPE(2, 1) TM_ROW_SHAPE(3, 1) TM_ROW_SHAPE(4, 1) TM_ROW_SHAPE(5, 1)
    TM_ROW_SHAPE(6, 1) TM_ROW_SHAPE(7, 1) TM_ROW_SHAPE(8, 1) TM_ROW_SHAPE(9, 1) TM_ROW_SHAPE(10, 1)
    TM_ROW_SHAPE(1, 2) TM_ROW_SHAPE(2, 2) TM_ROW_SHAPE(3, 2) TM_ROW_SHAPE(4, 2) TM_ROW_SHAPE(5, 2)
    TM_ROW_SHAPE(1, 3) TM_ROW_SHAPE(2, 3) TM_ROW_SHAPE(3, 3)
    TM_ROW_SHAPE(1, 4) TM_ROW_SHAPE(2, 4)
    TM_ROW_SHAPE(1, 5) TM_ROW_SHAPE(2, 5)
    TM_ROW_SHAPE(1, 6) TM_ROW_SHAPE(1, 7) TM_ROW_SHAPE(1, 8)
#undef TM_ROW_SHAPE
    default: return nullptr;
  }
}

// One instruction over one tile: D1 input and D2 output components; MASK bit M * D1 + m1 set for each pair (M, m1),
// or 0 for a pattern given at run time (a.rows); NV vectors (of type VT) per channel chunk; ORD: the per-edge path's
// sums (2-3 pairs of a row summed first). Per chunk the D2 accumulator rows stay in registers; per edge
// x[m1] = h[m1] * w, then each row adds its pairs in pair order (ascending m1), so an output element sums over the
// edges in order.
template <int D1, int D2, uint64_t MASK, int NV, int WSRC, bool ORD, class VT>
__attribute__((noinline)) void tile_instr(const TileArgs& a) {
  typedef typename VT::v vec;
  constexpr int W = VT::W;
  [[maybe_unused]] constexpr uint64_t RB = (uint64_t(1) << D1) - 1;
  const int64_t Cn = a.Cn, tep = a.tep;
  const int ne = a.ne;
  const bool first = a.first;
  real* __restrict const ab = a.ab;
  for (int64_t o = 0; o < Cn; o += NV * W) {
    vec acc[D2][NV];
    TM_CONV_TILE_UNROLL
    for (int M = 0; M < D2; ++M) {
      TM_CONV_TILE_UNROLL
      for (int v = 0; v < NV; ++v) acc[M][v] = first ? VT::zero() : VT::load(ab + M * Cn + o + v * W);
    }
    for (int j = 0; j < ne; ++j) {
      vec w[NV];
      tile_w<NV, WSRC, VT>(a, j, o, w);
      const real* const h = a.hb[j] + o;
      vec x[D1][NV];
      TM_CONV_TILE_UNROLL
      for (int m1 = 0; m1 < D1; ++m1) {
        TM_CONV_TILE_UNROLL
        for (int v = 0; v < NV; ++v) x[m1][v] = VT::load(h + m1 * Cn + v * W) * w[v];
      }
      const real* const Tj = a.T + j;
      if constexpr (MASK != 0) {
        TM_CONV_TILE_UNROLL
        for (int M = 0; M < D2; ++M) {
          const int npm = __builtin_popcountll((MASK >> (M * D1)) & RB);
          if (ORD && npm >= 2 && npm <= 3) {
            vec s[NV];
            bool any = false;
            TM_CONV_TILE_UNROLL
            for (int m1 = 0; m1 < D1; ++m1) {
              if ((MASK >> (M * D1 + m1)) & 1) {
                const vec tb = VT::bcast(Tj[(M * D1 + m1) * tep]);
                TM_CONV_TILE_UNROLL
                for (int v = 0; v < NV; ++v) s[v] = any ? simd::vmadd(tb, x[m1][v], s[v]) : tb * x[m1][v];
                any = true;
              }
            }
            TM_CONV_TILE_UNROLL
            for (int v = 0; v < NV; ++v) acc[M][v] = acc[M][v] + s[v];
            continue;
          }
          TM_CONV_TILE_UNROLL
          for (int m1 = 0; m1 < D1; ++m1) {
            if ((MASK >> (M * D1 + m1)) & 1) {
              const vec tb = VT::bcast(Tj[(M * D1 + m1) * tep]);
              TM_CONV_TILE_UNROLL
              for (int v = 0; v < NV; ++v) acc[M][v] = simd::vmadd(tb, x[m1][v], acc[M][v]);
            }
          }
        }
      } else {  // pattern at run time: the same sums, written out per pair count
        TM_CONV_TILE_UNROLL
        for (int M = 0; M < D2; ++M) {
          const int8_t* r = a.rows + M * (D1 + 1);
          const int npm = r[0];
          const real* const Tr = Tj + M * D1 * tep;
          if (ORD && npm == 2) {
            const vec t0 = VT::bcast(Tr[r[1] * tep]), t1 = VT::bcast(Tr[r[2] * tep]);
            TM_CONV_TILE_UNROLL
            for (int v = 0; v < NV; ++v) {
              vec s = t0 * x[r[1]][v];
              s = simd::vmadd(t1, x[r[2]][v], s);
              acc[M][v] = acc[M][v] + s;
            }
          } else if (ORD && npm == 3) {
            const vec t0 = VT::bcast(Tr[r[1] * tep]), t1 = VT::bcast(Tr[r[2] * tep]),
                      t2 = VT::bcast(Tr[r[3] * tep]);
            TM_CONV_TILE_UNROLL
            for (int v = 0; v < NV; ++v) {
              vec s = t0 * x[r[1]][v];
              s = simd::vmadd(t1, x[r[2]][v], s);
              s = simd::vmadd(t2, x[r[3]][v], s);
              acc[M][v] = acc[M][v] + s;
            }
          } else {
            for (int k = 0; k < npm; ++k) {
              const vec tb = VT::bcast(Tr[r[1 + k] * tep]);
              TM_CONV_TILE_UNROLL
              for (int v = 0; v < NV; ++v) acc[M][v] = simd::vmadd(tb, x[r[1 + k]][v], acc[M][v]);
            }
          }
        }
      }
    }
    TM_CONV_TILE_UNROLL
    for (int M = 0; M < D2; ++M) {
      TM_CONV_TILE_UNROLL
      for (int v = 0; v < NV; ++v) VT::store(ab + M * Cn + o + v * W, acc[M][v]);
    }
  }
}

// The kernel of an instruction (d1, d2 in 1, 3, 5, 7): the pattern's own kernel for the dense patterns and the three
// sparse patterns of MACE-OMAT-0 medium's second layer (l 1 x l 0 -> l 1, l 1 x l 1 -> l 2, l 1 x l 2 -> l 3), else
// the run-time pattern kernel of the shape (*exact false). Null for other shapes. NV vectors of type VT per chunk.
constexpr int kTileNV = 2;  // vectors per channel chunk (TileY)
template <int WSRC, bool ORD, class VT = TileY, int NV = kTileNV>
inline TileFn tile_fn(int d1, int d2, uint64_t mask, bool* exact) {
  *exact = true;
#define TM_TILE_EXACT(D1, D2, MASK) \
  if (d1 == D1 && d2 == D2 && mask == MASK##ull) return &tile_instr<D1, D2, MASK##ull, NV, WSRC, ORD, VT>;
  TM_TILE_EXACT(3, 3, 0x111)
  TM_TILE_EXACT(3, 5, 0x5DDD)
  TM_TILE_EXACT(3, 7, 0x17FFFD)
#undef TM_TILE_EXACT
#define TM_TILE_SHAPE(D1, D2)                                                                    \
  if (d1 == D1 && d2 == D2) {                                                                    \
    constexpr uint64_t dense = (uint64_t(1) << (D1 * D2)) - 1;                                   \
    if (mask == dense) return &tile_instr<D1, D2, dense, NV, WSRC, ORD, VT>;                     \
    *exact = false;                                                                              \
    return &tile_instr<D1, D2, 0, NV, WSRC, ORD, VT>;                                            \
  }
  TM_TILE_SHAPE(1, 1) TM_TILE_SHAPE(1, 3) TM_TILE_SHAPE(1, 5) TM_TILE_SHAPE(1, 7)
  TM_TILE_SHAPE(3, 1) TM_TILE_SHAPE(3, 3) TM_TILE_SHAPE(3, 5) TM_TILE_SHAPE(3, 7)
  TM_TILE_SHAPE(5, 1) TM_TILE_SHAPE(5, 3) TM_TILE_SHAPE(5, 5) TM_TILE_SHAPE(5, 7)
  TM_TILE_SHAPE(7, 1) TM_TILE_SHAPE(7, 3) TM_TILE_SHAPE(7, 5) TM_TILE_SHAPE(7, 7)
#undef TM_TILE_SHAPE
  *exact = false;
  return nullptr;
}

struct Instr {
  int in_block, out_block, sh_off;
  int64_t w_off;  // column in the radial function
  // entries sorted by m1: (M, m1, m2, cg); also read by the CUDA backend
  std::vector<int32_t> M, m1, m2;
  std::vector<real> cg;
  std::vector<int32_t> m1_ptr;  // entries for m1 = k are [m1_ptr[k], m1_ptr[k+1])

  // CPU schedule. Pair p = (pM[p], pm1[p]) owns the triples [pair_k[p], pair_k[p+1]) of
  // (tm2, tcg); T[p] = sum_k tcg[k] * Y[sh_off + tm2[k]].
  bool direct_y = false;
  int d1 = 0, d2 = 0;
  std::vector<int32_t> pM, pm1, pair_k, tm2;
  std::vector<real> tcg;
  std::vector<int32_t> grp_M, grp_p;  // pairs [grp_p[g], grp_p[g+1]) share output component grp_M[g]
  std::vector<int32_t> mm_ptr, mm_pairs;  // pair ids with input component m1: mm_pairs[mm_ptr[m1]..)
};

// Partial reverse-edge map: edges are paired where they can be and the rest is listed by sender. Edge e and
// rev[e] are a pair when each is the other's only edge with the ends swapped and the exactly negated vector, so the
// pairing is an involution; every other edge has rev[e] = -1 and is "unpaired" (in a domain halo: the edges whose
// sender is a ghost row, which receives no edges). The fused pass forms a paired edge's sender term in the receiver
// pass of its partner, and a residual sender pass over nodes/ptr/edges forms the unpaired edges' terms.
struct ConvRevPart {
  std::vector<int64_t> rev;         // [E] partner edge, or -1
  std::vector<int64_t> nodes;       // senders with at least one unpaired edge, ascending
  std::vector<int64_t> ptr, edges;  // unpaired edges of nodes[k]: edges[ptr[k]..ptr[k + 1]), ascending edge id
  int64_t E = -1;                   // edge count the map was built for (-1: none)
  int64_t n_paired = 0;             // edges with a partner
};
// Reverse-edge map shared by the conv ops of one engine (Engine::conv_rev): built once per graph and verified
// once per compute call (the first conv op's forward starts a call) instead of once per op. TM_CONV_REVT=0: each op
// keeps and verifies its own map and forms the reverse edge's T from that edge's harmonics, as before.
struct ConvRevMap {
  std::vector<int64_t> rev;
  int64_t bad_e = -1, bad_E = 0;   // an edge without a unique reverse edge in the last failed scan
  uint64_t call = 0, checked = 0;  // compute calls started; the call the map was last verified in (0: none)
  bool ok = false;                 // the result of that verification
  ConvRevPart part;                // the partial map, verified once per call as well
  uint64_t part_checked = 0;
  bool part_ok = false;            // it has at least one pair
  // The edges of each receiver n by the species of the sender and then by length: edge row_ptr[n] + order[row_ptr[n] + i]
  // is the i-th. Edges of about the same length read the same rows of the radial table. It follows from the receiver's
  // own edges alone. Formed once per call.
  std::vector<int32_t> order;
  uint64_t ordered = 0;
  static uint32_t length_key(const Graph& g, int64_t e) {  // in the order of r, which is positive
    const float r = float(g.r[e]);
    uint32_t bits;
    std::memcpy(&bits, &r, 4);
    return bits >> 4;
  }
  // later: the caller puts the edges of each node in order, by order_node, before it reads them; otherwise null.
  const int32_t* edge_order(const Graph& g, bool* later = nullptr) {
    if (later) *later = false;
    if (ordered == call && int64_t(order.size()) == g.E) return order.data();
    ordered = call;
    order.resize(size_t(g.E));
    if (later) return *later = true, order.data();
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (tm_worth(10. * double(g.E)))
#endif
    for (int64_t n = 0; n < g.N; ++n) order_node(g, n);
    return order.data();
  }
  void order_node(const Graph& g, int64_t n) {
    thread_local std::vector<uint64_t> key;
    const int64_t a = g.row_ptr[n], m = g.row_ptr[n + 1] - a;
    key.resize(size_t(m));
    for (int64_t i = 0; i < m; ++i)
      key[size_t(i)] = uint64_t(g.species[size_t(g.sender[a + i])]) << 56 | uint64_t(length_key(g, a + i)) << 28 |
                       uint64_t(i);
    std::sort(key.begin(), key.end());
    for (int64_t i = 0; i < m; ++i) order[size_t(a + i)] = int32_t(key[size_t(i)] & 0xFFFFFFF);
  }
};
// TM_CONV_ORDER=0: a receiver's edges in the order of the neighbour list
inline bool conv_order() {
  static const bool v = env_on("TM_CONV_ORDER");
  return v;
}
// Where the backward writes dE/dH when each edge's sender term is formed in its receiver's task, next to the
// receiver's row of dE/dout. The receivers are taken in blocks, and a block adds the terms of its edges into rows of
// its own, one for each sender it names. The rows of a sender are then summed in the order of the blocks. The blocks
// follow from the graph alone, so the sums do not depend on the threads.
struct ConvSendMap {
  int64_t N = -1, E = -1;
  uint64_t built = 0;           // Graph::built of the last call
  std::vector<int32_t> nodes;   // [N] the receivers in the order of the blocks
  std::vector<int64_t> blocks;  // block b: nodes[blocks[b]..blocks[b + 1])
  std::vector<int32_t> sender, species, system;  // the graph the map was built for
  std::vector<int64_t> row_ptr;
  bool spatial = false;
  std::vector<int32_t> slot;    // [E] the edge's row among those of its block
  std::vector<int64_t> first;   // [blocks + 1] rows before each block
  std::vector<int64_t> ptr, rows;  // rows of sender s in block order: rows[ptr[s]..ptr[s + 1])
  // The blocks run in waves, whose rows are summed before the next ones take their place: blocks waves[w]..waves[w + 1)
  // and, in the same order as there, the senders with rows among them, who[who_ptr[w]..who_ptr[w + 1]).
  std::vector<int64_t> waves, who_ptr;
  std::vector<int32_t> name, who;  // (name: the sender of each row)
  int64_t wave_rows = 0;           // the most rows of a wave
  int64_t per_wave = -1;           // rows asked for
  std::vector<int64_t> next;       // [N] the sender's next row, during the pass
  std::vector<real, AlignedAlloc<real, true>> buf;  // the rows of a wave: the threads that write them touch the pages first
};
// Partial fusion. TM_CONV_FUSE_PART=0: one edge without a unique reverse edge sends the whole graph to the
// separate sender pass, as before (A/B). On a symmetric list both give the same fused pass, bit for bit.
inline bool conv_fuse_part() {
  static const bool v = env_on_prefix("TM_CONV_FUSE_PART");
  return v;
}

inline bool conv_fuse() {
  static const bool v = [] { const char* s = std::getenv("TM_CONV_FUSE"); return !(s && std::string(s) == "0"); }();
  return v;
}
// The sender term by blocks of receivers (ConvSendMap) instead of through the reverse edges: 0 off, 1 on, -1 (unset)
// where it should take less time.
inline int conv_send_rows() {
  static const int v = [] {
    const int x = int(env_int("TM_CONV_SEND_ROWS", -1));
    return conv_fuse() && conv_fuse_part() && conv_onepass() ? (x < -1 || x > 1 ? 1 : x) : 0;
  }();
  return v;
}
inline bool conv_revt() {
  static const bool v = env_on_prefix("TM_CONV_REVT");
  return v;
}
// A convolution whose input features depend on the element alone, as the first one of MACE, through the values that the
// last layer of the radial network multiplies (conv_basis.cpp).
struct ConvBasis {
  struct Path {  // l = 0 (x) l -> l: component m of the output block `out` has cg Y[sh_off + m] times the weight
    int out, sh_off;
    int64_t w_off;
    double cg;
  };
  virtual ~ConvBasis() = default;
  virtual bool prepare(Engine& eng, const Graph& g) = 0;  // false: no table for it within the budget and the tolerance
  virtual void forward(Engine& eng, const Graph& g) = 0;
  virtual void backward(Engine& eng, const Graph& g, bool set_y) = 0;  // set_y: dE/dY is not zeroed yet
  virtual bool fold(const Engine& eng, const LinearPaths& linear, int to) = 0;  // the linear op, whose output is value `to`
  virtual void unfold() = 0;
  virtual size_t table_bytes() const = 0;
};
struct ConvBasisSpec {
  int h, y, r, out;  // the values read and written
  Irreps ir_out;
  int64_t C, wcol0, wncol;
  std::vector<ConvBasis::Path> paths;
};
// Null where the radial function or the features do not allow it. Registered by conv_basis.cpp when the CPU module is
// loaded; the GPU hosts, which compile this header too, have none.
using ConvBasisMake = std::unique_ptr<ConvBasis> (*)(Engine&, const ConvBasisSpec&);
inline ConvBasisMake& conv_basis_make() {
  static ConvBasisMake make = nullptr;
  return make;
}

struct ConvOp : Op {
  Irreps ir_in, ir_out;
  std::vector<Instr> ins;
  int64_t C = 0;
  int64_t wcol0 = 0, wncol = 0;
  int max_d1 = 1;
  int64_t n_pairs_total = 0;
  std::vector<int64_t> t_off;  // offset of each instruction's pairs in the per-edge T buffer

  // Fused sender pass (TM_CONV_FUSE=0 disables): when every edge e = s->n has a reverse edge
  // rev[e] = n->s with exactly the negated vector (so the same r) and the radial weights do not depend on the
  // direction (radial function, not pair-ordered), the receiver pass of node n also forms dE/dH[n] from the
  // reverse edges of its incoming edges: same weights, so the separate sender pass and its spline evaluations go.
  // An edge without a reverse edge does not stop this: see ConvRevPart (TM_CONV_FUSE_PART=0: every edge needs its
  // reverse, as above).
  std::vector<int64_t> rev;
  int64_t bad_e = -1, bad_E = 0;  // an edge without a unique reverse edge in the last failed scan
  std::shared_ptr<ConvRevMap> rmap_;  // the engine's shared map (TM_CONV_REVT); null for host-only copies
  bool rmap_first_ = false;           // the engine's first conv op: its forward starts a compute call
  // Reverse edge's T by parity: per instruction +1 (even l of the harmonic) or -1 (odd l), 0 when its
  // harmonic components are not one whole l block of the engine's Y layout (offset l * l, 2l + 1 components)
  std::vector<int8_t> sh_par;
  bool sh_par_ok = false;  // every instruction has a parity

  void plan_parity() {
    sh_par.clear();
    sh_par_ok = !ins.empty();
    for (const auto& I : ins) {
      int l = 0;
      while ((l + 1) * (l + 1) <= I.sh_off) ++l;
      bool ok = l * l == I.sh_off;
      for (int32_t m : I.tm2) ok = ok && m >= 0 && m < 2 * l + 1;
      sh_par.push_back(int8_t(ok ? (l % 2 ? -1 : 1) : 0));
      sh_par_ok = sh_par_ok && ok;
    }
  }

  // true when rev (rebuilt if needed) pairs every edge with its reverse and the weights are symmetric
  bool reverse_map(const Graph& g, const WeightSource& R) {
    // The weights must not depend on the direction: decided from the radial's structure (no element-pair
    // inputs), not by sampling edges; skin edges (r >= r_max) give zero weights both ways even for
    // pair-dependent radials, so a sampled check could pass wrongly.
    if (!R.R || !R.R->direction_symmetric()) return false;
    return rev_scan(g, rev, bad_e, bad_E);
  }
  // the same from the engine's shared map, verified at most once per compute call
  bool shared_reverse_map(const Graph& g, const WeightSource& R) {
    if (!R.R || !R.R->direction_symmetric()) return false;
    ConvRevMap& M = *rmap_;
    if (M.call == 0 || M.checked != M.call) {
      M.ok = rev_scan(g, M.rev, M.bad_e, M.bad_E);
      M.checked = M.call;
    }
    return M.ok;
  }
  // true when rev (rebuilt if needed) pairs every edge e with the one edge rev[e] that has the exactly negated vector
  static bool rev_scan(const Graph& g, std::vector<int64_t>& rev, int64_t& bad_e, int64_t& bad_E) {
    const int64_t E = g.E;
    if (E == 0 || int64_t(g.vec.size()) != 3 * E) return false;
    auto valid = [&](int64_t e, int64_t q) {
      return q >= 0 && q < E && g.sender[q] == g.receiver[e] && g.receiver[q] == g.sender[e] &&
             g.vec[3 * q] == -g.vec[3 * e] && g.vec[3 * q + 1] == -g.vec[3 * e + 1] &&
             g.vec[3 * q + 2] == -g.vec[3 * e + 2];
    };
    auto nhits = [&](int64_t e) {
      int64_t nh = 0;
      for (int64_t q = g.row_ptr[g.sender[e]]; q < g.row_ptr[g.sender[e] + 1]; ++q) nh += valid(e, q) ? 1 : 0;
      return nh;
    };
    // negative cache: the edge that had no unique reverse last time still has none (one O(degree) scan), so the
    // list is still asymmetric and the full O(E * degree) rebuild is skipped (every call on LAMMPS ghost domains)
    if (bad_e >= 0 && bad_e < E && bad_E == E && nhits(bad_e) != 1) return false;
    bad_e = -1;
    int bad = 0;
    if (int64_t(rev.size()) == E) {
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) reduction(| : bad)
#endif
      for (int64_t e = 0; e < E; ++e) bad |= valid(e, rev[size_t(e)]) ? 0 : 1;
      if (!bad) return true;  // a map of size E is only kept after a scan that paired every edge
    }
    rev.assign(size_t(E), -1);
    bad = 0;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 1024) reduction(| : bad)
#endif
    for (int64_t e = 0; e < E; ++e) {
      const int64_t s = g.sender[e];
      int64_t hit = -1, nhit = 0;
      for (int64_t q = g.row_ptr[s]; q < g.row_ptr[s + 1]; ++q)
        if (valid(e, q)) { hit = q; ++nhit; }
      if (nhit != 1) bad |= 1;
      rev[size_t(e)] = hit;
    }
    if (bad) {
      rev.clear();
      for (int64_t e = 0; e < E; ++e)
        if (nhits(e) != 1) { bad_e = e; bad_E = E; break; }
      return false;
    }
    return true;
  }

  // Partial fusion: the partial map of this graph, or null when the op cannot fuse (weights that depend on
  // the direction, or no pair at all). `shared`: the engine's map, verified at most once per compute call.
  ConvSendMap smap_;
  size_t workspace_bytes() const override { return smap_.buf.capacity() * sizeof(real); }
  void release_workspace() override { decltype(smap_.buf)().swap(smap_.buf); }
  // Sizes of the blocks for n receivers: each takes a 96th of those that are left, at most TM_CONV_BLOCK, so that up to
  // about as many threads finish together. Larger blocks have fewer rows to sum, but the sums of dE/dH follow the blocks,
  // and a structure is to have the same bits with any number of threads: its own size alone decides.
  static std::vector<int64_t> block_sizes(int64_t n) {
    static const int64_t most = std::max<int64_t>(env_int("TM_CONV_BLOCK", 32), 1);
    static const int64_t shares = std::max<int64_t>(env_int("TM_CONV_SHARES", 96), 1);
    std::vector<int64_t> sizes;
    for (; n > 0; n -= sizes.back()) sizes.push_back(std::min(most, (n + shares - 1) / shares));
    return sizes;
  }
  // Blocks that follow from the order of the atoms alone: a structure has the same sums with any neighbour list, and
  // in a batch as by itself. The atoms of a structure are taken species by species, each at the same pace, because a
  // file tends to list atoms near each other at the same place within their species.
  static void order_blocks(const Graph& g, ConvSendMap& M) {
    const int64_t N = g.N;
    const auto part = [&](int64_t n) { return g.system.empty() ? 0 : g.system[size_t(n)]; };
    std::map<std::pair<int32_t, int32_t>, int64_t> count;  // atoms of each system and species
    for (int64_t n = 0; n < N; ++n) ++count[{part(n), g.species[size_t(n)]}];
    std::vector<std::tuple<int32_t, double, int32_t>> order;  // system, place within the species, node
    order.reserve(size_t(N));
    std::map<std::pair<int32_t, int32_t>, int64_t> at;
    for (int64_t n = 0; n < N; ++n) {
      const std::pair<int32_t, int32_t> k{part(n), g.species[size_t(n)]};
      order.emplace_back(k.first, (double(at[k]++) + 0.5) / double(count[k]), int32_t(n));
    }
    std::sort(order.begin(), order.end());
    M.nodes.clear();
    M.blocks.assign(1, 0);
    for (int64_t i = 0; i < N;) {
      int64_t end = i;
      while (end < N && std::get<0>(order[size_t(end)]) == std::get<0>(order[size_t(i)])) ++end;
      for (int64_t size : block_sizes(end - i)) M.blocks.push_back(M.blocks.back() + size);
      for (; i < end; ++i) M.nodes.push_back(std::get<2>(order[size_t(i)]));
    }
  }
  // Blocks of receivers that are near each other, so that they share senders: a block grows by the receiver with the
  // most edges from those it has, and the next block starts where the last one would have gone on. All this follows from
  // the edges alone, so only large graphs (Graph::spatial) use it: their order depends on the positions anyway.
  static void near_blocks(const Graph& g, ConvSendMap& M) {
    const int64_t N = g.N;
    M.nodes.clear();
    M.nodes.reserve(size_t(N));
    M.blocks.assign(1, 0);
    std::vector<int32_t> links(size_t(N), 0);  // edges from the block's receivers; -1: in a block
    std::vector<int32_t> near;
    int64_t low = 0;
    const auto pick = [&] {
      int64_t best = -1;
      for (size_t i = 0; i < near.size();) {
        const int32_t n = near[i];
        if (links[size_t(n)] < 0) {
          near[i] = near.back();
          near.pop_back();
          continue;
        }
        const int more = best < 0 ? 1 : links[size_t(n)] - links[size_t(best)];
        if (more > 0 || (more == 0 && n < best)) best = n;
        ++i;
      }
      if (best >= 0) return best;
      while (links[size_t(low)] < 0) ++low;
      return low;
    };
    for (int64_t size : block_sizes(N)) {
      int64_t n = pick();
      for (int32_t k : near) links[size_t(k)] = 0;
      near.clear();
      for (int64_t k = 0; k < size; ++k) {
        if (k > 0) n = pick();
        M.nodes.push_back(int32_t(n));
        links[size_t(n)] = -1;
        for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
          const int32_t s = g.sender[e];
          if (links[size_t(s)] < 0) continue;
          if (links[size_t(s)]++ == 0) near.push_back(s);
        }
      }
      M.blocks.push_back(int64_t(M.nodes.size()));
    }
  }
  // Rows of dE/dH in memory at a time (TM_CONV_WAVE per thread, 0: those of the whole graph). Enough for an even load
  // of the threads, about 14 blocks of 32 receivers each in a solid. All rows would take as much as the rest of a large
  // call, 40 to 60 KB per atom for MACE-MPA-0 in fp32. One thread has no load to even out, and keeps the rows in its L2
  // cache. The sums do not depend on it.
  static int64_t rows_per_wave() {
    const int64_t threads = tm_max_threads(), v = env_int("TM_CONV_WAVE", threads == 1 ? 1024 : 8192);
    return v <= 0 ? INT64_MAX / 4 : v * threads;
  }
  // Cuts the blocks into waves of at most that many rows (or one block). The sums of sum_rows do not depend on the cuts.
  static void set_waves(ConvSendMap& M, int64_t per_wave) {
    if (M.per_wave == per_wave) return;
    M.per_wave = per_wave;
    M.waves.assign(1, 0);
    M.who_ptr.assign(1, 0);
    M.who.clear();
    std::vector<int32_t> at(size_t(M.N));  // where the blocks have each node
    for (size_t i = 0; i < M.nodes.size(); ++i) at[size_t(M.nodes[i])] = int32_t(i);
    M.wave_rows = 0;
    const int64_t nb = int64_t(M.first.size()) - 1;
    std::vector<int64_t> seen(size_t(M.N), -1);  // the last wave with rows of the sender
    for (int64_t b0 = 0; b0 < nb; b0 = M.waves.back()) {
      const int64_t r0 = M.first[size_t(b0)];
      int64_t b1 = b0 + 1;
      while (b1 < nb && M.first[size_t(b1 + 1)] - r0 <= per_wave) ++b1;
      for (int64_t r = r0; r < M.first[size_t(b1)]; ++r)
        if (int64_t& w = seen[size_t(M.name[size_t(r)])]; w != b0) w = b0, M.who.push_back(M.name[size_t(r)]);
      std::sort(M.who.begin() + M.who_ptr.back(), M.who.end(),  // near the rows that they sum
                [&](int32_t x, int32_t y) { return at[size_t(x)] < at[size_t(y)]; });
      M.waves.push_back(b1);
      M.who_ptr.push_back(int64_t(M.who.size()));
      M.wave_rows = std::max(M.wave_rows, M.first[size_t(b1)] - r0);
    }
  }
  // The map of this graph, kept while its edges are the same, and its species and systems where the blocks follow them.
  ConvSendMap& send_map(const Graph& g) {
    ConvSendMap& M = smap_;
    const int64_t N = g.N, E = g.E;
    if (M.built == g.built && g.built && M.N == N && M.E == E && M.spatial == g.spatial) return M;
    M.built = g.built;
    if (M.N == N && M.E == E && M.spatial == g.spatial && M.species == g.species &&
        (g.spatial || M.system == g.system) &&
        std::memcmp(M.sender.data(), g.sender.data(), size_t(E) * sizeof(int32_t)) == 0 &&
        std::memcmp(M.row_ptr.data(), g.row_ptr.data(), size_t(N + 1) * sizeof(int64_t)) == 0)
      return M;
    M.N = N, M.E = E;
    M.spatial = g.spatial;
    M.species = g.species;
    M.system = g.system;
    M.sender = g.sender;
    M.row_ptr = g.row_ptr;
    M.slot.resize(size_t(E));
    if (g.spatial) near_blocks(g, M);
    else order_blocks(g, M);
    const int64_t nb = int64_t(M.blocks.size()) - 1;
    for (int64_t b = 0; b < nb; ++b)  // in the order of the nodes: element by element, for the node operations
      std::sort(M.nodes.begin() + M.blocks[size_t(b)], M.nodes.begin() + M.blocks[size_t(b + 1)]);
    M.first.assign(size_t(nb + 1), 0);
    std::vector<std::vector<int32_t>> names(static_cast<size_t>(nb));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel
#endif
    {
      std::vector<int32_t> at(size_t(N), -1);
#ifdef TURBOMACE_OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
      for (int64_t b = 0; b < nb; ++b) {
        auto& name = names[size_t(b)];
        for (int64_t i = M.blocks[size_t(b)]; i < M.blocks[size_t(b + 1)]; ++i) {
          const int64_t n = M.nodes[size_t(i)];
          for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
            int32_t& k = at[size_t(g.sender[e])];
            if (k < 0) {
              k = int32_t(name.size());
              name.push_back(g.sender[e]);
            }
            M.slot[size_t(e)] = k;
          }
        }
        for (int32_t s : name) at[size_t(s)] = -1;
      }
    }
    M.ptr.assign(size_t(N + 1), 0);
    for (int64_t b = 0; b < nb; ++b) {
      M.first[size_t(b + 1)] = M.first[size_t(b)] + int64_t(names[size_t(b)].size());
      for (int32_t s : names[size_t(b)]) ++M.ptr[size_t(s) + 1];
    }
    for (int64_t s = 0; s < N; ++s) M.ptr[size_t(s + 1)] += M.ptr[size_t(s)];
    M.rows.resize(size_t(M.ptr[size_t(N)]));
    std::vector<int64_t> cur(M.ptr.begin(), M.ptr.end() - 1);
    for (int64_t b = 0; b < nb; ++b)
      for (size_t k = 0; k < names[size_t(b)].size(); ++k)
        M.rows[size_t(cur[size_t(names[size_t(b)][k])]++)] = M.first[size_t(b)] + int64_t(k);
    M.name.clear();
    M.name.reserve(M.rows.size());
    for (const auto& name : names) M.name.insert(M.name.end(), name.begin(), name.end());
    M.per_wave = -1;
    if (env_flag("TM_DEBUG"))
      std::fprintf(stderr, "conv backward: %lld blocks of receivers, %.1f sender rows and %.1f edges per atom\n",
                   (long long)nb, double(M.rows.size()) / double(N), double(E) / double(N));
    return M;
  }
  ConvRevPart part_;  // this op's own map (TM_CONV_REVT=0)
  const ConvRevPart* partial_map(const Graph& g, const WeightSource& R, bool shared) {
    if (!R.R || !R.R->direction_symmetric()) return nullptr;
    if (!shared) return rev_scan_part(g, part_) ? &part_ : nullptr;
    ConvRevMap& M = *rmap_;
    if (M.call == 0 || M.part_checked != M.call) {
      M.part_ok = rev_scan_part(g, M.part);
      M.part_checked = M.call;
    }
    return M.part_ok ? &M.part : nullptr;
  }
  // Brings P up to date with g; true when it has at least one pair. A kept map is the map a new scan would give:
  // every pair is checked again (O(1) per edge, as rev_scan does), and every unpaired edge is checked to be still
  // unpaired and still listed under its sender (O(in-degree of its sender): nothing for a ghost sender, which
  // receives no edges). Any failed check rebuilds the map in O(E * degree).
  static bool rev_scan_part(const Graph& g, ConvRevPart& P) {
    const int64_t E = g.E, N = g.N;
    if (E == 0 || int64_t(g.vec.size()) != 3 * E) {
      P.E = -1;
      return false;
    }
    auto valid = [&](int64_t e, int64_t q) {
      return q >= 0 && q < E && g.sender[q] == g.receiver[e] && g.receiver[q] == g.sender[e] &&
             g.vec[3 * q] == -g.vec[3 * e] && g.vec[3 * q + 1] == -g.vec[3 * e + 1] &&
             g.vec[3 * q + 2] == -g.vec[3 * e + 2];
    };
    // the only edge with e's ends swapped and its vector negated, or -1 (none, or several)
    auto only_hit = [&](int64_t e) {
      const int64_t s = g.sender[e];
      int64_t hit = -1, nhit = 0;
      for (int64_t q = g.row_ptr[s]; q < g.row_ptr[s + 1]; ++q)
        if (valid(e, q)) { hit = q; ++nhit; }
      return nhit == 1 ? hit : int64_t(-1);
    };
    if (P.E == E && int64_t(P.rev.size()) == E) {
      int bad = 0;
      const int64_t* const rv = P.rev.data();
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) reduction(| : bad) if (tm_worth(5. * E))
#endif
      for (int64_t e = 0; e < E; ++e)
        if (rv[e] >= 0) bad |= valid(e, rv[e]) ? 0 : 1;
      const int64_t nn = int64_t(P.nodes.size());
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 64) reduction(| : bad) if (tm_worth(100. * double(P.edges.size())))
#endif
      for (int64_t k = 0; k < nn; ++k) {
        const int64_t s = P.nodes[size_t(k)];
        if (s < 0 || s >= N) { bad |= 1; continue; }
        for (int64_t i = P.ptr[size_t(k)]; i < P.ptr[size_t(k) + 1]; ++i) {
          const int64_t e = P.edges[size_t(i)];
          if (g.sender[e] != s) { bad |= 1; break; }
          const int64_t h = only_hit(e);
          if (h >= 0 && only_hit(h) == e) { bad |= 1; break; }
        }
      }
      if (!bad) return P.n_paired > 0;
    }
    P.E = E;
    P.rev.resize(size_t(E));
    int64_t* const rev = P.rev.data();
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (int64_t e = 0; e < E; ++e) rev[e] = only_hit(e);
    // Keep the mutual pairs. An edge q = rev[e] without rev[q] == e has several reverses, e among them, so no other
    // edge names e and the entry that is cleared here is not read by another thread.
    int64_t np = 0;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : np)
#endif
    for (int64_t e = 0; e < E; ++e) {
      const int64_t q = rev[e];
      if (q >= 0 && rev[q] == e) ++np;
      else if (q >= 0) rev[e] = -1;
    }
    P.n_paired = np;
    P.nodes.clear();
    P.edges.clear();
    P.ptr.assign(1, 0);
    if (np < E)  // the unpaired edges by sender, in the order of the transpose CSR
      for (int64_t s = 0; s < N; ++s) {
        for (int64_t i = g.send_ptr[s]; i < g.send_ptr[s + 1]; ++i)
          if (P.rev[size_t(g.send_edges[i])] < 0) P.edges.push_back(g.send_edges[i]);
        if (int64_t(P.edges.size()) > P.ptr.back()) {
          P.nodes.push_back(s);
          P.ptr.push_back(int64_t(P.edges.size()));
        }
      }
    return np > 0;
  }

  ConvOp(const Params& p) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    const auto& in4 = p.ints("instructions");  // in_block, out_block, sh_off, w_off
    int64_t lo = INT64_MAX, hi = 0;
    for (size_t k = 0; k < in4.size() / 4; ++k) {
      Instr I;
      I.in_block = int(in4[4 * k]);
      I.out_block = int(in4[4 * k + 1]);
      I.sh_off = int(in4[4 * k + 2]);
      I.w_off = in4[4 * k + 3];
      const auto& idx = p.ints("cg_idx" + std::to_string(k));
      const auto& val = p.reals("cg_val" + std::to_string(k));
      const int d1 = 2 * ir_in.b[I.in_block].l + 1;
      I.d1 = d1;
      I.d2 = 2 * ir_out.b[I.out_block].l + 1;
      std::vector<size_t> order(val.size());
      for (size_t q = 0; q < order.size(); ++q) order[q] = q;
      std::stable_sort(order.begin(), order.end(),
                       [&](size_t a, size_t b) { return idx[3 * a + 1] < idx[3 * b + 1]; });
      I.m1_ptr.assign(d1 + 1, 0);
      for (size_t q : order) {
        I.M.push_back(int32_t(idx[3 * q]));
        I.m1.push_back(int32_t(idx[3 * q + 1]));
        I.m2.push_back(int32_t(idx[3 * q + 2]));
        I.cg.push_back(real(val[q]));
        I.m1_ptr[idx[3 * q + 1] + 1]++;
      }
      for (int m = 0; m < d1; ++m) I.m1_ptr[m + 1] += I.m1_ptr[m];
      // pairs: triples grouped by (M, m1)
      std::vector<size_t> byp(I.cg.size());
      for (size_t q = 0; q < byp.size(); ++q) byp[q] = q;
      std::stable_sort(byp.begin(), byp.end(), [&](size_t a, size_t b) {
        return I.M[a] != I.M[b] ? I.M[a] < I.M[b] : I.m1[a] < I.m1[b];
      });
      for (size_t i = 0; i < byp.size(); ++i) {
        const size_t q = byp[i];
        if (i == 0 || I.M[q] != I.pM.back() || I.m1[q] != I.pm1.back()) {
          if (i == 0 || I.M[q] != I.pM.back()) {
            I.grp_M.push_back(I.M[q]);
            I.grp_p.push_back(int32_t(I.pM.size()));
          }
          I.pM.push_back(I.M[q]);
          I.pm1.push_back(I.m1[q]);
          I.pair_k.push_back(int32_t(I.tm2.size()));
        }
        I.tm2.push_back(I.m2[q]);
        I.tcg.push_back(I.cg[q]);
      }
      I.pair_k.push_back(int32_t(I.tm2.size()));
      // Every pair has at least one entry. With exactly one per pair and
      // unit coefficients in component order, T is the harmonic row itself.
      I.direct_y = !I.pM.empty() && I.pM.size() == I.tcg.size();
      for (size_t pi = 0; I.direct_y && pi < I.pM.size(); ++pi)
        I.direct_y = I.tm2[pi] == int(pi) && I.tcg[pi] == real(1);
      I.grp_p.push_back(int32_t(I.pM.size()));
      I.mm_ptr.assign(d1 + 1, 0);
      for (size_t pi = 0; pi < I.pM.size(); ++pi) I.mm_ptr[I.pm1[pi] + 1]++;
      for (int m = 0; m < d1; ++m) I.mm_ptr[m + 1] += I.mm_ptr[m];
      I.mm_pairs.resize(I.pM.size());
      {
        std::vector<int32_t> cur(I.mm_ptr.begin(), I.mm_ptr.end() - 1);
        for (size_t pi = 0; pi < I.pM.size(); ++pi) I.mm_pairs[cur[I.pm1[pi]]++] = int32_t(pi);
      }
      max_d1 = std::max(max_d1, d1);
      t_off.push_back(n_pairs_total);
      n_pairs_total += int64_t(I.pM.size());
      // One channel count for the whole op: every kernel, row offset and weight column uses C for the
      // input block, the output block and the weights of every instruction. Before, C was the multiplicity of
      // the last instruction's input block and nothing compared the others with it.
      const int64_t mul_in = ir_in.b[I.in_block].mul, mul_out = ir_out.b[I.out_block].mul;
      if (k == 0) C = mul_in;
      if (mul_in != C || mul_out != C)
        throw std::runtime_error(
            "conv: mixed multiplicities are not supported: instruction " + std::to_string(k) + " has " +
            std::to_string(mul_in) + " input and " + std::to_string(mul_out) + " output channels (blocks " +
            std::to_string(I.in_block) + " and " + std::to_string(I.out_block) + "), but the convolution needs the " +
            std::to_string(C) + " channels of its first instruction in every block it reads or writes");
      lo = std::min(lo, I.w_off);
      hi = std::max(hi, I.w_off + C);
      ins.push_back(std::move(I));
    }
    wcol0 = lo;
    wncol = hi - lo;
    std::vector<char> hit(size_t(std::max<int64_t>(wncol, 0)), 0);
    w_cover = true;
    for (const auto& I : ins)
      for (int64_t u = 0; u < C; ++u) {
        const int64_t c = I.w_off + u - lo;
        w_cover = w_cover && !hit[size_t(c)];
        hit[size_t(c)] = 1;
      }
    for (char h : hit) w_cover = w_cover && h;
    plan_recv();
    plan_onepass();
    plan_fwd();
    plan_tile();
    plan_parity();
    plan_pairs();
  }

  // Blocks of the instruction-level receiver kernel (recv_block; CPU schedule, built once per op).
  struct RecvBlock {
    RecvFn fn;
    RowFn row_fn[2];            // the same block on the spline rows (row_block): cubic, B-spline
    int32_t hub_off, pair_off;  // into rb_hub; into rb_part and rb_pid
    bool by_m1;                 // hubs are input components (partners: output components), else the reverse
  };
  std::vector<RecvBlock> rblk;
  std::vector<int32_t> rb_ptr;  // blocks of instruction k: [rb_ptr[k], rb_ptr[k + 1])
  // hub rows; partner row and pair id of each (hub, partner). Rows are element offsets (component * C).
  std::vector<int32_t> rb_hub, rb_part, rb_pid;
  bool recv_ok = false;     // every block has a kernel
  bool recv_store = false;  // the first block of each instruction stores dE/dweights: no zero fill per edge

  void plan_recv() {
    // dE/dweights needs no zero fill when the instructions write every column exactly once
    recv_store = w_cover;
    for (const auto& I : ins) recv_store = recv_store && !I.pM.empty();
    recv_ok = true;
    rblk.clear();
    rb_hub.clear();
    rb_part.clear();
    rb_pid.clear();
    rb_ptr.assign(1, 0);
    struct Hub {
      int32_t row;
      std::vector<int32_t> part, pid;
    };
    for (const auto& I : ins) {
      // hubs: the side with fewer components (a tie keeps the output components, the order of recv_group)
      int n_m1 = 0;
      for (int m = 0; m < I.d1; ++m) n_m1 += I.mm_ptr[m + 1] > I.mm_ptr[m] ? 1 : 0;
      const int n_M = int(I.grp_M.size());
      const bool by_m1 = n_m1 < n_M;
      recv_ok = recv_ok && int64_t(std::max(I.d1, I.d2)) * C <= INT32_MAX;
      // a hub with more than kRecvMaxPartners partners is split into equal pieces
      std::vector<Hub> hubs;
      auto add_hub = [&](int32_t row, const std::vector<int32_t>& part, const std::vector<int32_t>& pid) {
        const int n = int(part.size()), pieces = (n + kRecvMaxPartners - 1) / kRecvMaxPartners;
        for (int q = 0; q < pieces; ++q) {
          const int a = n * q / pieces, b = n * (q + 1) / pieces;
          Hub piece;
          piece.row = row;
          piece.part.assign(part.begin() + a, part.begin() + b);
          piece.pid.assign(pid.begin() + a, pid.begin() + b);
          hubs.push_back(std::move(piece));
        }
      };
      if (by_m1) {
        for (int m = 0; m < I.d1; ++m) {
          std::vector<int32_t> part, pid;
          for (int q = I.mm_ptr[m]; q < I.mm_ptr[m + 1]; ++q) {
            pid.push_back(I.mm_pairs[q]);
            part.push_back(I.pM[I.mm_pairs[q]]);
          }
          if (!pid.empty()) add_hub(m, part, pid);
        }
      } else {
        for (int gi = 0; gi < n_M; ++gi) {
          std::vector<int32_t> part, pid;
          for (int p = I.grp_p[gi]; p < I.grp_p[gi + 1]; ++p) {
            pid.push_back(p);
            part.push_back(I.pm1[p]);
          }
          add_hub(I.grp_M[gi], part, pid);
        }
      }
      // blocks: runs of hubs with the same number of partners, split evenly into blocks of at most
      // kRecvMaxPairs pairs (blocks of up to 16 pairs in the v4 module were no faster)
      bool first = true;
      for (size_t a = 0; a < hubs.size();) {
        const int np = int(hubs[a].part.size());
        size_t b = a;
        while (b < hubs.size() && int(hubs[b].part.size()) == np) ++b;
        const int run = int(b - a), per = std::max(1, kRecvMaxPairs / np), nb = (run + per - 1) / per;
        for (int q = 0; q < nb; ++q) {
          const size_t h0 = a + size_t(run * q / nb), h1 = a + size_t(run * (q + 1) / nb);
          const int nh = int(h1 - h0);
          RecvBlock B;
#ifdef TM_CONV_TILE_ZMM_BUILD
          if (conv_bwd_zmm(C)) {
            B.fn = recv_store && first ? recv_block_fn<true, TileZ>(nh, np) : recv_block_fn<false, TileZ>(nh, np);
            B.row_fn[0] = row_block_fn<false, TileZ>(nh, np);
            B.row_fn[1] = row_block_fn<false, TileZ, ReadyRow<TileZ>>(nh, np);
          } else
#endif
          {
            B.fn = recv_store && first ? recv_block_fn<true, TileY>(nh, np) : recv_block_fn<false, TileY>(nh, np);
            B.row_fn[0] = row_block_fn<false, TileY>(nh, np);
            B.row_fn[1] = row_block_fn<false, TileY, ReadyRow<TileY>>(nh, np);
          }
          first = false;
          B.hub_off = int32_t(rb_hub.size());
          B.pair_off = int32_t(rb_part.size());
          B.by_m1 = by_m1;
          for (size_t h = h0; h < h1; ++h) {
            rb_hub.push_back(int32_t(hubs[h].row * C));
            for (int32_t row : hubs[h].part) rb_part.push_back(int32_t(row * C));
            rb_pid.insert(rb_pid.end(), hubs[h].pid.begin(), hubs[h].pid.end());
          }
          recv_ok = recv_ok && B.fn != nullptr;
          rblk.push_back(B);
        }
        a = b;
      }
      rb_ptr.push_back(int32_t(rblk.size()));
    }
  }

  // Blocks of the one-pass kernel (op_block): as plan_recv with the hubs always the input components m1
  struct OpBlock {
    OpFn fn;
    RowFn row_fn[2];  // the same block on the spline rows (row_block): cubic, B-spline
    int32_t hub_off, pair_off;
  };
  std::vector<OpBlock> oblk;
  std::vector<int32_t> ob_ptr, ob_hub, ob_part, ob_pid;
  bool op_ok = false;
  void plan_onepass() {
    op_ok = true;
    oblk.clear();
    ob_hub.clear();
    ob_part.clear();
    ob_pid.clear();
    ob_ptr.assign(1, 0);
    struct Hub {
      int32_t row;
      std::vector<int32_t> part, pid;
    };
    for (const auto& I : ins) {
      op_ok = op_ok && int64_t(std::max(I.d1, I.d2)) * C <= INT32_MAX;
      std::vector<Hub> hubs;
      for (int m = 0; m < I.d1; ++m) {
        std::vector<int32_t> part, pid;
        for (int q = I.mm_ptr[m]; q < I.mm_ptr[m + 1]; ++q) {
          pid.push_back(I.mm_pairs[q]);
          part.push_back(I.pM[I.mm_pairs[q]]);
        }
        const int n = int(part.size());
        if (n == 0) continue;
        const int pieces = (n + kRecvMaxPartners - 1) / kRecvMaxPartners;
        for (int q = 0; q < pieces; ++q) {
          const int a = n * q / pieces, b = n * (q + 1) / pieces;
          Hub piece;
          piece.row = m;
          piece.part.assign(part.begin() + a, part.begin() + b);
          piece.pid.assign(pid.begin() + a, pid.begin() + b);
          hubs.push_back(std::move(piece));
        }
      }
      bool first = true;
      for (size_t a = 0; a < hubs.size();) {
        const int np = int(hubs[a].part.size());
        size_t b = a;
        while (b < hubs.size() && int(hubs[b].part.size()) == np) ++b;
        const int run = int(b - a), per = std::max(1, kRecvMaxPairs / np), nb = (run + per - 1) / per;
        for (int q = 0; q < nb; ++q) {
          const size_t h0 = a + size_t(run * q / nb), h1 = a + size_t(run * (q + 1) / nb);
          OpBlock B;
          const int nh = int(h1 - h0);
#ifdef TM_CONV_TILE_ZMM_BUILD
          if (conv_bwd_zmm(C)) {
            B.fn = recv_store && first ? op_block_fn<true, TileZ>(nh, np) : op_block_fn<false, TileZ>(nh, np);
            B.row_fn[0] = row_block_fn<true, TileZ>(nh, np);
            B.row_fn[1] = row_block_fn<true, TileZ, ReadyRow<TileZ>>(nh, np);
          } else
#endif
          {
            B.fn = recv_store && first ? op_block_fn<true, TileY>(nh, np) : op_block_fn<false, TileY>(nh, np);
            B.row_fn[0] = row_block_fn<true, TileY>(nh, np);
            B.row_fn[1] = row_block_fn<true, TileY, ReadyRow<TileY>>(nh, np);
          }
          first = false;
          B.hub_off = int32_t(ob_hub.size());
          B.pair_off = int32_t(ob_part.size());
          for (size_t h = h0; h < h1; ++h) {
            ob_hub.push_back(int32_t(hubs[h].row * C));
            for (int32_t row : hubs[h].part) ob_part.push_back(int32_t(row * C));
            ob_pid.insert(ob_pid.end(), hubs[h].pid.begin(), hubs[h].pid.end());
          }
          op_ok = op_ok && B.fn != nullptr;
          oblk.push_back(B);
        }
        a = b;
      }
      ob_ptr.push_back(int32_t(oblk.size()));
    }
  }

  // Blocks of the instruction-level forward kernel (fwd_block; CPU schedule, built once per op).
  struct FwdBlock {
    FwdFn fn;
    int32_t hub_off, pair_off;  // into fb_hub; into fb_part and fb_pid
  };
  std::vector<FwdBlock> fblk;
  std::vector<int32_t> fb_ptr;  // blocks of instruction k: [fb_ptr[k], fb_ptr[k + 1])
  std::vector<int32_t> fb_hub, fb_part, fb_pid;  // as rb_hub, rb_part, rb_pid
  bool fwd_ok = false;  // every block has a kernel

  void plan_fwd() {
    fwd_ok = true;
    fblk.clear();
    fb_hub.clear();
    fb_part.clear();
    fb_pid.clear();
    fb_ptr.assign(1, 0);
    struct Hub {
      int32_t row;
      std::vector<int32_t> part, pid;
    };
    for (const auto& I : ins) {
      // input components as hubs only when every output component has one pair (any order is then the same sum)
      // and there are fewer of them; otherwise the output components, in the pair order of the previous loops
      int n_m1 = 0;
      for (int m = 0; m < I.d1; ++m) n_m1 += I.mm_ptr[m + 1] > I.mm_ptr[m] ? 1 : 0;
      const int n_M = int(I.grp_M.size());
      const bool by_m1 = n_m1 < n_M && int(I.pM.size()) == n_M;
      fwd_ok = fwd_ok && int64_t(std::max(I.d1, I.d2)) * C <= INT32_MAX;
      // a hub with more than kRecvMaxPartners partners is split into equal pieces, in pair order; this happens
      // only for hubs of 9 or more pairs, whose pieces (4 or more pairs) add one term at a time: the same sum
      std::vector<Hub> hubs;
      auto add_hub = [&](int32_t row, const std::vector<int32_t>& part, const std::vector<int32_t>& pid) {
        const int n = int(part.size()), pieces = (n + kRecvMaxPartners - 1) / kRecvMaxPartners;
        for (int q = 0; q < pieces; ++q) {
          const int a = n * q / pieces, b = n * (q + 1) / pieces;
          Hub piece;
          piece.row = row;
          piece.part.assign(part.begin() + a, part.begin() + b);
          piece.pid.assign(pid.begin() + a, pid.begin() + b);
          hubs.push_back(std::move(piece));
        }
      };
      if (by_m1) {
        for (int m = 0; m < I.d1; ++m) {
          std::vector<int32_t> part, pid;
          for (int q = I.mm_ptr[m]; q < I.mm_ptr[m + 1]; ++q) {
            pid.push_back(I.mm_pairs[q]);
            part.push_back(I.pM[I.mm_pairs[q]]);
          }
          if (!pid.empty()) add_hub(m, part, pid);
        }
      } else {
        for (int gi = 0; gi < n_M; ++gi) {
          std::vector<int32_t> part, pid;
          for (int p = I.grp_p[gi]; p < I.grp_p[gi + 1]; ++p) {
            pid.push_back(p);
            part.push_back(I.pm1[p]);
          }
          add_hub(I.grp_M[gi], part, pid);
        }
      }
      // blocks of hubs (indices into hubs) with np partners each, split evenly into blocks of at most
      // kRecvMaxPairs pairs (pieces of one hub stay in order: within a block the hubs run in order per chunk)
      auto emit = [&](const std::vector<size_t>& hs, int np, int mode) {
        const int run = int(hs.size()), per = std::max(1, kRecvMaxPairs / np), nb = (run + per - 1) / per;
        for (int q = 0; q < nb; ++q) {
          const int h0 = run * q / nb, h1 = run * (q + 1) / nb, nh = h1 - h0;
          FwdBlock B;
          B.fn = mode == kFwdByM1     ? fwd_block_fn<kFwdByM1>(nh, np)
                 : mode == kFwdShared ? fwd_block_fn<kFwdShared>(nh, np)
                                      : fwd_block_fn<kFwdByM>(nh, np);
          B.hub_off = int32_t(fb_hub.size());
          B.pair_off = int32_t(fb_part.size());
          for (int h = h0; h < h1; ++h) {
            const Hub& H = hubs[hs[size_t(h)]];
            fb_hub.push_back(int32_t(H.row * C));
            for (int32_t row : H.part) fb_part.push_back(int32_t(row * C));
            fb_pid.insert(fb_pid.end(), H.pid.begin(), H.pid.end());
          }
          fwd_ok = fwd_ok && B.fn != nullptr;
          fblk.push_back(B);
        }
      };
      // output-component hubs, none split: each has its own accumulator row, so their order is free. Sorted by
      // partner rows, hubs with the same input rows share their weighted inputs (kFwdShared)
      const bool share = !by_m1 && int(hubs.size()) == n_M;
      if (share)
        std::stable_sort(hubs.begin(), hubs.end(), [](const Hub& p, const Hub& q) {
          return p.part.size() != q.part.size() ? p.part.size() < q.part.size() : p.part < q.part;
        });
      // runs of hubs with the same number of partners
      for (size_t a = 0; a < hubs.size();) {
        const int np = int(hubs[a].part.size());
        size_t b = a;
        while (b < hubs.size() && int(hubs[b].part.size()) == np) ++b;
        std::vector<size_t> rest;
        for (size_t c = a; c < b;) {
          size_t d = c + 1;
          while (share && d < b && hubs[d].part == hubs[c].part) ++d;
          if (d - c >= 2) {
            std::vector<size_t> same;
            for (size_t h = c; h < d; ++h) same.push_back(h);
            emit(same, np, kFwdShared);
          } else
            rest.push_back(c);
          c = d;
        }
        if (!rest.empty()) emit(rest, np, by_m1 ? kFwdByM1 : kFwdByM);
        a = b;
      }
      fb_ptr.push_back(int32_t(fblk.size()));
    }
  }
  // The instructions in parts, which a group of nodes takes one after the other. A node reads about a hundred rows of the
  // radial table, nearly the same ones as the node of its element before it. Whole rows take 1 MB for MACE-MPA-0 in
  // fp64, which with the features is more than the L2 cache of some processors holds until the next node. A part reads
  // at most TM_CONV_PART bytes of a row and one block of the features. Short rows stay whole.
  std::vector<std::vector<int>> parts;
  std::vector<int> whole;  // all instructions
  void plan_parts() {
    if (!parts.empty()) return;
    static const int64_t most = env_int("TM_CONV_PART", 3072), all = env_int("TM_CONV_WHOLE", 6144);
    const int64_t width = C * int64_t(sizeof(real)), ni = int64_t(ins.size());
    for (int i = 0; i < ni; ++i) whole.push_back(i);
    parts.push_back(whole);
    if (most <= 0 || ni * width <= all) return;
    parts.clear();
    for (size_t b = 0; b < ir_in.b.size(); ++b) {
      std::vector<int> of;
      for (int i = 0; i < ni; ++i)
        if (size_t(ins[size_t(i)].in_block) == b) of.push_back(i);
      const size_t each = size_t(std::max<int64_t>(most / width, 1)), n = (of.size() + each - 1) / each;
      for (size_t k = 0; k < n; ++k)
        parts.emplace_back(of.begin() + long(of.size() * k / n), of.begin() + long(of.size() * (k + 1) / n));
    }
  }
  // Plan of the edge-tiled forward kernel (CPU schedule, built once per op). Per instruction its kernels
  // ([weight source][fused accumulation]), the offset of its D1 x D2 coefficients in the tile's T block and of its
  // run-time pattern in tl_rows; per pair of every instruction the T row it writes and its triples (tile pair_T).
  struct TileIns {
    TileFn fn[2][2];
    int64_t doff;
    size_t pair0;  // its first pair
    int32_t rows_off;
    bool exact;  // the kernel of the instruction's own pattern (else the run-time pattern kernel)
  };
  std::vector<TileIns> tl;
  std::vector<int8_t> tl_rows;
  std::vector<int64_t> tl_pt_dst;
  std::vector<int32_t> tl_pt_k, tl_ym;
  std::vector<real> tl_cg;
  int64_t tl_ndense = 0;
  std::vector<char> tl_writes;  // [output block] an instruction writes it
  const char* tile_plan_why = nullptr;  // why this op keeps the per-edge path (null: it can be tiled)

  void plan_tile() {
    tl.clear();
    tl_rows.clear();
    tl_pt_dst.clear();
    tl_pt_k.assign(1, 0);
    tl_ym.clear();
    tl_cg.clear();
    tl_ndense = 0;
    tl_fill = &bspline_fill<false, TileY>;
    tile_plan_why = nullptr;
#ifdef TM_CONV_TILE_ZMM_BUILD
    tl_zmm = conv_tile_zmm() && C % (kTileNV * TileZ::W) == 0;
    if (tl_zmm) tl_fill = &bspline_fill<false, TileZ>;
#endif
    std::vector<char>& out_used = tl_writes;
    out_used.assign(ir_out.b.size(), 0);
    for (const auto& I : ins) {
      if (I.d1 > 7 || I.d2 > 7) {
        tile_plan_why = "a block with l > 3";
        return;
      }
      // each instruction's sums run over the tile's edges before the next instruction's: bit-identical only when no
      // two instructions add into one output block
      if (out_used[size_t(I.out_block)]) {
        tile_plan_why = "two instructions write one output block";
        return;
      }
      out_used[size_t(I.out_block)] = 1;
      uint64_t mask = 0;
      for (size_t p = 0; p < I.pM.size(); ++p) mask |= uint64_t(1) << (I.pM[p] * I.d1 + I.pm1[p]);
      TileIns t;
      bool ex = false;
#ifdef TM_CONV_TILE_ZMM_BUILD
      if (tl_zmm && C % (2 * kTileNV * TileZ::W) == 0)
        tile_fns<TileZ, 2 * kTileNV>(I.d1, I.d2, mask, t.fn, &ex);
      else if (tl_zmm)
        tile_fns<TileZ, kTileNV>(I.d1, I.d2, mask, t.fn, &ex);
      else
#endif
        tile_fns<TileY, kTileNV>(I.d1, I.d2, mask, t.fn, &ex);
      if (!t.fn[0][0]) {
        tile_plan_why = "an instruction shape without a tiled kernel";
        return;
      }
      t.exact = ex;
      t.doff = tl_ndense;
      t.pair0 = tl_pt_dst.size();
      t.rows_off = int32_t(tl_rows.size());
      // run-time pattern: per output component its pair count, then its input components in pair order
      for (int M = 0; M < I.d2; ++M) {
        int8_t row[8] = {0};
        for (size_t p = 0; p < I.pM.size(); ++p)
          if (I.pM[p] == M) row[1 + row[0]++] = int8_t(I.pm1[p]);
        tl_rows.insert(tl_rows.end(), row, row + I.d1 + 1);
      }
      for (size_t p = 0; p < I.pM.size(); ++p) {
        tl_pt_dst.push_back(tl_ndense + I.pM[p] * I.d1 + I.pm1[p]);
        for (int k = I.pair_k[p]; k < I.pair_k[p + 1]; ++k) {
          tl_ym.push_back(I.sh_off + I.tm2[k]);
          tl_cg.push_back(I.tcg[k]);
        }
        tl_pt_k.push_back(int32_t(tl_ym.size()));
      }
      tl_ndense += I.d1 * I.d2;
      tl.push_back(t);
    }
    // whole chunks only (a scalar tail in the kernel is not bit-identical to the per-edge path with
    // every weight source; the 64-byte kernel falls back to the 32-byte one above)
    if (C % (kTileNV * TileY::W) != 0) tile_plan_why = "channels not a multiple of two vectors";
  }
  template <class VT, int NV>
  static void tile_fns(int d1, int d2, uint64_t mask, TileFn (&fn)[2][2], bool* ex) {
    fn[kTileRows][0] = tile_fn<kTileRows, true, VT, NV>(d1, d2, mask, ex);
    fn[kTileRows][1] = tile_fn<kTileRows, false, VT, NV>(d1, d2, mask, ex);
    fn[kTileSpline][0] = tile_fn<kTileSpline, true, VT>(d1, d2, mask, ex);
    fn[kTileSpline][1] = tile_fn<kTileSpline, false, VT>(d1, d2, mask, ex);
  }
  bool tl_zmm = false;  // this op's kernels use 64-byte vectors (TM_CONV_TILE_ZMM and whole 64-byte chunks)
  FillFn tl_fill = nullptr;  // forms the weights of a B-spline row for them
  int tile_dbg_ = -1;  // the path last reported under TM_DEBUG

  // materialised weights (Att block): the receiver pass writes every column of every edge when the paths cover
  // the whole edge value, so it may overwrite that gradient (att; TM_ATT_OVW=0 disables)
  bool w_cover = false;
  Engine* eng_ = nullptr;
  std::string name() const override { return "conv"; }
  bool may_overwrite(int q) const override {
    if (q == 0) return in[0] != in[1] && in[0] != in[2];
    if (q == 1) return in[1] != in[0] && in[1] != in[2];  // (it zeroes the rows of dE/dY itself)
    static const bool att_ovw = env_on("TM_ATT_OVW");
    if (q != 2 || !att_ovw || !eng_ || !w_cover || in[2] == in[0] || in[2] == in[1]) return false;
    const Value& v = eng_->val(in[2]);
    return !v.provider && v.kind == Kind::Edge && wcol0 == 0 && wncol == v.cols;
  }
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }  // not its output
  void declare(Engine& eng) override {
    eng_ = &eng;
    if (!eng.conv_rev) {  // the engine's first conv op creates the shared reverse-edge map
      eng.conv_rev = std::make_shared<ConvRevMap>();
      rmap_first_ = true;
    }
    rmap_ = std::static_pointer_cast<ConvRevMap>(eng.conv_rev);
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = ir_out;
  }

  static inline void pair_T(const Instr& I, const real* Y, real* T) {
    const int np = int(I.pM.size());
    for (int p = 0; p < np; ++p) {
      real t = 0;
      for (int k = I.pair_k[p]; k < I.pair_k[p + 1]; ++k) t = simd::madd(I.tcg[k], Y[I.sh_off + I.tm2[k]], t);
      T[p] = t;
    }
  }

  // dE/dH of the sender of one edge and instruction: gh[m1][u] += w[u] * sum_{pairs (M, m1)} T[p] go[M][u]
  template <int CC>
  static inline void send_instr(const Instr& I, const real* T, const real* gob, const real* __restrict wb,
                                real* gh, real* tmpp, int64_t Cn_) {
    const int64_t Cn = CC ? CC : Cn_;
    const bool simd_on = conv_simd();
    for (int m1 = 0; m1 < I.d1; ++m1) {
      const int a0 = I.mm_ptr[m1], np = I.mm_ptr[m1 + 1] - a0;
      if (np == 0) continue;
      real* __restrict gm = gh + m1 * Cn;
      const int32_t* pp = I.mm_pairs.data() + a0;
      if (np <= 8 && simd_on) {
        const real* gq[8];
        real tq[8];
        for (int q = 0; q < np; ++q) {
          gq[q] = gob + int64_t(I.pM[pp[q]]) * Cn;
          tq[q] = T[pp[q]];
        }
        switch (np) {
          case 1: send_group<1>(gq, tq, wb, gm, Cn); break;
          case 2: send_group<2>(gq, tq, wb, gm, Cn); break;
          case 3: send_group<3>(gq, tq, wb, gm, Cn); break;
          case 4: send_group<4>(gq, tq, wb, gm, Cn); break;
          case 5: send_group<5>(gq, tq, wb, gm, Cn); break;
          case 6: send_group<6>(gq, tq, wb, gm, Cn); break;
          case 7: send_group<7>(gq, tq, wb, gm, Cn); break;
          default: send_group<8>(gq, tq, wb, gm, Cn); break;
        }
      } else if (np <= 32 && simd_on && conv_sendn()) {  // 9 or more pairs
        const real* gq[32];
        real tq[32];
        for (int q = 0; q < np; ++q) {
          gq[q] = gob + int64_t(I.pM[pp[q]]) * Cn;
          tq[q] = T[pp[q]];
        }
        send_group_n(gq, tq, np, wb, gm, Cn);
      } else if (np == 1) {
        const real t0 = T[pp[0]];
        const real* __restrict g0 = gob + int64_t(I.pM[pp[0]]) * Cn;
        for (int64_t u = 0; u < Cn; ++u) gm[u] += wb[u] * (t0 * g0[u]);
      } else if (np == 2) {
        const real t0 = T[pp[0]], t1 = T[pp[1]];
        const real* __restrict g0 = gob + int64_t(I.pM[pp[0]]) * Cn;
        const real* __restrict g1 = gob + int64_t(I.pM[pp[1]]) * Cn;
        for (int64_t u = 0; u < Cn; ++u) gm[u] += wb[u] * (t0 * g0[u] + t1 * g1[u]);
      } else if (np == 3) {
        const real t0 = T[pp[0]], t1 = T[pp[1]], t2 = T[pp[2]];
        const real* __restrict g0 = gob + int64_t(I.pM[pp[0]]) * Cn;
        const real* __restrict g1 = gob + int64_t(I.pM[pp[1]]) * Cn;
        const real* __restrict g2 = gob + int64_t(I.pM[pp[2]]) * Cn;
        for (int64_t u = 0; u < Cn; ++u)
          gm[u] += wb[u] * (t0 * g0[u] + t1 * g1[u] + t2 * g2[u]);
      } else {
        real* __restrict tp = tmpp;
        for (int64_t u = 0; u < Cn; ++u) tp[u] = 0;
        for (int q = 0; q < np; ++q) {
          const real tq = T[pp[q]];
          const real* __restrict gq = gob + int64_t(I.pM[pp[q]]) * Cn;
          for (int64_t u = 0; u < Cn; ++u) tp[u] = simd::madd(tq, gq[u], tp[u]);
        }
        for (int64_t u = 0; u < Cn; ++u) gm[u] = simd::madd(wb[u], tp[u], gm[u]);
      }
    }
  }

  // Channel dispatch. forward_impl and backward_impl take the channel count as a template constant for
  // C = 16, 32, 64, 96, 128 and 192 and as a run-time value (CC = 0) for every other
  // count. The block kernels (recv_block, fwd_block) are reached through function pointers and take the count at
  // run time for every model, so the constant only reaches the row offsets and the sender kernels (send_instr,
  // send_group); the results are the same bytes either way. The constant is worth a few percent per call, most at
  // 16 channels. TM_CONV_CC=0: the run-time count for every model (A/B).
  static bool conv_cc() {
    static const bool v = env_on_prefix("TM_CONV_CC");
    return v;
  }
  // ConvRevMap's order pays where an edge reads many columns of the table: 1280 in MACE-MPA-0, not 128 or 384
  bool by_length() const { return conv_order() && rmap_ && wncol > 512; }
  std::unique_ptr<ConvBasis> basis_;
  bool fold(Engine& eng, const Op& linear) override {
    LinearPaths p;
    return basis_ && linear.linear_paths(p) && basis_->fold(eng, p, linear.out);
  }
  void unfold() override {
    if (basis_) basis_->unfold();
  }
  size_t basis_table_bytes() const override { return basis_ ? basis_->table_bytes() : 0; }
  void prepare(Engine& eng, const Graph& g) override {
    if (!eng.opt.spline) return basis_.reset();  // (the exact radial network)
    if (!basis_ && conv_basis_make()) {
      ConvBasisSpec s{in[0], in[1], in[2], out, ir_out, C, wcol0, wncol, {}};
      bool ok = ir_in.b.size() == 1 && ir_in.b[0].l == 0 && ir_in.b[0].mul == C && ins.size() == ir_out.b.size();
      std::vector<char> seen(ir_out.b.size(), 0);
      for (const Instr& I : ins) {  // every output block from one path, with one factor
        ok = ok && !seen[size_t(I.out_block)] && ir_out.b[size_t(I.out_block)].mul == C && I.d1 == 1 &&
             int(I.pM.size()) == I.d2 && int(I.tcg.size()) == I.d2;
        for (int p = 0; ok && p < I.d2; ++p) ok = I.pM[size_t(p)] == p && I.tm2[size_t(p)] == p && I.tcg[size_t(p)] == I.tcg[0];
        if (!ok) break;
        seen[size_t(I.out_block)] = 1;
        s.paths.push_back({I.out_block, I.sh_off, I.w_off, double(I.tcg[0])});
      }
      if (ok) basis_ = conv_basis_make()(eng, s);
    }
    if (basis_ && !basis_->prepare(eng, g)) basis_.reset();
  }
  int leads(Engine& eng, const Graph& g, bool forward) override {
    if (forward) return 1;
    if (basis_) return 1;
    // (with a gradient of the features over the lists of nodes of the map's blocks)
    return by_receiver(eng, WeightSource(eng, in[2], wcol0, wncol, &g)) ? (eng.val(in[0]).needs_grad ? 2 : 1) : 0;
  }
  // f(n, rows of the output) for every node n, on all threads. A run of node operations that this op leads follows for
  // the same nodes (Engine::LedRun).
  template <class F>
  void each_receiver(Engine& eng, const Graph& g, const F& f) {
    each_block(eng, g, [&](int64_t lo, int64_t hi, const NodeRows& O) {
      for (int64_t n = lo; n < hi; ++n) f(n, O);
    });
  }
  // The same with f(lo, hi, rows of the output) for nodes [lo, hi) of one element.
  template <class F>
  void each_block(Engine& eng, const Graph& g, const F& f) {
    if (!eng.led) {
      const NodeRows O = eng.data_rows(out, g);
      TM_CONV_LOOP(n, g.N, conv_chunk(g.N)) f(n, n + 1, O);
      return;
    }
    const Engine::LedRun& run = *eng.led;
    tm_rows::shared_rows(g.N, run.most, [&](int64_t a, int64_t b) {
      node_ranges(g, a, b, [&](int64_t lo, int64_t hi, int64_t range) {
        run.begin(lo, hi, range);
        f(lo, hi, eng.data_rows(out, g));
        run.after();
      });
    });
  }
  // f(lo, hi, element range) for the parts of the nodes [a, b)
  template <class F>
  static void node_ranges(const Graph& g, int64_t a, int64_t b, const F& f) {
    size_t r = size_t(std::upper_bound(g.elem_ptr.begin(), g.elem_ptr.end(), a) - g.elem_ptr.begin()) - 1;
    for (; a < b; ++r)
      if (const int64_t hi = std::min(b, g.elem_ptr[r + 1]); hi > a) {
        f(a, hi, int64_t(r));
        a = hi;
      }
  }
  void forward(Engine& eng, const Graph& g) override {
    if (rmap_first_) ++rmap_->call;  // a compute call starts: the shared reverse map is verified again
    if (basis_) return basis_->forward(eng, g);
    switch (conv_cc() ? C : 0) {
      case 192: return forward_impl<192>(eng, g);
      case 128: return forward_impl<128>(eng, g);
      case 96: return forward_impl<96>(eng, g);
      case 64: return forward_impl<64>(eng, g);
      case 32: return forward_impl<32>(eng, g);
      case 16: return forward_impl<16>(eng, g);
      default: return forward_impl<0>(eng, g);
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    if (basis_) return basis_->backward(eng, g, ovw(1));
    switch (conv_cc() ? C : 0) {
      case 192: return backward_impl<192>(eng, g);
      case 128: return backward_impl<128>(eng, g);
      case 96: return backward_impl<96>(eng, g);
      case 64: return backward_impl<64>(eng, g);
      case 32: return backward_impl<32>(eng, g);
      case 16: return backward_impl<16>(eng, g);
      default: return backward_impl<0>(eng, g);
    }
  }

  // The interleaved spline rows (layout 3) hold whole vectors (up to the 16 floats of TM_CONV_TILE_ZMM) only from a
  // slot that is a multiple of their chunk of 16: true when every instruction's weights start there and lie in
  // consecutive slots (RadialOp starts each group on a chunk; channels are a multiple of two vectors, see
  // tile_plan_why)
  bool ilv_aligned(const RadialFn& R) const {
    for (const Instr& I : ins) {
      const int64_t s = R.spline_slot(I.w_off);
      if (s % 16 != 0 || R.spline_slot(I.w_off + C - 1) != s + C - 1) return false;
    }
    return true;
  }

  // The edge-tiled forward pass. False when this call keeps the per-edge path; TM_DEBUG prints the path of
  // each op (and why it is not tiled) when it changes.
  bool forward_tiled(Engine& eng, const Graph& g, const WeightSource& R) {
    const int mode = conv_tile_mode();
    // Weights: the spline table's rows read by the kernel (the packed layout in fp64, the double table under
    // TM_SPLINE_PACK=0, the float table in fp32), or rows of weights: materialised rows in place (attention,
    // TM_REX_BLOCK=0), otherwise evaluated into the tile's scratch (the per-edge exact MLP, TM_CONV_INPLACE=0,
    // TM_CONV_SKIP=0) or copied there
    // (blocked exact rows: a pointer into a thread's block is valid only until the block changes)
    int64_t n_out = 0;
    const int layout = R.R ? R.R->spline_layout(&n_out) : 0;
    const bool spline = layout != 0 && R.rcut <= R.R->cutoff();
    const char* why = mode == 0 ? (std::getenv("TM_CONV_TILE") ? "TM_CONV_TILE=0" : "off by default in this build")
                      : tile_plan_why                ? tile_plan_why
                      : !(conv_simd() && conv_fwd()) ? "TM_CONV_FWD=0 or TM_CONV_SIMD=0"
                      : spline && layout == 3 && !ilv_aligned(*R.R)
                          ? "an instruction's first weight column is not a multiple of the vector width (interleaved "
                            "spline rows)"
                          : nullptr;
    const bool scratch = !spline && !R.W0;
    const int path = why ? 0 : spline ? 1 : scratch ? 2 : 3;
    if (path != tile_dbg_ && env_flag("TM_DEBUG")) {
      static const char* const names[4] = {"per-edge path", "tiled, spline rows in the kernel",
                                           "tiled, weights evaluated or copied into scratch", "tiled, weights in place"};
      std::fprintf(stderr, "conv tile: value %d: %s%s%s%s\n", out, names[path], why ? ": " : "", why ? why : "",
                   !why && tl_zmm ? " (64-byte vectors)" : "");
      tile_dbg_ = path;
    }
    if (why) return false;
    const bool fused = mode == 2;
    const int wsrc = spline && layout != 4 ? kTileSpline : kTileRows;
    const int64_t N = g.N, Cn = C;
    const real* H = eng.val(in[0]).data.data();
    const Value& Yv = eng.val(in[1]);
    const real* Yd = Yv.data.data();
    const int64_t nY = Yv.cols;
    const int TE = conv_tile_edges();
    constexpr int W = simd::Vec<real>::W;
    const int TEP = (TE + W - 1) / W * W;
    const int nib = int(ir_in.b.size()), nob = int(ir_out.b.size());
    bool sort = false;
    const int32_t* const order = spline && by_length() ? rmap_->edge_order(g, &sort) : nullptr;
    plan_parts();
    static const std::vector<std::vector<int>> none;
    const bool apart = spline && parts.size() > 1;  // (the other weights are formed tile by tile)
    TM_PC_REGION_BEGIN;
    each_block(eng, g, [&](const int64_t lo, const int64_t hi, const NodeRows& O) {
      TM_PC_BEGIN;
      // Tiles of up to TE edges of one node below the cutoff, in order: all of the group's with parts, else one at a time.
      struct Tile {
        int64_t n;
        int ne;
        bool first;  // of its node
      };
      thread_local ScratchBuf Ys, Tt, tfb, ws;
      thread_local std::vector<const real*> hp;
      thread_local std::vector<const void*> wp;
      thread_local std::vector<Tile> tiles;
      const size_t room = apart ? size_t((g.row_ptr[hi] - g.row_ptr[lo]) / TE + (hi - lo)) : 1;
      const size_t nt = size_t(TEP) * (layout == 4 ? 6 : 1);  // of a tile in tfb
      Ys.resize(room * size_t(nY * TEP));
      Tt.resize(size_t(tl_ndense * TEP));
      tfb.resize(room * nt);
      if (scratch) ws.resize(size_t(TE * wncol));
      if (layout == 4) ws.resize(size_t(TE * Cn));  // an instruction's weights of a tile
      const void* ready[64];
      for (int j = 0; j < TE; ++j) ready[j] = ws.p + j * Cn;
      hp.resize(room * size_t(nib * TE));
      wp.resize(room * size_t(TE));
      tiles.clear();
      TileArgs a;
      a.n_out = n_out;
      a.packed = layout == 1;
      a.ilv = layout == 3;
      a.tep = TEP;
      a.Cn = Cn;
      const auto run = [&](size_t at, const Tile& t, const std::vector<int>& part) {
        a.wp = wp.data() + at * size_t(TE);
        a.tf = tfb.p + at * nt;
        a.ne = t.ne;
        a.first = t.first;
        const real* const Yt = Ys.p + at * size_t(nY * TEP);
        for (const int ii : part) {
          const Instr& I = ins[size_t(ii)];
          const TileIns& k = tl[size_t(ii)];
          // the tile's pair coefficients T[pair row][edge], each as pair_T forms it for one edge
          for (size_t p = k.pair0; p < k.pair0 + I.pM.size(); ++p) {
            real* __restrict tr = Tt.p + tl_pt_dst[p] * TEP;
            for (int j = 0; j < TEP; ++j) tr[j] = 0;
            for (int q = tl_pt_k[p]; q < tl_pt_k[p + 1]; ++q) {
              const real c = tl_cg[size_t(q)];
              const real* __restrict yp = Yt + int64_t(tl_ym[size_t(q)]) * TEP;
              for (int j = 0; j < TEP; ++j) tr[j] = simd::madd(c, yp[j], tr[j]);  // pair_T's multiply-adds
            }
          }
          a.hb = hp.data() + at * size_t(nib * TE) + size_t(I.in_block) * size_t(TE);
          a.woff = spline ? R.R->spline_slot(I.w_off) : I.w_off - wcol0;
          if (layout == 4) {
            for (int j = 0; j < t.ne; ++j) {
              const real* nx[7];
              int c = 0;
              if (fill_pf() & 1)
                for (; c < I.d1; ++c) nx[c] = a.hb[j] + c * Cn;
              tl_fill(static_cast<const real*>(wp[at * size_t(TE) + size_t(j)]) + a.woff, n_out, a.tf + 6 * j, ws.p + j * Cn, Cn, nx, c);
            }
            a.wp = ready;
            a.woff = 0;
          }
          a.T = Tt.p + k.doff * TEP;
          a.rows = tl_rows.data() + k.rows_off;
          a.ab = O.at(ir_out.b[I.out_block].off, ir_out.block_dim(I.out_block), t.n);
          k.fn[wsrc][fused ? 1 : 0](a);
        }
      };
      for (int64_t n = lo; n < hi; ++n) {
        int64_t tile[64];
        int64_t i = g.row_ptr[n];
        const int64_t i0 = i, i1 = g.row_ptr[n + 1];
        if (sort) rmap_->order_node(g, n);
        bool any = false;
        while (i < i1) {
          const size_t at = tiles.size();
          const real** const hs = hp.data() + at * size_t(nib * TE);
          const void** const ws_ = wp.data() + at * size_t(TE);
          real* const Yt = Ys.p + at * size_t(nY * TEP);
          int ne = 0;
          for (; i < i1 && ne < TE; ++i) {
            const int64_t e = order ? i0 + order[i] : i;
            if (!R.active(g, e)) continue;
            const int j = ne++;
            const int64_t s = g.sender[e];
            for (int b = 0; b < nib; ++b) hs[b * TE + j] = H + N * ir_in.b[b].off + s * ir_in.block_dim(b);
            const real* y = Yd + e * nY;
            for (int64_t m = 0; m < nY; ++m) Yt[m * TEP + j] = y[m];
            if (spline) {
              tile[j] = e;
            } else if (!scratch) {
              ws_[j] = R.W0 + e * R.ws;
            } else {
              real* buf = ws.p + int64_t(j) * wncol;
              const real* p = R.row(g, e, buf);
              if (p != buf) std::memcpy(buf, p, size_t(wncol) * sizeof(real));
              ws_[j] = buf;
            }
          }
          if (ne == 0) break;
          if (spline) R.R->spline_rows(g, tile, ne, ws_, tfb.p + at * nt, layout == 4 ? 6 : 1, nullptr);
          const Tile t{n, ne, !any};
          any = true;
          if (apart) tiles.push_back(t);
          else
            for (const std::vector<int>& part : parts) run(0, t, part);
        }
        for (int b = 0; b < nob; ++b)  // blocks no instruction wrote (a node without edges: all of them) are zero
          if (!any || !tl_writes[size_t(b)]) {
            const int64_t w_ = ir_out.block_dim(b);
            std::fill_n(O.at(ir_out.b[size_t(b)].off, w_, n), w_, real(0));
          }
      }
      for (const std::vector<int>& part : apart ? parts : none)
        for (size_t t = 0; t < tiles.size(); ++t) run(t, tiles[t], part);
      TM_PC(FwdProducts);
    });
    TM_PC_REGION_END(true);
    return true;
  }

  // CC = channel count as a compile-time constant (0: use the runtime value C)
  template <int CC>
  void forward_impl(Engine& eng, const Graph& g) {
    const int64_t N = g.N;
    const int64_t Cn = CC ? CC : C;
    const real* H = eng.val(in[0]).data.data();
    const Value& Yv = eng.val(in[1]);
    const WeightSource R(eng, in[2], wcol0, wncol, &g);
    if (forward_tiled(eng, g, R)) return;  // edge-tiled kernel
    const int64_t nY = Yv.cols;
    const int64_t odim = ir_out.dim;
    // instruction-level forward kernel (TM_CONV_FWD=0 or TM_CONV_SIMD=0: the previous loops; bit-identical)
    const bool fwd_ins = conv_simd() && conv_fwd() && fwd_ok;
    const FwdBlock* const fbk = fblk.data();
    const int32_t* const fbp = fb_ptr.data();
    const int32_t* const fbh = fb_hub.data();
    const int32_t* const fbq = fb_part.data();
    const int32_t* const fbi = fb_pid.data();
    TM_PC_REGION_BEGIN;
    each_receiver(eng, g, [&](const int64_t n, const NodeRows& O) {
      TM_PC_BEGIN;
      thread_local ScratchBuf acc, w, hw, Tb;
      acc.resize(size_t(odim));
      acc.zero(size_t(odim));
      w.resize(size_t(wncol));
      if (!fwd_ins) hw.resize(size_t(max_d1 * Cn));
      Tb.resize(size_t(n_pairs_total));
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        if (!R.active(g, e)) continue;
        TM_PC(FwdProducts);
        const real* const wp = R.row(g, e, w.p);
        TM_PC(FwdSpline);
        const real* Y = Yv.data.data() + e * nY;
        const int64_t s = g.sender[e];
        for (size_t ii = 0; ii < ins.size(); ++ii) {
          const Instr& I = ins[ii];
          const auto& Bi = ir_in.b[I.in_block];
          const auto& Bo = ir_out.b[I.out_block];
          const real* hb = H + N * Bi.off + s * I.d1 * Cn;
          const real* __restrict wb = wp + (I.w_off - wcol0);
          real* T = Tb.p + t_off[ii];
          pair_T(I, Y, T);
          if (fwd_ins) {
            real* ab = acc.p + Bo.off;
            for (int32_t bi = fbp[ii]; bi < fbp[ii + 1]; ++bi) {
              const FwdBlock& B = fbk[bi];
              B.fn(hb, ab, fbh + B.hub_off, fbq + B.pair_off, fbi + B.pair_off, T, wb, Cn);
            }
            continue;
          }
          for (int m1 = 0; m1 < I.d1; ++m1) {
            if (I.mm_ptr[m1] == I.mm_ptr[m1 + 1]) continue;
            const real* __restrict h = hb + m1 * Cn;
            real* __restrict x = hw.p + m1 * Cn;
            for (int64_t u = 0; u < Cn; ++u) x[u] = h[u] * wb[u];
          }
          real* ab = acc.p + Bo.off;
          const int ng = int(I.grp_M.size());
          for (int gi = 0; gi < ng; ++gi) {
            real* __restrict a = ab + int64_t(I.grp_M[gi]) * Cn;
            const int p0 = I.grp_p[gi], np = I.grp_p[gi + 1] - p0;
            // the sums of fwd_block, with its explicit multiply-adds
            if (np == 1) {
              const real t0 = T[p0];
              const real* __restrict x0 = hw.p + I.pm1[p0] * Cn;
              for (int64_t u = 0; u < Cn; ++u) a[u] = simd::madd(t0, x0[u], a[u]);
            } else if (np == 2) {
              const real t0 = T[p0], t1 = T[p0 + 1];
              const real* __restrict x0 = hw.p + I.pm1[p0] * Cn;
              const real* __restrict x1 = hw.p + I.pm1[p0 + 1] * Cn;
              for (int64_t u = 0; u < Cn; ++u) {
                real sum = t0 * x0[u];
                sum = simd::madd(t1, x1[u], sum);
                a[u] += sum;
              }
            } else if (np == 3) {
              const real t0 = T[p0], t1 = T[p0 + 1], t2 = T[p0 + 2];
              const real* __restrict x0 = hw.p + I.pm1[p0] * Cn;
              const real* __restrict x1 = hw.p + I.pm1[p0 + 1] * Cn;
              const real* __restrict x2 = hw.p + I.pm1[p0 + 2] * Cn;
              for (int64_t u = 0; u < Cn; ++u) {
                real sum = t0 * x0[u];
                sum = simd::madd(t1, x1[u], sum);
                sum = simd::madd(t2, x2[u], sum);
                a[u] += sum;
              }
            } else {
              for (int q = p0; q < p0 + np; ++q) {
                const real tq = T[q];
                const real* __restrict xq = hw.p + I.pm1[q] * Cn;
                for (int64_t u = 0; u < Cn; ++u) a[u] = simd::madd(tq, xq[u], a[u]);
              }
            }
          }
        }
      }
      for (size_t b = 0; b < ir_out.b.size(); ++b) {
        const auto& Bo = ir_out.b[b];
        const int64_t w_ = ir_out.block_dim(int(b));
        std::memcpy(O.at(Bo.off, w_, n), acc.p + Bo.off, w_ * sizeof(real));
      }
      TM_PC(FwdProducts);
    });
    TM_PC_REGION_END(true);
  }

  // The one-pass backward of the reverse edge e2 = (s <- n) of an edge of node n (see op_block), in n's task: dE/dY
  // and dE/dr of e2 and its sender term dE/dH[n] into n's accumulator row. One function for every channel dispatch
  // (not inlined into backward_impl<CC>), so the template constant cannot change how its sums are compiled.
  __attribute__((noinline)) void onepass_edge(const WeightSource& R, const Graph& g, int64_t n, int64_t s, int64_t e2,
                                              const real* H, const real* GO, const real* Yd, real* Yg, int64_t nY,
                                              const real* wp, const real* dwp, real* gw, real* Tr, real* gT,
                                              real* gacc, real* gr, bool gw_set, int64_t Cn) const {
    const int64_t N = g.N;
    const real* Y2 = Yd + e2 * nY;
    real* gY2 = Yg + e2 * nY;
    for (size_t ii = 0; ii < ins.size(); ++ii) {
      const Instr& I = ins[ii];
      const auto& Bi = ir_in.b[I.in_block];
      const auto& Bo = ir_out.b[I.out_block];
      const real* hb = H + N * Bi.off + n * I.d1 * Cn;
      const real* gos = GO + N * Bo.off + s * I.d2 * Cn;
      const real* __restrict wb = wp + (I.w_off - wcol0);
      real* __restrict gwb = gw + (I.w_off - wcol0);
      real* gt = gT + t_off[ii];
      const real* T = Y2 + I.sh_off;
      if (!I.direct_y) {
        pair_T(I, Y2, Tr + t_off[ii]);
        T = Tr + t_off[ii];
      }
      for (int32_t bi = ob_ptr[ii]; bi < ob_ptr[ii + 1]; ++bi) {
        const OpBlock& B = oblk[size_t(bi)];
        B.fn(hb, gos, ob_hub.data() + B.hub_off, ob_part.data() + B.pair_off, ob_pid.data() + B.pair_off, T, wb, gwb,
             gt, gacc + Bi.off, Cn);
      }
      const int npair = int(I.pM.size());
      if (I.direct_y) {
        for (int pi = 0; pi < npair; ++pi) gY2[I.sh_off + pi] += gt[pi];
        continue;
      }
      for (int pi = 0; pi < npair; ++pi) {
        const real gp = gt[pi];
        for (int k = I.pair_k[pi]; k < I.pair_k[pi + 1]; ++k)
          gY2[I.sh_off + I.tm2[k]] = simd::madd(I.tcg[k], gp, gY2[I.sh_off + I.tm2[k]]);
      }
    }
    R.add_grad(e2, gw, dwp, gr, gw_set);
  }

  // The pair coefficients T and their adjoint for rows_edge as dense products: T[p] = sum_m cg[p][m] Y[m] over the
  // 2 l + 1 harmonics of an instruction. Its matrix is stored once per direction, padded to whole vectors.
  struct PairMat {
    int32_t t_off, y_off;  // into pm_cg: [nm][np padded], [np][nm padded]
    int32_t np, nm, tp, yp;
  };
  std::vector<PairMat> pm;
  std::vector<real, AlignedAlloc<real>> pm_cg;
  bool pm_direct = false;  // every T is the harmonic of the same position
  static constexpr int kPmW = 64 / int(sizeof(real));
  void plan_pairs() {
    pm.clear();
    pm_cg.clear();
    pm_direct = true;
    for (size_t ii = 0; ii < ins.size(); ++ii) {
      const Instr& I = ins[ii];
      pm_direct = pm_direct && I.direct_y && I.sh_off == t_off[ii];
      PairMat q;
      q.np = int32_t(I.pM.size());
      q.nm = 0;
      for (int32_t m : I.tm2) q.nm = std::max(q.nm, m + 1);
      q.tp = (q.np + kPmW - 1) / kPmW * kPmW;
      q.yp = (q.nm + kPmW - 1) / kPmW * kPmW;
      q.t_off = int32_t(pm_cg.size());
      q.y_off = q.t_off + q.nm * q.tp;
      pm_cg.resize(size_t(q.y_off + q.np * q.yp), real(0));
      for (int p = 0; p < q.np; ++p)
        for (int k = I.pair_k[p]; k < I.pair_k[p + 1]; ++k) {
          pm_cg[size_t(q.t_off + I.tm2[k] * q.tp + p)] += I.tcg[k];
          pm_cg[size_t(q.y_off + p * q.yp + I.tm2[k])] += I.tcg[k];
        }
      pm.push_back(q);
    }
  }
  template <class V>
  static inline void pair_mat_T(const PairMat& q, const real* cg, const real* Y, real* T) {
    const real* c = cg + q.t_off;
    for (int o = 0; o < q.np; o += V::W) {  // writes whole vectors: T has room past its last pair
      typename V::v a = V::zero();
      for (int m = 0; m < q.nm; ++m) a = simd::vmadd(V::bcast(Y[m]), V::load(c + m * q.tp + o), a);
      V::store(T + o, a);
    }
  }
  template <class V>
  static inline void pair_mat_Y(const PairMat& q, const real* cg, const real* gt, real* gY) {
    const real* c = cg + q.y_off;
    for (int o = 0; o < q.nm; o += V::W) {
      typename V::v a = V::zero(), b = V::zero();
      int p = 0;
      for (; p + 1 < q.np; p += 2) {
        a = simd::vmadd(V::bcast(gt[p]), V::load(c + p * q.yp + o), a);
        b = simd::vmadd(V::bcast(gt[p + 1]), V::load(c + (p + 1) * q.yp + o), b);
      }
      if (p < q.np) a = simd::vmadd(V::bcast(gt[p]), V::load(c + p * q.yp + o), a);
      real t[V::W];
      V::store(t, a + b);
      const int n = std::min(int(V::W), q.nm - o);
      for (int m = 0; m < n; ++m) gY[o + m] += t[m];
    }
  }

  // The backward of one edge on its spline row (row_block): dE/dY and dE/dr of edge e and, when SEND, its sender
  // term dE/dH into gacc. hn and gn: the nodes whose H and dE/dout rows it reads (e's sender and receiver).
  template <bool SEND, class V>
  __attribute__((noinline)) void rows_edge(const RowArgs& a, bool bs, real inv_h, int64_t N, int64_t hn, int64_t gn, int64_t e,
                                           const real* H, const NodeRows& GO, const real* Yd, real* Yg, int64_t nY,
                                           const int64_t* woff, real* Tb, real* gT, real* gacc, real* gr) const {
    const int64_t Cn = C;
    const real* Y = Yd + e * nY;
    real* gY = Yg + e * nY;
    RowArgs r = a;
    thread_local ScratchBuf ws;
    if (bs) ws.resize(size_t(2 * Cn)), r.row = ws.p, r.n_out = Cn;
    V::store(r.gr, V::zero());
    for (size_t ii = 0; ii < ins.size(); ++ii) {
      const Instr& I = ins[ii];
      const auto& Bi = ir_in.b[I.in_block];
      const auto& Bo = ir_out.b[I.out_block];
      const real* hb = H + N * Bi.off + hn * I.d1 * Cn;
      const real* gob = GO.at(Bo.off, I.d2 * Cn, gn);
      if (bs)
        bspline_fill<true, V>(static_cast<const real*>(a.row) + woff[ii], a.n_out, a.t, ws.p, Cn);
      else
        r.woff = woff[ii];
      real* gt = gT + t_off[ii];
      const real* T = Y + I.sh_off;
      if (!I.direct_y) {
        pair_mat_T<V>(pm[ii], pm_cg.data(), T, Tb + t_off[ii]);
        T = Tb + t_off[ii];
      }
      if constexpr (SEND) {
        for (int32_t bi = ob_ptr[ii]; bi < ob_ptr[ii + 1]; ++bi) {
          const OpBlock& B = oblk[size_t(bi)];
          B.row_fn[bs](hb, gob, ob_hub.data() + B.hub_off, ob_part.data() + B.pair_off, ob_pid.data() + B.pair_off, T, r, gt,
                   gacc + Bi.off, Cn);
        }
      } else {
        for (int32_t bi = rb_ptr[ii]; bi < rb_ptr[ii + 1]; ++bi) {
          const RecvBlock& B = rblk[size_t(bi)];
          B.row_fn[bs](B.by_m1 ? hb : gob, B.by_m1 ? gob : hb, rb_hub.data() + B.hub_off, rb_part.data() + B.pair_off,
                   rb_pid.data() + B.pair_off, T, r, gt, nullptr, Cn);
        }
      }
      if (pm_direct) continue;
      if (I.direct_y)
        for (int p = 0; p < pm[ii].np; ++p) gY[I.sh_off + p] += gt[p];
      else
        pair_mat_Y<V>(pm[ii], pm_cg.data(), gt, gY + I.sh_off);
    }
    if (pm_direct)
      for (int64_t p = 0; p < n_pairs_total; ++p) gY[p] += gT[p];
    gr[e] += simd::hsum_inl<real>(V::load(r.gr)) * inv_h;
  }
#ifdef TM_CONV_TILE_ZMM_BUILD
  std::vector<std::array<std::array<PassFn, 2>, 2>> pass_;  // per instruction: [cubic, B-spline][SEND]
  bool pass_ok_ = false;
  static constexpr int kPassSlots = 256, kPassY = 64;
  // True when every instruction has a kernel that takes all its pairs at once.
  bool plan_pass() {
    static const bool on = env_on_prefix("TM_CONV_PASS");
    if (!on || !conv_bwd_zmm(C) || C % TileZ::W) return false;
    if (pass_.size() == ins.size()) return pass_ok_;
    pass_.clear();
    pass_ok_ = true;
    size_t slots = 0;
    for (const Instr& I : ins) {
      uint64_t mask = 0;
      pass_ok_ = pass_ok_ && I.d1 * I.d2 <= 64;
      if (pass_ok_)
        for (size_t p = 0; p < I.pM.size(); ++p) mask |= uint64_t(1) << (I.pM[p] * I.d1 + I.pm1[p]);
      pass_.push_back({pass_fns<TileZ, CubicRow<TileZ>>(I.d1, I.d2, mask),
                       pass_fns<TileZ, ReadyRow<TileZ>>(I.d1, I.d2, mask)});
      pass_ok_ = pass_ok_ && pass_.back()[0][0];
      slots += I.pM.size() + 1;
    }
    pass_ok_ = pass_ok_ && slots <= kPassSlots;
    if (pass_ok_) plan_pass_pairs();
    pass_ok_ = pass_ok_ && ps_ny <= kPassY;
    return pass_ok_;
  }
  // What the backward of an edge reads of an instruction. T of its pairs is a product of its d harmonics, a vector of pairs
  // at a time, and dE/dY one of the pairs' dE/dT. The pairs have the slots from `slot`, and the instruction's part of
  // dE/dr the one after them. direct: T are the harmonics themselves, at most 8.
  using PassY = std::conditional_t<sizeof(real) == 4, TileY, TileZ>;  // 8 harmonics
  struct PassIns {
    int slot, np, d, sh, tw, yw;  // tw, yw: np and d padded to vectors
    size_t t, y;                  // into ps_t: [d][tw], ps_y: [np][yw]
    bool direct;
    int64_t in, in_w, out, out_w;  // the blocks of dE/dH and of dE/dout: offset and width
  };
  std::vector<PassIns> ps;
  std::vector<real, AlignedAlloc<real>> ps_t, ps_y;
  int ps_ny = 0;  // one more than the last harmonic read
  void plan_pass_pairs() {
    constexpr int W = TileZ::W, D = PassY::W;
    ps.clear(), ps_t.clear(), ps_y.clear();
    ps_ny = 0;
    int slots = 0;
    for (const Instr& I : ins) {
      const int np = int(I.pM.size()), d = pass_d(I), w = (np + W - 1) / W * W, h = (d + D - 1) / D * D;
      ps.push_back({slots, np, d, int(I.sh_off), w, h, ps_t.size(), ps_y.size(), I.direct_y && np <= D,
                    ir_in.b[size_t(I.in_block)].off, I.d1 * C, ir_out.b[size_t(I.out_block)].off, I.d2 * C});
      ps_t.resize(ps_t.size() + size_t(d * w), real(0));
      ps_y.resize(ps_y.size() + size_t(np * h), real(0));
      for (int p = 0; p < np; ++p)
        for (int k = I.pair_k[size_t(p)]; k < I.pair_k[size_t(p) + 1]; ++k) {
          const int m = I.tm2[size_t(k)];
          ps_t[ps.back().t + size_t(m * w + p)] += I.tcg[size_t(k)];
          ps_y[ps.back().y + size_t(p * h + m)] += I.tcg[size_t(k)];
        }
      slots += np + 1;
      ps_ny = std::max(ps_ny, int(I.sh_off) + d);
    }
  }
  static int pass_d(const Instr& I) { return 1 + (I.tm2.empty() ? 0 : *std::max_element(I.tm2.begin(), I.tm2.end())); }
  // The backward of up to kPassEdges edges a of receiver n. gh: of each edge the sender's row of the block, no two alike,
  // or null for no sender term. An instruction takes one edge after the other, so that they share its rows of dE/dout
  // and, where their distances are alike, of the radial table.
  static constexpr int kPassEdges = 8;
  template <class Edge>
  void pass_edges(Edge* a, int count, const std::vector<int>& part, const int64_t* woff, bool bs, int64_t N, int64_t n,
                  const real* H, const NodeRows& GO, const real* Yd, real* Yg, int64_t nY, real* const* gh, real* gr) const {
    alignas(64) real T[kPassEdges][kPassSlots + TileZ::W], gT[kPassEdges][kPassSlots + TileZ::W];
    const PassIns* const I = ps.data();
    for (int k = 0; k < count; ++k) pass_T(Yd + a[k].e * nY, T[k], part);
    thread_local ScratchBuf ws;
    RowRef ready;
    if (bs) ws.resize(size_t(2 * C)), ready.row = ws.p, ready.n_out = C;
    for (const int i : part) {
      const real* const go = GO.at(I[i].out, I[i].out_w, n);
      const PassFn f = pass_[size_t(i)][bs][gh[0] != nullptr];
      for (int k = 0; k < count; ++k) {
        if (bs) {
          const real* nx[14];
          int c = 0;
          const int d1 = int(I[i].in_w / C);
          if (fill_pf() & 2)
            for (int m = 0; m < d1; ++m) nx[c++] = H + N * I[i].in + a[k].s * I[i].in_w + m * C;
          if (gh[k] && (fill_pf() & 4))
            for (int m = 0; m < d1; ++m) nx[c++] = gh[k] + I[i].in + m * C;
          bspline_fill<true, TileZ>(static_cast<const real*>(a[k].row) + woff[i], a[k].n_out, a[k].t, ws.p, C, nx, c);
        }
        else
          a[k].woff = woff[i];
        f(H + N * I[i].in + a[k].s * I[i].in_w, go, I[i].direct ? Yd + a[k].e * nY + I[i].sh : T[k] + I[i].slot, bs ? ready : a[k],
          gT[k] + I[i].slot, gh[k] ? gh[k] + I[i].in : nullptr, C);
      }
    }
    for (int k = 0; k < count; ++k) gr[a[k].e] += pass_Y(gT[k], Yg + a[k].e * nY, part) * a[k].inv_h;
  }
  void pass_T(const real* Y, real* T, const std::vector<int>& part) const {
    using V = TileZ;
    for (const int i : part) {  // in ascending order (a vector may reach into the slots of the next instruction)
      const PassIns& I = ps[size_t(i)];
      if (I.direct) continue;
      const real* const c = ps_t.data() + I.t;
      for (int p = 0; p < I.np; p += V::W) {
        typename V::v t = V::bcast(Y[I.sh]) * V::load(c + p);
        for (int m = 1; m < I.d; ++m) t = simd::vmadd(V::bcast(Y[I.sh + m]), V::load(c + m * I.tw + p), t);
        V::store(T + I.slot + p, t);
      }
    }
  }
  // Adds the part's dE/dY and returns its dE/dr times the interval.
  real pass_Y(const real* gT, real* gY, const std::vector<int>& part) const {
    using P = PassY;
    constexpr int D = P::W;
    alignas(64) real sY[kPassY + D];
    bool any = false;
    real sum = 0;
    for (const int i : part) {
      const PassIns& I = ps[size_t(i)];
      const real* const t = gT + I.slot;
      sum += t[I.np];
      if (I.direct) {
        const __mmask8 m = __mmask8((1u << I.np) - 1);
        if constexpr (sizeof(real) == 4) {
          float* const to = reinterpret_cast<float*>(gY + I.sh);
          _mm256_mask_storeu_ps(to, m, _mm256_add_ps(_mm256_maskz_loadu_ps(m, to), _mm256_maskz_loadu_ps(m, (const float*)t)));
        } else {
          double* const to = reinterpret_cast<double*>(gY + I.sh);
          _mm512_mask_storeu_pd(to, m, _mm512_add_pd(_mm512_maskz_loadu_pd(m, to), _mm512_maskz_loadu_pd(m, (const double*)t)));
        }
        continue;
      }
      if (!any) std::fill_n(sY, kPassY + D, real(0));
      any = true;
      const real* const y = ps_y.data() + I.y;
      const int h = I.yw, np = I.np;
      for (int o = 0; o < h; o += D) {
        typename P::v s0 = P::zero(), s1 = s0, s2 = s0;
        int p = 0;
        for (; p + 3 <= np; p += 3) {
          s0 = simd::vmadd(P::bcast(t[p]), P::load(y + p * h + o), s0);
          s1 = simd::vmadd(P::bcast(t[p + 1]), P::load(y + (p + 1) * h + o), s1);
          s2 = simd::vmadd(P::bcast(t[p + 2]), P::load(y + (p + 2) * h + o), s2);
        }
        for (; p < np; ++p) s0 = simd::vmadd(P::bcast(t[p]), P::load(y + p * h + o), s0);
        P::store(sY + I.sh + o, P::load(sY + I.sh + o) + (s0 + s1 + s2));
      }
    }
    if (any)
      for (int m = 0; m < ps_ny; ++m) gY[m] += sY[m];
    return sum;
  }
#endif
  // dE/dH of the senders of wave w, whose rows are in buf: the sum of each one's rows in the order of the blocks. With
  // set, a sender's first row follows zeros.
  void sum_rows(ConvSendMap& M, size_t w, const real* buf, real* GH, int64_t N, bool set) {
    const int64_t idim = ir_in.dim;
    const int32_t* const who = M.who.data() + M.who_ptr[w];
    const int64_t count = M.who_ptr[w + 1] - M.who_ptr[w];
    const int64_t r0 = M.first[size_t(M.waves[w])], r1 = M.first[size_t(M.waves[w + 1])];
    [[maybe_unused]] const int chunk = int(std::min<int64_t>(std::max<int64_t>(count / (16 * int64_t(tm_max_threads())), 1), 16));
    TM_PC_REGION_BEGIN;
    TM_CONV_LOOP(i, count, chunk) {
      TM_PC_BEGIN;
      const int64_t s = who[i];
      const int64_t* const q0 = M.rows.data() + M.next[size_t(s)];
      const int64_t* const end = M.rows.data() + M.ptr[size_t(s + 1)];
      const int64_t* q1 = q0;
      while (q1 < end && *q1 < r1) ++q1;
      const bool fresh = set && M.next[size_t(s)] == M.ptr[size_t(s)];
      for (size_t b = 0; b < ir_in.b.size(); ++b) {
        const int64_t off = ir_in.b[b].off, w = ir_in.block_dim(int(b));
        real* __restrict dst = GH + N * off + s * w;
        if (fresh) std::fill(dst, dst + w, real(0));
        for (const int64_t* q = q0; q < q1; ++q) {
          const real* __restrict src = buf + (*q - r0) * idim + off;
          for (int64_t k = 0; k < w; ++k) dst[k] += src[k];
        }
      }
      M.next[size_t(s)] += q1 - q0;
      TM_PC(Sender);
    }
    TM_PC_REGION_END(false);
  }
  // sum_rows for the nodes [lo, hi) from the rows of the whole graph
  void sum_nodes(const ConvSendMap& M, const real* buf, real* GH, int64_t N, int64_t lo, int64_t hi) const {
    for (int64_t s = lo; s < hi; ++s)
      for (size_t b = 0; b < ir_in.b.size(); ++b) {
        const int64_t off = ir_in.b[b].off, w = ir_in.block_dim(int(b));
        real* __restrict dst = GH + N * off + s * w;
        std::fill(dst, dst + w, real(0));
        for (int64_t q = M.ptr[size_t(s)]; q < M.ptr[size_t(s + 1)]; ++q) {
          const real* __restrict src = buf + M.rows[size_t(q)] * ir_in.dim + off;
          for (int64_t k = 0; k < w; ++k) dst[k] += src[k];
        }
      }
  }
  // The backward of edge a.e, which reads H of node a.s and dE/dout of node n: dE/dY and dE/dr of the edge and, with
  // gh, its term of dE/dH.
  void edge_backward(RowEdge& a, const int64_t* woff, bool bs, int64_t N, int64_t n, const real* H, const NodeRows& GO,
                     const real* Yd, real* Yg, int64_t nY, real* Tb, real* gT, real* gh, real* gr) const {
    auto rows = gh ? &ConvOp::rows_edge<true, TileY> : &ConvOp::rows_edge<false, TileY>;
#ifdef TM_CONV_TILE_ZMM_BUILD
    if (pass_ok_) return pass_edges(&a, 1, whole, woff, bs, N, n, H, GO, Yd, Yg, nY, &gh, gr);
    if (conv_bwd_zmm(C)) rows = gh ? &ConvOp::rows_edge<true, TileZ> : &ConvOp::rows_edge<false, TileZ>;
#endif
    (this->*rows)(a, bs, a.inv_h, N, a.s, n, a.e, H, GO, Yd, Yg, nY, woff, Tb, gT, gh, gr);
  }
  // dE/dY as a whole, where this op is its first writer and does not zero the rows of each edge on its way
  void zero_y(Value& Yv) const {
    if (!ovw(1)) return;
    const int64_t n = int64_t(Yv.grad.size()) / Yv.cols;
    TM_PARALLEL_FOR_IF(tm_bytes_ns(sizeof(real) * n * Yv.cols))
    for (int64_t e = 0; e < n; ++e) std::fill_n(Yv.grad.data() + e * Yv.cols, Yv.cols, real(0));
  }
  // Whether the backward can take the edges of each receiver in one pass that reads dE/dout of the receiver alone: the
  // kernels read the radial table's rows themselves, and the sender term goes to rows of blocks (ConvSendMap) where H has
  // a gradient.
  bool by_receiver(Engine& eng, const WeightSource& R) {
    int64_t n_out = 0;
    const int layout = R.R ? R.R->spline_layout(&n_out) : 0;
    if (!(conv_send_rows() && conv_bwd_rows() && conv_simd() && conv_recv() && recv_ok && op_ok &&
          C % (2 * TileY::W) == 0 && layout >= 1 && layout <= 4 && R.rcut <= R.R->cutoff() &&
          (layout != 3 || ilv_aligned(*R.R))))
      return false;
    return !eng.val(in[0]).needs_grad || conv_send_rows() > 0 || ir_out.dim > 2 * ir_in.dim;
  }
  bool backward_blocks(Engine& eng, const Graph& g, const WeightSource& R) {
    Value& Hv = eng.val(in[0]);
    Value& Yv = eng.val(in[1]);
    if (!by_receiver(eng, R) || (!Hv.needs_grad && !eng.led)) {
      if (eng.led) throw std::logic_error("conv: a led backward pass needs the passes by receiver");  // (see leads)
      return false;
    }
#ifdef TM_CONV_TILE_ZMM_BUILD
    plan_pass();
#endif
    plan_parts();
    int64_t n_out = 0;
    const int layout = R.R->spline_layout(&n_out);
    const int64_t N = g.N, idim = ir_in.dim;
    const real* H = Hv.data.data();
    const real* Yd = Yv.data.data();
    real* Yg = Yv.grad.data();
    const int64_t nY = Yv.cols;
    real* gr = eng.val(eng.r_id).grad.data();
    std::vector<int64_t> woff;
    for (const Instr& I : ins) woff.push_back(R.R->spline_slot(I.w_off));
    // the edges of the nodes node(0..count), where the dE/dout of node(k) is row at(k) of GO; the row of sender s of edge
    // e is row(e) of dE/dH
    const int32_t* const order = by_length() ? rmap_->edge_order(g) : nullptr;
    // the senders' rows of dE/dH of a block. Each block of the features in a row is zeroed right before its first term, in
    // the cache of its reader.
    struct Rows {
      const ConvOp* op;
      const int32_t* slot;  // of each edge: its row, or null for no gradient of the features
      real* p;
      uint32_t* seen;  // [row] bit b: block b of the features is set
      real* part(int64_t k, int b) const {
        real* const r = p + k * op->ir_in.dim;
        if (!(seen[k] >> b & 1)) {
          seen[k] |= 1u << b;
          std::fill_n(r + op->ir_in.b[size_t(b)].off, op->ir_in.block_dim(b), real(0));
        }
        return r;
      }
      real* operator()(int64_t e) const {  // a whole row
        if (!slot) return nullptr;
        for (int b = 0; b < int(op->ir_in.b.size()); ++b) part(slot[e], b);
        return p + slot[e] * op->ir_in.dim;
      }
    };
    const auto edges = [&](int count, auto&& node, const NodeRows& GO, auto&& at, const Rows& row) {
#ifdef TM_CONV_TILE_ZMM_BUILD
      static const bool back = env_on("TM_CONV_PART_BACK");  // (experiment)
      if (back && pass_ok_ && parts.size() > 1) {
        thread_local std::vector<PartEdge> list;
        thread_local std::vector<size_t> first;
        list.clear(), first.clear();
        for (int k = 0; k < count; ++k) {
          const int64_t n = node(k), i0 = g.row_ptr[n], i1 = g.row_ptr[n + 1];
          if (ovw(1)) std::fill(Yg + i0 * nY, Yg + i1 * nY, real(0));
          const size_t f = list.size();
          first.push_back(f);
          list.resize(f + size_t(i1 - i0));
          PartEdge* const a = list.data() + f;
          int na = 0;
          for (int64_t i = i0; i < i1;) {
            int64_t some[16];
            const void* rows[16];
            int m = 0;
            for (; i < i1 && m < 16; ++i) {
              const int64_t e = order ? i0 + order[i] : i;
              if (R.active(g, e)) some[m++] = e;
            }
            PartEdge* const b = a + na;
            if (m) R.R->spline_rows(g, some, m, rows, b->t, kEdgeStride<PartEdge>, &b->inv_h);
            for (int j = 0; j < m; ++j) {
              b[j].plain = layout == 2, b[j].n_out = n_out, b[j].row = rows[j];
              b[j].e = some[j], b[j].s = g.sender[some[j]];
              b[j].slot = row.slot ? row.slot[some[j]] : -1;
            }
            na += m;
          }
          list.resize(f + size_t(na));
          for (int j = 0, m; j < na; j += m) {  // no two edges of a run with one sender
            for (m = 1; m < kPassEdges && j + m < na; ++m) {
              int same = 0;
              while (same < m && (a[j].slot < 0 || a[j + same].slot != a[j + m].slot)) ++same;
              if (same < m) break;
            }
            a[j].run = m;
          }
        }
        first.push_back(list.size());
        for (const std::vector<int>& part : parts) {
          const int b = ins[size_t(part[0])].in_block;
          for (int k = 0; k < count; ++k)
            for (size_t j = first[size_t(k)]; j < first[size_t(k) + 1]; j += size_t(list[j].run)) {
              PartEdge* const a = list.data() + j;
              real* gh[kPassEdges];
              for (int m = 0; m < a->run; ++m) gh[m] = row.slot ? row.part(a[m].slot, b) : nullptr;
              pass_edges(a, a->run, part, woff.data(), layout == 4, N, at(k), H, GO, Yd, Yg, nY, gh, gr);
            }
        }
        return;
      }
#endif
      thread_local ScratchBuf Tb, gT;
      Tb.resize(size_t(n_pairs_total));
      gT.resize(size_t(n_pairs_total));
      int64_t some[16];
      RowEdge a[16];
      const void* rows[16];
      for (int k = 0; k < count; ++k) {
        const int64_t n = node(k), i0 = g.row_ptr[n], i1 = g.row_ptr[n + 1];
        if (ovw(1)) std::fill(Yg + i0 * nY, Yg + i1 * nY, real(0));
        for (int64_t i = i0; i < i1;) {
          int na = 0;
          for (; i < i1 && na < 16; ++i) {
            const int64_t e = order ? i0 + order[i] : i;
            if (R.active(g, e)) some[na++] = e;
          }
          R.R->spline_rows(g, some, na, rows, a[0].t, kEdgeStride<RowEdge>, &a[0].inv_h);
          for (int j = 0; j < na; ++j) {
            const int64_t e = some[j];
            a[j].plain = layout == 2;
            a[j].n_out = n_out;
            a[j].row = rows[j];
            a[j].e = e, a[j].s = g.sender[e];
#if defined(__GNUC__) || defined(__clang__)
            for (int64_t y = 0; y < nY; y += 64 / int64_t(sizeof(real))) {
              __builtin_prefetch(Yd + e * nY + y, 0, 3);
              __builtin_prefetch(Yg + e * nY + y, 1, 3);
            }
#endif
          }
          for (int j = 0; j < na;) {
#ifdef TM_CONV_TILE_ZMM_BUILD
            if (pass_ok_) {
              const int most = ir_in.b.size() > 1 ? kPassEdges : 1;  // (nothing to share with a short row of scalars)
              real* gh[kPassEdges];
              int m = 0;
              for (; m < most && j + m < na; ++m) {
                gh[m] = row(some[j + m]);
                int same = 0;
                while (same < m && (!gh[m] || gh[same] != gh[m])) ++same;
                if (same < m) break;
              }
              pass_edges(a + j, m, whole, woff.data(), layout == 4, N, at(k), H, GO, Yd, Yg, nY, gh, gr);
              j += m;
              continue;
            }
#endif
            edge_backward(a[j], woff.data(), layout == 4, N, at(k), H, GO, Yd, Yg, nY, Tb.p, gT.p, row(some[j]), gr);
            ++j;
          }
        }
      }
    };
    if (!Hv.needs_grad) {
      const Engine::LedRun& run = *eng.led;
      tm_rows::shared_rows(N, run.most, [&](int64_t a, int64_t b) {
        node_ranges(g, a, b, [&](int64_t lo, int64_t hi, int64_t range) {
          run.begin(lo, hi, range);
          run.back();
          const NodeRows GO = eng.grad_rows(out, g);
          const auto node = [&](int k) { return lo + k; };
          edges(int(hi - lo), node, GO, node, Rows{});
          run.done();
        });
      });
      return true;
    }
    ConvSendMap& M = send_map(g);
    set_waves(M, rows_per_wave());
    static const bool late = env_on("TM_CONV_SUM_LATE");
    const bool owes = late && eng.may_owe && ovw(0) && M.waves.size() == 2;  // (all rows in memory at once)
    const size_t need = size_t(M.wave_rows * idim) + 64;
    if (M.buf.size() < need) {
      decltype(M.buf)().swap(M.buf);  // (nothing to keep)
      M.buf.resize(need);
    }
    real* const buf = reinterpret_cast<real*>((reinterpret_cast<uintptr_t>(M.buf.data()) + 63) & ~uintptr_t(63));
    const int32_t* const nodes = M.nodes.data();
    M.next.assign(M.ptr.begin(), M.ptr.end() - 1);
    for (size_t w = 0; w + 1 < M.waves.size(); ++w) {
      const int64_t b0 = M.waves[w], nb = M.waves[w + 1] - b0;
      real* const base = buf - M.first[size_t(b0)] * idim;
      TM_PC_REGION_BEGIN;
      TM_CONV_LOOP(q, nb, 1) {
        TM_PC_BEGIN;
        const int64_t b = b0 + q;
        real* const rows = base + M.first[size_t(b)] * idim;
        thread_local std::vector<uint32_t> seen;
        seen.assign(size_t(M.first[size_t(b + 1)] - M.first[size_t(b)]), 0);
        const Rows row{this, M.slot.data(), rows, seen.data()};
        for (int64_t i = M.blocks[size_t(b)], end = M.blocks[size_t(b + 1)]; i < end;) {
          int64_t n = 1;  // nodes of one element
          const int64_t most = eng.led ? eng.led->most : 12;
          while (i + n < end && n < most && g.species[size_t(nodes[i + n])] == g.species[size_t(nodes[i])]) ++n;
          const auto node = [&](int k) { return int64_t(nodes[i + k]); };
          if (eng.led) {
            eng.led->back(nodes + i, n);
            edges(int(n), node, eng.grad_rows(out, g), [](int k) { return int64_t(k); }, row);
            eng.led->done();
          } else {
            edges(int(n), node, eng.grad_rows(out, g), node, row);
          }
          i += n;
        }
        for (size_t k = 0; k < seen.size(); ++k)  // named by edges beyond the cutoff alone
          for (int f = 0; f < int(ir_in.b.size()); ++f) row.part(int64_t(k), f);
        TM_PC(Recv);
      }
      TM_PC_REGION_END(false);
      if (owes) {  // on the thread that reads the sums next, and without a wait for the last one
        eng.owed = [this, &M, buf, GH = Hv.grad.data(), N](int64_t lo, int64_t hi) { sum_nodes(M, buf, GH, N, lo, hi); };
        return true;
      }
      sum_rows(M, w, buf, Hv.grad.data(), N, ovw(0));
    }
    if (ovw(0))  // (atoms that send to none)
      for (int64_t s = 0; s < N; ++s)
        if (M.ptr[size_t(s)] == M.ptr[size_t(s + 1)])
          for (size_t b = 0; b < ir_in.b.size(); ++b)
            std::fill_n(Hv.grad.data() + N * ir_in.b[b].off + s * ir_in.block_dim(int(b)), ir_in.block_dim(int(b)), real(0));
    return true;
  }
  template <int CC>
  void backward_impl(Engine& eng, const Graph& g) {
    const int64_t N = g.N;
    const int64_t Cn = CC ? CC : C;
    Value& Hv = eng.val(in[0]);
    Value& Yv = eng.val(in[1]);
    const WeightSource R(eng, in[2], wcol0, wncol, &g);
    if (backward_blocks(eng, g, R)) return;
    zero_y(Yv);
    const bool gw_set = ovw(2);
    const real* H = Hv.data.data();
    const real* GO = eng.val(out).grad.data();
    const int64_t nY = Yv.cols;
    real* gr = eng.val(eng.r_id).grad.data();
#ifdef TM_CONV_TILE_ZMM_BUILD
    plan_pass();
#endif
    const bool revt = conv_revt() && rmap_;  // shared map and the reverse edge's T by parity
    // Partial fusion: every paired edge is fused, the unpaired ones (`resid`) take a residual sender pass
    const ConvRevPart* const part =
        conv_fuse() && Hv.needs_grad && conv_fuse_part() ? partial_map(g, R, revt) : nullptr;
    const bool fuse = part || (conv_fuse() && Hv.needs_grad && !conv_fuse_part() &&
                               (revt ? shared_reverse_map(g, R) : reverse_map(g, R)));
    const bool resid = part && part->n_paired < g.E;
    const int64_t* const rv = !fuse ? nullptr : part ? part->rev.data() : revt ? rmap_->rev.data() : rev.data();
    // The engine's own Y is formed from the unit vector, which is exactly negated on the reverse edge (the map
    // requires vec[rev] == -vec bit for bit and both rows divide by the same r), as a sum of degree-l monomials: so
    // Y[rev] = (-1)^l Y with the same magnitudes, and pair_T of the reverse edge is 0 - T (with FMA contraction an
    // exactly zero sum can come out -0 there; a zero T adds nothing, so at most the sign of an exact zero differs).
    // Alchemical edge weights scale Y per edge, and an edge and its reverse can differ: no parity shortcut.
    const bool par = revt && sh_par_ok && in[1] == eng.Y_id && !eng.alchemical();
    real* GHf = fuse ? Hv.grad.data() : nullptr;
    const bool setf = ovw(0);
    const bool simd_on = conv_simd();
    // instruction-level receiver kernel (TM_CONV_SIMD=0 keeps the kernels before the explicit-SIMD change)
    const bool recv_ins = simd_on && conv_recv() && recv_ok;
    const bool gw_zero = !(recv_ins && recv_store);
    const RecvBlock* const rbk = rblk.data();
    const int32_t* const rbp = rb_ptr.data();
    const int32_t* const rbh = rb_hub.data();
    const int32_t* const rbq = rb_part.data();
    const int32_t* const rbi = rb_pid.data();
    const int64_t idim = ir_in.dim;
    // One pass: each paired edge e = (n <- s) hands n's task its reverse edge e' = (s <- n). Every output of e' comes
    // from the adjoint GO[s] of its receiver, and one sum per hub serves all three: dE/dY and dE/dr of e' (rows of
    // e', which only this task writes) and its sender term dE/dH[n] (n's own row, summed in row order). Edge e
    // itself is done in s's task, so the receiver kernel and the separate sender term (a second contraction against
    // another adjoint) go. Unpaired edges (senders that are another rank's ghosts) keep the receiver kernel here
    // and the residual sender pass below.
    const bool onepass = conv_onepass() && fuse && recv_ins && op_ok;
    // The kernels read the spline rows themselves where the tiled forward could
    int64_t n_out = 0;
    const int layout = R.R ? R.R->spline_layout(&n_out) : 0;
    const bool in_rows = conv_bwd_rows() && recv_ins && (onepass || !fuse) && Cn % (2 * TileY::W) == 0 &&
                         layout >= 1 && layout <= 4 && R.rcut <= R.R->cutoff() &&
                         (layout != 3 || ilv_aligned(*R.R));
    std::vector<int64_t> woff;
    if (in_rows)
      for (const Instr& I : ins) woff.push_back(R.R->spline_slot(I.w_off));

    // receiver pass: dE/dY and dE/dr per edge (and, fused, dE/dH of node n through the reverse edges)
    [[maybe_unused]] const int chunk = conv_chunk(N);
    TM_PC_REGION_BEGIN;
    TM_CONV_LOOP(n, N, chunk) {
      TM_PC_BEGIN;
      thread_local ScratchBuf w, dw, gw, Tb, gT, Tr, gacc, tmp;
      w.resize(size_t(wncol));
      dw.resize(size_t(wncol));
      gw.resize(size_t(wncol));
      Tb.resize(size_t(n_pairs_total));
      gT.resize(size_t(n_pairs_total));
      if (fuse) {
        Tr.resize(size_t(n_pairs_total));
        gacc.resize(size_t(idim));
        gacc.zero(size_t(idim));
        tmp.resize(size_t(Cn));
      }
      constexpr int kAt = 16;  // the table rows of so many edges at once
      RowEdge at[kAt];
      const void* rows[kAt];
      int64_t ids[kAt], known = g.row_ptr[n];
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        if (!R.active(g, e)) continue;
        TM_PC(Recv);
        const bool fuse_e = fuse && (!resid || rv[size_t(e)] >= 0);  // this edge has a reverse edge
#if defined(__GNUC__) || defined(__clang__)
        // The reverse edges' rows of Y, dE/dY and dE/dr lie scattered over arrays that a large system does not hold in
        // the L2 cache: fetch those of an edge a little ahead.
        constexpr int64_t kAhead = 4;
        if (onepass && e + kAhead < g.row_ptr[N]) {
          const int64_t q = rv[size_t(e + kAhead)];
          if (q >= 0) {
            __builtin_prefetch(Yv.data.data() + q * nY, 0, 3);
            __builtin_prefetch(Yv.grad.data() + q * nY, 1, 3);
            __builtin_prefetch(gr + q, 1, 3);
          }
        }
#endif
        if (in_rows) {
          if (e >= known) {
            const int m = int(std::min<int64_t>(kAt, g.row_ptr[n + 1] - e));
            for (int i = 0; i < m; ++i) ids[i] = e + i;
            R.R->spline_rows(g, ids, m, rows, at[0].t, kEdgeStride<RowEdge>, &at[0].inv_h);
            known = e + m;
          }
          const int i = int(e - ids[0]);
          RowEdge& a = at[i];
          a.plain = layout == 2;
          a.n_out = n_out;
          a.row = rows[i];
          const int64_t s = g.sender[e];
          a.e = fuse_e ? rv[size_t(e)] : e;  // e' = (s <- n), as onepass_edge below
          a.s = fuse_e ? n : s;
          edge_backward(a, woff.data(), layout == 4, N, fuse_e ? s : n, H, {const_cast<real*>(GO), N, 0}, Yv.data.data(),
                        Yv.grad.data(), nY, Tb.p, gT.p, fuse_e ? gacc.p : nullptr, gr);
          TM_PC(Recv);
          continue;
        }
        const real* dwp = nullptr;
        const real* const wp = R.row_d(g, e, w.p, dw.p, &dwp);
        if (gw_zero) gw.zero(size_t(wncol));
        TM_PC(Spline);
        if (onepass && fuse_e) {  // e' = (s <- n): its dE/dY, dE/dr and its sender term dE/dH[n], from GO[s]
          onepass_edge(R, g, n, g.sender[e], rv[size_t(e)], H, GO, Yv.data.data(), Yv.grad.data(), nY, wp, dwp, gw.p,
                       Tr.p, gT.p, gacc.p, gr, gw_set, Cn);
          TM_PC(Recv);  // (dE/dr of e2 included)
          continue;
        }
        const real* Y = Yv.data.data() + e * nY;
        real* gY = Yv.grad.data() + e * nY;
        const int64_t s = g.sender[e];
        for (size_t ii = 0; ii < ins.size(); ++ii) {
          const Instr& I = ins[ii];
          const auto& Bi = ir_in.b[I.in_block];
          const auto& Bo = ir_out.b[I.out_block];
          const real* hb = H + N * Bi.off + s * I.d1 * Cn;
          const real* gob = GO + N * Bo.off + n * I.d2 * Cn;
          const real* __restrict wb = wp + (I.w_off - wcol0);
          real* __restrict gwb = gw.p + (I.w_off - wcol0);
          real* T = Tb.p + t_off[ii];
          real* gt = gT.p + t_off[ii];
          pair_T(I, Y, T);
          if (recv_ins)
            for (int32_t bi = rbp[ii]; bi < rbp[ii + 1]; ++bi) {
              const RecvBlock& B = rbk[bi];
              B.fn(B.by_m1 ? hb : gob, B.by_m1 ? gob : hb, rbh + B.hub_off, rbq + B.pair_off, rbi + B.pair_off, T,
                   wb, gwb, gt, Cn);
            }
          const int ng = recv_ins ? 0 : int(I.grp_M.size());
          for (int gi = 0; gi < ng; ++gi) {
            const real* __restrict go = gob + int64_t(I.grp_M[gi]) * Cn;
            const int p0 = I.grp_p[gi], np = I.grp_p[gi + 1] - p0;
            const real* hp[8];
            real tp[8];
            const int nn = np < 8 ? np : 8;
            for (int q = 0; q < nn; ++q) {
              hp[q] = hb + I.pm1[p0 + q] * Cn;
              tp[q] = T[p0 + q];
            }
            switch (np) {
              case 1: recv_group<1>(go, hp, tp, wb, gwb, gt + p0, Cn, simd_on); break;
              case 2: recv_group<2>(go, hp, tp, wb, gwb, gt + p0, Cn, simd_on); break;
              case 3: recv_group<3>(go, hp, tp, wb, gwb, gt + p0, Cn, simd_on); break;
              case 4: recv_group<4>(go, hp, tp, wb, gwb, gt + p0, Cn, simd_on); break;
              case 5: recv_group<5>(go, hp, tp, wb, gwb, gt + p0, Cn, simd_on); break;
              case 6: recv_group<6>(go, hp, tp, wb, gwb, gt + p0, Cn, simd_on); break;
              case 7: recv_group<7>(go, hp, tp, wb, gwb, gt + p0, Cn, simd_on); break;
              case 8: recv_group<8>(go, hp, tp, wb, gwb, gt + p0, Cn, simd_on); break;
              default:
                for (int q = 0; q < np; ++q) {
                  const real* h1p = hb + I.pm1[p0 + q] * Cn;
                  const real t1p = T[p0 + q];
                  recv_group<1>(go, &h1p, &t1p, wb, gwb, gt + p0 + q, Cn, simd_on);
                }
            }
          }
          TM_PC(Recv);
          const int npair = int(I.pM.size());
          for (int pi = 0; pi < npair; ++pi) {
            const real gp = gt[pi];
            for (int k = I.pair_k[pi]; k < I.pair_k[pi + 1]; ++k)
              gY[I.sh_off + I.tm2[k]] += I.tcg[k] * gp;
          }
          TM_PC(Scatter);
          if (fuse_e) {  // reverse edge n -> s: same weights, its own harmonics, dE/dout of s
            const real* Tq = T;  // even l by parity: the reverse edge's T is the edge's T
            if (!par) {
              real* t = Tr.p + t_off[ii];
              pair_T(I, Yv.data.data() + rv[size_t(e)] * nY, t);
              Tq = t;
            } else if (sh_par[ii] < 0) {  // odd l: 0 - T (+0 stays +0)
              real* t = Tr.p + t_off[ii];
              const int npr = int(I.pM.size());
              for (int p = 0; p < npr; ++p) t[p] = real(0) - T[p];
              Tq = t;
            }
            send_instr<CC>(I, Tq, GO + N * Bo.off + s * I.d2 * Cn, wb, gacc.p + Bi.off, tmp.p, Cn);
            TM_PC(Sender);
          }
        }
        R.add_grad(e, gw.p, dwp, gr, gw_set);
        TM_PC(Spline);
      }
      if (fuse)
        for (size_t b = 0; b < ir_in.b.size(); ++b) {
          const auto& Bi = ir_in.b[b];
          const int64_t w_ = ir_in.block_dim(int(b));
          real* dst = GHf + N * Bi.off + n * w_;
          const real* src = gacc.p + Bi.off;
          if (setf)
            std::memcpy(dst, src, size_t(w_) * sizeof(real));
          else
            for (int64_t k = 0; k < w_; ++k) dst[k] += src[k];
        }
      TM_PC(Sender);
    }
    TM_PC_REGION_END(false);
    if (fuse && !resid) return;

    // sender pass: dE/dH (gathers over edges grouped by sender; deterministic). After a partial fusion it
    // is the residual pass: only the senders with unpaired edges, over those edges, added to the rows the fused
    // pass has written (so the order of a row's sum is fixed: its paired edges, then its unpaired ones).
    if (!Hv.needs_grad) return;
    real* GH = Hv.grad.data();
    // blocked exact weights are taken in blocks of the sender's whole edge list (g.send_edges), also in the
    // residual pass, which visits only some of a sender's edges: a row's value depends on the graph alone
    const WeightSource::SenderOrder by_sender(R.R);
    const bool set = setf && !resid;  // every sender row is written
    const int64_t n_send = resid ? int64_t(part->nodes.size()) : N;
    const int64_t* const snd = resid ? part->nodes.data() : nullptr;
    const int64_t* const sptr = resid ? part->ptr.data() : g.send_ptr.data();
    const int64_t* const sedg = resid ? part->edges.data() : g.send_edges.data();
    TM_PC_REGION_BEGIN;
    TM_CONV_LOOP(k, n_send, chunk) {
      TM_PC_BEGIN;
      const int64_t s = snd ? snd[k] : k;
      thread_local ScratchBuf w, gacc, Tb, tmp;
      w.resize(size_t(wncol));
      gacc.resize(size_t(idim));
      gacc.zero(size_t(idim));
      Tb.resize(size_t(n_pairs_total));
      tmp.resize(size_t(Cn));
      for (int64_t q0 = sptr[k]; q0 < sptr[k + 1]; ++q0) {
        const int64_t e = sedg[q0];
        const int64_t n = g.receiver[e];
        if (!R.active(g, e)) continue;
        TM_PC(Sender);
        const real* const wp = R.row(g, e, w.p);
        TM_PC(Spline);
        const real* Y = Yv.data.data() + e * nY;
        for (size_t ii = 0; ii < ins.size(); ++ii) {
          const Instr& I = ins[ii];
          const auto& Bi = ir_in.b[I.in_block];
          const auto& Bo = ir_out.b[I.out_block];
          const real* gob = GO + N * Bo.off + n * I.d2 * Cn;
          const real* __restrict wb = wp + (I.w_off - wcol0);
          real* T = Tb.p + t_off[ii];
          pair_T(I, Y, T);
          send_instr<CC>(I, T, gob, wb, gacc.p + Bi.off, tmp.p, Cn);
        }
      }
      for (size_t b = 0; b < ir_in.b.size(); ++b) {
        const auto& Bi = ir_in.b[b];
        const int64_t w_ = ir_in.block_dim(int(b));
        real* dst = GH + N * Bi.off + s * w_;
        const real* src = gacc.p + Bi.off;
        if (set)
          std::memcpy(dst, src, size_t(w_) * sizeof(real));
        else
          for (int64_t k = 0; k < w_; ++k) dst[k] += src[k];
      }
      TM_PC(Sender);
    }
    TM_PC_REGION_END(false);
  }
};

TM_PREC_END

}  // namespace turbomace
