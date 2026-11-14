#pragma once
// The present per-edge forward kernel of the CPU convolution, extracted from TurboMACE main c6f5b6b for the
// stand-alone benchmark of issue #316. Everything below the helpers is copied from the engine without changes to
// the code of the loops:
//   cpp/src/cpu/simd.hpp        Vec, load, store, splat, zero
//   cpp/src/cpu/conv_host.hpp   bcast, in_reg, ScratchBuf, fwd_block, fwd_block_fn, Instr, the instruction setup of
//                               ConvOp's constructor, ConvOp::plan_fwd, ConvOp::pair_T; for the sender experiment
//                               send_group and ConvOp::send_instr
//   cpp/src/cpu/radial_host.hpp the two loops of RadialOp::spline_eval
// The engine's Params, Irreps::from and the per-op virtual interface are replaced by the small readers at the end.
// Precision: double, or float with -DTM_CPU_F32 (the engine compiles every CPU source twice the same way).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef TM_SIMD_BYTES
#define TM_SIMD_BYTES 32
#endif

namespace tmx {

#ifdef TM_CPU_F32
using real = float;
#else
using real = double;
#endif

// ------------------------------------------------------------------ cpp/src/cpu/simd.hpp
namespace simd {
template <class T>
struct Vec;
template <>
struct Vec<float> {
  typedef float v __attribute__((vector_size(TM_SIMD_BYTES)));
  typedef float vu __attribute__((vector_size(TM_SIMD_BYTES), aligned(4), may_alias));
  static constexpr int W = TM_SIMD_BYTES / 4;
};
template <>
struct Vec<double> {
  typedef double v __attribute__((vector_size(TM_SIMD_BYTES)));
  typedef double vu __attribute__((vector_size(TM_SIMD_BYTES), aligned(8), may_alias));
  static constexpr int W = TM_SIMD_BYTES / 8;
};

template <class T>
inline typename Vec<T>::v load(const T* p) {
  return *reinterpret_cast<const typename Vec<T>::vu*>(p);
}
template <class T>
inline void store(T* p, typename Vec<T>::v x) {
  *reinterpret_cast<typename Vec<T>::vu*>(p) = x;
}
template <class T>
inline typename Vec<T>::v splat(T x) {
  typename Vec<T>::v r;
  for (int i = 0; i < Vec<T>::W; ++i) r[i] = x;
  return r;
}
template <class T>
inline typename Vec<T>::v zero() {
  return splat<T>(T(0));
}
// ---------------------------------------------------------------- cpp/src/cpu/conv_host.hpp (helpers)
template <class T>
__attribute__((always_inline)) inline typename Vec<T>::v bcast(T x) {
#if TM_SIMD_BYTES == 32
  if constexpr (sizeof(T) == 4) {
    typename Vec<T>::v r = {x, x, x, x, x, x, x, x};
    return r;
  } else {
    typename Vec<T>::v r = {x, x, x, x};
    return r;
  }
#else
  return splat<T>(x);
#endif
}
template <class Vv>
__attribute__((always_inline)) inline Vv in_reg(Vv x) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__AVX__)
  __asm__("" : "+v"(x));
#endif
  return x;
}
}  // namespace simd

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

// Explicit-SIMD conv kernels: on by default in the engine (TM_CONV_SIMD=0 selects the older loops, not copied)
inline bool conv_simd() { return true; }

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

constexpr int kRecvMaxPairs = 10;    // pairs (accumulators) of a block
constexpr int kRecvMaxPartners = 8;  // partners of one hub in a block

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#define TM_CONV_FWD_UNROLL _Pragma("GCC unroll 16")
#else
#define TM_CONV_FWD_UNROLL
#endif

// One block of an instruction's forward work, the channel chunk (one vector) outermost: the weights are loaded
// once per chunk, the weighted inputs x = h * w are formed in registers (never written to scratch), and each
// accumulator row is loaded and stored once per chunk. NH hubs with NP partners each.
//  MODE kFwdByM: hubs are output components (rows of the accumulator ab), partners input components (rows of hb):
//    a[M] += t0 x0 + t1 x1 + t2 x2       NP <= 3: the sum of the previous loops, in the same order
//    a[M] += t_i x_i, i = 0, 1, ...      NP >= 4: one term at a time, as the previous loop over the pairs
//  so results are bit-identical to the previous loops. An input row used by several hubs is weighted once per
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
        if constexpr (NP <= 3) {
          vec s = tv[h * NP] * xs[0];
          TM_CONV_FWD_UNROLL
          for (int i = 1; i < NP; ++i) s = s + tv[h * NP + i] * xs[i];
          a = a + s;
        } else {
          TM_CONV_FWD_UNROLL
          for (int i = 0; i < NP; ++i) a = a + tv[h * NP + i] * xs[i];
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
          simd::store(p, simd::load(p) + tv[h * NP + i] * xv);
        }
      } else {
        real* p = const_cast<real*>(x[h]) + o;
        vec a = simd::load(p);
        if constexpr (NP <= 3) {
          vec s = tv[h * NP] * (simd::load(y[h * NP] + o) * wv);
          TM_CONV_FWD_UNROLL
          for (int i = 1; i < NP; ++i) s = s + tv[h * NP + i] * (simd::load(y[h * NP + i] + o) * wv);
          a = a + s;
        } else {
          TM_CONV_FWD_UNROLL
          for (int i = 0; i < NP; ++i) a = a + tv[h * NP + i] * (simd::load(y[h * NP + i] + o) * wv);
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
          *p = *p + ts[h * NP + i] * xu;
        }
      } else {
        real* p = const_cast<real*>(x[h]) + u;
        real a = *p;
        if constexpr (NP <= 3) {
          real s = ts[h * NP] * (y[h * NP][u] * wu);
          TM_CONV_FWD_UNROLL
          for (int i = 1; i < NP; ++i) s = s + ts[h * NP + i] * (y[h * NP + i][u] * wu);
          a = a + s;
        } else {
          TM_CONV_FWD_UNROLL
          for (int i = 0; i < NP; ++i) a = a + ts[h * NP + i] * (y[h * NP + i][u] * wu);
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

struct Instr {
  int in_block, out_block, sh_off;
  int64_t w_off;  // column in the radial function
  // entries sorted by m1: (M, m1, m2, cg); also read by the CUDA backend
  std::vector<int32_t> M, m1, m2;
  std::vector<real> cg;
  std::vector<int32_t> m1_ptr;  // entries for m1 = k are [m1_ptr[k], m1_ptr[k+1])

  // CPU schedule. Pair p = (pM[p], pm1[p]) owns the triples [pair_k[p], pair_k[p+1]) of
  // (tm2, tcg); T[p] = sum_k tcg[k] * Y[sh_off + tm2[k]].
  int d1 = 0, d2 = 0;
  std::vector<int32_t> pM, pm1, pair_k, tm2;
  std::vector<real> tcg;
  std::vector<int32_t> grp_M, grp_p;  // pairs [grp_p[g], grp_p[g+1]) share output component grp_M[g]
  std::vector<int32_t> mm_ptr, mm_pairs;  // pair ids with input component m1: mm_pairs[mm_ptr[m1]..)
};

// engine.hpp's Irreps, with from() written out
struct Irreps {
  struct Block {
    int mul, l, p;
    int64_t off;  // per-node offset of this block
  };
  std::vector<Block> b;
  int64_t dim = 0;  // per-node dimension
  static Irreps from(const std::vector<int64_t>& flat) {
    Irreps r;
    for (size_t i = 0; i + 2 < flat.size(); i += 3) {
      r.b.push_back({int(flat[i]), int(flat[i + 1]), int(flat[i + 2]), r.dim});
      r.dim += flat[i] * (2 * flat[i + 1] + 1);
    }
    return r;
  }
  int64_t block_dim(int i) const { return int64_t(2 * b[i].l + 1) * b[i].mul; }
};

// What dump_layer.py wrote: the conv op's parameters as ConvOp's constructor reads them from Params
struct ConvParams {
  std::vector<int64_t> irreps_in, irreps_out, instructions;  // flat triples; (in_block, out_block, sh_off, w_off)
  std::vector<std::vector<int64_t>> cg_idx;                  // per instruction: (M, m1, m2) triples
  std::vector<std::vector<double>> cg_val;
  static ConvParams read(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    ConvParams p;
    std::string line, key;
    int64_t C = 0, n = 0;
    auto next = [&]() -> std::istringstream {
      while (std::getline(f, line))
        if (!line.empty() && line[0] != '#') return std::istringstream(line);
      throw std::runtime_error("unexpected end of " + path);
    };
    next() >> key >> C;
    for (std::vector<int64_t>* ir : {&p.irreps_in, &p.irreps_out}) {
      next() >> key >> n;
      for (int64_t i = 0; i < n; ++i) {
        int64_t mul, l, par;
        next() >> mul >> l >> par;
        ir->insert(ir->end(), {mul, l, par});
      }
    }
    next() >> key >> n;
    for (int64_t k = 0; k < n; ++k) {
      int64_t ib, ob, so, wo, ncg;
      next() >> key >> ib >> ob >> so >> wo >> ncg;
      p.instructions.insert(p.instructions.end(), {ib, ob, so, wo});
      p.cg_idx.emplace_back();
      p.cg_val.emplace_back();
      for (int64_t q = 0; q < ncg; ++q) {
        int64_t M, m1, m2;
        double v;
        next() >> M >> m1 >> m2 >> v;
        p.cg_idx.back().insert(p.cg_idx.back().end(), {M, m1, m2});
        p.cg_val.back().push_back(v);
      }
    }
    return p;
  }
};

// The forward-pass part of ConvOp (conv_host.hpp): constructor and plan_fwd, code unchanged
struct ConvOp {
  Irreps ir_in, ir_out;
  std::vector<Instr> ins;
  int64_t C = 0;
  int64_t wcol0 = 0, wncol = 0;
  int max_d1 = 1;
  int64_t n_pairs_total = 0;
  std::vector<int64_t> t_off;  // offset of each instruction's pairs in the per-edge T buffer

  ConvOp(const ConvParams& p) {
    ir_in = Irreps::from(p.irreps_in);
    ir_out = Irreps::from(p.irreps_out);
    const auto& in4 = p.instructions;  // in_block, out_block, sh_off, w_off
    int64_t lo = INT64_MAX, hi = 0;
    for (size_t k = 0; k < in4.size() / 4; ++k) {
      Instr I;
      I.in_block = int(in4[4 * k]);
      I.out_block = int(in4[4 * k + 1]);
      I.sh_off = int(in4[4 * k + 2]);
      I.w_off = in4[4 * k + 3];
      const auto& idx = p.cg_idx[k];
      const auto& val = p.cg_val[k];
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
      C = ir_in.b[I.in_block].mul;
      lo = std::min(lo, I.w_off);
      hi = std::max(hi, I.w_off + C);
      ins.push_back(std::move(I));
    }
    wcol0 = lo;
    wncol = hi - lo;
    plan_fwd();
  }

  // Blocks of the instruction-level forward kernel (fwd_block, #288; CPU schedule, built once per op).
  struct FwdBlock {
    FwdFn fn;
    int32_t hub_off, pair_off;  // into fb_hub; into fb_part and fb_pid
    int nh, np, mode;           // (benchmark only: the block's shape, for the printed plan)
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
          B.nh = nh;
          B.np = np;
          B.mode = mode;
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

  static inline void pair_T(const Instr& I, const real* Y, real* T) {
    const int np = int(I.pM.size());
    for (int p = 0; p < np; ++p) {
      real t = 0;
      for (int k = I.pair_k[p]; k < I.pair_k[p + 1]; ++k) t += I.tcg[k] * Y[I.sh_off + I.tm2[k]];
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
          for (int64_t u = 0; u < Cn; ++u) tp[u] += tq * gq[u];
        }
        for (int64_t u = 0; u < Cn; ++u) gm[u] += wb[u] * tp[u];
      }
    }
  }
};

// The two loops of RadialOp::spline_eval (radial_host.hpp) for one table row: `table_row` is the row's first
// element (table.data() + (base + i) * 4 * n_out), t the fraction inside the interval. The engine reaches these
// loops through a virtual call per edge (WeightSource::get -> RadialFn::eval), so the conv loop cannot specialise
// them either: kept out of line here.
template <class O>
__attribute__((noinline)) void spline_row_eval(const real* table_row, int64_t n_out, O t, O ih, int64_t col0,
                                               int64_t ncol, O* out, O* dout) {
  const real* T = table_row + col0;
  const real* A = T;
  const real* B = T + n_out;
  const real* C = T + 2 * n_out;
  const real* D = T + 3 * n_out;
  for (int64_t c = 0; c < ncol; ++c) out[c] = A[c] + t * (B[c] + t * (C[c] + t * D[c]));
  if (dout)
    for (int64_t c = 0; c < ncol; ++c) dout[c] = (B[c] + t * (2 * C[c] + 3 * t * D[c])) * ih;
}

}  // namespace tmx
