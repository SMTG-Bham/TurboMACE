#pragma once
// Symmetric contraction as a sparse polynomial program per element.
//
// For each output block (irrep L) and element z:
//   out[M][u] = sum_{(M, mono) pairs} coef_z[pair][u] * prod_{i in mono} x[i][u]
// Monomials are built from a parent (one fewer factor) times one component,
// shared across all outputs; the backward pass is one reverse sweep.
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <map>

#include "ops_common.hpp"
#include "simd.hpp"

namespace turbomace {


TM_PREC_BEGIN
struct Block {
  int L = 0;
  int64_t n_mono = 0;
  std::vector<int32_t> parent, last;   // per monomial; parent -1 = constant 1
  // sparse U entries (M, mono, k, val) and weights W [n_el, K, C]
  std::vector<int32_t> uM, umono, uk;
  std::vector<double> uval;  // host tables stay float64 in every build
  std::vector<double> W;
  int64_t K = 0;
  // prepared: unique (M, mono) pairs sorted by mono; coef per present element
  std::vector<int32_t> pM, pmono;
  std::vector<real> coef;  // [n_present, n_pairs, C]
  // channel-chunked CPU kernels (#23): pairs grouped by output component M (q order kept within M),
  // and the pair range of each monomial (pairs are sorted by monomial)
  std::vector<int32_t> fM_off, fM_q;  // [d + 1], [n_pairs]
  std::vector<int32_t> mono_poff;     // [n_mono + 1]
};

// Channel chunk of the CPU symmetric contraction (TM_SYMCON_CHUNK, #23): every node is processed in chunks of
// W channels so that its monomial values (and gradients) stay in L1 (the whole-row walk keeps n_mono x C values,
// 213 KB in fp32 for a 128-channel L=1 block, in L2). 0 = whole rows (the previous kernel), else 8/16/32.
constexpr int kWalkMaxDepth = 8;  // CPU walk recursion depth (correlation order); deeper models use the row kernels
inline bool symcon_dfs_env() {
  const char* e = std::getenv("TM_SYMCON_DFS");
  return !(e && std::string(e) == "0");
}
inline int symcon_nodes_env() {  // TM_SYMCON_NODES: same-element rows per CPU walk (1 or 2)
  static const int v = [] {
    const char* e = std::getenv("TM_SYMCON_NODES");
    return e && *e ? std::atoi(e) : 1;
  }();
  return v;
}
inline int symcon_chunk_env() {
  const char* e = std::getenv("TM_SYMCON_CHUNK");
  if (!e || !*e) return -1;  // default
  return std::atoi(e);
}

struct SymconOp : Op {
  Irreps ir_in, ir_out;
  std::vector<Block> blocks;
  int64_t C = 0, n_comp = 0;
  bool agnostic = false;
  int n_el_model = 0;
  std::vector<int32_t> el_slot;  // model element -> slot in coef tables
  int n_slots = 0;
  std::vector<int32_t> comp_block, comp_m;  // component i -> (input block, m)
  // Depth-first walk (#23, TM_SYMCON_DFS): the union of every block's monomials as one forest (a monomial's parent
  // is its prefix, children ordered by their last component), flattened in preorder. Node i's subtree is
  // [i, end); its pairs [pb, pe) are (output slot = slot_base[block] + M, block, coefficient row q of the block,
  // row qg of the concatenated table coef_all). Used by the CPU kernels and the CUDA ones.
  struct WalkNode {
    int32_t last, depth, pb, pe, end;
  };
  struct WalkPair {
    int32_t slot, blk, q, qg;
  };
  std::vector<WalkNode> walk;
  std::vector<WalkPair> wpairs;
  std::vector<int32_t> slot_base;  // first output slot of each block
  int n_out = 0, max_depth = 0;
  int64_t P_total = 0;
  std::vector<real> coef_all;  // [n_slots][P_total][C] (CPU walk only)

  SymconOp(const Params& p) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    agnostic = p.i("agnostic") != 0;
    C = ir_in.b[0].mul;
    for (size_t b = 0; b < ir_in.b.size(); ++b)
      for (int m = 0; m < 2 * ir_in.b[b].l + 1; ++m) {
        comp_block.push_back(int32_t(b));
        comp_m.push_back(m);
      }
    n_comp = int64_t(comp_block.size());
    for (size_t b = 0; b < ir_out.b.size(); ++b) {
      Block B;
      B.L = ir_out.b[b].l;
      const std::string s = std::to_string(b);
      const auto& mono = p.ints("mono" + s);
      const auto& msh = p.shape.at("mono" + s);
      B.n_mono = msh[0];
      const int64_t deg = msh[1];
      // map monomial tuples -> index to find parents
      std::map<std::vector<int32_t>, int32_t> idx;
      for (int64_t i = 0; i < B.n_mono; ++i) {
        std::vector<int32_t> t;
        for (int64_t d = 0; d < deg; ++d)
          if (mono[i * deg + d] >= 0) t.push_back(int32_t(mono[i * deg + d]));
        idx[t] = int32_t(i);
      }
      B.parent.resize(B.n_mono);
      B.last.resize(B.n_mono);
      for (auto& [t, i] : idx) {
        std::vector<int32_t> par(t.begin(), t.end() - 1);
        B.last[i] = t.back();
        if (par.empty()) {
          B.parent[i] = -1;
        } else {
          auto it = idx.find(par);
          if (it == idx.end()) throw std::runtime_error("symcon: missing parent monomial");
          if (it->second >= i) throw std::runtime_error("symcon: monomials not topological");
          B.parent[i] = it->second;
        }
      }
      const auto& u = p.ints("uidx" + s);
      for (size_t q = 0; q < u.size() / 3; ++q) {
        B.uM.push_back(int32_t(u[3 * q]));
        B.umono.push_back(int32_t(u[3 * q + 1]));
        B.uk.push_back(int32_t(u[3 * q + 2]));
      }
      B.uval = p.reals("uval" + s);
      B.W = p.reals("w" + s);
      const auto& wsh = p.shape.at("w" + s);
      n_el_model = int(wsh[0]);
      B.K = wsh[1];
      if (wsh[2] != C) throw std::runtime_error("symcon: channel mismatch");
      blocks.push_back(std::move(B));
    }
    build_walk();
  }

  void build_walk() {
    struct TNode {
      int32_t last = -1, depth = 0;
      std::map<int32_t, int32_t> kids;
      std::vector<WalkPair> pairs;
    };
    std::vector<TNode> t;
    std::map<int32_t, int32_t> roots;
    slot_base.clear();
    n_out = 0;
    P_total = 0;
    for (const auto& B : blocks) {
      slot_base.push_back(n_out);
      n_out += 2 * B.L + 1;
    }
    for (size_t b = 0; b < blocks.size(); ++b) {
      const Block& B = blocks[b];
      // pairs of this block: unique (M, mono) sorted by mono then M, as prepare_coefs orders them
      std::map<std::pair<int32_t, int32_t>, int32_t> pid;
      for (size_t q = 0; q < B.uM.size(); ++q) pid[{B.umono[q], B.uM[q]}] = 0;
      std::vector<int32_t> id(size_t(B.n_mono));
      for (int64_t i = 0; i < B.n_mono; ++i) {  // parents come first (topological order)
        const int32_t par = B.parent[size_t(i)] < 0 ? -1 : id[size_t(B.parent[size_t(i)])];
        auto& kids = par < 0 ? roots : t[size_t(par)].kids;
        auto it = kids.find(B.last[size_t(i)]);
        int32_t node;
        if (it == kids.end()) {
          node = int32_t(t.size());
          kids.emplace(B.last[size_t(i)], node);  // before push_back, which may move the parent's map
          TNode nd;
          nd.last = B.last[size_t(i)];
          nd.depth = par < 0 ? 0 : t[size_t(par)].depth + 1;
          t.push_back(std::move(nd));
        } else {
          node = it->second;
        }
        id[size_t(i)] = node;
      }
      int32_t q = 0;
      for (const auto& [k, v] : pid) {
        (void)v;
        t[size_t(id[size_t(k.first)])].pairs.push_back({slot_base[b] + k.second, int32_t(b), q, int32_t(P_total + q)});
        ++q;
      }
      P_total += q;
    }
    walk.clear();
    wpairs.clear();
    max_depth = 0;
    // preorder with subtree ends: explicit stack of (node, walk index or -1 before entry)
    std::vector<std::pair<int32_t, int32_t>> st;
    for (auto it = roots.rbegin(); it != roots.rend(); ++it) st.push_back({it->second, -1});
    while (!st.empty()) {
      auto [ni, wi] = st.back();
      st.pop_back();
      if (wi >= 0) {  // subtree done
        walk[size_t(wi)].end = int32_t(walk.size());
        continue;
      }
      const TNode& nd = t[size_t(ni)];
      WalkNode w{nd.last, nd.depth, int32_t(wpairs.size()), 0, 0};
      for (const auto& pr : nd.pairs) wpairs.push_back(pr);
      w.pe = int32_t(wpairs.size());
      st.push_back({ni, int32_t(walk.size())});
      walk.push_back(w);
      max_depth = std::max(max_depth, nd.depth + 1);
      for (auto it = nd.kids.rbegin(); it != nd.kids.rend(); ++it) st.push_back({it->second, -1});
    }
  }

  std::string name() const override { return "symcon"; }
  bool may_overwrite(int q) const override { return q == 0; }  // every component of every row
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = ir_out;
  }

  void prepare(Engine& eng, const Graph&) override { prepare_coefs(eng.n_elements, eng.present); }

  // per-element coefficient tables for the present elements (host)
  void prepare_coefs(int n_elements, const std::vector<int32_t>& present) {
    std::vector<int32_t> els = agnostic ? std::vector<int32_t>{0} : present;
    n_slots = int(els.size());
    el_slot.assign(std::max(n_el_model, n_elements), -1);
    for (size_t i = 0; i < els.size(); ++i) el_slot[els[i]] = int32_t(i);
    for (Block& B : blocks) {
      // unique (M, mono) pairs, ordered by mono then M
      std::map<std::pair<int32_t, int32_t>, int32_t> pid;
      for (size_t q = 0; q < B.uval.size(); ++q) pid[{B.umono[q], B.uM[q]}] = 0;
      B.pM.clear();
      B.pmono.clear();
      for (auto& [k, v] : pid) {
        v = int32_t(B.pM.size());
        B.pmono.push_back(k.first);
        B.pM.push_back(k.second);
      }
      const int64_t P = int64_t(B.pM.size());
      const int dd = 2 * B.L + 1;
      B.fM_off.assign(size_t(dd + 1), 0);
      for (int64_t q = 0; q < P; ++q) ++B.fM_off[size_t(B.pM[q] + 1)];
      for (int m = 0; m < dd; ++m) B.fM_off[size_t(m + 1)] += B.fM_off[size_t(m)];
      B.fM_q.assign(size_t(P), 0);
      {
        std::vector<int32_t> fill(B.fM_off.begin(), B.fM_off.end() - 1);
        for (int64_t q = 0; q < P; ++q) B.fM_q[size_t(fill[size_t(B.pM[q])]++)] = int32_t(q);
      }
      B.mono_poff.assign(size_t(B.n_mono + 1), 0);
      for (int64_t q = 0; q < P; ++q) ++B.mono_poff[size_t(B.pmono[q] + 1)];
      for (int64_t i = 0; i < B.n_mono; ++i) B.mono_poff[size_t(i + 1)] += B.mono_poff[size_t(i)];
      B.coef.assign(size_t(els.size() * P * C), real(0));
      std::vector<double> cf64(size_t(P * C));  // accumulate in float64, store in the feature type
      for (size_t ei = 0; ei < els.size(); ++ei) {
        std::fill(cf64.begin(), cf64.end(), 0.0);
        const double* W = B.W.data() + int64_t(els[ei]) * B.K * C;
        for (size_t q = 0; q < B.uval.size(); ++q) {
          const int32_t pi = pid[{B.umono[q], B.uM[q]}];
          const double v = B.uval[q];
          const double* w = W + int64_t(B.uk[q]) * C;
          for (int64_t u = 0; u < C; ++u) cf64[pi * C + u] += v * w[u];
        }
        real* cf = B.coef.data() + ei * P * C;
        for (size_t k = 0; k < cf64.size(); ++k) cf[k] = real(cf64[k]);
      }
    }
    // concatenated table of the CPU walk: [slot][P_total][C]
    coef_all.assign(size_t(n_slots * P_total * C), real(0));
    for (int sl = 0; sl < n_slots; ++sl) {
      int64_t base = 0;
      for (const Block& B : blocks) {
        const int64_t P = int64_t(B.pM.size());
        std::copy(B.coef.begin() + sl * P * C, B.coef.begin() + (sl + 1) * P * C,
                  coef_all.begin() + (sl * P_total + base) * C);
        base += P;
      }
    }
  }

  // gather x[i][u] of node n into X [n_comp][C]
  inline void gather(const real* in, int64_t N, int64_t n, real* X) const {
    for (int64_t i = 0; i < n_comp; ++i) {
      const auto& Bi = ir_in.b[comp_block[i]];
      const int64_t d = 2 * Bi.l + 1;
      std::memcpy(X + i * C, in + N * Bi.off + (n * d + comp_m[i]) * C, C * sizeof(real));
    }
  }

  static inline void monomials(const Block& B, const real* X, int64_t C, real* V) {
    for (int64_t i = 0; i < B.n_mono; ++i) {
      const real* x = X + int64_t(B.last[i]) * C;
      real* v = V + i * C;
      if (B.parent[i] < 0) {
        std::memcpy(v, x, C * sizeof(real));
      } else {
        const real* pv = V + int64_t(B.parent[i]) * C;
        for (int64_t u = 0; u < C; ++u) v[u] = pv[u] * x[u];
      }
    }
  }

  // ---- channel-chunked kernels (#23): one node, W channels at a time (see symcon_chunk_env)
  int chunk_w() const {
    static const int env = symcon_chunk_env();
    constexpr int VW = simd::Vec<real>::W;
    if (env < 0) {  // default 32 channels (single core, OMAT-0 / corr4: 16 and 8 are slower), else the widest
      for (int w : {32, 16, 8, 4})  // that divides C
        if (w % VW == 0 && C % w == 0) return w;
      return 0;
    }
    const int w = env;
    if (w <= 0 || w % VW || C % w || (w != 4 && w != 8 && w != 16 && w != 32 && w != 64)) return 0;
    return w;
  }

  template <int W>
  inline void gather_chunk(const real* in, int64_t N, int64_t n, int64_t u0, real* X) const {
    for (int64_t i = 0; i < n_comp; ++i) {
      const auto& Bi = ir_in.b[comp_block[i]];
      const int64_t d = 2 * Bi.l + 1;
      const real* s = in + N * Bi.off + (n * d + comp_m[i]) * C + u0;
      for (int u = 0; u < W; ++u) X[i * W + u] = s[u];
    }
  }
  template <int W>
  static inline void monomials_chunk(const Block& B, const real* X, real* V) {
    for (int64_t i = 0; i < B.n_mono; ++i) {
      const real* x = X + int64_t(B.last[i]) * W;
      real* v = V + i * W;
      if (B.parent[i] < 0) {
        for (int u = 0; u < W; ++u) v[u] = x[u];
      } else {
        const real* pv = V + int64_t(B.parent[i]) * W;
        for (int u = 0; u < W; ++u) v[u] = pv[u] * x[u];
      }
    }
  }

  template <int W>
  void forward_chunked(const Graph& g, const real* in_, real* O) const {
    using SV = simd::Vec<real>;
    constexpr int VW = SV::W, NV = W / VW > 0 ? W / VW : 1;
    if constexpr (W % VW != 0) return;  // chunk_w() only selects whole vectors
    const int64_t N = g.N;
    int64_t max_mono = 0;
    for (auto& B : blocks) max_mono = std::max(max_mono, B.n_mono);
    TM_PARALLEL_FOR_DYN
    for (int64_t n = 0; n < g.NA; ++n) {  // a domain's skipped ghost rows: not computed
      thread_local std::vector<real> Xs, Vs;
      Xs.resize(size_t(n_comp * W));
      Vs.resize(size_t(max_mono * W));
      real* X = Xs.data();
      real* V = Vs.data();
      const int slot = el_slot[agnostic ? 0 : g.species[n]];
      for (int64_t u0 = 0; u0 < C; u0 += W) {
        gather_chunk<W>(in_, N, n, u0, X);
        for (size_t b = 0; b < blocks.size(); ++b) {
          const Block& B = blocks[b];
          monomials_chunk<W>(B, X, V);
          const auto& Bo = ir_out.b[b];
          const int64_t d = 2 * B.L + 1;
          real* o = O + N * Bo.off + n * d * C + u0;
          const int64_t P = int64_t(B.pM.size());
          const real* cf = B.coef.data() + int64_t(slot) * P * C + u0;
          for (int64_t M = 0; M < d; ++M) {
            typename SV::v a[NV];
            for (int k = 0; k < NV; ++k) a[k] = simd::zero<real>();
            for (int32_t t = B.fM_off[size_t(M)]; t < B.fM_off[size_t(M + 1)]; ++t) {
              const int32_t q = B.fM_q[size_t(t)];
              const real* c = cf + int64_t(q) * C;
              const real* v = V + int64_t(B.pmono[size_t(q)]) * W;
              for (int k = 0; k < NV; ++k) a[k] += simd::load(c + k * VW) * simd::load(v + k * VW);
            }
            for (int k = 0; k < NV; ++k) simd::store(o + M * C + k * VW, a[k]);
          }
        }
      }
    }
  }

  template <int W>
  void backward_chunked(const Graph& g, const real* in_, const real* GO, real* GX, bool set) const {
    using SV = simd::Vec<real>;
    constexpr int VW = SV::W, NV = W / VW > 0 ? W / VW : 1;
    if constexpr (W % VW != 0) return;  // chunk_w() only selects whole vectors
    const int64_t N = g.N;
    int64_t max_mono = 0;
    for (auto& B : blocks) max_mono = std::max(max_mono, B.n_mono);
    TM_PARALLEL_FOR_DYN
    for (int64_t n = 0; n < g.NA; ++n) {  // a domain's skipped ghost rows: not computed
      thread_local std::vector<real> Xs, Vs, GVs, GXs;
      Xs.resize(size_t(n_comp * W));
      Vs.resize(size_t(max_mono * W));
      GVs.resize(size_t(max_mono * W));
      GXs.resize(size_t(n_comp * W));
      real* X = Xs.data();
      real* V = Vs.data();
      real* GV = GVs.data();
      real* GXl = GXs.data();
      const int slot = el_slot[agnostic ? 0 : g.species[n]];
      for (int64_t u0 = 0; u0 < C; u0 += W) {
        gather_chunk<W>(in_, N, n, u0, X);
        std::fill(GXl, GXl + n_comp * W, real(0));
        for (size_t b = 0; b < blocks.size(); ++b) {
          const Block& B = blocks[b];
          monomials_chunk<W>(B, X, V);
          const auto& Bo = ir_out.b[b];
          const int64_t d = 2 * B.L + 1;
          const real* go = GO + N * Bo.off + n * d * C + u0;
          const int64_t P = int64_t(B.pM.size());
          const real* cf = B.coef.data() + int64_t(slot) * P * C + u0;
          // dE/dV of every monomial from its pairs (pairs are sorted by monomial, then M)
          for (int64_t i = 0; i < B.n_mono; ++i) {
            typename SV::v a[NV];
            for (int k = 0; k < NV; ++k) a[k] = simd::zero<real>();
            for (int32_t q = B.mono_poff[size_t(i)]; q < B.mono_poff[size_t(i + 1)]; ++q) {
              const real* c = cf + int64_t(q) * C;
              const real* gm = go + int64_t(B.pM[size_t(q)]) * C;
              for (int k = 0; k < NV; ++k) a[k] += simd::load(c + k * VW) * simd::load(gm + k * VW);
            }
            for (int k = 0; k < NV; ++k) simd::store(GV + i * W + k * VW, a[k]);
          }
          for (int64_t i = B.n_mono - 1; i >= 0; --i) {
            const real* gv = GV + i * W;
            real* gx = GXl + int64_t(B.last[i]) * W;
            if (B.parent[i] < 0) {
              for (int u = 0; u < W; ++u) gx[u] += gv[u];
            } else {
              const real* pv = V + int64_t(B.parent[i]) * W;
              const real* x = X + int64_t(B.last[i]) * W;
              real* gp = GV + int64_t(B.parent[i]) * W;
              for (int u = 0; u < W; ++u) {
                gx[u] += gv[u] * pv[u];
                gp[u] += gv[u] * x[u];
              }
            }
          }
        }
        for (int64_t i = 0; i < n_comp; ++i) {
          const auto& Bi = ir_in.b[comp_block[i]];
          const int64_t dd = 2 * Bi.l + 1;
          real* dst = GX + N * Bi.off + (n * dd + comp_m[i]) * C + u0;
          const real* src = GXl + i * W;
          if (set)
            for (int u = 0; u < W; ++u) dst[u] = src[u];
          else
            for (int u = 0; u < W; ++u) dst[u] += src[u];
        }
      }
    }
  }

  // ---- depth-first walk kernels (#23): one node, W channels at a time; a monomial's value (and, backward, its
  // gradient) is a W-wide register block alive only while its subtree is walked
  template <int W>
  struct WalkCtx {
    const WalkNode* walk;
    const WalkPair* pairs;
    const real* X;    // [n_comp][W]
    const real* cf;   // coef_all + slot * P_total * C + u0
    int64_t C;
    real* acc;        // forward: [n_out][W]; backward: dE/dX [n_comp][W]
    const real* const* go;  // backward: dE/dout row of each output slot (+ u0)
  };
  template <int W, int D>
  static void walk_fwd(const WalkCtx<W>& c, int32_t i, const typename simd::Vec<real>::v* wp) {
    using SV = simd::Vec<real>;
    constexpr int VW = SV::W, NV = W / VW > 0 ? W / VW : 1;
    const WalkNode& nd = c.walk[i];
    const real* x = c.X + int64_t(nd.last) * W;
    typename SV::v wv[NV];
    for (int k = 0; k < NV; ++k) wv[k] = D == 0 ? simd::load(x + k * VW) : wp[k] * simd::load(x + k * VW);
    for (int32_t p = nd.pb; p < nd.pe; ++p) {
      const real* cf = c.cf + int64_t(c.pairs[p].qg) * c.C;
      real* a = c.acc + int64_t(c.pairs[p].slot) * W;
      for (int k = 0; k < NV; ++k) simd::store(a + k * VW, simd::load(a + k * VW) + simd::load(cf + k * VW) * wv[k]);
    }
    if constexpr (D + 1 < kWalkMaxDepth)
      for (int32_t j = i + 1; j < nd.end; j = c.walk[j].end) walk_fwd<W, D + 1>(c, j, wv);
  }
  template <int W, int D>
  static void walk_bwd(const WalkCtx<W>& c, int32_t i, const typename simd::Vec<real>::v* wp,
                       typename simd::Vec<real>::v* gp) {
    using SV = simd::Vec<real>;
    constexpr int VW = SV::W, NV = W / VW > 0 ? W / VW : 1;
    const WalkNode& nd = c.walk[i];
    const real* x = c.X + int64_t(nd.last) * W;
    typename SV::v xv[NV], wv[NV], g[NV];
    for (int k = 0; k < NV; ++k) {
      xv[k] = simd::load(x + k * VW);
      wv[k] = D == 0 ? xv[k] : wp[k] * xv[k];
      g[k] = simd::zero<real>();
    }
    for (int32_t p = nd.pb; p < nd.pe; ++p) {
      const real* cf = c.cf + int64_t(c.pairs[p].qg) * c.C;
      const real* gm = c.go[c.pairs[p].slot];
      for (int k = 0; k < NV; ++k) g[k] += simd::load(cf + k * VW) * simd::load(gm + k * VW);
    }
    if constexpr (D + 1 < kWalkMaxDepth)
      for (int32_t j = i + 1; j < nd.end; j = c.walk[j].end) walk_bwd<W, D + 1>(c, j, wv, g);
    real* gx = c.acc + int64_t(nd.last) * W;
    for (int k = 0; k < NV; ++k) {
      if constexpr (D == 0) {
        simd::store(gx + k * VW, simd::load(gx + k * VW) + g[k]);
      } else {
        simd::store(gx + k * VW, simd::load(gx + k * VW) + g[k] * wp[k]);
        gp[k] += g[k] * xv[k];
      }
    }
  }

  // ---- NN same-element nodes per walk (#23, TM_SYMCON_NODES=2): each coefficient row load serves NN nodes; each
  // node's arithmetic is the one-node walk's, in the same order (bit-identical)
  template <int W, int NN>
  struct WalkCtxN {
    const WalkNode* walk;
    const WalkPair* pairs;
    const real* X[NN];
    const real* cf;
    int64_t C;
    real* acc[NN];
    const real* const* go[NN];
  };
  template <int W, int NN, int D>
  static void walk_fwd_n(const WalkCtxN<W, NN>& c, int32_t i, const typename simd::Vec<real>::v* wp) {
    using SV = simd::Vec<real>;
    constexpr int VW = SV::W, NV = W / VW > 0 ? W / VW : 1;
    const WalkNode& nd = c.walk[i];
    typename SV::v wv[NN * NV];
    for (int r = 0; r < NN; ++r) {
      const real* x = c.X[r] + int64_t(nd.last) * W;
      for (int k = 0; k < NV; ++k)
        wv[r * NV + k] = D == 0 ? simd::load(x + k * VW) : wp[r * NV + k] * simd::load(x + k * VW);
    }
    for (int32_t p = nd.pb; p < nd.pe; ++p) {
      const real* cf = c.cf + int64_t(c.pairs[p].qg) * c.C;
      const int64_t so = int64_t(c.pairs[p].slot) * W;
      for (int k = 0; k < NV; ++k) {
        const auto cv = simd::load(cf + k * VW);
        for (int r = 0; r < NN; ++r) {
          real* a = c.acc[r] + so;
          simd::store(a + k * VW, simd::load(a + k * VW) + cv * wv[r * NV + k]);
        }
      }
    }
    if constexpr (D + 1 < kWalkMaxDepth)
      for (int32_t j = i + 1; j < nd.end; j = c.walk[j].end) walk_fwd_n<W, NN, D + 1>(c, j, wv);
  }
  template <int W, int NN, int D>
  static void walk_bwd_n(const WalkCtxN<W, NN>& c, int32_t i, const typename simd::Vec<real>::v* wp,
                         typename simd::Vec<real>::v* gp) {
    using SV = simd::Vec<real>;
    constexpr int VW = SV::W, NV = W / VW > 0 ? W / VW : 1;
    const WalkNode& nd = c.walk[i];
    typename SV::v xv[NN * NV], wv[NN * NV], g[NN * NV];
    for (int r = 0; r < NN; ++r) {
      const real* x = c.X[r] + int64_t(nd.last) * W;
      for (int k = 0; k < NV; ++k) {
        xv[r * NV + k] = simd::load(x + k * VW);
        wv[r * NV + k] = D == 0 ? xv[r * NV + k] : wp[r * NV + k] * xv[r * NV + k];
        g[r * NV + k] = simd::zero<real>();
      }
    }
    for (int32_t p = nd.pb; p < nd.pe; ++p) {
      const real* cf = c.cf + int64_t(c.pairs[p].qg) * c.C;
      const int32_t sl = c.pairs[p].slot;
      for (int k = 0; k < NV; ++k) {
        const auto cv = simd::load(cf + k * VW);
        for (int r = 0; r < NN; ++r) g[r * NV + k] += cv * simd::load(c.go[r][sl] + k * VW);
      }
    }
    if constexpr (D + 1 < kWalkMaxDepth)
      for (int32_t j = i + 1; j < nd.end; j = c.walk[j].end) walk_bwd_n<W, NN, D + 1>(c, j, wv, g);
    for (int r = 0; r < NN; ++r) {
      real* gx = c.acc[r] + int64_t(nd.last) * W;
      for (int k = 0; k < NV; ++k) {
        if constexpr (D == 0) {
          simd::store(gx + k * VW, simd::load(gx + k * VW) + g[r * NV + k]);
        } else {
          simd::store(gx + k * VW, simd::load(gx + k * VW) + g[r * NV + k] * wp[r * NV + k]);
          gp[r * NV + k] += g[r * NV + k] * xv[r * NV + k];
        }
      }
    }
  }

  // NN consecutive rows of the same element per task (a lone or mixed-element row runs the one-node walk)
  template <int W, int NN>
  void forward_walk_n(const Graph& g, const real* in_, real* O) const {
    if constexpr (W % simd::Vec<real>::W != 0) return;
    const int64_t N = g.N;
    const int64_t NT = (g.NA + NN - 1) / NN;
    TM_PARALLEL_FOR_DYN
    for (int64_t t = 0; t < NT; ++t) {
      thread_local std::vector<real> Xs, As;
      Xs.resize(size_t(NN * n_comp * W));
      As.resize(size_t(NN * n_out * W));
      const int64_t n0 = t * NN;
      const int slot = el_slot[agnostic ? 0 : g.species[n0]];
      bool same = n0 + NN <= g.NA;
      for (int r = 1; same && r < NN; ++r) same = el_slot[agnostic ? 0 : g.species[n0 + r]] == slot;
      if (same) {
        WalkCtxN<W, NN> c{walk.data(), wpairs.data(), {}, nullptr, C, {}, {}};
        for (int r = 0; r < NN; ++r) {
          c.X[r] = Xs.data() + r * n_comp * W;
          c.acc[r] = As.data() + r * n_out * W;
        }
        for (int64_t u0 = 0; u0 < C; u0 += W) {
          for (int r = 0; r < NN; ++r) gather_chunk<W>(in_, N, n0 + r, u0, Xs.data() + r * n_comp * W);
          std::fill(As.begin(), As.end(), real(0));
          c.cf = coef_all.data() + int64_t(slot) * P_total * C + u0;
          for (int32_t i = 0; i < int32_t(walk.size()); i = walk[size_t(i)].end) walk_fwd_n<W, NN, 0>(c, i, nullptr);
          for (int r = 0; r < NN; ++r)
            for (size_t b = 0; b < blocks.size(); ++b) {
              const int64_t d = 2 * blocks[b].L + 1;
              real* o = O + N * ir_out.b[b].off + (n0 + r) * d * C + u0;
              for (int64_t m = 0; m < d; ++m)
                std::memcpy(o + m * C, As.data() + (r * n_out + slot_base[b] + m) * W, W * sizeof(real));
            }
        }
        continue;
      }
      for (int64_t n = n0; n < std::min(g.NA, n0 + NN); ++n) {
        const int sl = el_slot[agnostic ? 0 : g.species[n]];
        WalkCtx<W> c{walk.data(), wpairs.data(), Xs.data(), nullptr, C, As.data(), nullptr};
        for (int64_t u0 = 0; u0 < C; u0 += W) {
          gather_chunk<W>(in_, N, n, u0, Xs.data());
          std::fill(As.begin(), As.begin() + n_out * W, real(0));
          c.cf = coef_all.data() + int64_t(sl) * P_total * C + u0;
          for (int32_t i = 0; i < int32_t(walk.size()); i = walk[size_t(i)].end) walk_fwd<W, 0>(c, i, nullptr);
          for (size_t b = 0; b < blocks.size(); ++b) {
            const int64_t d = 2 * blocks[b].L + 1;
            real* o = O + N * ir_out.b[b].off + n * d * C + u0;
            for (int64_t m = 0; m < d; ++m)
              std::memcpy(o + m * C, As.data() + (slot_base[b] + m) * W, W * sizeof(real));
          }
        }
      }
    }
  }

  template <int W, int NN>
  void backward_walk_n(const Graph& g, const real* in_, const real* GO, real* GX, bool set) const {
    if constexpr (W % simd::Vec<real>::W != 0) return;
    const int64_t N = g.N;
    const int64_t NT = (g.NA + NN - 1) / NN;
    TM_PARALLEL_FOR_DYN
    for (int64_t t = 0; t < NT; ++t) {
      thread_local std::vector<real> Xs, GXs;
      thread_local std::vector<const real*> gop;
      Xs.resize(size_t(NN * n_comp * W));
      GXs.resize(size_t(NN * n_comp * W));
      gop.resize(size_t(NN * n_out));
      const int64_t n0 = t * NN;
      const int slot = el_slot[agnostic ? 0 : g.species[n0]];
      bool same = n0 + NN <= g.NA;
      for (int r = 1; same && r < NN; ++r) same = el_slot[agnostic ? 0 : g.species[n0 + r]] == slot;
      const int nr = same ? NN : 1;  // rows walked together
      for (int64_t nb = n0; nb < std::min(g.NA, n0 + NN); nb += nr) {
        const int sl = el_slot[agnostic ? 0 : g.species[nb]];
        for (int64_t u0 = 0; u0 < C; u0 += W) {
          for (int r = 0; r < nr; ++r) {
            const int64_t n = nb + r;
            gather_chunk<W>(in_, N, n, u0, Xs.data() + r * n_comp * W);
            for (size_t b = 0; b < blocks.size(); ++b) {
              const int64_t d = 2 * blocks[b].L + 1;
              for (int64_t m = 0; m < d; ++m)
                gop[size_t(r * n_out + slot_base[b] + m)] = GO + N * ir_out.b[b].off + (n * d + m) * C + u0;
            }
          }
          std::fill(GXs.begin(), GXs.begin() + nr * n_comp * W, real(0));
          const real* cfp = coef_all.data() + int64_t(sl) * P_total * C + u0;
          if (nr == NN) {
            WalkCtxN<W, NN> c{walk.data(), wpairs.data(), {}, cfp, C, {}, {}};
            for (int r = 0; r < NN; ++r) {
              c.X[r] = Xs.data() + r * n_comp * W;
              c.acc[r] = GXs.data() + r * n_comp * W;
              c.go[r] = gop.data() + r * n_out;
            }
            for (int32_t i = 0; i < int32_t(walk.size()); i = walk[size_t(i)].end)
              walk_bwd_n<W, NN, 0>(c, i, nullptr, nullptr);
          } else {
            WalkCtx<W> c{walk.data(), wpairs.data(), Xs.data(), cfp, C, GXs.data(), gop.data()};
            for (int32_t i = 0; i < int32_t(walk.size()); i = walk[size_t(i)].end) walk_bwd<W, 0>(c, i, nullptr, nullptr);
          }
          for (int r = 0; r < nr; ++r)
            for (int64_t i = 0; i < n_comp; ++i) {
              const auto& Bi = ir_in.b[comp_block[i]];
              const int64_t dd = 2 * Bi.l + 1;
              real* dst = GX + N * Bi.off + ((nb + r) * dd + comp_m[i]) * C + u0;
              const real* src = GXs.data() + (r * n_comp + i) * W;
              if (set)
                for (int u = 0; u < W; ++u) dst[u] = src[u];
              else
                for (int u = 0; u < W; ++u) dst[u] += src[u];
            }
        }
      }
    }
  }

  template <int W>
  void forward_walk(const Graph& g, const real* in_, real* O) const {
    if constexpr (W % simd::Vec<real>::W != 0) return;  // walk_w() only selects whole vectors
    const int64_t N = g.N;
    TM_PARALLEL_FOR_DYN
    for (int64_t n = 0; n < g.NA; ++n) {  // a domain's skipped ghost rows: not computed
      thread_local std::vector<real> Xs, As;
      Xs.resize(size_t(n_comp * W));
      As.resize(size_t(n_out * W));
      const int slot = el_slot[agnostic ? 0 : g.species[n]];
      WalkCtx<W> c{walk.data(), wpairs.data(), Xs.data(), nullptr, C, As.data(), nullptr};
      for (int64_t u0 = 0; u0 < C; u0 += W) {
        gather_chunk<W>(in_, N, n, u0, Xs.data());
        std::fill(As.begin(), As.end(), real(0));
        c.cf = coef_all.data() + int64_t(slot) * P_total * C + u0;
        for (int32_t i = 0; i < int32_t(walk.size()); i = walk[size_t(i)].end) walk_fwd<W, 0>(c, i, nullptr);
        for (size_t b = 0; b < blocks.size(); ++b) {
          const int64_t d = 2 * blocks[b].L + 1;
          real* o = O + N * ir_out.b[b].off + n * d * C + u0;
          for (int64_t m = 0; m < d; ++m)
            std::memcpy(o + m * C, As.data() + (slot_base[b] + m) * W, W * sizeof(real));
        }
      }
    }
  }

  template <int W>
  void backward_walk(const Graph& g, const real* in_, const real* GO, real* GX, bool set) const {
    if constexpr (W % simd::Vec<real>::W != 0) return;
    const int64_t N = g.N;
    TM_PARALLEL_FOR_DYN
    for (int64_t n = 0; n < g.NA; ++n) {  // a domain's skipped ghost rows: not computed
      thread_local std::vector<real> Xs, GXs;
      thread_local std::vector<const real*> gop;
      Xs.resize(size_t(n_comp * W));
      GXs.resize(size_t(n_comp * W));
      gop.resize(size_t(n_out));
      const int slot = el_slot[agnostic ? 0 : g.species[n]];
      WalkCtx<W> c{walk.data(), wpairs.data(), Xs.data(), nullptr, C, GXs.data(), gop.data()};
      for (int64_t u0 = 0; u0 < C; u0 += W) {
        gather_chunk<W>(in_, N, n, u0, Xs.data());
        std::fill(GXs.begin(), GXs.end(), real(0));
        for (size_t b = 0; b < blocks.size(); ++b) {
          const int64_t d = 2 * blocks[b].L + 1;
          for (int64_t m = 0; m < d; ++m) gop[size_t(slot_base[b] + m)] = GO + N * ir_out.b[b].off + (n * d + m) * C + u0;
        }
        c.cf = coef_all.data() + int64_t(slot) * P_total * C + u0;
        for (int32_t i = 0; i < int32_t(walk.size()); i = walk[size_t(i)].end) walk_bwd<W, 0>(c, i, nullptr, nullptr);
        for (int64_t i = 0; i < n_comp; ++i) {
          const auto& Bi = ir_in.b[comp_block[i]];
          const int64_t dd = 2 * Bi.l + 1;
          real* dst = GX + N * Bi.off + (n * dd + comp_m[i]) * C + u0;
          const real* src = GXs.data() + i * W;
          if (set)
            for (int u = 0; u < W; ++u) dst[u] = src[u];
          else
            for (int u = 0; u < W; ++u) dst[u] += src[u];
        }
      }
    }
  }

  void forward(Engine& eng, const Graph& g) override {
    static const bool dfs = symcon_dfs_env();
    if (const int w = chunk_w(); w && dfs && max_depth <= kWalkMaxDepth) {
      const real* in_ = eng.val(in[0]).data.data();
      real* O = eng.val(out).data.data();
      if (symcon_nodes_env() == 2) switch (w) {
          case 8: forward_walk_n<8, 2>(g, in_, O); return;
          case 16: forward_walk_n<16, 2>(g, in_, O); return;
          case 32: forward_walk_n<32, 2>(g, in_, O); return;
          default: break;
        }
      switch (w) {
        case 4: forward_walk<4>(g, in_, O); return;
        case 8: forward_walk<8>(g, in_, O); return;
        case 16: forward_walk<16>(g, in_, O); return;
        case 32: forward_walk<32>(g, in_, O); return;
        case 64: forward_walk<64>(g, in_, O); return;
      }
    }
    if (const int w = symcon_chunk_env() > 0 ? chunk_w() : 0) {  // chunked rows: opt-in, not faster than rows
      const real* in_ = eng.val(in[0]).data.data();
      real* O = eng.val(out).data.data();
      switch (w) {
        case 4: forward_chunked<4>(g, in_, O); return;
        case 8: forward_chunked<8>(g, in_, O); return;
        case 16: forward_chunked<16>(g, in_, O); return;
        case 32: forward_chunked<32>(g, in_, O); return;
        case 64: forward_chunked<64>(g, in_, O); return;
      }
    }
    forward_rows(eng, g);
  }

  void backward(Engine& eng, const Graph& g) override {
    Value& Xv = eng.val(in[0]);
    if (!Xv.needs_grad) return;
    static const bool dfs = symcon_dfs_env();
    if (const int w = chunk_w(); w && dfs && max_depth <= kWalkMaxDepth) {
      const real* in_ = Xv.data.data();
      const real* GO = eng.val(out).grad.data();
      real* GX = Xv.grad.data();
      const bool set = ovw(0);
      if (symcon_nodes_env() == 2) switch (w) {
          case 8: backward_walk_n<8, 2>(g, in_, GO, GX, set); return;
          case 16: backward_walk_n<16, 2>(g, in_, GO, GX, set); return;
          case 32: backward_walk_n<32, 2>(g, in_, GO, GX, set); return;
          default: break;
        }
      switch (w) {
        case 4: backward_walk<4>(g, in_, GO, GX, set); return;
        case 8: backward_walk<8>(g, in_, GO, GX, set); return;
        case 16: backward_walk<16>(g, in_, GO, GX, set); return;
        case 32: backward_walk<32>(g, in_, GO, GX, set); return;
        case 64: backward_walk<64>(g, in_, GO, GX, set); return;
      }
    }
    if (const int w = symcon_chunk_env() > 0 ? chunk_w() : 0) {  // chunked rows: opt-in, not faster than rows
      const real* in_ = Xv.data.data();
      const real* GO = eng.val(out).grad.data();
      real* GX = Xv.grad.data();
      const bool set = ovw(0);
      switch (w) {
        case 4: backward_chunked<4>(g, in_, GO, GX, set); return;
        case 8: backward_chunked<8>(g, in_, GO, GX, set); return;
        case 16: backward_chunked<16>(g, in_, GO, GX, set); return;
        case 32: backward_chunked<32>(g, in_, GO, GX, set); return;
        case 64: backward_chunked<64>(g, in_, GO, GX, set); return;
      }
    }
    backward_rows(eng, g);
  }

  // whole-row kernels (TM_SYMCON_CHUNK=0)
  void forward_rows(Engine& eng, const Graph& g) {
    const int64_t N = g.N;
    const real* in_ = eng.val(in[0]).data.data();
    real* O = eng.val(out).data.data();
    int64_t max_mono = 0;
    for (auto& B : blocks) max_mono = std::max(max_mono, B.n_mono);
    TM_PARALLEL_FOR_DYN
    for (int64_t n = 0; n < g.NA; ++n) {  // a domain's skipped ghost rows: not computed
      thread_local std::vector<real> X, V;
      X.resize(size_t(n_comp * C));
      V.resize(size_t(max_mono * C));
      gather(in_, N, n, X.data());
      const int slot = el_slot[agnostic ? 0 : g.species[n]];
      for (size_t b = 0; b < blocks.size(); ++b) {
        const Block& B = blocks[b];
        monomials(B, X.data(), C, V.data());
        const auto& Bo = ir_out.b[b];
        const int64_t d = 2 * B.L + 1;
        real* o = O + N * Bo.off + n * d * C;
        std::fill(o, o + d * C, real(0));
        const int64_t P = int64_t(B.pM.size());
        const real* cf = B.coef.data() + int64_t(slot) * P * C;
        for (int64_t q = 0; q < P; ++q) {
          const real* c = cf + q * C;
          const real* v = V.data() + int64_t(B.pmono[q]) * C;
          real* oo = o + int64_t(B.pM[q]) * C;
          for (int64_t u = 0; u < C; ++u) oo[u] += c[u] * v[u];
        }
      }
    }
  }

  void backward_rows(Engine& eng, const Graph& g) {
    Value& Xv = eng.val(in[0]);
    const int64_t N = g.N;
    const real* GO = eng.val(out).grad.data();
    real* GX = Xv.grad.data();
    const bool set = ovw(0);
    int64_t max_mono = 0;
    for (auto& B : blocks) max_mono = std::max(max_mono, B.n_mono);
    TM_PARALLEL_FOR_DYN
    for (int64_t n = 0; n < g.NA; ++n) {  // a domain's skipped ghost rows: not computed
      thread_local std::vector<real> X, V, GV, GXl;
      X.resize(size_t(n_comp * C));
      V.resize(size_t(max_mono * C));
      GV.resize(size_t(max_mono * C));
      GXl.assign(size_t(n_comp * C), real(0));
      gather(Xv.data.data(), N, n, X.data());
      const int slot = el_slot[agnostic ? 0 : g.species[n]];
      for (size_t b = 0; b < blocks.size(); ++b) {
        const Block& B = blocks[b];
        monomials(B, X.data(), C, V.data());
        std::fill(GV.begin(), GV.begin() + B.n_mono * C, real(0));
        const auto& Bo = ir_out.b[b];
        const int64_t d = 2 * B.L + 1;
        const real* go = GO + N * Bo.off + n * d * C;
        const int64_t P = int64_t(B.pM.size());
        const real* cf = B.coef.data() + int64_t(slot) * P * C;
        for (int64_t q = 0; q < P; ++q) {
          const real* c = cf + q * C;
          const real* gm = go + int64_t(B.pM[q]) * C;
          real* gv = GV.data() + int64_t(B.pmono[q]) * C;
          for (int64_t u = 0; u < C; ++u) gv[u] += c[u] * gm[u];
        }
        for (int64_t i = B.n_mono - 1; i >= 0; --i) {
          const real* gv = GV.data() + i * C;
          real* gx = GXl.data() + int64_t(B.last[i]) * C;
          if (B.parent[i] < 0) {
            for (int64_t u = 0; u < C; ++u) gx[u] += gv[u];
          } else {
            const real* pv = V.data() + int64_t(B.parent[i]) * C;
            const real* x = X.data() + int64_t(B.last[i]) * C;
            real* gp = GV.data() + int64_t(B.parent[i]) * C;
            for (int64_t u = 0; u < C; ++u) {
              gx[u] += gv[u] * pv[u];
              gp[u] += gv[u] * x[u];
            }
          }
        }
      }
      for (int64_t i = 0; i < n_comp; ++i) {
        const auto& Bi = ir_in.b[comp_block[i]];
        const int64_t dd = 2 * Bi.l + 1;
        real* dst = GX + N * Bi.off + (n * dd + comp_m[i]) * C;
        const real* src = GXl.data() + i * C;
        if (set)
          std::memcpy(dst, src, size_t(C) * sizeof(real));
        else
          for (int64_t u = 0; u < C; ++u) dst[u] += src[u];
      }
    }
  }
};

TM_PREC_END

}  // namespace turbomace
