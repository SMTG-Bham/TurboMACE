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
  // channel-chunked CPU kernels: pairs grouped by output component M (q order kept within M),
  // and the pair range of each monomial (pairs are sorted by monomial)
  std::vector<int32_t> fM_off, fM_q;  // [d + 1], [n_pairs]
  std::vector<int32_t> mono_poff;     // [n_mono + 1]
};

// Channel chunk of the CPU symmetric contraction (TM_SYMCON_CHUNK): every node is processed in chunks of
// W channels so that its monomial values (and gradients) stay in L1 (the whole-row walk keeps n_mono x C values,
// 213 KB in fp32 for a 128-channel L=1 block, in L2). 0 = whole rows (the previous kernel), else 4/8/16/32/64
// (default: chunk_w).
constexpr int kWalkMaxDepth = 8;  // CPU walk recursion depth (correlation order); deeper models use the row kernels
inline bool symcon_dfs_env() {
  return env_on("TM_SYMCON_DFS");
}
// Small-N threading of the CPU symmetric contraction (TM_SYMCON_TASKS=n): every node loop sizes its dynamic grain
// from the node count (about four chunks per thread, at most the previous 16 nodes), and the depth-first walk,
// when the graph has fewer than n nodes per thread (default 8), runs (node, channel chunk) tasks instead of
// whole nodes (40 nodes on 16 threads: 160 tasks). 0 = the previous schedule (whole nodes, 16 per chunk; 40
// nodes kept 3 of 16 threads busy). Each node's and chunk's arithmetic is unchanged: the same bits either way.
inline int64_t symcon_tasks_env() {
  const char* e = std::getenv("TM_SYMCON_TASKS");
  if (!e || !*e) return 8;
  char* end = nullptr;
  const long v = std::strtol(e, &end, 10);
  // only a whole non-negative integer counts; anything else ("on", "-1", "4x") keeps the default 8
  return (end == e || *end != '\0' || v < 0) ? 8 : v;
}
inline int64_t symcon_node_grain(int64_t n_nodes) {
  static const bool on = symcon_tasks_env() != 0;
  return on ? tm_dyn_grain(n_nodes, 16) : 16;
}
// true: run the walk over (node, channel chunk) tasks
inline bool symcon_split_tasks(int64_t n_nodes) {
  static const int64_t per_thread = symcon_tasks_env();
  return n_nodes < per_thread * int64_t(tm_max_threads());
}
inline int symcon_chunk_env() {
  return int(env_int("TM_SYMCON_CHUNK", -1));  // -1: default
}
// Coefficient table of the CPU walk (TM_SYMCON_TABLE): chunk-major [slot][C / W][P_total][W], so that a (node,
// chunk) task reads its coefficients front to back; 0 = the shared [slot][P_total][C] table (W values per row, a
// strided read). Same arithmetic in the same order: the same bits either way.
inline bool symcon_table_env() {
  return env_on("TM_SYMCON_TABLE");
}
// Register accumulators of the CPU walk's forward pass (TM_SYMCON_REGACC): an op with at most kRegOut output
// components keeps each component's W-channel sum in registers through the walk and stores it straight to the
// output row; 0 = the previous accumulator rows in memory (a load and a store per pair), 1 = on at every width.
// Each output component still sums its pairs in walk order: the same bits either way.
constexpr int kRegOut = 4;
inline int symcon_regacc_env() {
  const char* e = std::getenv("TM_SYMCON_REGACC");
  if (!e || !*e) return -1;  // default
  return std::string(e) == "0" ? 0 : 1;
}
// 64-byte alignment of the CPU walk's buffers (TM_SYMCON_ALIGN): bit 0 the per-task scratch rows (X, the
// forward accumulators, the backward dE/dX rows), bit 1 the chunk-major coefficient table; default 3 (both), 0 = the
// previous plain std::vector addresses (16-byte aligned with glibc, so most W-channel vectors split a cache line).
// Only addresses change: the same bits either way. Compiled out (always 0) without AVX: 16-byte vectors at glibc's
// 16-byte alignment never split a line, and aligning cost up to 0.8% per call on the x86-64 base module.
#if defined(__AVX__)
#define TM_SYMCON_ALIGNABLE 1
#else
#define TM_SYMCON_ALIGNABLE 0
#endif
inline int symcon_align_env() {
  if (!TM_SYMCON_ALIGNABLE) return 0;
  const char* e = std::getenv("TM_SYMCON_ALIGN");
  if (!e || !*e) return 3;
  char* end = nullptr;
  const long v = std::strtol(e, &end, 10);
  return (end == e || *end != '\0' || v < 0 || v > 3) ? 3 : int(v);
}
// n values of v starting on a 64-byte boundary when `on`, else v.data() as before
template <class T>
inline T* symcon_rows(std::vector<T>& v, size_t n, bool on) {
  if (!on) {
    v.resize(n);
    return v.data();
  }
  v.resize(n + 64 / sizeof(T));
  const uintptr_t p = reinterpret_cast<uintptr_t>(v.data());
  return reinterpret_cast<T*>((p + 63) & ~uintptr_t(63));
}
// The walk's vectors: 64 bytes where a chunk is whole 64-byte vectors (AVX-512 builds), else those of the build. Every
// operation is per lane, so the width does not change a bit.
template <int W>
struct WalkVec {
#if defined(__AVX512F__) && !defined(__CUDACC__)
  static constexpr int B = W * int(sizeof(real)) % 64 == 0 ? 64 : TM_SIMD_BYTES;
#else
  static constexpr int B = TM_SIMD_BYTES;
#endif
  typedef real v __attribute__((vector_size(B)));
  typedef real vu __attribute__((vector_size(B), aligned(sizeof(real)), may_alias));
  static constexpr int VW = B / int(sizeof(real));
  static constexpr int NV = W / VW > 0 ? W / VW : 1;  // vectors per chunk
  static __attribute__((always_inline)) inline v load(const real* p) { return *reinterpret_cast<const vu*>(p); }
  static __attribute__((always_inline)) inline void store(real* p, v x) { *reinterpret_cast<vu*>(p) = x; }
  static __attribute__((always_inline)) inline v zero() {
    v z = {};
    return z;
  }
};

struct SymconOp : Op {
  Irreps ir_in, ir_out;
  std::vector<Block> blocks;
  int64_t C = 0, n_comp = 0;
  bool agnostic = false;
  int n_el_model = 0;
  std::vector<int32_t> el_slot;  // model element -> slot in coef tables
  int n_slots = 0;
  std::vector<int32_t> comp_block, comp_m;  // component i -> (input block, m)
  // Depth-first walk (TM_SYMCON_DFS): the union of every block's monomials as one forest (a monomial's parent
  // is its prefix, children ordered by their last component), flattened in preorder. Node i's subtree is
  // [i, end); its pairs [pb, pe) are (output slot = slot_base[block] + M, block, coefficient row q of the block,
  // row qg of the concatenated table coef_all, or of the CPU's chunk-major coef_cw). Used by the CPU kernels and the
  // CUDA ones.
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
  // [n_slots][P_total][C]: the CUDA generic walk uploads it, and the CPU walk reads it under TM_SYMCON_TABLE=0
  std::vector<real> coef_all;
  // CPU walk only: coef_all chunk-major, [n_slots][C / cw][P_total][cw], built by the CPU prepare() when the
  // walk runs at chunk width cw (0 = not built: the walk reads coef_all)
  std::vector<real> coef_cw;
  int cw = 0;
  int64_t cw_off = 0;  // first used element of coef_cw: its 64-byte boundary under TM_SYMCON_ALIGN bit 1, else 0
  // CPU walk only: with n_out <= kRegOut, the coefficient row (qg) of each walk node's pair to each output
  // slot, -1 if none, [walk.size()][n_out]; and each slot's output offset (N * block offset, set per call), block
  // size d and component m. Empty when not built (TM_SYMCON_REGACC=0, too many outputs).
  std::vector<int32_t> wrow;
  std::vector<int32_t> slot_blk, slot_m;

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

  // CPU only (the CUDA, HIP and Metal ops call prepare_coefs themselves and never see coef_cw)
  void prepare(Engine& eng, const Graph&) override {
    prepare_coefs(eng.n_elements, eng.present);
    build_chunk_table();
    build_reg_rows();
  }

  // the dense per-node rows of the register-accumulator walk; left empty when it does not apply
  void build_reg_rows() {
    static const int env = symcon_regacc_env();
    wrow.clear();
    slot_blk.clear();
    slot_m.clear();
    if (env == 0 || n_out > kRegOut) return;
    wrow.assign(walk.size() * size_t(n_out), -1);
    for (size_t i = 0; i < walk.size(); ++i)
      for (int32_t p = walk[i].pb; p < walk[i].pe; ++p) {
        int32_t& r = wrow[i * size_t(n_out) + size_t(wpairs[size_t(p)].slot)];
        if (r >= 0) {  // two pairs of one node to one output: keep the pair loop (never seen: one monomial per block)
          wrow.clear();
          return;
        }
        r = wpairs[size_t(p)].qg;
      }
    for (size_t b = 0; b < blocks.size(); ++b)
      for (int m = 0; m < 2 * blocks[b].L + 1; ++m) {
        slot_blk.push_back(int32_t(b));
        slot_m.push_back(m);
      }
  }
  // output slots carried in registers by the forward walk at width W (0: accumulator rows in memory)
  template <int W>
  int walk_reg_out() const {
    static const int env = symcon_regacc_env();
    // default on at every width: the forward symcon is faster than with accumulator rows in memory (at 64 channels,
    // all but some fp32 single-thread cases)
    if (wrow.empty() || env == 0) return 0;
    return n_out;
  }

  // the walk's chunk-major table: built for the chunk width the walk will run at, else left empty (row and
  // chunked-row fallbacks read B.coef, TM_SYMCON_TABLE=0 reads coef_all)
  void build_chunk_table() {
    static const bool on = symcon_table_env();
    static const bool dfs = symcon_dfs_env();
    const int w = chunk_w();
    cw = 0;
    coef_cw.clear();
    if (!on || !dfs || !w || max_depth > kWalkMaxDepth) return;
    const int64_t nch = C / w;
    static const bool al = (symcon_align_env() & 2) != 0;
    const size_t n = size_t(int64_t(n_slots) * nch * P_total * w);
    real* dst = symcon_rows(coef_cw, n, al);
    cw_off = dst - coef_cw.data();
    for (int64_t sl = 0; sl < n_slots; ++sl)
      for (int64_t ch = 0; ch < nch; ++ch)
        for (int64_t q = 0; q < P_total; ++q)
          std::copy_n(coef_all.data() + (sl * P_total + q) * C + ch * w, w,
                      dst + ((sl * nch + ch) * P_total + q) * w);
    cw = w;
    std::vector<real>().swap(coef_all);  // not read on the CPU while coef_cw is in use
  }

  // per-element coefficient tables for the present elements (host)
  // the unique (M, mono) pairs of a block, ordered by mono then M (`pid` maps each to its index), and the index
  // tables over them: they do not depend on the elements present, so the NVRTC sources, which are built from
  // them, can be made before the coefficients (`prepare_structure`)
  static void block_pairs(Block& B, std::map<std::pair<int32_t, int32_t>, int32_t>& pid) {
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
  }
  void prepare_structure() {
    for (Block& B : blocks) {
      std::map<std::pair<int32_t, int32_t>, int32_t> pid;
      block_pairs(B, pid);
    }
  }
  void prepare_coefs(int n_elements, const std::vector<int32_t>& present) {
    std::vector<int32_t> els = agnostic ? std::vector<int32_t>{0} : present;
    n_slots = int(els.size());
    el_slot.assign(std::max(n_el_model, n_elements), -1);
    for (size_t i = 0; i < els.size(); ++i) el_slot[els[i]] = int32_t(i);
    for (Block& B : blocks) {
      std::map<std::pair<int32_t, int32_t>, int32_t> pid;
      block_pairs(B, pid);
      const int64_t P = int64_t(B.pM.size());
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

  // ---- channel-chunked kernels: one node, W channels at a time (see symcon_chunk_env)
  int chunk_w() const {
    static const int env = symcon_chunk_env();
    constexpr int VW = simd::Vec<real>::W;
    if (env < 0) {  // default (with the chunk-major table and register accumulators): 32 channels in fp32
      // (16 and 8 slower, 64 slower backward), 16 in fp64 (32 and 64 slower), else the widest smaller width that
      // divides C. Same bits at any width
      constexpr int first = sizeof(real) == 8 ? 16 : 32;
      for (int w : {32, 16, 8, 4})
        if (w <= first && w % VW == 0 && C % w == 0) return w;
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
    const int64_t grain = symcon_node_grain(g.NA);
    TM_PARALLEL_FOR_DYN_GRAIN(grain)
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
    const int64_t grain = symcon_node_grain(g.NA);
    TM_PARALLEL_FOR_DYN_GRAIN(grain)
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

  // ---- depth-first walk kernels: one node, W channels at a time; a monomial's value (and, backward, its
  // gradient) is a W-wide register block alive only while its subtree is walked
  template <int W>
  struct WalkCtx {
    const WalkNode* walk;
    const WalkPair* pairs;
    const real* X;    // [n_comp][W]
    const real* cf;   // row 0 of this (slot, chunk): see walk_cf
    int64_t ld;       // row stride of cf: W (coef_cw) or C (coef_all)
    real* acc;        // forward: [n_out][W]; backward: dE/dX [n_comp][W]
    const real* const* go;  // backward: dE/dout row of each output slot (+ u0)
    const int32_t* rows;    // forward with register accumulators: wrow
  };
  // forward walk with register accumulators: a[s] is output slot s's W-channel sum; each slot gets at most one
  // pair per node, added in walk order as walk_fwd adds it to its accumulator row, so the sums are the same bits
  template <int W, int NOUT, int D>
  static void walk_fwd_reg(const WalkCtx<W>& c, int32_t i, const typename WalkVec<W>::v* wp,
                           typename WalkVec<W>::v (&a)[NOUT][WalkVec<W>::NV]) {
    using SV = WalkVec<W>;
    constexpr int VW = SV::VW, NV = SV::NV;
    const WalkNode& nd = c.walk[i];
    const real* x = c.X + int64_t(nd.last) * W;
    typename SV::v wv[NV];
    for (int k = 0; k < NV; ++k) wv[k] = D == 0 ? SV::load(x + k * VW) : wp[k] * SV::load(x + k * VW);
    const int32_t* r = c.rows + int64_t(i) * NOUT;
    for (int s = 0; s < NOUT; ++s)
      if (r[s] >= 0) {
        const real* cf = c.cf + int64_t(r[s]) * c.ld;
        for (int k = 0; k < NV; ++k) a[s][k] = a[s][k] + SV::load(cf + k * VW) * wv[k];
      }
    if constexpr (D + 1 < kWalkMaxDepth)
      for (int32_t j = i + 1; j < nd.end; j = c.walk[j].end) walk_fwd_reg<W, NOUT, D + 1>(c, j, wv, a);
  }
  template <int W, int D>
  static void walk_fwd(const WalkCtx<W>& c, int32_t i, const typename WalkVec<W>::v* wp) {
    using SV = WalkVec<W>;
    constexpr int VW = SV::VW, NV = SV::NV;
    const WalkNode& nd = c.walk[i];
    const real* x = c.X + int64_t(nd.last) * W;
    typename SV::v wv[NV];
    for (int k = 0; k < NV; ++k) wv[k] = D == 0 ? SV::load(x + k * VW) : wp[k] * SV::load(x + k * VW);
    for (int32_t p = nd.pb; p < nd.pe; ++p) {
      const real* cf = c.cf + int64_t(c.pairs[p].qg) * c.ld;
      real* a = c.acc + int64_t(c.pairs[p].slot) * W;
      for (int k = 0; k < NV; ++k) SV::store(a + k * VW, SV::load(a + k * VW) + SV::load(cf + k * VW) * wv[k]);
    }
    if constexpr (D + 1 < kWalkMaxDepth)
      for (int32_t j = i + 1; j < nd.end; j = c.walk[j].end) walk_fwd<W, D + 1>(c, j, wv);
  }
  template <int W, int D>
  static void walk_bwd(const WalkCtx<W>& c, int32_t i, const typename WalkVec<W>::v* wp,
                       typename WalkVec<W>::v* gp) {
    using SV = WalkVec<W>;
    constexpr int VW = SV::VW, NV = SV::NV;
    const WalkNode& nd = c.walk[i];
    const real* x = c.X + int64_t(nd.last) * W;
    typename SV::v xv[NV], wv[NV], g[NV];
    for (int k = 0; k < NV; ++k) {
      xv[k] = SV::load(x + k * VW);
      wv[k] = D == 0 ? xv[k] : wp[k] * xv[k];
      g[k] = SV::zero();
    }
    for (int32_t p = nd.pb; p < nd.pe; ++p) {
      const real* cf = c.cf + int64_t(c.pairs[p].qg) * c.ld;
      const real* gm = c.go[c.pairs[p].slot];
      for (int k = 0; k < NV; ++k) g[k] += SV::load(cf + k * VW) * SV::load(gm + k * VW);
    }
    if constexpr (D + 1 < kWalkMaxDepth)
      for (int32_t j = i + 1; j < nd.end; j = c.walk[j].end) walk_bwd<W, D + 1>(c, j, wv, g);
    real* gx = c.acc + int64_t(nd.last) * W;
    for (int k = 0; k < NV; ++k) {
      if constexpr (D == 0) {
        SV::store(gx + k * VW, SV::load(gx + k * VW) + g[k]);
      } else {
        SV::store(gx + k * VW, SV::load(gx + k * VW) + g[k] * wp[k]);
        gp[k] += g[k] * xv[k];
      }
    }
  }

  // The walk's loop runs over tasks: whole nodes (every channel chunk), or below TM_SYMCON_TASKS nodes per thread
  // (node, channel chunk) pairs. One loop and one call of the walk, so the compiler still inlines the walk
  // (a second call site, for a separate small-N loop, cost 8-15% of the forward symcon at one thread).
  struct WalkTasks {
    int64_t T, nch, per, grain;  // tasks, chunks per node, chunks per task (nch or 1), dynamic grain in tasks
    int64_t first = 0;
  };
  template <int W>
  WalkTasks walk_tasks(const Graph& g) const {
    const int64_t nch = C / W;
    if (tm_block.on()) return {tm_block.hi, nch, nch, 1, tm_block.lo};
    if (symcon_split_tasks(g.NA)) {
      const int64_t T = g.NA * nch;
      return {T, nch, 1, tm_dyn_grain(T, 16 * nch)};
    }
    return {g.NA, nch, nch, symcon_node_grain(g.NA)};
  }
  // coefficient row 0 of (slot, chunk at channel u0) for the walk at width W, and its row stride
  template <int W>
  int64_t walk_ld() const { return cw == W ? W : C; }
  template <int W>
  const real* walk_cf(int slot, int64_t u0) const {
    if (cw == W) return coef_cw.data() + (TM_SYMCON_ALIGNABLE ? cw_off : 0) +(int64_t(slot) * (C / W) + u0 / W) * P_total * W;
    return coef_all.data() + int64_t(slot) * P_total * C + u0;
  }

  // NOUT = 0: accumulator rows in memory (TM_SYMCON_REGACC=0); else NOUT = n_out output slots in registers. Either
  // way one call site of the walk per instantiation, so the compiler still inlines it
  template <int W, int NOUT>
  void forward_walk(const Graph& g, const NodeRows in_, const NodeRows O) const {
    using SV = WalkVec<W>;
    constexpr int VW = SV::VW, NV = SV::NV;
    if constexpr (W % VW != 0) return;  // walk_w() only selects whole vectors
    const WalkTasks k = walk_tasks<W>(g);
    int64_t ooff[NOUT > 0 ? NOUT : 1] = {}, od[NOUT > 0 ? NOUT : 1] = {}, om[NOUT > 0 ? NOUT : 1] = {};
    for (int s = 0; s < NOUT; ++s) {  // output row of slot s at node n: O.p + ooff + ((n - O.lo) * od + om) * C
      ooff[s] = O.N * ir_out.b[size_t(slot_blk[size_t(s)])].off;
      od[s] = 2 * blocks[size_t(slot_blk[size_t(s)])].L + 1;
      om[s] = slot_m[size_t(s)];
    }
    static const bool al = (symcon_align_env() & 1) != 0;
    TM_NODES_DYN_GRAIN(k.grain)
    for (int64_t t = k.first; t < k.T; ++t) {  // a domain's skipped ghost rows: not computed
      thread_local std::vector<real> Xs, As;
      real* X = symcon_rows(Xs, size_t(n_comp * W), al);
      real* A = NOUT == 0 ? symcon_rows(As, size_t(n_out * W), al) : nullptr;
      const int64_t q0 = t * k.per, n = q0 / k.nch, u_begin = (q0 - n * k.nch) * W, u_end = u_begin + k.per * W;
      const int slot = el_slot[agnostic ? 0 : tm_block.on() ? size_t(tm_block.range % g.n_el) : size_t(g.species[n])];
      WalkCtx<W> c{walk.data(), wpairs.data(), X, nullptr, walk_ld<W>(), A, nullptr, wrow.data()};
      for (int64_t u0 = u_begin; u0 < u_end; u0 += W) {
        gather_chunk<W>(in_.p, in_.N, n - in_.lo, u0, X);
        c.cf = walk_cf<W>(slot, u0);
        if constexpr (NOUT == 0) {
          std::fill(A, A + n_out * W, real(0));
          for (int32_t i = 0; i < int32_t(walk.size()); i = walk[size_t(i)].end) walk_fwd<W, 0>(c, i, nullptr);
          for (size_t b = 0; b < blocks.size(); ++b) {
            const int64_t d = 2 * blocks[b].L + 1;
            real* o = O.at(ir_out.b[b].off, d * C, n) + u0;
            for (int64_t m = 0; m < d; ++m)
              std::memcpy(o + m * C, A + (slot_base[b] + m) * W, W * sizeof(real));
          }
        } else {
          typename SV::v a[NOUT][NV];
          for (int s = 0; s < NOUT; ++s)
            for (int kk = 0; kk < NV; ++kk) a[s][kk] = SV::zero();
          for (int32_t i = 0; i < int32_t(walk.size()); i = walk[size_t(i)].end)
            walk_fwd_reg<W, NOUT, 0>(c, i, nullptr, a);
          for (int s = 0; s < NOUT; ++s) {
            real* o = O.p + ooff[s] + ((n - O.lo) * od[s] + om[s]) * C + u0;
            for (int kk = 0; kk < NV; ++kk) SV::store(o + kk * VW, a[s][kk]);
          }
        }
      }
    }
  }
  template <int W>
  void forward_walk_any(const Graph& g, const NodeRows in_, const NodeRows O) const {
    switch (walk_reg_out<W>()) {
      case 1: forward_walk<W, 1>(g, in_, O); return;
      case 2: forward_walk<W, 2>(g, in_, O); return;
      case 3: forward_walk<W, 3>(g, in_, O); return;
      case 4: forward_walk<W, 4>(g, in_, O); return;
      default: forward_walk<W, 0>(g, in_, O); return;
    }
  }

  template <int W>
  void backward_walk(const Graph& g, const NodeRows in_, const NodeRows GO, const NodeRows GX, bool set) const {
    if constexpr (W % simd::Vec<real>::W != 0) return;
    const WalkTasks k = walk_tasks<W>(g);
    static const bool al = (symcon_align_env() & 1) != 0;
    TM_NODES_DYN_GRAIN(k.grain)
    for (int64_t t = k.first; t < k.T; ++t) {  // a domain's skipped ghost rows: not computed
      thread_local std::vector<real> Xs, GXs;
      thread_local std::vector<const real*> gop;
      real* X = symcon_rows(Xs, size_t(n_comp * W), al);
      real* GXl = symcon_rows(GXs, size_t(n_comp * W), al);
      gop.resize(size_t(n_out));
      const int64_t q0 = t * k.per, n = q0 / k.nch, u_begin = (q0 - n * k.nch) * W, u_end = u_begin + k.per * W;
      const int slot = el_slot[agnostic ? 0 : tm_block.on() ? size_t(tm_block.range % g.n_el) : size_t(g.species[n])];
      WalkCtx<W> c{walk.data(), wpairs.data(), X, nullptr, walk_ld<W>(), GXl, gop.data(), nullptr};
      for (int64_t u0 = u_begin; u0 < u_end; u0 += W) {
        gather_chunk<W>(in_.p, in_.N, n - in_.lo, u0, X);
        std::fill(GXl, GXl + n_comp * W, real(0));
        for (size_t b = 0; b < blocks.size(); ++b) {
          const int64_t d = 2 * blocks[b].L + 1;
          for (int64_t m = 0; m < d; ++m) gop[size_t(slot_base[b] + m)] = GO.at(ir_out.b[b].off, d * C, n) + m * C + u0;
        }
        c.cf = walk_cf<W>(slot, u0);
        for (int32_t i = 0; i < int32_t(walk.size()); i = walk[size_t(i)].end) walk_bwd<W, 0>(c, i, nullptr, nullptr);
        for (int64_t i = 0; i < n_comp; ++i) {
          const auto& Bi = ir_in.b[comp_block[i]];
          const int64_t dd = 2 * Bi.l + 1;
          real* dst = GX.at(Bi.off, dd * C, n) + comp_m[i] * C + u0;
          const real* src = GXl + i * W;
          if (set)
            for (int u = 0; u < W; ++u) dst[u] = src[u];
          else
            for (int u = 0; u < W; ++u) dst[u] += src[u];
        }
      }
    }
  }

  bool node_rows() const override {
    return chunk_w() && symcon_dfs_env() && max_depth <= kWalkMaxDepth;
  }
  void forward(Engine& eng, const Graph& g) override {
    static const bool dfs = symcon_dfs_env();
    if (const int w = chunk_w(); w && dfs && max_depth <= kWalkMaxDepth) {
      const NodeRows in_ = eng.data_rows(in[0], g), O = eng.data_rows(out, g);
      switch (w) {
        case 4: forward_walk_any<4>(g, in_, O); return;
        case 8: forward_walk_any<8>(g, in_, O); return;
        case 16: forward_walk_any<16>(g, in_, O); return;
        case 32: forward_walk_any<32>(g, in_, O); return;
        case 64: forward_walk_any<64>(g, in_, O); return;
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
      const NodeRows in_ = eng.data_rows(in[0], g), GO = eng.grad_rows(out, g), GX = eng.grad_rows(in[0], g);
      const bool set = ovw(0);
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
    const int64_t grain = symcon_node_grain(g.NA);
    TM_PARALLEL_FOR_DYN_GRAIN(grain)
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
    const int64_t grain = symcon_node_grain(g.NA);
    TM_PARALLEL_FOR_DYN_GRAIN(grain)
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
