#pragma once
// Symmetric contraction as a sparse polynomial program per element.
//
// For each output block (irrep L) and element z:
//   out[M][u] = sum_{(M, mono) pairs} coef_z[pair][u] * prod_{i in mono} x[i][u]
// Monomials are built from a parent (one fewer factor) times one component,
// shared across all outputs; the backward pass is one reverse sweep.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#include "ops_common.hpp"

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
  // CPU walk (#23, O6): pairs of monomial m are [mono_ptr[m], mono_ptr[m+1]); slot[m] is the row of a stored
  // (non-leaf) monomial, -1 for a leaf, whose value and gradient are formed inline from its parent
  std::vector<int64_t> mono_ptr;
  std::vector<int32_t> slot;
  int64_t n_store = 0;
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
      B.mono_ptr.assign(size_t(B.n_mono + 1), 0);
      for (int64_t q = 0; q < P; ++q) B.mono_ptr[size_t(B.pmono[size_t(q)]) + 1]++;
      for (int64_t m = 0; m < B.n_mono; ++m) B.mono_ptr[size_t(m + 1)] += B.mono_ptr[size_t(m)];
      std::vector<char> has_child(size_t(B.n_mono), 0);
      for (int64_t m = 0; m < B.n_mono; ++m)
        if (B.parent[size_t(m)] >= 0) has_child[size_t(B.parent[size_t(m)])] = 1;
      B.slot.assign(size_t(B.n_mono), -1);
      B.n_store = 0;
      for (int64_t m = 0; m < B.n_mono; ++m)
        if (has_child[size_t(m)]) B.slot[size_t(m)] = int32_t(B.n_store++);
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

  void forward_all(Engine& eng, const Graph& g) {  // every monomial stored (TM_SYMCON=0, A/B reference)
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

  void backward_all(Engine& eng, const Graph& g) {  // every monomial stored (TM_SYMCON=0)
    Value& Xv = eng.val(in[0]);
    if (!Xv.needs_grad) return;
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

  // Leaves inline (#23, O6): only monomials with children are stored; a leaf's value (forward) and gradient
  // (backward) are formed from its parent when the walk reaches it and used at once. The sums run in the same
  // order as forward_all/backward_all, so the results are identical; the channel count is a compile-time
  // constant for C = 128/64/32 (0: runtime C).
  static int walk_mode() {  // TM_SYMCON: 0 every monomial stored, 1 leaves inline, 2 leaves inline, node blocks
    static const int mode = [] {
      const char* v = std::getenv("TM_SYMCON");
      return v && *v ? std::atoi(v) : 1;
    }();
    return mode;
  }
  static bool inline_leaves() { return walk_mode() != 0; }
  void forward(Engine& eng, const Graph& g) override {
    if (!inline_leaves()) return forward_all(eng, g);
    if (walk_mode() == 2) {
      switch (C) {
        case 128: return forward_blk<128>(eng, g);
        case 64: return forward_blk<64>(eng, g);
        case 32: return forward_blk<32>(eng, g);
        default: return forward_blk<0>(eng, g);
      }
    }
    switch (C) {
      case 128: return forward_leaf<128>(eng, g);
      case 64: return forward_leaf<64>(eng, g);
      case 32: return forward_leaf<32>(eng, g);
      default: return forward_leaf<0>(eng, g);
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    if (!inline_leaves()) return backward_all(eng, g);
    if (walk_mode() == 2) {
      switch (C) {
        case 128: return backward_blk<128>(eng, g);
        case 64: return backward_blk<64>(eng, g);
        case 32: return backward_blk<32>(eng, g);
        default: return backward_blk<0>(eng, g);
      }
    }
    switch (C) {
      case 128: return backward_leaf<128>(eng, g);
      case 64: return backward_leaf<64>(eng, g);
      case 32: return backward_leaf<32>(eng, g);
      default: return backward_leaf<0>(eng, g);
    }
  }

  template <int CC>
  void forward_leaf(Engine& eng, const Graph& g) {
    const int64_t N = g.N, Cn = CC ? CC : C;
    const real* in_ = eng.val(in[0]).data.data();
    real* O = eng.val(out).data.data();
    int64_t max_store = 1;
    for (auto& B : blocks) max_store = std::max(max_store, B.n_store);
    TM_PARALLEL_FOR_DYN
    for (int64_t n = 0; n < g.NA; ++n) {  // a domain's skipped ghost rows: not computed
      thread_local std::vector<real> X, V, T;
      X.resize(size_t(n_comp * Cn));
      V.resize(size_t(max_store * Cn));
      T.resize(size_t(Cn));
      gather(in_, N, n, X.data());
      const int slot = el_slot[agnostic ? 0 : g.species[n]];
      for (size_t b = 0; b < blocks.size(); ++b) {
        const Block& B = blocks[b];
        const auto& Bo = ir_out.b[b];
        const int64_t d = 2 * B.L + 1;
        real* o = O + N * Bo.off + n * d * Cn;
        std::fill(o, o + d * Cn, real(0));
        const int64_t P = int64_t(B.pM.size());
        const real* cf = B.coef.data() + int64_t(slot) * P * Cn;
        for (int64_t m = 0; m < B.n_mono; ++m) {
          const int32_t s = B.slot[size_t(m)];
          const int64_t q0 = B.mono_ptr[size_t(m)], q1 = B.mono_ptr[size_t(m + 1)];
          if (s < 0 && q0 == q1) continue;  // a leaf without outputs
          real* __restrict v = s >= 0 ? V.data() + int64_t(s) * Cn : T.data();
          const real* __restrict x = X.data() + int64_t(B.last[size_t(m)]) * Cn;
          const int32_t par = B.parent[size_t(m)];
          if (par < 0) {
            std::memcpy(v, x, size_t(Cn) * sizeof(real));
          } else {
            const real* __restrict pv = V.data() + int64_t(B.slot[size_t(par)]) * Cn;
            for (int64_t u = 0; u < Cn; ++u) v[u] = pv[u] * x[u];
          }
          for (int64_t q = q0; q < q1; ++q) {
            const real* __restrict c = cf + q * Cn;
            real* __restrict oo = o + int64_t(B.pM[size_t(q)]) * Cn;
            for (int64_t u = 0; u < Cn; ++u) oo[u] += c[u] * v[u];
          }
        }
      }
    }
  }

  template <int CC>
  void backward_leaf(Engine& eng, const Graph& g) {
    Value& Xv = eng.val(in[0]);
    if (!Xv.needs_grad) return;
    const int64_t N = g.N, Cn = CC ? CC : C;
    const real* GO = eng.val(out).grad.data();
    real* GX = Xv.grad.data();
    const bool set = ovw(0);
    int64_t max_store = 1;
    for (auto& B : blocks) max_store = std::max(max_store, B.n_store);
    TM_PARALLEL_FOR_DYN
    for (int64_t n = 0; n < g.NA; ++n) {  // a domain's skipped ghost rows: not computed
      thread_local std::vector<real> X, V, GV, GXl, T;
      X.resize(size_t(n_comp * Cn));
      V.resize(size_t(max_store * Cn));
      GV.resize(size_t(max_store * Cn));
      T.resize(size_t(Cn));
      GXl.assign(size_t(n_comp * Cn), real(0));
      gather(Xv.data.data(), N, n, X.data());
      const int slot = el_slot[agnostic ? 0 : g.species[n]];
      for (size_t b = 0; b < blocks.size(); ++b) {
        const Block& B = blocks[b];
        const auto& Bo = ir_out.b[b];
        const int64_t d = 2 * B.L + 1;
        const real* go = GO + N * Bo.off + n * d * Cn;
        const int64_t P = int64_t(B.pM.size());
        const real* cf = B.coef.data() + int64_t(slot) * P * Cn;
        // stored monomials: values, and their own pairs' share of the gradient
        for (int64_t m = 0; m < B.n_mono; ++m) {
          const int32_t s = B.slot[size_t(m)];
          if (s < 0) continue;
          real* __restrict v = V.data() + int64_t(s) * Cn;
          const real* __restrict x = X.data() + int64_t(B.last[size_t(m)]) * Cn;
          const int32_t par = B.parent[size_t(m)];
          if (par < 0) {
            std::memcpy(v, x, size_t(Cn) * sizeof(real));
          } else {
            const real* __restrict pv = V.data() + int64_t(B.slot[size_t(par)]) * Cn;
            for (int64_t u = 0; u < Cn; ++u) v[u] = pv[u] * x[u];
          }
          real* __restrict gv = GV.data() + int64_t(s) * Cn;
          std::fill(gv, gv + Cn, real(0));
          for (int64_t q = B.mono_ptr[size_t(m)]; q < B.mono_ptr[size_t(m + 1)]; ++q) {
            const real* __restrict c = cf + q * Cn;
            const real* __restrict gm = go + int64_t(B.pM[size_t(q)]) * Cn;
            for (int64_t u = 0; u < Cn; ++u) gv[u] += c[u] * gm[u];
          }
        }
        // reverse sweep: a leaf's gradient from its pairs, then into its last factor and its parent
        for (int64_t m = B.n_mono - 1; m >= 0; --m) {
          const int32_t s = B.slot[size_t(m)];
          const int64_t q0 = B.mono_ptr[size_t(m)], q1 = B.mono_ptr[size_t(m + 1)];
          real* __restrict gv;
          if (s >= 0) {
            gv = GV.data() + int64_t(s) * Cn;
          } else {
            if (q0 == q1) continue;  // a leaf without outputs: zero gradient
            gv = T.data();
            std::fill(gv, gv + Cn, real(0));
            for (int64_t q = q0; q < q1; ++q) {
              const real* __restrict c = cf + q * Cn;
              const real* __restrict gm = go + int64_t(B.pM[size_t(q)]) * Cn;
              for (int64_t u = 0; u < Cn; ++u) gv[u] += c[u] * gm[u];
            }
          }
          real* __restrict gx = GXl.data() + int64_t(B.last[size_t(m)]) * Cn;
          const int32_t par = B.parent[size_t(m)];
          if (par < 0) {
            for (int64_t u = 0; u < Cn; ++u) gx[u] += gv[u];
          } else {
            const int64_t ps = int64_t(B.slot[size_t(par)]) * Cn;
            const real* __restrict pv = V.data() + ps;
            const real* __restrict x = X.data() + int64_t(B.last[size_t(m)]) * Cn;
            real* __restrict gp = GV.data() + ps;
            for (int64_t u = 0; u < Cn; ++u) {
              gx[u] += gv[u] * pv[u];
              gp[u] += gv[u] * x[u];
            }
          }
        }
      }
      for (int64_t i = 0; i < n_comp; ++i) {
        const auto& Bi = ir_in.b[comp_block[i]];
        const int64_t dd = 2 * Bi.l + 1;
        real* dst = GX + N * Bi.off + (n * dd + comp_m[i]) * Cn;
        const real* src = GXl.data() + i * Cn;
        if (set)
          std::memcpy(dst, src, size_t(Cn) * sizeof(real));
        else
          for (int64_t u = 0; u < Cn; ++u) dst[u] += src[u];
      }
    }
  }

  // Node blocks (TM_SYMCON=2): up to kNB consecutive nodes of one element share every coefficient-row load.
  // Per node the sums run in the same order as forward_leaf/backward_leaf (identical results).
  static constexpr int kNB = 4;
  std::vector<int64_t> node_blocks(const Graph& g) const {
    std::vector<int64_t> starts;  // block start rows; block i is [starts[i], starts[i+1]) (same element)
    for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r) {
      const int64_t a = g.elem_ptr[r], b = std::min(g.elem_ptr[r + 1], g.NA);
      for (int64_t n = a; n < b; n += kNB) starts.push_back(n), starts.push_back(std::min(b, n + kNB));
    }
    return starts;  // pairs (begin, end)
  }

  template <int CC>
  void forward_blk(Engine& eng, const Graph& g) {
    const int64_t N = g.N, Cn = CC ? CC : C;
    const real* in_ = eng.val(in[0]).data.data();
    real* O = eng.val(out).data.data();
    int64_t max_store = 1;
    for (auto& B : blocks) max_store = std::max(max_store, B.n_store);
    const std::vector<int64_t> nb_ = node_blocks(g);
    const int64_t n_blk = int64_t(nb_.size() / 2);
    TM_PARALLEL_FOR_DYN
    for (int64_t ib = 0; ib < n_blk; ++ib) {
      const int64_t n0 = nb_[size_t(2 * ib)], nn = nb_[size_t(2 * ib + 1)] - n0;
      thread_local std::vector<real> X, V, T;
      X.resize(size_t(kNB * n_comp * Cn));
      V.resize(size_t(kNB * max_store * Cn));
      T.resize(size_t(kNB * Cn));
      for (int64_t k = 0; k < nn; ++k) gather(in_, N, n0 + k, X.data() + k * n_comp * Cn);
      const int slot = el_slot[agnostic ? 0 : g.species[n0]];
      for (size_t b = 0; b < blocks.size(); ++b) {
        const Block& B = blocks[b];
        const auto& Bo = ir_out.b[b];
        const int64_t d = 2 * B.L + 1;
        real* o0 = O + N * Bo.off + n0 * d * Cn;
        std::fill(o0, o0 + nn * d * Cn, real(0));
        const int64_t P = int64_t(B.pM.size());
        const real* cf = B.coef.data() + int64_t(slot) * P * Cn;
        for (int64_t m = 0; m < B.n_mono; ++m) {
          const int32_t s = B.slot[size_t(m)];
          const int64_t q0 = B.mono_ptr[size_t(m)], q1 = B.mono_ptr[size_t(m + 1)];
          if (s < 0 && q0 == q1) continue;
          const int32_t par = B.parent[size_t(m)];
          for (int64_t k = 0; k < nn; ++k) {
            real* __restrict v = s >= 0 ? V.data() + (k * max_store + s) * Cn : T.data() + k * Cn;
            const real* __restrict x = X.data() + (k * n_comp + B.last[size_t(m)]) * Cn;
            if (par < 0) {
              std::memcpy(v, x, size_t(Cn) * sizeof(real));
            } else {
              const real* __restrict pv = V.data() + (k * max_store + B.slot[size_t(par)]) * Cn;
              for (int64_t u = 0; u < Cn; ++u) v[u] = pv[u] * x[u];
            }
          }
          for (int64_t q = q0; q < q1; ++q) {
            const real* __restrict c = cf + q * Cn;
            for (int64_t k = 0; k < nn; ++k) {
              const real* __restrict v = s >= 0 ? V.data() + (k * max_store + s) * Cn : T.data() + k * Cn;
              real* __restrict oo = o0 + (k * d + B.pM[size_t(q)]) * Cn;
              for (int64_t u = 0; u < Cn; ++u) oo[u] += c[u] * v[u];
            }
          }
        }
      }
    }
  }

  template <int CC>
  void backward_blk(Engine& eng, const Graph& g) {
    Value& Xv = eng.val(in[0]);
    if (!Xv.needs_grad) return;
    const int64_t N = g.N, Cn = CC ? CC : C;
    const real* GO = eng.val(out).grad.data();
    real* GX = Xv.grad.data();
    const bool set = ovw(0);
    int64_t max_store = 1;
    for (auto& B : blocks) max_store = std::max(max_store, B.n_store);
    const std::vector<int64_t> nb_ = node_blocks(g);
    const int64_t n_blk = int64_t(nb_.size() / 2);
    TM_PARALLEL_FOR_DYN
    for (int64_t ib = 0; ib < n_blk; ++ib) {
      const int64_t n0 = nb_[size_t(2 * ib)], nn = nb_[size_t(2 * ib + 1)] - n0;
      thread_local std::vector<real> X, V, GV, GXl, T;
      X.resize(size_t(kNB * n_comp * Cn));
      V.resize(size_t(kNB * max_store * Cn));
      GV.resize(size_t(kNB * max_store * Cn));
      T.resize(size_t(kNB * Cn));
      GXl.assign(size_t(kNB * n_comp * Cn), real(0));
      for (int64_t k = 0; k < nn; ++k) gather(Xv.data.data(), N, n0 + k, X.data() + k * n_comp * Cn);
      const int slot = el_slot[agnostic ? 0 : g.species[n0]];
      for (size_t b = 0; b < blocks.size(); ++b) {
        const Block& B = blocks[b];
        const auto& Bo = ir_out.b[b];
        const int64_t d = 2 * B.L + 1;
        const real* go0 = GO + N * Bo.off + n0 * d * Cn;
        const int64_t P = int64_t(B.pM.size());
        const real* cf = B.coef.data() + int64_t(slot) * P * Cn;
        for (int64_t m = 0; m < B.n_mono; ++m) {
          const int32_t s = B.slot[size_t(m)];
          if (s < 0) continue;
          const int32_t par = B.parent[size_t(m)];
          for (int64_t k = 0; k < nn; ++k) {
            real* __restrict v = V.data() + (k * max_store + s) * Cn;
            const real* __restrict x = X.data() + (k * n_comp + B.last[size_t(m)]) * Cn;
            if (par < 0) {
              std::memcpy(v, x, size_t(Cn) * sizeof(real));
            } else {
              const real* __restrict pv = V.data() + (k * max_store + B.slot[size_t(par)]) * Cn;
              for (int64_t u = 0; u < Cn; ++u) v[u] = pv[u] * x[u];
            }
            real* __restrict gv = GV.data() + (k * max_store + s) * Cn;
            std::fill(gv, gv + Cn, real(0));
          }
          for (int64_t q = B.mono_ptr[size_t(m)]; q < B.mono_ptr[size_t(m + 1)]; ++q) {
            const real* __restrict c = cf + q * Cn;
            for (int64_t k = 0; k < nn; ++k) {
              real* __restrict gv = GV.data() + (k * max_store + s) * Cn;
              const real* __restrict gm = go0 + (k * d + B.pM[size_t(q)]) * Cn;
              for (int64_t u = 0; u < Cn; ++u) gv[u] += c[u] * gm[u];
            }
          }
        }
        for (int64_t m = B.n_mono - 1; m >= 0; --m) {
          const int32_t s = B.slot[size_t(m)];
          const int64_t q0 = B.mono_ptr[size_t(m)], q1 = B.mono_ptr[size_t(m + 1)];
          if (s < 0) {
            if (q0 == q1) continue;
            std::fill(T.begin(), T.begin() + nn * Cn, real(0));
            for (int64_t q = q0; q < q1; ++q) {
              const real* __restrict c = cf + q * Cn;
              for (int64_t k = 0; k < nn; ++k) {
                real* __restrict gv = T.data() + k * Cn;
                const real* __restrict gm = go0 + (k * d + B.pM[size_t(q)]) * Cn;
                for (int64_t u = 0; u < Cn; ++u) gv[u] += c[u] * gm[u];
              }
            }
          }
          const int32_t par = B.parent[size_t(m)];
          for (int64_t k = 0; k < nn; ++k) {
            const real* __restrict gv = s >= 0 ? GV.data() + (k * max_store + s) * Cn : T.data() + k * Cn;
            real* __restrict gx = GXl.data() + (k * n_comp + B.last[size_t(m)]) * Cn;
            if (par < 0) {
              for (int64_t u = 0; u < Cn; ++u) gx[u] += gv[u];
            } else {
              const int64_t ps = (k * max_store + B.slot[size_t(par)]) * Cn;
              const real* __restrict pv = V.data() + ps;
              const real* __restrict x = X.data() + (k * n_comp + B.last[size_t(m)]) * Cn;
              real* __restrict gp = GV.data() + ps;
              for (int64_t u = 0; u < Cn; ++u) {
                gx[u] += gv[u] * pv[u];
                gp[u] += gv[u] * x[u];
              }
            }
          }
        }
      }
      for (int64_t k = 0; k < nn; ++k)
        for (int64_t i = 0; i < n_comp; ++i) {
          const auto& Bi = ir_in.b[comp_block[i]];
          const int64_t dd = 2 * Bi.l + 1;
          real* dst = GX + N * Bi.off + ((n0 + k) * dd + comp_m[i]) * Cn;
          const real* src = GXl.data() + (k * n_comp + i) * Cn;
          if (set)
            std::memcpy(dst, src, size_t(Cn) * sizeof(real));
          else
            for (int64_t u = 0; u < Cn; ++u) dst[u] += src[u];
        }
    }
  }
};

TM_PREC_END

}  // namespace turbomace
