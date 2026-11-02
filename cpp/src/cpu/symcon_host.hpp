#pragma once
// Symmetric contraction as a sparse polynomial program per element.
//
// For each output block (irrep L) and element z:
//   out[M][u] = sum_{(M, mono) pairs} coef_z[pair][u] * prod_{i in mono} x[i][u]
// Monomials are built from a parent (one fewer factor) times one component,
// shared across all outputs; the backward pass is one reverse sweep.
#include <algorithm>
#include <cstring>
#include <map>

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

  void forward(Engine& eng, const Graph& g) override {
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

  void backward(Engine& eng, const Graph& g) override {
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
};

TM_PREC_END

}  // namespace turbomace
