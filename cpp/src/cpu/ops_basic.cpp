// Node-level ops of the CPU backend: embed, linear, element linear, add, act,
// edge_sum, node_div, zbl, energy.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "ops_common.hpp"

namespace turbomace {

TM_PREC_BEGIN
namespace {

// ---------------------------------------------------------------- embed
struct EmbedOp : Op {
  Irreps ir;
  std::vector<real> table;  // [n_el, D]
  EmbedOp(const Params& p)
      : ir(Irreps::from(p.ints("irreps_out"))), table(cvt<real>(p.reals("table"))) {}
  std::string name() const override { return "embed"; }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = ir;
  }
  void forward(Engine& eng, const Graph& g) override {
    real* o = eng.val(out).data.data();
    const int64_t D = ir.dim;  // single scalar block
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.N; ++n)
      std::memcpy(o + n * D, table.data() + int64_t(g.species[n]) * D, D * sizeof(real));
  }
};

// ---------------------------------------------------------------- linear
struct LinearOp : Op {
  Irreps ir_in, ir_out;
  std::vector<std::pair<int, int>> paths;
  std::vector<std::vector<real>> W;     // [mi, mo]
  std::vector<std::pair<int, std::vector<real>>> bias;
  bool per_elem;
  int n_el = 0;
  LinearOp(const Params& p, bool elem) : per_elem(elem) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    const auto& pp = p.ints("paths");
    for (size_t k = 0; k < pp.size() / 2; ++k) {
      paths.push_back({int(pp[2 * k]), int(pp[2 * k + 1])});
      W.push_back(cvt<real>(p.reals("w" + std::to_string(k))));
    }
    if (p.has("bias_blocks"))
      for (auto bo : p.ints("bias_blocks"))
        bias.push_back({int(bo), cvt<real>(p.reals("b" + std::to_string(bo)))});
    if (per_elem) n_el = int(p.i("n_el"));
    std::vector<char> src(ir_in.b.size(), 0);
    for (auto& pq : paths) src[size_t(pq.first)] = 1;
    covers_input = std::all_of(src.begin(), src.end(), [](char c) { return c != 0; });
  }
  bool covers_input = false;  // every input block is the source of a path: backward can write all of dE/dx
  bool may_overwrite(int q) const override { return q == 0 && covers_input; }
  std::string name() const override { return per_elem ? "elem_linear" : "linear"; }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = ir_out;
  }
  // rows of block b for nodes [a, b): contiguous
  void forward(Engine& eng, const Graph& g) override {
    const real* x = eng.val(in[0]).data.data();
    Value& Yv = eng.val(out);
    real* y = Yv.data.data();
    const int64_t N = g.N, NA = g.NA;  // stride, rows processed
    row_segments(Yv, N, NA, [&](int64_t o, int64_t n) { std::fill(y + o, y + o + n, real(0)); });
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const real* X = x + N * Bi.off;
      real* Yb = y + N * Bo.off;
      if (!per_elem) {
        blas::gemm_rows(false, NA * d, Bo.mul, Bi.mul, 1.0, X, Bi.mul, W[k].data(), Bo.mul,
                   1.0, Yb, Bo.mul);
      } else {
        for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r) {  // range r: element r % n_el
          const int64_t a = g.elem_ptr[r], b = std::min(g.elem_ptr[r + 1], NA);
          if (b <= a) continue;
          const int64_t e = int64_t(r % size_t(g.n_el));
          blas::gemm_rows(false, (b - a) * d, Bo.mul, Bi.mul, 1.0, X + a * d * Bi.mul, Bi.mul,
                     W[k].data() + e * Bi.mul * Bo.mul, Bo.mul, 1.0,
                     Yb + a * d * Bo.mul, Bo.mul);
        }
      }
    }
    for (auto& bb : bias) {
      const auto& Bo = ir_out.b[bb.first];
      const real* bv = bb.second.data();
      real* Yb = y + N * Bo.off;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < NA; ++n)
        for (int u = 0; u < Bo.mul; ++u) Yb[n * Bo.mul + u] += bv[u];
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    Value& X = eng.val(in[0]);
    if (!X.needs_grad) return;
    const real* gy = eng.val(out).grad.data();
    real* gx = X.grad.data();
    const int64_t N = g.N, NA = g.NA;
    std::vector<char> written(ir_in.b.size(), 0);  // first-writer overwrite: beta 0 on a block's first path
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const double beta = ovw(0) && !written[size_t(bi)] ? 0.0 : 1.0;
      written[size_t(bi)] = 1;
      if (!per_elem) {
        blas::gemm_rows(true, NA * d, Bi.mul, Bo.mul, 1.0, gy + N * Bo.off, Bo.mul,
                   W[k].data(), Bo.mul, beta, gx + N * Bi.off, Bi.mul);
      } else {
        for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r) {  // range r: element r % n_el
          const int64_t a = g.elem_ptr[r], b = std::min(g.elem_ptr[r + 1], NA);
          if (b <= a) continue;
          const int64_t e = int64_t(r % size_t(g.n_el));
          blas::gemm_rows(true, (b - a) * d, Bi.mul, Bo.mul, 1.0,
                     gy + N * Bo.off + a * d * Bo.mul, Bo.mul,
                     W[k].data() + e * Bi.mul * Bo.mul, Bo.mul, beta,
                     gx + N * Bi.off + a * d * Bi.mul, Bi.mul);
        }
      }
    }
  }
};

// ---------------------------------------------------------------- add
struct AddOp : Op {
  std::string name() const override { return "add"; }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  void declare(Engine& eng) override {
    eng.val(out).kind = eng.val(in[0]).kind;
    eng.val(out).ir = eng.val(in[0]).ir;
    eng.val(out).cols = eng.val(in[0]).cols;
  }
  void forward(Engine& eng, const Graph& g) override {
    auto& a = eng.val(in[0]).data;
    auto& b = eng.val(in[1]).data;
    Value& O = eng.val(out);
    auto& o = O.data;
    row_segments(O, g.N, g.NA, [&](int64_t s, int64_t n) {
      TM_PARALLEL_FOR
      for (int64_t i = s; i < s + n; ++i) o[i] = a[i] + b[i];
    });
  }
  bool may_overwrite(int) const override { return in[0] != in[1]; }
  void backward(Engine& eng, const Graph& g) override {
    Value& O = eng.val(out);
    auto& go = O.grad;
    for (int k = 0; k < 2; ++k) {
      Value& v = eng.val(in[k]);
      if (!v.needs_grad) continue;
      const bool set = ovw(k);
      row_segments(O, g.N, g.NA, [&](int64_t s, int64_t n) {
        TM_PARALLEL_FOR
        for (int64_t i = s; i < s + n; ++i) v.grad[i] = set ? go[i] : v.grad[i] + go[i];
      });
    }
  }
};

// ---------------------------------------------------------------- act
struct ActOp : Op {
  int fn;
  real cst;
  ActOp(const Params& p) : fn(int(p.i("fn"))), cst(p.f("cst")) {}
  std::string name() const override { return "act"; }
  bool may_overwrite(int q) const override { return q == 0; }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = eng.val(in[0]).ir;
  }
  void forward(Engine& eng, const Graph& g) override {
    auto& x = eng.val(in[0]).data;
    Value& Y = eng.val(out);
    auto& y = Y.data;
    row_segments(Y, g.N, g.NA, [&](int64_t s, int64_t n) {
      TM_PARALLEL_FOR
      for (int64_t i = s; i < s + n; ++i) y[i] = cst * act_f(fn, x[i]);
    });
  }
  void backward(Engine& eng, const Graph& g) override {
    Value& X = eng.val(in[0]);
    if (!X.needs_grad) return;
    Value& Y = eng.val(out);
    auto& gy = Y.grad;
    const bool set = ovw(0);
    row_segments(Y, g.N, g.NA, [&](int64_t s, int64_t n) {
      TM_PARALLEL_FOR
      for (int64_t i = s; i < s + n; ++i) {
        const real d = gy[i] * cst * act_df(fn, X.data[i]);
        X.grad[i] = set ? d : X.grad[i] + d;
      }
    });
  }
};

// ---------------------------------------------------------------- gate
// out scalars = act_s(x[:ns]); gated block k = x_k * act_g(gate[goff_k + u])
struct GateOp : Op {
  Irreps ir_in, ir_out;
  int ns;
  int fs, fg;
  real cs, cg;
  std::vector<std::array<int64_t, 3>> gated;  // in_block, out_block, gate offset
  GateOp(const Params& p) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    ns = int(p.i("n_scalars"));
    fs = int(p.ints("acts")[0]);
    fg = int(p.ints("acts")[1]);
    cs = p.reals("csts")[0];
    cg = p.reals("csts")[1];
    const auto& gg = p.ints("gated");
    for (size_t k = 0; k + 2 < gg.size(); k += 3) gated.push_back({gg[k], gg[k + 1], gg[k + 2]});
  }
  std::string name() const override { return "gate"; }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = ir_out;
  }
  void forward(Engine& eng, const Graph& g) override {
    const real* x = eng.val(in[0]).data.data();
    real* y = eng.val(out).data.data();
    const int64_t N = g.N, S0 = ir_in.b[0].mul;
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.NA; ++n) {
      const real* s = x + n * S0;  // block 0 is scalar: [N, 1, ns+ng]
      thread_local std::vector<real> ga;
      ga.resize(size_t(S0 - ns));
      for (int u = 0; u < ns; ++u) y[n * ns + u] = cs * act_f(fs, s[u]);
      for (int64_t u = 0; u < S0 - ns; ++u) ga[size_t(u)] = cg * act_f(fg, s[ns + u]);  // each gate once
      for (auto& gk : gated) {
        const auto& Bi = ir_in.b[gk[0]];
        const auto& Bo = ir_out.b[gk[1]];
        const int64_t d = 2 * Bi.l + 1, mul = Bi.mul;
        const real* xb = x + N * Bi.off + n * d * mul;
        real* yb = y + N * Bo.off + n * d * mul;
        const real* gb = ga.data() + gk[2];
        for (int64_t m = 0; m < d; ++m)
          for (int64_t u = 0; u < mul; ++u) yb[m * mul + u] = xb[m * mul + u] * gb[u];
      }
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    Value& X = eng.val(in[0]);
    if (!X.needs_grad) return;
    const real* x = X.data.data();
    real* gx = X.grad.data();
    const real* gy = eng.val(out).grad.data();
    const int64_t N = g.N, S0 = ir_in.b[0].mul;
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.NA; ++n) {
      const real* s = x + n * S0;
      real* gs = gx + n * S0;
      for (int u = 0; u < ns; ++u) gs[u] += gy[n * ns + u] * cs * act_df(fs, s[u]);
      for (auto& gk : gated) {
        const auto& Bi = ir_in.b[gk[0]];
        const auto& Bo = ir_out.b[gk[1]];
        const int64_t d = 2 * Bi.l + 1, mul = Bi.mul;
        const real* xb = x + N * Bi.off + n * d * mul;
        real* gxb = gx + N * Bi.off + n * d * mul;
        const real* gyb = gy + N * Bo.off + n * d * mul;
        for (int64_t u = 0; u < mul; ++u) {
          const real z = s[ns + gk[2] + u];
          const real a = cg * act_f(fg, z), da = cg * act_df(fg, z);
          real acc = 0;
          for (int64_t m = 0; m < d; ++m) {
            gxb[m * mul + u] += gyb[m * mul + u] * a;
            acc += gyb[m * mul + u] * xb[m * mul + u];
          }
          gs[ns + gk[2] + u] += acc * da;
        }
      }
    }
  }
};

// ---------------------------------------------------------------- nl_gate
// The NonLinear interaction block's node_div -> add -> gate chain in one pass (#23, turbomace.lowering.fuse_nl_gate):
// y = gate(x), x = m1 / (a rho + b) + res; in = [m1, rho, res]. res may hold only some of x's blocks
// (res_blocks[j] = the x block res block j adds to); x is never stored, the backward recomputes it.
struct NlGateOp : GateOp {
  real a, b;
  std::vector<int64_t> res_blocks;
  std::vector<int> rmap;  // x block -> res block or -1
  NlGateOp(const Params& p) : GateOp(p), a(real(p.f("a"))), b(real(p.f("b"))), res_blocks(p.ints("res_blocks")) {
    rmap.assign(ir_in.b.size(), -1);
    for (size_t j = 0; j < res_blocks.size(); ++j) {
      if (res_blocks[j] < 0 || res_blocks[j] >= int64_t(ir_in.b.size()))
        throw std::runtime_error("nl_gate: res block out of range");
      rmap[size_t(res_blocks[j])] = int(j);
    }
    std::vector<char> cov(ir_in.b.size(), 0);
    cov[0] = 1;
    for (auto& gk : gated) cov[size_t(gk[0])] = 1;
    if (ir_in.b[0].l != 0 || !std::all_of(cov.begin(), cov.end(), [](char c) { return c != 0; }))
      throw std::runtime_error("nl_gate: every non-scalar input block must be gated");
  }
  std::string name() const override { return "nl_gate"; }
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }
  bool may_overwrite(int) const override { return in[0] != in[1] && in[0] != in[2] && in[1] != in[2]; }
  void declare(Engine& eng) override {
    GateOp::declare(eng);
    const Irreps& im = eng.val(in[0]).ir;
    const Irreps& ir = eng.val(in[2]).ir;
    bool ok = im.b.size() == ir_in.b.size() && ir.b.size() == res_blocks.size();
    for (size_t k = 0; ok && k < im.b.size(); ++k) ok = im.b[k].mul == ir_in.b[k].mul && im.b[k].l == ir_in.b[k].l;
    for (size_t j = 0; ok && j < res_blocks.size(); ++j)
      ok = ir.b[j].mul == ir_in.b[size_t(res_blocks[j])].mul && ir.b[j].l == ir_in.b[size_t(res_blocks[j])].l;
    if (!ok) throw std::runtime_error("nl_gate: input irreps do not match the gate");
  }
  // rows of x block k for node n: m1 + N off + n w, res likewise (nullptr when res has no such block)
  void forward(Engine& eng, const Graph& g) override {
    const Value& M = eng.val(in[0]);
    const Value& Rs = eng.val(in[2]);
    const real* rho = eng.val(in[1]).data.data();
    real* y = eng.val(out).data.data();
    const int64_t N = g.N, S0 = ir_in.b[0].mul, ng = S0 - ns;
    const int r0 = rmap[0];
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.NA; ++n) {
      const real inv = real(1) / (a * rho[n] + b);
      thread_local std::vector<real> xs, ga;
      xs.resize(size_t(S0));
      ga.resize(size_t(ng));
      const real* m0 = M.data.data() + n * S0;
      if (r0 >= 0) {
        const real* q0 = Rs.data.data() + N * Rs.ir.b[size_t(r0)].off + n * S0;
        for (int64_t u = 0; u < S0; ++u) xs[size_t(u)] = m0[u] * inv + q0[u];
      } else {
        for (int64_t u = 0; u < S0; ++u) xs[size_t(u)] = m0[u] * inv;
      }
      for (int u = 0; u < ns; ++u) y[n * ns + u] = cs * act_f(fs, xs[size_t(u)]);
      for (int64_t u = 0; u < ng; ++u) ga[size_t(u)] = cg * act_f(fg, xs[size_t(ns + u)]);
      for (auto& gk : gated) {
        const auto& Bi = ir_in.b[gk[0]];
        const auto& Bo = ir_out.b[gk[1]];
        const int64_t d = 2 * Bi.l + 1, mul = Bi.mul, w = d * mul;
        const real* xb = M.data.data() + N * Bi.off + n * w;
        real* yb = y + N * Bo.off + n * w;
        const real* gb = ga.data() + gk[2];
        const int rj = rmap[size_t(gk[0])];
        if (rj >= 0) {
          const real* qb = Rs.data.data() + N * Rs.ir.b[size_t(rj)].off + n * w;
          for (int64_t m = 0; m < d; ++m)
            for (int64_t u = 0; u < mul; ++u) yb[m * mul + u] = (xb[m * mul + u] * inv + qb[m * mul + u]) * gb[u];
        } else {
          for (int64_t m = 0; m < d; ++m)
            for (int64_t u = 0; u < mul; ++u) yb[m * mul + u] = (xb[m * mul + u] * inv) * gb[u];
        }
      }
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    Value& M = eng.val(in[0]);
    Value& Rh = eng.val(in[1]);
    Value& Rs = eng.val(in[2]);
    if (!M.needs_grad && !Rh.needs_grad && !Rs.needs_grad) return;
    const real* gy = eng.val(out).grad.data();
    const real* rho = Rh.data.data();
    const int64_t N = g.N, S0 = ir_in.b[0].mul;
    const bool set_m = ovw(0), set_r = ovw(2), set_rho = ovw(1);
    const bool gm = M.needs_grad, gr = Rs.needs_grad, grh = Rh.needs_grad;
    auto put = [](real* p, real v, bool set) { *p = set ? v : *p + v; };
    int64_t maxmul = 1;
    for (auto& gk : gated) maxmul = std::max<int64_t>(maxmul, ir_in.b[gk[0]].mul);
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.NA; ++n) {
      const real inv = real(1) / (a * rho[n] + b);
      thread_local std::vector<real> xs, gxs, ag, dg, acc, rs;
      xs.resize(size_t(S0));
      gxs.resize(size_t(S0));
      ag.resize(size_t(S0 - ns));
      dg.resize(size_t(S0 - ns));
      acc.resize(size_t(maxmul));
      rs.assign(size_t(maxmul), real(0));  // per channel: sum of dE/dx * m1 / (a rho + b) over the gated blocks
      const real* m0 = M.data.data() + n * S0;
      const int r0 = rmap[0];
      const real* q0 = r0 >= 0 ? Rs.data.data() + N * Rs.ir.b[size_t(r0)].off + n * S0 : nullptr;
      for (int64_t u = 0; u < S0; ++u) xs[size_t(u)] = q0 ? m0[u] * inv + q0[u] : m0[u] * inv;
      for (int u = 0; u < ns; ++u) gxs[size_t(u)] = gy[n * ns + u] * cs * act_df(fs, xs[size_t(u)]);
      for (int64_t u = 0; u < S0 - ns; ++u) {
        ag[size_t(u)] = cg * act_f(fg, xs[size_t(ns + u)]);
        dg[size_t(u)] = cg * act_df(fg, xs[size_t(ns + u)]);
      }
      for (auto& gk : gated) {
        const auto& Bi = ir_in.b[gk[0]];
        const auto& Bo = ir_out.b[gk[1]];
        const int64_t d = 2 * Bi.l + 1, mul = Bi.mul, w = d * mul;
        const real* xb = M.data.data() + N * Bi.off + n * w;
        const real* gyb = gy + N * Bo.off + n * w;
        real* gmb = gm ? M.grad.data() + N * Bi.off + n * w : nullptr;
        const int rj = rmap[size_t(gk[0])];
        const real* qb = rj >= 0 ? Rs.data.data() + N * Rs.ir.b[size_t(rj)].off + n * w : nullptr;
        real* grb = rj >= 0 && gr ? Rs.grad.data() + N * Rs.ir.b[size_t(rj)].off + n * w : nullptr;
        const real* agb = ag.data() + gk[2];
        real* ac = acc.data();
        real* rr = rs.data();
        std::fill(ac, ac + mul, real(0));
        for (int64_t m = 0; m < d; ++m) {  // contiguous over channels
          const real* xr = xb + m * mul;
          const real* gyr = gyb + m * mul;
          const real* qr = qb ? qb + m * mul : nullptr;
          for (int64_t u = 0; u < mul; ++u) {
            const real xm = xr[u] * inv;
            const real gx = gyr[u] * agb[u];
            ac[u] += gyr[u] * (qr ? xm + qr[u] : xm);
            rr[u] += gx * xm;
          }
          if (gmb)
            for (int64_t u = 0; u < mul; ++u) put(gmb + m * mul + u, gyr[u] * agb[u] * inv, set_m);
          if (grb)
            for (int64_t u = 0; u < mul; ++u) put(grb + m * mul + u, gyr[u] * agb[u], set_r);
        }
        for (int64_t u = 0; u < mul; ++u) gxs[size_t(ns + gk[2] + u)] = ac[u] * dg[size_t(gk[2] + u)];
      }
      real racc = 0;
      for (int64_t u = 0; u < maxmul; ++u) racc += rs[size_t(u)];
      real* gm0 = gm ? M.grad.data() + n * S0 : nullptr;
      real* gr0 = q0 && gr ? Rs.grad.data() + N * Rs.ir.b[size_t(r0)].off + n * S0 : nullptr;
      for (int64_t u = 0; u < S0; ++u) {
        const real gx = gxs[size_t(u)];
        racc += gx * (m0[u] * inv);
        if (gm0) put(gm0 + u, gx * inv, set_m);
        if (gr0) put(gr0 + u, gx, set_r);
      }
      if (grh) put(Rh.grad.data() + n, -a * racc * inv, set_rho);
    }
  }
};

// ---------------------------------------------------------------- edge_sum / node_div
struct EdgeSumOp : Op {
  int64_t col;
  EdgeSumOp(const Params& p) : col(p.i("col")) {}
  std::string name() const override { return "edge_sum"; }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeScalar;
    eng.val(out).cols = 1;
  }
  // d(column)/dr per edge, evaluated in the forward pass with the value (same table row, same arithmetic as the
  // backward's own evaluation), so the backward is a streaming pass (#23 density follow-up; TM_NODE_DIV=0: the
  // backward evaluates the table again)
  std::vector<real> dv;
  bool dv_ok = false;
  int64_t dv_na = -1;  // the rows the forward evaluated (the backward must see the same)
  static bool keep_dv() {
    static const bool on = [] { const char* v = std::getenv("TM_NODE_DIV"); return !(v && std::string(v) == "0"); }();
    return on;
  }
  size_t workspace_bytes() const override { return dv.capacity() * sizeof(real); }
  void release_workspace() override {
    std::vector<real>().swap(dv);
    dv_ok = false;
  }
  void forward(Engine& eng, const Graph& g) override {
    const RadialFn* R = get_radial(eng, in[0]);
    real* o = eng.val(out).data.data();
    dv_ok = keep_dv();
    dv_na = g.NA;
    if (dv_ok) {
      if (int64_t(dv.size()) < g.E) dv.resize(size_t(g.E));
      real* d = dv.data();
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < g.NA; ++n) {
        real s = 0, v;
        for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
          R->eval(g, e, col, 1, &v, &d[e]);
          s += v;
        }
        o[n] = s;
      }
      return;
    }
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.NA; ++n) {
      real s = 0, v;
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        R->eval(g, e, col, 1, &v, nullptr);
        s += v;
      }
      o[n] = s;
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    const RadialFn* R = get_radial(eng, in[0]);
    const real* go = eng.val(out).grad.data();
    real* gr = eng.val(eng.r_id).grad.data();
    if (dv_ok && dv_na == g.NA) {
      dv_ok = false;
      const real* d = dv.data();
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < g.NA; ++n)
        for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) gr[e] += go[n] * d[e];
      return;
    }
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.NA; ++n)
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        real v, dv;
        R->eval(g, e, col, 1, &v, &dv);
        gr[e] += go[n] * dv;
      }
  }
};

struct NodeDivOp : Op {
  real a, b;
  NodeDivOp(const Params& p) : a(p.f("a")), b(p.f("b")) {}
  std::string name() const override { return "node_div"; }
  bool may_overwrite(int) const override { return in[0] != in[1]; }
  void bwd_reads(std::vector<int>& v) const override {  // rho and its own output
    v.push_back(in[1]);
    v.push_back(out);
  }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = eng.val(in[0]).ir;
  }
  // TM_NODE_DIV=0: the per-block loops below (one parallel region per irreps block, a scratch vector for
  // dE/drho); otherwise one parallel region over nodes doing every block (#23 density follow-up), same arithmetic
  static bool fused() {
    static const bool on = [] { const char* v = std::getenv("TM_NODE_DIV"); return !(v && std::string(v) == "0"); }();
    return on;
  }
  void forward(Engine& eng, const Graph& g) override {
    const Value& X = eng.val(in[0]);
    const real* rho = eng.val(in[1]).data.data();
    real* y = eng.val(out).data.data();
    if (fused()) {
      const int nbk = int(X.ir.b.size());
      const real* xd = X.data.data();
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < g.NA; ++n) {
        const real inv = real(1) / (a * rho[n] + b);
        for (int bi = 0; bi < nbk; ++bi) {
          const int64_t w = X.ir.block_dim(bi), o = g.N * X.ir.b[size_t(bi)].off + n * w;
          const real* xb = xd + o;
          real* yb = y + o;
#pragma omp simd
          for (int64_t k = 0; k < w; ++k) yb[k] = xb[k] * inv;
        }
      }
      return;
    }
    for (size_t bi = 0; bi < X.ir.b.size(); ++bi) {
      const int64_t w = X.ir.block_dim(int(bi));
      const real* xb = X.data.data() + g.N * X.ir.b[bi].off;
      real* yb = y + g.N * X.ir.b[bi].off;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < g.NA; ++n) {
        const real inv = real(1) / (a * rho[n] + b);
        for (int64_t k = 0; k < w; ++k) yb[n * w + k] = xb[n * w + k] * inv;
      }
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    Value& X = eng.val(in[0]);
    Value& Rho = eng.val(in[1]);
    const real* gy = eng.val(out).grad.data();
    const real* y = eng.val(out).data.data();
    const bool set_x = ovw(0);
    if (fused()) {
      const int nbk = int(X.ir.b.size());
      const bool gxn = X.needs_grad, grn = Rho.needs_grad, set_r = ovw(1);
      real* gxd = gxn ? X.grad.data() : nullptr;
      real* grd = grn ? Rho.grad.data() : nullptr;
      const real* rd = Rho.data.data();
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < g.NA; ++n) {
        const real inv = real(1) / (a * rd[n] + b);
        real gr = 0;
        for (int bi = 0; bi < nbk; ++bi) {
          const int64_t w = X.ir.block_dim(bi), o = g.N * X.ir.b[size_t(bi)].off + n * w;
          const real* gyb = gy + o;
          const real* yb = y + o;
          if (gxn) {
            real* gxb = gxd + o;
            if (set_x) {
#pragma omp simd
              for (int64_t k = 0; k < w; ++k) gxb[k] = gyb[k] * inv;
            } else {
#pragma omp simd
              for (int64_t k = 0; k < w; ++k) gxb[k] = gxb[k] + gyb[k] * inv;
            }
          }
          if (grn) {
            // 8 interleaved partial sums combined in a fixed order (vectorisable, deterministic; the
            // sequential sum of TM_NODE_DIV=0 was latency bound)
            real p[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int64_t k = 0;
            for (; k + 8 <= w; k += 8)
#pragma omp simd
              for (int j = 0; j < 8; ++j) p[j] += gyb[k + j] * yb[k + j];
            for (; k < w; ++k) p[k & 7] += gyb[k] * yb[k];
            const real acc = ((p[0] + p[4]) + (p[1] + p[5])) + ((p[2] + p[6]) + (p[3] + p[7]));
            gr += -a * acc * inv;
          }
        }
        if (grn) grd[n] = set_r ? gr : grd[n] + gr;
      }
      return;
    }
    std::vector<real> grho(Rho.needs_grad ? g.N : 0, real(0));
    for (size_t bi = 0; bi < X.ir.b.size(); ++bi) {
      const int64_t w = X.ir.block_dim(int(bi));
      const int64_t base = g.N * X.ir.b[bi].off;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < g.NA; ++n) {
        const real inv = real(1) / (a * Rho.data[n] + b);
        real acc = 0;
        for (int64_t k = 0; k < w; ++k) {
          const real gg = gy[base + n * w + k];
          if (X.needs_grad) {
            real& gx = X.grad[base + n * w + k];
            gx = set_x ? gg * inv : gx + gg * inv;
          }
          acc += gg * y[base + n * w + k];
        }
        if (Rho.needs_grad) grho[n] += -a * acc * inv;
      }
    }
    if (Rho.needs_grad) {
      const bool set = ovw(1);
      for (int64_t n = 0; n < g.NA; ++n) Rho.grad[n] = set ? grho[n] : Rho.grad[n] + grho[n];
    }
  }
};

// ---------------------------------------------------------------- zbl
struct ZblOp : Op {
  std::vector<double> c, radii, Z;  // the short-range repulsion is evaluated in float64
  int p;
  double a_exp, a_pref;
  ZblOp(const Params& prm)
      : c(prm.reals("c")), radii(prm.reals("radii")), Z(prm.reals("Z")), p(int(prm.i("p"))),
        a_exp(prm.f("a_exp")), a_pref(prm.f("a_prefactor")) {
    const size_t n = Z.size();  // screening length per element pair, as edge() computed it per edge
    a_pair.resize(n * n);
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < n; ++j)
        a_pair[i * n + j] = a_pref * 0.529 / (std::pow(Z[i], a_exp) + std::pow(Z[j], a_exp));
  }
  std::vector<double> a_pair;
  double r_cut = 0;  // model cutoff: edges beyond it (Verlet skin) contribute nothing
  std::string name() const override { return "zbl"; }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  void prepare(Engine& eng, const Graph&) override { r_cut = eng.r_max; }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeScalar;
    eng.val(out).cols = 1;
  }
  // TM_ZBL_SKIP=0: evaluate every edge in full (the envelope makes edges beyond the covalent radii sum
  // exactly zero; skipping them first leaves the results bit-identical)
  const bool skip = [] { const char* v = std::getenv("TM_ZBL_SKIP"); return !(v && std::string(v) == "0"); }();
  // energy of one edge and dV/dr
  inline void edge(int si, int ri, double r, double& V, double& dV) const {
    if (r >= r_cut || (skip && r >= radii[si] + radii[ri])) {
      V = dV = 0;
      return;
    }
    static constexpr double B[4] = {3.2, 0.9423, 0.4028, 0.2016};
    const double Zu = Z[si], Zv = Z[ri];
    const double a = skip ? a_pair[size_t(si) * Z.size() + ri]
                          : a_pref * 0.529 / (std::pow(Zu, a_exp) + std::pow(Zv, a_exp));
    double phi = 0, dphi = 0;
    for (int k = 0; k < 4; ++k) {
      const double t = c[k] * std::exp(-B[k] * r / a);
      phi += t;
      dphi += -B[k] / a * t;
    }
    const double rm = radii[si] + radii[ri];
    double env, denv;
    poly_cutoff(r, rm, p, env, denv);
    const double pre = 0.5 * 14.3996 * Zu * Zv;
    V = pre * phi / r * env;
    dV = pre * ((dphi / r - phi / (r * r)) * env + phi / r * denv);
  }
  void forward(Engine& eng, const Graph& g) override {
    real* o = eng.val(out).data.data();
    TM_PARALLEL_FOR_DYN  // nodes are sorted by species: the short-range pairs cluster in a few blocks
    for (int64_t n = 0; n < g.NA; ++n) {
      double s = 0;
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        double V, dV;
        edge(g.species[g.sender[e]], g.species[n], g.r[e], V, dV);
        s += V;
      }
      o[n] = real(s);
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    const real* go = eng.val(out).grad.data();
    Value& rv = eng.val(in[0]);
    TM_PARALLEL_FOR_DYN  // nodes are sorted by species: the short-range pairs cluster in a few blocks
    for (int64_t n = 0; n < g.NA; ++n)
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        double V, dV;
        edge(g.species[g.sender[e]], g.species[n], g.r[e], V, dV);
        if (!skip || dV != 0) rv.grad[e] += real(go[n] * dV);
      }
  }
};

// ---------------------------------------------------------------- energy
struct EnergyOp : Op {
  double scale, shift;
  std::vector<double> e0;
  int64_t n_scaled;  // inputs [0, n_scaled) are scaled; the rest added as is
  EnergyOp(const Params& p)
      : scale(p.f("scale")), shift(p.f("shift")), e0(p.reals("e0")),
        n_scaled(p.i("n_scaled")) {}
  std::string name() const override { return "energy"; }
  bool may_overwrite(int q) const override {  // each input written once (width 1)
    return std::count(in.begin(), in.end(), in[size_t(q)]) == 1;
  }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeScalar;
    eng.val(out).cols = 1;
  }
  void forward(Engine& eng, const Graph& g) override {
    real* o = eng.val(out).data.data();
    const int64_t NA = g.NA;  // skipped ghost rows (a domain's) carry no energy
    for (int64_t n = 0; n < NA; ++n) o[n] = 0;
    for (int64_t k = 0; k < n_scaled; ++k) {
      const real* x = eng.val(in[k]).data.data();  // scalar per node (width 1)
      for (int64_t n = 0; n < NA; ++n) o[n] += x[n];
    }
    auto& final = eng.final_node_energy;
    final.assign(size_t(g.N), 0.0);
    for (int64_t n = 0; n < NA; ++n) final[n] = e0[g.species[n]] + scale * double(o[n]) + shift;
    for (size_t k = size_t(n_scaled); k < in.size(); ++k) {
      const real* x = eng.val(in[k]).data.data();
      for (int64_t n = 0; n < NA; ++n) final[n] += double(x[n]);
    }
    for (int64_t n = 0; n < g.N; ++n) o[n] = real(final[n]);
  }
  void backward(Engine& eng, const Graph& g) override {
    const real* go = eng.val(out).grad.data();
    for (size_t k = 0; k < in.size(); ++k) {
      Value& v = eng.val(in[k]);
      if (!v.needs_grad) continue;
      const real f = int64_t(k) < n_scaled ? scale : real(1);
      if (ovw(int(k)))
        for (int64_t n = 0; n < g.NA; ++n) v.grad[n] = f * go[n];
      else
        for (int64_t n = 0; n < g.NA; ++n) v.grad[n] += f * go[n];
    }
  }
};

}  // namespace

std::unique_ptr<Op> make_basic_op(const std::string& kind, const Params& p) {
  if (kind == "embed") return std::make_unique<EmbedOp>(p);
  if (kind == "linear") return std::make_unique<LinearOp>(p, false);
  if (kind == "elem_linear") return std::make_unique<LinearOp>(p, true);
  if (kind == "add") return std::make_unique<AddOp>();
  if (kind == "act") return std::make_unique<ActOp>(p);
  if (kind == "gate") return std::make_unique<GateOp>(p);
  if (kind == "nl_gate") return std::make_unique<NlGateOp>(p);
  if (kind == "edge_sum") return std::make_unique<EdgeSumOp>(p);
  if (kind == "node_div") return std::make_unique<NodeDivOp>(p);
  if (kind == "zbl") return std::make_unique<ZblOp>(p);
  if (kind == "energy") return std::make_unique<EnergyOp>(p);
  return nullptr;
}

std::unique_ptr<Op> make_op(const std::string& kind, std::vector<int> in, int out,
                            const Params& p) {
  std::unique_ptr<Op> op = make_basic_op(kind, p);
  if (!op) op = make_radial_op(kind, p);
  if (!op) op = make_conv_op(kind, p);
  if (!op) op = make_symcon_op(kind, p);
  if (!op) op = make_edge_mlp_op(kind, p);
  if (!op) op = make_polar_op(kind, p);
  if (!op) throw std::runtime_error("unknown op kind '" + kind + "'");
  op->in = std::move(in);
  op->out = out;
  return op;
}

TM_PREC_END

}  // namespace turbomace
