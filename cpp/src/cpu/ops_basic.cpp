// Node-level ops of the CPU backend: embed, linear, element linear, add, act,
// edge_sum, node_div, zbl, energy.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "ops_common.hpp"

#ifdef TURBOMACE_ACCELERATE
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

namespace turbomace {

void blas::gemm(bool tA, bool tB, int64_t m, int64_t n, int64_t k, double alpha, const double* A,
                int64_t lda, const double* B, int64_t ldb, double beta, double* C, int64_t ldc) {
  if (m == 0 || n == 0) return;
  if (k == 0) {
    if (beta != 1.0)
      for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j) C[i * ldc + j] *= beta;
    return;
  }
  cblas_dgemm(CblasRowMajor, tA ? CblasTrans : CblasNoTrans, tB ? CblasTrans : CblasNoTrans,
              int(m), int(n), int(k), alpha, A, int(lda), B, int(ldb), beta, C, int(ldc));
}

namespace {

// ---------------------------------------------------------------- embed
struct EmbedOp : Op {
  Irreps ir;
  std::vector<real> table;  // [n_el, D]
  EmbedOp(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))), table(p.reals("table")) {}
  std::string name() const override { return "embed"; }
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
      W.push_back(p.reals("w" + std::to_string(k)));
    }
    if (p.has("bias_blocks"))
      for (auto bo : p.ints("bias_blocks"))
        bias.push_back({int(bo), p.reals("b" + std::to_string(bo))});
    if (per_elem) n_el = int(p.i("n_el"));
  }
  std::string name() const override { return per_elem ? "elem_linear" : "linear"; }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = ir_out;
  }
  // rows of block b for nodes [a, b): contiguous
  void forward(Engine& eng, const Graph& g) override {
    const real* x = eng.val(in[0]).data.data();
    real* y = eng.val(out).data.data();
    const int64_t N = g.N;
    std::fill(y, y + N * ir_out.dim, real(0));
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const real* X = x + N * Bi.off;
      real* Yb = y + N * Bo.off;
      if (!per_elem) {
        blas::gemm(false, false, N * d, Bo.mul, Bi.mul, 1.0, X, Bi.mul, W[k].data(), Bo.mul,
                   1.0, Yb, Bo.mul);
      } else {
        for (int e = 0; e < g.n_el; ++e) {
          const int64_t a = g.elem_ptr[e], b = g.elem_ptr[e + 1];
          if (b == a) continue;
          blas::gemm(false, false, (b - a) * d, Bo.mul, Bi.mul, 1.0, X + a * d * Bi.mul, Bi.mul,
                     W[k].data() + int64_t(e) * Bi.mul * Bo.mul, Bo.mul, 1.0,
                     Yb + a * d * Bo.mul, Bo.mul);
        }
      }
    }
    for (auto& bb : bias) {
      const auto& Bo = ir_out.b[bb.first];
      const real* bv = bb.second.data();
      real* Yb = y + N * Bo.off;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < N; ++n)
        for (int u = 0; u < Bo.mul; ++u) Yb[n * Bo.mul + u] += bv[u];
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    Value& X = eng.val(in[0]);
    if (!X.needs_grad) return;
    const real* gy = eng.val(out).grad.data();
    real* gx = X.grad.data();
    const int64_t N = g.N;
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      if (!per_elem) {
        blas::gemm(false, true, N * d, Bi.mul, Bo.mul, 1.0, gy + N * Bo.off, Bo.mul,
                   W[k].data(), Bo.mul, 1.0, gx + N * Bi.off, Bi.mul);
      } else {
        for (int e = 0; e < g.n_el; ++e) {
          const int64_t a = g.elem_ptr[e], b = g.elem_ptr[e + 1];
          if (b == a) continue;
          blas::gemm(false, true, (b - a) * d, Bi.mul, Bo.mul, 1.0,
                     gy + N * Bo.off + a * d * Bo.mul, Bo.mul,
                     W[k].data() + int64_t(e) * Bi.mul * Bo.mul, Bo.mul, 1.0,
                     gx + N * Bi.off + a * d * Bi.mul, Bi.mul);
        }
      }
    }
  }
};

// ---------------------------------------------------------------- add
struct AddOp : Op {
  std::string name() const override { return "add"; }
  void declare(Engine& eng) override {
    eng.val(out).kind = eng.val(in[0]).kind;
    eng.val(out).ir = eng.val(in[0]).ir;
    eng.val(out).cols = eng.val(in[0]).cols;
  }
  void forward(Engine& eng, const Graph&) override {
    auto& a = eng.val(in[0]).data;
    auto& b = eng.val(in[1]).data;
    auto& o = eng.val(out).data;
    const int64_t n = int64_t(o.size());
    TM_PARALLEL_FOR
    for (int64_t i = 0; i < n; ++i) o[i] = a[i] + b[i];
  }
  void backward(Engine& eng, const Graph&) override {
    auto& go = eng.val(out).grad;
    for (int k = 0; k < 2; ++k) {
      Value& v = eng.val(in[k]);
      if (!v.needs_grad) continue;
      const int64_t n = int64_t(go.size());
      TM_PARALLEL_FOR
      for (int64_t i = 0; i < n; ++i) v.grad[i] += go[i];
    }
  }
};

// ---------------------------------------------------------------- act
struct ActOp : Op {
  int fn;
  real cst;
  ActOp(const Params& p) : fn(int(p.i("fn"))), cst(p.f("cst")) {}
  std::string name() const override { return "act"; }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = eng.val(in[0]).ir;
  }
  void forward(Engine& eng, const Graph&) override {
    auto& x = eng.val(in[0]).data;
    auto& y = eng.val(out).data;
    const int64_t n = int64_t(y.size());
    TM_PARALLEL_FOR
    for (int64_t i = 0; i < n; ++i) y[i] = cst * act_f(fn, x[i]);
  }
  void backward(Engine& eng, const Graph&) override {
    Value& X = eng.val(in[0]);
    if (!X.needs_grad) return;
    auto& gy = eng.val(out).grad;
    const int64_t n = int64_t(gy.size());
    TM_PARALLEL_FOR
    for (int64_t i = 0; i < n; ++i) X.grad[i] += gy[i] * cst * act_df(fn, X.data[i]);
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
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = ir_out;
  }
  void forward(Engine& eng, const Graph& g) override {
    const real* x = eng.val(in[0]).data.data();
    real* y = eng.val(out).data.data();
    const int64_t N = g.N, S0 = ir_in.b[0].mul;
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < N; ++n) {
      const real* s = x + n * S0;  // block 0 is scalar: [N, 1, ns+ng]
      for (int u = 0; u < ns; ++u) y[n * ns + u] = cs * act_f(fs, s[u]);
      for (auto& gk : gated) {
        const auto& Bi = ir_in.b[gk[0]];
        const auto& Bo = ir_out.b[gk[1]];
        const int64_t d = 2 * Bi.l + 1, mul = Bi.mul;
        const real* xb = x + N * Bi.off + n * d * mul;
        real* yb = y + N * Bo.off + n * d * mul;
        for (int64_t m = 0; m < d; ++m)
          for (int64_t u = 0; u < mul; ++u)
            yb[m * mul + u] = xb[m * mul + u] * cg * act_f(fg, s[ns + gk[2] + u]);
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
    for (int64_t n = 0; n < N; ++n) {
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

// ---------------------------------------------------------------- edge_sum / node_div
struct EdgeSumOp : Op {
  int64_t col;
  EdgeSumOp(const Params& p) : col(p.i("col")) {}
  std::string name() const override { return "edge_sum"; }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeScalar;
    eng.val(out).cols = 1;
  }
  void forward(Engine& eng, const Graph& g) override {
    const RadialFn* R = get_radial(eng, in[0]);
    real* o = eng.val(out).data.data();
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.N; ++n) {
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
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.N; ++n)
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
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = eng.val(in[0]).ir;
  }
  void forward(Engine& eng, const Graph& g) override {
    const Value& X = eng.val(in[0]);
    const real* rho = eng.val(in[1]).data.data();
    real* y = eng.val(out).data.data();
    for (size_t bi = 0; bi < X.ir.b.size(); ++bi) {
      const int64_t w = X.ir.block_dim(int(bi));
      const real* xb = X.data.data() + g.N * X.ir.b[bi].off;
      real* yb = y + g.N * X.ir.b[bi].off;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < g.N; ++n) {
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
    std::vector<real> grho(Rho.needs_grad ? g.N : 0, real(0));
    for (size_t bi = 0; bi < X.ir.b.size(); ++bi) {
      const int64_t w = X.ir.block_dim(int(bi));
      const int64_t base = g.N * X.ir.b[bi].off;
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < g.N; ++n) {
        const real inv = real(1) / (a * Rho.data[n] + b);
        real acc = 0;
        for (int64_t k = 0; k < w; ++k) {
          const real gg = gy[base + n * w + k];
          if (X.needs_grad) X.grad[base + n * w + k] += gg * inv;
          acc += gg * y[base + n * w + k];
        }
        if (Rho.needs_grad) grho[n] += -a * acc * inv;
      }
    }
    if (Rho.needs_grad)
      for (int64_t n = 0; n < g.N; ++n) Rho.grad[n] += grho[n];
  }
};

// ---------------------------------------------------------------- zbl
struct ZblOp : Op {
  std::vector<real> c, radii, Z;
  int p;
  real a_exp, a_pref;
  ZblOp(const Params& prm)
      : c(prm.reals("c")), radii(prm.reals("radii")), Z(prm.reals("Z")), p(int(prm.i("p"))),
        a_exp(prm.f("a_exp")), a_pref(prm.f("a_prefactor")) {}
  real r_cut = 0;  // model cutoff: edges beyond it (Verlet skin) contribute nothing
  std::string name() const override { return "zbl"; }
  void prepare(Engine& eng, const Graph&) override { r_cut = eng.r_max; }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeScalar;
    eng.val(out).cols = 1;
  }
  // energy of one edge and dV/dr
  inline void edge(int si, int ri, real r, real& V, real& dV) const {
    if (r >= r_cut) {
      V = dV = 0;
      return;
    }
    static constexpr real B[4] = {3.2, 0.9423, 0.4028, 0.2016};
    const real Zu = Z[si], Zv = Z[ri];
    const real a = a_pref * 0.529 / (std::pow(Zu, a_exp) + std::pow(Zv, a_exp));
    real phi = 0, dphi = 0;
    for (int k = 0; k < 4; ++k) {
      const real t = c[k] * std::exp(-B[k] * r / a);
      phi += t;
      dphi += -B[k] / a * t;
    }
    const real rm = radii[si] + radii[ri];
    real env, denv;
    poly_cutoff(r, rm, p, env, denv);
    const real pre = 0.5 * 14.3996 * Zu * Zv;
    V = pre * phi / r * env;
    dV = pre * ((dphi / r - phi / (r * r)) * env + phi / r * denv);
  }
  void forward(Engine& eng, const Graph& g) override {
    real* o = eng.val(out).data.data();
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.N; ++n) {
      real s = 0;
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        real V, dV;
        edge(g.species[g.sender[e]], g.species[n], g.r[e], V, dV);
        s += V;
      }
      o[n] = s;
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    const real* go = eng.val(out).grad.data();
    Value& rv = eng.val(in[0]);
    TM_PARALLEL_FOR
    for (int64_t n = 0; n < g.N; ++n)
      for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
        real V, dV;
        edge(g.species[g.sender[e]], g.species[n], g.r[e], V, dV);
        rv.grad[e] += go[n] * dV;
      }
  }
};

// ---------------------------------------------------------------- energy
struct EnergyOp : Op {
  real scale, shift;
  std::vector<real> e0;
  int64_t n_scaled;  // inputs [0, n_scaled) are scaled; the rest added as is
  EnergyOp(const Params& p)
      : scale(p.f("scale")), shift(p.f("shift")), e0(p.reals("e0")), n_scaled(p.i("n_scaled")) {}
  std::string name() const override { return "energy"; }
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeScalar;
    eng.val(out).cols = 1;
  }
  void forward(Engine& eng, const Graph& g) override {
    real* o = eng.val(out).data.data();
    for (int64_t n = 0; n < g.N; ++n) o[n] = 0;
    for (int64_t k = 0; k < n_scaled; ++k) {
      const real* x = eng.val(in[k]).data.data();  // scalar per node (width 1)
      for (int64_t n = 0; n < g.N; ++n) o[n] += x[n];
    }
    for (int64_t n = 0; n < g.N; ++n) o[n] = e0[g.species[n]] + scale * o[n] + shift;
    for (size_t k = size_t(n_scaled); k < in.size(); ++k) {
      const real* x = eng.val(in[k]).data.data();
      for (int64_t n = 0; n < g.N; ++n) o[n] += x[n];
    }
  }
  void backward(Engine& eng, const Graph& g) override {
    const real* go = eng.val(out).grad.data();
    for (size_t k = 0; k < in.size(); ++k) {
      Value& v = eng.val(in[k]);
      if (!v.needs_grad) continue;
      const real f = int64_t(k) < n_scaled ? scale : real(1);
      for (int64_t n = 0; n < g.N; ++n) v.grad[n] += f * go[n];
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
  if (!op) throw std::runtime_error("unknown op kind '" + kind + "'");
  op->in = std::move(in);
  op->out = out;
  return op;
}

}  // namespace turbomace
