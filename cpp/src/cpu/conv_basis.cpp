// The first convolution through the last hidden layer of the radial network. Its features h depend on the element alone,
// and the weight of channel c on path l is R_lc(r) = sum_k phi_k(r) W_l[k][c] with the K values phi of that layer, so
//
//   A_lmc = sum_e Y_lm(e) R_lc(r_e) h_c(z_e) = sum_z sum_k B_z[lm][k] (W_l[k][c] h_c(z)),
//   B_z[lm][k] = sum_(e from element z) Y_lm(e) phi_k(r_e).
//
// An edge then costs 16 x 64 products for the sums B instead of 16 x 128 and the 512 weights of MACE-MP-0, and the
// channels follow in one matrix product per node and element. The backward goes the same way from dE/dA to dE/dB, which
// gives dE/dY and dE/dr of every edge. A sum's order depends on the node's own edges alone, and the elements are added
// one by one in their order, so a node's bits depend neither on the threads nor on the other nodes.
#include "conv_host.hpp"
#include "linear_kernel.hpp"
#include "radial_host.hpp"

namespace turbomace {

TM_PREC_BEGIN
namespace {
#ifdef TM_CONV_TILE_ZMM_BUILD
using BV = TileZ;
constexpr int kSumRows = 8, kDotRows = 12;
#else
using BV = TileY;
constexpr int kSumRows = 4, kDotRows = 4;
#endif
#if defined(__GNUC__) && !defined(__clang__)
#define TM_BASIS_UNROLL _Pragma("GCC unroll 16")
#else
#define TM_BASIS_UNROLL
#endif
typedef BV::v bvec;
constexpr int BW = BV::W;
constexpr int kEdges = 32;  // edges of a node and element at a time

// B[r][0..2 BW) (+)= sum_e y[e][lm[r]] phi[e][0..2 BW)
template <int R>
__attribute__((noinline)) void sum_tile(real* const* B, const int* lm, int64_t at, const real* phi, int64_t Kp,
                                        const real* const* y, int ne, bool first) {
  bvec a[R][2];
  TM_BASIS_UNROLL
  for (int r = 0; r < R; ++r) {
    a[r][0] = first ? BV::zero() : BV::load(B[r] + at);
    a[r][1] = first ? BV::zero() : BV::load(B[r] + at + BW);
  }
  for (int e = 0; e < ne; ++e) {
    const bvec f0 = BV::load(phi + e * Kp + at), f1 = BV::load(phi + e * Kp + at + BW);
    TM_BASIS_UNROLL
    for (int r = 0; r < R; ++r) {
      const bvec v = BV::bcast(y[e][lm[r]]);
      a[r][0] = simd::vmadd(v, f0, a[r][0]);
      a[r][1] = simd::vmadd(v, f1, a[r][1]);
    }
  }
  TM_BASIS_UNROLL
  for (int r = 0; r < R; ++r) {
    BV::store(B[r] + at, a[r][0]);
    BV::store(B[r] + at + BW, a[r][1]);
  }
}
// out[r][0..BW) = sum_k f[r][k] G[k][at..at + BW)
template <int R>
__attribute__((noinline)) void dot_tile(const real* const* f, const real* G, int64_t Lp, int64_t at, int64_t K,
                                        real* const* out) {
  bvec a[R];
  TM_BASIS_UNROLL
  for (int r = 0; r < R; ++r) a[r] = BV::zero();
  for (int64_t k = 0; k < K; ++k) {
    const bvec g = BV::load(G + k * Lp + at);
    TM_BASIS_UNROLL
    for (int r = 0; r < R; ++r) a[r] = simd::vmadd(BV::bcast(f[r][k]), g, a[r]);
  }
  TM_BASIS_UNROLL
  for (int r = 0; r < R; ++r) BV::store(out[r] + at, a[r]);
}
template <int... I>
void sum_tail(int n, std::integer_sequence<int, I...>, real* const* B, const int* lm, int64_t at, const real* phi,
              int64_t Kp, const real* const* y, int ne, bool first) {
  ((n == I + 1 ? sum_tile<I + 1>(B, lm, at, phi, Kp, y, ne, first) : void()), ...);
}
template <int... I>
void dot_tail(int n, std::integer_sequence<int, I...>, const real* const* f, const real* G, int64_t Lp, int64_t at,
              int64_t K, real* const* out) {
  ((n == I + 1 ? dot_tile<I + 1>(f, G, Lp, at, K, out) : void()), ...);
}

struct HiddenConv final : ConvBasis {
  ConvBasisSpec s;
  std::unique_ptr<RadialOp> phi;
  const RadialOp* of = nullptr;
  std::vector<double> W;  // [K, wncol]
  int64_t K = 0, Kp = 0;
  int n_lm = 0;
  std::vector<int> first;  // of each path: its first row of a node's n_lm
  std::vector<int> lm;     // of each row: the harmonic
  // W_l[k][c] h_c(z) cg, packed for B -> A and for dE/dA -> dE/dB: [element][path]
  std::vector<std::vector<lin::Packed>> fwd_, bwd_;

  void prepare(Engine& eng, const Graph& g) override {
    const double err = eng.last_spline_error;
    phi->prepare(eng, g);
    eng.last_spline_error = std::max(err, eng.last_spline_error);
  }
  // The matrices of the elements in the graph, from the features of one of their nodes.
  void weights(Engine& eng, const Graph& g) {
    const size_t ne = size_t(g.n_el);
    if (fwd_.size() < ne) fwd_.resize(ne), bwd_.resize(ne);
    for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r) {
      const size_t z = r % ne;
      if (g.elem_ptr[r] == g.elem_ptr[r + 1] || !fwd_[z].empty()) continue;
      const real* h = eng.val(s.h).data.data() + g.elem_ptr[r] * s.C;
      std::vector<real> w(size_t(K * s.C));
      for (const Path& p : s.paths) {
        for (int64_t k = 0; k < K; ++k)
          for (int64_t c = 0; c < s.C; ++c)
            w[size_t(k * s.C + c)] = real(p.cg * W[size_t(k * s.wncol + p.w_off - s.wcol0 + c)] * double(h[c]));
        fwd_[z].emplace_back(), bwd_[z].emplace_back();
        lin::pack_panels(w.data(), K, s.C, s.C, 1, fwd_[z].back());
        lin::pack_panels(w.data(), s.C, K, 1, s.C, bwd_[z].back());
      }
    }
  }

  struct Scratch {
    std::vector<real, AlignedAlloc<real, true>> B, phi, t, G;
    std::vector<int> slot, el;       // of each element: its place among those of the block, or -1; the elements
    std::vector<int64_t> edges;      // a node's edges, element by element
    std::vector<int64_t> ptr;
    void room(std::vector<real, AlignedAlloc<real, true>>& v, int64_t n) {
      if (int64_t(v.size()) < n) v.resize(size_t(n));
    }
  };
  static Scratch& scratch() {
    thread_local Scratch x;
    return x;
  }
  // The elements that send to the nodes [lo, hi), in their order
  int elements(Scratch& x, const Graph& g, int64_t lo, int64_t hi) const {
    const double rc = of->cutoff();
    x.slot.assign(size_t(g.n_el), -1);
    x.el.clear();
    for (int64_t e = g.row_ptr[lo]; e < g.row_ptr[hi]; ++e)
      if (g.r[e] < rc) x.slot[size_t(g.species[g.sender[e]])] = 0;
    for (int z = 0; z < g.n_el; ++z)
      if (x.slot[size_t(z)] == 0) x.slot[size_t(z)] = int(x.el.size()), x.el.push_back(z);
    return int(x.el.size());
  }
  // The edges of node n by element: those of x.el[q] are edges[ptr[q]..ptr[q + 1])
  void sort_edges(Scratch& x, const Graph& g, int64_t n, int nz) const {
    const double rc = of->cutoff();
    const int64_t a = g.row_ptr[n], b = g.row_ptr[n + 1];
    x.ptr.assign(size_t(nz + 1), 0);
    if (int64_t(x.edges.size()) < b - a) x.edges.resize(size_t(b - a));
    for (int64_t e = a; e < b; ++e)
      if (g.r[e] < rc) ++x.ptr[size_t(x.slot[size_t(g.species[g.sender[e]])]) + 1];
    for (int q = 0; q < nz; ++q) x.ptr[size_t(q + 1)] += x.ptr[size_t(q)];
    for (int64_t e = a; e < b; ++e)
      if (g.r[e] < rc) x.edges[size_t(x.ptr[size_t(x.slot[size_t(g.species[g.sender[e]])])]++)] = e;
    for (int q = nz; q > 0; --q) x.ptr[size_t(q)] = x.ptr[size_t(q - 1)];
    x.ptr[0] = 0;
  }
  // phi (and d phi/dr) of edge e
  void radial(const Graph& g, int64_t e, int layout, int64_t st, real* f, real* df) const {
    if (layout != 4) return phi->eval(g, e, 0, K, f, df);
    RowRef a;
    real inv_h;
    a.row = df ? phi->spline_row_d(g, e, a.t, &inv_h) : phi->spline_row(g, e, a.t);
    a.n_out = st;
    a.woff = 0;
    const BsplineRow<BV> row(a);
    for (int64_t k = 0; k < Kp; k += BW) {
      bvec w, dw;
      if (df) {
        row.eval(k, w, dw);
        BV::store(df + k, dw);
      } else {
        w = value(a, k);
      }
      BV::store(f + k, w);
    }
  }
  static __attribute__((always_inline)) inline bvec value(const RowRef& a, int64_t o) {
    const int64_t st = a.n_out;
    const real* p = static_cast<const real*>(a.row) + o;
    const real* const b = a.t;
    if constexpr (std::is_same_v<real, double>) {
      bvec w = simd::vmadd(BV::bcast(b[3]), BV::load(p + 3 * st), BV::bcast(b[2]) * BV::load(p + 2 * st));
      w = simd::vmadd(BV::bcast(b[1]), BV::load(p + st), w);
      w = simd::vmadd(BV::bcast(b[4]), BV::load(p + 4 * st), w);
      w = simd::vmadd(BV::bcast(b[0]), BV::load(p), w);
      return simd::vmadd(BV::bcast(b[5]), BV::load(p + 5 * st), w);
    } else {
      const real* q = p + st / 2;
      bvec w = simd::vmadd(BV::bcast(b[0]), BV::load(q), BV::bcast(b[4]) * BV::load(q + 4 * st));
      w = simd::vmadd(BV::bcast(b[3]), BV::load(q + 3 * st), w);
      w = simd::vmadd(BV::bcast(b[1]), BV::load(q + st), w);
      return BV::load(p + 2 * st) + simd::vmadd(BV::bcast(b[2]), BV::load(q + 2 * st), w);
    }
  }

  void forward_block(Engine& eng, const Graph& g, int64_t lo, int64_t hi, const NodeRows& O) const {
    Scratch& x = scratch();
    const int64_t nb = hi - lo, nY = eng.val(s.y).cols;
    const real* const Y = eng.val(s.y).data.data();
    const int nz = elements(x, g, lo, hi);
    int64_t st = 0;
    const int layout = phi->spline_layout(&st);
    x.room(x.B, nz * nb * n_lm * Kp);
    x.room(x.phi, kEdges * Kp);
    std::fill_n(x.phi.data(), kEdges * Kp, real(0));
    real* row[16];
    const real* y[kEdges];
    for (int64_t i = 0; i < nb; ++i) {
      sort_edges(x, g, lo + i, nz);
      for (int q = 0; q < nz; ++q) {
        real* const B = x.B.data() + q * nb * n_lm * Kp;
        for (size_t p = 0; p < s.paths.size(); ++p) {
          const int d = (p + 1 < first.size() ? first[p + 1] : n_lm) - first[p];
          for (int m = 0; m < d; ++m) row[first[p] + m] = B + (first[p] * nb + i * d + m) * Kp;
        }
        int64_t a = x.ptr[size_t(q)];
        const int64_t b = x.ptr[size_t(q + 1)];
        if (a == b)
          for (int r = 0; r < n_lm; ++r) std::fill_n(row[r], Kp, real(0));
        for (bool start = true; a < b; start = false) {
          const int ne = int(std::min<int64_t>(kEdges, b - a));
          for (int j = 0; j < ne; ++j) {
            const int64_t e = x.edges[size_t(a + j)];
            radial(g, e, layout, st, x.phi.data() + j * Kp, nullptr);
            y[j] = Y + e * nY;
          }
          for (int r = 0; r < n_lm; r += kSumRows)
            for (int64_t k = 0; k < Kp; k += 2 * BW)
              sum_tail(std::min(kSumRows, n_lm - r), std::make_integer_sequence<int, kSumRows>(), row + r,
                       lm.data() + r, k, x.phi.data(), Kp, y, ne, start);
          a += ne;
        }
      }
    }
    for (size_t p = 0; p < s.paths.size(); ++p) {
      const Irreps::Block& Bo = s.ir_out.b[size_t(s.paths[p].out)];
      const int64_t d = 2 * Bo.l + 1;
      real* const to = O.at(Bo.off, d * s.C, lo);
      if (nz == 0) std::fill_n(to, nb * d * s.C, real(0));
      for (int q = 0; q < nz; ++q) {
        const lin::Src src{x.B.data() + (q * n_lm + first[p]) * nb * Kp, Kp, fwd_[size_t(x.el[size_t(q)])][p].data(), K};
        lin::gemm(&src, 1, nb * d, s.C, nullptr, to, s.C, q > 0);
      }
    }
  }

  void backward_block(Engine& eng, const Graph& g, int64_t lo, int64_t hi, const NodeRows& GO) const {
    Scratch& x = scratch();
    const int64_t nb = hi - lo, nY = eng.val(s.y).cols, Lp = (nY + BW - 1) / BW * BW;
    const real* const Y = eng.val(s.y).data.data();
    real* const GY = eng.val(s.y).grad.data();
    real* const gr = eng.val(eng.r_id).grad.data();
    const int nz = elements(x, g, lo, hi);
    int64_t st = 0;
    const int layout = phi->spline_layout(&st);
    x.room(x.B, nz * nb * n_lm * Kp);
    x.room(x.phi, 2 * kEdges * Kp);
    x.room(x.t, 2 * kEdges * Lp);
    x.room(x.G, Kp * Lp);
    std::fill_n(x.G.data(), Kp * Lp, real(0));
    for (size_t p = 0; p < s.paths.size(); ++p) {
      const Irreps::Block& Bo = s.ir_out.b[size_t(s.paths[p].out)];
      const int64_t d = 2 * Bo.l + 1;
      const lin::Src src0{GO.at(Bo.off, d * s.C, lo), s.C, nullptr, s.C};
      for (int q = 0; q < nz; ++q) {
        lin::Src src = src0;
        src.P = bwd_[size_t(x.el[size_t(q)])][p].data();
        lin::gemm(&src, 1, nb * d, K, nullptr, x.B.data() + (q * n_lm + first[p]) * nb * Kp, Kp, false);
      }
    }
    const real* f[2 * kEdges];
    real* to[2 * kEdges];
    for (int j = 0; j < 2 * kEdges; ++j) f[j] = x.phi.data() + j * Kp, to[j] = x.t.data() + j * Lp;
    for (int64_t i = 0; i < nb; ++i) {
      sort_edges(x, g, lo + i, nz);
      for (int q = 0; q < nz; ++q) {
        int64_t a = x.ptr[size_t(q)];
        const int64_t b = x.ptr[size_t(q + 1)];
        if (a == b) continue;
        const real* const B = x.B.data() + q * nb * n_lm * Kp;
        for (size_t p = 0; p < s.paths.size(); ++p) {
          const int d = (p + 1 < first.size() ? first[p + 1] : n_lm) - first[p];
          for (int m = 0; m < d; ++m) {
            const real* const from = B + (first[p] * nb + i * d + m) * Kp;
            real* const g1 = x.G.data() + lm[size_t(first[p] + m)];
            for (int64_t k = 0; k < K; ++k) g1[k * Lp] = from[k];
          }
        }
        for (; a < b;) {
          const int ne = int(std::min<int64_t>(kEdges, b - a));
          for (int j = 0; j < ne; ++j)
            radial(g, x.edges[size_t(a + j)], layout, st, x.phi.data() + 2 * j * Kp, x.phi.data() + (2 * j + 1) * Kp);
          for (int r = 0; r < 2 * ne; r += kDotRows)
            for (int64_t l = 0; l < nY; l += BW)
              dot_tail(std::min(kDotRows, 2 * ne - r), std::make_integer_sequence<int, kDotRows>(), f + r, x.G.data(),
                       Lp, l, K, to + r);
          for (int j = 0; j < ne; ++j) {
            const int64_t e = x.edges[size_t(a + j)];
            const real *gy = to[2 * j], *u = to[2 * j + 1], *y = Y + e * nY;
            real* const t = GY + e * nY;
            real sum = 0;
            for (int64_t l = 0; l < nY; ++l) {
              t[l] += gy[l];
              sum += y[l] * u[l];
            }
            gr[e] += sum;
          }
          a += ne;
        }
      }
    }
  }

  template <class F>
  void blocks(Engine& eng, const Graph& g, bool forward, const F& f) const {
    const Engine::LedRun* const run = eng.led;
    tm_conv_numa::guided_rows(g.N, run ? run->most : 12, [&](int64_t a, int64_t b) {
      if (!run) return f(a, b, forward ? eng.data_rows(s.out, g) : eng.grad_rows(s.out, g));
      ConvOp::node_ranges(g, a, b, [&](int64_t lo, int64_t hi, int64_t range) {
        run->begin(lo, hi, range);
        if (!forward) run->back();
        f(lo, hi, forward ? eng.data_rows(s.out, g) : eng.grad_rows(s.out, g));
        if (forward) run->after();
        else run->done();
      });
    });
  }
  void forward(Engine& eng, const Graph& g) override {
    weights(eng, g);
    blocks(eng, g, true, [&](int64_t lo, int64_t hi, const NodeRows& O) { forward_block(eng, g, lo, hi, O); });
  }
  void backward(Engine& eng, const Graph& g, bool set_y) override {
    if (set_y) std::fill_n(eng.val(s.y).grad.data(), int64_t(eng.val(s.y).grad.size()), real(0));
    blocks(eng, g, false, [&](int64_t lo, int64_t hi, const NodeRows& GO) { backward_block(eng, g, lo, hi, GO); });
  }
};

std::unique_ptr<ConvBasis> make_basis(Engine& eng, const ConvBasisSpec& s) {
  static const bool on = env_on("TM_CONV_BASIS");
  const Op* p = eng.producer(s.h);
  if (p && p->name() == "linear" && p->in.size() == 1) p = eng.producer(p->in[0]);
  const Value& r = eng.val(s.r);
  const RadialOp* const radial = r.provider ? dynamic_cast<const RadialOp*>(static_cast<const RadialFn*>(r.provider)) : nullptr;
  if (!on || !p || p->name() != "embed" || !radial || eng.val(s.h).needs_grad) return nullptr;
  auto b = std::make_unique<HiddenConv>();
  b->s = s;
  b->of = radial;
  b->phi = radial->last_hidden(s.wcol0, s.wncol, b->W);
  if (!b->phi) return nullptr;
  b->K = b->phi->n_out;
  b->Kp = (b->K + 2 * BW - 1) / (2 * BW) * (2 * BW);
  for (const ConvBasis::Path& q : s.paths) {
    b->first.push_back(b->n_lm);
    for (int m = 0; m < 2 * s.ir_out.b[size_t(q.out)].l + 1; ++m) b->lm.push_back(q.sh_off + m);
    b->n_lm = int(b->lm.size());
  }
  if (b->n_lm > 16) return nullptr;
  return b;
}
const bool registered = [] {
  conv_basis_make() = make_basis;
  return true;
}();
}  // namespace
TM_PREC_END

}  // namespace turbomace
