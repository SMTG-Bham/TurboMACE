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

// G[k][l] = from[l][k], n columns (16 at most) and K rows
inline void columns(const real* const* from, int n, int64_t K, real* G) {
#if defined(__AVX512F__) && defined(TM_CONV_TILE_ZMM_BUILD)
  if constexpr (sizeof(real) == 4)
    if (n == 16 && K % 16 == 0) {
      for (int64_t k = 0; k < K; k += 16, G += 256) {
        __m512 a[16], b[16];
        for (int l = 0; l < 16; ++l) a[l] = _mm512_loadu_ps((const float*)from[l] + k);
        for (int l = 0; l < 16; l += 2) b[l] = _mm512_unpacklo_ps(a[l], a[l + 1]), b[l + 1] = _mm512_unpackhi_ps(a[l], a[l + 1]);
        for (int l = 0; l < 16; l += 4)
          for (int i = 0; i < 2; ++i) {
            a[l + 2 * i] = _mm512_shuffle_ps(b[l + i], b[l + 2 + i], 0x44);
            a[l + 2 * i + 1] = _mm512_shuffle_ps(b[l + i], b[l + 2 + i], 0xee);
          }
        for (int l = 0; l < 16; l += 8)
          for (int i = 0; i < 4; ++i) {
            b[l + i] = _mm512_shuffle_f32x4(a[l + i], a[l + 4 + i], 0x88);
            b[l + 4 + i] = _mm512_shuffle_f32x4(a[l + i], a[l + 4 + i], 0xdd);
          }
        for (int i = 0; i < 8; ++i) {
          _mm512_storeu_ps((float*)G + 16 * i, _mm512_shuffle_f32x4(b[i], b[8 + i], 0x88));
          _mm512_storeu_ps((float*)G + 16 * (8 + i), _mm512_shuffle_f32x4(b[i], b[8 + i], 0xdd));
        }
      }
      return;
    }
#endif
  for (int64_t k = 0; k < K; ++k)
    for (int l = 0; l < n; ++l) G[k * n + l] = from[l][k];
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
  // Where the channels of each path go: into the convolution's own output, or through the matrix L ([n_el,] C, mul) of the
  // linear op behind it (fold), which then costs nothing.
  struct To {
    int64_t off, mul;
    const std::vector<real>* L = nullptr;
  };
  std::vector<To> to_;
  int value_ = -1;
  int n_recv_ = 1;  // the receiver's elements with matrices of their own
  // W_l[k][c] h_c(z) cg, or its product with L, packed for B -> A and for dE/dA -> dE/dB: [n_recv_][element][path]
  std::vector<std::vector<lin::Packed>> fwd_, bwd_;
  const std::vector<lin::Packed>* of_node(const std::vector<std::vector<lin::Packed>>& P, const Graph& g, int64_t n) const {
    return P.data() + (n_recv_ > 1 ? int64_t(g.species[size_t(n)]) * g.n_el : 0);
  }
  size_t table_bytes() const override {
    size_t n = 0;
    phi->radial_mode(n);
    return n;
  }
  void unfold() override {
    to_.clear();
    for (const Path& p : s.paths) to_.push_back({s.ir_out.b[size_t(p.out)].off, s.C});
    value_ = s.out;
    n_recv_ = 1;
    fwd_.clear(), bwd_.clear();
  }
  bool fold(const Engine& eng, const LinearPaths& p, int to) override {
    static const bool on = env_on("TM_CONV_FOLD");
    std::vector<To> t(s.paths.size());
    std::vector<char> seen(p.out->b.size(), 0);
    const double els = eng.present.empty() ? eng.n_elements : double(eng.present.size());
    double size = 0;  // numbers in the products
    if (!on || p.paths->size() != s.paths.size() || seen.size() != s.paths.size()) return false;
    for (size_t q = 0; q < s.paths.size(); ++q)
      for (size_t k = 0; k < p.paths->size(); ++k) {
        const auto [from, into] = (*p.paths)[k];
        if (from != s.paths[q].out) continue;
        const Irreps::Block& b = p.out->b[size_t(into)];
        if (t[q].L || seen[size_t(into)]) return false;
        seen[size_t(into)] = 1;
        t[q] = {b.off, b.mul, &(*p.W)[k]};
        size += 2. * double(K) * double(b.mul) * els * (p.n_el > 0 ? els : 1.);
      }
    for (const To& x : t)
      if (!x.L) return false;
    // (MACE-MPA-0 has a matrix for each pair of elements. An element that appears later links the ops again.)
    if (size > double(int64_t(1) << 23)) return false;
    to_ = t;
    value_ = to;
    n_recv_ = std::max(p.n_el, 1);
    fwd_.clear(), bwd_.clear();
    return true;
  }

  // The table of h is four times as exact as that of the weights, relative to its columns: the sums over its columns
  // would otherwise have up to twice the error of the weights there. It has few columns, so this costs little. Where it
  // does not fit into the budget or reach the tolerance, the convolution reads the weights, whose table has messages.
  bool prepare(Engine& eng, const Graph& g) override {
    if (!of->use_spline) return false;  // (the exact network, as the other convolutions then take)
    const double err = eng.last_spline_error, tol = eng.opt.spline_tol;
    eng.opt.spline_tol = tol / 4;
    try {
      phi->prepare(eng, g);
    } catch (...) {
      eng.opt.spline_tol = tol;
      throw;
    }
    eng.opt.spline_tol = tol;
    const bool good = phi->as_asked();
    eng.last_spline_error = good ? std::max(err, eng.last_spline_error) : err;
    return good;
  }
  // The matrices of the elements in the graph, from their features. They are kept for later graphs.
  void weights(Engine& eng, const Graph& g) {
    const size_t ne = size_t(g.n_el);
    if (fwd_.empty()) fwd_.resize(size_t(n_recv_) * ne), bwd_.resize(size_t(n_recv_) * ne);
    std::vector<std::pair<size_t, int64_t>> node;  // an element and one of its nodes
    for (size_t r = 0; r + 1 < g.elem_ptr.size(); ++r)
      if (g.elem_ptr[r] < g.elem_ptr[r + 1]) node.push_back({r % ne, g.elem_ptr[r]});
    std::vector<double> w(size_t(K * s.C)), t, h;
    std::vector<real> m;
    for (size_t i = 0, pairs = node.size() * (n_recv_ > 1 ? node.size() : 1); i < pairs; ++i) {
      const size_t zr = n_recv_ > 1 ? node[i / node.size()].first : 0, at = zr * ne + node[i % node.size()].first;
      if (!fwd_[at].empty()) continue;
      if (!eng.producer(s.h)->element_row(eng, int64_t(node[i % node.size()].first), h)) {
        const real* const row = eng.val(s.h).data.data() + node[i % node.size()].second * s.C;
        h.assign(row, row + s.C);
      }
      for (size_t q = 0; q < s.paths.size(); ++q) {
        const Path& p = s.paths[q];
        const int64_t M = to_[q].mul;
        for (int64_t k = 0; k < K; ++k)
          for (int64_t c = 0; c < s.C; ++c)
            w[size_t(k * s.C + c)] = p.cg * W[size_t(k * s.wncol + p.w_off - s.wcol0 + c)] * h[size_t(c)];
        m.assign(size_t(K * M), real(0));
        if (const std::vector<real>* const L = to_[q].L) {
          const real* const l = L->data() + int64_t(zr) * s.C * M;
          t.assign(size_t(M), 0);
          for (int64_t k = 0; k < K; ++k) {
            std::fill(t.begin(), t.end(), 0.);
            for (int64_t c = 0; c < s.C; ++c)
              for (int64_t u = 0; u < M; ++u) t[size_t(u)] += w[size_t(k * s.C + c)] * double(l[c * M + u]);
            std::copy(t.begin(), t.end(), m.begin() + long(k * M));
          }
        } else {
          std::copy(w.begin(), w.end(), m.begin());
        }
        for (real& v : m)  // subnormal factors would slow the products down (subnormal.hpp)
          if (std::abs(v) < std::numeric_limits<real>::min()) v = 0;
        fwd_[at].emplace_back(), bwd_[at].emplace_back();
        lin::pack_panels(m.data(), K, M, M, 1, fwd_[at].back());
        lin::pack_panels(m.data(), M, K, 1, M, bwd_[at].back());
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
  // phi of ne edges in the rows of f, or phi and d phi/dr in turns
  void radial(const Graph& g, const int64_t* e, int ne, int layout, int64_t st, real* f, bool slope) const {
    const int64_t step = slope ? 2 * Kp : Kp;
    if (layout != 4) {
      for (int j = 0; j < ne; ++j, f += step) phi->eval(g, e[j], 0, K, f, slope ? f + Kp : nullptr);
      return;
    }
    RowRef a[kEdges];
    constexpr int64_t stride = sizeof(RowRef) / sizeof(real);
    const void* rows[kEdges];
    real inv_h[kEdges * stride];
    phi->spline_rows(g, e, ne, rows, a[0].t, stride, slope ? inv_h : nullptr);
    for (int j = 0; j < ne; ++j, f += step) {
      a[j].row = rows[j];
      a[j].n_out = st;
      a[j].woff = 0;
      const BsplineRow<BV> row(a[j]);
      for (int64_t k = 0; k < Kp; k += BW) {
        bvec w, dw;
        if (slope) {
          row.eval(k, w, dw);
          BV::store(f + Kp + k, dw);
        } else {
          w = value(a[j], k);
        }
        BV::store(f + k, w);
      }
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
    const std::vector<lin::Packed>* const P = of_node(fwd_, g, lo);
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
          radial(g, x.edges.data() + a, ne, layout, st, x.phi.data(), false);
          for (int j = 0; j < ne; ++j) y[j] = Y + x.edges[size_t(a + j)] * nY;
          for (int r = 0; r < n_lm; r += kSumRows)
            for (int64_t k = 0; k < Kp; k += 2 * BW)
              sum_tail(std::min(kSumRows, n_lm - r), std::make_integer_sequence<int, kSumRows>(), row + r,
                       lm.data() + r, k, x.phi.data(), Kp, y, ne, start);
          a += ne;
        }
      }
    }
    for (size_t p = 0; p < s.paths.size(); ++p) {
      const int64_t d = 2 * s.ir_out.b[size_t(s.paths[p].out)].l + 1, M = to_[p].mul;
      real* const to = O.at(to_[p].off, d * M, lo);
      if (nz == 0) std::fill_n(to, nb * d * M, real(0));
      for (int q = 0; q < nz; ++q) {
        const lin::Src src{x.B.data() + (q * n_lm + first[p]) * nb * Kp, Kp, P[size_t(x.el[size_t(q)])][p].data(), K};
        lin::gemm(&src, 1, nb * d, M, nullptr, to, M, q > 0);
      }
    }
  }

  void backward_block(Engine& eng, const Graph& g, int64_t lo, int64_t hi, const NodeRows& GO) const {
    Scratch& x = scratch();
    const std::vector<lin::Packed>* const P = of_node(bwd_, g, lo);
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
    alignas(64) static const real zeros[256] = {};
    for (size_t p = 0; p < s.paths.size(); ++p) {
      const int64_t d = 2 * s.ir_out.b[size_t(s.paths[p].out)].l + 1, M = to_[p].mul;
      const real* const from = GO.at(to_[p].off, d * M, lo);
      for (int q = 0; q < nz; ++q) {
        const lin::Src src{from, M, P[size_t(x.el[size_t(q)])][p].data(), M};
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
        const real* from[16];
        std::fill_n(from, 16, zeros);
        for (size_t p = 0; p < s.paths.size(); ++p) {
          const int d = (p + 1 < first.size() ? first[p + 1] : n_lm) - first[p];
          for (int m = 0; m < d; ++m) {
            from[lm[size_t(first[p] + m)]] = B + (first[p] * nb + i * d + m) * Kp;
          }
        }
        columns(from, int(Lp), K, x.G.data());
        for (; a < b;) {
          const int ne = int(std::min<int64_t>(kEdges, b - a));
          radial(g, x.edges.data() + a, ne, layout, st, x.phi.data(), true);
          for (int r = 0; r < 2 * ne; r += kDotRows)
            for (int64_t l = 0; l < nY; l += BW)
              dot_tail(std::min(kDotRows, 2 * ne - r), std::make_integer_sequence<int, kDotRows>(), f + r, x.G.data(),
                       Lp, l, K, to + r);
          for (int j = 0; j < ne; ++j) {
            const int64_t e = x.edges[size_t(a + j)];
            const real *gy = to[2 * j], *u = to[2 * j + 1], *y = Y + e * nY;
            real* const t = GY + e * nY;
            bvec s = BV::zero();
            int64_t l = 0;
            for (; l + BW <= nY; l += BW) {
              BV::store(t + l, BV::load(t + l) + BV::load(gy + l));
              s = simd::vmadd(BV::load(y + l), BV::load(u + l), s);
            }
            real sum = simd::hsum_inl<real>(s);
            for (; l < nY; ++l) {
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
      ConvOp::node_ranges(g, a, b, [&](int64_t lo, int64_t hi, int64_t range) {
        if (run) run->begin(lo, hi, range);
        if (run && !forward) run->back();
        f(lo, hi, forward ? eng.data_rows(value_, g) : eng.grad_rows(value_, g));
        if (run && forward) run->after();
        if (run && !forward) run->done();
      });
    });
  }
  void forward(Engine& eng, const Graph& g) override {
    weights(eng, g);
    blocks(eng, g, true, [&](int64_t lo, int64_t hi, const NodeRows& O) { forward_block(eng, g, lo, hi, O); });
  }
  void backward(Engine& eng, const Graph& g, bool set_y) override {
    Value& y = eng.val(s.y);
    blocks(eng, g, false, [&](int64_t lo, int64_t hi, const NodeRows& GO) {
      if (set_y) std::fill(y.grad.data() + g.row_ptr[lo] * y.cols, y.grad.data() + g.row_ptr[hi] * y.cols, real(0));
      backward_block(eng, g, lo, hi, GO);
    });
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
  b->phi->quiet = true;
  b->K = b->phi->n_out;
  b->Kp = (b->K + 2 * BW - 1) / (2 * BW) * (2 * BW);
  for (const ConvBasis::Path& q : s.paths) {
    b->first.push_back(b->n_lm);
    for (int m = 0; m < 2 * s.ir_out.b[size_t(q.out)].l + 1; ++m) b->lm.push_back(q.sh_off + m);
    b->n_lm = int(b->lm.size());
  }
  if (b->n_lm > 16) return nullptr;
  b->unfold();
  return b;
}
const bool registered = [] {
  conv_basis_make() = make_basis;
  return true;
}();
}  // namespace
TM_PREC_END

}  // namespace turbomace
