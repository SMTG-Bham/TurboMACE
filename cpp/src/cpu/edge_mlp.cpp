// Edge MLP with node-feature inputs (AttResidual block):
//   z1 = basis(r) W_r + A[sender] + B[receiver];  h = act(z) ...;  R = z_L
// A and B are per-node projections computed by ordinary linear ops. R is
// materialised [E, K]; the backward chains to dE/dr and to dE/dA, dE/dB
// (gathers over the receiver CSR and the transpose sender CSR: deterministic).
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#include "radial_host.hpp"
#include "linear_kernel.hpp"

namespace turbomace {
TM_PREC_BEGIN
namespace {

// How the edge MLP multiplies its [E, width] activations by a layer's weights (TM_ATT_GEMM).
//   kernel: the packed-weight kernel of the linear layers (linear_kernel.hpp): every output element has one fixed
//           order of operations, so the rows are split per thread count and the results are the same at any count.
//   blas:   OpenBLAS in calls whose rows depend on the row count only (kAttChunks calls of at least kAttMinRows
//           rows), each made inside a parallel region (OpenBLAS single-threaded): the same bits at any thread count.
//   old:    blas::gemm_rows, one row chunk per thread (TM_ATT_GEMM=0; for comparisons). OpenBLAS rounds a row
//           differently depending on the call it is in, so the forces and virial changed with the thread count.
// Default as the linear layers (TM_LIN_KERNEL): the kernel in the v3/v4 modules (FMA), OpenBLAS in the others.
enum class AttGemm { Old, Blas, Kernel };
#if defined(__x86_64__) && defined(__FMA__) && (defined(__AVX2__) || defined(__AVX512F__))
constexpr AttGemm kAttGemmDefault = AttGemm::Kernel;
#else
constexpr AttGemm kAttGemmDefault = AttGemm::Blas;
#endif
AttGemm att_gemm() {
  static const AttGemm v = [] {
    const char* s = std::getenv("TM_ATT_GEMM");
    if (!s || !*s) return kAttGemmDefault;
    const std::string t(s);
    return t == "0" ? AttGemm::Old : t == "blas" ? AttGemm::Blas : t == "kernel" ? AttGemm::Kernel : kAttGemmDefault;
  }();
  return v;
}
constexpr int64_t kAttChunks = 48, kAttMinRows = 128;

// C[m, n] = A[m, k] op(B) through OpenBLAS (AttGemm::Blas / Old)
void blas_edges(bool tB, int64_t m, int64_t n, int64_t k, const real* A, int64_t lda, const real* B, int64_t ldb,
                real* C, int64_t ldc) {
  if (att_gemm() == AttGemm::Old) return blas::gemm_rows(tB, m, n, k, 1.0, A, lda, B, ldb, 0.0, C, ldc);
  static const bool once = [] {  // OpenBLAS single-threaded, as gemm_rows sets it on first use
    blas::gemm_rows(false, 0, 0, 0, 1.0, static_cast<const real*>(nullptr), 1, nullptr, 1, 0.0,
                    static_cast<real*>(nullptr), 1);
    return true;
  }();
  (void)once;
  const int64_t rows = std::max(kAttMinRows, (m + kAttChunks - 1) / kAttChunks);
  const int64_t nc = (m + rows - 1) / rows;
  TM_PARALLEL_FOR  // also for a single chunk: inside a region the BLAS does not start threads of its own
  for (int64_t c = 0; c < nc; ++c) {
    const int64_t r0 = c * rows, r1 = std::min(m, r0 + rows);
    blas::gemm(false, tB, r1 - r0, n, k, 1.0, A + r0 * lda, lda, B, ldb, 0.0, C + r0 * ldc, ldc);
  }
}

// g[i] *= c act'(z[i]) for n elements (blocked, parallel; act_eval in ops_common.hpp)
void act_scale_grad(int fn, real c, const real* z, real* g, int64_t n) {
  const int64_t nb = (n + ACT_BLOCK - 1) / ACT_BLOCK;
  TM_PARALLEL_FOR
  for (int64_t b = 0; b < nb; ++b) {
    const int64_t i0 = b * ACT_BLOCK, m = std::min(ACT_BLOCK, n - i0);
    real d[ACT_BLOCK];
    act_eval(fn, c, z + i0, (real*)nullptr, d, m);
    for (int64_t k = 0; k < m; ++k) g[i0 + k] *= d[k];
  }
}

struct EdgeMlpOp : Op {
  RadialOp basis;  // basis / cutoff / transform only (no groups)
  std::vector<std::vector<real>> W;  // W[0] = W_r [nb, H]; W[j] [H_j, H_{j+1}]
  std::vector<int64_t> width;        // output width per layer
  std::vector<int> act;
  std::vector<real> cst;
  int64_t nb, K;
  double r_max;
  // per-call storage
  std::vector<real> F, dF;               // [E, nb] features and d/dr
  std::vector<std::vector<real>> Z, Hs;  // pre-activations / activations per layer
  std::vector<real> cut, dcut;
  std::vector<real> Hb, Gp, gF;  // lean path: hidden activation (then dE/dz), backward scratch (kept across calls)

  explicit EdgeMlpOp(const Params& p) : basis(p) {
    nb = basis.n_basis;
    K = p.i("n_out");
    r_max = p.f("r_max");
    const auto& a = p.ints("mlp_acts");
    const auto& c = p.reals("mlp_csts");
    for (size_t j = 0; j < a.size(); ++j) {
      const std::string key = j == 0 ? "w_r" : "w" + std::to_string(j);
      W.push_back(cvt<real>(p.reals(key)));
      width.push_back(p.shape.at(key)[1]);
      act.push_back(int(a[j]));
      cst.push_back(c[j]);
    }
    if (width.back() != K) throw std::runtime_error("edge_mlp: output width mismatch");
    if (att_gemm() == AttGemm::Kernel)
      for (size_t j = 0; j < W.size(); ++j) {
        const int64_t ki = in_width(j), ko = width[j];
        pk_f.emplace_back();
        pk_b.emplace_back();
        lin::pack_panels(W[j].data(), ki, ko, ko, 1, pk_f.back());  // forward: B = W [ki, ko]
        lin::pack_panels(W[j].data(), ko, ki, 1, ko, pk_b.back());  // backward: B = W^T [ko, ki]
      }
  }
  std::vector<lin::Packed> pk_f, pk_b;  // packed W[j] and W[j]^T (AttGemm::Kernel)
  int64_t in_width(size_t j) const { return j == 0 ? nb : width[j - 1]; }
  // C = A W[j] (A [m, in], C [m, out]) or, tB, C = A W[j]^T (A [m, out], C [m, in]); rows contiguous
  void mm(size_t j, bool tB, int64_t m, const real* A, real* C) const {
    const int64_t ki = in_width(j), ko = width[j];
    const int64_t kk = tB ? ko : ki, n = tB ? ki : ko;
    if (att_gemm() != AttGemm::Kernel) return blas_edges(tB, m, n, kk, A, kk, W[j].data(), ko, C, n);
    // any row split gives the same bits: one chunk per thread, cut at whole row tiles
    const lin::Src s{A, kk, (tB ? pk_b : pk_f)[j].data(), kk};
    const int64_t nt = tm_max_threads();
    const int64_t nc = std::max<int64_t>(1, std::min<int64_t>(nt, m / (4 * lin::kMR)));
    auto cut = [&](int64_t c) { return c == nc ? m : m * c / nc / lin::kMR * lin::kMR; };
    if (nc == 1) return lin::gemm(&s, 1, m, n, nullptr, C, n, false);
    TM_PARALLEL_FOR
    for (int64_t c = 0; c < nc; ++c) {
      const int64_t r0 = cut(c), r1 = cut(c + 1);
      lin::Src sc = s;
      sc.A = A + r0 * kk;
      lin::gemm(&sc, 1, r1 - r0, n, nullptr, C + r0 * n, n, false);
    }
  }
  // mm, then epi(r0, r1) on each block of rows of C as soon as the block is written (TM_ATT_FUSE): with the packed
  // kernel, inside each thread's chunk, one lin::gemm call per block of the rows lin::gemm takes at once, so the
  // block's rows of C (and of A) are still in L2 when epi reads them; with OpenBLAS (base module), after the product,
  // as a parallel pass over blocks. epi may overwrite the block's rows of A (they are not read again) and must touch
  // nothing outside its rows. The products are mm's (any row split gives the same bits), epi's arithmetic per row
  // is the caller's: the same bits as mm and a separate pass.
  template <class Epi>
  void mm_epi(size_t j, bool tB, int64_t m, const real* A, real* C, const Epi& epi) const {
    const int64_t ki = in_width(j), ko = width[j];
    const int64_t kk = tB ? ko : ki, n = tB ? ki : ko;
    if (att_gemm() != AttGemm::Kernel) {
      blas_edges(tB, m, n, kk, A, kk, W[j].data(), ko, C, n);
      constexpr int64_t rows = 64;
      const int64_t nblk = (m + rows - 1) / rows;
      TM_PARALLEL_FOR
      for (int64_t b = 0; b < nblk; ++b) epi(b * rows, std::min(m, (b + 1) * rows));
      return;
    }
    const lin::Src s{A, kk, (tB ? pk_b : pk_f)[j].data(), kk};
    // the rows lin::gemm takes per block (kMC, or kMCWide above kWideBytes of packed weights)
    const int64_t wbytes = kk * lin::n_panels(n) * lin::kPW * int64_t(sizeof(real));
    const int64_t blk = wbytes > lin::kWideBytes ? lin::kMCWide : lin::kMC;
    auto chunk = [&](int64_t r0, int64_t r1) {
      for (int64_t b0 = r0; b0 < r1; b0 += blk) {
        const int64_t b1 = std::min(r1, b0 + blk);
        lin::Src sc = s;
        sc.A = A + b0 * kk;
        lin::gemm(&sc, 1, b1 - b0, n, nullptr, C + b0 * n, n, false);
        epi(b0, b1);
      }
    };
    const int64_t nt = tm_max_threads();
    const int64_t nc = std::max<int64_t>(1, std::min<int64_t>(nt, m / (4 * lin::kMR)));
    auto cut = [&](int64_t c) { return c == nc ? m : m * c / nc / lin::kMR * lin::kMR; };
    if (nc == 1) return chunk(0, m);
    TM_PARALLEL_FOR
    for (int64_t c = 0; c < nc; ++c) chunk(cut(c), cut(c + 1));
  }
  std::string name() const override { return "edge_mlp"; }
  void bwd_reads(std::vector<int>&) const override {}  // its own stored activations only
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::Edge;
    eng.val(out).cols = K;
  }
  size_t workspace_bytes() const override {
    size_t n = F.capacity() + dF.capacity() + cut.capacity() + dcut.capacity() + Hb.capacity() +
               Gp.capacity() + gF.capacity();
    for (const auto& z : Z) n += z.capacity();
    for (const auto& h : Hs) n += h.capacity();
    return n * sizeof(real);
  }
  void release_workspace() override {
    std::vector<real>().swap(F);
    std::vector<real>().swap(dF);
    std::vector<real>().swap(cut);
    std::vector<real>().swap(dcut);
    std::vector<real>().swap(Hb);
    std::vector<real>().swap(Gp);
    std::vector<real>().swap(gF);
    std::vector<std::vector<real>>().swap(Z);
    std::vector<std::vector<real>>().swap(Hs);
  }

  void features(const Graph& g) {
    const int64_t E = g.E;
    F.resize(size_t(E * nb));
    dF.resize(size_t(E * nb));
    cut.resize(size_t(E));
    dcut.resize(size_t(E));
    TM_PARALLEL_FOR
    for (int64_t e = 0; e < E; ++e) {
      const int s = g.species[g.sender[e]], t = g.species[g.receiver[e]];
      double c, dc, x, dx;
      poly_cutoff(g.r[e], basis.cut_rmax, basis.cut_p, c, dc);
      basis.transformed(g.r[e], s, t, x, dx);
      thread_local std::vector<double> bv, dbv;  // basis values in float64, stored as features
      bv.resize(size_t(nb));
      dbv.resize(size_t(nb));
      basis.basis_eval(x, bv.data(), dbv.data());
      real* f = F.data() + e * nb;
      real* df = dF.data() + e * nb;
      for (int64_t k = 0; k < nb; ++k) {
        const double b = bv[k], db = dbv[k] * dx;
        if (basis.apply_cutoff) {
          f[k] = real(b * c);
          df[k] = real(db * c + b * dc);
        } else {
          f[k] = real(b);
          df[k] = real(db);
        }
      }
      cut[e] = real(c);
      dcut[e] = real(dc);
    }
  }

  // Lean path (att; TM_ATT_MLP=0 keeps the original one for A/B): with a linear output layer and at least one
  // hidden layer, the output GEMM writes R directly and the output mask m_e (0 past r_max, cut(r) when the cutoff
  // multiplies the output) scales the rows of the last hidden activation instead, so no [E, K] pre-activation,
  // copy or gradient exists; hidden activations share one buffer (backward needs only the pre-activations).
  bool lean() const {
    static const bool on = env_on("TM_ATT_MLP");
    return on && W.size() >= 2 && act.back() < 0;
  }
  real mask(const Graph& g, int64_t e) const {
    return g.r[e] < r_max ? (basis.apply_cutoff ? real(1) : cut[e]) : real(0);
  }
  // Fused lean path (TM_ATT_FUSE=0 keeps the separate passes below): every elementwise pass runs as mm_epi's
  // epilogue on the rows the GEMM has just written, and the forward stores c act'(z) over z, so the backward
  // evaluates no activation (a SiLU pass over [E, 256] takes 50-85% of the time of a 256 x 256 GEMM). Each element
  // takes the same
  // operations as in the separate passes (act_eval gives the same value and derivative whether or not it also
  // writes the other): the same bits. Not for the last hidden layer when the cutoff multiplies the output
  // (apply_cutoff false): its backward also needs c act(z), so it keeps z.
  static bool fuse() {
    static const bool on = env_on("TM_ATT_FUSE");
    return on;
  }
  bool keeps_d(size_t j) const { return act[j] >= 0 && !(j + 2 == W.size() && !basis.apply_cutoff); }
  void forward_fused(Engine& eng, const Graph& g) {
    const int64_t E = g.E;
    const size_t L = W.size();
    const real* A = eng.val(in[1]).data.data();
    const real* B = eng.val(in[2]).data.data();
    int64_t maxh = 0;
    for (size_t j = 0; j + 1 < L; ++j) maxh = std::max(maxh, width[j]);
    if (int64_t(Hb.size()) < E * maxh) Hb.resize(size_t(E * maxh));
    Z.resize(L - 1);
    Hs.clear();
    real* H = Hb.data();
    for (size_t j = 0; j + 1 < L; ++j) {
      const int64_t w = width[j];
      if (int64_t(Z[j].size()) < E * w) Z[j].resize(size_t(E * w));
      real* Zj = Z[j].data();
      const bool first = j == 0, masked = j + 2 == L, kd = keeps_d(j);
      const int fn = act[j];
      const real cj = cst[j];
      // rows [e0, e1) of z (+ A[sender] + B[receiver]) -> h = c act(z) (masked), z -> c act'(z)
      auto rows = [&, Zj, H, w, first, masked, kd, fn, cj](int64_t e0, int64_t e1) {
        for (int64_t e = e0; e < e1; ++e) {
          real* z = Zj + e * w;
          real* h = H + e * w;
          if (first) {
            const real* a = A + int64_t(g.sender[e]) * w;
            const real* b = B + int64_t(g.receiver[e]) * w;
            for (int64_t k = 0; k < w; ++k) z[k] += a[k] + b[k];
          }
          if (fn >= 0)
            act_eval(fn, cj, z, h, kd ? z : (real*)nullptr, w);
          else
            std::copy(z, z + w, h);
          if (masked) {
            const real m = mask(g, e);
            for (int64_t k = 0; k < w; ++k) h[k] = m * h[k];
          }
        }
      };
      mm_epi(j, false, E, first ? F.data() : H, Zj, rows);  // layer j > 0 overwrites its input rows in place
    }
    mm(L - 1, false, E, H, eng.val(out).data.data());
  }
  void backward_fused(Engine& eng, const Graph& g) {
    const int64_t E = g.E;
    const size_t L = W.size();
    real* gr = eng.val(eng.r_id).grad.data();
    int64_t maxh = 0;
    for (size_t j = 0; j + 1 < L; ++j) maxh = std::max(maxh, width[j]);
    if (int64_t(Hb.size()) < E * maxh) Hb.resize(size_t(E * maxh));
    if (int64_t(Gp.size()) < E * maxh) Gp.resize(size_t(E * maxh));
    real* G0 = Hb.data();
    real* G1 = Gp.data();
    const int64_t wl = width[L - 2];
    {
      // P = GR W_out^T (in Gp); G = mask * P * c act'(z) (in Hb); dE/dr += dcut <P, c act(z)> when the cutoff
      // multiplies the output (the separate pass's code for that term)
      const int fn = act[L - 2];
      const real cj = cst[L - 2];
      const bool ac = basis.apply_cutoff, kd = keeps_d(L - 2);
      const real* Zl = Z[L - 2].data();
      const real* P = G1;
      real* Gl = G0;
      auto rows = [&, fn, cj, ac, kd, Zl, P, Gl, wl](int64_t e0, int64_t e1) {
        thread_local std::vector<real> fa, da;
        for (int64_t e = e0; e < e1; ++e) {
          const bool on = g.r[e] < r_max;
          const real m = on ? (ac ? real(1) : cut[e]) : real(0);
          const real* p = P + e * wl;
          const real* z = Zl + e * wl;
          real* gg = Gl + e * wl;
          const bool need_f = on && !ac;
          const real* d = z;  // c act'(z) stored by the forward
          if (fn >= 0 && !kd) {
            fa.resize(size_t(wl));
            da.resize(size_t(wl));
            act_eval(fn, cj, z, need_f && act_simd_enabled() ? fa.data() : nullptr, da.data(), wl);
            d = da.data();
          }
          if (need_f) {
            real acc = 0;
            if (fn >= 0 && act_simd_enabled()) {
              for (int64_t k = 0; k < wl; ++k) acc += p[k] * fa[size_t(k)];
            } else {
              for (int64_t k = 0; k < wl; ++k) acc += p[k] * (fn >= 0 ? cj * act_f(fn, z[k]) : z[k]);
            }
            gr[e] += dcut[e] * acc;
          }
          for (int64_t k = 0; k < wl; ++k) {
            real v = m * p[k];
            if (fn >= 0) v *= d[k];
            gg[k] = v;
          }
        }
      };
      mm_epi(L - 1, true, E, eng.val(out).grad.data(), G1, rows);
    }
    for (size_t j = L - 2; j > 0; --j) {
      const int64_t wp = width[j - 1];
      const real* D = act[j - 1] >= 0 ? Z[j - 1].data() : nullptr;  // c act'(z), keeps_d(j - 1)
      real* Gn = G1;
      auto rows = [D, Gn, wp](int64_t e0, int64_t e1) {
        if (D)
          for (int64_t i = e0 * wp; i < e1 * wp; ++i) Gn[i] *= D[i];
      };
      mm_epi(j, true, E, G0, G1, rows);
      std::swap(G0, G1);
    }
    backward_tail(eng, g, G0, gF, true);
  }

  void forward_lean(Engine& eng, const Graph& g) {
    if (fuse()) return forward_fused(eng, g);
    const int64_t E = g.E;
    const size_t L = W.size();
    const real* A = eng.val(in[1]).data.data();
    const real* B = eng.val(in[2]).data.data();
    int64_t maxh = 0;
    for (size_t j = 0; j + 1 < L; ++j) maxh = std::max(maxh, width[j]);
    if (int64_t(Hb.size()) < E * maxh) Hb.resize(size_t(E * maxh));
    Z.resize(L - 1);
    Hs.clear();
    for (size_t j = 0; j + 1 < L; ++j) {
      const int64_t w = width[j];
      if (int64_t(Z[j].size()) < E * w) Z[j].resize(size_t(E * w));
      if (j == 0) mm(0, false, E, F.data(), Z[0].data());
      else
        mm(j, false, E, Hb.data(), Z[j].data());
      const bool first = j == 0, masked = j + 2 == L;
      const int fn = act[j];
      const real cj = cst[j];
      TM_PARALLEL_FOR
      for (int64_t e = 0; e < E; ++e) {
        real* z = Z[j].data() + e * w;
        real* h = Hb.data() + e * w;
        if (first) {
          const real* a = A + int64_t(g.sender[e]) * w;
          const real* b = B + int64_t(g.receiver[e]) * w;
          for (int64_t k = 0; k < w; ++k) z[k] += a[k] + b[k];
        }
        if (fn >= 0)
          act_eval(fn, cj, z, h, (real*)nullptr, w);
        else
          std::copy(z, z + w, h);
        if (masked) {
          const real m = mask(g, e);
          for (int64_t k = 0; k < w; ++k) h[k] = m * h[k];
        }
      }
    }
    const int64_t wl = width[L - 2];
    mm(L - 1, false, E, Hb.data(), eng.val(out).data.data());
  }
  void backward_lean(Engine& eng, const Graph& g) {
    if (fuse()) return backward_fused(eng, g);
    const int64_t E = g.E;
    const size_t L = W.size();
    real* gr = eng.val(eng.r_id).grad.data();
    int64_t maxh = 0;
    for (size_t j = 0; j + 1 < L; ++j) maxh = std::max(maxh, width[j]);
    // dE/dz lives in Hb (the forward activations are not read again) and Gp: no third [E, max hidden] buffer
    if (int64_t(Hb.size()) < E * maxh) Hb.resize(size_t(E * maxh));
    if (int64_t(Gp.size()) < E * maxh) Gp.resize(size_t(E * maxh));
    real* G0 = Hb.data();
    real* G1 = Gp.data();
    const int64_t wl = width[L - 2];
    // P = GR W_out^T; G = mask * P * act'; dE/dr += dcut <P, act(Z)> when the cutoff multiplies the output
    mm(L - 1, true, E, eng.val(out).grad.data(), Gp.data());
    {
      const int fn = act[L - 2];
      const real cj = cst[L - 2];
      const bool ac = basis.apply_cutoff;
      TM_PARALLEL_FOR
      for (int64_t e = 0; e < E; ++e) {
        const bool on = g.r[e] < r_max;
        const real m = on ? (ac ? real(1) : cut[e]) : real(0);
        const real* p = Gp.data() + e * wl;
        const real* z = Z[L - 2].data() + e * wl;
        real* gg = G0 + e * wl;
        // c act(z) (when the cutoff term needs it) and c act'(z) of the row
        thread_local std::vector<real> fa, da;
        const bool need_f = on && !ac;
        if (fn >= 0) {
          fa.resize(size_t(wl));
          da.resize(size_t(wl));
          act_eval(fn, cj, z, need_f && act_simd_enabled() ? fa.data() : nullptr, da.data(), wl);
        }
        if (need_f) {
          real acc = 0;
          if (fn >= 0 && act_simd_enabled()) {
            for (int64_t k = 0; k < wl; ++k) acc += p[k] * fa[size_t(k)];
          } else {
            // the previous loop as it was: without the library call in it GCC vectorises the products and adds
            // them in order, so FMA builds (v3, v4) would no longer contract them and TM_ACT_SIMD=0 would change
            for (int64_t k = 0; k < wl; ++k) acc += p[k] * (fn >= 0 ? cj * act_f(fn, z[k]) : z[k]);
          }
          gr[e] += dcut[e] * acc;
        }
        for (int64_t k = 0; k < wl; ++k) {
          real v = m * p[k];
          if (fn >= 0) v *= da[size_t(k)];
          gg[k] = v;
        }
      }
    }
    for (size_t j = L - 2; j > 0; --j) {
      const int64_t wp = width[j - 1];
      mm(j, true, E, G0, G1);
      std::swap(G0, G1);
      if (act[j - 1] >= 0) {
        const int fn = act[j - 1];
        const real cj = cst[j - 1];
        const real* z = Z[j - 1].data();
        real* gg = G0;
        act_scale_grad(fn, cj, z, gg, E * wp);
      }
    }
    backward_tail(eng, g, G0, gF);
  }
  // from G = dE/dz1 [E, H0]: dE/dr through the basis, dE/dA (senders), dE/dB (receivers)
  void backward_tail(Engine& eng, const Graph& g, const real* Gz, std::vector<real>& grad_basis, bool fused = false) {
    const int64_t E = g.E, N = g.N;
    real* gr = eng.val(eng.r_id).grad.data();
    const int64_t H0 = width[0];
    if (int64_t(grad_basis.size()) < E * nb) grad_basis.resize(size_t(E * nb));
    if (fused) {
      const real* gb = grad_basis.data();
      const real* df = dF.data();
      const int64_t nbb = nb;
      mm_epi(0, true, E, Gz, grad_basis.data(), [gr, gb, df, nbb](int64_t e0, int64_t e1) {
        for (int64_t e = e0; e < e1; ++e) gr[e] += dot8(gb + e * nbb, df + e * nbb, nbb);
      });
    } else {
      mm(0, true, E, Gz, grad_basis.data());
      TM_PARALLEL_FOR
      for (int64_t e = 0; e < E; ++e) gr[e] += dot8(grad_basis.data() + e * nb, dF.data() + e * nb, nb);
    }
    Value& Av = eng.val(in[1]);
    Value& Bv = eng.val(in[2]);
    if (Av.needs_grad) {
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < N; ++n) {
        real* ga = Av.grad.data() + n * H0;
        for (int64_t q = g.send_ptr[n]; q < g.send_ptr[n + 1]; ++q) {
          const real* gz = Gz + g.send_edges[q] * H0;
          for (int64_t k = 0; k < H0; ++k) ga[k] += gz[k];
        }
      }
    }
    if (Bv.needs_grad) {
      TM_PARALLEL_FOR
      for (int64_t n = 0; n < N; ++n) {
        real* gb = Bv.grad.data() + n * H0;
        for (int64_t e = g.row_ptr[n]; e < g.row_ptr[n + 1]; ++e) {
          const real* gz = Gz + e * H0;
          for (int64_t k = 0; k < H0; ++k) gb[k] += gz[k];
        }
      }
    }
  }

  void forward(Engine& eng, const Graph& g) override {
    const int64_t E = g.E;
    const real* A = eng.val(in[1]).data.data();
    const real* B = eng.val(in[2]).data.data();
    const int64_t H0 = width[0];
    features(g);
    if (lean()) return forward_lean(eng, g);
    const size_t L = W.size();
    Z.resize(L);
    Hs.resize(L);
    Z[0].resize(size_t(E * H0));
    mm(0, false, E, F.data(), Z[0].data());
    TM_PARALLEL_FOR
    for (int64_t e = 0; e < E; ++e) {
      const real* a = A + int64_t(g.sender[e]) * H0;
      const real* b = B + int64_t(g.receiver[e]) * H0;
      real* z = Z[0].data() + e * H0;
      for (int64_t k = 0; k < H0; ++k) z[k] += a[k] + b[k];
    }
    for (size_t j = 0; j < L; ++j) {
      const int64_t w = width[j];
      Hs[j].resize(size_t(E * w));
      const int64_t n = E * w;
      if (act[j] >= 0) {
        const int fn = act[j];
        const real cj = cst[j];
        const real* z = Z[j].data();
        real* h = Hs[j].data();
        const int64_t nb = (n + ACT_BLOCK - 1) / ACT_BLOCK;
        TM_PARALLEL_FOR
        for (int64_t b = 0; b < nb; ++b) {
          const int64_t i0 = b * ACT_BLOCK;
          act_eval(fn, cj, z + i0, h + i0, (real*)nullptr, std::min(ACT_BLOCK, n - i0));
        }
      } else {
        std::copy(Z[j].begin(), Z[j].begin() + n, Hs[j].begin());
      }
      if (j + 1 < L) {
        Z[j + 1].resize(size_t(E * width[j + 1]));
        mm(j + 1, false, E, Hs[j].data(), Z[j + 1].data());
      }
    }
    real* R = eng.val(out).data.data();
    const real* Hl = Hs[L - 1].data();
    TM_PARALLEL_FOR
    for (int64_t e = 0; e < E; ++e) {
      const real m = g.r[e] < r_max ? (basis.apply_cutoff ? real(1) : cut[e]) : real(0);
      for (int64_t k = 0; k < K; ++k) R[e * K + k] = m * Hl[e * K + k];
    }
  }

  void backward(Engine& eng, const Graph& g) override {
    if (lean()) return backward_lean(eng, g);
    const int64_t E = g.E;
    const real* GR = eng.val(out).grad.data();
    real* gr = eng.val(eng.r_id).grad.data();
    const size_t L = W.size();
    const real* Hl = Hs[L - 1].data();
    // dE/d(last activations) and the cutoff term of dE/dr
    std::vector<real> G(size_t(E * K));
    TM_PARALLEL_FOR
    for (int64_t e = 0; e < E; ++e) {
      const bool on = g.r[e] < r_max;
      const real m = on ? (basis.apply_cutoff ? real(1) : cut[e]) : real(0);
      for (int64_t k = 0; k < K; ++k) G[e * K + k] = m * GR[e * K + k];
      if (on && !basis.apply_cutoff) gr[e] += dcut[e] * dot8(GR + e * K, Hl + e * K, K);
    }
    for (size_t j = L; j-- > 0;) {
      const int64_t w = width[j];
      if (act[j] >= 0) act_scale_grad(act[j], cst[j], Z[j].data(), G.data(), E * w);
      if (j == 0) break;
      std::vector<real> Gp(size_t(E * width[j - 1]));
      mm(j, true, E, G.data(), Gp.data());
      G.swap(Gp);
    }
    std::vector<real> grad_basis;
    backward_tail(eng, g, G.data(), grad_basis);
  }
};

// per-atom input supplied at compute time (user atom order)
struct NodeInputOp : Op {
  Irreps ir;
  explicit NodeInputOp(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) {}
  std::string name() const override { return "node_input"; }
  void bwd_reads(std::vector<int>&) const override {}  // backward reads no forward data
  void declare(Engine& eng) override {
    eng.val(out).kind = Kind::NodeFeat;
    eng.val(out).ir = ir;
  }
  // One atom's row [D] (its blocks side by side, null: zeros) to node j of the block-major value
  void put(real* o, int64_t N, int64_t j, const real* row) const {
    for (size_t b = 0; b < ir.b.size(); ++b) {
      const int64_t w = ir.block_dim(int(b)), off = ir.b[b].off;
      if (row) std::memcpy(o + N * off + j * w, row + off, size_t(w) * sizeof(real));
      else std::fill(o + N * off + j * w, o + N * off + (j + 1) * w, real(0));
    }
  }
  void forward(Engine& eng, const Graph& g) override {
    const auto& src = eng.input(out);
    const auto& perm = eng.internal_to_user_nodes();
    const int64_t D = ir.dim;
    real* o = eng.val(out).data.data();
    if (const auto* R = eng.input_rows(out)) {  // rows of the caller's array (Engine::set_input_rows)
      if (R->n != g.N) throw std::runtime_error("node_input: set_input_rows needs one row index per node");
      TM_PARALLEL_FOR
      for (int64_t j = 0; j < g.NA; ++j) {
        const int64_t r = R->rows[perm[size_t(j)]];
        put(o, g.N, j, r < 0 ? nullptr : R->values + r * D);
      }
      return;
    }
    if (eng.input_per_system(out)) {  // one row per system, gathered by the graph's system index
      if (int64_t(src.size()) != g.S * D) throw std::runtime_error("node_input: missing or wrong-size input");
      for (int64_t j = 0; j < g.N; ++j) put(o, g.N, j, src.data() + int64_t(g.system[size_t(j)]) * D);
      return;
    }
    if (int64_t(src.size()) != g.N * D) throw std::runtime_error("node_input: missing or wrong-size input");
    for (int64_t j = 0; j < g.N; ++j) put(o, g.N, j, src.data() + perm[size_t(j)] * D);
  }
};

// The uniform external electric field of each atom's system as a 1x1o vector per atom (V/Angstrom, from
// Engine::set_system_inputs; none: zero), the input of a MACEField model's field blocks. The value always
// needs a gradient: Engine::add_grad_output keeps it, and the sum of its rows over a system is dE/dfield.
struct FieldInputOp : Op {
  explicit FieldInputOp(const Params&) {}
  std::string name() const override { return "field_input"; }
  void bwd_reads(std::vector<int>&) const override {}
  void declare(Engine& eng) override {
    Value& v = eng.val(out);
    v.kind = Kind::NodeFeat;
    v.ir = Irreps::from({1, 1, -1});
    v.needs_grad = true;
  }
  void forward(Engine& eng, const Graph& g) override {
    const double* f = eng.systems.field;
    real* o = eng.val(out).data.data();
    for (int64_t j = 0; j < g.N; ++j) {
      const int64_t s = g.system[size_t(j)];
      for (int c = 0; c < 3; ++c) o[3 * j + c] = f ? real(f[3 * s + c]) : real(0);
    }
  }
};

}  // namespace

std::unique_ptr<Op> make_edge_mlp_op(const std::string& kind, const Params& p) {
  if (kind == "edge_mlp") return std::make_unique<EdgeMlpOp>(p);
  if (kind == "node_input") return std::make_unique<NodeInputOp>(p);
  if (kind == "field_input") return std::make_unique<FieldInputOp>(p);
  return nullptr;
}
TM_PREC_END

}  // namespace turbomace
