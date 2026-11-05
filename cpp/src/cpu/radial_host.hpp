#pragma once
// Host-side radial functions: exact MLP (forward-mode d/dr) and the adaptive
// cubic-Hermite tables built from it. Shared by the CPU and CUDA backends.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <type_traits>
#include <unistd.h>

#include "ops_common.hpp"
#include "turbomace/env.hpp"

namespace turbomace {

TM_PREC_BEGIN
// Host-side radial setup is float64 in every build; only eval() writes the feature type.
struct Layer {
  int64_t n_in, n_out;
  std::vector<double> W;  // [n_in, n_out]
  std::vector<double> b;  // bias (optional)
  std::vector<double> ln_g, ln_b;  // LayerNorm (optional)
  double ln_eps = 0;
  int act = -1;         // -1: none
  double cst = 1;
  std::vector<float> Wf, bf, ln_gf, ln_bf;  // float copies for the batched float evaluation
};
struct Group {
  std::vector<Layer> layers;
  int post = 0;  // 0 none, 1 tanh(x^2)
  int64_t col = 0, ncol = 0;
  bool pair_inputs = false;     // input = [basis, src[Z_s], tgt[Z_t]]
  std::vector<double> src, tgt;   // [n_el, width]
  int64_t pair_w = 0;
  std::vector<float> srcf, tgtf;
};

enum Basis { BASIS_BESSEL = 0, BASIS_GAUSSIAN = 1, BASIS_CHEBYSHEV = 2 };
enum Transform { TRANSFORM_NONE = 0, TRANSFORM_AGNESI = 1, TRANSFORM_SOFT = 2 };

struct RadialOp : Op, RadialFn {
  int basis = BASIS_BESSEL;
  std::vector<double> bw;  // bessel frequencies / gaussian centres
  double prefactor = 1, gcoeff = 0;
  int64_t n_basis = 0;
  int cut_p;
  double cut_rmax;
  int transform;
  double tq = 0, tp = 0, ta = 0, talpha = 0;
  std::vector<double> radii;
  bool apply_cutoff;
  std::vector<Group> groups;
  int64_t n_out;
  int64_t max_width = 0;
  int64_t hidden_width = 0;  // widest layer input (the batched evaluation's scratch width)
  bool pair_dependent = false;  // any group with element-pair inputs

  // spline tables: [0, r_max) is split into kSeg equal segments, each with its
  // own power-of-two number of uniform intervals (adaptive knot density: the
  // trained radial MLPs are far rougher at short range than near r_max).
  static constexpr int kSeg = 32;
  // the CPU exact MLP's cost in the fallback notice (CUDA replaces this part of the message with its own)
  static constexpr const char* kExactCostCpu = "about 1.6x on MACE-OMAT-0 medium on the CPU";
  bool use_spline = false;
  int64_t n_int = 0;                 // total intervals per table
  double seg_len = 0, inv_seg_len = 0;
  int64_t seg_start[kSeg + 1] = {};  // first interval of each segment
  int32_t seg_n[kSeg] = {};          // intervals in each segment
  double seg_inv_h[kSeg] = {};
  // Match CPU feature precision. CUDA/Metal can request float-rounded coefficients
  // in the double host copy before converting them on upload.
  // Allocator whose resize leaves the values uninitialised: the table build's parallel fill tasks write (and
  // first-touch) every entry, instead of one thread zeroing up to 1.8 GB first (TM_TABLE_PAR=0 zeroes, A/B).
  template <class T>
  struct NoInitAlloc : std::allocator<T> {
    template <class U>
    struct rebind {
      using other = NoInitAlloc<U>;
    };
    NoInitAlloc() = default;
    template <class U>
    NoInitAlloc(const NoInitAlloc<U>&) noexcept {}
    template <class U>
    void construct(U* p) noexcept {
      ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) {
      ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
  };
  std::vector<real, NoInitAlloc<real>> table;  // [n_tables][n_int][4][n_out]
  std::vector<int32_t> pair_table;   // [n_el*n_el] -> table id (or -1)
  int n_el = 0;
  // Per-pair grids (CPU/CUDA, TM_PAIR_GRID=0 disables; Metal keeps the shared grid): with several tables each
  // table chooses its own interval count per segment instead of the maximum over all pairs (the Agnesi and Soft
  // transforms move the rough short-range part of every pair to its own r0). Rows of table p, segment g start
  // at pseg_start[p * (nsp + 1) + g] (absolute, so n_int is then the total row count of all tables). The
  // per-pair grids use nsp segments (TM_PAIR_SEGS, default 128) of length pseg_len: the short-range part
  // needs up to ~1000 intervals per 0.19 A segment, the tail 12-32, so finer segments follow it more closely.
  bool per_pair = false;
  int nsp = kSeg;
  double pseg_len = 0, inv_pseg_len = 0;
  std::vector<int64_t> pseg_start;  // [P][nsp + 1]
  std::vector<int32_t> pseg_n;      // [P][nsp]
  std::vector<double> pseg_inv_h;   // [P][nsp]
  // the same per ordered element pair (s * n_el + t) and segment, packed in one 16-byte record: CUDA's locate
  // reads it with one load and skips the dependent pair_table load. Absent pairs: n = 1, start = 0.
  struct PairSeg {
    double inv_h;
    int32_t start, n;
  };
  std::vector<PairSeg> pseg_rec;  // [n_el * n_el][nsp]
  std::string fallback_notice;  // set when the spline tables were dropped for the exact MLP
  std::string accuracy_notice;  // interpolation target not met at the interval cap
  std::string storage_notice;   // sampled error exceeds the target after coefficient storage

  RadialOp(const Params& p) {
    basis = int(p.i("basis"));
    if (basis == BASIS_BESSEL) {
      bw = p.reals("basis_w");
      prefactor = p.f("prefactor");
      n_basis = int64_t(bw.size());
    } else if (basis == BASIS_GAUSSIAN) {
      bw = p.reals("basis_w");
      gcoeff = p.f("gcoeff");
      n_basis = int64_t(bw.size());
    } else {
      n_basis = p.i("n_basis");
    }
    cut_p = int(p.i("cutoff_p"));
    cut_rmax = p.f("cutoff_rmax");
    transform = int(p.i("transform"));
    if (transform == TRANSFORM_AGNESI) {
      tq = p.f("t_q");
      tp = p.f("t_p");
      ta = p.f("t_a");
    } else if (transform == TRANSFORM_SOFT) {
      talpha = p.f("t_alpha");
    }
    if (transform != TRANSFORM_NONE) radii = p.reals("radii");
    apply_cutoff = p.i("apply_cutoff") != 0;
    n_out = p.i("n_out");
    // per group: n_layers, post, col, ncol, pair_inputs
    const auto& gi = p.ints("groups");
    const auto& acts = p.ints("acts");      // per layer: fn (-1 none)
    const auto& csts = p.reals("csts");
    const auto& flags = p.ints("lflags");   // per layer: has_bias, has_ln
    const auto& eps = p.reals("ln_eps");    // per layer
    size_t li = 0;
    for (size_t g = 0; g < gi.size() / 5; ++g) {
      Group G;
      const int nl = int(gi[5 * g]);
      G.post = int(gi[5 * g + 1]);
      G.col = gi[5 * g + 2];
      G.ncol = gi[5 * g + 3];
      G.pair_inputs = gi[5 * g + 4] != 0;
      const std::string gs = "g" + std::to_string(g);
      if (G.pair_inputs) {
        G.src = p.reals(gs + "_src");
        G.tgt = p.reals(gs + "_tgt");
        G.pair_w = p.shape.at(gs + "_src")[1];
        G.srcf.assign(G.src.begin(), G.src.end());
        G.tgtf.assign(G.tgt.begin(), G.tgt.end());
        pair_dependent = true;
      }
      for (int j = 0; j < nl; ++j, ++li) {
        Layer L;
        const std::string js = std::to_string(j);
        L.W = p.reals(gs + "_w" + js);
        const auto& sh = p.shape.at(gs + "_w" + js);
        L.n_in = sh[0];
        L.n_out = sh[1];
        L.act = int(acts[li]);
        L.cst = csts[li];
        if (flags[2 * li]) L.b = p.reals(gs + "_b" + js);
        if (flags[2 * li + 1]) {
          L.ln_g = p.reals(gs + "_lng" + js);
          L.ln_b = p.reals(gs + "_lnb" + js);
          L.ln_eps = eps[li];
        }
        max_width = std::max({max_width, L.n_in, L.n_out});
        if (j + 1 < nl) hidden_width = std::max(hidden_width, L.n_out);
        L.Wf.assign(L.W.begin(), L.W.end());
        L.bf.assign(L.b.begin(), L.b.end());
        L.ln_gf.assign(L.ln_g.begin(), L.ln_g.end());
        L.ln_bf.assign(L.ln_b.begin(), L.ln_b.end());
        G.layers.push_back(std::move(L));
      }
      groups.push_back(std::move(G));
    }
    max_width = std::max(max_width, n_basis);
    for (const auto& G : groups) max_width = std::max(max_width, n_basis + 2 * G.pair_w);
    hidden_width = std::max(hidden_width, n_basis);
    for (const auto& G : groups) {
      hidden_width = std::max(hidden_width, n_basis + 2 * G.pair_w);
      if (!G.layers.empty() && G.layers.back().n_out != G.ncol)  // not written straight into the output
        hidden_width = std::max(hidden_width, G.layers.back().n_out);
    }
  }
  std::string name() const override { return "radial"; }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::Edge;
    v.cols = 0;  // never materialised
    v.provider = static_cast<RadialFn*>(this);
  }

  // transformed distance x(r) and dx/dr
  void transformed(double r, int s, int t, double& x, double& dx) const {
    x = r;
    dx = 1;
    if (transform == TRANSFORM_AGNESI) {
      const double r0 = 0.5 * (radii[s] + radii[t]);
      const double u = r / r0;
      const double A = ta * std::pow(u, tq), B = 1 + std::pow(u, tq - tp);
      const double dA = ta * tq * std::pow(u, tq - 1) / r0;
      const double dB = (tq - tp) * std::pow(u, tq - tp - 1) / r0;
      const double f = A / B, df = (dA * B - A * dB) / (B * B);
      x = 1 / (1 + f);
      dx = -df * x * x;
    } else if (transform == TRANSFORM_SOFT) {
      const double r0 = radii[s] + radii[t];
      const double p0 = 0.75 * r0, p1 = (4.0 / 3.0) * r0, m = 0.5 * (p0 + p1);
      const double al = talpha / (p1 - p0);
      const double th = std::tanh(al * (r - m));
      const double sx = 0.5 * (1 + th);
      x = p0 + (r - p0) * sx;
      dx = sx + (r - p0) * 0.5 * al * (1 - th * th);
    }
  }

  // basis values and d/dx at x
  void basis_eval(double x, double* b, double* db) const {
    if (basis == BASIS_BESSEL) {
      for (int64_t k = 0; k < n_basis; ++k) {
        const double wx = bw[k] * x;
        if (std::abs(wx) < 1e-6) {
          b[k] = prefactor * bw[k] * (1 - wx * wx / 6);
          db[k] = prefactor * bw[k] * (-bw[k] * wx / 3);
        } else {
          b[k] = prefactor * std::sin(wx) / x;
          db[k] = prefactor * (bw[k] * std::cos(wx) * x - std::sin(wx)) / (x * x);
        }
      }
    } else if (basis == BASIS_GAUSSIAN) {
      for (int64_t k = 0; k < n_basis; ++k) {
        const double d = x - bw[k];
        b[k] = std::exp(gcoeff * d * d);
        db[k] = 2 * gcoeff * d * b[k];
      }
    } else {  // Chebyshev T_n(x), n = 1..N; dT_n/dx = n U_{n-1}(x)
      double T0 = 1, T1 = x, U0 = 1, U1 = 2 * x;
      for (int64_t n = 1; n <= n_basis; ++n) {
        b[n - 1] = T1;
        db[n - 1] = double(n) * U0;
        const double T2 = 2 * x * T1 - T0, U2 = 2 * x * U1 - U0;
        T0 = T1;
        T1 = T2;
        U0 = U1;
        U1 = U2;
      }
    }
  }

  // ------------------------------------------------------------ exact
  // value and d/dr of all n_out columns at distance r for species (s, t)
  void exact(double r, int s, int t, double* out, double* dout) const {
    const size_t W = size_t(max_width);
    thread_local std::vector<double> h0, d0, h1, d1, hz, dz;  // no allocation per call
    for (auto* v : {&h0, &d0, &h1, &d1, &hz, &dz})
      if (v->size() < W) v->resize(W);
    double cut, dcut;
    poly_cutoff(r, cut_rmax, cut_p, cut, dcut);
    double x, dx;
    transformed(r, s, t, x, dx);
    const int64_t nb = n_basis;
    basis_eval(x, h0.data(), d0.data());
    for (int64_t k = 0; k < nb; ++k) {
      const double b = h0[k], db = d0[k] * dx;
      if (apply_cutoff) {
        h0[k] = b * cut;
        d0[k] = db * cut + b * dcut;
      } else {
        h0[k] = b;
        d0[k] = db;
      }
    }
    for (const Group& G : groups) {
      int64_t w = nb;
      std::copy(h0.begin(), h0.begin() + nb, h1.begin());
      std::copy(d0.begin(), d0.begin() + nb, d1.begin());
      if (G.pair_inputs) {  // constant in r
        for (int64_t k = 0; k < G.pair_w; ++k) {
          h1[w + k] = G.src[s * G.pair_w + k];
          h1[w + G.pair_w + k] = G.tgt[t * G.pair_w + k];
          d1[w + k] = d1[w + G.pair_w + k] = 0;
        }
        w += 2 * G.pair_w;
      }
      for (const Layer& L : G.layers) {
        for (int64_t o = 0; o < L.n_out; ++o) {
          hz[o] = L.b.empty() ? 0 : L.b[o];
          dz[o] = 0;
        }
        for (int64_t i = 0; i < w; ++i) {
          const double a = h1[i], da = d1[i];
          const double* Wr = L.W.data() + i * L.n_out;
          for (int64_t o = 0; o < L.n_out; ++o) {
            hz[o] += a * Wr[o];
            dz[o] += da * Wr[o];
          }
        }
        if (!L.ln_g.empty()) {  // LayerNorm with its forward-mode derivative
          double mu = 0, dmu = 0;
          for (int64_t o = 0; o < L.n_out; ++o) {
            mu += hz[o];
            dmu += dz[o];
          }
          mu /= L.n_out;
          dmu /= L.n_out;
          double var = 0, cov = 0;
          for (int64_t o = 0; o < L.n_out; ++o) {
            var += (hz[o] - mu) * (hz[o] - mu);
            cov += (hz[o] - mu) * (dz[o] - dmu);
          }
          var /= L.n_out;
          cov /= L.n_out;
          const double inv = 1 / std::sqrt(var + L.ln_eps);
          for (int64_t o = 0; o < L.n_out; ++o) {
            const double xh = (hz[o] - mu) * inv;
            const double dxh = (dz[o] - dmu) * inv - xh * cov * inv * inv;
            hz[o] = xh * L.ln_g[o] + L.ln_b[o];
            dz[o] = dxh * L.ln_g[o];
          }
        }
        for (int64_t o = 0; o < L.n_out; ++o) {
          if (L.act >= 0) {
            h1[o] = L.cst * act_f(L.act, hz[o]);
            d1[o] = L.cst * act_df(L.act, hz[o]) * dz[o];
          } else {
            h1[o] = hz[o];
            d1[o] = dz[o];
          }
        }
        w = L.n_out;
      }
      for (int64_t o = 0; o < G.ncol; ++o) {
        double v = h1[o], dv = d1[o];
        if (G.post == 1) {
          const double tt = std::tanh(v * v);
          dv = (1 - tt * tt) * 2 * v * dv;
          v = tt;
        }
        if (!apply_cutoff) {
          dv = dv * cut + v * dcut;
          v = v * cut;
        }
        out[G.col + o] = v;
        if (dout) dout[G.col + o] = dv;
      }
    }
  }

  // ------------------------------------------------------------ batched exact (#23 follow-up)
  // The radial MLP of exact() for n distances at once, in forward mode in r: a [2n, w] activation per layer
  // (values in rows [0, n), d/dr in rows [n, 2n); only the values when dout is null), so one GEMM per layer carries
  // both, and the last layer's GEMM writes straight into out/dout. Species of row i: sp[i * sst], tp[i * sst]
  // (sst = 0: one pair for every row). Rows with r >= cut_rmax are zero (inactive edges), as eval().
  // T = double for the spline tables (host setup is float64 in every build), T = real for materialised weights.
  template <class T>
  struct RexBuf {
    std::vector<T> X, Z;
    std::vector<double> bv, bd, cu, dcu;
  };
  template <class T>
  static const T* tp_(const std::vector<double>& d, const std::vector<float>& f) {
    if constexpr (std::is_same_v<T, double>) return d.data();
    else return f.data();
  }
  // bias, LayerNorm and activation of one layer with their forward-mode derivatives, in place on value rows zv
  // (stride ldv) and derivative rows zd (stride ldd; null: values only)
  template <class T>
  static void rex_layer(const Layer& L, int64_t n, T* zv, int64_t ldv, T* zd, int64_t ldd) {
    const int64_t wo = L.n_out;
    const T* b = L.b.empty() ? nullptr : tp_<T>(L.b, L.bf);
    const bool ln = !L.ln_g.empty();
    const T* lg = ln ? tp_<T>(L.ln_g, L.ln_gf) : nullptr;
    const T* lb = ln ? tp_<T>(L.ln_b, L.ln_bf) : nullptr;
    const T cst = T(L.cst), eps = T(L.ln_eps);
    for (int64_t i = 0; i < n; ++i) {
      T* z = zv + i * ldv;
      T* dz = zd ? zd + i * ldd : nullptr;
      if (b)
        for (int64_t o = 0; o < wo; ++o) z[o] += b[o];
      if (ln) {
        T mu = 0, dmu = 0;
        for (int64_t o = 0; o < wo; ++o) mu += z[o];
        mu /= T(wo);
        if (dz) {
          for (int64_t o = 0; o < wo; ++o) dmu += dz[o];
          dmu /= T(wo);
        }
        T var = 0, cov = 0;
        for (int64_t o = 0; o < wo; ++o) var += (z[o] - mu) * (z[o] - mu);
        if (dz)
          for (int64_t o = 0; o < wo; ++o) cov += (z[o] - mu) * (dz[o] - dmu);
        var /= T(wo);
        cov /= T(wo);
        const T inv = T(1) / std::sqrt(var + eps);
        for (int64_t o = 0; o < wo; ++o) {
          const T xh = (z[o] - mu) * inv;
          if (dz) dz[o] = ((dz[o] - dmu) * inv - xh * cov * inv * inv) * lg[o];
          z[o] = xh * lg[o] + lb[o];
        }
      }
      if (L.act >= 0) {
        if (dz)
          for (int64_t o = 0; o < wo; ++o) dz[o] = cst * act_df(L.act, z[o]) * dz[o];
        for (int64_t o = 0; o < wo; ++o) z[o] = cst * act_f(L.act, z[o]);
      }
    }
  }
  // OpenBLAS single-threaded (it is called from inside our parallel loops); gemm_rows sets this on first use
  static void blas_serial() {
    static const bool once = [] {
      blas::gemm_rows(false, 0, 0, 0, 1.0, static_cast<const double*>(nullptr), 1, nullptr, 1, 0.0,
                      static_cast<double*>(nullptr), 1);
      return true;
    }();
    (void)once;
  }
  template <class T>
  void exact_rows(int64_t n, const double* r, const int32_t* sp, const int32_t* tp, int64_t sst, T* out,
                  int64_t ldo, T* dout, int64_t ldd, RexBuf<T>& buf) const {
    if (n <= 0) return;
    const int64_t nb = n_basis, R = dout ? 2 * n : n;
    buf.bv.resize(size_t(n * nb));
    buf.bd.resize(size_t(n * nb));
    buf.cu.resize(size_t(n));
    buf.dcu.resize(size_t(n));
    for (int64_t i = 0; i < n; ++i) {
      double cut, dcut, x, dx;
      poly_cutoff(r[i], cut_rmax, cut_p, cut, dcut);
      transformed(r[i], sp[i * sst], tp[i * sst], x, dx);
      double* h0 = buf.bv.data() + i * nb;
      double* d0 = buf.bd.data() + i * nb;
      basis_eval(x, h0, d0);
      for (int64_t k = 0; k < nb; ++k) {
        const double b = h0[k], db = d0[k] * dx;
        if (apply_cutoff) {
          h0[k] = b * cut;
          d0[k] = db * cut + b * dcut;
        } else {
          d0[k] = db;
        }
      }
      buf.cu[size_t(i)] = cut;
      buf.dcu[size_t(i)] = dcut;
    }
    buf.X.resize(size_t(R * hidden_width));
    buf.Z.resize(size_t(R * hidden_width));
    for (const Group& G : groups) {
      int64_t w = nb + 2 * G.pair_w;
      T* x = buf.X.data();
      T* z = buf.Z.data();
      const T* src = G.pair_inputs ? tp_<T>(G.src, G.srcf) : nullptr;
      const T* tgt = G.pair_inputs ? tp_<T>(G.tgt, G.tgtf) : nullptr;
      for (int64_t i = 0; i < n; ++i) {
        T* h = x + i * w;
        for (int64_t k = 0; k < nb; ++k) h[k] = T(buf.bv[size_t(i * nb + k)]);
        if (G.pair_inputs)  // constant in r
          for (int64_t k = 0; k < G.pair_w; ++k) {
            h[nb + k] = src[sp[i * sst] * G.pair_w + k];
            h[nb + G.pair_w + k] = tgt[tp[i * sst] * G.pair_w + k];
          }
        if (dout) {
          T* d = x + (n + i) * w;
          for (int64_t k = 0; k < nb; ++k) d[k] = T(buf.bd[size_t(i * nb + k)]);
          for (int64_t k = nb; k < w; ++k) d[k] = T(0);
        }
      }
      T* ov = out + G.col;
      T* od = dout ? dout + G.col : nullptr;
      const size_t nl = G.layers.size();
      bool written = false;
      for (size_t j = 0; j < nl; ++j) {
        const Layer& L = G.layers[j];
        const int64_t wo = L.n_out;
        const T* Wp = tp_<T>(L.W, L.Wf);
        if (j + 1 == nl && wo == G.ncol) {  // last layer: straight into the output columns
          blas::gemm(false, false, n, wo, w, 1.0, x, w, Wp, wo, 0.0, ov, ldo);
          if (od) blas::gemm(false, false, n, wo, w, 1.0, x + n * w, w, Wp, wo, 0.0, od, ldd);
          rex_layer<T>(L, n, ov, ldo, od, ldd);
          written = true;
        } else {
          blas::gemm(false, false, R, wo, w, 1.0, x, w, Wp, wo, 0.0, z, wo);
          rex_layer<T>(L, n, z, wo, dout ? z + n * wo : nullptr, wo);
          std::swap(x, z);
          w = wo;
        }
      }
      if (!written)
        for (int64_t i = 0; i < n; ++i)
          for (int64_t o = 0; o < G.ncol; ++o) {
            ov[i * ldo + o] = x[i * w + o];
            if (od) od[i * ldd + o] = x[(n + i) * w + o];
          }
      // post tanh(x^2), the output cutoff (when the basis carries none), zero past the cutoff
      for (int64_t i = 0; i < n; ++i) {
        T* v = ov + i * ldo;
        T* dv = od ? od + i * ldd : nullptr;
        if (r[i] >= cut_rmax) {
          std::fill(v, v + G.ncol, T(0));
          if (dv) std::fill(dv, dv + G.ncol, T(0));
          continue;
        }
        if (G.post == 1)
          for (int64_t o = 0; o < G.ncol; ++o) {
            const T tt = std::tanh(v[o] * v[o]);
            if (dv) dv[o] = (1 - tt * tt) * 2 * v[o] * dv[o];
            v[o] = tt;
          }
        if (!apply_cutoff) {
          const T c = T(buf.cu[size_t(i)]), dc = T(buf.dcu[size_t(i)]);
          for (int64_t o = 0; o < G.ncol; ++o) {
            if (dv) dv[o] = dv[o] * c + v[o] * dc;
            v[o] = v[o] * c;
          }
        }
      }
    }
  }

  // ------------------------------------------------------------ spline tables
  // Hermite coefficients of one interval [r0, r0+hh] from exact knot data.
  void interval_coefs(int s, int t, double r0, double hh, double* T, std::vector<double>& y0,
                      std::vector<double>& d0, std::vector<double>& y1, std::vector<double>& d1) const {
    auto knot = [&](double r, std::vector<double>& y, std::vector<double>& d) {
      exact(std::min<double>(std::max<double>(r, 1e-4), cut_rmax * (1 - 1e-12)), s, t, y.data(),
            d.data());
    };
    knot(r0, y0, d0);
    knot(r0 + hh, y1, d1);
    for (int64_t c = 0; c < n_out; ++c) {
      const double a = y0[c], m0 = hh * d0[c], b = y1[c], m1 = hh * d1[c];
      T[c] = a;
      T[n_out + c] = m0;
      T[2 * n_out + c] = 3 * (b - a) - 2 * m0 - m1;
      T[3 * n_out + c] = 2 * (a - b) + m0 + m1;
    }
  }

  void prepare(Engine& eng, const Graph&) override {
    prepare_tables(eng.n_elements, eng.opt, eng.present, eng.last_spline_error, std::is_same_v<real, float>,
                   pair_grid_enabled());
    if (!fallback_notice.empty()) eng.notify(fallback_notice);
    if (!accuracy_notice.empty()) eng.notify(accuracy_notice);
    if (!storage_notice.empty()) eng.notify(storage_notice);
  }

  static double scaled_error(double difference, double scale) {
    if (!std::isfinite(difference) || !std::isfinite(scale))
      return std::numeric_limits<double>::infinity();
    if (scale == 0) return difference == 0 ? 0 : std::numeric_limits<double>::infinity();
    return std::abs(difference) / scale;
  }

  // Build spline tables for the present elements (host). Returns via use_spline
  // whether tables are in use; err is max-accumulated.
  static int pair_segments() {
    const char* v = std::getenv("TM_PAIR_SEGS");
    const int n = v && *v ? std::atoi(v) : 128;
    return std::min(std::max(n, 1), 4096);
  }
  static bool pair_grid_enabled() {
    const char* v = std::getenv("TM_PAIR_GRID");
    return !(v && std::string(v) == "0");
  }

  void prepare_tables(int n_elements, const Options& opt, const std::vector<int32_t>& present,
                      double& last_err, bool store_float = std::is_same_v<real, float>,
                      bool pair_grid = false) {
    struct {
      int n_elements;
      const Options& opt;
      const std::vector<int32_t>& present;
    } eng{n_elements, opt, present};
    n_el = eng.n_elements;
    use_spline = eng.opt.spline;
    fallback_notice.clear();
    accuracy_notice.clear();
    storage_notice.clear();
    if (!use_spline) return;
    std::vector<std::pair<int, int>> pairs;
    pair_table.assign(size_t(n_el) * n_el, -1);
    const auto& pres = eng.present;
    if (pair_dependent) {  // ordered (sender, receiver) pairs
      for (size_t i = 0; i < pres.size(); ++i)
        for (size_t j = 0; j < pres.size(); ++j) {
          pair_table[pres[i] * n_el + pres[j]] = int32_t(pairs.size());
          pairs.push_back({pres[i], pres[j]});
        }
    } else if (transform == TRANSFORM_NONE) {
      pairs.push_back({pres.empty() ? 0 : pres[0], pres.empty() ? 0 : pres[0]});
      std::fill(pair_table.begin(), pair_table.end(), 0);
    } else {
      // The MLP sees the pair only through the transform, which depends on radii[s] + radii[t]: pairs
      // with the same sum (e.g. Zr and Hf, both 1.75 A) get bit-identical tables, so they share one
      // (TM_PAIR_DEDUP=0: one table per unordered pair, for A/B).
      const bool dedup = [] {
        const char* v = std::getenv("TM_PAIR_DEDUP");
        return !(v && std::string(v) == "0");
      }();
      std::vector<double> sums;
      for (size_t i = 0; i < pres.size(); ++i)
        for (size_t j = i; j < pres.size(); ++j) {
          const double sum = radii[pres[i]] + radii[pres[j]];
          int id = -1;
          if (dedup)
            for (size_t k = 0; k < sums.size(); ++k)
              if (sums[k] == sum) { id = int(k); break; }
          if (id < 0) {
            id = int(pairs.size());
            pairs.push_back({pres[i], pres[j]});
            sums.push_back(sum);
          }
          pair_table[pres[i] * n_el + pres[j]] = id;
          pair_table[pres[j] * n_el + pres[i]] = id;  // symmetric transform
        }
    }
    const int64_t P = int64_t(pairs.size());
    per_pair = pair_grid && P > 1;
    const bool fine_steps = per_pair && [] {
      const char* v = std::getenv("TM_GRID_STEPS");
      return !(v && std::string(v) == "0");
    }();
    const int64_t NG = per_pair ? P : 1;  // grids: one per table, or one shared
    // TM_PROFILE: phase times of the table build on stderr (model load / first call setup cost)
    const bool prof = turbomace::env_flag("TM_PROFILE");
    using clk = std::chrono::steady_clock;
    const auto t_start = clk::now();
    auto ms_since = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    seg_len = cut_rmax / kSeg;
    inv_seg_len = 1 / seg_len;
    nsp = per_pair ? pair_segments() : kSeg;
    const int NS = nsp;                    // segments of the grids being built
    const double SL = cut_rmax / NS;
    pseg_len = SL;
    inv_pseg_len = 1 / SL;
    const int32_t n_start = per_pair ? std::max(1, 4 * kSeg / NS) : 4;  // the shared grid's spacing
    // column scale: max |R| over the physical range, per column
    std::vector<double> colmax(n_out, double(0));
    const double rmin = eng.opt.spline_rmin;
    // The table build evaluates the MLP in batches (exact_rows, GEMMs per layer; #23 follow-up) instead of one
    // distance at a time. TM_TABLE_BATCH=0 keeps the per-distance evaluation (A/B).
    static const bool batched = [] {
      const char* v = std::getenv("TM_TABLE_BATCH");
      return !(v && std::string(v) == "0");
    }();
    // value and d/dr of n distances for pair (s, t): rows of Y/D [n, n_out]
    auto eval_rows = [&](int64_t n, const double* rr, int s, int t, double* Y, double* D, RexBuf<double>& buf) {
      if (batched) {
        const int32_t ps = s, pt = t;
        exact_rows<double>(n, rr, &ps, &pt, 0, Y, n_out, D, n_out, buf);
      } else {
        for (int64_t i = 0; i < n; ++i) exact(rr[i], s, t, Y + i * n_out, D ? D + i * n_out : nullptr);
      }
    };
    auto knot_r = [&](double r) { return std::min<double>(std::max<double>(r, 1e-4), cut_rmax * (1 - 1e-12)); };
    blas_serial();
    {
      // pairs in parallel (element-pair-dependent models have many), per-thread maxima merged at the end
#ifdef TURBOMACE_OPENMP
#pragma omp parallel if (P > 1)
#endif
      {
        std::vector<double> rr(600), Y(size_t(600 * n_out)), cm(size_t(n_out), 0.0);
        RexBuf<double> buf;
        for (int k = 0; k < 600; ++k) rr[size_t(k)] = rmin + (cut_rmax - rmin) * (k + 0.5) / 600;
#ifdef TURBOMACE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t pi = 0; pi < P; ++pi) {
          eval_rows(600, rr.data(), pairs[size_t(pi)].first, pairs[size_t(pi)].second, Y.data(), nullptr, buf);
          for (int k = 0; k < 600; ++k)
            for (int64_t c = 0; c < n_out; ++c) cm[size_t(c)] = std::max(cm[size_t(c)], std::abs(Y[size_t(k * n_out + c)]));
        }
#ifdef TURBOMACE_OPENMP
#pragma omp critical
#endif
        for (int64_t c = 0; c < n_out; ++c) colmax[size_t(c)] = std::max(colmax[size_t(c)], cm[size_t(c)]);
      }
      double gmax = 0;
      for (double v : colmax) gmax = std::max(gmax, v);
      for (double& v : colmax) v = std::max(v, 1e-6 * gmax);  // ignore all-but-zero columns
    }
    // choose intervals per segment: smallest power of two meeting the tolerance
    // at quarter/mid/three-quarter points, for every pair. Midpoints alone miss
    // the leading derivative error of a cubic Hermite interpolant.
    const double t_colmax = prof ? ms_since(t_start) : 0;
    const auto t_search0 = clk::now();
    std::vector<int32_t> nseg(NG * NS, n_start);
    std::vector<int> capped(NG * NS, 0);
    double err_all = 0;
    static constexpr double kTs[3] = {0.25, 0.5, 0.75};
    // sampled interpolation error of segment sgi (of NS, length SL) with n intervals for one element pair
    struct SearchScratch {
      RexBuf<double> buf;
      std::vector<double> rr, Y, D;
      std::vector<int> ks;
    };
    auto seg_err = [&](int sgi, int32_t n, const std::pair<int, int>& pr, SearchScratch& sc) {
      const double a = sgi * SL;
      const double hh = SL / n;
      double err = 0;
      const int stride = std::max(1, n / 64);
      auto& ks = sc.ks;
      ks.clear();
      for (int k = 0; k < n; k = k == n - 1 ? n : std::min(k + stride, n - 1))
        if (a + k * hh + hh >= rmin) ks.push_back(k);
      // rows per sampled interval: its two knots (clamped), then the three test points
      const int64_t m = int64_t(ks.size()), rows = 5 * m;
      sc.rr.resize(size_t(rows));
      sc.Y.resize(size_t(rows * n_out));
      sc.D.resize(size_t(rows * n_out));
      for (int64_t q = 0; q < m; ++q) {
        const double r0 = a + ks[size_t(q)] * hh;
        sc.rr[size_t(5 * q)] = knot_r(r0);
        sc.rr[size_t(5 * q + 1)] = knot_r(r0 + hh);
        for (int j = 0; j < 3; ++j) sc.rr[size_t(5 * q + 2 + j)] = r0 + kTs[j] * hh;
      }
      eval_rows(rows, sc.rr.data(), pr.first, pr.second, sc.Y.data(), sc.D.data(), sc.buf);
      for (int64_t q = 0; q < m; ++q) {
        const double r0 = a + ks[size_t(q)] * hh;
        const double* y0 = &sc.Y[size_t(5 * q * n_out)];
        const double* d0 = &sc.D[size_t(5 * q * n_out)];
        const double* y1 = y0 + n_out;
        const double* d1 = d0 + n_out;
        for (int j = 0; j < 3; ++j) {
          const double t = kTs[j];
          if (r0 + t * hh < rmin) continue;
          const double* ye = y0 + (2 + j) * n_out;
          const double* de = d0 + (2 + j) * n_out;
          // Value error and derivative error over a 0.1 A length scale.
          for (int64_t c = 0; c < n_out; ++c) {
            const double A = y0[c], B = hh * d0[c], m1 = hh * d1[c];
            const double C = 3 * (y1[c] - A) - 2 * B - m1, Dd = 2 * (A - y1[c]) + B + m1;
            const double v = A + t * (B + t * (C + t * Dd));
            const double dv = (B + t * (2 * C + 3 * t * Dd)) / hh;
            err = std::max(err, scaled_error(v - ye[c], colmax[c]));
            err = std::max(err, scaled_error(0.1 * (dv - de[c]), colmax[c]));
          }
        }
      }
      return err;
    };
    // grid gi covers the pairs [pairs_lo(gi), pairs_hi(gi)): its own pair (per-pair grids) or all of them (shared)
    auto pairs_lo = [&](int64_t gi) { return per_pair ? gi : int64_t(0); };
    auto pairs_hi = [&](int64_t gi) { return per_pair ? gi + 1 : P; };
    // TM_TABLE_LEVEL=0 (A/B): one task per (grid, segment) walks its powers of two over its pairs in order.
    // Default: level-synchronous, one task per (active grid-segment, pair) at each power, a segment stops once
    // all its pairs meet the tolerance. Same evaluations and the same maxima, so the same tables.
    static const bool by_level = [] {
      const char* v = std::getenv("TM_TABLE_LEVEL");
      return !(v && std::string(v) == "0");
    }();
    std::vector<double> gerr(size_t(NG * NS), 0.0);
    blas_serial();
    if (by_level) {
      std::vector<int32_t> cur(size_t(NG * NS), n_start);
      std::vector<int64_t> active;
      for (int64_t gs = 0; gs < NG * NS; ++gs)
        if (!((gs % NS) * SL + SL <= rmin)) active.push_back(gs);
      std::vector<int64_t> task_off;
      std::vector<double> terr;
      while (!active.empty()) {
        const int64_t na = int64_t(active.size());
        task_off.assign(size_t(na + 1), 0);
        for (int64_t ia = 0; ia < na; ++ia) {
          const int64_t gi = active[size_t(ia)] / NS;
          task_off[size_t(ia + 1)] = task_off[size_t(ia)] + pairs_hi(gi) - pairs_lo(gi);
        }
        const int64_t n_tasks = task_off[size_t(na)];
        terr.assign(size_t(n_tasks), 0.0);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel if (n_tasks > 1)
#endif
        {
          SearchScratch sc;
#ifdef TURBOMACE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
          for (int64_t task = 0; task < n_tasks; ++task) {
            const int64_t ia = std::upper_bound(task_off.begin(), task_off.end(), task) - task_off.begin() - 1;
            const int64_t gs = active[size_t(ia)], gi = gs / NS;
            terr[size_t(task)] = seg_err(int(gs % NS), cur[size_t(gs)],
                                         pairs[size_t(pairs_lo(gi) + task - task_off[size_t(ia)])], sc);
          }
        }
        std::vector<int64_t> next;
        for (int64_t ia = 0; ia < na; ++ia) {
          const int64_t gs = active[size_t(ia)];
          double err = 0;
          for (int64_t q = task_off[size_t(ia)]; q < task_off[size_t(ia + 1)]; ++q) err = std::max(err, terr[size_t(q)]);
          if (err <= eng.opt.spline_tol || !std::isfinite(err) || cur[size_t(gs)] >= 4096) {
            nseg[size_t(gs)] = cur[size_t(gs)];
            capped[size_t(gs)] = err > eng.opt.spline_tol;
            gerr[size_t(gs)] = err;
          } else {
            cur[size_t(gs)] *= 2;
            next.push_back(gs);
          }
        }
        active.swap(next);
      }
    } else {
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
      for (int64_t gs = 0; gs < NG * NS; ++gs) {
        const int64_t gi = gs / NS;
        if ((gs % NS) * SL + SL <= rmin) continue;
        SearchScratch sc;
        int32_t n = n_start;
        double err = 0;
        for (; n <= 4096; n *= 2) {
          err = 0;
          for (int64_t pi = pairs_lo(gi); pi < pairs_hi(gi); ++pi)
            err = std::max(err, seg_err(int(gs % NS), n, pairs[size_t(pi)], sc));
          if (err <= eng.opt.spline_tol || !std::isfinite(err)) break;
        }
        nseg[size_t(gs)] = std::min<int32_t>(n, 4096);
        capped[size_t(gs)] = err > eng.opt.spline_tol;
        gerr[size_t(gs)] = err;
      }
    }
    // per-pair grids (TM_GRID_STEPS=0 disables): try 5/8, 3/4 and 7/8 of the power of two that met the
    // tolerance (the cubic Hermite error falls as h^4, so the first power of two often overshoots)
    if (fine_steps) {
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
      for (int64_t gs = 0; gs < NG * NS; ++gs) {
        const int32_t n = nseg[size_t(gs)];
        const double err = gerr[size_t(gs)];
        if (!(std::isfinite(err) && n >= 8 && n <= 4096 && err <= eng.opt.spline_tol)) continue;
        if ((gs % NS) * SL + SL <= rmin) continue;
        SearchScratch sc;
        for (int m : {5 * n / 8, 3 * n / 4, 7 * n / 8}) {
          const double e = seg_err(int(gs % NS), m, pairs[size_t(gs / NS)], sc);
          if (std::isfinite(e) && e <= eng.opt.spline_tol) {
            nseg[size_t(gs)] = m;
            gerr[size_t(gs)] = e;
            break;
          }
        }
      }
    }
    for (double e : gerr) err_all = std::max(err_all, e);
    if (!std::isfinite(err_all))
      throw std::runtime_error("radial spline preparation encountered nonfinite values or derivatives");
    const double t_search = prof ? ms_since(t_search0) : 0;
    n_int = 0;
    pseg_start.assign(per_pair ? P * (NS + 1) : 0, 0);
    pseg_n.assign(per_pair ? P * NS : 0, 0);
    pseg_inv_h.assign(per_pair ? P * NS : 0, 0);
    if (per_pair) {  // the shared-grid fields are unused (zero)
      std::fill(seg_start, seg_start + kSeg + 1, int64_t(0));
      std::fill(seg_n, seg_n + kSeg, int32_t(0));
      std::fill(seg_inv_h, seg_inv_h + kSeg, 0.0);
      for (int64_t pi = 0; pi < P; ++pi) {
        for (int sgi = 0; sgi < NS; ++sgi) {
          pseg_start[pi * (NS + 1) + sgi] = n_int;
          pseg_n[pi * NS + sgi] = nseg[pi * NS + sgi];
          pseg_inv_h[pi * NS + sgi] = double(nseg[pi * NS + sgi]) / SL;
          n_int += nseg[pi * NS + sgi];
        }
        pseg_start[pi * (NS + 1) + NS] = n_int;
      }
      if (n_int >= (int64_t(1) << 31)) throw std::runtime_error("radial spline: too many per-pair rows");
      pseg_rec.assign(size_t(n_el) * n_el * NS, PairSeg{0.0, 0, 1});
      for (int64_t st = 0; st < int64_t(n_el) * n_el; ++st) {
        const int32_t tab = pair_table[size_t(st)];
        if (tab < 0) continue;
        for (int sgi = 0; sgi < NS; ++sgi)
          pseg_rec[size_t(st * NS + sgi)] = PairSeg{pseg_inv_h[tab * NS + sgi],
                                                    int32_t(pseg_start[tab * (NS + 1) + sgi]),
                                                    pseg_n[tab * NS + sgi]};
      }
      if (env_flag("TM_DEBUG"))
        for (int64_t pi = 0; pi < P; ++pi) {
          fprintf(stderr, "radial grid %d-%d:", pairs[pi].first, pairs[pi].second);
          for (int sgi = 0; sgi < NS; ++sgi) fprintf(stderr, " %d", pseg_n[pi * NS + sgi]);
          fprintf(stderr, "\n");
        }
    } else {
      for (int sgi = 0; sgi < kSeg; ++sgi) {
        seg_start[sgi] = n_int;
        seg_n[sgi] = nseg[sgi];
        seg_inv_h[sgi] = double(nseg[sgi]) / seg_len;
        n_int += nseg[sgi];
      }
      seg_start[kSeg] = n_int;
    }
    const int64_t rows_all = per_pair ? n_int : P * n_int;  // rows of all tables
    const int64_t bytes = rows_all * 4 * n_out * int64_t(store_float ? sizeof(float) : sizeof(real));
    if (bytes > eng.opt.spline_mem_budget) {
      use_spline = false;  // fall back to the exact MLP
      table.clear();
      char buf[512];
      snprintf(buf, sizeof buf,
               "the %lld spline table(s) need %.0f MB, above the spline memory budget of %.0f MB: "
               "falling back to the exact radial MLP, which is slower (%s; it keeps the radial weights and "
               "their r derivatives of every edge, %.1f KB per edge for this radial function). Use fewer distinct "
               "elements, raise spline_tol, or raise the budget "
               "with model.engine.set_options(True, spline_tol, budget_in_bytes).",
               (long long)P, bytes / 1048576.0, eng.opt.spline_mem_budget / 1048576.0, kExactCostCpu,
               2.0 * double(n_out) * double(store_float ? sizeof(float) : sizeof(real)) / 1024.0);
      fallback_notice = buf;
      return;
    }
    const auto t_fill0 = clk::now();
    static const bool par_alloc = [] {
      const char* v = std::getenv("TM_TABLE_PAR");
      return !(v && std::string(v) == "0");
    }();
    table.clear();
    table.shrink_to_fit();
    table.resize(size_t(rows_all * 4 * n_out));  // every entry is written by the fill tasks below
    if (!par_alloc) std::fill(table.begin(), table.end(), real(0));
    double stored_err = 0, t_mlp = 0;
    // TM_TABLE_SIMD=0 (A/B): the stored-table error measured column by column through scaled_error. Default: one
    // vectorised pass per sample point when every column scale is positive and finite (same values).
    static const bool simd_env = [] {
      const char* v = std::getenv("TM_TABLE_SIMD");
      return !(v && std::string(v) == "0");
    }();
    const bool simd_measure = simd_env && std::all_of(colmax.begin(), colmax.end(), [](double v) {
      return v > 0 && v <= std::numeric_limits<double>::max();
    });
    // table pi's segment layout: first row and interval count of segment sgi
    auto seg_row0 = [&](int64_t pi, int sgi) { return per_pair ? pseg_start[pi * (NS + 1) + sgi] : pi * n_int + seg_start[sgi]; };
    auto seg_cnt = [&](int64_t pi, int sgi) -> int64_t { return per_pair ? pseg_n[pi * NS + sgi] : seg_n[sgi]; };
    // One task per (pair, segment, block of kFill intervals): the block's nl + 1 knots are evaluated in one batch
    // (a knot shared by two blocks is evaluated by both), plus the quarter/midpoints of the sampled intervals (up to
    // 65 per segment).
    static constexpr int64_t kFill = 128;
    struct FillTask {
      int64_t pi, l0;
      int sgi;
    };
    std::vector<FillTask> tasks;
    for (int64_t pi = 0; pi < P; ++pi)
      for (int sgi = 0; sgi < NS; ++sgi)
        for (int64_t l0 = 0; l0 < seg_cnt(pi, sgi); l0 += kFill) tasks.push_back({pi, l0, sgi});
    const int64_t n_tasks = int64_t(tasks.size());
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(max : stored_err) reduction(+ : t_mlp)
#endif
    for (int64_t task = 0; task < n_tasks; ++task) {
      const int64_t pi = tasks[size_t(task)].pi, l0 = tasks[size_t(task)].l0;
      const int sgi = tasks[size_t(task)].sgi;
      const int s = pairs[size_t(pi)].first, t = pairs[size_t(pi)].second;
      const int64_t ns = seg_cnt(pi, sgi);
      const double hh = SL / ns;
      RexBuf<double> buf;
      std::vector<double> rr, Y, D, te, Ye, De;
      std::vector<int64_t> tl;
      {
        const int64_t nl = std::min(kFill, ns - l0);
        rr.resize(size_t(nl + 1));
        Y.resize(size_t((nl + 1) * n_out));
        D.resize(size_t((nl + 1) * n_out));
        for (int64_t k = 0; k <= nl; ++k) {
          const int64_t local = l0 + k;
          // as before: an interval's left end is r0, its right end r0 + hh
          const double r0 = sgi * SL + (local < ns ? local : local - 1) * hh;
          rr[size_t(k)] = knot_r(local < ns ? r0 : r0 + hh);
        }
        const auto t_m0 = clk::now();
        eval_rows(nl + 1, rr.data(), s, t, Y.data(), D.data(), buf);
        // sampled test points of this block
        tl.clear();
        te.clear();
        const int64_t stride = std::max<int64_t>(1, ns / 64);
        for (int64_t k = 0; k < nl; ++k) {
          const int64_t local = l0 + k;
          if (local % stride == 0 || local == ns - 1) {
            const double r0 = sgi * SL + local * hh;
            for (int j = 0; j < 3; ++j) {
              const double r = r0 + kTs[j] * hh;
              if (r < rmin || r >= cut_rmax) continue;
              tl.push_back(k * 3 + j);
              te.push_back(r);
            }
          }
        }
        Ye.resize(te.size() * size_t(n_out));
        De.resize(te.size() * size_t(n_out));
        eval_rows(int64_t(te.size()), te.data(), s, t, Ye.data(), De.data(), buf);
        if (prof) t_mlp += ms_since(t_m0);
        size_t ti = 0;
        for (int64_t k = 0; k < nl; ++k) {
          const int64_t local = l0 + k, i = seg_row0(pi, sgi) + local;
          const double r0 = sgi * SL + local * hh;
          const double* y0 = &Y[size_t(k * n_out)];
          const double* d0 = &D[size_t(k * n_out)];
          const double* y1 = y0 + n_out;
          const double* d1 = d0 + n_out;
          real* dst = table.data() + size_t(i) * 4 * n_out;
          for (int64_t c = 0; c < n_out; ++c) {
            const double A = y0[c], m0 = hh * d0[c], B = y1[c], m1 = hh * d1[c];
            const double cf[4] = {A, m0, 3 * (B - A) - 2 * m0 - m1, 2 * (A - B) + m0 + m1};
            for (int q = 0; q < 4; ++q) dst[q * n_out + c] = store_float ? real(float(cf[q])) : real(cf[q]);
          }
          // Measure the stored polynomial in double arithmetic, independently of
          // backend evaluation roundoff. Check both sides of every physical knot,
          // plus quarter/midpoints in up to 65 intervals per segment. This is a
          // sampled radial error, not a global bound or an energy/force tolerance.
          auto measure = [&](double tq, const double* y, const double* d) {
            const double r = r0 + tq * hh;
            if (r < rmin || r >= cut_rmax) return;
            if (simd_measure) {
              // the same quotients and maximum as scaled_error (positive finite scales), in one vectorised pass;
              // a nonfinite or overflowing quotient makes the error infinite, as there
              double mx = 0;
              int bad = 0;
#ifdef TURBOMACE_OPENMP
#pragma omp simd reduction(max : mx) reduction(| : bad)
#endif
              for (int64_t c = 0; c < n_out; ++c) {
                const double A = dst[c], B = dst[n_out + c], C = dst[2 * n_out + c], Dd = dst[3 * n_out + c];
                const double v = A + tq * (B + tq * (C + tq * Dd));
                const double dv = (B + tq * (2 * C + 3 * tq * Dd)) / hh;
                const double e1 = std::abs(v - y[c]) / colmax[c], e2 = std::abs(0.1 * (dv - d[c])) / colmax[c];
                bad |= int(!(e1 <= std::numeric_limits<double>::max())) | int(!(e2 <= std::numeric_limits<double>::max()));
                mx = std::max(mx, std::max(e1, e2));
              }
              stored_err = bad ? std::numeric_limits<double>::infinity() : std::max(stored_err, mx);
              return;
            }
            for (int64_t c = 0; c < n_out; ++c) {
              const double A = dst[c], B = dst[n_out + c], C = dst[2 * n_out + c], Dd = dst[3 * n_out + c];
              const double v = A + tq * (B + tq * (C + tq * Dd));
              const double dv = (B + tq * (2 * C + 3 * tq * Dd)) / hh;
              stored_err = std::max(stored_err, scaled_error(v - y[c], colmax[c]));
              stored_err = std::max(stored_err, scaled_error(0.1 * (dv - d[c]), colmax[c]));
            }
          };
          measure(0, y0, d0);
          measure(1, y1, d1);
          for (; ti < tl.size() && tl[ti] / 3 == k; ++ti)
            measure(kTs[tl[ti] % 3], &Ye[ti * size_t(n_out)], &De[ti * size_t(n_out)]);
        }
      }
    }
    if (prof)
      fprintf(stderr, "spline tables: %lld pair(s), %lld intervals, %lld columns: colmax %.1f ms, search %.1f ms, "
              "fill %.1f ms (MLP %.1f thread-ms)\n", (long long)P, (long long)n_int, (long long)n_out, t_colmax,
              t_search, ms_since(t_fill0), t_mlp);
    if (!std::isfinite(stored_err))
      throw std::runtime_error("radial spline storage produced nonfinite values or derivatives");
    last_err = std::max(last_err, stored_err);
    int capped_count = 0;  // segments capped in any table
    for (int sgi = 0; sgi < NS; ++sgi) {
      bool c = false;
      for (int64_t gi = 0; gi < NG; ++gi) c = c || capped[gi * NS + sgi];
      capped_count += c;
    }
    if (capped_count) {
      char buf[512];
      snprintf(buf, sizeof buf,
               "radial spline interpolation tolerance %.3g was not met in %d segment(s) at the "
               "4096-interval cap (interpolation estimate %.3g; stored-table sampled error %.3g). "
               "The capped tables remain in use; relax spline_tol or use exact radial mode on CPU.",
               eng.opt.spline_tol, capped_count, err_all, stored_err);
      accuracy_notice = buf;
    }
    if (stored_err > eng.opt.spline_tol) {
      char buf[512];
      snprintf(buf, sizeof buf,
               "radial spline stored-table sampled error %.3g exceeds spline_tol %.3g with %s "
               "coefficients. The tables remain in use; coefficient rounding is included in this "
               "diagnostic but does not drive grid refinement. Use exact radial mode on CPU%s.",
               stored_err, eng.opt.spline_tol, store_float ? "float32" : "float64",
               store_float ? " or FP64 coefficients for a lower rounding floor" : "");
      storage_notice = buf;
    }
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "radial: %lld pair tables x %.0f intervals%s x %lld cols, err %.2e, %.1f MB\n",
              (long long)P, double(rows_all) / double(P), per_pair ? " (mean, per-pair grids)" : "",
              (long long)n_out, stored_err, bytes / 1048576.0);
  }

  template <class O>
  inline void spline_eval(int tab, double r, int64_t col0, int64_t ncol, O* out, O* dout) const {
    if (r >= cut_rmax) {
      std::fill(out, out + ncol, O(0));
      if (dout) std::fill(dout, dout + ncol, O(0));
      return;
    }
    int sgi;
    double inv_h, s;
    int64_t base, nseg_i;
    if (per_pair) {
      sgi = int(r * inv_pseg_len);
      if (sgi >= nsp) sgi = nsp - 1;
      const size_t k = size_t(tab) * nsp + sgi;
      inv_h = pseg_inv_h[k];
      base = pseg_start[k + tab];
      nseg_i = pseg_n[k];
      s = (r - sgi * pseg_len) * inv_h;
    } else {
      sgi = int(r * inv_seg_len);
      if (sgi >= kSeg) sgi = kSeg - 1;
      inv_h = seg_inv_h[sgi];
      base = int64_t(tab) * n_int + seg_start[sgi];
      nseg_i = seg_n[sgi];
      s = (r - sgi * seg_len) * inv_h;
    }
    int64_t i = int64_t(s);
    if (i >= nseg_i) i = nseg_i - 1;
    const O t = O(s - double(i));
    const O ih = O(inv_h);
    const real* T = table.data() + size_t(base + i) * 4 * n_out + col0;
    const real* A = T;
    const real* B = T + n_out;
    const real* C = T + 2 * n_out;
    const real* D = T + 3 * n_out;
    for (int64_t c = 0; c < ncol; ++c) out[c] = A[c] + t * (B[c] + t * (C[c] + t * D[c]));
    if (dout)
      for (int64_t c = 0; c < ncol; ++c) dout[c] = (B[c] + t * (2 * C[c] + 3 * t * D[c])) * ih;
  }

  void eval(const Graph& g, int64_t e, int64_t col0, int64_t ncol, real* out,
            real* dout) const override {
    const int s = g.species[g.sender[e]], t = g.species[g.receiver[e]];
    if (use_spline) {
      spline_eval(pair_table[s * n_el + t], g.r[e], col0, ncol, out, dout);
      return;
    }
    eval_exact(g, e, s, t, col0, ncol, out, dout);
  }
  // exact mode, out of line so that eval's spline path stays as small as before
  __attribute__((noinline)) void eval_exact(const Graph& g, int64_t e, int s, int t, int64_t col0, int64_t ncol,
                                            real* out, real* dout) const {
    if (rex_rows == g.E && (rex_d || !dout)) {  // materialised by forward()
      std::memcpy(out, Wm.data() + size_t(e * n_out + col0), size_t(ncol) * sizeof(real));
      if (dout) std::memcpy(dout, dWm.data() + size_t(e * n_out + col0), size_t(ncol) * sizeof(real));
      return;
    }
    if (g.r[e] >= cut_rmax) {  // inactive edge (Verlet skin)
      std::fill(out, out + ncol, double(0));
      if (dout) std::fill(dout, dout + ncol, double(0));
      return;
    }
    // per-edge evaluation (TM_REX=0, or the materialised weights over TM_REX_MB): every column
    thread_local std::vector<double> y, d;
    y.resize(size_t(n_out));
    d.resize(size_t(n_out));
    exact(g.r[e], s, t, y.data(), dout ? d.data() : nullptr);
    std::copy(y.begin() + col0, y.begin() + col0 + ncol, out);
    if (dout) std::copy(d.begin() + col0, d.begin() + col0 + ncol, dout);
  }

  // pair-dependent groups use ordered (sender, receiver) inputs; the distance transforms are symmetric
  bool direction_symmetric() const override { return !pair_dependent; }
  double cutoff() const override { return cut_rmax; }

  // ------------------------------------------------------------ materialised exact weights (#23 follow-up)
  // Exact mode on the CPU: forward() evaluates the radial MLP of every edge with exact_rows (blocks of kRexRows
  // edges per task, GEMMs per layer) into Wm/dWm [E, n_out], which eval() then copies. Before, every consumer
  // evaluated the whole MLP of one edge per call (conv forward, receiver and sender passes and edge_sum: 4-6 times
  // per edge and call). Memory 2 E n_out values per radial op (OMAT-0 medium: 30 KB per edge fp64); above TM_REX_MB
  // (default: a quarter of the physical memory) or with TM_REX=0 the per-edge path remains.
  static constexpr int64_t kRexRows = 64;
  std::vector<real> Wm, dWm;
  int64_t rex_rows = -1;  // edges materialised in this call (-1: none)
  bool rex_d = false;     // dWm filled too
  static int64_t rex_budget() {
    static const int64_t b = [] {
      if (const char* v = std::getenv("TM_REX_MB")) return int64_t(std::atof(v) * 1048576.0);
      int64_t phys = 0;
#ifdef _SC_PHYS_PAGES
      phys = int64_t(sysconf(_SC_PHYS_PAGES)) * int64_t(sysconf(_SC_PAGE_SIZE));
#endif
      return phys > 0 ? phys / 4 : int64_t(4) << 30;
    }();
    return b;
  }
  size_t workspace_bytes() const override { return (Wm.capacity() + dWm.capacity()) * sizeof(real); }
  void release_workspace() override {
    std::vector<real>().swap(Wm);
    std::vector<real>().swap(dWm);
    rex_rows = -1;
  }

  void forward(Engine& eng, const Graph& g) override {
    rex_rows = -1;
    static const bool on = [] { const char* v = std::getenv("TM_REX"); return !(v && std::string(v) == "0"); }();
    const int64_t E = g.E;
    if (use_spline || !on || E == 0 || groups.empty()) return;
    const bool need_d = eng.val(eng.r_id).needs_grad;
    const int64_t bytes = (need_d ? 2 : 1) * E * n_out * int64_t(sizeof(real));
    if (bytes > rex_budget()) {
      release_workspace();
      return;
    }
    Wm.resize(size_t(E * n_out));
    if (need_d) dWm.resize(size_t(E * n_out));
    const int64_t nblk = (E + kRexRows - 1) / kRexRows;
    blas_serial();
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (int64_t b = 0; b < nblk; ++b) {
      const int64_t e0 = b * kRexRows, n = std::min(kRexRows, E - e0);
      thread_local RexBuf<real> buf;
      thread_local std::vector<int32_t> ss, tt;
      ss.resize(size_t(n));
      tt.resize(size_t(n));
      for (int64_t i = 0; i < n; ++i) {
        ss[size_t(i)] = g.species[size_t(g.sender[size_t(e0 + i)])];
        tt[size_t(i)] = g.species[size_t(g.receiver[size_t(e0 + i)])];
      }
      exact_rows<real>(n, g.r.data() + e0, ss.data(), tt.data(), 1, Wm.data() + e0 * n_out, n_out,
                       need_d ? dWm.data() + e0 * n_out : nullptr, n_out, buf);
    }
    rex_rows = E;
    rex_d = need_d;
  }

  void debug(const std::vector<double>& rs, int s, int t, bool spline, std::vector<double>& out,
             std::vector<double>& dout) const override {
    out.assign(rs.size() * n_out, 0);
    dout.assign(rs.size() * n_out, 0);
    for (size_t i = 0; i < rs.size(); ++i) {
      if (spline && use_spline)
        spline_eval(pair_table[s * n_el + t], rs[i], 0, n_out, &out[i * n_out], &dout[i * n_out]);
      else
        exact(rs[i], s, t, &out[i * n_out], &dout[i * n_out]);
    }
  }
};


TM_PREC_END

}  // namespace turbomace
