#pragma once
// Host-side radial functions: exact MLP (forward-mode d/dr) and the adaptive
// cubic-Hermite tables built from it. Shared by the CPU and GPU backends.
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
  // Non-initialising resize: the table build's parallel fill tasks write (and first-touch) every entry, instead of
  // one thread zeroing up to 1.8 GB first (TM_TABLE_PAR=0 zeroes, A/B). AlignedAlloc (turbomace/aligned_alloc.hpp):
  // 64-byte aligned memory (#297); TM_ALIGN=0: plain.
  std::vector<real, AlignedAlloc<real, true>> table;  // [n_tables][n_int][4][n_out]
  // Packed fp64 CPU table (#294, TM_SPLINE_PACK=0: the double table above, as main). The rows of `table` are
  // [A, B, C, D] in the interval's own variable t = (r - r_i) / h, so B, C and D already carry the factors h, h^2
  // and h^3. The fp64 CPU engine (prepare() only; the GPU backends call prepare_tables and keep `table`) builds
  // `table` with C and D rounded to float (prepare_tables' hi_float: the grid search and the stored-table error
  // both measure that rounding), copies each row to `packed` as [double A][double B][float C][float D] (24 bytes per
  // column instead of 32) and frees `table`. The copy is lossless, so unpack_table() gives the same `table` back for
  // the incremental rebuild of a larger element set. B stays double: its float rounding is a relative 6e-8 of dR/dr
  // at every knot, which used up most of the default spline_tol (MACE-OMAT-0 medium: 1.04e-7 > 1e-7); C and D are
  // O(h^2) and O(h^3), so their rounding is far below the tolerance. When the stored-table error with float C, D
  // still exceeds spline_tol, the table is rebuilt in double and pack_notice says so.
  std::vector<unsigned char, AlignedAlloc<unsigned char, true>> packed;
  int64_t packed_stride = 0;  // bytes per packed row (0: no packed copy, spline_eval reads `table`)
  int64_t packed_rows = 0;
  bool hi_float_used = false;   // the last prepare_tables rounded C and D to float
  std::string pack_notice;      // the packed table was refused: its rounding exceeds spline_tol
  // read at every table build (not once per process), so a test can build a CPU reference with the double table of
  // the GPU backends beside packed engines in the same process
  static bool spline_pack_enabled() {
    const char* v = std::getenv("TM_SPLINE_PACK");
    return !(v && v[0] == '0');
  }
  static int64_t packed_row_bytes(int64_t n_out) { return (24 * n_out + 63) / 64 * 64; }  // rows 64-byte aligned
  void build_packed() {
    std::decay_t<decltype(packed)>().swap(packed);
    packed_stride = packed_rows = 0;
    if (!use_spline || table.empty() || n_out <= 0) return;
    packed_rows = int64_t(table.size()) / (4 * n_out);
    packed_stride = packed_row_bytes(n_out);
    packed.resize(size_t(packed_rows * packed_stride));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t q = 0; q < packed_rows; ++q) {
      const real* src = table.data() + size_t(q) * 4 * size_t(n_out);
      unsigned char* p = packed.data() + size_t(q) * size_t(packed_stride);
      double* AB = reinterpret_cast<double*>(p);
      float* F = reinterpret_cast<float*>(p + 16 * n_out);
      for (int64_t c = 0; c < 2 * n_out; ++c) AB[c] = double(src[c]);
      for (int64_t c = 0; c < 2 * n_out; ++c) F[c] = float(src[2 * n_out + c]);  // exact: rounded to float already
      std::memset(p + 24 * n_out, 0, size_t(packed_stride - 24 * n_out));
    }
    std::decay_t<decltype(table)>().swap(table);
  }
  // the double table back from the packed copy (lossless), before a rebuild that may reuse its rows
  void unpack_table() {
    if (!packed_stride) return;
    table.resize(size_t(packed_rows * 4 * n_out));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t q = 0; q < packed_rows; ++q) {
      real* dst = table.data() + size_t(q) * 4 * size_t(n_out);
      const unsigned char* p = packed.data() + size_t(q) * size_t(packed_stride);
      const double* AB = reinterpret_cast<const double*>(p);
      const float* F = reinterpret_cast<const float*>(p + 16 * n_out);
      for (int64_t c = 0; c < 2 * n_out; ++c) dst[c] = real(AB[c]);
      for (int64_t c = 0; c < 2 * n_out; ++c) dst[2 * n_out + c] = real(F[c]);
    }
    std::decay_t<decltype(packed)>().swap(packed);
    packed_stride = packed_rows = 0;
  }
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
  // What the last per-pair table build left behind (CPU, #295): one entry per table with its grid, errors, column
  // maxima and rows. A later build for a larger element set reuses the entries of the pairs it already has when
  // every input of their grids is unchanged (the stored column scale, tolerance, rmin, precision), so only the new
  // pairs are searched and filled; the old rows are copied to their place in the new layout (TM_TABLE_INCR=0: always
  // rebuild everything).
  struct TableCacheEntry {
    int64_t a = 0, b = 0;  // pair key: (sender, receiver), or the bits of the radius sum (b = -1)
    std::vector<int32_t> nseg;
    std::vector<uint8_t> capped;
    std::vector<double> fail_min;  // per segment: smallest error among the levels that failed (at the stored scale)
    std::vector<double> cm;        // raw column maxima of |R| over the sampled radii
    std::vector<double> seg_sc;    // [segment][column]: largest stored-table difference measured, unscaled
    int64_t row0 = 0, rows = 0;    // first row and row count in `table`
  };
  struct TableCache {
    bool valid = false, store_float = false, hi_float = false, fine_steps = false, dedup = false;
    double tol = 0, rmin = 0;
    int NS = 0;
    int64_t n_out = 0;
    size_t table_elems = 0;
    std::vector<double> colmax;  // the column scales the grids were chosen with
    std::vector<TableCacheEntry> entries;
  } table_cache;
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
  void prepare(Engine& eng, const Graph&) override {
    // fp64: the packed table (#294); fp32 stores float coefficients and reads `table` as before
    const bool pack = std::is_same_v<real, double> && spline_pack_enabled();
    unpack_table();  // a rebuild for a larger element set reuses the rows of the double table
    pack_notice.clear();
    prepare_tables(eng.n_elements, eng.opt, eng.present, eng.last_spline_error, std::is_same_v<real, float>,
                   pair_grid_enabled(), true, pack);
    if (pack && hi_float_used) build_packed();
    if (!fallback_notice.empty()) eng.notify(fallback_notice);
    if (!pack_notice.empty()) eng.notify(pack_notice);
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
                      bool pair_grid = false, bool incremental = false, bool hi_float = false);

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
    if constexpr (std::is_same_v<real, double>) {
      if (packed_stride) {  // packed fp64 rows (#294): double A, B, float C, D (same values as the rounded table)
        const unsigned char* P = packed.data() + size_t(base + i) * size_t(packed_stride);
        const double* A = reinterpret_cast<const double*>(P) + col0;
        const double* B = A + n_out;
        const float* C = reinterpret_cast<const float*>(P + 16 * n_out) + col0;
        const float* D = C + n_out;
        for (int64_t c = 0; c < ncol; ++c) out[c] = A[c] + t * (B[c] + t * (O(C[c]) + t * O(D[c])));
        if (dout)
          for (int64_t c = 0; c < ncol; ++c) dout[c] = (B[c] + t * (2 * O(C[c]) + 3 * t * O(D[c]))) * ih;
        return;
      }
    }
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
