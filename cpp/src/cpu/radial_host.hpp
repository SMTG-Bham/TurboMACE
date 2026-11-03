#pragma once
// Host-side radial functions: exact MLP (forward-mode d/dr) and the adaptive
// cubic-Hermite tables built from it. Shared by the CPU and CUDA backends.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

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
};
struct Group {
  std::vector<Layer> layers;
  int post = 0;  // 0 none, 1 tanh(x^2)
  int64_t col = 0, ncol = 0;
  bool pair_inputs = false;     // input = [basis, src[Z_s], tgt[Z_t]]
  std::vector<double> src, tgt;   // [n_el, width]
  int64_t pair_w = 0;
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
  bool pair_dependent = false;  // any group with element-pair inputs

  // spline tables: [0, r_max) is split into kSeg equal segments, each with its
  // own power-of-two number of uniform intervals (adaptive knot density: the
  // trained radial MLPs are far rougher at short range than near r_max).
  static constexpr int kSeg = 32;
  bool use_spline = false;
  int64_t n_int = 0;                 // total intervals per table
  double seg_len = 0, inv_seg_len = 0;
  int64_t seg_start[kSeg + 1] = {};  // first interval of each segment
  int32_t seg_n[kSeg] = {};          // intervals in each segment
  double seg_inv_h[kSeg] = {};
  // Match CPU feature precision. CUDA/Metal can request float-rounded coefficients
  // in the double host copy before converting them on upload.
  std::vector<real> table;           // [n_tables][n_int][4][n_out]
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
        G.layers.push_back(std::move(L));
      }
      groups.push_back(std::move(G));
    }
    max_width = std::max(max_width, n_basis);
    for (const auto& G : groups) max_width = std::max(max_width, n_basis + 2 * G.pair_w);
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
    const int64_t W = max_width;
    std::vector<double> h0(W), d0(W), h1(W), d1(W), hz(W), dz(W);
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
    {
      std::vector<double> y(n_out);
      for (auto& pr : pairs)
        for (int k = 0; k < 600; ++k) {
          const double r = eng.opt.spline_rmin + (cut_rmax - eng.opt.spline_rmin) * (k + 0.5) / 600;
          exact(r, pr.first, pr.second, y.data(), nullptr);
          for (int64_t c = 0; c < n_out; ++c) colmax[c] = std::max(colmax[c], std::abs(y[c]));
        }
      double gmax = 0;
      for (double v : colmax) gmax = std::max(gmax, v);
      for (double& v : colmax) v = std::max(v, 1e-6 * gmax);  // ignore all-but-zero columns
    }
    // choose intervals per segment: smallest power of two meeting the tolerance
    // at quarter/mid/three-quarter points, for every pair. Midpoints alone miss
    // the leading derivative error of a cubic Hermite interpolant.
    std::vector<int32_t> nseg(NG * NS, n_start);
    std::vector<int> capped(NG * NS, 0);
    double err_all = 0;
    TM_PARALLEL_FOR_DYN
    for (int64_t gs = 0; gs < NG * NS; ++gs) {
      const int64_t gi = gs / NS;
      const int sgi = int(gs % NS);
      const double a = sgi * SL;
      if (a + SL <= eng.opt.spline_rmin) continue;
      const auto* pb = per_pair ? &pairs[gi] : pairs.data();
      const auto* pe = per_pair ? pb + 1 : pairs.data() + pairs.size();
      std::vector<double> y0(n_out), d0(n_out), y1(n_out), d1(n_out), T(4 * n_out), ye(n_out), de(n_out);
      int32_t n = n_start;
      double err = 0;
      auto seg_err = [&](int n) {
        double err = 0;
        const double hh = SL / n;
        const int stride = std::max(1, n / 64);
        for (const auto* pp = pb; pp != pe; ++pp)
          for (int k = 0; k < n; k = k == n - 1 ? n : std::min(k + stride, n - 1)) {
            const auto& pr = *pp;
            const double r0 = a + k * hh;
            if (r0 + hh < eng.opt.spline_rmin) continue;
            interval_coefs(pr.first, pr.second, r0, hh, T.data(), y0, d0, y1, d1);
            for (double t : {0.25, 0.5, 0.75}) {
              const double r = r0 + t * hh;
              if (r < eng.opt.spline_rmin) continue;
              exact(r, pr.first, pr.second, ye.data(), de.data());
              // Value error and derivative error over a 0.1 A length scale.
              for (int64_t c = 0; c < n_out; ++c) {
                const double A = T[c], B = T[n_out + c], C = T[2 * n_out + c], D = T[3 * n_out + c];
                const double v = A + t * (B + t * (C + t * D));
                const double dv = (B + t * (2 * C + 3 * t * D)) / hh;
                err = std::max(err, scaled_error(v - ye[c], colmax[c]));
                err = std::max(err, scaled_error(0.1 * (dv - de[c]), colmax[c]));
              }
            }
          }
        return err;
      };
      for (; n <= 4096; n *= 2) {
        err = seg_err(n);
        if (err <= eng.opt.spline_tol || !std::isfinite(err)) break;
      }
      // per-pair grids (TM_GRID_STEPS=0 disables): try 5/8, 3/4 and 7/8 of the power of two that met the
      // tolerance (the cubic Hermite error falls as h^4, so the first power of two often overshoots)
      if (fine_steps && std::isfinite(err) && n >= 8 && n <= 4096 && err <= eng.opt.spline_tol)
        for (int m : {5 * n / 8, 3 * n / 4, 7 * n / 8}) {
          const double e = seg_err(m);
          if (std::isfinite(e) && e <= eng.opt.spline_tol) {
            n = m;
            err = e;
            break;
          }
        }
      nseg[gs] = std::min<int32_t>(n, 4096);
      capped[gs] = err > eng.opt.spline_tol;
#ifdef TURBOMACE_OPENMP
#pragma omp critical
#endif
      err_all = std::max(err_all, err);
    }
    if (!std::isfinite(err_all))
      throw std::runtime_error("radial spline preparation encountered nonfinite values or derivatives");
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
               "falling back to the exact radial MLP, which is much slower (about 20x on "
               "MACE-OMAT-0 medium). Use fewer distinct elements, raise spline_tol, or raise the budget "
               "with model.engine.set_options(True, spline_tol, budget_in_bytes).",
               (long long)P, bytes / 1048576.0, eng.opt.spline_mem_budget / 1048576.0);
      fallback_notice = buf;
      return;
    }
    table.assign(size_t(rows_all * 4 * n_out), real(0));
    double stored_err = 0;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(max : stored_err)
#endif
    for (int64_t q = 0; q < rows_all; ++q) {
      int64_t pi, i;  // table, row within the table's segment layout
      const int64_t* sst = seg_start;
      const int32_t* sn = seg_n;
      if (per_pair) {
        pi = int64_t(std::upper_bound(pseg_start.begin(), pseg_start.end(), q) - pseg_start.begin() - 1) / (NS + 1);
        sst = &pseg_start[pi * (NS + 1)];
        sn = &pseg_n[pi * NS];
        i = q;
      } else {
        pi = q / n_int;
        i = q % n_int;
      }
      int sgi = 0;
      while (sst[sgi + 1] <= i) ++sgi;
      const double hh = SL / sn[sgi];
      const double r0 = sgi * SL + (i - sst[sgi]) * hh;
      thread_local std::vector<double> y0, d0, y1, d1, Tq, ye, de;
      y0.resize(n_out); d0.resize(n_out); y1.resize(n_out); d1.resize(n_out);
      ye.resize(n_out); de.resize(n_out);
      Tq.resize(4 * n_out);
      interval_coefs(pairs[pi].first, pairs[pi].second, r0, hh, Tq.data(), y0, d0, y1, d1);
      real* dst = table.data() + size_t(q) * 4 * n_out;
      for (int64_t c = 0; c < 4 * n_out; ++c)
        dst[c] = store_float ? real(float(Tq[c])) : real(Tq[c]);
      // Measure the stored polynomial in double arithmetic, independently of
      // backend evaluation roundoff. Check both sides of every physical knot,
      // plus quarter/midpoints in up to 65 intervals per segment. This is a
      // sampled radial error, not a global bound or an energy/force tolerance.
      auto measure = [&](double t, const std::vector<double>& y, const std::vector<double>& d) {
        const double r = r0 + t * hh;
        if (r < eng.opt.spline_rmin || r >= cut_rmax) return;
        for (int64_t c = 0; c < n_out; ++c) {
          const double A = dst[c], B = dst[n_out + c], C = dst[2 * n_out + c], D = dst[3 * n_out + c];
          const double v = A + t * (B + t * (C + t * D));
          const double dv = (B + t * (2 * C + 3 * t * D)) / hh;
          stored_err = std::max(stored_err, scaled_error(v - y[c], colmax[c]));
          stored_err = std::max(stored_err, scaled_error(0.1 * (dv - d[c]), colmax[c]));
        }
      };
      measure(0, y0, d0);
      measure(1, y1, d1);
      const int64_t local = i - sst[sgi];
      if (local % std::max(1, sn[sgi] / 64) == 0 || local == sn[sgi] - 1)
        for (double t : {0.25, 0.5, 0.75}) {
          const double r = r0 + t * hh;
          if (r < eng.opt.spline_rmin || r >= cut_rmax) continue;
          exact(r, pairs[pi].first, pairs[pi].second, ye.data(), de.data());
          measure(t, ye, de);
        }
    }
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
    if (g.r[e] >= cut_rmax) {  // inactive edge (Verlet skin)
      std::fill(out, out + ncol, double(0));
      if (dout) std::fill(dout, dout + ncol, double(0));
      return;
    }
    // TODO(perf): exact mode evaluates every column; fine for validation
    std::vector<double> y(n_out), d(dout ? n_out : 0);
    exact(g.r[e], s, t, y.data(), dout ? d.data() : nullptr);
    std::copy(y.begin() + col0, y.begin() + col0 + ncol, out);
    if (dout) std::copy(d.begin() + col0, d.begin() + col0 + ncol, dout);
  }

  // pair-dependent groups use ordered (sender, receiver) inputs; the distance transforms are symmetric
  bool direction_symmetric() const override { return !pair_dependent; }

  void forward(Engine&, const Graph&) override {}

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
