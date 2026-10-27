#pragma once
// Host-side radial functions: exact MLP (forward-mode d/dr) and the adaptive
// cubic-Hermite tables built from it. Shared by the CPU and CUDA backends.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ops_common.hpp"

namespace turbomace {


struct Layer {
  int64_t n_in, n_out;
  std::vector<real> W;  // [n_in, n_out]
  int act = -1;         // -1: none
  real cst = 1;
};
struct Group {
  std::vector<Layer> layers;
  int post = 0;  // 0 none, 1 tanh(x^2)
  int64_t col = 0, ncol = 0;
};

struct RadialOp : Op, RadialFn {
  // basis
  std::vector<real> bw;
  real prefactor;
  int cut_p;
  real cut_rmax;
  int transform;  // 0 none, 1 agnesi
  real tq = 0, tp = 0, ta = 0;
  std::vector<real> radii;
  bool apply_cutoff;
  std::vector<Group> groups;
  int64_t n_out;
  int64_t max_width = 0;

  // spline tables: [0, r_max) is split into kSeg equal segments, each with its
  // own power-of-two number of uniform intervals (adaptive knot density: the
  // trained radial MLPs are far rougher at short range than near r_max).
  static constexpr int kSeg = 32;
  bool use_spline = false;
  int64_t n_int = 0;                 // total intervals per table
  real seg_len = 0, inv_seg_len = 0;
  int64_t seg_start[kSeg + 1] = {};  // first interval of each segment
  int32_t seg_n[kSeg] = {};          // intervals in each segment
  real seg_inv_h[kSeg] = {};
  std::vector<real> table;           // [n_tables][n_int][4][n_out]
  std::vector<int32_t> pair_table;   // [n_el*n_el] -> table id (or -1)
  int n_el = 0;

  RadialOp(const Params& p) {
    bw = p.reals("basis_w");
    prefactor = p.f("prefactor");
    cut_p = int(p.i("cutoff_p"));
    cut_rmax = p.f("cutoff_rmax");
    transform = int(p.i("transform"));
    if (transform == 1) {
      tq = p.f("t_q");
      tp = p.f("t_p");
      ta = p.f("t_a");
      radii = p.reals("radii");
    }
    apply_cutoff = p.i("apply_cutoff") != 0;
    n_out = p.i("n_out");
    const auto& gi = p.ints("groups");  // per group: n_layers, post, col, ncol
    const auto& acts = p.ints("acts");  // per layer: fn (-1 none)
    const auto& csts = p.reals("csts");
    size_t li = 0;
    for (size_t g = 0; g < gi.size() / 4; ++g) {
      Group G;
      const int nl = int(gi[4 * g]);
      G.post = int(gi[4 * g + 1]);
      G.col = gi[4 * g + 2];
      G.ncol = gi[4 * g + 3];
      for (int j = 0; j < nl; ++j, ++li) {
        Layer L;
        const std::string key = "g" + std::to_string(g) + "_w" + std::to_string(j);
        L.W = p.reals(key);
        const auto& sh = p.shape.at(key);
        L.n_in = sh[0];
        L.n_out = sh[1];
        L.act = int(acts[li]);
        L.cst = csts[li];
        max_width = std::max({max_width, L.n_in, L.n_out});
        G.layers.push_back(std::move(L));
      }
      groups.push_back(std::move(G));
    }
  }
  std::string name() const override { return "radial"; }
  void declare(Engine& eng) override {
    auto& v = eng.val(out);
    v.kind = Kind::Edge;
    v.cols = 0;  // never materialised
    v.provider = static_cast<RadialFn*>(this);
  }

  // ------------------------------------------------------------ exact
  // value and d/dr of all n_out columns at distance r for species (s, t)
  void exact(real r, int s, int t, real* out, real* dout) const {
    std::vector<real> h0(max_width), d0(max_width), h1(max_width), d1(max_width);
    real cut, dcut;
    poly_cutoff(r, cut_rmax, cut_p, cut, dcut);
    real x = r, dx = 1;
    if (transform == 1) {
      const real r0 = 0.5 * (radii[s] + radii[t]);
      const real u = r / r0;
      const real A = ta * std::pow(u, tq), B = 1 + std::pow(u, tq - tp);
      const real dA = ta * tq * std::pow(u, tq - 1) / r0;
      const real dB = (tq - tp) * std::pow(u, tq - tp - 1) / r0;
      const real f = A / B, df = (dA * B - A * dB) / (B * B);
      x = 1 / (1 + f);
      dx = -df * x * x;
    }
    const int64_t nb = int64_t(bw.size());
    for (int64_t k = 0; k < nb; ++k) {
      const real wx = bw[k] * x;
      real b, db;  // prefactor * sin(w x)/x
      if (std::abs(wx) < 1e-6) {
        b = prefactor * bw[k] * (1 - wx * wx / 6);
        db = prefactor * bw[k] * (-bw[k] * wx / 3);
      } else {
        b = prefactor * std::sin(wx) / x;
        db = prefactor * (bw[k] * std::cos(wx) * x - std::sin(wx)) / (x * x);
      }
      db *= dx;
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
      std::vector<real> hz(max_width), dz(max_width);
      for (const Layer& L : G.layers) {
        for (int64_t o = 0; o < L.n_out; ++o) hz[o] = dz[o] = 0;
        for (int64_t i = 0; i < w; ++i) {
          const real a = h1[i], da = d1[i];
          const real* Wr = L.W.data() + i * L.n_out;
          for (int64_t o = 0; o < L.n_out; ++o) {
            hz[o] += a * Wr[o];
            dz[o] += da * Wr[o];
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
        real v = h1[o], dv = d1[o];
        if (G.post == 1) {
          const real tt = std::tanh(v * v);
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
  void interval_coefs(int s, int t, real r0, real hh, real* T, std::vector<real>& y0,
                      std::vector<real>& d0, std::vector<real>& y1, std::vector<real>& d1) const {
    auto knot = [&](real r, std::vector<real>& y, std::vector<real>& d) {
      if (r >= cut_rmax * (1 - 1e-14)) {
        std::fill(y.begin(), y.end(), real(0));
        std::fill(d.begin(), d.end(), real(0));
      } else {
        exact(std::max<real>(r, 1e-4), s, t, y.data(), d.data());
      }
    };
    knot(r0, y0, d0);
    knot(r0 + hh, y1, d1);
    for (int64_t c = 0; c < n_out; ++c) {
      const real a = y0[c], m0 = hh * d0[c], b = y1[c], m1 = hh * d1[c];
      T[c] = a;
      T[n_out + c] = m0;
      T[2 * n_out + c] = 3 * (b - a) - 2 * m0 - m1;
      T[3 * n_out + c] = 2 * (a - b) + m0 + m1;
    }
  }

  void prepare(Engine& eng, const Graph&) override {
    prepare_tables(eng.n_elements, eng.opt, eng.present, eng.last_spline_error);
  }

  // Build spline tables for the present elements (host). Returns via use_spline
  // whether tables are in use; err is max-accumulated.
  void prepare_tables(int n_elements, const Options& opt, const std::vector<int32_t>& present,
                      double& last_err) {
    struct {
      int n_elements;
      const Options& opt;
      const std::vector<int32_t>& present;
    } eng{n_elements, opt, present};
    n_el = eng.n_elements;
    use_spline = eng.opt.spline;
    if (!use_spline) return;
    std::vector<std::pair<int, int>> pairs;
    pair_table.assign(size_t(n_el) * n_el, -1);
    const auto& pres = eng.present;
    if (transform == 0) {
      pairs.push_back({pres.empty() ? 0 : pres[0], pres.empty() ? 0 : pres[0]});
      std::fill(pair_table.begin(), pair_table.end(), 0);
    } else {
      for (size_t i = 0; i < pres.size(); ++i)
        for (size_t j = i; j < pres.size(); ++j) {
          const int id = int(pairs.size());
          pairs.push_back({pres[i], pres[j]});
          pair_table[pres[i] * n_el + pres[j]] = id;
          pair_table[pres[j] * n_el + pres[i]] = id;  // symmetric transform
        }
    }
    const int64_t P = int64_t(pairs.size());
    seg_len = cut_rmax / kSeg;
    inv_seg_len = 1 / seg_len;
    // column scale: max |R| over the physical range, per column
    std::vector<real> colmax(n_out, real(0));
    {
      std::vector<real> y(n_out);
      for (auto& pr : pairs)
        for (int k = 0; k < 600; ++k) {
          const real r = eng.opt.spline_rmin + (cut_rmax - eng.opt.spline_rmin) * (k + 0.5) / 600;
          exact(r, pr.first, pr.second, y.data(), nullptr);
          for (int64_t c = 0; c < n_out; ++c) colmax[c] = std::max(colmax[c], std::abs(y[c]));
        }
      real gmax = 0;
      for (real v : colmax) gmax = std::max(gmax, v);
      for (real& v : colmax) v = std::max(v, 1e-6 * gmax);  // ignore all-but-zero columns
    }
    // choose intervals per segment: smallest power of two meeting the tolerance
    // at interval midpoints, for every pair (segments below spline_rmin: coarse)
    std::vector<int32_t> nseg(kSeg, 4);
    double err_all = 0;
    TM_PARALLEL_FOR_DYN
    for (int sgi = 0; sgi < kSeg; ++sgi) {
      const real a = sgi * seg_len;
      if (a + seg_len <= eng.opt.spline_rmin) continue;
      std::vector<real> y0(n_out), d0(n_out), y1(n_out), d1(n_out), T(4 * n_out), ye(n_out), de(n_out);
      int32_t n = 4;
      double err = 0;
      for (; n <= 4096; n *= 2) {
        const real hh = seg_len / n;
        err = 0;
        const int stride = std::max(1, n / 64);
        for (const auto& pr : pairs)
          for (int k = 0; k < n; k += stride) {
            const real r0 = a + k * hh, rm = r0 + 0.5 * hh;
            if (rm < eng.opt.spline_rmin) continue;
            interval_coefs(pr.first, pr.second, r0, hh, T.data(), y0, d0, y1, d1);
            exact(rm, pr.first, pr.second, ye.data(), de.data());
            // value error, and derivative error over a 0.1 A length scale (forces)
            for (int64_t c = 0; c < n_out; ++c) {
              const real A = T[c], B = T[n_out + c], C = T[2 * n_out + c], D = T[3 * n_out + c];
              const real v = A + 0.5 * (B + 0.5 * (C + 0.5 * D));
              const real dv = (B + 0.5 * (2 * C + 1.5 * D)) / hh;
              err = std::max(err, double(std::abs(v - ye[c]) / colmax[c]));
              err = std::max(err, double(0.1 * std::abs(dv - de[c]) / colmax[c]));
            }
          }
        if (err <= eng.opt.spline_tol) break;
      }
      nseg[sgi] = std::min<int32_t>(n, 4096);
#ifdef TURBOMACE_OPENMP
#pragma omp critical
#endif
      err_all = std::max(err_all, err);
    }
    n_int = 0;
    for (int sgi = 0; sgi < kSeg; ++sgi) {
      seg_start[sgi] = n_int;
      seg_n[sgi] = nseg[sgi];
      seg_inv_h[sgi] = real(nseg[sgi]) / seg_len;
      n_int += nseg[sgi];
    }
    seg_start[kSeg] = n_int;
    const int64_t bytes = P * n_int * 4 * n_out * int64_t(sizeof(real));
    if (bytes > eng.opt.spline_mem_budget) {
      use_spline = false;  // fall back to the exact MLP
      table.clear();
      return;
    }
    table.assign(size_t(P * n_int * 4 * n_out), real(0));
    TM_PARALLEL_FOR_DYN
    for (int64_t q = 0; q < P * n_int; ++q) {
      const int64_t pi = q / n_int, i = q % n_int;
      int sgi = 0;
      while (seg_start[sgi + 1] <= i) ++sgi;
      const real hh = seg_len / seg_n[sgi];
      const real r0 = sgi * seg_len + (i - seg_start[sgi]) * hh;
      thread_local std::vector<real> y0, d0, y1, d1;
      y0.resize(n_out); d0.resize(n_out); y1.resize(n_out); d1.resize(n_out);
      interval_coefs(pairs[pi].first, pairs[pi].second, r0, hh,
                     table.data() + size_t(q) * 4 * n_out, y0, d0, y1, d1);
    }
    last_err = std::max(last_err, err_all);
    if (getenv("TM_DEBUG"))
      fprintf(stderr, "radial: %lld pair tables x %lld intervals x %lld cols, err %.2e, %.1f MB\n",
              (long long)P, (long long)n_int, (long long)n_out, err_all, bytes / 1048576.0);
  }

  inline void spline_eval(int tab, real r, int64_t col0, int64_t ncol, real* out,
                          real* dout) const {
    if (r >= cut_rmax) {
      std::fill(out, out + ncol, real(0));
      if (dout) std::fill(dout, dout + ncol, real(0));
      return;
    }
    int sgi = int(r * inv_seg_len);
    if (sgi >= kSeg) sgi = kSeg - 1;
    const real s = (r - sgi * seg_len) * seg_inv_h[sgi];
    int64_t i = int64_t(s);
    if (i >= seg_n[sgi]) i = seg_n[sgi] - 1;
    const real t = s - real(i);
    const real ih = seg_inv_h[sgi];
    const real* T = table.data() + (size_t(tab) * n_int + seg_start[sgi] + i) * 4 * n_out + col0;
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
    // TODO(perf): exact mode evaluates every column; fine for validation
    std::vector<real> y(n_out), d(dout ? n_out : 0);
    exact(g.r[e], s, t, y.data(), dout ? d.data() : nullptr);
    std::copy(y.begin() + col0, y.begin() + col0 + ncol, out);
    if (dout) std::copy(d.begin() + col0, d.begin() + col0 + ncol, dout);
  }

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


}  // namespace turbomace
