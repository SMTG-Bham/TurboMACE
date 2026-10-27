// Radial functions: exact MLP evaluation (forward-mode d/dr) and C1 cubic
// Hermite spline tables built from it at load time for the present elements.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "ops_common.hpp"

namespace turbomace {

RadialFn* get_radial(Engine& eng, int value_id) {
  auto* p = static_cast<RadialFn*>(eng.val(value_id).provider);
  if (!p) throw std::runtime_error("value is not a radial function");
  return p;
}

namespace {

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

  // spline tables
  bool use_spline = false;
  int64_t n_int = 0;
  real h = 0, inv_h = 0;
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
  void build_tables(int64_t nint, const std::vector<std::pair<int, int>>& pairs,
                    std::vector<real>& tab) const {
    const real hh = cut_rmax / real(nint);
    tab.assign(size_t(pairs.size() * nint * 4 * n_out), real(0));
    const int64_t nk = nint + 1;
    const int64_t P = int64_t(pairs.size());
    TM_PARALLEL_FOR
    for (int64_t q = 0; q < P * nk; ++q) {
      const int64_t pi = q / nk, k = q % nk;
      std::vector<real> y(n_out), d(n_out);
      // knot values; the first knot is evaluated just above 0 (unphysical region)
      const real rk = std::max<real>(k * hh, 1e-4);
      if (k == nint) {
        std::fill(y.begin(), y.end(), real(0));
        std::fill(d.begin(), d.end(), real(0));
      } else {
        exact(rk, pairs[pi].first, pairs[pi].second, y.data(), d.data());
      }
      // store knot data temporarily in coef slots a (value) and b (h*deriv)
      // of interval k (and of interval k-1 as its right end, slots c, d)
      real* T = tab.data() + size_t(pi) * nint * 4 * n_out;
      if (k < nint)
        for (int64_t c = 0; c < n_out; ++c) {
          T[(k * 4 + 0) * n_out + c] = y[c];
          T[(k * 4 + 1) * n_out + c] = hh * d[c];
        }
      if (k > 0)
        for (int64_t c = 0; c < n_out; ++c) {
          T[((k - 1) * 4 + 2) * n_out + c] = y[c];
          T[((k - 1) * 4 + 3) * n_out + c] = hh * d[c];
        }
    }
    // convert (y0, h d0, y1, h d1) -> polynomial coefficients in t
    TM_PARALLEL_FOR
    for (int64_t q = 0; q < P * nint; ++q) {
      real* T = tab.data() + size_t(q) * 4 * n_out;
      for (int64_t c = 0; c < n_out; ++c) {
        const real y0 = T[c], m0 = T[n_out + c], y1 = T[2 * n_out + c], m1 = T[3 * n_out + c];
        T[c] = y0;
        T[n_out + c] = m0;
        T[2 * n_out + c] = 3 * (y1 - y0) - 2 * m0 - m1;
        T[3 * n_out + c] = 2 * (y0 - y1) + m0 + m1;
      }
    }
  }

  void prepare(Engine& eng, const Graph&) override {
    n_el = eng.n_elements;
    use_spline = eng.opt.spline;
    if (!use_spline) return;
    // which (sender, receiver) species combinations need their own table
    std::vector<std::pair<int, int>> pairs;
    pair_table.assign(size_t(n_el) * n_el, -1);
    const auto& pres = eng.present;
    if (transform == 0) {
      pairs.push_back({0, 0});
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
    // adaptive knot count against the exact function at interval midpoints
    std::vector<real> colmax(n_out, real(0));
    {
      std::vector<real> y(n_out);
      for (auto& pr : pairs)
        for (int k = 1; k < 400; ++k) {
          exact(cut_rmax * k / 400.0, pr.first, pr.second, y.data(), nullptr);
          for (int64_t c = 0; c < n_out; ++c) colmax[c] = std::max(colmax[c], std::abs(y[c]));
        }
    }
    int64_t nint = 128;
    double err = 0;
    for (;;) {
      const int64_t bytes = int64_t(pairs.size()) * nint * 4 * n_out * int64_t(sizeof(real));
      if (bytes > eng.opt.spline_mem_budget) {
        use_spline = false;  // fall back to the exact MLP
        table.clear();
        return;
      }
      build_tables(nint, pairs, table);
      n_int = nint;
      h = cut_rmax / real(nint);
      inv_h = 1 / h;
      err = 0;
      std::vector<real> ys(n_out), ye(n_out);
      for (size_t pi = 0; pi < pairs.size(); ++pi)
        for (int64_t k = 0; k < nint; k += std::max<int64_t>(1, nint / 256)) {
          const real r = (k + 0.5) * h;
          if (r < 0.3) continue;  // below any physical bond length
          spline_eval(int(pi), r, 0, n_out, ys.data(), nullptr);
          exact(r, pairs[pi].first, pairs[pi].second, ye.data(), nullptr);
          for (int64_t c = 0; c < n_out; ++c)
            if (colmax[c] > 0) err = std::max(err, std::abs(ys[c] - ye[c]) / colmax[c]);
        }
      if (err <= eng.opt.spline_tol || nint >= 16384) break;
      nint *= 2;
    }
    eng.last_spline_error = std::max(eng.last_spline_error, err);
  }

  inline void spline_eval(int tab, real r, int64_t col0, int64_t ncol, real* out,
                          real* dout) const {
    if (r >= cut_rmax) {
      std::fill(out, out + ncol, real(0));
      if (dout) std::fill(dout, dout + ncol, real(0));
      return;
    }
    const real s = r * inv_h;
    int64_t i = int64_t(s);
    if (i >= n_int) i = n_int - 1;
    const real t = s - real(i);
    const real* T = table.data() + (size_t(tab) * n_int + i) * 4 * n_out + col0;
    const real* A = T;
    const real* B = T + n_out;
    const real* C = T + 2 * n_out;
    const real* D = T + 3 * n_out;
    for (int64_t c = 0; c < ncol; ++c) out[c] = A[c] + t * (B[c] + t * (C[c] + t * D[c]));
    if (dout)
      for (int64_t c = 0; c < ncol; ++c)
        dout[c] = (B[c] + t * (2 * C[c] + 3 * t * D[c])) * inv_h;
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
};

}  // namespace

std::unique_ptr<Op> make_radial_op(const std::string& kind, const Params& p) {
  if (kind == "radial") return std::make_unique<RadialOp>(p);
  return nullptr;
}

}  // namespace turbomace
