// CPU relaxation step arithmetic (turbomace/relax_host.hpp). Compiled with -ffp-contract=off (CMakeLists.txt).
#include "turbomace/relax_host.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace turbomace::relax_host {
namespace {

constexpr double TINY = 1e-300;
constexpr int EXPM_SQUARINGS = 8, EXPM_DEGREE = 12;  // turbomace.relax.cell

// torch.clamp_min and torch.clamp(max=): NaN stays NaN
double at_least(double x, double lo) { return x < lo ? lo : x; }
double at_most(double x, double hi) { return x > hi ? hi : x; }

double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// Per-system sums of a.b, in row order.
void sdot(const Rows& rows, const double* a, const double* b, double* out) {
  std::fill(out, out + rows.n_systems, 0.0);
  for (int64_t r = 0; r < rows.n; ++r) out[rows.system[r]] += dot3(a + 3 * r, b + 3 * r);
}

// The row norm as torch.linalg.vector_norm gives it, and the largest one per system (NaN stays: nothing exceeds it).
double norm3(double x, double y, double z) { return std::sqrt(std::fma(z, z, std::fma(y, y, x * x))); }
void raise(double& top, double v) {
  if (v > top || std::isnan(v)) top = v;
}

// The factor that shortens a step of this length to maxstep. PyTorch divides a number by a tensor by multiplying with
// the reciprocal.
double step_cap(double maxstep, double length) { return at_most(1.0 / at_least(length, TINY) * maxstep, 1.0); }

double scaled(const Rows& rows, int64_t r, double v) { return rows.step_scale ? v * rows.step_scale[r] : v; }

}  // namespace

bool laplacian(int64_t n, int64_t edges, const int64_t* snd, const int64_t* rcv, const double* off,
               const double* diag, const double* u, double* out) {
  for (int64_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) out[3 * i + k] = diag[i] * u[3 * i + k];
  // Match index_add_ on the CPU, including repeated receivers. No temporary array per edge and no contraction.
  for (int64_t e = 0; e < edges; ++e) {
    const int64_t s = snd[e], r = rcv[e];
    if (s < 0 || s >= n || r < 0 || r >= n) return false;
    for (int k = 0; k < 3; ++k) out[3 * r + k] += off[e] * u[3 * s + k];
  }
  return true;
}

void two_loop(const Rows& rows, const Ring& ring, const double* g, double h0, double* r) {
  const int64_t n = rows.n, S = rows.n_systems, m = ring.m;
  std::vector<double> dots(S), alpha(m * S), scale(S, h0);
  std::vector<int64_t> slot(S);
  std::copy(g, g + 3 * n, r);
  auto pick = [&](int64_t age) {  // the slot of every system's pair of this age (0: the newest)
    for (int64_t s = 0; s < S; ++s) slot[s] = ((ring.head[s] - 1 - age) % m + m) % m;
  };
  for (int64_t i = m; i-- > 0;) {  // oldest to newest: the newest valid pair wins
    pick(i);
    for (int64_t s = 0; s < S; ++s)
      if (ring.valid[slot[s] * S + s]) scale[s] = ring.gamma[slot[s] * S + s];
  }
  for (int64_t i = 0; i < m; ++i) {
    pick(i);
    std::fill(dots.begin(), dots.end(), 0.0);
    for (int64_t k = 0; k < n; ++k) {
      const int64_t s = rows.system[k];
      dots[s] += dot3(ring.s + 3 * (slot[s] * n + k), r + 3 * k);
    }
    double* a = alpha.data() + i * S;
    for (int64_t s = 0; s < S; ++s) {
      const int64_t p = slot[s] * S + s;
      a[s] = ring.valid[p] ? ring.rho[p] * dots[s] : 0.0;
    }
    for (int64_t k = 0; k < n; ++k) {
      const int64_t s = rows.system[k];
      const double* y = ring.y + 3 * (slot[s] * n + k);
      for (int d = 0; d < 3; ++d) r[3 * k + d] -= a[s] * y[d];
    }
  }
  for (int64_t k = 0; k < n; ++k)
    for (int d = 0; d < 3; ++d) r[3 * k + d] = scale[rows.system[k]] * r[3 * k + d];
  for (int64_t i = m; i-- > 0;) {
    pick(i);
    std::fill(dots.begin(), dots.end(), 0.0);
    for (int64_t k = 0; k < n; ++k) {
      const int64_t s = rows.system[k];
      dots[s] += dot3(ring.y + 3 * (slot[s] * n + k), r + 3 * k);
    }
    const double* a = alpha.data() + i * S;
    for (int64_t s = 0; s < S; ++s) {
      const int64_t p = slot[s] * S + s;
      dots[s] = a[s] - (ring.valid[p] ? ring.rho[p] * dots[s] : 0.0);
    }
    for (int64_t k = 0; k < n; ++k) {
      const int64_t s = rows.system[k];
      const double* sk = ring.s + 3 * (slot[s] * n + k);
      for (int d = 0; d < 3; ++d) r[3 * k + d] += dots[s] * sk[d];
    }
  }
}

void lbfgs(const Rows& rows, Ring& ring, const double* x, const double* f, const bool* live, double* prev_x,
           double* prev_g, bool* has_prev, double h0, double maxstep, double curvature_eps, double* dr) {
  const int64_t n = rows.n, S = rows.n_systems, m = ring.m;
  std::vector<double> sy(S, 0.0), yy(S, 0.0);
  // the pair of the last step goes into every system's oldest slot
  for (int64_t k = 0; k < n; ++k) {
    const int64_t s = rows.system[k], p = 3 * (ring.head[s] * n + k);
    double *sk = ring.s + p, *yk = ring.y + p;
    for (int d = 0; d < 3; ++d) {
      sk[d] = x[3 * k + d] - prev_x[3 * k + d];
      yk[d] = -f[3 * k + d] - prev_g[3 * k + d];
    }
    sy[s] += dot3(sk, yk);
    yy[s] += dot3(yk, yk);
  }
  for (int64_t s = 0; s < S; ++s) {
    const int64_t p = ring.head[s] * S + s;
    const bool ok = live[s] && has_prev[s] && sy[s] > curvature_eps;
    ring.rho[p] = ok ? 1.0 / sy[s] : 0.0;
    ring.gamma[p] = ok ? sy[s] / at_least(yy[s], TINY) : 0.0;
    ring.valid[p] = ok;
    ring.head[s] = (ring.head[s] + 1) % m;
  }
  for (int64_t k = 0; k < n; ++k) {  // where(live, x, prev_x) and so for g; the step needs g of every system
    const bool lv = live[rows.system[k]];
    for (int d = 0; d < 3; ++d) {
      dr[3 * k + d] = -f[3 * k + d];
      if (lv) {
        prev_x[3 * k + d] = x[3 * k + d];
        prev_g[3 * k + d] = -f[3 * k + d];
      }
    }
  }
  std::vector<double> r(3 * n), longest(S, 0.0);
  two_loop(rows, ring, dr, h0, r.data());
  for (int64_t k = 0; k < n; ++k) {
    const double* v = r.data() + 3 * k;
    raise(longest[rows.system[k]], norm3(scaled(rows, k, -v[0]), scaled(rows, k, -v[1]), scaled(rows, k, -v[2])));
  }
  for (int64_t s = 0; s < S; ++s) {
    longest[s] = step_cap(maxstep, longest[s]);
    has_prev[s] = has_prev[s] || live[s];
  }
  for (int64_t k = 0; k < n; ++k) {
    const int64_t s = rows.system[k];
    for (int d = 0; d < 3; ++d) dr[3 * k + d] = live[s] ? -r[3 * k + d] * longest[s] : 0.0;
  }
}

void fire(const Rows& rows, const double* f, const bool* live, double* v, double* dt, double* a, int64_t* n_up,
          bool* fresh, const FireParams& p, double* dr) {
  const int64_t n = rows.n, S = rows.n_systems;
  std::vector<double> buf(5 * S);
  double *fv = buf.data(), *ff = fv + S, *vv = ff + S, *mix = vv + S, *keep = mix + S;
  std::vector<unsigned char> turn(S);  // 1: the power is positive, 2: it is not (from rest), 0: neither
  sdot(rows, f, v, fv);
  sdot(rows, f, f, ff);
  sdot(rows, v, v, vv);
  for (int64_t s = 0; s < S; ++s) {
    const bool on = live[s] && !fresh[s], positive = fv[s] > 0;
    turn[s] = !on ? 0 : positive ? 1 : 2;
    mix[s] = a[s] * std::sqrt(vv[s]) / at_least(std::sqrt(ff[s]), TINY);  // with the old a; the kick has the new dt
    keep[s] = 1 - a[s];
    if (turn[s] == 1) {
      if (n_up[s] + 1 > p.n_min) {
        dt[s] = at_most(dt[s] * p.finc, p.dtmax);
        a[s] = a[s] * p.fa;
      }
      ++n_up[s];
    } else if (turn[s] == 2) {
      n_up[s] = 0;
      a[s] = p.astart;
      dt[s] = dt[s] * p.fdec;
    }
    fresh[s] = fresh[s] && !live[s];
  }
  std::vector<double> norm2(S, 0.0);
  for (int64_t k = 0; k < n; ++k) {
    const int64_t s = rows.system[k];
    double m[3];
    for (int d = 0; d < 3; ++d) {
      double& u = v[3 * k + d];
      const double fk = f[3 * k + d];
      if (turn[s] == 1) u = keep[s] * u + mix[s] * fk;
      if (turn[s] == 2) u = 0.0;
      if (live[s]) u = u + dt[s] * fk;
      dr[3 * k + d] = dt[s] * u;
      m[d] = scaled(rows, k, dr[3 * k + d]);
    }
    norm2[s] += dot3(m, m);
  }
  for (int64_t s = 0; s < S; ++s) norm2[s] = step_cap(p.maxstep, std::sqrt(norm2[s]));
  for (int64_t k = 0; k < n; ++k) {
    const int64_t s = rows.system[k];
    for (int d = 0; d < 3; ++d) dr[3 * k + d] = live[s] ? dr[3 * k + d] * norm2[s] : 0.0;
  }
}

namespace {

// c = a b, each element summed from zero in index order (as torch.bmm of matrices this small).
template <int N>
void matmul(const double* a, const double* b, double* c) {
  double t[N * N] = {};
  for (int i = 0; i < N; ++i)
    for (int k = 0; k < N; ++k)
      for (int j = 0; j < N; ++j) t[N * i + j] += a[N * i + k] * b[N * k + j];
  std::copy(t, t + N * N, c);
}

template <int N>
void expm_one(const double* m, double* out) {
  double a[N * N], term[N * N] = {};
  for (int i = 0; i < N * N; ++i) a[i] = m[i] / double(1 << EXPM_SQUARINGS);
  for (int i = 0; i < N; ++i) term[(N + 1) * i] = 1.0;
  double r[N * N];
  std::copy(term, term + N * N, r);
  for (int k = 1; k <= EXPM_DEGREE; ++k) {
    matmul<N>(term, a, term);
    for (int i = 0; i < N * N; ++i) {
      term[i] /= double(k);
      r[i] += term[i];
    }
  }
  for (int k = 0; k < EXPM_SQUARINGS; ++k) matmul<N>(r, r, r);
  std::copy(r, r + N * N, out);
}

double det33(const double* m) {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

}  // namespace

void expm(int64_t batch, int64_t n, const double* a, double* out) {
  const int64_t w = n * n;
  const auto one = n == 3 ? expm_one<3> : expm_one<6>;
  for (int64_t b = 0; b < batch; ++b) one(a + w * b, out + w * b);
}

void exp_cell_forces(int64_t n_systems, double pressure, const double* x_cell, const double* c,
                     const double* dE_dstrain, const double* cell, double* out, double* f_def, double* volume) {
  for (int64_t s = 0; s < n_systems; ++s) {
    double log_f[9], w[9], inv_t[9], d_f[9], block[36] = {}, big[36];
    volume[s] = std::fabs(det33(cell + 9 * s));
    for (int i = 0; i < 9; ++i) log_f[i] = x_cell[9 * s + i] / c[s];
    double* f = f_def + 9 * s;
    expm_one<3>(log_f, f);
    std::copy(dE_dstrain + 9 * s, dE_dstrain + 9 * s + 9, w);
    if (pressure != 0.0)
      for (int i = 0; i < 9; ++i) w[i] += pressure * volume[s] * (i % 4 == 0 ? 1.0 : 0.0);
    const double det = det33(f);  // F^-T: the cofactors over the determinant
    const double cof[9] = {f[4] * f[8] - f[5] * f[7], f[5] * f[6] - f[3] * f[8], f[3] * f[7] - f[4] * f[6],
                           f[2] * f[7] - f[1] * f[8], f[0] * f[8] - f[2] * f[6], f[1] * f[6] - f[0] * f[7],
                           f[1] * f[5] - f[2] * f[4], f[2] * f[3] - f[0] * f[5], f[0] * f[4] - f[1] * f[3]};
    for (int i = 0; i < 9; ++i) inv_t[i] = cof[i] / det;
    matmul<3>(w, inv_t, d_f);  // dH/dF
    double scale = 0.0;
    for (int i = 0; i < 3; ++i)
      raise(scale, std::fabs(d_f[3 * i]) + std::fabs(d_f[3 * i + 1]) + std::fabs(d_f[3 * i + 2]));
    scale = at_most(at_least(scale, 1.0), std::numeric_limits<double>::max());
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        block[6 * i + j] = block[6 * (i + 3) + j + 3] = log_f[3 * j + i];
        block[6 * i + j + 3] = d_f[3 * i + j] / scale;
      }
    expm_one<6>(block, big);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) out[9 * s + 3 * i + j] = -(big[6 * i + j + 3] * scale) / c[s];
  }
}

void deform_rows(const Rows& rows, const double* s, const double* f_def, bool transpose, double* pos) {
  for (int64_t k = 0; k < rows.n; ++k) {
    const double *f = f_def + 9 * rows.system[k], *v = s + 3 * k;
    for (int i = 0; i < 3; ++i)
      pos[3 * k + i] = transpose ? v[0] * f[i] + v[1] * f[3 + i] + v[2] * f[6 + i]
                                 : v[0] * f[3 * i] + v[1] * f[3 * i + 1] + v[2] * f[3 * i + 2];
  }
}

void bookkeep(const Rows& atoms, const double* energy, const double* forces, const double* cell_force,
              bool relax_positions, double fmax, const int64_t* steps, int64_t max_steps, Progress& p, bool* live) {
  const int64_t S = atoms.n_systems;
  std::vector<double> top(S, 0.0);
  for (int64_t k = 0; k < atoms.n; ++k) {
    const int64_t s = atoms.system[k];
    const double* f = forces + 3 * k;
    raise(top[s], norm3(f[0], f[1], f[2]));
    if (!p.done[s]) std::copy(f, f + 3, p.forces + 3 * k);
  }
  for (int64_t s = 0; s < S; ++s) {
    double fa = top[s];
    const double fc = cell_force ? cell_force[s] : 0.0;
    if (!relax_positions && std::isfinite(fa)) fa = 0.0;  // the atoms follow the cell: only its forces converge
    const bool conv = fa < fmax && fc < fmax;
    const bool bad = !std::isfinite(energy[s]) || !std::isfinite(fa) || !std::isfinite(fc);
    if (!p.done[s]) {
      p.energy[s] = energy[s];
      p.done[s] = conv || bad || steps[s] >= max_steps;
      p.converged[s] = p.converged[s] || (conv && !bad);
      p.failed[s] = p.failed[s] || bad;
    }
    live[s] = !p.done[s];
  }
}

void exp_cell_advance(int64_t n_systems, const double* x_cell, const double* dx, const double* c, const bool* live,
                      double max_log_strain, double low, double high, double* out, bool* runaway) {
  for (int64_t s = 0; s < n_systems; ++s) {
    const double *x = x_cell + 9 * s, *step = dx + 9 * s, lim = max_log_strain * c[s];
    double* y = out + 9 * s;
    for (int i = 0; i < 9; ++i) {
      const double v = at_most(x[i] + step[i], lim);
      y[i] = at_least(v, -lim);
    }
    const double ratio = std::exp(y[0] / c[s] + y[4] / c[s] + y[8] / c[s]);  // det expm(L) = exp(tr L)
    runaway[s] = live[s] && !(std::isfinite(ratio) && ratio >= low && ratio <= high);
    if (runaway[s]) std::copy(x, x + 9, y);
  }
}

bool all_finite(int64_t n, const double* a) {
  bool ok = true;
  for (int64_t i = 0; i < n; ++i) ok &= std::isfinite(a[i]);
  return ok;
}

}  // namespace turbomace::relax_host
