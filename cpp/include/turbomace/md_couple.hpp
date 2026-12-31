#pragma once

#include <cmath>
#include <cstdint>

#include "turbomace/md_cell.hpp"
#include "turbomace/md_chain.hpp"

// Thermostats and barostats that act on whole systems (python/turbomace/md/_couple.py): a sum over a system's atoms
// gives factors or matrices, which move the atoms, the cell and the bath's own variables. The CPU loop and the CUDA
// kernel share what happens to a system and to an atom, so a system's result never depends on its batch. The equations
// and their sources are with the Python classes.
namespace turbomace::md_couple {

enum Kind : int64_t {
  kBussi = 0,       // stochastic velocity rescaling
  kChain = 1,       // a half step of the particles' Nose-Hoover chain
  kRescale = 2,     // stochastic cell rescaling
  kMtkBefore = 3,   // Martyna-Tobias-Klein: the barostat's part before the first half kick
  kMtkMove = 4,     // between the half drifts: positions and cell
  kMtkAfter = 5,    // after the second half kick, the mirror image of kMtkBefore
  kPistonMove = 6,  // Langevin piston: its first half kick, positions and cell
  kPistonKick = 7,  // its second half kick
  kMelchionnaKick = 8,  // the Melchionna barostat before the first half kick or after the second
  kMelchionnaMove = 9,  // between the half drifts: positions and cell
  kHoover = 10,         // a half step of a single Nose-Hoover friction, the Melchionna thermostat's
};

struct Args {
  // dims: how the cell moves. 1: by its volume, 3: by its three lengths, 9: every length and angle.
  int64_t kind = 0, dims = 1, n_systems = 0;
  double dt = 0, pressure = 0;                       // in ASE time, eV and Angstrom, as everything below
  double c = 0;                                      // kBussi: exp(-dt / tau). kPistonMove: friction dt
  double compressibility = 0, tau = 0;               // kRescale
  int64_t chain_length = 0, chain_steps = 0, n_sub = 0;
  double sub[md_chain::kMaxWeights] = {};            // the lengths of a chain step's sub-steps
  double chain_dof = 0;                              // barostats: degrees of freedom on the barostat's chain
  uintptr_t offsets = 0;                             // int64[S + 1], the first atom of each system
  uintptr_t mass = 0, pos = 0, vel = 0, forces = 0;  // per atom; those that a kind moves are moved in place
  // kBussi: standard normals, double[N, 3], whose last dof - 1 components of a system give the chi-square variate, or
  // chi, double[N], the part of each atom in it.
  uintptr_t normals = 0, chi = 0;
  uintptr_t kt = 0, dof = 0, virial = 0;     // per system
  uintptr_t cell = 0, volume = 0;            // moved in place
  uintptr_t cell_ref = 0;                    // dims 9: the orientation to keep. Melchionna: the axes of its frame, as columns
  uintptr_t noise = 0;                       // the bath's normals: double[S] (kBussi) or [S, dims]
  uintptr_t kinetic = 0, factor = 0;         // kBussi, double[S] each: the energy before, and the factor
  // the barostat's. MTK: momentum [S, dims] and mass [S]. Pistons: velocity and mass, both [S, dims]. Melchionna: the
  // strain rate [S, 9] and mass [S]
  uintptr_t momentum = 0, bath_mass = 0;
  uintptr_t mask = 0;                        // MTK with dims 3, Melchionna: double[dims], the momenta that move (1 or 0)
  uintptr_t xi = 0, p_xi = 0, q = 0;         // chains: double[S, chain_length]. kHoover: [S], p_xi the friction
  uintptr_t heat = 0;                        // kPistonMove: double[S], or 0
};

// What happens to the atoms of a system: factors, or with matrices (kMatrices) 3x3 matrices acting on row vectors
struct Move {
  double pos[9], vel[9], turn[9];
};

template <int64_t K, int D>
struct Traits {
  static constexpr bool kMatrices = D > 1;
  static constexpr bool kMoves = K == kMtkMove || K == kPistonMove || K == kMelchionnaMove;  // between the half drifts
  static constexpr bool kFirst = kMoves || K == kMtkAfter;             // atoms move before the sums
  static constexpr bool kLast = !kFirst && K != kPistonKick;           // ... or after them
  static constexpr int kSums = K == kBussi ? 2 : kMoves || K == kPistonKick ? 0 : D == 1 ? 1 : 6;
  static constexpr bool kPos = K == kRescale || kMoves;
  static constexpr bool kVel = !kMoves || (K == kMtkMove && D == 9);
};

template <class T>
TM_CELL_INLINE T* ptr(uintptr_t p) {
  return reinterpret_cast<T*>(p);
}

// The terms of atom i of a system [r0, r1) in the system's sums: m v v^T (its upper triangle, or its trace)
template <int64_t K, int D>
TM_CELL_INLINE void add_atom(const Args& a, int64_t i, int64_t r0, int64_t r1, double dof, double* sum) {
  const double *v = ptr<const double>(a.vel) + 3 * i, m = ptr<const double>(a.mass)[i];
  if constexpr (D > 1) {
    int e = 0;
    for (int j = 0; j < 3; ++j)
      for (int k = j; k < 3; ++k) sum[e++] += m * v[j] * v[k];
  } else {
    sum[0] += m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  }
  if constexpr (K == kBussi) {
    if (a.chi) {
      sum[1] += ptr<const double>(a.chi)[i];
    } else {
      const double first = 3.0 * double(r1 - r0) - (dof > 1.0 ? dof - 1.0 : 0.0);
      for (int k = 0; k < 3; ++k) {
        const double z = ptr<const double>(a.normals)[3 * i + k];
        if (double(3 * (i - r0) + k) >= first) sum[1] += z * z;
      }
    }
  }
}

TM_CELL_INLINE double bussi_factor(double k, double dof, double kt, double c, double chi, double r1) {
  if (!(dof > 0.0 && k > 0.0)) return 1.0;
  const double target = 0.5 * dof * kt, ratio = target / (dof * k), low = (1 - c) * target;
  const double square = c + (1 - c) * (r1 * r1 + chi) * ratio + 2 * r1 * sqrt(c * (1 - c) * ratio);
  const double sign = r1 + sqrt(c * dof * k / (low < 1e-300 ? 1e-300 : low));
  const double alpha = sqrt(square < 0 ? 0.0 : square);
  return sign < 0 ? -alpha : alpha;
}

template <int D>
TM_CELL_INLINE void rescale(const Args& a, int64_t s, const double* sum, Move& move) {
  const double *w = ptr<const double>(a.virial) + 9 * s, kt = ptr<const double>(a.kt)[s];
  double *h = ptr<double>(a.cell) + 9 * s, *volume = ptr<double>(a.volume) + s;
  const double v = *volume, *r = ptr<const double>(a.noise) + D * s;
  if constexpr (D == 1) {
    const double p = (sum[0] - (w[0] + w[4] + w[8])) / (3 * v);
    const double step = -(a.compressibility / a.tau) * (a.pressure - p) * a.dt +
                        sqrt(2 * kt * a.compressibility * a.dt / (v * a.tau)) * r[0];
    const double mu = exp(step / 3);
    move.pos[0] = mu;
    move.vel[0] = 1.0 / mu;
    for (int e = 0; e < 9; ++e) h[e] *= mu;
    *volume = v * (mu * mu * mu);
  } else {
    const double drift = -(a.compressibility / (3 * a.tau)) * a.dt;
    const double noise = sqrt(2 * a.compressibility * kt * a.dt / (3 * v * a.tau));
    double g[9], mu[9], inv[9], bent[9];
    for (int i = 0, e = 0; i < 3; ++i)
      for (int j = i; j < 3; ++j, ++e) {
        const double p = (sum[e] - 0.5 * (w[3 * i + j] + w[3 * j + i])) / v;
        g[3 * i + j] = g[3 * j + i] =
            ((i == j ? a.pressure : 0.0) - p) * drift + noise * 0.5 * (r[3 * i + j] + r[3 * j + i]);
      }
    md_cell::mul(g, g, mu);
    for (int e = 0; e < 9; ++e) mu[e] = (e % 4 == 0) + g[e] + 0.5 * mu[e];
    md_cell::inverse(mu, inv);
    md_cell::mul(h, mu, bent);
    md_cell::unrotate(bent, ptr<const double>(a.cell_ref) + 9 * s, move.turn);  // a rigid rotation of everything
    md_cell::mul(bent, move.turn, h);
    *volume = fabs(md_cell::det(h));
    md_cell::mul(mu, move.turn, move.pos);
    md_cell::mul(inv, move.turn, move.vel);
  }
}

// ---- Martyna-Tobias-Klein. The barostat's momentum p is one number, a symmetric matrix (dims 9), or a number per
// cell vector (dims 3): those that the mask selects are orthogonal to the others.
// The unit vectors along the cell vectors
TM_CELL_INLINE void cell_axes(const double* h, double* e) {
  for (int c = 0; c < 9; c += 3) {
    const double l = sqrt(h[c] * h[c] + h[c + 1] * h[c + 1] + h[c + 2] * h[c + 2]);
    for (int k = 0; k < 3; ++k) e[c + k] = h[c + k] / l;
  }
}

// scale (I + sum_c (exp(x_c) - 1) e_c e_c^T), the exponential of a strain x_c along the unit vectors e_c. Axes with
// x_c = 0 keep their bits.
TM_CELL_INLINE void axes_expm(const double* e, const double* x, double scale, double* m) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double t = 0.0;
      for (int c = 0; c < 3; ++c) t += e[3 * c + i] * expm1(x[c]) * e[3 * c + j];
      m[3 * i + j] = scale * ((i == j) + t);
    }
}

template <int D>
TM_CELL_INLINE void mtk_chain(const Args& a, int64_t s) {
  double *p = ptr<double>(a.momentum) + D * s, ke2 = 0.0;
  const int m = int(a.chain_length);
  for (int e = 0; e < D; ++e) ke2 += p[e] * p[e];
  const double f = md_chain::half_step(m, ptr<double>(a.xi) + m * s, ptr<double>(a.p_xi) + m * s,
                                       ptr<const double>(a.q) + m * s, ke2 / ptr<const double>(a.bath_mass)[s],
                                       a.chain_dof, ptr<const double>(a.kt)[s], int(a.chain_steps), int(a.n_sub), a.sub);
  for (int e = 0; e < D; ++e) p[e] *= f;
}

template <int D>
TM_CELL_INLINE void mtk_kick(const Args& a, int64_t s, const double* sum) {
  const double *w = ptr<const double>(a.virial) + 9 * s, half = 0.5 * a.dt, dof = ptr<const double>(a.dof)[s];
  const double pv = ptr<const double>(a.volume)[s] * a.pressure;
  double* p = ptr<double>(a.momentum) + D * s;
  if constexpr (D == 1) {
    p[0] += ((1 + 3 / dof) * sum[0] - (w[0] + w[4] + w[8]) - 3 * pv) * half;
  } else if constexpr (D == 3) {
    const double even = (sum[0] + sum[3] + sum[5]) / dof - pv, *mask = ptr<const double>(a.mask);
    double axes[9], g[9];
    cell_axes(ptr<const double>(a.cell) + 9 * s, axes);
    for (int i = 0, e = 0; i < 3; ++i)
      for (int j = i; j < 3; ++j, ++e) g[3 * i + j] = g[3 * j + i] = sum[e] - 0.5 * (w[3 * i + j] + w[3 * j + i]);
    for (int c = 0; c < 3; ++c) {
      const double* u = axes + 3 * c;
      double along = 0.0;
      for (int i = 0; i < 3; ++i) along += u[i] * (g[3 * i] * u[0] + g[3 * i + 1] * u[1] + g[3 * i + 2] * u[2]);
      p[c] += (along + even) * mask[c] * half;
    }
  } else {
    const double even = (sum[0] + sum[3] + sum[5]) / dof - pv;
    for (int i = 0, e = 0; i < 3; ++i)
      for (int j = i; j < 3; ++j, ++e) {
        const double g = (sum[e] - 0.5 * (w[3 * i + j] + w[3 * j + i]) + (i == j ? even : 0.0)) * half;
        p[3 * i + j] += g;
        if (i != j) p[3 * j + i] += g;
      }
  }
}

template <int D>
TM_CELL_INLINE void mtk_friction(const Args& a, int64_t s, double* m) {
  const double *p = ptr<const double>(a.momentum) + D * s, h = 0.5 * a.dt / ptr<const double>(a.bath_mass)[s];
  const double dof = ptr<const double>(a.dof)[s];
  if constexpr (D == 1) {
    m[0] = exp(-(1 + 3 / dof) * p[0] * h);
  } else if constexpr (D == 3) {
    double axes[9], x[3];
    cell_axes(ptr<const double>(a.cell) + 9 * s, axes);
    for (int c = 0; c < 3; ++c) x[c] = -p[c] * h;
    axes_expm(axes, x, exp((x[0] + x[1] + x[2]) / dof), m);
  } else {
    const double even = (p[0] + p[4] + p[8]) / dof;
    double x[9];
    for (int e = 0; e < 9; ++e) x[e] = -(p[e] + (e % 4 == 0 ? even : 0.0)) * h;
    md_cell::sym_expm(x, m);
  }
}

template <int D>
TM_CELL_INLINE void mtk_move(const Args& a, int64_t s, Move& move) {
  double *p = ptr<double>(a.momentum) + D * s, *h = ptr<double>(a.cell) + 9 * s;
  double* volume = ptr<double>(a.volume) + s;
  const double t = a.dt / ptr<const double>(a.bath_mass)[s];
  if constexpr (D == 1) {
    move.pos[0] = exp(p[0] * t);
    for (int e = 0; e < 9; ++e) h[e] *= move.pos[0];
    *volume *= exp(3 * p[0] * t);
  } else if constexpr (D == 3) {
    double axes[9], x[3], old[9];
    cell_axes(h, axes);
    for (int c = 0; c < 3; ++c) x[c] = p[c] * t;
    axes_expm(axes, x, 1.0, move.pos);
    for (int e = 0; e < 9; ++e) old[e] = h[e];
    md_cell::mul(old, move.pos, h);
    *volume *= exp(x[0] + x[1] + x[2]);
  } else {
    double x[9], m[9], bent[9];
    for (int e = 0; e < 9; ++e) x[e] = p[e] * t;
    *volume *= exp(x[0] + x[4] + x[8]);
    md_cell::sym_expm(x, m);
    md_cell::mul(h, m, bent);
    // Products of exponentials that do not commute turn the box slowly: turn everything back.
    double* q = move.vel;
    md_cell::unrotate(bent, ptr<const double>(a.cell_ref) + 9 * s, q);
    md_cell::mul(bent, q, h);
    md_cell::mul(m, q, move.pos);
    double back[9];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) back[3 * i + j] = q[3 * j + i];
    md_cell::mul(back, p, x);
    md_cell::mul(x, q, p);
  }
}

// ---- Langevin piston. Its coordinate X is the volume, or the three lengths (dims 3).
template <int D>
TM_CELL_INLINE void piston_state(const Args& a, int64_t s, double* x, double* force) {
  const double *w = ptr<const double>(a.virial) + 9 * s, *h = ptr<const double>(a.cell) + 9 * s;
  const double v = ptr<const double>(a.volume)[s];
  const double nkt = ptr<const double>(a.dof)[s] / 3.0 * ptr<const double>(a.kt)[s];
  if constexpr (D == 1) {
    x[0] = v;
    force[0] = (nkt - (w[0] + w[4] + w[8]) / 3.0) / v - a.pressure;
  } else {
    double inv[9], hw[9];
    md_cell::inverse(h, inv);
    md_cell::mul(h, w, hw);
    for (int i = 0; i < 3; ++i) {
      const double g = hw[3 * i] * inv[i] + hw[3 * i + 1] * inv[3 + i] + hw[3 * i + 2] * inv[6 + i];
      x[i] = sqrt(h[3 * i] * h[3 * i] + h[3 * i + 1] * h[3 * i + 1] + h[3 * i + 2] * h[3 * i + 2]);
      force[i] = (nkt - g - a.pressure * v) / x[i];
    }
  }
}

template <int D>
TM_CELL_INLINE void piston_kick(const Args& a, int64_t s) {
  double *y = ptr<double>(a.momentum) + D * s, x[D], force[D];
  const double* q = ptr<const double>(a.bath_mass) + D * s;
  piston_state<D>(a, s, x, force);
  for (int k = 0; k < D; ++k) y[k] += 0.5 * a.dt * force[k] / q[k];
}

template <int D>
TM_CELL_INLINE void piston_move(const Args& a, int64_t s, Move& move) {
  double *y = ptr<double>(a.momentum) + D * s, *h = ptr<double>(a.cell) + 9 * s, *volume = ptr<double>(a.volume) + s;
  const double *q = ptr<const double>(a.bath_mass) + D * s, *r = ptr<const double>(a.noise) + D * s;
  const double kt = ptr<const double>(a.kt)[s], b = 1.0 / (1.0 + 0.5 * a.c);
  double x[D], force[D], grow[D], heat = 0.0;
  piston_state<D>(a, s, x, force);
  for (int k = 0; k < D; ++k) {
    const double half = y[k] + 0.5 * a.dt * force[k] / q[k];
    const double u = b * (half + 0.5 * sqrt(2 * a.c * kt / q[k]) * r[k]);
    y[k] = 2 * u - half;
    heat += q[k] * (half - y[k]) * (half + y[k]);
    grow[k] = (x[k] + a.dt * u) / x[k];
  }
  if (a.heat) ptr<double>(a.heat)[s] += 0.5 * heat;
  auto extra = [&](double g) { return a.dt * (2 * g / (1 + g) - 1); };
  if constexpr (D == 1) {
    const double g = pow(grow[0], 1.0 / 3.0);
    move.pos[0] = g;
    move.vel[0] = extra(g);
    for (int e = 0; e < 9; ++e) h[e] *= g;
    *volume *= g * g * g;
  } else {
    double inv[9], x_part[9], v_part[9];
    md_cell::inverse(h, inv);
    for (int e = 0; e < 9; ++e) x_part[e] = grow[e / 3] * h[e], v_part[e] = extra(grow[e / 3]) * h[e];
    md_cell::mul(inv, x_part, move.pos);
    md_cell::mul(inv, v_part, move.vel);
    for (int e = 0; e < 9; ++e) h[e] = x_part[e];
    *volume *= grow[0] * grow[1] * grow[2];
  }
}

// ---- Melchionna. The strain rate eta is an upper triangular matrix in the frame R, whose axes are its columns.
// out = R m R^T
TM_CELL_INLINE void to_lab(const double* r, const double* m, double* out) {
  double t[9], back[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) back[3 * i + j] = r[3 * j + i];
  md_cell::mul(r, m, t);
  md_cell::mul(t, back, out);
}

// out = f^T m f
TM_CELL_INLINE void congruence(const double* f, const double* m, double* out) {
  double t[9], back[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) back[3 * i + j] = f[3 * j + i];
  md_cell::mul(back, m, t);
  md_cell::mul(t, f, out);
}

// Half of the barostat's half step on eta, the scaling of the velocities, and the other half with the kinetic energy
// tensor that the scaling leaves, so that the atoms are summed over once.
TM_CELL_INLINE void melchionna_kick(const Args& a, int64_t s, const double* sum, Move& move) {
  const double *w = ptr<const double>(a.virial) + 9 * s, *r = ptr<const double>(a.cell_ref) + 9 * s;
  const double *mask = ptr<const double>(a.mask), pv = ptr<const double>(a.volume)[s] * a.pressure;
  const double quarter = 0.25 * a.dt / ptr<const double>(a.bath_mass)[s];
  double* eta = ptr<double>(a.momentum) + 9 * s;
  double lab[9], kinetic[9], virial[9], x[9], scale[9], left[9];
  for (int i = 0, e = 0; i < 3; ++i)
    for (int j = i; j < 3; ++j, ++e) lab[3 * i + j] = lab[3 * j + i] = sum[e];
  congruence(r, lab, kinetic);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) lab[3 * i + j] = 0.5 * (w[3 * i + j] + w[3 * j + i]);
  congruence(r, lab, virial);
  auto kick = [&](const double* k) {
    for (int e = 0; e < 9; ++e) eta[e] += quarter * (k[e] - virial[e] - (e % 4 == 0 ? pv : 0.0)) * mask[e];
  };
  kick(kinetic);
  for (int e = 0; e < 9; ++e) x[e] = -0.5 * a.dt * eta[e];
  md_cell::expm(x, scale);
  to_lab(r, scale, move.vel);
  congruence(scale, kinetic, left);
  kick(left);
}

TM_CELL_INLINE void melchionna_move(const Args& a, int64_t s, Move& move) {
  const double* eta = ptr<const double>(a.momentum) + 9 * s;
  double *h = ptr<double>(a.cell) + 9 * s, x[9], m[9];
  for (int e = 0; e < 9; ++e) x[e] = a.dt * eta[e];
  ptr<double>(a.volume)[s] *= exp(x[0] + x[4] + x[8]);
  md_cell::expm(x, m);
  to_lab(ptr<const double>(a.cell_ref) + 9 * s, m, move.pos);
  for (int e = 0; e < 9; ++e) x[e] = h[e];
  md_cell::mul(x, move.pos, h);
}

// The same split for the thermostat: its friction, the scaling of the velocities, and the friction again. Returns the
// factor of the velocities. ke2: twice the kinetic energy
TM_CELL_INLINE double hoover(const Args& a, int64_t s, double ke2) {
  const double q = ptr<const double>(a.q)[s], target = ptr<const double>(a.dof)[s] * ptr<const double>(a.kt)[s];
  double* zeta = ptr<double>(a.p_xi) + s;
  auto kick = [&](double k) { *zeta += q > 0 ? 0.25 * a.dt * ((k - target) / q) : 0.0; };
  kick(ke2);
  const double f = exp(-0.5 * a.dt * *zeta);
  ptr<double>(a.xi)[s] += 0.5 * a.dt * *zeta;
  kick(ke2 * f * f);
  return f;
}

// ---- a step of system s: before(), its atoms (move, then sum), after(), its atoms again (see Traits)
template <int64_t K, int D>
TM_CELL_INLINE void before(const Args& a, int64_t s, Move& move) {
  if constexpr (K == kMtkMove) mtk_move<D>(a, s, move);
  if constexpr (K == kMtkAfter) mtk_friction<D>(a, s, move.vel);
  if constexpr (K == kPistonMove) piston_move<D>(a, s, move);
  if constexpr (K == kPistonKick) piston_kick<D>(a, s);
  if constexpr (K == kMelchionnaMove) melchionna_move(a, s, move);
}

template <int64_t K, int D>
TM_CELL_INLINE void after(const Args& a, int64_t s, const double* sum, Move& move) {
  if constexpr (K == kBussi) {
    const double k = 0.5 * sum[0];
    move.vel[0] = bussi_factor(k, ptr<const double>(a.dof)[s], ptr<const double>(a.kt)[s], a.c, sum[1],
                               ptr<const double>(a.noise)[s]);
    ptr<double>(a.kinetic)[s] = k;
    ptr<double>(a.factor)[s] = move.vel[0];
  } else if constexpr (K == kChain) {
    const int m = int(a.chain_length);
    move.vel[0] = md_chain::half_step(m, ptr<double>(a.xi) + m * s, ptr<double>(a.p_xi) + m * s,
                                      ptr<const double>(a.q) + m * s, sum[0], ptr<const double>(a.dof)[s],
                                      ptr<const double>(a.kt)[s], int(a.chain_steps), int(a.n_sub), a.sub);
  } else if constexpr (K == kRescale) {
    rescale<D>(a, s, sum, move);
  } else if constexpr (K == kMtkBefore) {
    mtk_chain<D>(a, s);
    mtk_kick<D>(a, s, sum);
    mtk_friction<D>(a, s, move.vel);
  } else if constexpr (K == kMtkAfter) {
    mtk_kick<D>(a, s, sum);
    mtk_chain<D>(a, s);
  } else if constexpr (K == kMelchionnaKick) {
    melchionna_kick(a, s, sum, move);
  } else if constexpr (K == kHoover) {
    move.vel[0] = hoover(a, s, sum[0]);
  }
}

TM_CELL_INLINE void turn_row(const double* m, double* x) {
  const double u = x[0], v = x[1], w = x[2];
  for (int j = 0; j < 3; ++j) x[j] = u * m[j] + v * m[3 + j] + w * m[6 + j];
}

template <int64_t K, int D>
TM_CELL_INLINE void move_atom(const Args& a, int64_t i, const Move& move) {
  using T = Traits<K, D>;
  double *x = ptr<double>(a.pos) + 3 * i, *v = ptr<double>(a.vel) + 3 * i;
  if constexpr (K == kPistonMove) {
    double add[3] = {v[0], v[1], v[2]};
    if constexpr (T::kMatrices) {
      turn_row(move.pos, x);
      turn_row(move.vel, add);
      for (int k = 0; k < 3; ++k) x[k] += add[k];
    } else {
      for (int k = 0; k < 3; ++k) x[k] = x[k] * move.pos[0] + add[k] * move.vel[0];
    }
  } else if constexpr (T::kMatrices) {
    if constexpr (T::kPos) turn_row(move.pos, x);
    if constexpr (T::kVel) turn_row(move.vel, v);
    if constexpr (K == kRescale) turn_row(move.turn, ptr<double>(a.forces) + 3 * i);
  } else {
    for (int k = 0; k < 3; ++k) {
      if constexpr (T::kPos) x[k] *= move.pos[0];
      if constexpr (T::kVel) v[k] *= move.vel[0];
    }
  }
}

// run.go<K, D>() of the step that a describes
template <int64_t K, class Run>
inline void dispatch_mtk(const Args& a, const Run& run) {
  a.dims == 1 ? run.template go<K, 1>() : a.dims == 3 ? run.template go<K, 3>() : run.template go<K, 9>();
}

template <class Run>
inline void dispatch(const Args& a, const Run& run) {
  const bool one = a.dims == 1;
  switch (a.kind) {
    case kBussi: return run.template go<kBussi, 1>();
    case kChain: return run.template go<kChain, 1>();
    case kRescale: return one ? run.template go<kRescale, 1>() : run.template go<kRescale, 9>();
    case kMtkBefore: return dispatch_mtk<kMtkBefore>(a, run);
    case kMtkMove: return dispatch_mtk<kMtkMove>(a, run);
    case kMtkAfter: return dispatch_mtk<kMtkAfter>(a, run);
    case kPistonMove: return one ? run.template go<kPistonMove, 1>() : run.template go<kPistonMove, 3>();
    case kPistonKick: return one ? run.template go<kPistonKick, 1>() : run.template go<kPistonKick, 3>();
    case kMelchionnaKick: return run.template go<kMelchionnaKick, 9>();
    case kMelchionnaMove: return run.template go<kMelchionnaMove, 9>();
    case kHoover: return run.template go<kHoover, 1>();
  }
}

void check(const Args& a);
void apply(const Args& a);                         // one loop on the CPU
void cuda_apply(const Args& a, uintptr_t stream);  // one kernel, a block per system

// The reference positions of a neighbour list carried along with the cells, frac C, and the strain term of the skin
// bound, radius max_s ||C0^-1 (C - C0)|| (neighbors.skin_bound): one CUDA kernel.
void cuda_reference(int64_t n_atoms, int64_t n_systems, double radius, uintptr_t frac, uintptr_t system,
                    uintptr_t inverse, uintptr_t cell0, uintptr_t cell, uintptr_t anchor, uintptr_t strain,
                    uintptr_t stream);

}  // namespace turbomace::md_couple
