#pragma once
// SHAKE and RATTLE for one group of connected internal coordinates, for the CPU loop and the CUDA kernel (see
// internals.hpp).
//
// A correction moves the atoms along W grad s_l of the positions x, with one multiplier per constraint l (Ryckaert et al.
// 1977, Andersen 1983). Up to kDirect constraints are solved together: Newton steps for the coordinates, one linear solve
// for velocities and forces. Larger groups, singular systems and solves that miss the tolerance take sweeps over the
// constraints, colour by colour.
//
// The steps are written for a team of threads. Team::each runs f(k) for k < n, spread over the team, and waits for all.
// Team::worst gives every thread the largest value of the team.
#include <cmath>
#include <cstdint>

#include "turbomace/internals.hpp"
#include "turbomace/math/bond_group.hpp"

namespace turbomace::internals {

using bonds::worst;

constexpr int kDirect = 32;
constexpr int kNewtonSteps = 8;
constexpr int kCheckEvery = 4;             // sweeps between two checks
constexpr double kSmallestPivot = 1e-10;  // relative to the diagonal

struct Vec {
  double x, y, z;
};
TM_HD inline Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
TM_HD inline Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
TM_HD inline Vec operator*(double s, Vec a) { return {s * a.x, s * a.y, s * a.z}; }
TM_HD inline double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
TM_HD inline double norm(Vec a) { return std::sqrt(dot(a, a)); }
TM_HD inline Vec cross(Vec a, Vec b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
TM_HD inline Vec load(const double* p, int64_t i) { return {p[3 * i], p[3 * i + 1], p[3 * i + 2]}; }
TM_HD inline void store(double* p, int64_t i, Vec v) {
  p[3 * i] = v.x;
  p[3 * i + 1] = v.y;
  p[3 * i + 2] = v.z;
}
TM_HD inline double at_least(double a) { return a < 1e-300 ? 1e-300 : a; }

// The linear system of a group: row k is the constraint k, the last column the right-hand side.
struct Direct {
  double a[kDirect][kDirect + 1];
  double diagonal[kDirect];
  double lam[kDirect];
};

// One group and the field u that is corrected.
struct Group {
  const InternalArgs& args;
  BondField field;
  const double* x;
  double* u;
  double h;
  int64_t con, row;  // its first constraint and atom
  int m, rows;
  const double* cell;
  double *old_grad, *new_grad, *start;  // per key, per key, per row
  double limit;                         // of a rate per length of its gradient

  template <class T>
  TM_HD static const T* ptr(uintptr_t p) {
    return reinterpret_cast<const T*>(p);
  }

  TM_HD Group(const InternalArgs& a, BondField f, int64_t g, const double* x_, double* u_, double h_)
      : args(a), field(f), x(x_), u(u_), h(h_), limit(0.0) {
    const auto *cons = ptr<int64_t>(a.group_con) + g, *atoms = ptr<int64_t>(a.group_row) + g;
    con = cons[0];
    m = int(cons[1] - cons[0]);
    row = atoms[0];
    rows = int(atoms[1] - atoms[0]);
    cell = ptr<double>(a.cell) + 9 * ptr<int64_t>(a.system)[g];
    old_grad = reinterpret_cast<double*>(a.work);
    new_grad = lengths() ? old_grad + 3 * a.n_keys : old_grad;
    start = old_grad + 6 * a.n_keys;
  }

  // Whether the coordinates are put on their targets, not their rates on zero.
  TM_HD bool lengths() const { return field == BondField::positions || field == BondField::drift; }
  TM_HD int64_t atom_of(int64_t key) const { return ptr<int64_t>(args.key_atom)[key]; }
  TM_HD double weight(int64_t atom) const { return ptr<double>(args.weight)[atom]; }
  // What a multiplier times a gradient adds to u.
  TM_HD double mobility(int64_t atom) const {
    const double w = weight(atom);
    if (field == BondField::drift) return w / h;
    if (field == BondField::forces) return w > 0 ? 1.0 : 0.0;  // f = m u
    return w;
  }
  TM_HD Vec moved(int64_t atom) const {
    if (field == BondField::positions) return load(u, atom);
    return load(x, atom) + h * load(u, atom);
  }
  TM_HD Vec speed(int64_t atom) const {
    return (field == BondField::forces ? weight(atom) : 1.0) * load(u, atom);
  }

  // The value of constraint k, and its gradient in grad, at x or at the moved atoms.
  TM_HD double evaluate(int64_t k, bool at_moved, double* grad) const {
    const auto *keys = ptr<int64_t>(args.con_key) + k, *terms = ptr<int64_t>(args.con_term) + k;
    for (int64_t j = keys[0]; j < keys[1]; ++j) store(grad, j, {0.0, 0.0, 0.0});
    double value = 0.0;
    for (int64_t t = terms[0]; t < terms[1]; ++t) {
      const int64_t* key = ptr<int64_t>(args.term_key) + 4 * t;
      const double* image = ptr<double>(args.term_image) + 12 * t;
      const double coef = ptr<double>(args.term_coef)[t];
      const auto point = [&](int s) {
        const int64_t atom = atom_of(key[s]);
        const double* n = image + 3 * s;
        const Vec shift = {n[0] * cell[0] + n[1] * cell[3] + n[2] * cell[6], n[0] * cell[1] + n[1] * cell[4] + n[2] * cell[7],
                           n[0] * cell[2] + n[1] * cell[5] + n[2] * cell[8]};
        return (at_moved ? moved(atom) : load(x, atom)) + shift;
      };
      const auto add = [&](int s, Vec g) { store(grad, key[s], load(grad, key[s]) + coef * g); };
      const int64_t n_atoms = ptr<int64_t>(args.term_atoms)[t];
      const Vec p0 = point(0), p1 = point(1);
      if (n_atoms == 2) {
        const Vec r = p0 - p1;
        const double d = norm(r);
        const Vec g = (1.0 / at_least(d)) * r;
        add(0, g);
        add(1, -1.0 * g);
        value += coef * d;
      } else if (n_atoms == 3) {
        const Vec a = p0 - p1, b = point(2) - p1;
        const double na = norm(a), nb = norm(b);
        const Vec ah = (1.0 / na) * a, bh = (1.0 / nb) * b;
        const double c = dot(ah, bh), s = norm(cross(ah, bh));
        const Vec g0 = (-1.0 / (na * at_least(s))) * (bh - c * ah), g2 = (-1.0 / (nb * at_least(s))) * (ah - c * bh);
        add(0, g0);
        add(1, -1.0 * (g0 + g2));
        add(2, g2);
        value += coef * std::atan2(s, c);
      } else {  // the derivatives of Blondel and Karplus 1996
        const Vec p2 = point(2), b1 = p1 - p0, b2 = p2 - p1, b3 = point(3) - p2;
        const Vec a = cross(b1, b2), b = cross(b2, b3);
        const double d = norm(b2), inv = 1.0 / (d * d);
        const Vec g0 = (-d / at_least(dot(a, a))) * a, g3 = (d / at_least(dot(b, b))) * b;
        const double t1 = dot(b1, b2) * inv, t3 = dot(b3, b2) * inv;
        add(0, g0);
        add(1, t3 * g3 - (1.0 + t1) * g0);
        add(2, t1 * g0 - (1.0 + t3) * g3);
        add(3, g3);
        value += coef * std::atan2(d * dot(b1, b), dot(a, b));
      }
    }
    return value;
  }

  // What constraint k still needs, as the right-hand side of its multiplier. The error is relative to the tolerance's
  // unit. For lengths new_grad is set.
  TM_HD double missing(int64_t k, double& error) const {
    if (lengths()) {
      double r = ptr<double>(args.target)[k] - evaluate(k, true, new_grad);
      const double period = ptr<double>(args.period)[k];
      if (period > 0) r -= period * std::floor(r / period + 0.5);
      error = std::fabs(r) / ptr<double>(args.unit)[k];
      return r;
    }
    const auto* keys = ptr<int64_t>(args.con_key) + k;
    double rate = 0.0, square = 0.0, free = 0.0;
    for (int64_t j = keys[0]; j < keys[1]; ++j) {
      const int64_t atom = atom_of(j);
      const Vec g = load(old_grad, j);
      rate += dot(g, speed(atom));
      square += dot(g, g);
      free += weight(atom) * dot(g, g);
    }
    error = free > 1e-300 ? std::fabs(rate) / (std::sqrt(square) * limit) : 0.0;
    return -rate;
  }

  // Correct constraint k alone.
  TM_HD void sweep(int64_t k) const {
    double error;
    const double need = missing(k, error);
    const auto* keys = ptr<int64_t>(args.con_key) + k;
    double response = 0.0;
    for (int64_t j = keys[0]; j < keys[1]; ++j)
      response += weight(atom_of(j)) * dot(load(new_grad, j), load(old_grad, j));
    if (!(std::fabs(response) > 1e-300)) return;
    for (int64_t j = keys[0]; j < keys[1]; ++j) {
      const int64_t atom = atom_of(j);
      store(u, atom, load(u, atom) + mobility(atom) * (need / response) * load(old_grad, j));
    }
  }

  // The largest error of the group. With d the right-hand sides are kept there.
  template <class Team>
  TM_HD double check(const Team& team, Direct* d) const {
    double top = 0.0;
    team.each(m, [&](int k) {
      double error;
      const double need = missing(con + k, error);
      if (d) d->a[k][m] = need;
      top = worst(error, top);
    });
    return team.worst(top);
  }

  // Solve sum_l (grad s_k . W grad s_l) lam_l = need_k and apply the multipliers. The matrix is close to symmetric and
  // positive definite, so its diagonal serves as pivots. A constraint between fixed atoms has no equation. False if the
  // matrix is singular.
  template <class Team>
  TM_HD bool solve(const Team& team, Direct& d) const {
    const auto *keys = ptr<int64_t>(args.con_key) + con, *key_con = ptr<int64_t>(args.key_con),
               *key_row = ptr<int64_t>(args.key_row), *first = ptr<int64_t>(args.row_first),
               *row_key = ptr<int64_t>(args.row_key), *atom = ptr<int64_t>(args.row_atom);
    team.each(m, [&](int k) {
      for (int l = 0; l < m; ++l) d.a[k][l] = 0.0;
      for (int64_t i = keys[k]; i < keys[k + 1]; ++i) {
        const int64_t r = key_row[i];
        const Vec g = weight(atom[r]) * load(new_grad, i);
        for (int64_t q = first[r]; q < first[r + 1]; ++q)
          d.a[k][key_con[row_key[q]] - con] += dot(g, load(old_grad, row_key[q]));
      }
      if (d.a[k][k] == 0.0) d.a[k][k] = 1.0;
      d.diagonal[k] = std::fabs(d.a[k][k]);
    });
    for (int c = 0; c < m; ++c) {
      if (!(std::fabs(d.a[c][c]) > kSmallestPivot * d.diagonal[c])) return false;
      team.each(m, [&](int k) {
        if (k == c || d.a[k][c] == 0.0) return;
        const double f = d.a[k][c] / d.a[c][c];
        for (int l = c + 1; l <= m; ++l) d.a[k][l] -= f * d.a[c][l];
      });
    }
    team.each(m, [&](int k) { d.lam[k] = d.a[k][m] / d.a[k][k]; });
    team.each(rows, [&](int i) {
      const int64_t r = row + i;
      Vec sum = {0.0, 0.0, 0.0};
      for (int64_t q = first[r]; q < first[r + 1]; ++q)
        sum = sum + d.lam[key_con[row_key[q]] - con] * load(old_grad, row_key[q]);
      store(u, atom[r], load(u, atom[r]) + mobility(atom[r]) * sum);
    });
    return true;
  }

  // Returns 0, or the error left if it is above the tolerance.
  template <class Team>
  TM_HD double correct(const Team& team, Direct& direct) {
    const auto *atom = ptr<int64_t>(args.row_atom) + row, *colour = ptr<int64_t>(args.colour) + con;
    double fastest = 0.0;
    team.each(rows, [&](int i) {
      store(start, row + i, load(u, atom[i]));
      const Vec v = speed(atom[i]);
      fastest = worst(dot(v, v), fastest);
    });
    limit = at_least(std::sqrt(team.worst(fastest)));
    team.each(m, [&](int k) { evaluate(con + k, false, old_grad); });
    if (m <= kDirect) {
      const int steps = args.maxiter < kNewtonSteps ? int(args.maxiter) : kNewtonSteps;
      for (int step = 0;; ++step) {
        if (check(team, &direct) <= args.tolerance) return 0.0;
        if (step == steps || !solve(team, direct)) break;
      }
      team.each(rows, [&](int i) { store(u, atom[i], load(start, row + i)); });
    }
    const int64_t colours = colour[m - 1] + 1;
    double error = 0.0;
    for (int64_t it = 1; it <= args.maxiter; ++it) {
      for (int64_t c = 0; c < colours; ++c)
        team.each(m, [&](int k) {
          if (colour[k] == c) sweep(con + k);
        });
      if (it % kCheckEvery != 0 && it != args.maxiter) continue;
      error = check(team, nullptr);
      if (error <= args.tolerance) return 0.0;
      if (error != error) break;
    }
    return error;
  }
};

}  // namespace turbomace::internals
