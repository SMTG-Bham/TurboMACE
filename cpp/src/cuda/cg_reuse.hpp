#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <vector>

namespace turbomace::cg_reuse {

inline bool requested() {
  const char* v = std::getenv("TM_CG_REUSE");
  return v && std::strcmp(v, "1") == 0;
}

// The engine's own component-normalised Y(x/r). Alchemy scales every
// harmonic, so the product of two rows would pick up a second edge weight.
inline bool standard(bool engine_y, bool yzx, bool alch) {
  return engine_y && !yzx && !alch;
}

struct Term {
  int input, harmonic, output, numerator;  // signed square, common denominator per map
};

template <class Real, class Instr, size_t N>
bool matches(const Instr& path, int offset, const Term (&terms)[N], int denominator) {
  if (path.sh_off != offset || path.cg.size() != N || path.m1.size() != N ||
      path.m2.size() != N || path.M.size() != N) return false;
  bool seen[N] = {};
  for (size_t q = 0; q < N; ++q) {
    size_t j = 0;
    while (j < N && (path.m1[q] != terms[j].input || path.m2[q] != terms[j].harmonic ||
                     path.M[q] != terms[j].output)) ++j;
    if (j == N || seen[j]) return false;
    seen[j] = true;
    const int n = terms[j].numerator;
    const double ref = std::copysign(std::sqrt(double(std::abs(n)) / denominator), double(n));
    // The exporter evaluates these radicals in double, with roundoff in
    // the last few bits. In float the rounded values must match exactly.
    const double tol = sizeof(Real) == 4 ? 0 : 8 * std::numeric_limits<double>::epsilon();
    if (!(std::abs(double(Real(path.cg[q])) - double(Real(ref))) <= tol)) return false;
  }
  return true;
}

struct Identity {
  int dot, lower, l;
  double a() const { return std::sqrt(double(2 * l + 1) / (l + 1)); }
  double b() const { return -std::sqrt(double(l) / (l + 1)); }
};

struct Plan {
  std::map<int, Identity> high;
  std::set<int> saved, dots;
  bool uses(int i) const { return saved.count(i) || high.count(i); }
};

// Component-normalised real e3nn maps in sph_harm_gen.hpp order. Check
// every sparse coordinate, including signs, independently of storage order.
template <class Real, class Conv>
Plan make_plan(const Conv& conv, int ny, const std::vector<int>& selected) {
  static constexpr Term dot[] = {{0,0,0,1}, {1,1,0,1}, {2,2,0,1}};
  static constexpr Term low1[] = {{0,0,0,1}, {1,0,1,1}, {2,0,2,1}};
  static constexpr Term high1[] = {
      {0,0,2,3}, {0,1,1,3}, {0,2,0,-1}, {0,4,0,-3}, {1,1,0,3}, {1,2,1,4},
      {1,3,2,3}, {2,0,0,3}, {2,2,2,-1}, {2,3,1,3}, {2,4,2,3}};
  static constexpr Term low2[] = {
      {0,0,2,-1}, {0,0,4,-3}, {0,1,1,3}, {0,2,0,3}, {1,0,1,3}, {1,1,2,4},
      {1,2,3,3}, {2,0,0,3}, {2,1,3,3}, {2,2,2,-1}, {2,2,4,3}};
  static constexpr Term high2[] = {
      {0,0,4,15}, {0,1,3,10}, {0,2,2,12}, {0,2,4,1}, {0,3,1,-6}, {0,4,0,-1}, {0,5,1,-10},
      {0,6,0,-15}, {1,1,0,10}, {1,2,1,16}, {1,3,2,18}, {1,4,3,16}, {1,5,4,10},
      {2,0,0,15}, {2,1,1,10}, {2,2,0,-1}, {2,3,3,-6}, {2,4,2,12}, {2,4,4,-1},
      {2,5,3,10}, {2,6,4,15}};
  Plan result;
  // A split kernel can only reuse earlier projections in its own group.
  std::map<int, int> dots, lower[3];
  for (int i : selected) {
    const auto& p = conv.ins[i];
    const int b = p.in_block;
    const auto& in = conv.ir_in.b[b];
    const auto& out = conv.ir_out.b[p.out_block];
    if (in.l != 1 || in.mul != conv.C || out.mul != conv.C) continue;
    const int l = out.l;
    if (l == 0 && matches<Real>(p, 1, dot, 3)) dots[b] = i;
    if (l != 1 && l != 2) continue;
    if (l == 1 ? matches<Real>(p, 0, low1, 1) : matches<Real>(p, 1, low2, 6)) lower[l][b] = i;
    if (ny < (l + 2) * (l + 2) || !dots.count(b) || !lower[l].count(b)) continue;
    if (l == 1 ? matches<Real>(p, 4, high1, 10) : matches<Real>(p, 9, high2, 42)) {
      result.high.emplace(i, Identity{dots[b], lower[l][b], l});
      result.dots.insert(dots[b]);
      result.saved.insert(dots[b]);
      result.saved.insert(lower[l][b]);
    }
  }
  return result;
}

}  // namespace turbomace::cg_reuse
