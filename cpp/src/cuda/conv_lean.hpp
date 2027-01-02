// The forward convolution's angular part with fewer operations, for the ten paths from l = 0 and 1 features through
// harmonics up to l = 3. Host code: writes the kernels' arithmetic (cuda_conv.cu).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace turbomace::conv_lean {

// Summing acc[M] += T(M, m1) (w h[m1]) over the coupling table takes 98 operations per pair and channel beside the
// spline weights. Three identities of the harmonics leave 79, or 77 with two more sums. With n the unit vector of the
// pair, r = sqrt(3) n its l = 1 harmonics, h the l = 1 feature, s = -r.h and S the traceless symmetric part of h r:
//   Y2 h -> 1:  s r + h
//   Y3 h -> 2:  s n n + (a multiple of S, which Y1 h -> 2 has formed)
//   Y2 h -> 3:  the components share the products of h and Y2, which are summed apart
// Constant factors and sums of fixed terms move behind the loop over the pairs (Program::out). make_program() finds them from
// the coupling table of the model, and gives no program where the table or the harmonics differ.
struct Product {
  int sign;
  std::string a, b;  // names: w<path> weight, h<i> feature (0: l = 0, 1 to 3: l = 1), e<i> pair constant, else a temporary
};
struct Line {
  int path;                  // the first path that needs it, in `order`
  std::string name;          // a temporary, or empty: added to sum `acc`
  int acc;
  std::vector<Product> sum;  // b may be empty: a itself
};
// Paths in an order that keeps few values alive: those of the scalar features first, then h, n and Y2 one after another
inline constexpr int order[10] = {8, 5, 2, 0, 1, 3, 4, 6, 7, 9};
struct Program {
  std::array<int, 10> paths{};                         // the model's path of each l (in, harmonic, out) below
  std::vector<std::pair<double, int>> pair;            // e<i> = factor * Y[k]
  std::vector<Line> lines;
  int sums = 0;
  std::vector<std::vector<std::pair<int, double>>> out[10];  // path, component: (sum, factor)
  explicit operator bool() const { return sums > 0; }
};
inline constexpr int kinds[10][3] = {{0, 0, 0}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}, {1, 2, 1},
                                     {0, 2, 2}, {1, 1, 2}, {1, 3, 2}, {0, 3, 3}, {1, 2, 3}};

// folded: the pair constants are made once per pair, so the factor of Y3 h -> 2 goes into them. Otherwise every lane
// makes them, and a product per channel is cheaper.
inline std::vector<Line> lines(bool folded, bool more_sums, std::vector<std::pair<double, int>>& pair, int& sums) {
  const double k = folded ? std::sqrt(5. / 3.) : 1.;
  // r (order y, z, x), 3 r_z; Y2 as xy, yz, sqrt(3) zz, xz, xx - yy and twice xz and yz; Y3
  pair = {{1, 1}, {1, 2}, {1, 3}, {3, 2}, {k, 4}, {k, 5}, {k * std::sqrt(3.), 6}, {k, 7}, {k, 8}, {2 * k, 7}, {2 * k, 5}};
  for (int m = 9; m < 16; ++m) pair.push_back({1, m});
  std::vector<Line> p;
  sums = 0;
  auto let = [&](int path, const char* name, std::vector<Product> sum) { p.push_back({path, name, -1, std::move(sum)}); };
  auto add = [&](int path, int acc, int sign, std::string a, std::string b) {
    p.push_back({path, "", acc, {{sign, std::move(a), std::move(b)}}});
    sums = std::max(sums, acc + 1);
  };
  auto e = [](int i) { return "e" + std::to_string(i); };
  auto h = [](int i) { return "h" + std::to_string(i); };
  auto S = [](int i) { return "S" + std::to_string(i); };
  add(0, 0, 1, "w0", "h0");
  let(1, "s", {{-1, "h1", "e0"}, {-1, "h2", "e1"}, {-1, "h3", "e2"}});
  add(1, 1, 1, "w1", "s");
  let(2, "a2", {{1, "w2", "h0"}});
  for (int m = 0; m < 3; ++m) add(2, 2 + m, 1, "a2", e(m));
  for (int m = 0; m < 3; ++m) add(3, 5 + m, 1, "w3", h(m + 1));
  let(4, "a4", {{1, "w4", "s"}});
  for (int m = 0; m < 3; ++m) {
    add(4, 8 + m, 1, "a4", e(m));
    add(4, 8 + m, 1, "w4", h(m + 1));
  }
  let(5, "a5", {{1, "w5", "h0"}});
  for (int m = 0; m < 5; ++m) add(5, 11 + m, 1, "a5", e(4 + m));
  let(6, "S0", {{1, "h3", "e0"}, {1, "h1", "e2"}});
  let(6, "S1", {{1, "h1", "e1"}, {1, "h2", "e0"}});
  let(6, "S2", {{1, "h2", "e3"}, {1, "s", ""}});
  let(6, "S3", {{1, "h3", "e1"}, {1, "h2", "e2"}});
  let(6, "S4", {{1, "h3", "e2"}, {-1, "h1", "e0"}});
  for (int m = 0; m < 5; ++m) add(6, 16 + m, 1, "w6", S(m));
  if (folded) let(7, "a7", {{1, "w7", "s"}});
  else {
    let(7, "ks", {{1, "s", "k"}});
    let(7, "a7", {{1, "w7", "ks"}});
  }
  for (int m = 0; m < 5; ++m) {
    add(7, 21 + m, 1, "a7", e(4 + m));
    add(7, 21 + m, 1, "w7", S(m));
  }
  let(8, "a8", {{1, "w8", "h0"}});
  for (int m = 0; m < 7; ++m) add(8, 26 + m, 1, "a8", e(11 + m));
  let(9, "P1", {{1, "w9", "h1"}});
  let(9, "P2", {{1, "w9", "h2"}});
  let(9, "P3", {{1, "w9", "h3"}});
  add(9, 33, 1, "P3", "e8");  // m = 3, -3 and a part of 1, -1
  add(9, 34, 1, "P1", "e4");
  add(9, 35, 1, "P3", "e4");
  add(9, 36, 1, "P1", "e8");
  add(9, 37, 1, "P3", "e6");  // the rest of m = 1, -1
  add(9, 37, 1, "P2", "e9");
  add(9, 38, 1, "P1", "e6");
  add(9, 38, 1, "P2", "e10");
  add(9, 39, 1, "P2", "e4");  // m = -2
  add(9, 39, 1, "P3", "e5");
  add(9, 39, 1, "P1", "e7");
  add(9, 40, 1, "P2", "e8");  // m = 2 and 0
  add(9, 41, 1, "P2", "e6");
  if (more_sums) {
    add(9, 42, 1, "P3", "e7");
    add(9, 43, 1, "P1", "e5");
  } else {
    add(9, 40, 1, "P3", "e7");
    add(9, 40, -1, "P1", "e5");
    add(9, 41, -1, "P3", "e7");
    add(9, 41, -1, "P1", "e5");
  }
  return p;
}

// Component-normalised harmonics of a unit vector (x, y, z) in the engine's order
inline std::array<double, 16> harmonics(double x, double y, double z) {
  auto s = [](double a) { return std::sqrt(a); };
  return {1, s(3) * y, s(3) * z, s(3) * x, s(15) * x * y, s(15) * y * z, s(5) / 2 * (3 * z * z - 1), s(15) * x * z,
          s(15) / 2 * (x * x - y * y), s(35. / 8) * y * (3 * x * x - y * y), s(105) * x * y * z, s(21. / 8) * y * (5 * z * z - 1),
          s(7) / 2 * z * (5 * z * z - 3), s(21. / 8) * x * (5 * z * z - 1), s(105) / 2 * z * (x * x - y * y),
          s(35. / 8) * x * (x * x - 3 * y * y)};
}

// The sums of one pair with unit weights
inline std::vector<double> program_sums(const Program& p, const std::array<double, 16>& y, const std::array<double, 4>& h) {
  std::map<std::string, double> v{{"k", std::sqrt(5. / 3.)}};
  for (int i = 0; i < 10; ++i) v["w" + std::to_string(i)] = 1;
  for (int i = 0; i < 4; ++i) v["h" + std::to_string(i)] = h[size_t(i)];
  for (size_t i = 0; i < p.pair.size(); ++i) v["e" + std::to_string(i)] = p.pair[i].first * y[size_t(p.pair[i].second)];
  std::vector<double> sums(size_t(p.sums), 0.);
  for (const auto& l : p.lines) {
    double x = 0;
    for (const auto& t : l.sum) x += t.sign * v.at(t.a) * (t.b.empty() ? 1. : v.at(t.b));
    if (l.name.empty()) sums[size_t(l.acc)] += x;
    else v[l.name] = x;
  }
  return sums;
}

// conv: the host operation (ins, ir_in, ir_out, C). No program unless it has exactly the ten paths, each once, and its
// coupling table gives the same results on random pairs to rounding.
template <class Conv>
Program make_program(const Conv& conv, int ny, bool folded, bool more_sums) {
  Program p;
  if (ny != 16 || conv.ins.size() != 10 || conv.ir_in.b.size() != 2 || conv.ir_out.b.size() != 10) return {};
  for (const auto& b : conv.ir_in.b)
    if (b.mul != conv.C || b.l > 1) return {};
  if (conv.ir_in.b[0].l == conv.ir_in.b[1].l) return {};
  p.paths.fill(-1);
  for (size_t i = 0; i < 10; ++i) {
    const auto& path = conv.ins[i];
    const auto& out = conv.ir_out.b[size_t(path.out_block)];
    const int l = path.sh_off == 0 ? 0 : path.sh_off == 1 ? 1 : path.sh_off == 4 ? 2 : path.sh_off == 9 ? 3 : -1;
    for (int k = 0; k < 10; ++k)
      if (kinds[k][0] == conv.ir_in.b[size_t(path.in_block)].l && kinds[k][1] == l && kinds[k][2] == out.l && out.mul == conv.C) {
        if (p.paths[size_t(k)] >= 0) return {};
        p.paths[size_t(k)] = int(i);
      }
    for (size_t q = 0; q < path.cg.size(); ++q) {
      const int y = path.sh_off + path.m2[q];
      if (path.M[q] < 0 || path.M[q] > 2 * out.l || path.m1[q] < 0 ||
          path.m1[q] > 2 * conv.ir_in.b[size_t(path.in_block)].l || y < 0 || y >= ny) return {};
    }
  }
  for (int i : p.paths)
    if (i < 0) return {};
  p.lines = lines(folded, more_sums, p.pair, p.sums);
  // Random pairs: what the program sums and what the table gives
  constexpr int pairs = 48;
  uint64_t state = 1;
  auto next = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return 2. * double(state >> 11) / double(1ull << 53) - 1.;
  };
  std::vector<std::vector<double>> sums, want[10];
  for (int q = 0; q < pairs; ++q) {
    double x, y, z, n;
    do {
      x = next(), y = next(), z = next();
      n = std::sqrt(x * x + y * y + z * z);
    } while (n < .1 || n > 1);
    const auto Y = harmonics(x / n, y / n, z / n);
    const std::array<double, 4> h{next(), next(), next(), next()};
    sums.push_back(program_sums(p, Y, h));
    for (int k = 0; k < 10; ++k) {
      const auto& path = conv.ins[size_t(p.paths[size_t(k)])];
      std::vector<double> t(size_t(2 * kinds[k][2] + 1), 0.);
      for (size_t i = 0; i < path.cg.size(); ++i)
        t[size_t(path.M[i])] += path.cg[i] * Y[size_t(path.sh_off + path.m2[i])] * h[size_t(kinds[k][0] ? 1 + path.m1[i] : 0)];
      want[k].push_back(t);
    }
  }
  for (int k = 0; k < 10; ++k) {
    std::vector<int> own;
    for (const auto& l : p.lines)
      if (l.path == k && l.name.empty() && std::find(own.begin(), own.end(), l.acc) == own.end()) own.push_back(l.acc);
    const size_t m = own.size(), d = want[k][0].size();
    // Normal equations by Gaussian elimination with pivoting
    std::vector<std::vector<double>> a(m, std::vector<double>(m + d, 0.));
    for (size_t i = 0; i < m; ++i)
      for (int q = 0; q < pairs; ++q) {
        const double v = sums[size_t(q)][size_t(own[i])];
        for (size_t j = 0; j < m; ++j) a[i][j] += v * sums[size_t(q)][size_t(own[j])];
        for (size_t j = 0; j < d; ++j) a[i][m + j] += v * want[k][size_t(q)][j];
      }
    for (size_t i = 0; i < m; ++i) {
      size_t best = i;
      for (size_t j = i + 1; j < m; ++j)
        if (std::abs(a[j][i]) > std::abs(a[best][i])) best = j;
      std::swap(a[i], a[best]);
      if (!(std::abs(a[i][i]) > 1e-9)) return {};
      for (size_t j = 0; j < m; ++j)
        if (j != i) {
          const double f = a[j][i] / a[i][i];
          for (size_t c = i; c < m + d; ++c) a[j][c] -= f * a[i][c];
        }
    }
    p.out[k].assign(d, {});
    for (size_t j = 0; j < d; ++j) {
      for (size_t i = 0; i < m; ++i) {
        double f = a[i][m + j] / a[i][i];
        if (std::abs(f) < 1e-9) continue;
        // The factors are roots of fractions: remove the rounding of the solution
        const double n = f * f * 5040, whole = std::round(n);
        if (whole > 0 && std::abs(n - whole) < 1e-7 * whole) f = std::copysign(std::sqrt(whole / 5040), f);
        p.out[k][j].push_back({own[i], f});
      }
      for (int q = 0; q < pairs; ++q) {
        double v = 0;
        for (const auto& [i, f] : p.out[k][j]) v += f * sums[size_t(q)][size_t(i)];
        if (!(std::abs(v - want[k][size_t(q)][j]) < 1e-12)) return {};
      }
    }
  }
  return p;
}

}  // namespace turbomace::conv_lean
