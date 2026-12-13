#pragma once
// Coupling trees for the CUDA symmetric contraction (TM_SYMCON_TREE, #752), in the style of NICE (Nigam, Pozdnyakov
// and Ceriotti, arXiv:2007.03407) and of symmetrix's converter: the contraction
//   out[L, M, u] = sum_k W_z[k, u] sum_(M, mono) U[M, mono, k] prod_(i in mono) x[i, u]
// is rewritten as
//   out[L, M, u] = sum_e w_z[e, u] B_e[M, u],   B[l, m] = sum_(m1, m2) CG(l1 m1, l2 m2 | l m) B'[l1, m1] x_j[l2, m2],
// with B_e equivariant products built from a parent (one factor fewer) and one input block, the CG coefficients fixed
// in the generated code, and w_z = R W_z the element weights transformed exactly (least squares in float64). For
// MACE's correlation-3 contractions on 0e+1o+2e+3o this needs 29 weights per (element, channel) instead of the 410
// folded monomial coefficients, and fewer multiplies (the basis U of MACE spans each (L, degree) with many
// linearly dependent columns: 23 for the 8 independent invariants of degree 3).
//
// Host-only, float64. `build` returns false (the monomial forest then runs) when the trees do not span the model's
// basis to 1e-10 or the model is outside its limits.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace turbomace {
namespace symcon_tree {

// SU(2) Clebsch-Gordan coefficient <j1 m1 j2 m2 | j3 m3> (Racah's formula, as e3nn's _su2_clebsch_gordan_coeff)
inline double su2_cg(int j1, int m1, int j2, int m2, int j3, int m3) {
  if (m3 != m1 + m2) return 0.0;
  auto f = [](int n) {
    long double r = 1;
    for (int i = 2; i <= n; ++i) r *= i;
    return r;
  };
  const int vmin = std::max({-j1 + j2 + m3, -j1 + m1, 0});
  const int vmax = std::min({j2 + j3 + m1, j3 - j1 + j2, j3 + m3});
  const long double C = std::sqrt((2.0L * j3 + 1) * f(j3 + j1 - j2) * f(j3 - j1 + j2) * f(j1 + j2 - j3) * f(j3 + m3) *
                                  f(j3 - m3) / (f(j1 + j2 + j3 + 1) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2)));
  long double S = 0;
  for (int v = vmin; v <= vmax; ++v)
    S += ((v + j2 + m2) % 2 ? -1.0L : 1.0L) * f(j2 + j3 + m1 - v) * f(j1 - m1 + v) /
         (f(v) * f(j3 - j1 + j2 - v) * f(j3 + m3 - v) * f(v + j1 - j2 - m3));
  return double(C * S);
}

// e3nn's real-to-complex change of basis of degree l, [2l+1][2l+1]
inline std::vector<std::complex<double>> real_to_complex(int l) {
  const int d = 2 * l + 1;
  const double s = 1 / std::sqrt(2.0);
  const std::complex<double> I(0, 1);
  std::vector<std::complex<double>> q(size_t(d * d));
  for (int m = -l; m < 0; ++m) {
    q[size_t((l + m) * d + l - m)] = s;
    q[size_t((l + m) * d + l + m)] = -I * s;
  }
  q[size_t(l * d + l)] = 1;
  for (int m = 1; m <= l; ++m) {
    const double sg = m % 2 ? -1.0 : 1.0;
    q[size_t((l + m) * d + l + m)] = sg * s;
    q[size_t((l + m) * d + l - m)] = I * sg * s;
  }
  std::complex<double> ph = 1;
  for (int i = 0; i < l; ++i) ph *= -I;
  for (auto& v : q) v *= ph;
  return q;
}

// Real Wigner 3j symbol in e3nn's basis, unit Frobenius norm, [2l1+1][2l2+1][2l3+1] (equal to e3nn's wigner_3j up
// to the sign of some (l1, l2, l3), which does not change the products' span)
inline std::vector<double> wigner_3j(int l1, int l2, int l3) {
  const int d1 = 2 * l1 + 1, d2 = 2 * l2 + 1, d3 = 2 * l3 + 1;
  const auto Q1 = real_to_complex(l1), Q2 = real_to_complex(l2), Q3 = real_to_complex(l3);
  std::vector<double> Cs(size_t(d1 * d2 * d3), 0.0);
  for (int m1 = -l1; m1 <= l1; ++m1)
    for (int m2 = -l2; m2 <= l2; ++m2)
      if (std::abs(m1 + m2) <= l3) Cs[size_t(((l1 + m1) * d2 + l2 + m2) * d3 + l3 + m1 + m2)] = su2_cg(l1, m1, l2, m2, l3, m1 + m2);
  // R[j, l, m] = sum_(i, k, n) Q1[i, j] Q2[k, l] conj(Q3[n, m]) C[i, k, n]
  std::vector<double> R(size_t(d1 * d2 * d3), 0.0);
  double nrm = 0;
  for (int j = 0; j < d1; ++j)
    for (int l = 0; l < d2; ++l)
      for (int m = 0; m < d3; ++m) {
        std::complex<double> s = 0;
        for (int i = 0; i < d1; ++i) {
          if (Q1[size_t(i * d1 + j)] == 0.0) continue;
          for (int k = 0; k < d2; ++k) {
            if (Q2[size_t(k * d2 + l)] == 0.0) continue;
            for (int n = 0; n < d3; ++n) {
              const double c = Cs[size_t((i * d2 + k) * d3 + n)];
              if (c != 0.0) s += Q1[size_t(i * d1 + j)] * Q2[size_t(k * d2 + l)] * std::conj(Q3[size_t(n * d3 + m)]) * c;
            }
          }
        }
        R[size_t((j * d2 + l) * d3 + m)] = s.real();
        nrm += s.real() * s.real();
      }
  nrm = std::sqrt(nrm);
  if (nrm > 0)
    for (auto& v : R) v /= nrm;
  return R;
}

// What the builder reads from the op: input and output irreps (l, parity) and, per output block, the monomials
// (sorted component tuples) and the sparse U entries (M, monomial, k, value) over K weight columns.
struct Input {
  std::vector<std::array<int, 2>> in_lp, out_lp;
  struct Blk {
    std::vector<std::vector<int32_t>> mono;
    std::vector<int32_t> uM, umono, uk;
    std::vector<double> uval;
    int64_t K = 0;
  };
  std::vector<Blk> blk;
};

// One product term of a tree node: depth 2 (parent an input block): v[M] += c x[a] x[b] (components, a <= b);
// deeper: v[M] += c parent[a] x[b] (a a component of the parent, b an input component).
struct Term {
  int M, a, b;
  double c;
};
struct Node {
  int parent;  // index into Tree::nodes, or -1 - j for input block j
  int j, l, depth;
  std::vector<Term> terms;  // ordered by M
  std::vector<int> kids;
};
struct Basis {
  int node;  // index into Tree::nodes, or -1 - j: input block j itself (degree 1)
  int blk;
  std::vector<double> r;  // its weight as a combination of the block's K weight columns: w_e = sum_k r[k] W[k]
};
struct Tree {
  std::vector<Node> nodes;  // the nodes used (depth >= 2), parents before children
  std::vector<int> roots;   // nodes whose parent is an input block, in order
  std::vector<Basis> basis;  // the weights e = 0 .. basis.size() - 1
  int n_terms = 0;
  double max_res = 0;  // largest relative least-squares residual of the weight transformation
  double max_r = 0;    // largest |r| (the transformation's size: large values would cancel in float32)
};

namespace detail {
// a monomial: its sorted components, 8 bits each (component + 1), so up to 8 factors of components < 255
using Key = uint64_t;
inline Key key_add(Key k, int c) {
  int v[9], n = 0;
  for (; k; k >>= 8) v[n++] = int(k & 255) - 1;
  v[n++] = c;
  std::sort(v, v + n);
  Key r = 0;
  for (int i = n - 1; i >= 0; --i) r = (r << 8) | Key(v[i] + 1);
  return r;
}
struct Cand {
  int l, p, depth, j, parent;   // parent: candidate index, -1 at depth 1
  std::vector<Term> cg;          // (M, m1, m2, c) of the CG coupling with the parent
  std::vector<std::map<Key, double>> poly;  // per M
  int n_cg = 0;
};
inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}
}  // namespace detail

// Build the trees. `why` (if not null) says why not on failure. `max_cand` bounds the candidate products.
inline bool build(const Input& in, Tree& T, std::string* why = nullptr, size_t max_cand = 20000) {
  using namespace detail;
  auto fail = [&](const std::string& s) {
    if (why) *why = s;
    return false;
  };
  const int n_in = int(in.in_lp.size());
  std::vector<int> offs(size_t(n_in + 1), 0);
  for (int j = 0; j < n_in; ++j) offs[size_t(j + 1)] = offs[size_t(j)] + 2 * in.in_lp[size_t(j)][0] + 1;
  if (offs[size_t(n_in)] > 254) return fail("too many input components");
  // degree of each weight column of each block (a column mixes no degrees)
  int corr = 0;
  std::vector<std::vector<int>> kdeg(in.blk.size());
  for (size_t b = 0; b < in.blk.size(); ++b) {
    const auto& B = in.blk[b];
    kdeg[b].assign(size_t(B.K), 0);
    for (size_t q = 0; q < B.uval.size(); ++q) {
      const int dg = int(B.mono[size_t(B.umono[q])].size());
      int& kd = kdeg[b][size_t(B.uk[q])];
      if (kd && kd != dg) return fail("a weight column mixes degrees");
      kd = dg;
      corr = std::max(corr, dg);
    }
  }
  if (corr < 1 || corr > 8) return fail("correlation outside 1..8");
  // candidates: every coupled product, by depth
  std::vector<Cand> cs;
  for (int j = 0; j < n_in; ++j) {
    Cand c;
    c.l = in.in_lp[size_t(j)][0];
    c.p = in.in_lp[size_t(j)][1];
    c.depth = 1;
    c.j = j;
    c.parent = -1;
    c.poly.resize(size_t(2 * c.l + 1));
    for (int m = 0; m < 2 * c.l + 1; ++m) c.poly[size_t(m)][key_add(0, offs[size_t(j)] + m)] = 1.0;
    cs.push_back(std::move(c));
  }
  std::vector<std::array<int, 2>> targets = in.out_lp;
  std::map<std::array<int, 3>, std::vector<double>> w3j_cache;
  for (int depth = 2; depth <= corr; ++depth) {
    const size_t n0 = cs.size();
    for (size_t ci = 0; ci < n0; ++ci) {
      if (cs[ci].depth != depth - 1) continue;
      for (int j = 0; j < n_in; ++j) {
        if (depth == 2 && j < cs[ci].j) continue;
        const int l1 = cs[ci].l, l2 = in.in_lp[size_t(j)][0];
        for (int l = std::abs(l1 - l2); l <= l1 + l2; ++l) {
          const int p = cs[ci].p * in.in_lp[size_t(j)][1];
          if (depth == corr && std::find(targets.begin(), targets.end(), std::array<int, 2>{l, p}) == targets.end()) continue;
          auto it = w3j_cache.find({l1, l2, l});
          if (it == w3j_cache.end()) it = w3j_cache.emplace(std::array<int, 3>{l1, l2, l}, wigner_3j(l1, l2, l)).first;
          const auto& w = it->second;
          const int d2 = 2 * l2 + 1, d3 = 2 * l + 1;
          Cand c;
          c.l = l;
          c.p = p;
          c.depth = depth;
          c.j = j;
          c.parent = int(ci);
          c.poly.resize(size_t(d3));
          for (int m1 = 0; m1 < 2 * l1 + 1; ++m1)
            for (int m2 = 0; m2 < d2; ++m2)
              for (int M = 0; M < d3; ++M) {
                const double v = w[size_t((m1 * d2 + m2) * d3 + M)];
                if (std::abs(v) <= 1e-12) continue;
                c.cg.push_back({M, m1, m2, v});
                for (const auto& [k, pv] : cs[ci].poly[size_t(m1)])
                  c.poly[size_t(M)][key_add(k, offs[size_t(j)] + m2)] += v * pv;
              }
          bool nz = false;
          for (const auto& P : c.poly)
            for (const auto& kv : P) nz = nz || std::abs(kv.second) > 1e-12;
          if (!nz) continue;
          c.n_cg = int(c.cg.size());
          cs.push_back(std::move(c));
          if (cs.size() > max_cand) return fail("too many candidate products");
        }
      }
    }
  }
  // choose, per (block, degree), the cheapest products (fewest CG terms not already in use) that span the block's
  // weight columns of that degree, then express the columns in them
  std::vector<char> used(cs.size(), 0);
  auto cost = [&](int ci) {
    int s = 0;
    for (; ci >= 0 && cs[size_t(ci)].parent >= 0 && !used[size_t(ci)]; ci = cs[size_t(ci)].parent) s += cs[size_t(ci)].n_cg;
    return s;
  };
  std::vector<std::pair<int, int>> chosen_all;  // (candidate, block)
  T = Tree();
  for (size_t b = 0; b < in.blk.size(); ++b) {
    const auto& B = in.blk[b];
    const int L = in.out_lp[b][0], P = in.out_lp[b][1], d = 2 * L + 1;
    for (int depth = 1; depth <= corr; ++depth) {
      std::vector<int> ks;
      for (int64_t k = 0; k < B.K; ++k)
        if (kdeg[b][size_t(k)] == depth) ks.push_back(int(k));
      if (ks.empty()) continue;
      std::vector<int> pool;
      for (size_t ci = 0; ci < cs.size(); ++ci)
        if (cs[ci].depth == depth && cs[ci].l == L && cs[ci].p == P) pool.push_back(int(ci));
      std::map<Key, int> index;
      for (int ci : pool)
        for (const auto& Pm : cs[size_t(ci)].poly)
          for (const auto& kv : Pm) index.emplace(kv.first, 0);
      std::vector<int> kpos(size_t(B.K), -1);
      for (size_t i = 0; i < ks.size(); ++i) kpos[size_t(ks[i])] = int(i);
      std::vector<Key> ukey(B.uval.size(), 0);
      for (size_t q = 0; q < B.uval.size(); ++q) {
        if (kpos[size_t(B.uk[q])] < 0) continue;
        Key k = 0;
        for (int c : B.mono[size_t(B.umono[q])]) k = key_add(k, c);
        ukey[q] = k;
        index.emplace(k, 0);
      }
      int nm = 0;
      for (auto& kv : index) kv.second = nm++;
      const size_t dim = size_t(d) * size_t(nm);
      auto row = [&](int ci) {
        std::vector<double> r(dim, 0.0);
        for (int M = 0; M < d; ++M)
          for (const auto& kv : cs[size_t(ci)].poly[size_t(M)]) r[size_t(M) * nm + size_t(index.at(kv.first))] += kv.second;
        return r;
      };
      std::vector<std::vector<double>> V(ks.size(), std::vector<double>(dim, 0.0));
      std::vector<std::vector<size_t>> vnz(ks.size());  // each column's nonzero positions
      for (size_t q = 0; q < B.uval.size(); ++q) {
        const int kp = kpos[size_t(B.uk[q])];
        if (kp < 0) continue;
        const size_t at = size_t(B.uM[q]) * nm + size_t(index.at(ukey[q]));
        V[size_t(kp)][at] += B.uval[q];
        vnz[size_t(kp)].push_back(at);
      }
      double vn = 0, vmax = 0;
      for (const auto& v : V)
        for (double x : v) {
          vn += x * x;
          vmax = std::max(vmax, std::abs(x));
        }
      vn = std::sqrt(vn);
      if (vn == 0) continue;
      std::vector<std::vector<double>> rows;
      for (int ci : pool) rows.push_back(row(ci));
      // greedy, with every candidate's residual (its row less its projection on the chosen ones, rn) and its overlaps
      // with the weight columns' residual (G[k][pi] = Vr_k . rn_pi) updated once per choice (Gram-Schmidt), until no
      // candidate adds to the span of the columns; the least-squares residual below checks that they are spanned
      const size_t np = pool.size(), nk = ks.size();
      std::vector<std::vector<double>> rn = rows;
      std::vector<double> r0(np), G(nk * np);
      for (auto& z : vnz) {
        std::sort(z.begin(), z.end());
        z.erase(std::unique(z.begin(), z.end()), z.end());
      }
      for (size_t pi = 0; pi < np; ++pi) {
        r0[pi] = std::sqrt(dot(rows[pi], rows[pi]));
        for (size_t k = 0; k < nk; ++k) {
          double g = 0;
          for (size_t at : vnz[k]) g += V[k][at] * rows[pi][at];
          G[k * np + pi] = g;
        }
      }
      std::vector<char> taken(np, 0);
      std::vector<int> chosen;  // pool positions
      for (;;) {
        int best = -1, best_cost = 0;
        double best_n = 0;
        for (size_t pi = 0; pi < np; ++pi) {
          if (taken[pi]) continue;
          const double rnn = std::sqrt(dot(rn[pi], rn[pi]));
          if (rnn <= 1e-8 * r0[pi]) continue;
          double gain = 0;
          for (size_t k = 0; k < nk; ++k) gain += G[k * np + pi] * G[k * np + pi];
          if (std::sqrt(gain) / rnn <= 1e-9 * vn) continue;
          const int c = cost(pool[pi]);
          if (best < 0 || c < best_cost) {
            best = int(pi);
            best_cost = c;
            best_n = rnn;
          }
        }
        if (best < 0) break;
        taken[size_t(best)] = 1;
        std::vector<double> q = rn[size_t(best)];
        for (auto& x : q) x /= best_n;
        std::vector<double> a(nk);  // Vr_k . q
        for (size_t k = 0; k < nk; ++k) a[k] = G[k * np + size_t(best)] / best_n;
        for (size_t pi = 0; pi < np; ++pi) {
          if (taken[pi]) continue;
          const double b = dot(q, rn[pi]);
          for (size_t i = 0; i < dim; ++i) rn[pi][i] -= b * q[i];
          for (size_t k = 0; k < nk; ++k) G[k * np + pi] -= a[k] * b;
        }
        chosen.push_back(best);
        for (int ci = pool[size_t(best)]; ci >= 0 && cs[size_t(ci)].parent >= 0; ci = cs[size_t(ci)].parent) used[size_t(ci)] = 1;
      }
      // least squares: rows Bm (n x dim) = T^T Qo (QR of the chosen rows, Gram-Schmidt twice), V^T = Bm^T R
      // -> T R = Qo V^T, T upper triangular
      const size_t n = chosen.size();
      std::vector<std::vector<double>> Qo;
      std::vector<double> Tm(n * n, 0.0);
      for (size_t i = 0; i < n; ++i) {
        std::vector<double> r = rows[size_t(chosen[i])];
        for (int pass = 0; pass < 2; ++pass)
          for (size_t j = 0; j < i; ++j) {
            const double s = dot(Qo[j], r);
            Tm[j * n + i] += s;
            for (size_t t = 0; t < dim; ++t) r[t] -= s * Qo[j][t];
          }
        const double rn = std::sqrt(dot(r, r));
        Tm[i * n + i] = rn;
        for (auto& x : r) x /= rn;
        Qo.push_back(std::move(r));
      }
      std::vector<std::vector<double>> R(n, std::vector<double>(ks.size(), 0.0));
      for (size_t k = 0; k < ks.size(); ++k) {
        std::vector<double> y(n);
        for (size_t i = 0; i < n; ++i) {
          y[i] = 0;
          for (size_t at : vnz[k]) y[i] += Qo[i][at] * V[k][at];
        }
        for (size_t ii = n; ii-- > 0;) {
          double s = y[ii];
          for (size_t j = ii + 1; j < n; ++j) s -= Tm[ii * n + j] * R[j][k];
          R[ii][k] = s / Tm[ii * n + ii];
        }
      }
      double res = 0;
      for (size_t k = 0; k < ks.size(); ++k) {
        std::vector<double> f(dim, 0.0);
        for (size_t i = 0; i < n; ++i)
          for (size_t t = 0; t < dim; ++t) f[t] += rows[size_t(chosen[i])][t] * R[i][k];
        for (size_t t = 0; t < dim; ++t) res = std::max(res, std::abs(f[t] - V[k][t]));
      }
      res /= vmax;
      T.max_res = std::max(T.max_res, res);
      if (!(res <= 1e-10)) return fail("the coupling trees do not reproduce the contraction's basis");
      for (size_t i = 0; i < n; ++i) {
        Basis e;
        e.node = pool[size_t(chosen[i])];  // candidate index for now
        e.blk = int(b);
        e.r.assign(size_t(B.K), 0.0);
        for (size_t k = 0; k < ks.size(); ++k) {
          e.r[size_t(ks[k])] = R[i][k];
          T.max_r = std::max(T.max_r, std::abs(R[i][k]));
        }
        T.basis.push_back(std::move(e));
      }
    }
  }
  // the used products, parents first (candidates are in depth order), with merged terms
  std::vector<int> node_of(cs.size(), -1);
  for (size_t ci = 0; ci < cs.size(); ++ci) {
    if (!used[ci]) continue;
    const Cand& c = cs[ci];
    Node nd;
    nd.j = c.j;
    nd.l = c.l;
    nd.depth = c.depth;
    const Cand& pc = cs[size_t(c.parent)];
    nd.parent = pc.depth == 1 ? -1 - pc.j : node_of[size_t(c.parent)];
    std::map<std::array<int, 3>, double> terms;
    for (const auto& t : c.cg) {
      if (pc.depth == 1) {
        const int a = offs[size_t(pc.j)] + t.a, bb = offs[size_t(c.j)] + t.b;
        terms[{t.M, std::min(a, bb), std::max(a, bb)}] += t.c;
      } else {
        terms[{t.M, t.a, offs[size_t(c.j)] + t.b}] += t.c;
      }
    }
    for (const auto& [k, v] : terms)
      if (std::abs(v) > 1e-14) nd.terms.push_back({k[0], k[1], k[2], v});
    T.n_terms += int(nd.terms.size());
    node_of[ci] = int(T.nodes.size());
    if (nd.parent >= 0) T.nodes[size_t(nd.parent)].kids.push_back(node_of[ci]);
    else T.roots.push_back(node_of[ci]);
    T.nodes.push_back(std::move(nd));
  }
  for (auto& e : T.basis) {
    const Cand& c = cs[size_t(e.node)];
    e.node = c.depth == 1 ? -1 - c.j : node_of[size_t(e.node)];
  }
  return true;
}

}  // namespace symcon_tree
}  // namespace turbomace
