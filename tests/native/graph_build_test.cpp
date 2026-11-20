// The parallel host graph build (#299) against the serial one: identical node_perm, node_inv, elem_ptr, species,
// system, row_ptr, edge_perm, sender, receiver and the sender transpose at several thread counts, on plain and
// halo-keyed graphs (ghosts sorted last by a (ghost, species) key), and the same error for the same bad input.
#include "graph_build.hpp"
#include "turbomace/engine.hpp"

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

using turbomace::Graph;

namespace {

constexpr int64_t kSerial = std::numeric_limits<int64_t>::max();

struct Built {
  Graph g;
  std::vector<int64_t> perm, inv, eperm;
};

struct Case {
  std::string name;
  int n_el = 1;
  int64_t N = 0, S = 1;
  std::vector<int32_t> species, system, sender, receiver;
};

// The build as it was before #299 (serial stable counting sorts), kept here as the reference.
void reference(Built& b, const Case& c) {
  Graph& g = b.g;
  const int64_t N = c.N, E = int64_t(c.sender.size());
  const int32_t *species = c.species.data(), *system = c.system.data();
  const int32_t *sender = c.sender.data(), *receiver = c.receiver.data();
  g.N = N;
  g.E = E;
  g.S = c.S;
  g.n_el = c.n_el;
  g.elem_ptr.assign(c.n_el + 1, 0);
  for (int64_t i = 0; i < N; ++i) g.elem_ptr[species[i] + 1]++;
  for (int e = 0; e < c.n_el; ++e) g.elem_ptr[e + 1] += g.elem_ptr[e];
  b.perm.resize(N);
  b.inv.resize(N);
  {
    std::vector<int64_t> cur(g.elem_ptr.begin(), g.elem_ptr.end() - 1);
    for (int64_t i = 0; i < N; ++i) {
      int64_t j = cur[species[i]]++;
      b.perm[j] = i;
      b.inv[i] = j;
    }
  }
  g.species.resize(N);
  g.system.resize(N);
  for (int64_t j = 0; j < N; ++j) {
    g.species[j] = species[b.perm[j]];
    g.system[j] = system[b.perm[j]];
  }
  g.NA = N;
  g.row_ptr.assign(N + 1, 0);
  for (int64_t e = 0; e < E; ++e) g.row_ptr[b.inv[receiver[e]] + 1]++;
  for (int64_t i = 0; i < N; ++i) g.row_ptr[i + 1] += g.row_ptr[i];
  b.eperm.resize(E);
  g.sender.resize(E);
  g.receiver.resize(E);
  {
    std::vector<int64_t> cur(g.row_ptr.begin(), g.row_ptr.end() - 1);
    for (int64_t e = 0; e < E; ++e) {
      int64_t r = b.inv[receiver[e]];
      int64_t k = cur[r]++;
      b.eperm[k] = e;
      g.receiver[k] = int32_t(r);
      g.sender[k] = int32_t(b.inv[sender[e]]);
    }
  }
  g.send_ptr.assign(N + 1, 0);
  for (int64_t e = 0; e < E; ++e) g.send_ptr[g.sender[e] + 1]++;
  for (int64_t i = 0; i < N; ++i) g.send_ptr[i + 1] += g.send_ptr[i];
  g.send_edges.resize(E);
  {
    std::vector<int64_t> cur(g.send_ptr.begin(), g.send_ptr.end() - 1);
    for (int64_t e = 0; e < E; ++e) g.send_edges[cur[g.sender[e]]++] = e;
  }
}

// "" on success, else the error text
std::string build(Built& b, const Case& c, int64_t min_parallel) {
  try {
    turbomace::detail::build_graph_host_min(b.g, b.perm, b.inv, b.eperm, c.n_el, c.N, int64_t(c.sender.size()),
                                            c.S, c.species.data(), c.system.data(), c.sender.data(),
                                            c.receiver.data(), min_parallel);
  } catch (const std::exception& ex) {
    return ex.what();
  }
  return "";
}

int failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
  }
}

void same(const Built& a, const Built& r, const std::string& what) {
  const Graph &g = a.g, &h = r.g;
  check(g.N == h.N && g.E == h.E && g.S == h.S && g.n_el == h.n_el && g.NA == h.NA, what + " counts");
  check(a.perm == r.perm, what + " node_perm");
  check(a.inv == r.inv, what + " node_inv");
  check(g.elem_ptr == h.elem_ptr, what + " elem_ptr");
  check(g.species == h.species, what + " species");
  check(g.system == h.system, what + " system");
  check(g.row_ptr == h.row_ptr, what + " row_ptr");
  check(a.eperm == r.eperm, what + " edge_perm");
  check(g.sender == h.sender, what + " sender");
  check(g.receiver == h.receiver, what + " receiver");
  check(g.send_ptr == h.send_ptr, what + " send_ptr");
  check(g.send_edges == h.send_edges, what + " send_edges");
  check(g.vec.size() == size_t(3 * g.E) && g.r.size() == size_t(g.E) && g.unit.size() == size_t(3 * g.E),
        what + " geometry sizes");
}

// N atoms in S systems (contiguous blocks), avg_deg random in-system edges per atom; order: 0 random,
// 1 sorted by receiver, 2 sorted by sender
Case random_case(const std::string& name, int n_el, int64_t N, int64_t S, int avg_deg, int order, uint32_t seed) {
  std::mt19937 rng(seed);
  Case c;
  c.name = name;
  c.n_el = n_el;
  c.N = N;
  c.S = S;
  c.species.resize(N);
  c.system.resize(N);
  for (int64_t i = 0; i < N; ++i) {
    c.species[i] = int32_t(rng() % uint32_t(n_el));
    c.system[i] = int32_t(i * S / N);
  }
  auto lo = [&](int64_t s) { return (s * N + S - 1) / S; };  // first atom i with i * S / N == s
  std::vector<std::pair<int32_t, int32_t>> edges;
  for (int64_t i = 0; i < N; ++i) {
    const int64_t s = c.system[i], a = lo(s), n = lo(s + 1) - a;
    const int deg = int(rng() % uint32_t(2 * avg_deg + 1));
    for (int d = 0; d < deg; ++d) edges.push_back({int32_t(a + int64_t(rng() % uint64_t(n))), int32_t(i)});
  }
  if (order == 0) std::shuffle(edges.begin(), edges.end(), rng);
  if (order == 2) std::stable_sort(edges.begin(), edges.end(), [](auto& x, auto& y) { return x.first < y.first; });
  for (auto& [s, r] : edges) {
    c.sender.push_back(s);
    c.receiver.push_back(r);
  }
  return c;
}

// The engine's halo key (Engine::build_graph): ghosts (here every atom with i % 7 == 3) get species + n_el
Case halo_case(Case c) {
  c.name += "-halo";
  for (int64_t i = 0; i < c.N; ++i)
    if (i % 7 == 3) c.species[i] += c.n_el;
  c.n_el *= 2;
  return c;
}

}  // namespace

int main() {
  // The HIP extension links the shared layout metadata without linking a CPU engine.
  const auto ir = turbomace::Irreps::from({2, 0, 1, 1, 1, -1});
  std::vector<int64_t> column_base, stride;
  turbomace::node_columns(&ir, ir.dim, 5, {2, 4, 1}, column_base, stride);
  check(column_base == std::vector<int64_t>{10, 12, 1} && stride == std::vector<int64_t>{3, 3, 2}, "node columns");
  std::vector<Case> cases;
  cases.push_back(random_case("random", 5, 3000, 2, 50, 0, 1));
  cases.push_back(random_case("by-receiver", 3, 4000, 1, 40, 1, 2));
  cases.push_back(random_case("by-sender", 4, 2500, 3, 60, 2, 3));
  cases.push_back(random_case("one-element", 1, 1500, 1, 30, 0, 4));
  cases.push_back(random_case("many-elements", 89, 700, 1, 20, 0, 5));  // more keys than threads' buckets
  cases.push_back(random_case("tiny", 50, 7, 1, 2, 0, 6));               // more elements than atoms
  cases.push_back(random_case("isolated", 2, 5, 1, 0, 0, 7));            // no edges
  cases.push_back(random_case("empty", 2, 0, 1, 0, 0, 8));
  cases.back().S = 0;
  cases.push_back(halo_case(cases[0]));
  cases.push_back(halo_case(cases[2]));
  const int threads[] = {1, 2, 3, 5, 8, 16};
  const int64_t mins[] = {1, 1000, turbomace::detail::kParallelGraphMin, kSerial};
  for (const Case& c : cases) {
    Built ref;
    reference(ref, c);
    for (int t : threads) {
      omp_set_num_threads(t);
      for (int64_t m : mins) {
        Built b;
        const std::string err = build(b, c, m);
        const std::string what = c.name + " t" + std::to_string(t) + " min " + std::to_string(m);
        check(err.empty(), what + " threw " + err);
        if (err.empty()) same(b, ref, what);
      }
    }
  }

  // the same error for the same bad input (the first offending atom or edge), and the previous graph kept
  const Case base = cases[0];
  std::vector<Case> bad;
  auto add = [&](const char* name, auto&& edit) {
    Case c = base;
    c.name = name;
    edit(c);
    bad.push_back(c);
  };
  add("species", [](Case& c) { c.species[2100] = -1; c.species[2900] = 9; });
  add("system", [](Case& c) { c.system[2500] = 7; c.species[2600] = 5; });
  add("species-before-system", [](Case& c) { c.system[1200] = 7; c.species[1200] = 5; });
  add("sender", [](Case& c) { c.sender[90000] = -3; c.receiver[100000] = int32_t(c.N); });
  add("receiver", [](Case& c) { c.receiver[50000] = int32_t(c.N) + 4; c.sender[60000] = -1; });
  add("cross-system", [](Case& c) {
    for (size_t e = 30000; e < c.sender.size(); ++e)
      if (c.system[size_t(c.sender[e])] == 0) {
        c.sender[e] = int32_t(c.N - 1);
        c.receiver[e] = 0;
        break;
      }
  });
  add("atom-before-edge", [](Case& c) { c.sender[10] = -1; c.species[2999] = 5; });
  for (const Case& c : bad) {
    const Case ok = cases[1];
    Built r0;
    std::string ref_err;
    {
      Built r;
      ref_err = build(r, c, kSerial);
      check(!ref_err.empty(), c.name + " accepted by the serial build");
    }
    reference(r0, ok);
    for (int t : threads) {
      omp_set_num_threads(t);
      for (int64_t m : mins) {
        Built b;
        check(build(b, ok, kSerial).empty(), c.name + " valid build");
        const std::string err = build(b, c, m);
        const std::string what = c.name + " t" + std::to_string(t) + " min " + std::to_string(m);
        check(err == ref_err, what + ": '" + err + "' against '" + ref_err + "'");
        same(b, r0, what + " (previous graph kept)");
      }
    }
    std::printf("%s: %s\n", c.name.c_str(), ref_err.c_str());
  }

  // the stable counting sort alone: keys with long runs and empty key ranges
  {
    std::mt19937 rng(11);
    const int64_t n = 200000, K = 5000;
    std::vector<int32_t> key(n);
    for (int64_t i = 0; i < n; ++i) key[i] = int32_t((rng() % 3 == 0) ? 17 : (rng() % 2000) * 2);
    std::vector<int64_t> p0(K + 1), o0(n), p1(K + 1), o1(n);
    std::vector<int32_t> k0(n), k1(n);
    omp_set_num_threads(1);
    turbomace::detail::stable_counting_sort(n, K, key.data(), p0.data(), o0.data(), k0.data(), kSerial);
    for (int t : threads) {
      omp_set_num_threads(t);
      turbomace::detail::stable_counting_sort(n, K, key.data(), p1.data(), o1.data(), k1.data(), 1);
      check(p0 == p1 && o0 == o1 && k0 == k1, "stable_counting_sort t" + std::to_string(t));
    }
    bool ordered = true;
    for (int64_t j = 1; j < n; ++j)
      ordered = ordered && (k0[j - 1] < k0[j] || (k0[j - 1] == k0[j] && o0[j - 1] < o0[j]));
    check(ordered, "stable_counting_sort: sorted and stable");
  }
  if (failures) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("graph build: parallel == serial on %zu graphs\n", cases.size());
  return 0;
}
