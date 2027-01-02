// Precision-independent program metadata and deterministic host graph construction.
// Linked privately into each backend module; no dependency on CPU execution.
#include "turbomace/engine.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>

#include "../graph_build.hpp"
#ifdef TURBOMACE_OPENMP
#include <omp.h>
#endif

namespace turbomace {

Irreps Irreps::from(const std::vector<int64_t>& flat) {
  Irreps ir;
  for (size_t i = 0; i + 2 < flat.size(); i += 3) {
    Block b{int(flat[i]), int(flat[i + 1]), int(flat[i + 2]), ir.dim};
    ir.dim += int64_t(2 * b.l + 1) * b.mul;
    ir.b.push_back(b);
  }
  return ir;
}

void node_columns(const Irreps* ir, int64_t width, int64_t N, const std::vector<int>& cols,
                  std::vector<int64_t>& base, std::vector<int64_t>& stride) {
  base.clear();
  stride.clear();
  const size_t nc = cols.empty() ? size_t(width) : cols.size();
  for (size_t c = 0; c < nc; ++c) {
    const int64_t k = cols.empty() ? int64_t(c) : cols[c];
    if (k < 0 || k >= width) throw std::invalid_argument("node_output: column " + std::to_string(k) + " out of range");
    if (!ir) {  // [N, width] rows
      base.push_back(k);
      stride.push_back(width);
      continue;
    }
    for (const auto& B : ir->b) {  // block-major: block B is [N, mul (2l+1)] at N * B.off
      const int64_t bw = int64_t(2 * B.l + 1) * B.mul;
      if (k >= B.off && k < B.off + bw) {
        base.push_back(N * B.off + (k - B.off));
        stride.push_back(bw);
        break;
      }
    }
  }
}

const std::vector<int64_t>& Params::ints(const std::string& k) const {
  auto it = I.find(k);
  if (it == I.end()) throw std::runtime_error("missing int param '" + k + "'");
  return it->second;
}
const std::vector<double>& Params::reals(const std::string& k) const {
  auto it = F.find(k);
  if (it == F.end()) throw std::runtime_error("missing real param '" + k + "'");
  return it->second;
}


namespace detail {

int64_t parallel_graph_min() {
  const char* v = std::getenv("TM_PARALLEL_GRAPH");
  if (!v || !*v) return kParallelGraphMin;
  char* end = nullptr;
  const long long x = std::strtoll(v, &end, 10);
  if (end == v || x < 0) return kParallelGraphMin;
  return x == 0 ? std::numeric_limits<int64_t>::max() : int64_t(x);
}

bool parallel_pass(int64_t n, int64_t min_parallel) {
#ifdef TURBOMACE_OPENMP
  return n >= min_parallel && omp_get_max_threads() > 1;
#else
  (void)n;
  (void)min_parallel;
  return false;
#endif
}

void stable_counting_sort(int64_t n, int64_t K, const int32_t* key, int64_t* ptr, int64_t* out, int32_t* out_key,
                          int64_t min_parallel) {
  if (K <= 0 || !parallel_pass(n, min_parallel)) {
    std::fill(ptr, ptr + K + 1, int64_t(0));
    for (int64_t i = 0; i < n; ++i) ptr[key[i] + 1]++;
    for (int64_t k = 0; k < K; ++k) ptr[k + 1] += ptr[k];
    std::vector<int64_t> cur(ptr, ptr + K);
    for (int64_t i = 0; i < n; ++i) {
      const int64_t j = cur[size_t(key[i])]++;
      out[j] = i;
      if (out_key) out_key[j] = key[i];
    }
    return;
  }
#ifdef TURBOMACE_OPENMP
  // 16 items for each of the C B counters: one thread sums them, which took longer than the sort with 112 threads
  const int64_t T = std::min<int64_t>(omp_get_max_threads(), std::max<int64_t>(1, int64_t(std::sqrt(double(n) / 128.))));
#else
  const int64_t T = 1;
#endif
  // C item chunks (static, in item order) and B buckets of contiguous key ranges; key k is in bucket k B / K
  const int64_t C = T, B = std::min<int64_t>(K, 8 * T);
  auto first_key = [&](int64_t b) { return (b * K + B - 1) / B; };
  std::vector<int64_t> cnt(size_t(C * B), 0);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t c = 0; c < C; ++c) {
    int64_t* h = cnt.data() + c * B;
    for (int64_t i = n * c / C, i1 = n * (c + 1) / C; i < i1; ++i) h[int64_t(key[i]) * B / K]++;
  }
  // bucket-major output offsets, chunk order within a bucket: the scatter below is stable
  std::vector<int64_t> bstart(size_t(B + 1));
  int64_t run = 0;
  for (int64_t b = 0; b < B; ++b) {
    bstart[size_t(b)] = run;
    for (int64_t c = 0; c < C; ++c) {
      const int64_t v = cnt[size_t(c * B + b)];
      cnt[size_t(c * B + b)] = run;
      run += v;
    }
  }
  bstart[size_t(B)] = run;
  std::unique_ptr<int32_t[]> ti(new int32_t[size_t(n)]), tk(new int32_t[size_t(n)]);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t c = 0; c < C; ++c) {
    int64_t* o = cnt.data() + c * B;
    for (int64_t i = n * c / C, i1 = n * (c + 1) / C; i < i1; ++i) {
      const int32_t k = key[i];
      const int64_t j = o[int64_t(k) * B / K]++;
      ti[size_t(j)] = int32_t(i);
      tk[size_t(j)] = k;
    }
  }
  // each bucket: a serial stable counting sort of its keys into its own output range
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int64_t b = 0; b < B; ++b) {
    const int64_t k0 = first_key(b), k1 = first_key(b + 1), s = bstart[size_t(b)], e = bstart[size_t(b + 1)];
    std::vector<int64_t> cur(size_t(k1 - k0 + 1), 0);
    for (int64_t j = s; j < e; ++j) cur[size_t(tk[size_t(j)] - k0 + 1)]++;
    cur[0] = s;
    for (int64_t q = 0; q < k1 - k0; ++q) {
      cur[size_t(q + 1)] += cur[size_t(q)];
      ptr[k0 + q] = cur[size_t(q)];
    }
    for (int64_t j = s; j < e; ++j) {
      const int32_t k = tk[size_t(j)];
      const int64_t p = cur[size_t(k - k0)]++;
      out[p] = ti[size_t(j)];
      if (out_key) out_key[p] = k;
    }
  }
  ptr[K] = n;
}

}  // namespace detail

namespace {

// The serial build (TM_PARALLEL_GRAPH=0, and graphs below the parallel minimum); the counts are
// checked by the caller.
void build_graph_serial(Graph& g, std::vector<int64_t>& node_perm, std::vector<int64_t>& node_inv,
                        std::vector<int64_t>& edge_perm, int n_elements, int64_t N, int64_t E,
                        int64_t S, const int32_t* species, const int32_t* system,
                        const int32_t* sender, const int32_t* receiver, const int64_t* order) {
  for (int64_t i = 0; i < N; ++i) {
    if (species[i] < 0 || species[i] >= n_elements)
      throw std::runtime_error("species index out of range for atom " + std::to_string(i));
    if (system[i] < 0 || system[i] >= S)
      throw std::runtime_error("system index out of range for atom " + std::to_string(i));
  }
  for (int64_t e = 0; e < E; ++e) {
    if (sender[e] < 0 || sender[e] >= N)
      throw std::runtime_error("sender index out of range for edge " + std::to_string(e));
    if (receiver[e] < 0 || receiver[e] >= N)
      throw std::runtime_error("receiver index out of range for edge " + std::to_string(e));
    if (system[sender[e]] != system[receiver[e]])
      throw std::runtime_error("edge " + std::to_string(e) + " connects different systems");
  }
  g.N = N;
  g.E = E;
  g.S = S;
  g.n_el = n_elements;
  // nodes: stable counting sort by species
  g.elem_ptr.assign(n_elements + 1, 0);
  for (int64_t i = 0; i < N; ++i) {
    g.elem_ptr[species[i] + 1]++;
  }
  for (int e = 0; e < n_elements; ++e) g.elem_ptr[e + 1] += g.elem_ptr[e];
  node_perm.resize(N);
  node_inv.resize(N);
  {
    std::vector<int64_t> cur(g.elem_ptr.begin(), g.elem_ptr.end() - 1);
    for (int64_t k = 0; k < N; ++k) {
      const int64_t i = order ? order[k] : k;
      int64_t j = cur[species[i]]++;
      node_perm[j] = i;
      node_inv[i] = j;
    }
  }
  g.species.resize(N);
  g.system.resize(N);
  for (int64_t j = 0; j < N; ++j) {
    g.species[j] = species[node_perm[j]];
    g.system[j] = system[node_perm[j]];
  }
  g.NA = N;
  // edges: stable counting sort by (internal) receiver
  g.row_ptr.assign(N + 1, 0);
  for (int64_t e = 0; e < E; ++e) g.row_ptr[node_inv[receiver[e]] + 1]++;
  for (int64_t i = 0; i < N; ++i) g.row_ptr[i + 1] += g.row_ptr[i];
  edge_perm.resize(E);
  g.sender.resize(E);
  g.receiver.resize(E);
  {
    std::vector<int64_t> cur(g.row_ptr.begin(), g.row_ptr.end() - 1);
    for (int64_t e = 0; e < E; ++e) {
      int64_t r = node_inv[receiver[e]];
      int64_t k = cur[r]++;
      edge_perm[k] = e;
      g.receiver[k] = int32_t(r);
      g.sender[k] = int32_t(node_inv[sender[e]]);
    }
  }
  // transpose CSR (edges grouped by sender, ascending internal edge id)
  g.send_ptr.assign(N + 1, 0);
  for (int64_t e = 0; e < E; ++e) g.send_ptr[g.sender[e] + 1]++;
  for (int64_t i = 0; i < N; ++i) g.send_ptr[i + 1] += g.send_ptr[i];
  g.send_edges.resize(E);
  {
    std::vector<int64_t> cur(g.send_ptr.begin(), g.send_ptr.end() - 1);
    for (int64_t e = 0; e < E; ++e) g.send_edges[cur[g.sender[e]]++] = e;
  }
  g.vec.resize(3 * E);
  g.r.resize(E);
}

// The same arrays as build_graph_serial, with the O(N) and O(E) passes on all threads. Validation is a
// min-reduction of the first offending atom or edge, then the serial checks of that one: the same error.
void build_graph_parallel(Graph& g, std::vector<int64_t>& node_perm, std::vector<int64_t>& node_inv,
                          std::vector<int64_t>& edge_perm, int n_elements, int64_t N, int64_t E, int64_t S,
                          const int32_t* species, const int32_t* system, const int32_t* sender,
                          const int32_t* receiver, int64_t min_parallel, const int64_t* order) {
  [[maybe_unused]] const bool par_n = detail::parallel_pass(N, min_parallel);
  [[maybe_unused]] const bool par_e = detail::parallel_pass(E, min_parallel);
  int64_t bad = N;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) reduction(min : bad) if (par_n)
#endif
  for (int64_t i = 0; i < N; ++i)
    if (species[i] < 0 || species[i] >= n_elements || system[i] < 0 || system[i] >= S) bad = std::min(bad, i);
  if (bad < N) {
    if (species[bad] < 0 || species[bad] >= n_elements)
      throw std::runtime_error("species index out of range for atom " + std::to_string(bad));
    throw std::runtime_error("system index out of range for atom " + std::to_string(bad));
  }
  bad = E;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) reduction(min : bad) if (par_e)
#endif
  for (int64_t e = 0; e < E; ++e)
    if (sender[e] < 0 || sender[e] >= N || receiver[e] < 0 || receiver[e] >= N ||
        system[sender[e]] != system[receiver[e]])
      bad = std::min(bad, e);
  if (bad < E) {
    const int64_t e = bad;
    if (sender[e] < 0 || sender[e] >= N)
      throw std::runtime_error("sender index out of range for edge " + std::to_string(e));
    if (receiver[e] < 0 || receiver[e] >= N)
      throw std::runtime_error("receiver index out of range for edge " + std::to_string(e));
    throw std::runtime_error("edge " + std::to_string(e) + " connects different systems");
  }
  g.N = N;
  g.E = E;
  g.S = S;
  g.n_el = n_elements;
  // nodes: stable counting sort by species (the sorted keys are the internal species)
  g.elem_ptr.resize(size_t(n_elements) + 1);
  node_perm.resize(N);
  node_inv.resize(N);
  g.species.resize(N);
  g.system.resize(N);
  if (order) {  // the atoms visited in `order`: sort positions k by species[order[k]], then map back
    std::vector<int32_t> sp(static_cast<size_t>(N));
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (par_n)
#endif
    for (int64_t k = 0; k < N; ++k) sp[size_t(k)] = species[order[k]];
    detail::stable_counting_sort(N, n_elements, sp.data(), g.elem_ptr.data(), node_perm.data(), g.species.data(),
                                 min_parallel);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (par_n)
#endif
    for (int64_t j = 0; j < N; ++j) node_perm[size_t(j)] = order[node_perm[size_t(j)]];
  } else {
    detail::stable_counting_sort(N, n_elements, species, g.elem_ptr.data(), node_perm.data(), g.species.data(),
                                 min_parallel);
  }
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (par_n)
#endif
  for (int64_t j = 0; j < N; ++j) {
    const int64_t i = node_perm[size_t(j)];
    node_inv[size_t(i)] = j;
    g.system[size_t(j)] = system[i];
  }
  g.NA = N;
  // edges: stable counting sort by internal receiver
  std::unique_ptr<int32_t[]> key(new int32_t[size_t(E)]);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (par_e)
#endif
  for (int64_t e = 0; e < E; ++e) key[size_t(e)] = int32_t(node_inv[size_t(receiver[e])]);
  g.row_ptr.resize(size_t(N) + 1);
  edge_perm.resize(E);
  g.sender.resize(E);
  g.receiver.resize(E);
  detail::stable_counting_sort(E, N, key.get(), g.row_ptr.data(), edge_perm.data(), g.receiver.data(),
                               min_parallel);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) if (par_e)
#endif
  for (int64_t k = 0; k < E; ++k) g.sender[size_t(k)] = int32_t(node_inv[size_t(sender[edge_perm[size_t(k)]])]);
  // transpose CSR (edges grouped by sender, ascending internal edge id)
  g.send_ptr.resize(size_t(N) + 1);
  g.send_edges.resize(E);
  detail::stable_counting_sort(E, N, g.sender.data(), g.send_ptr.data(), g.send_edges.data(), nullptr,
                               min_parallel);
  g.vec.resize(3 * E);
  g.r.resize(E);
}

}  // namespace

namespace detail {

void build_graph_host_min(Graph& g, std::vector<int64_t>& node_perm, std::vector<int64_t>& node_inv,
                          std::vector<int64_t>& edge_perm, int n_elements, int64_t N, int64_t E, int64_t S,
                          const int32_t* species, const int32_t* system, const int32_t* sender,
                          const int32_t* receiver, int64_t min_parallel, const int64_t* order) {
  // A rejected rebuild must leave the previous cached graph and permutations intact.
  const int64_t max_index = std::numeric_limits<int32_t>::max();
  if (N < 0 || N > max_index || E < 0 || E > max_index || S < 0 || S > max_index)
    throw std::runtime_error("graph counts must be nonnegative and fit int32 indices");
  if (N > 0 && S == 0)
    throw std::runtime_error("graph system count must be positive for nonempty positions");
  if (parallel_pass(N, min_parallel) || parallel_pass(E, min_parallel))
    build_graph_parallel(g, node_perm, node_inv, edge_perm, n_elements, N, E, S, species, system, sender, receiver,
                         min_parallel, order);
  else
    build_graph_serial(g, node_perm, node_inv, edge_perm, n_elements, N, E, S, species, system, sender, receiver,
                       order);
}

}  // namespace detail

void build_graph_host(Graph& g, std::vector<int64_t>& node_perm, std::vector<int64_t>& node_inv,
                      std::vector<int64_t>& edge_perm, int n_elements, int64_t N, int64_t E,
                      int64_t S, const int32_t* species, const int32_t* system,
                      const int32_t* sender, const int32_t* receiver, const int64_t* order) {
  detail::build_graph_host_min(g, node_perm, node_inv, edge_perm, n_elements, N, E, S, species, system, sender,
                               receiver, detail::parallel_graph_min(), order);
  static std::atomic<uint64_t> graphs{0};
  g.built = ++graphs;
}

std::vector<int64_t> morton_order(int64_t N, const int32_t* system, const double* pos) {
  std::vector<int64_t> order;
  if (N <= 0 || !pos) return order;
  double lo[3], hi[3];
  for (int a = 0; a < 3; ++a) {
    lo[a] = std::numeric_limits<double>::infinity();
    hi[a] = -std::numeric_limits<double>::infinity();
  }
  for (int64_t i = 0; i < N; ++i)
    for (int a = 0; a < 3; ++a) {
      const double x = pos[3 * i + a];
      if (std::isfinite(x)) {
        lo[a] = std::min(lo[a], x);
        hi[a] = std::max(hi[a], x);
      }
    }
  auto spread10 = [](uint64_t x) {  // 10 bits to every third bit
    x &= 0x3ff;
    x = (x | (x << 16)) & 0x030000FF;
    x = (x | (x << 8)) & 0x0300F00F;
    x = (x | (x << 4)) & 0x030C30C3;
    return (x | (x << 2)) & 0x09249249;
  };
  std::vector<std::pair<uint64_t, int64_t>> key(static_cast<size_t>(N));
  for (int64_t i = 0; i < N; ++i) {
    uint64_t m = 0;
    for (int a = 0; a < 3; ++a) {
      const double ext = hi[a] - lo[a], x = pos[3 * i + a];
      double q = ext > 0 && std::isfinite(x) ? (x - lo[a]) / ext * 1024.0 : 0.0;
      q = std::min(std::max(q, 0.0), 1023.0);
      m |= spread10(uint64_t(q)) << a;
    }
    key[size_t(i)] = {(uint64_t(uint32_t(system[i])) << 30) | m, i};
  }
  std::sort(key.begin(), key.end());  // (key, index): ties keep the input order
  order.resize(size_t(N));
  for (int64_t k = 0; k < N; ++k) order[size_t(k)] = key[size_t(k)].second;
  return order;
}

void build_graph_host_split(Graph& g, std::vector<int64_t>& node_perm, std::vector<int64_t>& node_inv,
                            std::vector<int64_t>& edge_perm, int n_elements, int n_classes, int64_t N, int64_t E,
                            int64_t S, const int32_t* key, const int32_t* system, const int32_t* sender,
                            const int32_t* receiver) {
  build_graph_host(g, node_perm, node_inv, edge_perm, n_classes * n_elements, N, E, S, key, system, sender, receiver);
  if (n_classes == 1) return;
  for (auto& v : g.species) v %= n_elements;
  g.n_el = n_elements;
}

}  // namespace turbomace
