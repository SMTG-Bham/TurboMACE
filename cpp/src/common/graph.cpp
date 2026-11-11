// Precision-independent program metadata and deterministic host graph construction.
// Linked privately into each backend module; no dependency on CPU execution.
#include "turbomace/engine.hpp"
#include <algorithm>
#include <limits>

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


void build_graph_host(Graph& g, std::vector<int64_t>& node_perm, std::vector<int64_t>& node_inv,
                      std::vector<int64_t>& edge_perm, int n_elements, int64_t N, int64_t E,
                      int64_t S, const int32_t* species, const int32_t* system,
                      const int32_t* sender, const int32_t* receiver) {
  // A rejected rebuild must leave the previous cached graph and permutations intact.
  const int64_t max_index = std::numeric_limits<int32_t>::max();
  if (N < 0 || N > max_index || E < 0 || E > max_index || S < 0 || S > max_index)
    throw std::runtime_error("graph counts must be nonnegative and fit int32 indices");
  if (N > 0 && S == 0)
    throw std::runtime_error("graph system count must be positive for nonempty positions");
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
    for (int64_t i = 0; i < N; ++i) {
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
  g.unit.resize(3 * E);
}

}  // namespace turbomace
