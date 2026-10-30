#include "turbomace/engine.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>

#include "turbomace/env.hpp"
#include "turbomace/math/sph_harm_gen.hpp"
#include "turbomace/parallel.hpp"

namespace turbomace {

#ifndef TM_CPU_F32  // type-independent definitions are compiled once, with the float64 engine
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

#endif  // !TM_CPU_F32

TM_PREC_BEGIN
Engine::Engine(int n_values, int n_elements_, int sh_lmax_, double r_max_)
    : sh_lmax(sh_lmax_), r_max(r_max_), n_elements(n_elements_), values(n_values) {
  if (sh_lmax > sph::kMaxL) throw std::runtime_error("sh_lmax above generated maximum");
  Y_id = 0;
  r_id = 1;
  E_id = 2;
  values[Y_id].kind = Kind::Edge;
  values[Y_id].cols = int64_t(sh_lmax + 1) * (sh_lmax + 1);
  values[Y_id].needs_grad = true;
  values[r_id].kind = Kind::Edge;
  values[r_id].cols = 1;
  values[r_id].needs_grad = true;
}

void Engine::add_op(const std::string& kind, std::vector<int> in, int out, const Params& p) {
  auto op = make_op(kind, std::move(in), out, p);
  op->declare(*this);
  bool ng = false;
  for (int i : op->in) ng = ng || values.at(i).needs_grad;
  values.at(op->out).needs_grad = values.at(op->out).needs_grad || ng;
  ops.push_back(std::move(op));
  prepared = false;
}

void Engine::set_present_elements(const std::vector<int32_t>& els) {
  std::vector<int32_t> sorted = els;
  std::sort(sorted.begin(), sorted.end());
  if (prepared && sorted == present) return;  // same set: keep the spline tables
  present = std::move(sorted);
  prepared = false;
}

#ifndef TM_CPU_F32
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
#endif  // !TM_CPU_F32

void Engine::build_graph(int64_t N, int64_t E, int64_t S, const int32_t* species,
                         const int32_t* system, const int32_t* sender,
                         const int32_t* receiver) {
  build_graph_host(g, node_perm, node_inv, edge_perm, n_elements, N, E, S, species, system,
                   sender, receiver);
}

void Engine::compute(int64_t N, int64_t E, int64_t S, const double* positions,
                     const int32_t* species, const int32_t* system, const int32_t* sender,
                     const int32_t* receiver, const double* shifts, int64_t nl_version,
                     bool need_forces, bool need_virial, double* energy, double* forces,
                     double* virial, double* node_energy) {
  const bool rebuild = nl_version < 0 || nl_version != graph_version || N != g.N || E != g.E ||
                       S != g.S;
  if (rebuild) {
    build_graph(N, E, S, species, system, sender, receiver);
    graph_version = nl_version;
  }
  // present elements: requested set, extended by anything in this graph
  {
    std::vector<int32_t> need = present;
    for (int e = 0; e < n_elements; ++e)
      if (g.elem_ptr[e + 1] > g.elem_ptr[e] &&
          !std::binary_search(present.begin(), present.end(), e))
        need.push_back(e);
    if (need.size() != present.size()) {
      std::sort(need.begin(), need.end());
      present = need;
      prepared = false;
    }
  }
  if (!prepared) {
    last_spline_error = 0.0;
    for (auto& op : ops) op->prepare(*this, g);
    prepared = true;
  }

  // ------------------------------------------------------------ geometry
  {
    const double* pos = positions;
    // Isolated atoms do not appear in the edge loop, but must still have finite positions.
    for (int64_t i = 0; i < N; ++i)
      for (int k = 0; k < 3; ++k)
        if (!std::isfinite(pos[3 * i + k]))
          throw std::runtime_error("geometry: nonfinite position for atom " + std::to_string(i));
    int64_t bad_edge = E;
    const bool need_inverse_feature = (need_forces || need_virial) && values[E_id].needs_grad;
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static) reduction(min : bad_edge)
#endif
    for (int64_t e = 0; e < E; ++e) {
      const int64_t ue = edge_perm[e];
      const int64_t s = node_perm[g.sender[e]], r = node_perm[g.receiver[e]];
      double v[3];
      bool finite = true;
      for (int k = 0; k < 3; ++k) {
        v[k] = pos[3 * r + k] - pos[3 * s + k] + shifts[3 * ue + k];
        finite = finite && std::isfinite(shifts[3 * ue + k]) && std::isfinite(v[k]);
      }
      const double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      if (!finite || !std::isfinite(r2) || r2 == 0) {
        bad_edge = std::min(bad_edge, e);
        continue;
      }
      const double len = std::sqrt(r2);
      const double inv = 1.0 / len;
      if (need_inverse_feature && !std::isfinite(real(inv))) {
        bad_edge = std::min(bad_edge, e);
        continue;
      }
      for (int k = 0; k < 3; ++k) {
        g.vec[3 * e + k] = v[k];
        g.unit[3 * e + k] = v[k] * inv;
      }
      g.r[e] = len;
    }
    if (bad_edge != E) {
      const int64_t ue = edge_perm[bad_edge];
      const int64_t s = node_perm[g.sender[bad_edge]], r = node_perm[g.receiver[bad_edge]];
      double v[3];
      for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(shifts[3 * ue + k]))
          throw std::runtime_error("geometry: nonfinite shift for edge " + std::to_string(ue));
        v[k] = pos[3 * r + k] - pos[3 * s + k] + shifts[3 * ue + k];
        if (!std::isfinite(v[k]))
          throw std::runtime_error("geometry: nonfinite displacement for edge " + std::to_string(ue));
      }
      if (v[0] == 0 && v[1] == 0 && v[2] == 0)
        throw std::runtime_error("geometry: coincident atoms " + std::to_string(s) + " and " +
                                 std::to_string(r) + " on edge " + std::to_string(ue));
      const double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      if (r2 == 0 || (std::isfinite(r2) && need_inverse_feature &&
                      !std::isfinite(real(1.0 / std::sqrt(r2)))))
        throw std::runtime_error("geometry: edge " + std::to_string(ue) +
                                 " distance is too small to evaluate safely");
      throw std::runtime_error("geometry: nonfinite squared distance for edge " + std::to_string(ue));
    }
  }
  for (auto& v : values) {
    if (v.kind == Kind::Edge) v.data.resize(size_t(E * v.cols));
    else v.data.resize(size_t(N * v.width()));
  }
  {
    Value& Y = values[Y_id];
    const int64_t nY = Y.cols;
    TM_PARALLEL_FOR
    for (int64_t e = 0; e < E; ++e)
      sph::eval<real>(sh_lmax, real(g.unit[3 * e]), real(g.unit[3 * e + 1]),
                      real(g.unit[3 * e + 2]), Y.data.data() + e * nY);
    std::copy(g.r.begin(), g.r.end(), values[r_id].data.begin());
  }

  // ------------------------------------------------------------ forward
  static const bool prof = env_flag("TM_PROFILE");
  auto now = [] { return std::chrono::steady_clock::now(); };
  for (auto& op : ops) {
    auto t0 = now();
    op->forward(*this, g);
    if (prof)
      fprintf(stderr, "fwd %-12s %8.3f ms\n", op->name().c_str(),
              std::chrono::duration<double, std::milli>(now() - t0).count());
  }

  std::fill(energy, energy + S, 0.0);
  for (int64_t j = 0; j < N; ++j) energy[g.system[j]] += final_node_energy[j];
  if (node_energy)
    for (int64_t j = 0; j < N; ++j) node_energy[node_perm[j]] = final_node_energy[j];
  if (!need_forces && !need_virial) return;

  // ------------------------------------------------------------ backward
  for (auto& v : values) {
    if (!v.needs_grad) continue;
    v.grad.resize(v.data.size());
    real* gp = v.grad.data();
    const int64_t n = int64_t(v.grad.size()), blk = int64_t(1) << 16;
    const int64_t nblk = (n + blk - 1) / blk;
    TM_PARALLEL_FOR  // gradient buffers are tens of MB: zero them with all threads
    for (int64_t c = 0; c < nblk; ++c) std::fill(gp + c * blk, gp + std::min(n, (c + 1) * blk), real(0));
  }
  if (!values[E_id].needs_grad) {  // energy independent of positions
    if (forces) std::fill(forces, forces + 3 * N, 0.0);
    if (virial) std::fill(virial, virial + 9 * S, 0.0);
    return;
  }
  std::fill(values[E_id].grad.begin(), values[E_id].grad.end(), real(1));
  for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
    bool any = false;
    for (int i : (*it)->in) any = any || values[i].needs_grad;
    if (any) {
      auto t0 = now();
      (*it)->backward(*this, g);
      if (prof)
        fprintf(stderr, "bwd %-12s %8.3f ms\n", (*it)->name().c_str(),
                std::chrono::duration<double, std::milli>(now() - t0).count());
    }
  }

  // dE/dvec per edge from dE/dY and dE/dr
  g_vec.resize(3 * E);
  {
    const Value& Y = values[Y_id];
    const int64_t nY = Y.cols;
    const real* gY = Y.grad.data();
    const real* gr = values[r_id].grad.data();
    TM_PARALLEL_FOR
    for (int64_t e = 0; e < E; ++e) {
      real Yb[(sph::kMaxL + 1) * (sph::kMaxL + 1)];
      real G[3 * (sph::kMaxL + 1) * (sph::kMaxL + 1)];
      const double r = g.r[e];
      double out[3] = {0, 0, 0};  // accumulate dE/dvec in float64
      if (r > 0) {
        sph::eval_grad<real>(sh_lmax, real(g.unit[3 * e]), real(g.unit[3 * e + 1]),
                             real(g.unit[3 * e + 2]), real(1.0 / r), Yb, G);
        for (int64_t k = 0; k < nY; ++k) {
          const double w = gY[e * nY + k];
          out[0] += w * G[3 * k];
          out[1] += w * G[3 * k + 1];
          out[2] += w * G[3 * k + 2];
        }
        for (int k = 0; k < 3; ++k) out[k] += double(gr[e]) * g.unit[3 * e + k];
      }
      for (int k = 0; k < 3; ++k) g_vec[3 * e + k] = out[k];
    }
  }
  if (need_forces && forces) {
    TM_PARALLEL_FOR
    for (int64_t j = 0; j < N; ++j) {
      double f[3] = {0, 0, 0};
      for (int64_t e = g.row_ptr[j]; e < g.row_ptr[j + 1]; ++e)
        for (int k = 0; k < 3; ++k) f[k] -= g_vec[3 * e + k];
      for (int64_t q = g.send_ptr[j]; q < g.send_ptr[j + 1]; ++q) {
        const int64_t e = g.send_edges[q];
        for (int k = 0; k < 3; ++k) f[k] += g_vec[3 * e + k];
      }
      const int64_t u = node_perm[j];
      for (int k = 0; k < 3; ++k) forces[3 * u + k] = f[k];
    }
  }
  if (need_virial && virial) {
    // deterministic: fixed static chunks, partials summed in chunk order
    const int64_t nchunk = std::max<int64_t>(1, std::min<int64_t>(64, E / 4096));
    std::vector<double> part(size_t(nchunk * S * 9), 0.0);
    TM_PARALLEL_FOR
    for (int64_t c = 0; c < nchunk; ++c) {
      const int64_t e0 = E * c / nchunk, e1 = E * (c + 1) / nchunk;
      double* P = part.data() + c * S * 9;
      for (int64_t e = e0; e < e1; ++e) {
        double* W = P + 9 * g.system[g.receiver[e]];
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) W[3 * a + b] += g.vec[3 * e + a] * g_vec[3 * e + b];
      }
    }
    std::fill(virial, virial + 9 * S, 0.0);
    for (int64_t c = 0; c < nchunk; ++c)
      for (int64_t s = 0; s < S; ++s)
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) {
            const double* W = part.data() + (c * S + s) * 9;
            virial[9 * s + 3 * a + b] += 0.5 * (W[3 * a + b] + W[3 * b + a]);
          }
  }
}
TM_PREC_END

}  // namespace turbomace
