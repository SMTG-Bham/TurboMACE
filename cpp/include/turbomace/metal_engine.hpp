#pragma once
// Metal backend (Apple GPUs; implementation in cpp/src/metal/). Apple GPUs have no float64, so node
// features, activations and gradients are float32 on the GPU. Geometry, spline-row location, energy sums,
// forces and the virial stay float64 on the host (unified memory: no copies). The interface is the one of
// the CPU Engine: host pointers in, host pointers out.
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "turbomace/engine.hpp"

namespace turbomace {

struct MetalEngineImpl;

// A region of an existing MTLBuffer (for example the storage of a torch MPS tensor): the buffer handle
// as an integer and a byte offset. Nothing is retained beyond the call.
struct MetalBufferRef {
  uintptr_t handle = 0;
  size_t offset = 0;
};

// One batched cell-list search on the GPU (metal_graph.mm). The bin table is built on the host by
// turbomace.neighbors (one turbomace::NlSys row of 240 bytes per system: frame, inverse, bins, reach); the
// assignment to bins, the sort of the atoms by bin, the pair test and the edge arrays run on the GPU, in float32
// (Apple GPUs have no float64). The pair test is the engine's geometry: |pos[r] - pos[s] + n @ cell| < cutoff from
// the float32 positions as given, so a pair within about a float32 rounding of the cutoff may be listed or not
// (every op gives such an edge no weight). Edges are listed receiver by receiver, each receiver's in ascending
// (sender, image shift): deterministic, and independent of the bins, so a list rebuilt at other positions keeps
// the order of the edges both lists contain.
struct MetalNlInput {
  int64_t n_atoms = 0, n_systems = 0, total_bins = 0;
  MetalBufferRef positions;                // float32 [N, 3] in a Metal buffer, or
  const double* positions_host = nullptr;  // float64 [N, 3] on the host (rounded to float32)
  const int32_t* system = nullptr;         // [N] in [0, S), host-visible (unified memory)
  const void* table = nullptr;             // NlSys rows [S]
  double cutoff = 0;
  bool self_interaction = false;
};

struct MetalNlState;

// The search on its own (neighbors.metal_neighbor_list): count() runs it and returns the number of edges,
// then fill() / fill_host() write sender [E], receiver [E] (int32) and the integer image shifts [E, 3] (int32),
// with vec = pos[receiver] - pos[sender] + shift @ cell, receivers in input atom order.
class MetalNeighborSearch {
 public:
  explicit MetalNeighborSearch(int device = 0);
  ~MetalNeighborSearch();
  MetalNeighborSearch(const MetalNeighborSearch&) = delete;
  MetalNeighborSearch& operator=(const MetalNeighborSearch&) = delete;
  int64_t count(const MetalNlInput& in);
  void fill(MetalBufferRef sender, MetalBufferRef receiver, MetalBufferRef shifts);
  void fill_host(int32_t* sender, int32_t* receiver, int32_t* shifts);

 private:
  std::unique_ptr<MetalNlState> st;
};

class MetalEngine {
 public:
  MetalEngine(int n_values, int n_elements, int sh_lmax, double r_max, int device);
  ~MetalEngine();
  MetalEngine(const MetalEngine&) = delete;
  MetalEngine& operator=(const MetalEngine&) = delete;

  void add_op(const std::string& kind, std::vector<int> in, int out, const Params& p);
  // Explicit budgets apply to both table types. Automatic selection gives only quintic the larger limit.
  static int64_t default_quintic_budget();
  void set_options(const Options& o, bool automatic_budget = false);
  void set_present_elements(const std::vector<int32_t>& els);
  double spline_error() const;
  std::vector<std::string> notices() const;  // fallbacks taken (see TurboMACEWarning)
  // inputs for node_input ops, keyed by value id: per-atom rows (user order), or with per_system one row per
  // system that the op gathers to the atoms through the graph's system index (the joint embedding)
  void set_input(int value_id, const std::vector<double>& v, bool per_system = false);
  std::string device_name() const;

  // Long-range (polar) models, as on the CPU Engine: per-system inputs for the next calls (cells [S,3,3],
  // pbc [S,3] as 0/1, total charge [S], spin multiplicity [S], external field [S,3]; null takes the default),
  // the harmonics frame (y, z, x) of mace's PolarMACE, and node values read back after a call (add_output,
  // node_output: out [N, width] or [N, cols.size()], float64, user atom order).
  void set_system_inputs(int64_t S, const double* cells, const double* pbc, const double* charge,
                         const double* spin, const double* field);
  void set_sh_frame(bool yzx);
  void add_output(int value_id);
  // MACEField, as the CPU Engine's: keep the gradient of node value id (MACEField's field input) to the end of
  // a call with forces or the virial; grad_system_sums then writes its rows summed over each system to out
  // [S, width] (float64): dE/dfield. It throws when the last call ran no backward pass.
  void add_grad_output(int value_id);
  void grad_system_sums(int value_id, int64_t n_systems, double* out) const;
  int64_t value_width(int value_id) const;
  void node_output(int value_id, double* out, const std::vector<int>& cols = {}) const;
  int64_t n_nodes() const;  // atoms of the last call
  bool outputs_ready() const;  // the last call completed (node_output can read it)

  // positions [N,3], shifts [E,3] float64; outputs energy [S], forces [N,3], virial [S,3,3]
  // (sym sum vec (x) dE/dvec), node_energy [N] (nullable), all float64 in user atom order.
  void compute(int64_t N, int64_t E, int64_t S, const double* positions, const int32_t* species,
               const int32_t* system, const int32_t* sender, const int32_t* receiver,
               const double* shifts, int64_t nl_version, bool need_forces, bool need_virial,
               double* energy, double* forces, double* virial, double* node_energy);

  // Per-atom virials (as Engine::set_atom_virial_output): while set, every compute() with forces or the virial
  // writes [N][9] (row-major, symmetrised, float64, the caller's atom order) to p: half of each edge's
  // vec (x) dE/dvec to its sender and half to its receiver, so the atoms sum to the virial (with a halo, the ghost
  // rows hold their halves, which LAMMPS sums back to the owners). Formed on the host from the float64 geometry and
  // dE/dvec, as the forces. nullptr: off. Not for polar models.
  void set_atom_virial_output(double* p);
  // The same for compute_device: [N][9] float32 in a Metal buffer (a torch MPS tensor), formed on the GPU from the
  // float32 geometry; an unset handle turns it off.
  void set_atom_virial_output_device(MetalBufferRef r);

  // Domain decomposition (the Metal twin of Engine::set_halo, with the same contract): the graph of compute()
  // holds this rank's owned atoms (the only receivers) and its ghosts; send_off / recv_off are per-peer prefix offsets
  // into send_rows (owned rows each peer needs) and recv_rows (ghost rows each peer owns), rows in input order. Before
  // every interaction layer after the first the engine waits for the GPU, packs those owned rows of the layer's
  // input ([rows][cols] float32, send_off order), calls callback(0, cols, send, recv) to fill the receive buffer with
  // the peers' rows (recv_off order) and writes them into the ghost rows; after that layer's backward it packs the
  // ghost rows' gradients (recv_off order; the ghost rows are then zeroed), calls callback(1, cols, send, recv) and
  // adds the receive buffer (send_off order) to the owned rows, peer by peer. Layers wider than max_cols (0: no
  // limit) go in column chunks. Ghost rows get no energy gradient (callers sum the owned node energies); forces come
  // back on every row, ghosts included. Host buffers: Apple GPUs share memory with the host, so the exchange is
  // host-staged with no copies beyond the pack and unpack. Host-array compute() only (compute_device refuses it).
  // Takes effect from the next compute(); clear_halo() ends it. halo_width(): floats per row of the widest exchanged
  // layer input.
  using HaloFn = std::function<void(int reverse, int64_t cols, const float* send, float* recv)>;
  void set_halo(const std::vector<int64_t>& send_off, const int32_t* send_rows, const std::vector<int64_t>& recv_off,
                const int32_t* recv_rows, int64_t max_cols, HaloFn callback);
  void clear_halo();
  // Polar and MACELES models under a halo (as CudaEngine::set_halo_allreduce): callback(p, n) sums n float64
  // values over the ranks in place (host memory); the rank with first counts the per-k-vector strain terms. Without it
  // a halo refuses these models. Set after set_halo, cleared by clear_halo.
  void set_halo_allreduce(std::function<void(double*, int64_t)> callback, bool first);
  int64_t halo_width() const;

  // Zero-copy entry point: every array is float32 / int32 and lives in a Metal buffer of the engine's
  // device (torch MPS tensors). Geometry, forces and the virial are computed on the GPU in float32 (energy
  // sums are compensated). The caller must have synchronised the producers of the inputs first.
  // positions [N,3], shifts [E,3] f32; species/system [N], sender/receiver [E] i32;
  // energy [S], forces [N,3], virial [S,3,3], node_energy [N] f32 (unset handle = not wanted).
  void compute_device(int64_t N, int64_t E, int64_t S, MetalBufferRef positions, MetalBufferRef species,
                      MetalBufferRef system, MetalBufferRef sender, MetalBufferRef receiver,
                      MetalBufferRef shifts, int64_t nl_version, bool need_forces, bool need_virial,
                      MetalBufferRef energy, MetalBufferRef forces, MetalBufferRef virial,
                      MetalBufferRef node_energy);

  // Engine-owned graph (as CUDA's prepare_graph): later compute / compute_device calls with
  // nl_version == version (and the same atom and system counts) may pass no sender, receiver and shifts; the
  // engine forms each edge's shift from its integer image indices and the cells of set_cells. Arrays are
  // host-visible (host memory, or the contents of a Metal buffer: contents()). prepare_graph sorts the given
  // edges on the host; prepare_graph_search runs the cell-list search on the GPU in the engine's node order and
  // builds the graph there (no edge arrays leave the GPU; returns the edge count). An explicit edge list in a
  // later call drops the ownership.
  void prepare_graph(int64_t N, int64_t E, int64_t S, const int32_t* species, const int32_t* system,
                     const int32_t* sender, const int32_t* receiver, const int32_t* image_shifts, int64_t version);
  int64_t prepare_graph_search(const MetalNlInput& in, const int32_t* species, int64_t version);
  // cells [S, 3, 3] (row vectors) of the next calls on the owned graph: float64 on the host or float32
  void set_cells(int64_t S, const double* cells);
  void set_cells_f32(int64_t S, const float* cells);
  bool owns_graph(int64_t version) const;
  void release_graph();
  // Per-call buffers (as Engine::release_workspace / memory_report): release_workspace frees the values and
  // their gradients, the edge MLP's and the exact radial's scratch, the edge locations, the geometry and force
  // buffers of the resident path, the per-edge dE/dh rows, the halo staging buffers and the cached MPS matrices
  // (which hold those buffers); the next call reallocates them. Weights, spline tables, compiled kernels and the
  // graph (also an engine-owned one) are kept. Waits for submitted GPU work first. memory_report gives bytes by
  // category (node_values, edge_values, gradients, values_allocated, graph, edge_geometry, op_workspaces, halo,
  // inputs, spline_tables) plus one "value <id> <op>" entry per allocated value and n_nodes / n_edges.
  // "radial <id> <mode>" breaks down spline_tables. spline_tables_peak includes overlapping buffers
  // at the last preparation. Neither coefficient count includes scratch, grid metadata or allocator overhead.
  void release_workspace();
  std::map<std::string, int64_t> memory_report() const;
  // Test hook: a GEMM whose result covers a 2 GiB-aligned GPU address (see MetalEngineImpl::kMpsBoundary)
  // with the result guard off, on near the boundaries (the default) and on for every GEMM: nonfinite values and the
  // largest difference from a plain kernel, relative to its largest value; found = 0 when no such buffer was found.
  std::map<std::string, double> mps_boundary_selftest();
  // host address of a buffer region of at least `bytes`: in place in a shared buffer (Apple GPUs share memory with
  // the host), else a copy in `keep` (a private buffer: torch MPS tensors under PyTorch 2.8); null for no buffer
  static const void* contents(MetalBufferRef r, size_t bytes, std::vector<char>& keep);

  static std::vector<std::string> list_devices();

 private:
  std::unique_ptr<MetalEngineImpl> impl;
};

}  // namespace turbomace
