#pragma once
// CUDA backend (plain C++ interface; implementation in cpp/src/cuda/).
// All array arguments of compute() are *device* pointers on the given stream.
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "turbomace/engine.hpp"

namespace turbomace {

namespace d64 {
struct CudaEngineImpl;
}
namespace f32 {
struct CudaEngineImpl;
}

// The engine's interface, one class template for both feature precisions (Impl: d64:: or f32::CudaEngineImpl). The
// members are defined in cpp/src/cuda (cuda_engine.cu, cuda_graph.cu) and explicitly instantiated there once per
// precision: the float64 units for CudaEngine, the *_f32 units for CudaEngineF32 (declared extern below).
template <class Impl>
class CudaEngineT {
 public:
  CudaEngineT(int n_values, int n_elements, int sh_lmax, double r_max, int device);
  ~CudaEngineT();
  CudaEngineT(const CudaEngineT&) = delete;
  CudaEngineT& operator=(const CudaEngineT&) = delete;

  void add_op(const std::string& kind, std::vector<int> in, int out, const Params& p);
  void set_options(const Options& o);
  void set_present_elements(const std::vector<int32_t>& els);
  void prepare();  // per-element preparation now instead of in the first compute
  double spline_error() const;
  std::vector<std::string> notices() const;  // fallbacks taken (see TurboMACEWarning)
  // device bytes by category (edge/node values, graph, geometry, workspaces, device used/total) and
  // per value ("value <id> <producing op>"); host only, does not synchronize
  std::map<std::string, int64_t> memory_report() const;
  // Recompute each interaction layer's internals before its backward instead of keeping them (less
  // device memory, part of a forward pass more work). Off by default.
  void set_checkpointing(bool on);
  bool checkpointing() const;
  // Untiled runs with gradients: -1 checkpoint (as set_checkpointing) for a call whose untiled plan does not fit in
  // device memory (default), 0 never, 1 always. Results are those of checkpointing (W1). checkpoint_active: what
  // the last call did.
  void set_auto_checkpoint(int mode);
  int auto_checkpoint() const;
  bool checkpoint_active() const;
  // Tiled runs with gradients: -1 move the tiled layers' conv inputs to pinned host memory for their backward
  // pass only when no tile size fits in device memory without it (default), 0 never, 1 always. Same results.
  // host_offload_active: what the last call did.
  void set_host_offload(int mode);
  int host_offload() const;
  bool host_offload_active() const;
  // A call on one structure whose tiles would take the automatic host offload throws OutOfMemory instead: its caller
  // cuts the structure into host tiles. Off by default.
  void set_refuse_offload(bool on);
  bool refuse_offload() const;
  // Domain halo (set_halo): overlap each layer's halo exchange with the work that does not need the ghost rows.
  // -1 (default) and 0 off, 1 overlap, 2 the overlap's node order and tiles without it (A/B, bit-identical to 1).
  // TM_HALO_OVERLAP, when set, overrides it. With 1 the exchange callback runs on a thread of its own while the engine
  // queues the interior work, so a callback that may not run off the calling thread (MPI without
  // MPI_THREAD_MULTIPLE, as in LAMMPS) needs the default. DomainSystem sets 1.
  void set_halo_overlap(int mode);
  int halo_overlap() const;
  // Conv sender pass from per-edge dE/dH rows (TM_CONV_GHBUF, the initial value): -1 when the rows fit in device
  // memory (default), 0 never (the sender kernels; less memory, slower), 1 always. Set it before the first call: the
  // receiver variant that writes the rows is compiled only while this is not 0. conv_ghbuf_active: what the last
  // call did.
  void set_conv_ghbuf(int mode);
  int conv_ghbuf() const;
  bool conv_ghbuf_active() const;
  // Run interaction layers over tiles of this many receivers (0: off, the default): only each layer's
  // inputs and outputs stay graph-sized. Deterministic; not bit-identical to the untiled path.
  void set_tile_rows(int64_t rows);
  int64_t tile_rows() const;
  // With tile_rows 0: tile automatically when the untiled plan does not fit in device memory (default on)
  void set_auto_tile(bool on);
  bool auto_tile() const;
  // Tiled layers in the backward pass: -1 keep the tile values the backward reads in graph-sized buffers
  // when that fits in device memory, else recompute them per tile (default); 0 always recompute; 1 always keep
  void set_keep_tiles(int mode);
  int keep_tiles() const;
  // Edge geometry and spherical harmonics when every layer is tiled: -1 graph-sized (computed once per call)
  // when the plan with them fits after keep_tiles, else per tile and layer (default); 0 always graph-sized;
  // 1 always per tile. geometry_tiled: what the last call did.
  void set_tile_geometry(int mode);
  int tile_geometry() const;
  bool geometry_tiled() const;
  // Per-atom virial: [N][9] float64 (row-major, symmetrised) in the caller's atom order, written to device memory p
  // by the calls with forces or the virial while it is set (0: off). Each edge's vec (x) dE/dvec, symmetrised, goes
  // half to its sender and half to its receiver, so the atoms sum to the virial output. For LAMMPS per-atom virials
  // not for polar models; no CUDA-graph replay while set.
  void set_atom_virial_output(uintptr_t p);
  // Phase marks of the compute calls (LAMMPS compute turbomace/timing): while set, the engine synchronises its
  // stream and calls hook(0) when the graph is ready (the forward pass starts) and hook(1) when the energies are (the
  // backward pass starts). No CUDA-graph replay while set. Empty: off (no synchronisation).
  void set_stage_hook(std::function<void(int)> hook);
  // Dense layers (cuBLAS GEMMs) on TF32 tensor cores: about 11-15% faster for MACE-OFF23, with
  // energies about 1e-5 eV/atom and forces about 3e-3 eV/A from the float32 results (opt-in; default off; no
  // effect on the float64 engine)
  void set_tf32(bool on);
  bool tf32() const;
  // Mixed precision (load(..., precision="mixed"); float32 engine only, opt-in): float32 values with the large
  // dense products on tensor cores (split-fp16 or 3xTF32 linears), the first layer through its radial basis at
  // every size, and the per-atom energy summed in float64. Takes effect at the next preparation.
  void set_mixed(bool on);
  bool mixed() const;
  // Per-engine calibration controls. A nonzero schedule targets the last evaluated graph shape.
  void set_forward_schedule(int mode, bool retain = false);
  std::map<std::string, int64_t> forward_schedule_info() const;
  // Memory/speed trade-offs for large systems, each on its own switch:
  // lazy_tile_lists: build each tile's sender lists in the backward pass instead of keeping them for every
  //   tile (-1 when the plan with kept lists would not fit, the default; 0 keep them; 1 always build);
  //   tile_lists_lazy(): what the last call did.
  // keep_narrow: replaying tiled layers keep values up to this many columns instead of replaying their
  //   producers (default 64; 0 replays everything).
  // recompute_inputs: rebuild a replaying tiled layer's inputs that are made from graph inputs alone (the
  //   species embedding and its projection) just before its backward instead of holding them (default on).
  // regrow_tiles: when no tile size met the automatic chooser's margin, grow the tiles on the next call
  //   from the free memory measured at the end of the first (default on).
  void set_lazy_tile_lists(int mode);
  int lazy_tile_lists() const;
  bool tile_lists_lazy() const;
  void set_keep_narrow(int64_t cols);
  int64_t keep_narrow() const;
  void set_recompute_inputs(bool on);
  bool recompute_inputs() const;
  void set_regrow_tiles(bool on);
  bool regrow_tiles() const;
  // Untiled runs: run the conv sender pass in blocks of this many receivers (0: one pass, the default);
  // keeps per-block sender lists (4 bytes per edge) for better cache reuse.
  void set_sender_chunk_rows(int64_t rows);
  int64_t sender_chunk_rows() const;
  // Tiled runs: keep the per-atom virial (72 bytes per atom) until the end, or add each tile's receivers to
  // per-system sums as it finishes (another summation order; up to 64 systems). -1 (default): per-system sums
  // when tile lists are built lazily, 0 always per-system, 1 always per-atom.
  void set_node_virial(int mode);
  int node_virial() const;
  // Regenerated edges: drop the stored senders and image shifts of fully tiled plans and rebuild each
  // tile's from the cell list of the neighbour search that built the graph (same order, same bits; about 2%
  // slower). -1 (default) when tile lists are built lazily, 0 never, 1 always (needs set_cell_list).
  // set_cell_list hands that cell list over after prepare_graph (turbomace.neighbors returns it).
  // Domain decomposition. The prepared graph holds this rank's owned atoms (the only receivers) and its
  // ghosts (the recv_idx rows; no energy gradient, so callers sum the owned node energies). send_off/recv_off: per-peer prefix offsets into send_idx/recv_idx
  // (int32 device arrays of node indices in input order: owned rows each peer needs, ghost rows each peer
  // owns). Before every interaction layer after the first, the engine packs those owned rows of the layer's
  // input into sendbuf, calls callback(0, width) to move sendbuf to the peers' recvbuf (rows in the same peer
  // order), and fills the ghost rows; after that layer's backward it packs the ghost rows' gradients, calls
  // callback(1, width) and adds what arrives to the owned rows. capacity: elements of each buffer; when the
  // rows times the layer width do not fit, the exchange runs in column chunks (callback width = chunk width,
  // buffers then hold rows x chunk), so the buffers need only one column per row.
  void set_halo(const std::vector<int64_t>& send_off, uintptr_t send_idx, const std::vector<int64_t>& recv_off,
                uintptr_t recv_idx, uintptr_t sendbuf, uintptr_t recvbuf, int64_t capacity,
                std::function<void(int, int64_t)> callback);
  void clear_halo();
  // polar models over domains: callback(pointer, count) sums count device doubles over the ranks in place
  // (the engine has synchronised its stream); first: this rank adds the terms all ranks compute alike. Set after
  // set_halo, cleared by clear_halo.
  void set_halo_allreduce(std::function<void(uintptr_t, int64_t)> callback, bool first);
  int64_t halo_width() const;  // floats per row of the widest exchanged layer input (buffer sizing)
  void set_regen_edges(int mode);
  int regen_edges() const;
  // A domain's owned rows: a graph of n_total rows prepared after this holds owned atoms in rows
  // [0, n_owned) and ghosts after them (input order). With a halo set, tiled layers then skip the ghost rows
  // (their layer inputs come from the exchange). n_owned < 0 clears it. Takes effect at the next graph build.
  void set_owned_rows(int64_t n_owned, int64_t n_total);
  // Graphs of n_total rows hold their first n_core atoms (input order) and the surroundings of those, and the energy is
  // that of the first n_core alone: forces are its derivatives for every atom, and node_energy means nothing beyond
  // them. Where the last layer runs in blocks of receivers (TM_LAST_BLOCKS), it then leaves the other rows out. For
  // untiled calls of one device. Set it before prepare_graph, as the nodes are sorted by it. -1, -1: off.
  void set_core_rows(int64_t n_core, int64_t n_total);
  void set_cell_list(int64_t N, int64_t S, uintptr_t positions, uintptr_t system, uintptr_t tab, uintptr_t bin_id,
                     uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t bin_start, int64_t n_bin_start,
                     double cutoff, bool self_interaction, uintptr_t stream);
  // For the next compute() calls: non-zero means `shifts` are int32 image indices [E,3] and the shift of
  // an edge is indices times this device array of row-vector cells [S,3,3] (receiver's system); 0 means
  // float64 shift vectors. The cells must outlive compute().
  void set_image_cells(uintptr_t cells);
  // Device float64 positions [N, 3] (input order) for the next prepare_graph/prepare_graph_counts: from
  // TM_MORTON_MIN atoms (16384) the graph orders the nodes along a Morton curve within each species; compute()
  // uses its own positions. Read by that build only.
  void set_order_positions(uintptr_t positions);
  // The radius (cutoff plus skin) of the caller's edge list with this graph version. Optional: a list too thin for
  // TM_SKIN_ROWS then keeps its order without a count of the edges inside the cutoff.
  void set_list_cutoff(int64_t nl_version, double radius);
  // Whether untiled calls of N atoms can leave out the edges beyond the cutoff (TM_SKIN_ROWS), so that a wide skin
  // costs them little. Prepares for `elements` first, the model's indices of the elements in those calls, with the ones
  // it has met (prepare). False without any element.
  bool packs_rows(int64_t N, const std::vector<int32_t>& elements);
  // Build the internal graph of this neighbour list without evaluating, keeping the int32 image indices
  // [E,3] (0: none) in internal order. Until the next graph version the engine reads none of the caller's
  // edge arrays (pass the same N, E, S and version; set_image_cells must name the cells).
  void prepare_graph(int64_t N, int64_t E, int64_t S, uintptr_t species, uintptr_t system, uintptr_t sender,
                     uintptr_t receiver, uintptr_t image_shifts, int64_t nl_version, uintptr_t stream);
  // Counts-only graph of a regen plan (W2 round 6): the graph without edge arrays. `counts` is the neighbour search's
  // int64 degree of every atom in input order (its receiver degree too, the list being symmetric): row_ptr comes from
  // counts[node_perm] with no pair arrays and no sort. Needs set_cell_list for the same version next; fully tiled
  // plans regenerate each tile's edges from it, any other plan materialises the edges by regeneration first.
  // A domain (set_owned_rows): counts are the receiver degrees (0 for ghosts) and ghost_counts (int64, or 0)
  // each owned atom's ghost neighbours, which make it a boundary row of the halo overlap's node order.
  void prepare_graph_counts(int64_t N, int64_t E, int64_t S, uintptr_t species, uintptr_t system, uintptr_t counts,
                            int64_t nl_version, uintptr_t stream, uintptr_t ghost_counts = 0);
  // Up to 4096 atoms: search the neighbours and build the internal graph in one step, with one synchronisation and no
  // edge arrays outside the engine: the graph of the search followed by prepare_graph, edge for edge. `positions`
  // [N, 3], `system64` [N] and the bin table `tab` (NlSys [S], `total_bins` bins) are device arrays as cuda_nl_prep_small
  // takes them; `species` and `system` are the host's int32 copies. Returns the number of edges, or -1 when this graph
  // needs the ordinary search and prepare_graph (more than 256 edges at an atom, invalid input, a domain, ...); the
  // engine then holds no graph.
  int64_t prepare_graph_search(int64_t N, int64_t S, uintptr_t positions, uintptr_t system64, uintptr_t tab,
                               int64_t total_bins, double cutoff, const int32_t* species, const int32_t* system,
                               int64_t nl_version, uintptr_t stream);
  bool graph_owned() const;  // the current graph keeps its own image shifts
  // Static IO for the next compute() calls (until set false): the caller promises to pass the same position, output
  // and cell buffers every call with a given graph version, so the engine's captured graph uses them directly instead of
  // staging the positions and cells in and the outputs out (four device copies fewer per call). Results are the same.
  // Ignored (staged as usual) with node inputs, node energies or a graph without its own image shifts.
  void set_static_io(bool on);
  // Free the node arena and tile buffers (synchronizes); the next compute() allocates them again. For large
  // systems before building a new neighbour list, which would otherwise not fit next to them.
  void release_workspace();
  // Also free the arrays of the last graph, which only grow: before graphs that are far smaller. The next call needs a
  // new graph (prepare_graph).
  void release_graph();
  // Keep one workspace for this engine and `other` (and those that `other` shares with), for engines on one device that
  // compute one after the other, such as the models of a committee: the engine that computes takes the node arena, the
  // edge geometry, the harmonics and the tile buffers from the one before. Each keeps its graph, tables and results.
  void share_workspace(CudaEngineT& other);
  // Device bytes the caller will use between calls beside this engine (an optimiser's state, MD snapshots):
  // every memory chooser (tile size, checkpointing, offload, keep, geometry, host keep, gH buffer, tile growth)
  // plans as if that much less were free, instead of the caller releasing the workspace. 0 by default.
  void set_reserve_external(int64_t bytes);
  int64_t reserve_external() const;
  // device buffer [N, D] (user atom order) for a node_input op, or with per_system [S, D] (one row per
  // system, gathered to the atoms by the graph's system index); must outlive compute()
  void set_input_ptr(int value_id, uintptr_t ptr, int64_t n, bool per_system = false);
  // Long-range (polar) models: per-system host inputs of the next calls (copied; null = default): cells [S,3,3],
  // pbc [S,3] (0/1), total charge [S], spin multiplicity [S], external field [S,3] (see Engine::set_system_inputs)
  void set_system_inputs(int64_t S, const double* cells, const double* pbc, const double* charge,
                         const double* spin, const double* field);
  // Alchemical weights (as Engine::set_alchemical_weights): host arrays node_w [n_nodes] and edge_w [n_edges] in
  // the caller's atom and edge order (copied to the device). The energy is then sum_j node_w[j] E_j (node_energy
  // still returns E_j, which is dE/dnode_w), and each edge's message, learned neighbour density and pair repulsion
  // are multiplied by edge_w[e]. Calls with a backward pass also form dE/dedge_w, read back with
  // alchemical_edge_grad. Untiled calls on a graph from the caller's edge arrays only: not with receiver tiles, a
  // domain halo, long-range ops or per-atom virials; no CUDA-graph replay. Two empty arrays clear the weights;
  // without them every path is unchanged.
  void set_alchemical_weights(const double* node_w, int64_t n_nodes, const double* edge_w, int64_t n_edges);
  bool alchemical() const;
  void set_repeated_weights(uintptr_t weights, int64_t n);
  bool repeated_allowed() const;  // no external weights, partition or auxiliary outputs
  // dE/dedge_w of the last call with a backward pass into the host array out [n_edges] (caller's edge order;
  // synchronizes that call's stream)
  void alchemical_edge_grad(double* out, int64_t n_edges) const;
  void set_sh_frame(bool yzx);  // edge harmonics of (y, z, x) (PolarMACE)
  bool long_range() const;      // the program has long-range ops
  // Node values read back after a call (see Engine::add_output): the planner keeps an output's data to the end
  // of the call, and node_output writes it to the device array out [N, width] (float64, user atom order; or the
  // columns cols, [N, cols.size()]) on the stream, until the next call or release_workspace. value_width: columns
  // of a value.
  void add_output(int value_id);
  void node_output(int value_id, uintptr_t out, uintptr_t stream, const std::vector<int>& cols = {}) const;
  int64_t value_width(int value_id) const;
  // Per-system sums of a device array x [N, w] (float64, user atom order) into out [S, w] over the graph of the
  // last call, one block per system and column in a fixed order (no atomics: the same bits every run)
  void system_sums(uintptr_t x, int64_t w, uintptr_t out, uintptr_t stream) const;
  // Gradient readback (as Engine::add_grad_output / grad_system_sums; a MACEField's field input): the planner
  // keeps the gradient of node value id to the end of a call with a backward pass, and grad_system_sums writes the sums
  // of its rows over each system's atoms to the host array out [S, width] (float64), synchronizing the stream.
  void add_grad_output(int value_id);
  void grad_system_sums(int value_id, int64_t S, double* out) const;
  // Synchronize the last compute stream and reject invalid geometry. compute() stays asynchronous.
  void check_geometry() const;
  // The same check after the caller has synchronized the stream of the last compute(): reads the flag's pinned host
  // copy, which every evaluation writes as its last operation (no copy, no synchronization of its own).
  void check_geometry_synced() const;

  // positions [N,3] f64, species/system [N] i32, sender/receiver [E] i32,
  // shifts [E,3] f64; outputs energy [S], forces [N,3], virial [S,3,3]
  // (sym sum vec (x) dE/dvec), node_energy [N] (nullable).
  void compute(int64_t N, int64_t E, int64_t S, uintptr_t positions, uintptr_t species,
               uintptr_t system, uintptr_t sender, uintptr_t receiver, uintptr_t shifts,
               int64_t nl_version, bool need_forces, bool need_virial, uintptr_t energy,
               uintptr_t forces, uintptr_t virial, uintptr_t node_energy, uintptr_t stream);
  // compute() between two packed copies on the same stream (the Python packed-IO calls, #765): in_bytes from the
  // pinned host buffer in_host to in_dev before it (the inputs staged there), out_bytes from out_dev to the pinned
  // out_host after it (none for 0 bytes); static_io as set_static_io for this call, no image cells. With sync, the
  // stream is then synchronized and the geometry checked (check_geometry_synced), else finish_io does both.
  // For packed outputs, out_dev == 0 means energy starts the device staging
  // buffer. Its contents are scratch. Synchronous static graphs and SM100 image-cell
  // calls with host-only results may write mapped host slots directly. Wait for finish_io before reading.
  void compute_io(int64_t N, int64_t E, int64_t S, uintptr_t positions, uintptr_t species, uintptr_t system,
                  uintptr_t sender, uintptr_t receiver, uintptr_t shifts, int64_t nl_version, bool need_forces,
                  bool need_virial, uintptr_t energy, uintptr_t forces, uintptr_t virial, uintptr_t stream,
                  uintptr_t in_host, uintptr_t in_dev, int64_t in_bytes, uintptr_t out_host, uintptr_t out_dev,
                  int64_t out_bytes, bool static_io, uintptr_t image_cells, bool sync);
  // Synchronize stream (a compute_io without sync) and check the geometry of that call.
  void finish_io(uintptr_t stream) const;

 private:
  // one evaluation; compute() repeats it when a conv's fixed-point dE/dH pass went out of range (#766)
  // When given, packed_output points at the packed host destination. Clear it if the graph
  // wrote the host slots directly so compute_io skips its device-to-host copy.
  // packed_input maps the synchronous host slots for positions and, for
  // an eligible prepared image graph, the cell in the following aligned slot.
  void compute_once(int64_t N, int64_t E, int64_t S, uintptr_t positions, uintptr_t species, uintptr_t system,
                    uintptr_t sender, uintptr_t receiver, uintptr_t shifts, int64_t nl_version, bool need_forces,
                    bool need_virial, uintptr_t energy, uintptr_t forces, uintptr_t virial, uintptr_t node_energy,
                    uintptr_t stream, uintptr_t* packed_output = nullptr, uintptr_t packed_input = 0);
  std::unique_ptr<Impl> impl;
};

using CudaEngine = CudaEngineT<d64::CudaEngineImpl>;
// Same interface; node features, activations and gradients are float32 (inputs/outputs stay float64).
using CudaEngineF32 = CudaEngineT<f32::CudaEngineImpl>;
// Instantiated only in the CUDA units that define the members; other units link against those.
extern template class CudaEngineT<d64::CudaEngineImpl>;
extern template class CudaEngineT<f32::CudaEngineImpl>;

// On-disk NVRTC cubin cache (cpp/src/cuda/cuda_kernel_cache.hpp), for tests: the directory in use ("" when
// disabled), the key of a program (header used when `header_name` is non-empty; `extra_options` appended to the
// engine's NVRTC options), and the process-wide hit/compile/store/reload counters.
std::string cuda_kernel_cache_dir();
std::string cuda_kernel_cache_key(const std::string& source, const std::string& name, const std::string& architecture,
                                  const std::string& header_name, const std::string& header_source,
                                  const std::vector<std::string>& extra_options);
std::map<std::string, long> cuda_kernel_cache_stats();
// Wait for NVRTC compiles running on background threads and drop the queued ones (call before the process exits).
void cuda_nvrtc_drain();
// The device allocator of every engine's buffers: alloc(bytes) returns a device pointer or nullptr when it cannot
// allocate, free(pointer) gives a block back (called after the device has finished with it). Both null: cudaMalloc and
// cudaFree (the default). Blocks already held go back to the allocator they came from.
void cuda_set_device_allocator(void* (*alloc)(size_t), void (*free)(void*));
// The file of the libnvrtc the JIT kernels use (its path where the platform gives one, else the name it was loaded
// by), or "" when none could be loaded (TM_NVRTC_LIBRARY).
std::string cuda_nvrtc_library();

}  // namespace turbomace
