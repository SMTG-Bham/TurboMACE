#pragma once
// TurboMACE engine: executes an exported op program (forward + hand-written VJP).
//
// Internal graph conventions (set up once per neighbour-list version):
//   * nodes are permuted so that each element's atoms are contiguous
//     (enables zero-copy per-element GEMMs);
//   * edges are sorted by receiver (CSR ``row_ptr``) so node reductions are
//     deterministic gathers; a transpose CSR groups edges by sender.
// Feature values are block-major: block b of irreps (mul, l) is a contiguous
// [N, 2l+1, mul] array starting at N * off[b].

#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "turbomace/parallel.hpp"
#include "turbomace/aligned_alloc.hpp"
#include "turbomace/precision.hpp"
#include "turbomace/thread_tuner.hpp"

namespace turbomace {

#ifndef TM_CPU_F32
using real = double;  // feature type of the float64 CPU engine (and host-side CUDA setup)
#endif

struct Irreps {
  struct Block {
    int mul, l, p;
    int64_t off;  // per-node offset of this block
  };
  std::vector<Block> b;
  int64_t dim = 0;  // per-node dimension
  static Irreps from(const std::vector<int64_t>& flat);  // [mul, l, p]*n
  int64_t block_dim(int i) const { return int64_t(2 * b[i].l + 1) * b[i].mul; }
};

// Parameters handed over from Python for one op.
struct Params {
  std::map<std::string, std::vector<int64_t>> I;
  std::map<std::string, std::vector<double>> F;
  std::map<std::string, std::vector<int64_t>> shape;
  const std::vector<int64_t>& ints(const std::string& k) const;
  const std::vector<double>& reals(const std::string& k) const;
  int64_t i(const std::string& k) const { return ints(k).at(0); }
  double f(const std::string& k) const { return reals(k).at(0); }
  bool has(const std::string& k) const { return I.count(k) || F.count(k); }
};

enum class Kind { NodeFeat, NodeScalar, Edge };

TM_PREC_BEGIN
#ifdef TM_CPU_F32
using real = float;  // feature type of the float32 CPU engine
#endif

// A value's data or gradient: its own vector (TM_PLAN=0), or a view into the engine's lifetime-planned arena
// (F8; the CPU twin of CudaEngineImpl::plan). The vector-like interface is what the ops use.
struct Buf {
  std::vector<real, AlignedAlloc<real>> own;  // 64-byte aligned (TM_ALIGN=0: plain)
  real* p = nullptr;
  size_t n = 0;
  real* data() { return p; }
  const real* data() const { return p; }
  size_t size() const { return n; }
  bool empty() const { return n == 0; }
  real& operator[](size_t i) { return p[i]; }
  const real& operator[](size_t i) const { return p[i]; }
  real* begin() { return p; }
  real* end() { return p + n; }
  const real* begin() const { return p; }
  const real* end() const { return p + n; }
  void resize(size_t m) {  // own storage of m elements (kept contents as std::vector::resize)
    own.resize(m);
    p = own.data();
    n = m;
  }
  void bind(real* q, size_t m) {  // view of arena memory
    decltype(own)().swap(own);
    p = q;
    n = m;
  }
  void release() {
    decltype(own)().swap(own);
    p = nullptr;
    n = 0;
  }
  size_t owned_bytes() const { return own.capacity() * sizeof(real); }
};

struct Value {
  Kind kind = Kind::NodeFeat;
  Irreps ir;          // NodeFeat
  int64_t cols = 1;   // Edge / NodeScalar columns
  bool needs_grad = false;
  void* provider = nullptr;  // non-materialised values (radial functions)
  bool folded = false;       // (Op::fold) no op writes or reads it
  Buf data, grad;
  int64_t width() const { return kind == Kind::NodeFeat ? ir.dim : cols; }
};
// The rows of a value's data or gradient for a pass over nodes: node n has its w values of the irreps block at `off` from
// at(off, w, n) on, or `mul` values for each of its d components. They are the value's own, or a block's in the memory of
// the thread (Engine::plan).
struct NodeRows {
  real* p = nullptr;
  int64_t N = 0, lo = 0;
  real* at(int64_t off, int64_t w, int64_t n) const { return p + N * off + (n - lo) * w; }
  real* at(int64_t off, int64_t mul, int64_t row, int64_t d) const { return p + N * off + (row - lo * d) * mul; }
};
TM_PREC_END

struct Graph {
  int64_t N = 0, E = 0, S = 0;
  // rows the row-local CPU ops process: N, or the owned rows (first in internal order) when a domain's ghost rows
  // are skipped after the first interaction layer; strides of the block-major layout stay N
  int64_t NA = 0;
  int n_el = 0;
  uint64_t built = 0;    // a number of its own for each time build_graph_host forms the arrays, or 0
  bool spatial = false;  // a large graph, whose order may follow the positions and not the input alone
  std::vector<int32_t> species;     // internal node order
  std::vector<int32_t> system;      // internal node -> system
  std::vector<int64_t> elem_ptr;    // node ranges per element: [n_el+1], or [2 n_el+1] with ghosts sorted last
                                    // (range r holds element r % n_el)
  std::vector<int32_t> sender, receiver;  // internal edge order (sorted by receiver)
  std::vector<int64_t> row_ptr;     // [N+1] edges per receiver
  std::vector<int64_t> send_ptr;    // [N+1] transpose CSR
  std::vector<int64_t> send_edges;  // edge ids grouped by sender (ascending edge id)
  std::vector<double> vec, r;       // [E,3], [E] (float64 in every build)
  std::vector<double> unit;         // [E,3] vec / r, only on Metal (the CPU engine divides where it reads them)
};

TM_PREC_BEGIN
class Engine;
struct LrGeom;  // per-call long-range geometry shared by the polar ops (cpu/polar.cpp)
TM_PREC_END

// Per-system inputs of the long-range (polar) ops, set before compute (the caller keeps the arrays alive):
// cells [S,3,3] (row vectors), pbc [S,3], total charge [S], total spin (multiplicity 2S+1) [S], external
// field [S,3]. Null arrays mean no periodicity, charge 0, multiplicity 1 and no field.
struct SystemData {
  const double* cells = nullptr;
  const uint8_t* pbc = nullptr;
  const double* charge = nullptr;
  const double* spin = nullptr;
  const double* field = nullptr;
};

// Where the columns cols (all width columns when empty) of a node value live: column c of internal node j is
// element base[c] + j * stride[c] of the value's data (block-major irreps, or [N, width] rows when ir is null).
// Used by node_output on every backend.
void node_columns(const Irreps* ir, int64_t width, int64_t N, const std::vector<int>& cols,
                  std::vector<int64_t>& base, std::vector<int64_t>& stride);

// Build the internal graph (species-sorted nodes, receiver-sorted edges,
// transpose CSR) from user-ordered arrays. Shared by all backends. `order` (optional, a permutation of the atoms):
// within each species the nodes follow it instead of the input order.
void build_graph_host(Graph& g, std::vector<int64_t>& node_perm, std::vector<int64_t>& node_inv,
                      std::vector<int64_t>& edge_perm, int n_elements, int64_t N, int64_t E,
                      int64_t S, const int32_t* species, const int32_t* system,
                      const int32_t* sender, const int32_t* receiver, const int64_t* order = nullptr);

// The atoms along a Morton curve of their positions (10 bits per axis over the bounding box of all atoms), grouped
// by system; equal keys keep the input order. Empty for no atoms or no positions.
std::vector<int64_t> morton_order(int64_t N, const int32_t* system, const double* pos);

// build_graph_host with the nodes sorted by (class, species) instead of species alone, as the halo contract needs
// (owned rows first, ghosts last). key[i] = species[i] + n_elements * class(i) for n_classes classes; the caller
// chooses the classes. elem_ptr then has n_classes * n_elements + 1 entries (class-major) and the graph's species
// and n_el are the plain species again. With one class this is build_graph_host.
void build_graph_host_split(Graph& g, std::vector<int64_t>& node_perm, std::vector<int64_t>& node_inv,
                            std::vector<int64_t>& edge_perm, int n_elements, int n_classes, int64_t N, int64_t E,
                            int64_t S, const int32_t* key, const int32_t* system, const int32_t* sender,
                            const int32_t* receiver);

TM_PREC_BEGIN
// What a linear op does, for an op that does it along with its own work (Op::fold): path k adds block paths[k].first of
// the input times W[k], [n_el,] inputs, outputs, to block paths[k].second of the output.
struct LinearPaths {
  const Irreps* in = nullptr;
  const Irreps* out = nullptr;
  const std::vector<std::pair<int, int>>* paths = nullptr;
  const std::vector<std::vector<real>>* W = nullptr;
  int n_el = 0;  // matrices for each element of the node, or 0: one for all
};
struct Op {
  std::vector<int> in;
  int out = -1;
  virtual ~Op() = default;
  virtual void declare(Engine& eng) = 0;  // shape of the output value
  virtual void prepare(Engine&, const Graph&) {}  // per-graph setup (e.g. spline tables)
  // Checked after geometry, before any consumer reads an optional distance-limited table.
  virtual bool covers_distances(const Graph&) const { return true; }
  virtual void forward(Engine& eng, const Graph& g) = 0;
  virtual void backward(Engine&, const Graph&) {}
  virtual std::string name() const = 0;
  // per-call buffers the op keeps between calls (sized by the graph): reported by memory_report, freed by
  // release_workspace (the next call reallocates them)
  virtual size_t workspace_bytes() const { return 0; }
  // Active radial interpolation and coefficient bytes, shared rows included (memory_report).
  virtual const char* radial_mode(size_t&) const { return nullptr; }
  virtual size_t basis_table_bytes() const { return 0; }  // a table of its own (the first CPU convolution)
  virtual void release_workspace() {}
  // values whose *data* backward() reads, besides those it always may: the planner keeps them alive until
  // then. The default is conservative (every input and the output); ops that read less say so.
  virtual void bwd_reads(std::vector<int>& v) const {
    v.insert(v.end(), in.begin(), in.end());
    v.push_back(out);
  }
  // Backward may overwrite (instead of accumulate into) the gradient of input q when it writes every element of
  // it (O7; as CUDA's COp::may_overwrite). The planner sets overwrite[q] when this op is that gradient's
  // first writer and then does not zero it; with the flag clear, backward must accumulate as usual.
  virtual bool may_overwrite(int /*q*/) const { return false; }
  // The op works on each node by itself, and its passes cover the nodes of tm_block alone where that is set (after
  // node_prepare, on the calling thread): see Engine::link_runs. The results have the same bits either way.
  virtual bool node_rows() const { return false; }
  virtual void node_prepare(Engine&, const Graph&, bool /*forward*/) {}
  // The op computes its output node by node (forward), or reads its output's gradient so (backward), and can take the
  // node operations next to it along: Engine::LedRun. 0: not for this graph, 1: over ranges of nodes, 2: over lists.
  virtual int leads(Engine&, const Graph&, bool /*forward*/) { return 0; }
  // false: neither pass of this call reads or writes anything of the edges. An op that leads reads what belongs to the
  // edges of the nodes at hand, and its backward over ranges writes the gradients of these edges alone.
  virtual bool reads_edges(const Graph&) const { return true; }
  // Read-only table rows that processes may share (Engine::table_buffers): the op's rows and their size in bytes
  // (0: none). adopt_table_rows points the op's reads at an identical copy the caller keeps alive (compared byte for
  // byte; a copy that differs is refused) and frees the op's own; the op copies them back before it prepares again.
  virtual size_t table_rows(const void** /*p*/) const { return 0; }
  virtual bool adopt_table_rows(const void* /*p*/, size_t /*n*/) { return false; }
  std::vector<char> overwrite;
  bool ovw(int q) const { return q < int(overwrite.size()) && overwrite[size_t(q)]; }
  // Operand fusion: the engine offers this op the producer of its input 0 when nothing else reads that value
  // (no other op, no backward pass reads its data, not an engine output, no halo exchange). An op that accepts
  // returns true and from then on computes that input itself where it loads it; the producer's forward then stores
  // nothing (out_unstored) and the planner gives the value no data buffer (its gradient is unchanged) and keeps the
  // producer's inputs live until the reader's forward pass. The engine calls unfuse_input on every op before it
  // offers the pairs again (after add_op / add_output).
  virtual bool fuse_input(Op& /*producer*/) { return false; }
  virtual void unfuse_input() {}
  bool out_unstored = false;
  bool moved = false;  // Engine::link_runs has moved this op, which it does once
  // The other way round: an op can take the linear op that alone reads its output along (Engine::link_folds). It then
  // writes that op's output, and reads its gradient, and its own output has no buffer.
  virtual bool linear_paths(LinearPaths&) const { return false; }
  virtual bool fold(Engine&, const Op& /*linear*/) { return false; }
  virtual void unfold() {}
  // The output row of a node where its element alone decides it: that of an embedding, or of a linear op on one. Formed
  // here in double, so it does not depend on the graph (some BLAS round a row by the number of rows in the call).
  virtual bool element_row(const Engine&, int64_t /*element*/, std::vector<double>&) const { return false; }
};

std::unique_ptr<Op> make_op(const std::string& kind, std::vector<int> in, int out,
                            const Params& p);
int64_t lr_geom_bytes(const LrGeom* geom);  // host bytes of the polar ops' per-call geometry (0 for null)
TM_PREC_END

struct Options {
  bool spline = true;        // splined radial functions (else exact MLP)
  double spline_tol = 1e-7;   // max error of the radial splines relative to column max
  double spline_rmin = 0.4;   // below this (unphysical) distance accuracy is not enforced
  int64_t spline_mem_budget = int64_t(512) << 20;

  void validate() const {
    if (!std::isfinite(spline_tol) || spline_tol <= 0)
      throw std::invalid_argument("spline_tol must be finite and positive");
    if (spline_mem_budget < 0)
      throw std::invalid_argument("spline_mem_budget must be nonnegative");
    if (!std::isfinite(spline_rmin) || spline_rmin <= 0)
      throw std::invalid_argument("spline_rmin must be finite and positive");
  }
};

// Time record of the CPU engine's compute calls, accumulated while profiling is on (Engine::set_profiling,
// or TM_PROFILE=1) until reset_profile(). A lap clock on the calling thread charges every interval of a call to one
// stage or one op, so the stages and the ops' forward and backward times add up to the call (total_ms is read
// separately at the call's end). With profiling off nothing is timed.
struct ProfileRecord {
  enum Stage { Graph, Prepare, Geometry, Plan, Harmonics, Halo, Energy, ZeroGrad, DEdVec, Forces, Virial, Output,
               NStages };
  static const char* stage_name(int s) {
    static const char* const names[NStages] = {"graph", "prepare", "geometry", "plan", "harmonics", "halo",
                                               "energy", "zero_grad", "dE_dvec", "forces", "virial",
                                               "profile_output"};
    return names[s];
  }
  int64_t calls = 0;
  double total_ms = 0;
  double stage_ms[NStages] = {};
  std::vector<double> fwd_ms, bwd_ms;  // per op
  // parts of an op's time, keyed by (op index, part name): the conv split of TURBOMACE_PROFILE_CONV builds
  std::map<std::pair<int, std::string>, double> part_ms;
};

TM_PREC_BEGIN
class Engine {
 public:
  explicit Engine(int n_values, int n_elements, int sh_lmax, double r_max);
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  void add_op(const std::string& kind, std::vector<int> in, int out, const Params& p);
  void set_options(const Options& o) {
    o.validate();
    if (o.spline_rmin >= r_max)
      throw std::invalid_argument("spline_rmin must be below the model cutoff");
    opt = o;
    prepared = false;
  }
  void set_present_elements(const std::vector<int32_t>& els);

  // positions [N,3], species [N] (model element index), system [N] (sorted not
  // required), edges sender/receiver [E] (user node ids), shifts [E,3]
  // (cartesian); outputs are caller-provided buffers.
  // positions, shifts and all outputs are float64 regardless of the feature type
  void compute(int64_t N, int64_t E, int64_t S, const double* positions,
               const int32_t* species, const int32_t* system, const int32_t* sender,
               const int32_t* receiver, const double* shifts, int64_t nl_version,
               bool need_forces, bool need_virial, double* energy, double* forces,
               double* virial, double* node_energy);

  // Engine-owned graph (the CPU twin of CudaEngine::prepare_graph): build the internal graph of a neighbour list
  // and keep its integer image indices image_shifts [E,3] (user edge order; packed to 1 byte per edge when all
  // lie in [-1, 1], else int8 or int32, internal order). Later compute calls with the same nl_version and
  // counts may pass sender = receiver = shifts = nullptr with set_image_cells: the shift of an edge is then
  // n . cells[system] (row-vector cells, the receiver's system), formed per call in float64, so the caller's
  // edge arrays can be freed and the shifts follow cell changes (NpT) exactly.
  void prepare_graph(int64_t N, int64_t E, int64_t S, const int32_t* species, const int32_t* system,
                     const int32_t* sender, const int32_t* receiver, const int32_t* image_shifts,
                     int64_t nl_version);
  // cells [S,3,3] (float64, row vectors) for the next compute calls that use integer image shifts (an
  // engine-owned graph, or compute_images); nullptr clears. The caller keeps the array alive meanwhile.
  void set_image_cells(const double* cells) { image_cells = cells; }
  // positions [N,3] (float64, caller order) for the next prepare_graph: the nodes of its graph follow a Morton
  // curve within each system and species (TM_MORTON); nullptr clears. compute() uses its own positions.
  void set_order_positions(const double* positions) { order_pos_ = positions; }
  // false: graphs keep the caller's atom order within each species (the LAMMPS glue: LAMMPS sorts its atoms itself)
  void set_spatial_order(bool on) { spatial_order_ = on; }
  // the version of the graph prepare_graph built, or -1 (none, or replaced by a call with edge arrays)
  int64_t owned_version() const { return owned ? graph_version : -1; }
  int64_t graph_edges() const { return g.E; }  // edges of the cached graph
  // compute with int32 integer image indices [E,3] (user edge order) instead of Cartesian shifts; needs
  // set_image_cells. Equivalent to compute with shifts = images . cells[system].
  void compute_images(int64_t N, int64_t E, int64_t S, const double* positions, const int32_t* species,
                      const int32_t* system, const int32_t* sender, const int32_t* receiver,
                      const int32_t* image_shifts, int64_t nl_version, bool need_forces, bool need_virial,
                      double* energy, double* forces, double* virial, double* node_energy);
  // Free the per-call buffers (node/edge values and gradients, op workspaces, dE/dvec, halo buffers); the next
  // call reallocates them. The graph (and an engine-owned graph's image indices) is kept, as on CUDA.
  void release_workspace();
  // bytes by category (node_values, edge_values, graph, graph_shifts, edge_geometry, op_workspaces, halo, ...)
  // plus one "value <id> <producer>" entry per allocated value and the n_nodes / n_edges counts
  std::map<std::string, int64_t> memory_report() const;
  // One copy of the spline tables for several processes (the LAMMPS plugin: the ranks of a NUMA node). After the
  // first call has built the tables, table_buffers lists the ops' read-only rows (pointers and byte sizes, up to cap;
  // returns how many there are). adopt_tables hands the ops copies of them, in the same order, that the caller keeps
  // alive until the engine is destroyed: an op takes its copy only if it holds the same bytes as its own rows, then
  // frees its own, so results are unchanged. Returns the number taken. An op that prepares again (a new element)
  // copies the rows back and builds privately.
  int table_buffers(const void** p, size_t* n, int cap) const;
  int adopt_tables(const void* const* p, const size_t* n, int count);

  Value& val(int id) { return values.at(id); }
  const Op* producer(int id) const {  // the op that computes a value, or null
    for (const auto& op : ops)
      if (op->out == id) return op.get();
    return nullptr;
  }
  // A run of node operations [a, b), block by block. An op that leads it hands out the nodes itself, at most `most` of one
  // element at a time, and calls on the thread that has them: forward begin(lo, hi, range), then it computes the output
  // rows of these nodes, and after() takes them through the run. Backward back(nodes, n), or begin and back(), then it
  // reads the output's gradient of these nodes, and done().
  struct LedRun {
    Engine& eng;
    size_t a, b;
    int64_t most;
    std::vector<std::vector<int>> zero;  // gradients to zero before an op
    std::vector<char> runs;              // ops with a backward
    struct Copy {
      int v;
      bool grad, in, out, known;  // copied from the arena before a list of nodes, and to it after
    };
    std::vector<Copy> copies;
    std::function<void(int64_t, int64_t)> first, last;  // Engine::owed and Engine::closing, where they are set
    LedRun(Engine& e, size_t first, size_t last, int64_t n)
        : eng(e), a(first), b(last), most(n), zero(last - first), runs(last - first, 0) {}
    // Virtual because the HIP module compiles the convolution (conv_host.hpp) without engine.cpp.
    virtual void begin(int64_t lo, int64_t hi, int64_t range) const;
    virtual void after() const;
    virtual void back() const;
    virtual void back(const int32_t* nodes, int64_t n) const;
    void done() const {
      if (last) last(tm_block.lo, tm_block.hi);
      tm_block = NodeBlock{};
    }
  };
  const LedRun* led = nullptr;  // set for the op that leads
  // Work on each node by itself that the next run does before its own, for the nodes [lo, hi) at hand, in place of a
  // parallel loop before it. An op may leave it the last step of its backward, on its first input's gradient, while
  // may_owe is set: the run is then the only reader. closing: likewise after the run, which takes ranges of nodes.
  bool may_owe = false;
  std::function<void(int64_t, int64_t)> owed, closing;
  NodeRows data_rows(int id, const Graph& graph) { return node_rows(id, false, graph); }
  NodeRows grad_rows(int id, const Graph& graph) { return node_rows(id, true, graph); }
  const std::vector<int64_t>& internal_to_user_nodes() const { return node_perm; }
  // Node values read back after a call (a polar model's multipoles): the planner keeps an output's data to
  // the end of the call, and node_output writes it as out [N, width] (float64, user atom order, the irreps blocks
  // of each atom side by side), or only the columns cols in that order as out [N, cols.size()], until the next
  // call or release_workspace.
  void add_output(int id);
  void node_output(int id, double* out, const std::vector<int>& cols = {}) const;
  // The same rows in the feature type, scattered into the caller's out [m, width]: node j (caller's order) goes to row
  // rows[j], and is skipped where rows[j] < 0. The rows must be distinct.
  void node_output_rows(int id, real* out, int64_t m, const int64_t* rows) const;
  // Gradient readback (MACEField's field_input value): add_grad_output keeps the gradient of node value id to
  // the end of a call that runs the backward pass (forces or virial); grad_system_sums then writes the sums of its
  // rows over each system's atoms to out [S, width] (float64): dE/dfield for the field_input value. It throws when the
  // last call had no backward pass.
  void add_grad_output(int id);
  void grad_system_sums(int id, int64_t S, double* out) const;
  std::vector<int> grad_out_values;
  // inputs for node_input ops, keyed by value id: per-atom rows (user order), or with per_system one row per
  // system that the op gathers to the atoms through the graph's system index (the joint embedding)
  void set_input(int id, const std::vector<double>& v, bool per_system = false) {
    inputs[id] = std::vector<real>(v.begin(), v.end());
    if (per_system)
      system_inputs.insert(id);
    else
      system_inputs.erase(id);
  }
  // A node_input value read from the caller's arrays during the next compute calls, not copied: node j (caller's
  // order) takes row rows[j] of values [m, width], or zeros where rows[j] < 0. `keep` holds the arrays' owner.
  // Replaces set_input for this value until values is null.
  struct InputRows {
    const real* values = nullptr;
    const int64_t* rows = nullptr;
    int64_t m = 0, n = 0;
    std::shared_ptr<void> keep;
  };
  void set_input_rows(int id, const real* values, int64_t m, const int64_t* rows, int64_t n,
                      std::shared_ptr<void> keep = {});
  const InputRows* input_rows(int id) const {
    auto it = row_inputs.find(id);
    return it == row_inputs.end() ? nullptr : &it->second;
  }
  bool input_per_system(int id) const { return system_inputs.count(id) != 0; }
  const std::vector<real>& input(int id) const {
    auto it = inputs.find(id);
    static const std::vector<real> empty;
    return it == inputs.end() ? empty : it->second;
  }

  // Domain decomposition (the CPU twin of CudaEngine::set_halo): the graph holds this rank's owned atoms
  // (the only receivers) and its ghosts. send_off/recv_off are per-peer prefix offsets into send_rows (owned rows
  // each peer needs) and recv_rows (ghost rows each peer owns), node indices in input order. Before every
  // interaction layer after the first the engine packs those owned rows of the layer's input into its send
  // buffer ([rows][cols], send_off order), calls callback(0, cols, send, recv) to fill the receive buffer with the
  // peers' rows in recv_off order, and writes them into the ghost rows; after that layer's backward it packs the
  // ghost rows' gradients (recv_off order, the ghost rows are then zeroed), calls callback(1, cols, send, recv)
  // and adds the receive buffer (send_off order) to the owned rows, peer by peer. Layers wider than max_cols
  // (0: no limit) go in column chunks. Ghost rows get no energy gradient (callers sum the owned node energies).
  // Takes effect from the next compute(); clear_halo() ends it. Neither drops a graph whose node order does not
  // depend on the change: one built without the ghosts split off (TM_SKIP_GHOSTS=0, or no receive rows) under a
  // halo that does not split them either, or one split off with the same receive rows. So a caller can install its
  // halo for each call and clear it after (the Python domain driver, as on CUDA) and keep its prepare_graph graph;
  // compute() refuses that graph when the halo it needs is not installed.
  using HaloFn = std::function<void(int reverse, int64_t cols, const real* send, real* recv)>;
  void set_halo(const std::vector<int64_t>& send_off, const int32_t* send_rows, const std::vector<int64_t>& recv_off,
                const int32_t* recv_rows, int64_t max_cols, HaloFn callback);
  void clear_halo() {
    halo = Halo{};
    lr_domain.clear();
  }
  // Only the caller's first n nodes receive edges in the next compute calls (-1: any node). The others only send: the
  // row-local ops after the first interaction layer skip them, as a halo's ghosts, and their node energies are 0
  // (TM_SKIP_GHOSTS=0: they are evaluated as isolated atoms). Energies only, without a halo or long-range ops.
  void set_owned_rows(int64_t n) {
    if (n != receivers_) graph_version = -1;
    receivers_ = n < 0 ? -1 : n;
  }
  // Read radial value `id` from value `source_id` of another engine instead of this engine's own op: engines cut from
  // one program then hold one set of tables, which the source prepares for the elements of both. The source must
  // outlive this engine, and the two must not run at the same time. (cpu/radial.cpp)
  void share_radial(int id, Engine& source, int source_id);
  // OpenMP threads of this engine's calls: n > 0 runs every compute / prepare_graph call with n threads. 0 (default)
  // takes at most the calling thread's count (OMP_NUM_THREADS) and finds out from the first calls on a graph whether
  // fewer are faster (ThreadTuner; set_auto_threads). Set on the calling thread for the call and restored after it, so
  // other engines, NumPy and torch keep their own counts. Results do not depend on it beyond what the thread count
  // itself changes (the same bits as OMP_NUM_THREADS=n).
  void set_num_threads(int n) {
    if (n < 0) throw std::invalid_argument("num_threads must be 0 (OMP_NUM_THREADS) or positive");
    num_threads_ = n;
  }
  int num_threads() const { return num_threads_; }
  // Off: without set_num_threads every call takes all of the calling thread's count. Calls whose results depend on the
  // count (long-range ops) and calls that wait for other processes (a domain halo) always do. TM_AUTO_THREADS=0: off.
  void set_auto_threads(bool on) { auto_threads_ = on; }
  bool auto_threads() const;
  // For host work beside the engine (neighbour search, dispersion): num_threads(), or the last call's count if the
  // engine chose it. Another count would end the engine's idle threads and start them again. 0: the calling thread's own.
  int host_threads() const { return num_threads_ > 0 ? num_threads_ : auto_threads() ? chosen_threads_ : 0; }
  // Time of such work that belongs to the last call, so that the choice counts it too.
  void add_call_ms(double ms) { tuner_.add(ms); }
  // Per-call time record (see ProfileRecord). TM_PROFILE=1 also turns it on (and prints per-op lines).
  void set_profiling(bool on) { profiling_ = on; }
  bool profiling() const { return profiling_ || profile_env(); }
  static bool profile_env();
  // Per-atom virial: [N][9] (row-major, symmetrised) in the caller's atom order, written to `p` by the calls with
  // forces or the virial while it is set (nullptr: off). Each edge's vec (x) dE/dvec, symmetrised, goes half to its
  // sender and half to its receiver, so the atoms sum to the virial. For LAMMPS per-atom virials; not for
  // polar models.
  void set_atom_virial_output(double* p) { atom_vir_out_ = p; }
  void reset_profile() { profile_ = ProfileRecord{}; }
  const ProfileRecord& profile() const { return profile_; }
  // Phase marks of the compute calls (LAMMPS compute turbomace/timing): while set, hook(0) runs when the graph
  // is ready (the forward pass starts) and hook(1) when the energies are (the backward pass starts). Empty: off.
  void set_stage_hook(std::function<void(int)> hook) { stage_hook_ = std::move(hook); }
  std::vector<std::string> op_names() const;
  // an op's part of its own time (TURBOMACE_PROFILE_CONV builds): charged to the op that is running
  void add_profile_part(const char* part, double ms) {
    if (profiling()) profile_.part_ms[{profile_op_, part}] += ms;
  }
  int64_t halo_width() const;  // floats per row of the widest exchanged layer input
  // Long-range (polar) models: per-system inputs for the next compute calls (see SystemData), copied into the
  // engine; null arrays use the defaults. pbc as 0/1 per axis.
  void set_system_inputs(int64_t S, const double* cells, const double* pbc, const double* charge,
                         const double* spin, const double* field) {
    auto copy = [S](const double* x, int64_t w, std::vector<double>& v) -> const double* {
      if (!x) return nullptr;
      v.assign(x, x + S * w);
      return v.data();
    };
    systems.cells = copy(cells, 9, sys_cells);
    systems.charge = copy(charge, 1, sys_charge);
    systems.spin = copy(spin, 1, sys_spin);
    systems.field = copy(field, 3, sys_field);
    systems.pbc = nullptr;
    if (pbc) {
      sys_pbc.resize(size_t(3 * S));
      for (int64_t i = 0; i < 3 * S; ++i) sys_pbc[size_t(i)] = pbc[i] != 0;
      systems.pbc = sys_pbc.data();
    }
  }
  // Alchemical weights (Nam, Peng and Gomez-Bombarelli, arXiv:2404.10746), for the next compute calls until
  // cleared: node_w [N] and edge_w [E] in the caller's atom and edge order (copied). The energy is then
  // sum_j node_w[j] E_j (node_energy still returns E_j, which is dE/dnode_w), and each edge's message, learned
  // neighbour density and pair repulsion are multiplied by edge_w[e]. Calls with a backward pass (forces or virial)
  // also form dE/dedge_w, read back with alchemical_edge_grad. Not with a domain halo, long-range ops or per-atom
  // virials. Two empty vectors clear the weights; without them every path is unchanged.
  void set_alchemical_weights(const std::vector<double>& node_w, const std::vector<double>& edge_w);
  bool alchemical() const { return alch_on_; }
  // dE/dedge_w of the last call with a backward pass, into out [E] (caller's edge order)
  void alchemical_edge_grad(double* out) const;
  // per call, internal order: the edge weights, the node weights and dE/dedge_w (the ops add to it in backward)
  std::vector<double> alch_we, alch_wn, alch_ge;
  // Edge harmonics of (y, z, x) instead of (x, y, z): mace's PolarMACE frame (program meta sh_frame "yzx").
  void set_sh_frame(bool yzx) { sh_yzx = yzx; }
  bool sh_frame_yzx() const { return sh_yzx; }
  bool long_range() const { return need_positions; }
  // owned rows the row-local ops stop at after the first layer (ghosts skipped), or -1 (every row processed)
  int64_t skipped_ghosts_after() const { return owned_rows; }
  Options opt;
  int sh_lmax;
  double r_max;
  int n_elements;
  std::vector<int32_t> present;  // present elements (model indices); empty = all
  int Y_id = -1, R_id = -1, r_id = -1, E_id = -1;  // well-known values
  std::shared_ptr<void> conv_rev;  // reverse-edge map the conv ops share (cpu/conv_host.hpp ConvRevMap)
  // The final energy head retains model offsets in float64, including with fp32 features.
  std::vector<double> final_node_energy;
  double last_spline_error = 0.0;
  bool reachable_tables = false;  // opt-in CPU fp64 per-pair grids with on-demand coverage
  // Messages about fallbacks the engine took (e.g. exact radial MLP instead of spline tables);
  // the Python layer turns them into TurboMACEWarning.
  std::vector<std::string> notices;
  int64_t subnormal_params_ = 0;  // subnormal parameter values kept by add_op (TM_FLUSH_SUBNORMAL=0), for the notice
  void notify(const std::string& m) {
    for (const auto& n : notices)
      if (n == m) return;
    notices.push_back(m);
  }
  // Long-range ops (#polar): set by an op's declare() when it reads atom positions. compute() then keeps the
  // positions in internal node order (pos [N,3]); backward ops add dE/dpos (g_pos [N,3], internal order) and their
  // whole strain derivative dE/deps (g_strain [S,9], symmetrised with the edge virial). lr is the geometry the
  // polar ops share within one call (call_id).
  bool need_positions = false;
  std::vector<double> pos, g_pos, g_strain;
  SystemData systems;
  int64_t call_id = 0;
  std::shared_ptr<LrGeom> lr;
  int64_t lr_budget_bytes = -1;  // phase tables kept per call (-1: TM_LR_MB or a quarter of the memory)
  // Long-range ops over a domain decomposition (the CPU twin of CudaEngine::set_halo_allreduce): every
  // global sum over a system's atoms (structure factors, Fukui totals and their gradients) is this rank's owned atoms
  // (ghost rows masked) summed over the ranks in place by lr_domain.reduce(p, n); the per-k-vector and per-system
  // strain terms, alike on every rank, count on the rank with lr_domain.first only. On while lr_domain.reduce is set
  // and the ghost mask (internal node order) covers the graph: the CPU engine fills the mask from its halo
  // (set_halo), the Metal engine's host engine from the Metal halo. Only fully periodic k-space systems run under it.
  using LrReduceFn = std::function<void(double* p, int64_t n)>;
  struct LrDomain {
    LrReduceFn reduce;
    bool first = true;
    std::vector<uint8_t> ghost;  // per internal node, 1: a ghost row
    // A bound reduction callback can own the domain and its model. Drop it with the
    // halo, retaining the ghost mask's storage for the next force call.
    void clear() {
      reduce = {};
      first = true;
      ghost.clear();
    }
  } lr_domain;
  void set_halo_allreduce(LrReduceFn callback, bool first) {
    lr_domain.reduce = std::move(callback);
    lr_domain.first = first;
  }
  bool lr_split(int64_t N) const { return bool(lr_domain.reduce) && int64_t(lr_domain.ghost.size()) == N; }
  bool lr_ghost(int64_t n) const { return !lr_domain.ghost.empty() && lr_domain.ghost[size_t(n)]; }
  void lr_allreduce(double* p, int64_t n) const {
    if (lr_domain.reduce && !lr_domain.ghost.empty() && n > 0) lr_domain.reduce(p, n);
  }
  double lr_once() const { return lr_domain.reduce && !lr_domain.ghost.empty() && !lr_domain.first ? 0.0 : 1.0; }

 private:
  void build_graph(int64_t N, int64_t E, int64_t S, const int32_t* species,
                   const int32_t* system, const int32_t* sender, const int32_t* receiver);
  void build_graph_checked(int64_t N, int64_t E, int64_t S, const int32_t* species,
                           const int32_t* system, const int32_t* sender, const int32_t* receiver);
  void compute_impl(int64_t N, int64_t E, int64_t S, const double* positions, const int32_t* species,
                    const int32_t* system, const int32_t* sender, const int32_t* receiver, const double* shifts,
                    const int32_t* images, int64_t nl_version, bool need_forces, bool need_virial,
                    double* energy, double* forces, double* virial, double* node_energy);
  // lifetime-planned arena (F8): every value's data and gradient is a view into one buffer, placed so that
  // buffers live at the same time do not overlap. Times: forward op i at i, backward op i at 2K-1-i (K ops),
  // dE/dvec at 2K. A gradient is zeroed when its lifetime starts (zero_at), before the backward op at that time.
  struct Plan {
    int64_t N = -1, E = -1;
    bool backward = false, halo = false;
    int64_t owned_rows = -1;                      // the graph's owned_rows when planned (halo overwrite)
    bool ghost_recv = false;                      // a ghost row received edges (halo overwrite off for the graph)
    bool on = false;                              // false: every buffer in its own vector (TM_PLAN=0)
    std::vector<std::vector<int>> zero_at;        // per time: values whose gradient is zeroed then
    bool runs = false;  // the calls take the runs of node operations block by block (run_nodes)
    // Values that only one run reads and writes are kept for the block at hand alone, in the memory of its thread: the
    // places of each value's data and gradient there (-1: in the arena), and what a block takes in all.
    std::vector<int64_t> local;
    int64_t local_size = 0, block = 0;
    // The runs of each pass, op i's being [start[pass][i], end[pass][i]): those of Engine::run_start_, with the
    // convolution before them where it leads (Op::leads). pass 0: forward.
    std::vector<size_t> start[2], end[2];
    std::vector<int64_t> copy;  // as local, for a led backward pass: the rows it copies from and to the arena
    std::vector<char> leads;    // per op: whether a pass could lead when the plan was made
    int64_t used = 0;                             // arena elements in use
    double* dvec = nullptr;                       // [E,3] dE/dvec in the arena
    // The convolutions that lead the first pass over the edges and the last one: these form the distances and harmonics,
    // and dE/dvec, of each node's edges along with their own work. -1: loops of their own do
    int edges_first = -1, edges_last = -1;
  } plan_;
  std::vector<real, AlignedAlloc<real, true>> arena;  // 64-byte aligned, uninitialised (TM_ALIGN)
  void plan(int64_t N, int64_t E, bool backward);
  double* dvec_rows(int64_t E);  // room for dE/dvec
  bool fusions_linked_ = false;  // link_fusions ran for the current ops and outputs
  // Runs of ops that work on each node by itself: run_end_[i] > i + 1 where the ops [i, run_end_[i]) form one. A thread
  // takes a block of nodes through all of them, so that what one op writes is still in its caches for the next.
  std::vector<size_t> run_end_, run_start_;  // (of each op: the run that holds it, [i, i + 1) for one alone)
  std::vector<char> node_op_;                // per op: it works node by node and may be part of a run
  void link_runs();
  LedRun node_run(size_t a, size_t b, bool forward);
  std::vector<char> can_lead();
  NodeRows node_rows(int id, bool grad, const Graph& graph) {
    Value& v = values[size_t(id)];
    if (tm_block.on()) {
      int64_t o = plan_.local[2 * size_t(id) + grad];
      if (o < 0 && tm_block.list) o = plan_.copy[2 * size_t(id) + grad];
      if (o >= 0) return {static_cast<real*>(tm_block.rows) + o, plan_.block, tm_block.lo};
    }
    return {(grad ? v.grad : v.data).data(), graph.N, 0};
  }
  void run_nodes(size_t a, size_t b, bool forward);
  bool made_in(size_t a, size_t b, int v) const;
  std::vector<int> fused_reader_;  // per op: the op that computes its output while loading it, or -1
  void link_fusions();           // offer each op its input's producer (Op::fuse_input)
  struct Fold {
    Op* by;
    std::unique_ptr<Op> op;  // out of `ops`
    int out;                 // the value between them
    bool needs_grad;
  };
  std::vector<Fold> folds_;
  void link_folds();             // offer each op the linear op behind it (Op::fold)
  void undo_folds();
  bool owned = false;                // the cached graph came from prepare_graph and keeps its image indices
  std::vector<uint8_t> ishp;          // packed images (all in [-1, 1]): (n0+1)*9 + (n1+1)*3 + (n2+1), internal order
  std::vector<int8_t> ish8;           // [E,3] internal order
  std::vector<int32_t> ish32;         // [E,3] internal order
  const double* image_cells = nullptr;
  std::vector<Value> values;
  std::vector<int> out_values;  // add_output: data live to the end of the call
  bool outputs_ready = false;   // the last call's outputs can be read (node_output)
  std::vector<std::unique_ptr<Op>> ops;
  size_t first_conv_ = size_t(-1);  // index of the first "conv" op (set by add_op), or -1
  Graph g;
  int64_t graph_version = -1;
  const double* order_pos_ = nullptr;  // positions for the spatial node order of the next graph build
  bool spatial_order_ = true;
  std::vector<int64_t> node_perm, node_inv;  // internal <- user, user <- internal
  std::vector<int64_t> edge_perm;            // internal edge -> user edge
  std::vector<double> g_vec_;                // dE/dvec per internal edge when the plan has no place for it (TM_PLAN=0)
  std::vector<double> node_vir_;             // [N,9] each node's sum of vec (x) dE/dvec over its edges
  double* atom_vir_out_ = nullptr;           // set_atom_virial_output
  std::map<int, std::vector<real>> inputs;
  std::map<int, InputRows> row_inputs;  // set_input_rows
  std::set<int> system_inputs;  // inputs given per system (set_input per_system)
  bool prepared = false;
  int num_threads_ = 0;  // set_num_threads
  bool auto_threads_ = true;  // set_auto_threads
  int chosen_threads_ = 0;    // the last call's count when the tuner chose it
  ThreadTuner tuner_;
  bool profiling_ = false;
  ProfileRecord profile_;
  int profile_op_ = -1;  // the op whose forward or backward is running (for add_profile_part)
  std::function<void(int)> stage_hook_;  // set_stage_hook
  struct Halo {
    bool on = false;
    std::vector<int64_t> send_off, recv_off;
    std::vector<int32_t> send_user, recv_user;  // input order (as given)
    std::vector<int64_t> send_idx, recv_idx;    // internal order, for the current graph
    std::vector<uint8_t> ghost;                 // per internal node
    // parallel exchange (TM_HALO_PAR): the distinct ghost rows (zeroed after the reverse pack), and per
    // distinct owned row the send slots k that add into it, ascending (the serial loop's order)
    std::vector<int64_t> recv_uniq, own_row, own_ptr, own_k;
    int64_t mapped_version = -2, mapped_N = -1;
    int64_t max_cols = 0;
    std::vector<real> sendbuf, recvbuf;
    HaloFn cb;
  } halo;
  // node values exchanged at op (in a layer after the first, the values op reads at edges' senders, at their first
  // such reader: conv's features, edge_mlp's sender term); with set_halo only, or regardless (`any`)
  std::vector<int> halo_values(size_t op, bool any = false) const;
  void halo_map();                            // input-order halo rows to the current internal order
  bool sh_yzx = false;
  bool alch_on_ = false;                     // set_alchemical_weights
  bool alch_grad_ready_ = false;             // alch_ge holds the last call's dE/dedge_w
  std::vector<double> alch_user_wn, alch_user_we;  // the weights as given (caller's order)
  std::vector<double> sys_cells, sys_charge, sys_spin, sys_field;
  std::vector<uint8_t> sys_pbc;
  int64_t receivers_ = -1;  // set_owned_rows
  int64_t owned_rows = -1;  // with ghosts sorted after the owned rows: their count (-1: not sorted)
  bool split_built = false; // the graph was built while skip_ghosts() held
  std::vector<int32_t> split_rows;  // the halo's receive rows when it was (they set its node order)
  void note_split() {               // after a graph build: whether and how it split the ghosts off
    split_built = skip_ghosts();
    if (split_built) split_rows = halo.recv_user;
    else std::vector<int32_t>().swap(split_rows);
  }
  bool skip_ghosts() const;
  void halo_exchange(int v, bool reverse);
};
TM_PREC_END

}  // namespace turbomace
