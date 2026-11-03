// CUDA backend of the TurboMACE engine.
//
// Same op program and semantics as the CPU backend (see engine.hpp). Host-side
// setup (graph sort, spline tables, polynomial coefficients) reuses the CPU
// code and is uploaded once per neighbour-list version / element set.
//
// Kernel layout conventions: one thread block per node (receiver, sender or
// atom), one thread per channel u. Node reductions are gathers; per-system
// reductions are fixed-order block reductions, so results are deterministic.

#include <cublas_v2.h>
#include <cuda.h>
#include <nvrtc.h>
#include <type_traits>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <functional>
#include <set>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <stdexcept>
#include <thread>
#include <atomic>
#include <string>

#include "../cpu/conv_host.hpp"
#include "../cpu/radial_host.hpp"
#include "../cpu/symcon_host.hpp"
#include "turbomace/cuda_engine.hpp"
#include "turbomace/cuda_neighbors.hpp"
#include "turbomace/math/sph_harm_gen.hpp"
#include "cuda_buffer.hpp"
#include "cuda_resources.hpp"
#include "turbomace/env.hpp"

#ifndef TM_REAL
#define TM_REAL double
#define TM_NS d64
#define TM_ENGINE CudaEngine
#endif

namespace turbomace {
namespace TM_NS {
using fp = TM_REAL;  // feature / activation type of this build (geometry and outputs stay float64)

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess)                                                                 \
      cuda_detail::throw_cuda_error(e_, std::string("CUDA error: ") + cudaGetErrorString(e_) + \
                                    " at " __FILE__ ":" + std::to_string(__LINE__));     \
  } while (0)
#define CB(x)                                                                              \
  do {                                                                                     \
    cublasStatus_t s_ = (x);                                                               \
    if (s_ == CUBLAS_STATUS_ALLOC_FAILED)                                                  \
      throw cuda_detail::OutOfMemory("cuBLAS error: out of memory at " __FILE__ ":" +      \
                                     std::to_string(__LINE__));                            \
    if (s_ != CUBLAS_STATUS_SUCCESS)                                                       \
      throw cuda_detail::RuntimeError("cuBLAS error " + std::to_string(int(s_)) +                 \
                               " at " __FILE__ ":" + std::to_string(__LINE__));            \
  } while (0)

namespace {

constexpr int kMaxComp = 128;   // symmetric contraction input components
constexpr int kMaxStore = 1024; // stored (non-leaf) monomials
constexpr int kMaxL = 6;        // output irrep l of a product block
constexpr int kMaxY = (sph::kMaxL + 1) * (sph::kMaxL + 1);

inline int pow2_at_least(int x) {
  int p = 32;
  while (p < x) p *= 2;
  return p;
}
inline unsigned nblocks(int64_t n, int t) { return unsigned((n + t - 1) / t); }

inline cublasStatus_t tm_gemm(cublasHandle_t h, cublasOperation_t a, cublasOperation_t b, int m, int n, int k,
                              const double* al, const double* A, int lda, const double* B, int ldb,
                              const double* be, double* C, int ldc) {
  return cublasDgemm(h, a, b, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
inline cublasStatus_t tm_gemm(cublasHandle_t h, cublasOperation_t a, cublasOperation_t b, int m, int n, int k,
                              const float* al, const float* A, int lda, const float* B, int ldb,
                              const float* be, float* C, int ldc) {
  return cublasSgemm(h, a, b, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}

template <class T>
using DBuf = cuda_detail::DeviceBuffer<T>;

// Radial spline evaluation on device (table built on host by RadialOp). Interval location is done in
// float64; the cubic is evaluated in the feature type.
struct DSpline {
  const fp* table = nullptr;
  const int32_t* pair_table = nullptr;
  int64_t n_int = 0, n_out = 0;
  int n_el = 0;
  double r_cut = 0, seg_len = 0, inv_seg_len = 0;
  int64_t seg_start[RadialOp::kSeg + 1];
  int32_t seg_n[RadialOp::kSeg];
  double seg_inv_h[RadialOp::kSeg];
  // per-pair grids (RadialOp::per_pair, TM_PAIR_GRID): device copy of RadialOp::pseg_rec, else null.
  // Must stay the last members, in the same order as the NVRTC copy of this struct.
  const double2* pseg = nullptr;  // [n_el * n_el][nsp] {inv_h, (start, n) as two int32}
  double pseg_len = 0, inv_pseg_len = 0;
  int nsp = 0;

  // locate the table row of (edge species pair, r); returns false beyond r_cut
  __device__ __forceinline__ bool locate(int s, int t, double r, const fp*& row, fp& tt,
                                         fp& ih) const {
    if (r >= r_cut) return false;
    if (pseg) {  // one 16-byte record per (ordered pair, segment): no dependent pair_table load
      int sg = int(r * inv_pseg_len);
      if (sg >= nsp) sg = nsp - 1;
      const double2 rec = __ldg(pseg + (s * n_el + t) * nsp + sg);
      const double inv_h = rec.x;
      const int2 sn = *reinterpret_cast<const int2*>(&rec.y);
      const double x = (r - sg * pseg_len) * inv_h;
      int64_t i = int64_t(x);
      if (i >= sn.y) i = sn.y - 1;
      tt = fp(x - double(i));
      ih = fp(inv_h);
      row = table + (int64_t(sn.x) + i) * 4 * n_out;
      return true;
    }
    const int tab = pair_table[s * n_el + t];
    int sg = int(r * inv_seg_len);
    if (sg >= RadialOp::kSeg) sg = RadialOp::kSeg - 1;
    const double x = (r - sg * seg_len) * seg_inv_h[sg];
    int64_t i = int64_t(x);
    if (i >= seg_n[sg]) i = seg_n[sg] - 1;
    tt = fp(x - double(i));
    ih = fp(seg_inv_h[sg]);
    row = table + (size_t(tab) * n_int + seg_start[sg] + i) * 4 * n_out;
    return true;
  }
  // a row stores the four cubic coefficients of each column together ([n_out][4], #34): one 16-byte load
  // per column in fp32, two in fp64
  __device__ __forceinline__ void coef(const fp* row, int64_t c, fp& a, fp& b, fp& cc, fp& d) const {
    if constexpr (std::is_same_v<fp, float>) {
      const float4 v = reinterpret_cast<const float4*>(row)[c];
      a = v.x; b = v.y; cc = v.z; d = v.w;
    } else {
      const double2 v0 = reinterpret_cast<const double2*>(row)[2 * c], v1 = reinterpret_cast<const double2*>(row)[2 * c + 1];
      a = v0.x; b = v0.y; cc = v1.x; d = v1.y;
    }
  }
  __device__ __forceinline__ fp val(const fp* row, fp t, int64_t c) const {
    fp a, b, cc, d;
    coef(row, c, a, b, cc, d);
    return a + t * (b + t * (cc + t * d));
  }
  __device__ __forceinline__ fp der(const fp* row, fp t, fp ih, int64_t c) const {
    fp a, b, cc, d;
    coef(row, c, a, b, cc, d);
    (void)a;
    return (b + t * (2 * cc + 3 * t * d)) * ih;
  }
};

}  // namespace

// ============================================================================ engine state
// A value's data or gradient: its own grow-only buffer (edge values and anything not planned), or a
// range of the engine's node-value arena assigned by CudaEngineImpl::plan (#22).
struct Slot {
  fp* p = nullptr;
  size_t n = 0;
  DBuf<fp> own;
  void ensure(size_t m) {
    own.ensure(m);
    p = own.p;
    n = own.n;
  }
  void view(fp* base, size_t m) {
    p = base;
    n = m;
  }
};

struct DValue {
  Kind kind = Kind::NodeFeat;
  Irreps ir;
  int64_t cols = 1;
  bool needs_grad = false;
  Slot data, grad;
  void* provider = nullptr;  // CudaRadial*
  // edge value whose only reader (an Att conv's receiver pass) writes every element of its gradient: the
  // gradient is not zeroed and the conv writes instead of adding (#23 att; set per call, TM_ATT_OVW=0 disables)
  bool grad_overwrite = false;
  int64_t width() const { return kind == Kind::NodeFeat ? ir.dim : cols; }
};

struct DGraph {
  int64_t N = 0, E = 0, S = 0;
  // host copy of the node ranges per element; with owned rows set (set_owned_rows, #40) the nodes are sorted by
  // (ghost, species) and there are 2 * n_elements ranges: range r holds element r % n_elements
  std::vector<int64_t> elem_ptr_h;
  int64_t n_active = 0;  // rows before the ghosts in internal order (N without owned rows)
  int64_t owned_built = -1;  // the owned rows this graph was sorted for (-1: none)
  DBuf<int32_t> species, system, sender, receiver, send_edges32, edge_perm;
  DBuf<int64_t> row_ptr, send_ptr, node_perm, sys_node_ptr, sys_edge_ptr;
  DBuf<int32_t> sys_nodes, sys_edges;
  // the sender transpose (send_ptr, send_edges32) and per-system edge lists are only needed by untiled
  // plans; graphs built on the device add them on first use (#30)
  bool has_transpose = false, has_sys_edges = false, has_receiver = true;
  // engine-owned image shifts in internal edge order (prepare_graph, #32): int8 when every index fits,
  // else int32; with them edge_perm is not kept and the caller's edge arrays are not read again
  DBuf<uint8_t> ishp;  // all indices in [-1, 1]: one byte per edge, (i0+1)*9 + (i1+1)*3 + (i2+1) (#33)
  DBuf<int8_t> ish8;
  DBuf<int32_t> ish32;
  bool internal_shifts = false;
  DBuf<double> vec, r;  // edge geometry is float64 (unit vectors are vec * (1 / r), recomputed)
};

// The rows the ops work on: the whole graph, or one receiver tile of a tiled layer (#25). Ops index
// receivers 0..N-1 of the view; species, row_ptr and node_perm are offset by n0. Edge arrays and
// species_all stay global (senders can be anywhere), and NH is the graph's node count, the layout of
// graph-sized values such as a conv's input H. The sender pass of a conv backward visits n_snd senders:
// snodes[b] (or b itself when snodes is null), whose edges into the view are send_edges32[send_ptr[b] ..
// send_ptr[b + 1]).
template <class T>
struct DPtr {
  T* p = nullptr;
};
struct GView {
  int64_t N = 0, E = 0, n0 = 0, NH = 0, n_snd = 0;
  DPtr<const int32_t> species, species_all, sender, receiver, send_edges32, snodes;
  DPtr<const int64_t> row_ptr, send_ptr, node_perm;
  DPtr<const double> r;
  std::vector<int64_t> elem_ptr_h;
};

struct CudaEngineImpl;

struct COp {
  std::vector<int> in;
  int out = -1;
  int order = -1;  // position in the program (ops may be reordered for tiling, #25)
  std::string tag;
  virtual ~COp() = default;
  virtual void declare(CudaEngineImpl&) = 0;
  virtual void prepare(CudaEngineImpl&) {}
  virtual void forward(CudaEngineImpl&) = 0;
  virtual void backward(CudaEngineImpl&) {}
  virtual size_t workspace_bytes() const { return 0; }  // buffers that grow with the graph (memory_report)
  // values whose *data* backward() reads (the planner keeps them alive until then); output gradients and
  // input gradients are implied by in/out
  virtual void bwd_reads(std::vector<int>&) const {}
  // Backward may overwrite (instead of accumulate into) the gradient of input q when it writes every element
  // of it. The planner sets overwrite[q] when this op is that gradient's first writer and then does not zero
  // it (#34); with the flag clear, backward must accumulate as usual.
  virtual bool may_overwrite(int /*q*/) const { return false; }
  std::vector<char> overwrite;
  bool ovw(int q) const { return q < int(overwrite.size()) && overwrite[size_t(q)]; }
};

struct CudaEngineImpl {
  int device = 0;
  int sh_lmax = 0, n_elements = 0;
  fp r_max = 0;
  Options opt;
  std::vector<int32_t> present;
  double spline_err = 0;
  std::vector<std::string> notices;  // fallbacks taken, reported to Python as TurboMACEWarning
  void notify(const std::string& m) {
    for (const auto& n : notices)
      if (n == m) return;
    notices.push_back(m);
  }
  std::vector<DValue> values;
  std::vector<std::unique_ptr<COp>> ops;
  Graph hg;  // host copy of the internal graph
  std::vector<int64_t> node_perm, node_inv, edge_perm;
  DGraph g;
  GView gv;  // what the ops see: the whole graph (full_view) or a receiver tile
  void full_view() {
    gv.N = gv.NH = gv.n_snd = g.N;
    gv.E = g.E;
    gv.n0 = 0;
    gv.species.p = gv.species_all.p = g.species.p;
    gv.sender.p = g.sender.p;
    gv.receiver.p = g.receiver.p;
    gv.send_edges32.p = g.send_edges32.p;
    gv.snodes.p = nullptr;
    gv.row_ptr.p = g.row_ptr.p;
    gv.send_ptr.p = g.send_ptr.p;
    gv.node_perm.p = g.node_perm.p;
    gv.r.p = g.r.p;
    gv.elem_ptr_h = g.elem_ptr_h;
  }
  int64_t version = -1;
  int64_t graph_epoch = 0;  // incremented on every graph rebuild (the fused conv sender pass checks symmetry per epoch)
  bool prepared = false;
  bool poisoned = false;
  cudaStream_t stream = nullptr;
  cublasHandle_t blas = nullptr;
  DBuf<double> g_vec, vir_part, final_node_energy;
  DBuf<int> geometry_error;  // reset and written on the compute stream; checked only on request
  DBuf<fp> scratch;
  int Y_id = 0, r_id = 1, E_id = 2;
  size_t max_shared = 48 * 1024;
  int n_sm = 108;
  // CUDA graph replay of the whole pipeline (stable staged inputs/outputs); see CudaEngine::compute
  cudaGraphExec_t gexec = nullptr;
  cudaStream_t gstream = nullptr;  // capture needs a non-default stream
  cudaEvent_t ev_in = nullptr, ev_out = nullptr;
  int64_t gkey[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  int64_t gwarm[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  DBuf<double> st_pos, st_shift, st_en, st_fo, st_vi, st_ne;
  void drop_graph() {
    if (gexec) cudaGraphExecDestroy(gexec);
    gexec = nullptr;
    for (auto& k : gkey) k = -1;
    for (auto& k : gwarm) k = -1;
  }
  // TM_GRAPH_UPDATE=0: destroy and re-instantiate the executable graph whenever it goes stale, instead of
  // keeping it for cudaGraphExecUpdate (#23, readout: a new neighbour-list version usually keeps the graph's
  // topology, so only kernel parameters and addresses change and the update skips the instantiation)
  static bool graph_update() {
    static const bool on = [] {
      const char* v = std::getenv("TM_GRAPH_UPDATE");
      return !(v && std::string(v) == "0");
    }();
    return on;
  }
  // inside compute (new graph, plan or buffers): the captured graph must not be replayed, but its executable
  // stays for an in-place update by the next capture (it is never launched before that update succeeds)
  void stale_graph() {
    if (!graph_update()) { drop_graph(); return; }
    for (auto& k : gkey) k = -1;
    for (auto& k : gwarm) k = -1;
  }
  // node_input: device pointer, size and layout (per_system: one row per system, gathered by the graph's
  // system index, #23); st_in: their graph-replay staging copies, st_in_cap: what the captured graph read
  struct Input {
    const double* p = nullptr;
    int64_t n = 0;
    bool per_system = false;
    bool operator==(const Input& o) const { return p == o.p && n == o.n && per_system == o.per_system; }
  };
  std::map<int, Input> inputs;
  std::map<int, DBuf<double>> st_in;
  std::map<int, Input> st_in_cap;
  // TM_PROFILE: ops may time parts of themselves (set by compute while profiling)
  std::function<void(const char*)> prof_begin;
  std::function<void()> prof_end;
  void mark(const char* name) {
    if (prof_begin) prof_begin(name);
  }
  void unmark() {
    if (prof_end) prof_end();
  }

  // Node values share one arena; offsets come from each buffer's lifetime over the forward and backward
  // schedule, so buffers that are never live together overlap (#22). A gradient is zeroed when its
  // lifetime starts: before the backward of its first writer (zero_before) or before the backward pass.
  DBuf<fp> arena;
  int64_t plan_key[6] = {-1, -1, -1, -1, -1, -1};
  int64_t arena_used = 0;  // elements of the arena the current plan needs
  std::vector<std::vector<std::pair<fp*, int64_t>>> zero_before;  // per op
  std::vector<std::pair<fp*, int64_t>> zero_init;
  bool checkpoint = false;                  // replay each layer's internals before its backward (#24)

  // Receiver tiling of interaction layers (#25). A layer (segment starting at a conv whose other ops are
  // all row-local) runs tile by tile over contiguous receiver ranges of tile_rows nodes. Values that live
  // only inside the layer ("local") use tile-sized buffers in tile_arena; graph-sized values the layer
  // touches row by row ("proxied") get tile-sized proxies whose rows are copied in and out. In the backward
  // pass every tile replays the forward of the ops producing the local values its backward reads.
  int64_t tile_rows = 0;  // 0: off
  struct Tile {
    int64_t n0, n1, snode_off, nsnd, sptr_off;
  };
  std::vector<Tile> tiles;
  DBuf<int32_t> t_snodes, t_sedges;  // per tile: senders of its edges and their edges, grouped by sender
  DBuf<int64_t> t_sptr;
  int64_t tile_key[4] = {-1, -1, -1, -1};  // graph version, tile_rows, lazy_lists and covered rows of the tile lists
  // owned rows (#40): when a graph of owned_total rows is built, the rows from owned_rows on (input order) are
  // ghosts: they sort after the owned rows, and when every interaction layer is tiled the tiles cover only the
  // owned rows, so the ghosts' per-node layer work is skipped (their layer inputs come from the halo exchange)
  int64_t owned_rows = -1, owned_total = -1;
  bool split_rows(int64_t N) const { return owned_rows > 0 && owned_rows < N && owned_total == N; }
  bool cover_full = false;  // a conv outside every tiled segment: the tiles cover the ghosts too
  int64_t tile_cover() const;  // rows the tiles cover: g.n_active when the ghosts can be skipped, else g.N
  DBuf<fp> tile_arena;
  struct TSeg {
    int first = 0, last = 0;
    std::vector<int> local, proxied, replay, fwd_gather, fwd_scatter, bwd_gather, gprox;
    std::vector<int> keep;  // local values the backward reads, kept graph-sized instead of replayed
    std::vector<int64_t> d_off, g_off;  // per value: offset of its tile buffer (-1: none)
    std::vector<int64_t> d_off_b;       // local values: data buffer in the backward pass (replayed values)
    // local gradients zeroed (offset, width) just before the backward of op j inside a tile, and the op
    // before whose backward the local energy gradient is seeded (#34: tile buffers overlap by lifetime)
    std::map<int, std::vector<std::pair<int64_t, int64_t>>> zero_at;
    int seed_at = -1;
    std::vector<std::pair<fp*, int64_t>> zero_block;  // graph-sized gradients first written in the block
    bool seed_energy = false;  // the energy value is local: seed its gradient per tile
  };
  std::vector<TSeg> tsegs;
  std::vector<int> tseg_first, tseg_last;  // per op: tiled segment starting / ending at it, or -1
  std::vector<fp*> grad_glob;              // per value: its graph-sized gradient buffer (planned values)
  bool energy_tiled = false;
  // every conv is tiled and nothing else reads Y: harmonics and dE/dY live per tile only (#26)
  bool y_tiled = false;
  int64_t tile_max_edges = 0;
  DBuf<int32_t> tile_rcv;  // receivers of the current tile's edges when the graph-sized array is dropped
  DBuf<fp> tile_y, tile_gy;
  std::vector<int64_t> row_ptr_h;  // host copy of the internal row_ptr (tile edge ranges)
  void build_tiles();  // on the device: each tile's edges stable-sorted by sender (#28)
  void build_sender_lists(int64_t R, const std::vector<int64_t>& seg, std::vector<Tile>& out, DBuf<int32_t>& snodes,
                          DBuf<int64_t>& sptr, DBuf<int32_t>& sedges, int64_t rows = -1);
  // Untiled runs: the conv sender pass in blocks of this many receivers (0: one pass), each block's senders
  // over its own edges as tiles do; better cache reuse of the receivers' gradients, for 4 bytes per edge (#36)
  // Regenerated edges (#35, engine.regen_edges): with the cell list of the neighbour search that built the graph
  // (set_cell_list), fully tiled plans drop the stored senders and image shifts and rebuild each tile's in the
  // same order whenever a pass needs them (tile_edges).
  int regen_mode = -1;  // -1: when tile lists are built lazily (memory is tight), 0 never, 1 always
  bool regen_want = false;  // this call: regenerate if the plan is fully tiled
  bool regen_active = false;
  int64_t cells_version = -1;
  DBuf<double> cl_pos, cl_xw;
  DBuf<int64_t> cl_sys, cl_bin, cl_order, cl_bstart;
  DBuf<int32_t> cl_wrap, cl_inv;
  DBuf<char> cl_tab;
  double cl_cut = 0;
  bool cl_self = false;
  DBuf<unsigned long long> rg_key, rg_key2;
  DBuf<int32_t> rg_val, rg_val2, rg_snd, rg_sh, tile_snd, tile_sh;
  DBuf<int64_t> rg_seg;
  DBuf<char> rg_tmp;
  void tile_edges(const Tile& t);
  // Domain decomposition (#38): this engine holds one rank's atoms, owned ones (receivers) and ghosts within one
  // cutoff of them (the recv_idx rows: no energy gradient seed; callers sum the owned node energies). The graph-sized input of every interaction
  // layer after the first is exchanged: its owned rows that are ghosts on other ranks are sent before that
  // layer's forward (ghost rows filled), and its ghost rows' gradients are returned to their owners after that
  // layer's backward (added there, zeroed here). The caller's callback moves the packed buffers between ranks.
  struct Halo {
    bool on = false;
    DBuf<uint8_t> ghost;  // per internal node
    std::vector<int64_t> send_off, recv_off;  // per peer, rows into send_idx / recv_idx (prefix offsets)
    DBuf<int32_t> send_idx, recv_idx;         // internal node indices
    fp* sendbuf = nullptr;
    fp* recvbuf = nullptr;
    int64_t cap = 0;                          // elements of each buffer
    std::function<void(int, int64_t)> cb;     // (0 forward, 1 reverse; row width)
  } halo;
  void halo_exchange(int v, bool reverse);
  // node values exchanged at op: in a layer after the first, the values op reads at edges' senders (conv's
  // features, edge_mlp's sender term), at their first such reader; with a halo set, or regardless (`any`)
  std::vector<int> halo_values(int op, bool any = false) const;
  void check_regen();  // TM_REGEN_CHECK: every tile's regenerated edges against the stored ones
  int64_t sender_chunk = 0;
  std::vector<Tile> chunks;
  DBuf<int32_t> c_snodes, c_sedges;
  DBuf<int64_t> c_sptr;
  int64_t chunk_key[2] = {-1, -1};
  void build_chunks() {
    if (chunk_key[0] == version && chunk_key[1] == sender_chunk && !chunks.empty()) return;
    const int64_t R = sender_chunk, T = (g.N + R - 1) / R;
    std::vector<int64_t> seg(size_t(T + 1));
    for (int64_t t = 0; t < T; ++t) seg[size_t(t)] = row_ptr_h[size_t(t * R)];
    seg[size_t(T)] = g.E;
    build_sender_lists(R, seg, chunks, c_snodes, c_sptr, c_sedges);
    chunk_key[0] = version;
    chunk_key[1] = sender_chunk;
  }
  // Memory/speed trade-offs, each on its own switch (#35):
  // lazy_mode: build each tile's sender lists in the backward pass instead of keeping them for every tile
  //   (-1 when the plan with kept lists would not fit, 0 never, 1 always);
  // narrow_keep: replaying tiled layers keep values up to this many columns instead of replaying their
  //   producers (0: replay everything);
  // recompute_inputs: rebuild a replaying tiled layer's graph-sized inputs that the ops before the first
  //   conv make from graph inputs alone just before its backward, instead of holding them;
  // regrow_tiles: when no tile size met the chooser's margin, grow the tiles on the next call from the free
  //   memory measured at the end of the first.
  int lazy_mode = -1;
  int64_t narrow_keep = 64;
  bool recompute_inputs = true;
  bool regrow_tiles = true;
  bool lazy_lists = false;
  DBuf<int32_t> lz_keys, lz_vals, lz_flag, ts_snodes, ts_sedges;
  DBuf<int64_t> lz_idx, ts_sptr;
  DBuf<char> lz_tmp;
  void tile_lists(const Tile& t);  // lazy_lists: this tile's sender lists into ts_* and the view
  bool choose_lazy(int64_t N, int64_t Ne, bool grads, int64_t rows);
  void tile_view(const Tile& t) {
    gv.N = t.n1 - t.n0;
    gv.n0 = t.n0;
    gv.NH = g.N;
    gv.E = g.E;
    gv.species.p = g.species.p + t.n0;
    gv.species_all.p = g.species.p;
    gv.row_ptr.p = g.row_ptr.p + t.n0;
    gv.node_perm.p = g.node_perm.p + t.n0;
    gv.sender.p = g.sender.p;
    gv.receiver.p = g.receiver.p;
    gv.r.p = g.r.p;
    gv.snodes.p = t_snodes.p + t.snode_off;
    gv.send_ptr.p = t_sptr.p + t.sptr_off;
    gv.send_edges32.p = t_sedges.p;
    gv.n_snd = t.nsnd;
    gv.elem_ptr_h.resize(g.elem_ptr_h.size());
    for (size_t k = 0; k < g.elem_ptr_h.size(); ++k)
      gv.elem_ptr_h[k] = std::min(std::max(g.elem_ptr_h[k], t.n0), t.n1) - t.n0;
  }
  // point local and proxied values of a tiled segment at their tile buffers, or proxied ones back
  // Kept values (#34) live in their graph-sized keep buffers tile by tile: the current tile's rows at
  // gv.n0 * width, in the tile's own block layout, so the forward writes them and the backward reads them in
  // place (no copies; #39). Nothing reads a keep buffer in graph row order.
  void tile_bind(const TSeg& ts, bool on, bool bwd = false) {
    for (int v : ts.local) {
      const int64_t d = bwd ? ts.d_off_b[size_t(v)] : ts.d_off[size_t(v)];
      values[size_t(v)].data.p = d >= 0 ? tile_arena.p + d : nullptr;
      values[size_t(v)].grad.p = ts.g_off[size_t(v)] >= 0 ? tile_arena.p + ts.g_off[size_t(v)] : nullptr;
    }
    if (on)
      for (int v : ts.keep) values[size_t(v)].data.p = keep_glob[size_t(v)] + gv.n0 * values[size_t(v)].width();
    for (int v : ts.proxied) {
      values[size_t(v)].data.p = on ? tile_arena.p + ts.d_off[size_t(v)] : data_cur[size_t(v)];
      if (ts.g_off[size_t(v)] >= 0)
        values[size_t(v)].grad.p = on ? tile_arena.p + ts.g_off[size_t(v)] : grad_glob[size_t(v)];
    }
  }
  // harmonics of the tile's edges into tile_y (and, in the backward pass, a zeroed tile_gy), bound as
  // value Y with the tile's first edge at row 0 (#26)
  void tile_sph(const Tile& t, bool bwd);
  // every op that reads edge geometry is tiled: vec, r, dE/dr and dE/dvec live per tile, forces and the
  // per-atom virial are accumulated tile by tile (#29)
  bool geo_tiled = false;
  DBuf<double> tile_vec, tile_r, tile_dvec, f_int, w_node;
  // node_virial: -1 (default) keep the per-atom virial buffer unless tile lists are built lazily, 0 never (each
  // tile adds its receivers' virials to per-system sums; up to 64 systems), 1 always (#35)
  int node_virial = -1;
  bool vir_per_sys = false;
  DBuf<double> tile_w, vir_acc;
  DBuf<fp> tile_gr;
  const double* cur_pos = nullptr;
  const double* cur_shifts = nullptr;
  // integer image shifts (#31): set per call; shifts are then int32 indices and the vectors are
  // indices times these row-vector cells (S x 3 x 3) of the receiver's system
  const double* image_cells = nullptr;
  bool graph_only = false;  // prepare_graph: rebuild (and keep the image shifts), then return (#32)
  // give back the node arena and tile buffers; the next plan sizes them again (#32)
  void release_workspace() {
    arena = DBuf<fp>();
    tile_arena = DBuf<fp>();
    tile_y = DBuf<fp>();
    tile_gy = DBuf<fp>();
    tile_rcv = DBuf<int32_t>();
    tile_vec = DBuf<double>();
    tile_r = DBuf<double>();
    tile_dvec = DBuf<double>();
    tile_gr = DBuf<fp>();
    plan_key[0] = -1;
    drop_graph();
  }
  const int32_t* cur_ishifts = nullptr;
  const double* cur_cells = nullptr;
  DBuf<double> st_cells;
  void tile_geom(const Tile& t, bool bwd);
  // copy the tile's rows of value v between its graph-sized buffer and its tile buffer (block by block)
  void tile_rows_copy(int v, const Tile& t, fp* graph, fp* tile, bool to_tile) {
    const DValue& d = values[size_t(v)];
    const int64_t nt = t.n1 - t.n0;
    auto one = [&](int64_t off, int64_t dim) {
      fp* gp = graph + g.N * off + t.n0 * dim;
      fp* tp = tile + nt * off;
      CK(cudaMemcpyAsync(to_tile ? tp : gp, to_tile ? gp : tp, size_t(nt * dim) * sizeof(fp),
                         cudaMemcpyDeviceToDevice, stream));
    };
    if (d.kind == Kind::NodeFeat)
      for (size_t k = 0; k < d.ir.b.size(); ++k) one(d.ir.b[k].off, d.ir.block_dim(int(k)));
    else
      one(0, d.cols);
  }
  std::vector<std::vector<int>> replay_before;  // per op: ops whose forward is replayed before its backward
  std::vector<fp*> data_fwd, data_rep;      // per value: forward and replay data buffers (planned values)
  std::vector<fp*> data_cur;                // per value: the one holding its data now (data_fwd, or data_rep after a replay)
  // returns the arena plus tile arena elements of the plan; dry: size it only (no allocation, no binding)
  int64_t plan(int64_t N, bool grads, int64_t tr, bool dry = false);
  void reorder_ops(bool tiled);
  bool auto_tile = true;          // tile only when the untiled plan does not fit (#27)
  int64_t active_tile_rows = 0;   // what the current plan uses
  int64_t choose_key[4] = {-1, -1, -1, -1}, chosen_rows = 0;
  // the estimate-based tile size was a fallback (nothing met the margin); the next call regrows the tiles from
  // the device memory actually left free once (#35)
  bool chosen_fallback = false, regrown = false;
  int64_t last_free_after = -1;  // device memory free at the end of the last fallback-tiled call
  // Keep instead of replay (#34): the tile values a tiled layer's backward reads are copied out to
  // graph-sized buffers in the forward pass and back in the backward pass, so no tile replays its forward.
  // keep_mode -1: when the plan with them fits (default), 0: always replay, 1: always keep.
  int keep_mode = [] {
    const char* e = std::getenv("TM_TILE_KEEP");
    return e ? (std::string(e) == "0" ? 0 : 1) : -1;
  }();
  uint32_t tile_keep = 0;  // bit k: tiled segment k keeps instead of replaying
  int64_t keep_key[5] = {-1, -1, -1, -1, -1};
  uint32_t keep_chosen = 0;
  std::vector<fp*> keep_glob;  // per value: its graph-sized kept copy
  uint32_t choose_keep(int64_t N, int64_t Ne, bool grads, int64_t rows);
  // Tiled geometry (#26/#29) recomputes edge geometry and harmonics per tile and per layer in both passes.
  // geo_mode -1: graph-sized geometry and harmonics when the plan with them fits (after keep_tiles; not with
  // lazy tile lists), 0: always graph-sized, 1: per tile whenever every layer is tiled (the old behaviour).
  bool tf32 = false;  // cuBLAS TF32 tensor-core math for the dense layers (opt-in, #39)
  int geo_mode = -1;
  bool geo_off = false;  // this call: geometry and harmonics graph-sized although every layer is tiled
  int64_t geo_key[6] = {-1, -1, -1, -1, -1, -1};
  bool geo_chosen = false;
  bool choose_geo(int64_t N, int64_t Ne, bool grads, int64_t rows);
  int64_t tiled_need(int64_t N, int64_t Ne, bool grads, int64_t rows);  // bytes of a tiled plan (dry run)
  int64_t choose_tile_rows(int64_t N, int64_t Ne, bool grads);
  // exact radial MLP (#23): Wm/dWm are graph-sized per exact radial op whatever the tiling, plus one shared
  // forward scratch of at most CRadial::chunk_edges edges; rex_need(E, Ne) is the planned total, rex_held(E) what
  // is allocated now
  DBuf<fp> rex_scratch;

  void require_usable() const {
    if (poisoned)
      throw std::runtime_error("CUDA engine is unusable after an allocation or runtime failure; reload the model");
  }
  void abort_compute(cudaStream_t user) noexcept {
    // Error-path only: finish any active capture before freeing/reusing its allocations.
    if (gstream) {
      cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(gstream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        cudaGraph_t abandoned = nullptr;
        cudaStreamEndCapture(gstream, &abandoned);
        if (abandoned) cudaGraphDestroy(abandoned);
      }
      cudaStreamSynchronize(gstream);
    }
    cudaStreamSynchronize(user);
    drop_graph();
    version = -1;
    prepared = false;
    plan_key[0] = -1;
    stream = user;
    if (blas) cublasSetStream(blas, user);
  }
  ~CudaEngineImpl() {
    // Also runs if the public constructor throws after acquiring only some of these resources.
    cudaSetDevice(device);
    cudaStreamSynchronize(stream);
    if (gstream) cudaStreamSynchronize(gstream);
    drop_graph();
    ops.clear();  // modules cannot be unloaded while kernels/graph launches are still in flight
    if (blas) cublasDestroy(blas);
    if (ev_in) cudaEventDestroy(ev_in);
    if (ev_out) cudaEventDestroy(ev_out);
    if (gstream) cudaStreamDestroy(gstream);
    // Buffer members are destroyed next, while this device is still current.
  }

  DValue& val(int id) { return values.at(size_t(id)); }
  void gemm(bool tA, bool tB, int64_t m, int64_t n, int64_t k, fp alpha, const fp* A,
            int64_t lda, const fp* B, int64_t ldb, fp beta, fp* C, int64_t ldc) {
    if (m == 0 || n == 0) return;
    // row-major C = op(A) op(B)  <=>  column-major C^T = op(B)^T op(A)^T
    CB(tm_gemm(blas, tB ? CUBLAS_OP_T : CUBLAS_OP_N, tA ? CUBLAS_OP_T : CUBLAS_OP_N, int(n), int(m), int(k), &alpha,
               B, int(ldb), A, int(lda), &beta, C, int(ldc)));
  }
};

namespace {

// ============================================================================ kernels
// row of edge e among the rows [0, n) of a CSR row_ptr: the last row starting at or before e, which skips
// empty rows (tiled plans keep no receiver array, #33)
__device__ __forceinline__ int64_t csr_row(const int64_t* __restrict__ row_ptr, int64_t n, int64_t e) {
  int64_t lo = 0, hi = n - 1;
  while (lo < hi) {
    const int64_t mid = (lo + hi + 1) >> 1;
    if (row_ptr[mid] <= e) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// image shift of edge ue: float64 vectors, or (ishifts != nullptr) integer image indices times the cell of
// the receiver's system (#31)
__device__ __forceinline__ double edge_shift(const double* __restrict__ shifts, const int32_t* __restrict__ ishifts,
                                             const double* __restrict__ cells, const int32_t* __restrict__ gsys,
                                             int32_t rint, int64_t ue, int k) {
  if (!ishifts) return shifts[3 * ue + k];
  const double* c = cells + 9 * int64_t(gsys[rint]);
  return double(ishifts[3 * ue]) * c[k] + double(ishifts[3 * ue + 1]) * c[3 + k] +
         double(ishifts[3 * ue + 2]) * c[6 + k];
}

// shift of internal edge e from engine-owned image indices (int8 or int32, internal order), same arithmetic
// as edge_shift (#32)
__device__ __forceinline__ double own_shift(const uint8_t* __restrict__ isp, const int8_t* __restrict__ is8,
                                            const int32_t* __restrict__ is32, const double* __restrict__ cells,
                                            const int32_t* __restrict__ gsys, int32_t rint, int64_t e, int k) {
  const double* c = cells + 9 * int64_t(gsys[rint]);
  double i0, i1, i2;
  if (isp) {
    const int code = isp[e];
    i0 = double(code / 9 - 1);
    i1 = double((code / 3) % 3 - 1);
    i2 = double(code % 3 - 1);
  } else {
    i0 = is8 ? double(is8[3 * e]) : double(is32[3 * e]);
    i1 = is8 ? double(is8[3 * e + 1]) : double(is32[3 * e + 1]);
    i2 = is8 ? double(is8[3 * e + 2]) : double(is32[3 * e + 2]);
  }
  return i0 * c[k] + i1 * c[3 + k] + i2 * c[6 + k];
}

__global__ void k_geom(int64_t N, int64_t E, const double* __restrict__ pos, const double* __restrict__ shifts,
                       const int32_t* __restrict__ ishifts, const double* __restrict__ cells,
                       const int32_t* __restrict__ gsys, const uint8_t* __restrict__ isp,
                       const int8_t* __restrict__ is8, const int32_t* __restrict__ is32,
                       const int64_t* __restrict__ node_perm, const int32_t* __restrict__ edge_perm,
                       const int32_t* __restrict__ snd, const int32_t* __restrict__ rcv,
                       double* vec, double* r, fp* Y, int L, int nY, int* error) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e < N && (!isfinite(pos[3 * e]) || !isfinite(pos[3 * e + 1]) || !isfinite(pos[3 * e + 2])))
    atomicOr(error, 1);
  if (e >= E) return;
  const int64_t ue = edge_perm ? edge_perm[e] : e;
  const int64_t s = node_perm[snd[e]], t = node_perm[rcv[e]];
  double v[3];
  int invalid = 0;
  for (int k = 0; k < 3; ++k) {
    const double sh = (isp || is8 || is32) ? own_shift(isp, is8, is32, cells, gsys, rcv[e], e, k)
                                    : edge_shift(shifts, ishifts, cells, gsys, rcv[e], ue, k);
    v[k] = pos[3 * t + k] - pos[3 * s + k] + sh;
    if (!isfinite(v[k]) || !isfinite(sh)) invalid |= 1;
  }
  double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (!isfinite(r2)) invalid |= 1;
  if (v[0] == 0 && v[1] == 0 && v[2] == 0) invalid |= 2;
  else if (r2 == 0) invalid |= 4;
  if (invalid) {
    atomicOr(error, invalid);
    // Keep unchecked asynchronous execution memory-safe (notably spline table indexing).
    // These outputs are invalid; the explicit checker reports the original geometry error.
    v[0] = 1; v[1] = v[2] = 0; r2 = 1;
  }
  const double len = sqrt(r2);
  for (int k = 0; k < 3; ++k) vec[3 * e + k] = v[k];
  r[e] = len;
  if (!Y) return;  // harmonics computed per tile instead (#26)
  const double inv = 1.0 / len;
  double Yl[kMaxY];
  sph::eval<double>(L, v[0] * inv, v[1] * inv, v[2] * inv, Yl);
  for (int k = 0; k < nY; ++k) Y[e * nY + k] = fp(Yl[k]);
}

// ---------------------------------------------------------------- per-tile geometry and forces (#29)
// vec and r of edges [e0, e0 + n) into tile buffers (row e - e0): the arithmetic and error flags of k_geom
__global__ void k_geom_tile(int64_t e0, int64_t n, const double* __restrict__ pos, const double* __restrict__ shifts,
                            const int32_t* __restrict__ ishifts, const double* __restrict__ cells,
                            const int32_t* __restrict__ gsys, const uint8_t* __restrict__ isp,
                            const int8_t* __restrict__ is8, const int32_t* __restrict__ is32, int64_t n0,
                            int64_t nt, const int64_t* __restrict__ row_ptr,
                            const int64_t* __restrict__ node_perm, const int32_t* __restrict__ edge_perm,
                            const int32_t* __restrict__ snd, const int32_t* __restrict__ rcv, double* vec, double* r,
                            int* error) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t e = e0 + i;
  const int64_t ue = edge_perm ? edge_perm[e] : e;
  const int32_t rint = rcv ? rcv[e] : int32_t(n0 + csr_row(row_ptr + n0, nt, e));
  const int64_t s = node_perm[snd[e]], t = node_perm[rint];
  double v[3];
  int invalid = 0;
  for (int k = 0; k < 3; ++k) {
    const double sh = (isp || is8 || is32) ? own_shift(isp, is8, is32, cells, gsys, rint, e, k)
                                    : edge_shift(shifts, ishifts, cells, gsys, rint, ue, k);
    v[k] = pos[3 * t + k] - pos[3 * s + k] + sh;
    if (!isfinite(v[k]) || !isfinite(sh)) invalid |= 1;
  }
  double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (!isfinite(r2)) invalid |= 1;
  if (v[0] == 0 && v[1] == 0 && v[2] == 0) invalid |= 2;
  else if (r2 == 0) invalid |= 4;
  if (invalid) {
    atomicOr(error, invalid);
    v[0] = 1; v[1] = v[2] = 0; r2 = 1;
  }
  for (int k = 0; k < 3; ++k) vec[3 * i + k] = v[k];
  r[i] = sqrt(r2);
}
// dE/dvec of the tile's edges (row e - e0) from its dE/dY and dE/dr: the per-edge arithmetic of k_dvec
__global__ void k_tile_dvec(int64_t n, const double* __restrict__ vec, const double* __restrict__ r,
                            const fp* __restrict__ gY, const fp* __restrict__ gr, double* dvec, int L, int nY) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double Yb[kMaxY], G[3 * kMaxY];
  double out[3] = {0, 0, 0};
  if (r[i] > 0) {
    double u[3];
    const double inv = 1.0 / r[i];
    for (int k = 0; k < 3; ++k) u[k] = vec[3 * i + k] * inv;
    sph::eval_grad<double>(L, u[0], u[1], u[2], 1.0 / r[i], Yb, G);
    for (int k = 0; k < nY; ++k) {
      const double w = gY[i * nY + k];
      out[0] += w * G[3 * k];
      out[1] += w * G[3 * k + 1];
      out[2] += w * G[3 * k + 2];
    }
    for (int k = 0; k < 3; ++k) out[k] += gr[i] * u[k];
  }
  for (int k = 0; k < 3; ++k) dvec[3 * i + k] = out[k];
}
// receivers of the tile: f[n] -= sum of dE/dvec over its edges, w[n] += sum vec (x) dE/dvec (fixed order)
__global__ void k_tile_recv_forces(int64_t nt, int64_t n0, const int64_t* __restrict__ row_ptr, int64_t e0,
                                   const double* __restrict__ vec, const double* __restrict__ dvec, double* f,
                                   double* w, bool set_w) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= nt) return;
  const int64_t n = n0 + j;
  double fs[3] = {0, 0, 0}, W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t e = row_ptr[n]; e < row_ptr[n + 1]; ++e) {
    const int64_t i = e - e0;
    for (int a = 0; a < 3; ++a) {
      fs[a] += dvec[3 * i + a];
      for (int b = 0; b < 3; ++b) W[3 * a + b] += vec[3 * i + a] * dvec[3 * i + b];
    }
  }
  for (int a = 0; a < 3; ++a) f[3 * n + a] -= fs[a];
  for (int k = 0; k < 9; ++k) w[9 * n + k] = (set_w ? 0.0 : w[9 * n + k]) + W[k];
}
// senders of the tile's edges: f[s] += sum of dE/dvec over its edges into the tile (fixed order)
__global__ void k_tile_send_forces(int64_t ns, const int32_t* __restrict__ snodes, const int64_t* __restrict__ sptr,
                                   const int32_t* __restrict__ sedges, int64_t e0, const double* __restrict__ dvec,
                                   double* f) {
  const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= ns) return;
  double fs[3] = {0, 0, 0};
  for (int64_t q = sptr[b]; q < sptr[b + 1]; ++q) {
    const int64_t i = sedges[q] - e0;
    for (int a = 0; a < 3; ++a) fs[a] += dvec[3 * i + a];
  }
  const int64_t s = snodes[b];
  for (int a = 0; a < 3; ++a) f[3 * s + a] += fs[a];
}
// internal-order forces to user order
__global__ void k_scatter3(int64_t N, const int64_t* __restrict__ perm, const double* __restrict__ f, double* out) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= N) return;
  const int64_t u = perm[j];
  for (int a = 0; a < 3; ++a) out[3 * u + a] = f[3 * j + a];
}

// engine-owned image indices packed into one byte per edge when every component is in [-1, 1] (#33)
__global__ void k_own_shifts_packed(int64_t n, const int32_t* __restrict__ edge_perm, const int32_t* __restrict__ src,
                                    uint8_t* o, int* wide) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const int64_t ue = edge_perm[e];
  const int32_t a = src[3 * ue], b = src[3 * ue + 1], c = src[3 * ue + 2];
  if (a < -1 || a > 1 || b < -1 || b > 1 || c < -1 || c > 1) atomicOr(wide, 1);
  else o[e] = uint8_t((a + 1) * 9 + (b + 1) * 3 + (c + 1));
}

// engine-owned image indices in internal edge order (#32); flags an index that does not fit int8
__global__ void k_own_shifts(int64_t n, const int32_t* __restrict__ edge_perm, const int32_t* __restrict__ src,
                             int8_t* o8, int32_t* o32, int* wide) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const int64_t ue = edge_perm[e];
  for (int k = 0; k < 3; ++k) {
    const int32_t v = src[3 * ue + k];
    if (o32) o32[3 * e + k] = v;
    else if (v < -127 || v > 127) atomicOr(wide, 1);
    else o8[3 * e + k] = int8_t(v);
  }
}

// ---------------------------------------------------------------- graph build on the device (#28)
__global__ void k_graph_check(int64_t N, int64_t E, int64_t S, int n_el, const int32_t* __restrict__ species,
                              const int32_t* __restrict__ system, const int32_t* __restrict__ snd,
                              const int32_t* __restrict__ rcv, int* err) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N && (species[i] < 0 || species[i] >= n_el || system[i] < 0 || system[i] >= S)) atomicOr(err, 1);
  if (i < E) {
    const int32_t s = snd[i], r = rcv[i];
    if (s < 0 || s >= N || r < 0 || r >= N) atomicOr(err, 2);
    else if (system[s] != system[r]) atomicOr(err, 4);
  }
}
__global__ void k_iota32(int64_t n, int32_t* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = int32_t(i);
}
__global__ void k_count(int64_t n, const int32_t* __restrict__ key, int32_t* cnt) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(&cnt[key[i]], 1);  // integer counts: order-independent
}
__global__ void k_widen(int64_t n, const int32_t* __restrict__ a, int64_t* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = a[i];
}
__global__ void k_scatter_inv(int64_t n, const int32_t* __restrict__ perm, int32_t* inv) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) inv[perm[i]] = int32_t(i);
}
__global__ void k_gather32(int64_t n, const int32_t* __restrict__ idx, const int32_t* __restrict__ src, int32_t* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = src[idx[i]];
}
// o[k] = inv[x[perm[k]]] (perm == nullptr: o[k] = inv[x[k]])
__global__ void k_remap32(int64_t n, const int32_t* __restrict__ perm, const int32_t* __restrict__ x,
                          const int32_t* __restrict__ inv, int32_t* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = inv[x[perm ? perm[i] : i]];
}
// tile sender lists: a run starts at every change of sender and at every tile start
__global__ void k_run_flags(int64_t n, const int32_t* __restrict__ key, int32_t* flag) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) flag[i] = i == 0 || key[i] != key[i - 1];
  if (i == n) flag[i] = 0;
}
__global__ void k_mark(int64_t T, const int64_t* __restrict__ seg, int64_t n, int32_t* flag) {
  const int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t < T && seg[t] < n) flag[seg[t]] = 1;
}
__global__ void k_runs(int64_t n, const int32_t* __restrict__ flag, const int64_t* __restrict__ idx,
                       const int32_t* __restrict__ key, int32_t* snodes, int64_t* sptr) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && flag[i]) {
    snodes[idx[i]] = key[i];
    sptr[idx[i]] = i;
  }
}
__global__ void k_gather64(int64_t n, const int64_t* __restrict__ idx, const int64_t* __restrict__ src, int64_t* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = src[idx[i]];
}

// unit vector of edge e exactly as k_geom forms it (v * (1 / len))
__device__ __forceinline__ void edge_unit(const double* __restrict__ vec, const double* __restrict__ r, int64_t e,
                                          double u[3]) {
  const double inv = 1.0 / r[e];
  for (int k = 0; k < 3; ++k) u[k] = vec[3 * e + k] * inv;
}

// harmonics of edges [e0, e0 + n) into Y[(e - e0) * nY], for one receiver tile (#26)
__global__ void k_sph_edges(int64_t e0, int64_t n, const double* __restrict__ vec, const double* __restrict__ r,
                            fp* Y, int L, int nY) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t e = e0 + i;
  double Yl[kMaxY], u[3];
  edge_unit(vec, r, e, u);
  sph::eval<double>(L, u[0], u[1], u[2], Yl);
  for (int k = 0; k < nY; ++k) Y[i * nY + k] = fp(Yl[k]);
}

// add dE/dY of edges [e0, e0 + n) (tile buffer, row e - e0) to dE/dvec (#26)
__global__ void k_dvec_add(int64_t e0, int64_t n, const double* __restrict__ vec, const double* __restrict__ r,
                           const fp* __restrict__ gY, double* gvec, int L, int nY) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t e = e0 + i;
  if (!(r[e] > 0)) return;
  double Yb[kMaxY], G[3 * kMaxY], u[3];
  double out[3] = {0, 0, 0};
  edge_unit(vec, r, e, u);
  sph::eval_grad<double>(L, u[0], u[1], u[2], 1.0 / r[e], Yb, G);
  for (int k = 0; k < nY; ++k) {
    const double w = gY[i * nY + k];
    out[0] += w * G[3 * k];
    out[1] += w * G[3 * k + 1];
    out[2] += w * G[3 * k + 2];
  }
  for (int k = 0; k < 3; ++k) gvec[3 * e + k] += out[k];
}

// gY == nullptr: dE/dY was already added to gvec per tile (#26); add only the dE/dr part
__global__ void k_dvec(int64_t E, const double* __restrict__ vec, const double* __restrict__ r,
                       const fp* __restrict__ gY, const fp* __restrict__ gr, double* gvec,
                       int L, int nY) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  double Yb[kMaxY], G[3 * kMaxY];
  double out[3] = {0, 0, 0};
  if (r[e] > 0) {
    double u[3];
    edge_unit(vec, r, e, u);
    if (gY) sph::eval_grad<double>(L, u[0], u[1], u[2], 1.0 / r[e], Yb, G);
    for (int k = 0; gY && k < nY; ++k) {
      const double w = gY[e * nY + k];
      out[0] += w * G[3 * k];
      out[1] += w * G[3 * k + 1];
      out[2] += w * G[3 * k + 2];
    }
    for (int k = 0; k < 3; ++k) out[k] += gr[e] * u[k];
  }
  for (int k = 0; k < 3; ++k) gvec[3 * e + k] = gY ? out[k] : gvec[3 * e + k] + out[k];
}

__global__ void k_forces(int64_t N, const int64_t* __restrict__ row_ptr,
                         const int64_t* __restrict__ send_ptr, const int32_t* __restrict__ send_edges,
                         const int64_t* __restrict__ node_perm, const double* __restrict__ gvec,
                         double* forces) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= N) return;
  double f[3] = {0, 0, 0};
  for (int64_t e = row_ptr[j]; e < row_ptr[j + 1]; ++e)
    for (int k = 0; k < 3; ++k) f[k] -= gvec[3 * e + k];
  for (int64_t q = send_ptr[j]; q < send_ptr[j + 1]; ++q) {
    const int64_t e = send_edges[q];
    for (int k = 0; k < 3; ++k) f[k] += gvec[3 * e + k];
  }
  const int64_t u = node_perm[j];
  for (int k = 0; k < 3; ++k) forces[3 * u + k] = f[k];
}

// fixed-order block reduction of NV values per thread into shared memory
template <int NV>
__device__ void block_reduce(double (&v)[NV], double* sh) {
  const int t = threadIdx.x, B = blockDim.x;
  for (int k = 0; k < NV; ++k) sh[k * B + t] = v[k];
  __syncthreads();
  for (int s = B / 2; s > 0; s >>= 1) {
    if (t < s)
      for (int k = 0; k < NV; ++k) sh[k * B + t] += sh[k * B + t + s];
    __syncthreads();
  }
  for (int k = 0; k < NV; ++k) v[k] = sh[k * B];
}
// one tile's receiver virials (wt, [nt][9]) added to their systems' sums (block per system, fixed order, #35)
__global__ void k_tile_sys_virial(int64_t nt, int64_t n0, const int32_t* __restrict__ system,
                                  const double* __restrict__ wt, double* acc) {
  extern __shared__ double sh[];
  const int s = blockIdx.x;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t j = threadIdx.x; j < nt; j += blockDim.x)
    if (system[n0 + j] == s)
      for (int k = 0; k < 9; ++k) W[k] += wt[9 * j + k];
  block_reduce<9>(W, sh);
  if (threadIdx.x == 0)
    for (int k = 0; k < 9; ++k) acc[9 * s + k] += W[k];
}
__global__ void k_sys_virial_sym(int64_t S, const double* __restrict__ acc, double* virial) {
  const int64_t s = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= S) return;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) virial[9 * s + 3 * a + b] = 0.5 * (acc[9 * s + 3 * a + b] + acc[9 * s + 3 * b + a]);
}

// per-system energy: block per system over its nodes (internal order)
__global__ void k_sys_energy(const int64_t* __restrict__ ptr, const int32_t* __restrict__ nodes,
                             const double* __restrict__ node_e, double* energy) {
  extern __shared__ double sh[];
  const int64_t s = blockIdx.x;
  double v[1] = {0};
  for (int64_t q = ptr[s] + threadIdx.x; q < ptr[s + 1]; q += blockDim.x) v[0] += node_e[nodes[q]];
  block_reduce<1>(v, sh);
  if (threadIdx.x == 0) energy[s] = v[0];
}

__global__ void k_sys_virial(const int64_t* __restrict__ ptr, const int32_t* __restrict__ edges,
                             const double* __restrict__ vec, const double* __restrict__ gvec,
                             double* virial) {
  extern __shared__ double sh[];
  const int64_t s = blockIdx.x;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t q = ptr[s] + threadIdx.x; q < ptr[s + 1]; q += blockDim.x) {
    const int64_t e = edges[q];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) W[3 * a + b] += vec[3 * e + a] * gvec[3 * e + b];
  }
  block_reduce<9>(W, sh);
  if (threadIdx.x == 0)
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) virial[9 * s + 3 * a + b] = 0.5 * (W[3 * a + b] + W[3 * b + a]);
}

// virial in two stages so a single large system uses many blocks: partial sums per (system, chunk), then a
// fixed-order sum over the chunks (deterministic; the chunk count depends only on the problem size)
__global__ void k_sys_virial_part(const int64_t* __restrict__ ptr, const int32_t* __restrict__ edges,
                                  const double* __restrict__ vec, const double* __restrict__ gvec,
                                  int chunks, double* part) {
  extern __shared__ double sh[];
  const int64_t s = blockIdx.x / chunks;
  const int c = blockIdx.x % chunks;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t q = ptr[s] + int64_t(c) * blockDim.x + threadIdx.x; q < ptr[s + 1];
       q += int64_t(chunks) * blockDim.x) {
    const int64_t e = edges[q];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) W[3 * a + b] += vec[3 * e + a] * gvec[3 * e + b];
  }
  block_reduce<9>(W, sh);
  if (threadIdx.x == 0)
    for (int k = 0; k < 9; ++k) part[blockIdx.x * 9 + k] = W[k];
}
__global__ void k_sys_virial_fin(int chunks, const double* __restrict__ part, double* virial) {
  const int64_t s = blockIdx.x;
  if (threadIdx.x >= 9) return;
  const int a = threadIdx.x / 3, b = threadIdx.x % 3;
  double wab = 0, wba = 0;
  for (int c = 0; c < chunks; ++c) {
    wab += part[(s * chunks + c) * 9 + 3 * a + b];
    wba += part[(s * chunks + c) * 9 + 3 * b + a];
  }
  virial[9 * s + 3 * a + b] = 0.5 * (wab + wba);
}

// virial per system from per-atom accumulators w (#29): fixed-order sum over the system's atoms, symmetrised
__global__ void k_sys_virial_nodes(const int64_t* __restrict__ ptr, const int32_t* __restrict__ nodes,
                                   const double* __restrict__ w, double* virial) {
  extern __shared__ double sh[];
  const int64_t s = blockIdx.x;
  double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int64_t q = ptr[s] + threadIdx.x; q < ptr[s + 1]; q += blockDim.x)
    for (int k = 0; k < 9; ++k) W[k] += w[9 * int64_t(nodes[q]) + k];
  block_reduce<9>(W, sh);
  if (threadIdx.x == 0)
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) virial[9 * s + 3 * a + b] = 0.5 * (W[3 * a + b] + W[3 * b + a]);
}

__global__ void k_cvt(int64_t n, const double* x, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = fp(x[i]);
}
__global__ void k_node_scatter(int64_t N, const int64_t* __restrict__ perm, const double* src,
                               double* dst) {
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < N) dst[perm[j]] = src[j];
}

// ---------------------------------------------------------------- simple node ops
__global__ void k_embed(int64_t N, int64_t D, const int32_t* species, const fp* table, fp* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * D) return;
  const int64_t n = i / D, d = i % D;
  o[i] = table[int64_t(species[n]) * D + d];
}
// Fused conv sender pass (#23 residual): flag[0] stays nonzero when every edge e = s->n has exactly one edge
// n->s with the exactly negated vector in row s (a full, symmetric neighbour list)
__global__ void k_sym_check(int64_t E, const int64_t* __restrict__ row_ptr, const int32_t* __restrict__ snd,
                            const int32_t* __restrict__ rcv, const double* __restrict__ vec, int* flag) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  const int32_t s = snd[e], n = rcv[e];
  const double x = vec[3 * e], y = vec[3 * e + 1], z = vec[3 * e + 2];
  int hits = 0;
  for (int64_t q = row_ptr[s]; q < row_ptr[s + 1]; ++q)
    hits += (snd[q] == n && vec[3 * q] == -x && vec[3 * q + 1] == -y && vec[3 * q + 2] == -z) ? 1 : 0;
  if (hits != 1) *flag = 0;
}
// dE/dH += the J receiver-chunk partials of the fused pass, in chunk order (deterministic)
__global__ void k_add_parts(int64_t n, int J, const fp* __restrict__ parts, fp* __restrict__ GH, const int* flag) {
  if (!*flag) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  fp v = 0;
  for (int j = 0; j < J; ++j) v += parts[int64_t(j) * n + i];
  GH[i] += v;
}
__global__ void k_bias(int64_t N, int mul, const fp* b, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N * mul) y[i] += b[i % mul];
}
// zero many buffers with one launch (gradient buffers are cleared at the start of every backward pass)
struct ZeroRegion {
  fp* p;
  int64_t n;
};
struct ZeroArgs {
  ZeroRegion r[48];
  int nr;
};
__global__ void k_zero_multi(ZeroArgs a) {
  const int ri = blockIdx.y;
  if (ri >= a.nr) return;
  fp* p = a.r[ri].p;
  const int64_t n = a.r[ri].n;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) p[i] = 0;
}

__global__ void k_fill(int64_t n, fp v, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = v;
}
__global__ void k_axpy(int64_t n, fp a, const fp* x, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}
__global__ void k_add(int64_t n, const fp* a, const fp* b, fp* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = a[i] + b[i];
}

__device__ __forceinline__ fp d_act(int fn, fp x) {
  switch (fn) {
    case 1: return x / (1.0 + exp(-x));
    case 2: return tanh(x);
    case 3: return fabs(x);
    case 4: return 1.0 / (1.0 + exp(-x));
    default: return x;
  }
}
__device__ __forceinline__ fp d_dact(int fn, fp x) {
  switch (fn) {
    case 1: {
      const fp s = 1.0 / (1.0 + exp(-x));
      return s * (1.0 + x * (1.0 - s));
    }
    case 2: {
      const fp t = tanh(x);
      return 1.0 - t * t;
    }
    case 3: return x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0);
    case 4: {
      const fp s = 1.0 / (1.0 + exp(-x));
      return s * (1.0 - s);
    }
    default: return 1.0;
  }
}
__global__ void k_act(int64_t n, int fn, fp cst, const fp* x, fp* y) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = cst * d_act(fn, x[i]);
}
__global__ void k_act_bwd(int64_t n, int fn, fp cst, const fp* x, const fp* gy,
                          fp* gx) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) gx[i] += gy[i] * cst * d_dact(fn, x[i]);
}

// gate: thread per (node, gated channel); scalars handled by thread u < ns
struct GateDev {
  int ns, S0, n_g, fs, fg;
  fp cs, cg;
  const int64_t *in_off, *out_off;
  const int32_t *d, *mul, *goff;
};
__global__ void k_gate(int64_t N, GateDev G, const fp* x, const fp* gy, fp* y,
                       fp* gx) {
  const int64_t n = blockIdx.x;
  const fp* s = x + n * G.S0;
  for (int u = threadIdx.x; u < G.ns; u += blockDim.x) {
    if (!gy) y[n * G.ns + u] = G.cs * d_act(G.fs, s[u]);
    else gx[n * G.S0 + u] += gy[n * G.ns + u] * G.cs * d_dact(G.fs, s[u]);
  }
  for (int k = 0; k < G.n_g; ++k) {
    const int64_t d = G.d[k], mul = G.mul[k];
    const fp* xb = x + N * G.in_off[k] + n * d * mul;
    for (int64_t u = threadIdx.x; u < mul; u += blockDim.x) {
      const fp z = s[G.ns + G.goff[k] + u];
      const fp a = G.cg * d_act(G.fg, z);
      if (!gy) {
        fp* yb = y + N * G.out_off[k] + n * d * mul;
        for (int64_t m = 0; m < d; ++m) yb[m * mul + u] = xb[m * mul + u] * a;
      } else {
        const fp* gyb = gy + N * G.out_off[k] + n * d * mul;
        fp* gxb = gx + N * G.in_off[k] + n * d * mul;
        fp acc = 0;
        for (int64_t m = 0; m < d; ++m) {
          gxb[m * mul + u] += gyb[m * mul + u] * a;
          acc += gyb[m * mul + u] * xb[m * mul + u];
        }
        gx[n * G.S0 + G.ns + G.goff[k] + u] += acc * G.cg * d_dact(G.fg, z);
      }
    }
  }
}

// nl_gate (#23): the NonLinear block's node_div -> add -> gate in one pass, y = gate(x) with
// x = m1 / (a rho + b) + res; res holds only some of x's blocks (r_off: its block offset per gated block, -1 none;
// r0: for x's scalar block 0). One thread block per node, threads over channels as k_gate.
struct NlGateDev {
  int64_t r0;
  const int64_t* r_off;
  fp a, b;
};
__global__ void k_nl_gate(int64_t N, GateDev G, NlGateDev R, const fp* m1, const fp* rho, const fp* res, fp* y) {
  const int64_t n = blockIdx.x;
  const fp inv = 1.0 / (R.a * rho[n] + R.b);
  const fp* s = m1 + n * G.S0;
  const fp* s_r = R.r0 >= 0 ? res + N * R.r0 + n * G.S0 : nullptr;
  for (int u = threadIdx.x; u < G.ns; u += blockDim.x) {
    const fp x = s_r ? s[u] * inv + s_r[u] : s[u] * inv;
    y[n * G.ns + u] = G.cs * d_act(G.fs, x);
  }
  for (int k = 0; k < G.n_g; ++k) {
    const int64_t d = G.d[k], mul = G.mul[k];
    const fp* xb = m1 + N * G.in_off[k] + n * d * mul;
    const fp* qb = R.r_off[k] >= 0 ? res + N * R.r_off[k] + n * d * mul : nullptr;
    fp* yb = y + N * G.out_off[k] + n * d * mul;
    for (int64_t u = threadIdx.x; u < mul; u += blockDim.x) {
      const int64_t q = G.ns + G.goff[k] + u;
      const fp z = s_r ? s[q] * inv + s_r[q] : s[q] * inv;
      const fp a = G.cg * d_act(G.fg, z);
      if (qb)
        for (int64_t m = 0; m < d; ++m) yb[m * mul + u] = (xb[m * mul + u] * inv + qb[m * mul + u]) * a;
      else
        for (int64_t m = 0; m < d; ++m) yb[m * mul + u] = (xb[m * mul + u] * inv) * a;
    }
  }
}
// backward: dE/dm1 = dE/dx / (a rho + b), dE/dres = dE/dx, dE/drho = -a / (a rho + b) sum dE/dx m1 / (a rho + b);
// set_*: the first writer overwrites instead of accumulating (every element is written exactly once)
__global__ void k_nl_gate_bwd(int64_t N, GateDev G, NlGateDev R, const fp* m1, const fp* rho, const fp* res,
                              const fp* gy, fp* gm, fp* gr, fp* grho, bool set_m, bool set_r, bool set_rho) {
  __shared__ fp wsum[32];
  const int64_t n = blockIdx.x;
  const fp inv = 1.0 / (R.a * rho[n] + R.b);
  const fp* s = m1 + n * G.S0;
  const fp* s_r = R.r0 >= 0 ? res + N * R.r0 + n * G.S0 : nullptr;
  fp* gs = gm ? gm + n * G.S0 : nullptr;
  fp* gs_r = s_r && gr ? gr + N * R.r0 + n * G.S0 : nullptr;
  fp racc = 0;
  for (int u = threadIdx.x; u < G.ns; u += blockDim.x) {
    const fp xm = s[u] * inv;
    const fp gx = gy[n * G.ns + u] * G.cs * d_dact(G.fs, s_r ? xm + s_r[u] : xm);
    racc += gx * xm;
    if (gs) gs[u] = (set_m ? fp(0) : gs[u]) + gx * inv;
    if (gs_r) gs_r[u] = (set_r ? fp(0) : gs_r[u]) + gx;
  }
  for (int k = 0; k < G.n_g; ++k) {
    const int64_t d = G.d[k], mul = G.mul[k];
    const fp* xb = m1 + N * G.in_off[k] + n * d * mul;
    const fp* qb = R.r_off[k] >= 0 ? res + N * R.r_off[k] + n * d * mul : nullptr;
    const fp* gyb = gy + N * G.out_off[k] + n * d * mul;
    fp* gmb = gm ? gm + N * G.in_off[k] + n * d * mul : nullptr;
    fp* grb = qb && gr ? gr + N * R.r_off[k] + n * d * mul : nullptr;
    for (int64_t u = threadIdx.x; u < mul; u += blockDim.x) {
      const int64_t q = G.ns + G.goff[k] + u;
      const fp zm = s[q] * inv;
      const fp z = s_r ? zm + s_r[q] : zm;
      const fp a = G.cg * d_act(G.fg, z);
      fp acc = 0;
      for (int64_t m = 0; m < d; ++m) {
        const int64_t i = m * mul + u;
        const fp xm = xb[i] * inv;
        const fp gx = gyb[i] * a;
        acc += gyb[i] * (qb ? xm + qb[i] : xm);
        racc += gx * xm;
        if (gmb) gmb[i] = (set_m ? fp(0) : gmb[i]) + gx * inv;
        if (grb) grb[i] = (set_r ? fp(0) : grb[i]) + gx;
      }
      const fp gz = acc * G.cg * d_dact(G.fg, z);
      racc += gz * zm;
      if (gs) gs[q] = (set_m ? fp(0) : gs[q]) + gz * inv;
      if (gs_r) gs_r[q] = (set_r ? fp(0) : gs_r[q]) + gz;
    }
  }
  if (!grho) return;  // uniform
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) racc += __shfl_down_sync(0xffffffffu, racc, o);
  if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = racc;
  __syncthreads();
  if (threadIdx.x == 0) {
    fp t = 0;
    for (int w = 0; w < int(blockDim.x >> 5); ++w) t += wsum[w];  // fixed order: deterministic
    grho[n] = (set_rho ? fp(0) : grho[n]) + -R.a * t * inv;
  }
}

// node_div over a whole feature value: nb blocks with (off, width) per node.
// One thread block per node; threads stride over the node's features (coalesced).
__global__ void k_node_div(int64_t N, int nb, const int64_t* boff, const int64_t* bw, fp a,
                           fp b, const fp* rho, const fp* x, fp* y) {
  const int64_t n = blockIdx.x;
  const fp inv = 1.0 / (a * rho[n] + b);
  for (int k = 0; k < nb; ++k) {
    const int64_t base = N * boff[k] + n * bw[k];
    for (int64_t q = threadIdx.x; q < bw[k]; q += blockDim.x) y[base + q] = x[base + q] * inv;
  }
}
__global__ void k_node_div_bwd(int64_t N, int nb, const int64_t* boff, const int64_t* bw, fp a,
                               fp b, const fp* rho, const fp* y, const fp* gy,
                               fp* gx, fp* grho, bool set_gx) {
  __shared__ fp wsum[32];
  const int64_t n = blockIdx.x;
  const fp inv = 1.0 / (a * rho[n] + b);
  fp acc = 0;
  for (int k = 0; k < nb; ++k) {
    const int64_t base = N * boff[k] + n * bw[k];
    for (int64_t q = threadIdx.x; q < bw[k]; q += blockDim.x) {
      if (gx) gx[base + q] = (set_gx ? fp(0) : gx[base + q]) + gy[base + q] * inv;
      acc += gy[base + q] * y[base + q];
    }
  }
  if (!grho) return;  // uniform
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    fp t = 0;
    for (int w = 0; w < int(blockDim.x >> 5); ++w) t += wsum[w];  // fixed order: deterministic
    grho[n] += -a * t * inv;
  }
}

// Vectorised node_div (#23 density follow-up, TM_NODE_DIV=0 for the kernels above): the block table is a
// kernel argument (no int64 loads per block), and the node's features move as 16-byte vectors (float4 / double2)
// when every block offset and width is a multiple of the vector width and the buffers are 16-byte aligned.
// The per-node sum of the backward is reduced in the same fixed order as k_node_div_bwd (per-thread partials,
// warp shuffle, warps in order), but each thread's partial covers V consecutive elements, so the rounding
// differs from the scalar kernel.
constexpr int kNdMaxBlocks = 8;
struct NdBlocks {
  int nb;
  int64_t off[kNdMaxBlocks], w[kNdMaxBlocks];  // in vectors of V elements
};
template <int V> struct NdVec;
template <> struct NdVec<4> { using T = float4; };
template <> struct NdVec<2> { using T = double2; };
__device__ __forceinline__ float4 nd_scale(float4 v, float s) { return make_float4(v.x * s, v.y * s, v.z * s, v.w * s); }
__device__ __forceinline__ double2 nd_scale(double2 v, double s) { return make_double2(v.x * s, v.y * s); }
__device__ __forceinline__ float nd_dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ double nd_dot(double2 a, double2 b) { return a.x * b.x + a.y * b.y; }
__device__ __forceinline__ float4 nd_fma(float4 g, float s, float4 c) {
  return make_float4(c.x + g.x * s, c.y + g.y * s, c.z + g.z * s, c.w + g.w * s);
}
__device__ __forceinline__ double2 nd_fma(double2 g, double s, double2 c) { return make_double2(c.x + g.x * s, c.y + g.y * s); }

template <int V>
__global__ void k_node_div_v(int64_t N, NdBlocks B, fp a, fp b, const fp* __restrict__ rho, const fp* __restrict__ x,
                             fp* __restrict__ y) {
  using T = typename NdVec<V>::T;
  const int64_t n = blockIdx.x;
  const fp inv = fp(1) / (a * rho[n] + b);
  const T* xv = reinterpret_cast<const T*>(x);
  T* yv = reinterpret_cast<T*>(y);
  for (int k = 0; k < B.nb; ++k) {
    const int64_t base = N * B.off[k] + n * B.w[k];
    for (int64_t q = threadIdx.x; q < B.w[k]; q += blockDim.x) yv[base + q] = nd_scale(xv[base + q], inv);
  }
}
// The edge_sum backward of rho's producer, fused into the node_div backward (TM_NODE_DIV=2, the default, when
// rho has no other consumer and the plan is untiled): dE/dr[e] += dE/drho[n] * d(rho column)/dr for the node's
// edges, with the same dE/drho value and the same per-edge arithmetic as k_edge_sum's backward.
struct NdEdgeSum {
  const fp* Wm = nullptr;  // exact radial MLP: materialised value / d/dr ([E, n_out]); else the spline table
  const fp* dWm = nullptr;
  int64_t col = 0;
  const int64_t* row_ptr = nullptr;
  const int32_t *snd = nullptr, *species = nullptr, *species_r = nullptr;
  const double* r = nullptr;
  fp* gr = nullptr;
};
template <int V, bool ES = false>
__global__ void k_node_div_bwd_v(int64_t N, NdBlocks B, fp a, fp b, const fp* __restrict__ rho, const fp* __restrict__ y,
                                 const fp* __restrict__ gy, fp* gx, fp* grho, bool set_gx, DSpline sp,
                                 NdEdgeSum es) {
  using T = typename NdVec<V>::T;
  __shared__ fp wsum[32];
  __shared__ fp go_s;
  const int64_t n = blockIdx.x;
  const fp inv = fp(1) / (a * rho[n] + b);
  const T* yv = reinterpret_cast<const T*>(y);
  const T* gyv = reinterpret_cast<const T*>(gy);
  T* gxv = reinterpret_cast<T*>(gx);
  fp acc = 0;
  for (int k = 0; k < B.nb; ++k) {
    const int64_t base = N * B.off[k] + n * B.w[k];
    for (int64_t q = threadIdx.x; q < B.w[k]; q += blockDim.x) {
      const T g = gyv[base + q];
      if (gx) gxv[base + q] = set_gx ? nd_scale(g, inv) : nd_fma(g, inv, gxv[base + q]);
      if (grho) acc += nd_dot(g, yv[base + q]);
    }
  }
  if (!grho) return;  // uniform
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    fp t = 0;
    for (int w = 0; w < int(blockDim.x >> 5); ++w) t += wsum[w];  // fixed order: deterministic
    if constexpr (ES) go_s = fp(0) + -a * t * inv;  // as the zeroed rho gradient plus this op's term
    else grho[n] += -a * t * inv;
  }
  if constexpr (ES) {
    __syncthreads();
    const fp go = go_s;
    for (int64_t e = es.row_ptr[n] + threadIdx.x; e < es.row_ptr[n + 1]; e += blockDim.x) {
      if (es.Wm) {
        if (es.r[e] >= sp.r_cut) continue;
        es.gr[e] += go * es.dWm[e * sp.n_out + es.col];
        continue;
      }
      const fp* row;
      fp tt, ih;
      if (!sp.locate(es.species[es.snd[e]], es.species_r[n], es.r[e], row, tt, ih)) continue;
      es.gr[e] += go * sp.der(row, tt, ih, es.col);
    }
  }
}

// node_div forward with rho's edge_sum forward fused in (TM_NODE_DIV=2, untiled plans without checkpointing):
// warp 0 sums the node's edges exactly as k_edge_sum's warp does (lane stride, then the same shuffle tree), writes
// rho[n] and the other warps wait for 1 / (a rho + b).
template <int V>
__global__ void k_node_div_es_v(int64_t N, NdBlocks B, fp a, fp b, fp* __restrict__ rho, const fp* __restrict__ x,
                                fp* __restrict__ y, DSpline sp, NdEdgeSum es) {
  using T = typename NdVec<V>::T;
  __shared__ fp inv_s;
  const int64_t n = blockIdx.x;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    fp s = 0;
    for (int64_t e = es.row_ptr[n] + lane; e < es.row_ptr[n + 1]; e += 32) {
      if (es.Wm) {
        if (es.r[e] >= sp.r_cut) continue;
        s += es.Wm[e * sp.n_out + es.col];
        continue;
      }
      const fp* row;
      fp t, ih;
      if (!sp.locate(es.species[es.snd[e]], es.species_r[n], es.r[e], row, t, ih)) continue;
      s += sp.val(row, t, es.col);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) {
      rho[n] = s;
      inv_s = fp(1) / (a * s + b);
    }
  }
  __syncthreads();
  const fp inv = inv_s;
  const T* xv = reinterpret_cast<const T*>(x);
  T* yv = reinterpret_cast<T*>(y);
  for (int k = 0; k < B.nb; ++k) {
    const int64_t base = N * B.off[k] + n * B.w[k];
    for (int64_t q = threadIdx.x; q < B.w[k]; q += blockDim.x) yv[base + q] = nd_scale(xv[base + q], inv);
  }
}

// one warp per node: lanes stride over the node's edges, fixed-order shuffle sum (deterministic)
__device__ __forceinline__ fp warp_sum(fp s) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  return s;
}
// Wm/dWm (exact radial MLP, #23): materialised [E, sp.n_out] values and d/dr instead of the table
__global__ void k_edge_sum(int64_t N, DSpline sp, const fp* Wm, const fp* dWm, int64_t col, const int64_t* row_ptr,
                           const int32_t* snd, const int32_t* species, const int32_t* species_r,
                           const double* r, const fp* go, fp* rho, fp* gr) {
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  fp s = 0;
  for (int64_t e = row_ptr[n] + lane; e < row_ptr[n + 1]; e += 32) {
    if (Wm) {
      if (r[e] >= sp.r_cut) continue;
      if (go) gr[e] += go[n] * dWm[e * sp.n_out + col];
      else s += Wm[e * sp.n_out + col];
      continue;
    }
    const fp* row;
    fp t, ih;
    if (!sp.locate(species[snd[e]], species_r[n], r[e], row, t, ih)) continue;
    if (go) gr[e] += go[n] * sp.der(row, t, ih, col);
    else s += sp.val(row, t, col);
  }
  if (!go) {
    s = warp_sum(s);
    if (lane == 0) rho[n] = s;
  }
}

struct ZblParams {
  double c[4];
  double a_exp, a_pref, r_cut;
  int p;
  int skip;  // TM_ZBL_SKIP (default 1): return before the exponentials beyond the covalent radii (exact zeros)
  const double* radii;
  const double* Z;
};
__device__ void d_poly_cutoff(double r, double r_max, int p, double& f, double& df) {
  if (r >= r_max) {
    f = df = 0;
    return;
  }
  const double u = r / r_max, up = pow(u, double(p));
  const double c1 = (p + 1.0) * (p + 2.0) / 2.0, c2 = p * (p + 2.0), c3 = p * (p + 1.0) / 2.0;
  f = 1.0 - c1 * up + c2 * up * u - c3 * up * u * u;
  df = u == 0 ? 0.0 : (-c1 * p * up / u + c2 * (p + 1) * up - c3 * (p + 2) * up * u) / r_max;
}
__device__ void d_zbl(const ZblParams& z, int si, int ri, double r, double& V, double& dV) {
  V = dV = 0;
  if (r >= z.r_cut) return;
  if (z.skip && r >= z.radii[si] + z.radii[ri]) return;
  const double B[4] = {3.2, 0.9423, 0.4028, 0.2016};
  const double Zu = z.Z[si], Zv = z.Z[ri];
  const double a = z.a_pref * 0.529 / (pow(Zu, z.a_exp) + pow(Zv, z.a_exp));
  double phi = 0, dphi = 0;
  for (int k = 0; k < 4; ++k) {
    const double t = z.c[k] * exp(-B[k] * r / a);
    phi += t;
    dphi += -B[k] / a * t;
  }
  double env, denv;
  d_poly_cutoff(r, z.radii[si] + z.radii[ri], z.p, env, denv);
  const double pre = 0.5 * 14.3996 * Zu * Zv;
  V = pre * phi / r * env;
  dV = pre * ((dphi / r - phi / (r * r)) * env + phi / r * denv);
}
__global__ void k_zbl(int64_t N, ZblParams z, const int64_t* row_ptr, const int32_t* snd,
                      const int32_t* species, const int32_t* species_r, const double* r, const fp* go,
                      fp* o, fp* gr) {
  const int64_t n = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  fp s = 0;
  for (int64_t e = row_ptr[n] + lane; e < row_ptr[n + 1]; e += 32) {
    double V, dV;
    d_zbl(z, species[snd[e]], species_r[n], r[e], V, dV);
    if (go && (!z.skip || dV != 0)) gr[e] += go[n] * dV;
    s += V;
  }
  if (!go) {
    s = warp_sum(s);
    if (lane == 0) o[n] = s;
  }
}

__global__ void k_energy_final(int64_t N, double scale, double shift, const double* e0,
                               const int32_t* species, fp* o, double* final) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < N) {
    final[n] = e0[species[n]] + scale * double(o[n]) + shift;
    o[n] = fp(final[n]);
  }
}
__global__ void k_energy_add(int64_t N, const fp* x, fp* o, double* final) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < N) {
    final[n] += double(x[n]);
    o[n] = fp(final[n]);
  }
}

// ---------------------------------------------------------------- edge MLP (Att block)
struct BasisDev {
  int basis, n_basis, cut_p, transform, apply_cutoff;
  fp prefactor, gcoeff, cut_rmax, tq, tp, ta, talpha;
  const fp* bw;
  const fp* radii;
};
__device__ void d_basis(const BasisDev& B, double r, int s, int t, fp* f, fp* df) {
  double c, dc;
  d_poly_cutoff(r, B.cut_rmax, B.cut_p, c, dc);
  fp x = r, dx = 1;
  if (B.transform == 1) {
    const fp r0 = 0.5 * (B.radii[s] + B.radii[t]), u = r / r0;
    const fp A = B.ta * pow(u, B.tq), Bq = 1 + pow(u, B.tq - B.tp);
    const fp dA = B.ta * B.tq * pow(u, B.tq - 1) / r0;
    const fp dB = (B.tq - B.tp) * pow(u, B.tq - B.tp - 1) / r0;
    const fp fq = A / Bq, dfq = (dA * Bq - A * dB) / (Bq * Bq);
    x = 1 / (1 + fq);
    dx = -dfq * x * x;
  } else if (B.transform == 2) {
    const fp r0 = B.radii[s] + B.radii[t];
    const fp p0 = 0.75 * r0, p1 = (4.0 / 3.0) * r0, m = 0.5 * (p0 + p1);
    const fp al = B.talpha / (p1 - p0), th = tanh(al * (r - m)), sx = 0.5 * (1 + th);
    x = p0 + (r - p0) * sx;
    dx = sx + (r - p0) * 0.5 * al * (1 - th * th);
  }
  if (B.basis == 0) {
    for (int k = 0; k < B.n_basis; ++k) {
      const fp w = B.bw[k], wx = w * x;
      fp b, db;
      if (fabs(wx) < 1e-6) {
        b = B.prefactor * w * (1 - wx * wx / 6);
        db = B.prefactor * w * (-w * wx / 3);
      } else {
        b = B.prefactor * sin(wx) / x;
        db = B.prefactor * (w * cos(wx) * x - sin(wx)) / (x * x);
      }
      f[k] = b;
      df[k] = db;
    }
  } else if (B.basis == 1) {
    for (int k = 0; k < B.n_basis; ++k) {
      const fp d = x - B.bw[k];
      f[k] = exp(B.gcoeff * d * d);
      df[k] = 2 * B.gcoeff * d * f[k];
    }
  } else {
    fp T0 = 1, T1 = x, U0 = 1, U1 = 2 * x;
    for (int n = 1; n <= B.n_basis; ++n) {
      f[n - 1] = T1;
      df[n - 1] = n * U0;
      const fp T2 = 2 * x * T1 - T0, U2 = 2 * x * U1 - U0;
      T0 = T1; T1 = T2; U0 = U1; U1 = U2;
    }
  }
  for (int k = 0; k < B.n_basis; ++k) {
    const fp b = f[k], db = df[k] * dx;
    if (B.apply_cutoff) {
      f[k] = b * c;
      df[k] = db * c + b * dc;
    } else {
      df[k] = db;
    }
  }
}
__global__ void k_mlp_feats(int64_t E, BasisDev B, const int32_t* snd, const int32_t* rcv,
                            const int32_t* species, const double* r, fp* F, fp* dF,
                            fp* cut, fp* dcut) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  d_basis(B, r[e], species[snd[e]], species[rcv[e]], F + e * B.n_basis, dF + e * B.n_basis);
  double c, dc;
  d_poly_cutoff(r[e], B.cut_rmax, B.cut_p, c, dc);
  cut[e] = c;
  dcut[e] = dc;
}
__global__ void k_mlp_addnodes(int64_t E, int64_t H, const int32_t* snd, const int32_t* rcv,
                               const fp* A, const fp* Bn, fp* Z) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= E * H) return;
  const int64_t e = i / H, k = i % H;
  Z[i] += A[int64_t(snd[e]) * H + k] + Bn[int64_t(rcv[e]) * H + k];
}
__global__ void k_mlp_out(int64_t E, int64_t K, fp r_max, int apply_cutoff, const double* r,
                          const fp* cut, const fp* Hl, fp* R) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= E * K) return;
  const int64_t e = i / K;
  const fp m = r[e] < r_max ? (apply_cutoff ? 1.0 : cut[e]) : 0.0;
  R[i] = m * Hl[i];
}
// G = mask * GR; dE/dr += dcut * <GR, Hl> (when the cutoff multiplies the output)
__global__ void k_mlp_gout(int64_t E, int64_t K, fp r_max, int apply_cutoff, const double* r,
                           const fp* cut, const fp* dcut, const fp* GR,
                           const fp* Hl, fp* G, fp* gr) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  const bool on = r[e] < r_max;
  const fp m = on ? (apply_cutoff ? 1.0 : cut[e]) : 0.0;
  fp acc = 0;
  for (int64_t k = 0; k < K; ++k) {
    G[e * K + k] = m * GR[e * K + k];
    acc += GR[e * K + k] * Hl[e * K + k];
  }
  if (on && !apply_cutoff) gr[e] += dcut[e] * acc;
}
__global__ void k_mlp_dact(int64_t n, int fn, fp cst, const fp* Z, fp* G) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) G[i] *= cst * d_dact(fn, Z[i]);
}
__global__ void k_mlp_gr(int64_t E, int nb, const fp* gF, const fp* dF, fp* gr) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  fp acc = 0;
  for (int k = 0; k < nb; ++k) acc += gF[e * nb + k] * dF[e * nb + k];
  gr[e] += acc;
}
// ---- lean edge MLP (#23 att, TM_ATT_MLP=0 disables): the output layer's GEMM writes R directly. The output mask
// m_e (0 past r_max, cut(r) when the cutoff multiplies the output) scales the last hidden activation's rows
// instead of the [E, K] output, so neither the [E, K] pre-activation, its copy nor the [E, K] gradients exist.
__device__ __forceinline__ fp mlp_mask(double r, fp r_max, int apply_cutoff, fp c) {
  return r < r_max ? (apply_cutoff ? fp(1) : c) : fp(0);
}
// Z (+)= A[snd] + B[rcv] (when A), then H = mask * cst * act(Z) (mask when `masked`; act < 0: identity)
__global__ void k_mlp_act_fused(int64_t E, int64_t H, const int32_t* snd, const int32_t* rcv, const fp* A,
                                const fp* Bn, int fn, fp cst, int masked, fp r_max, int apply_cutoff,
                                const double* r, const fp* cut, fp* Z, fp* Hs) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= E * H) return;
  const int64_t e = i / H, k = i % H;
  fp z = Z[i];
  if (A) {
    z += A[int64_t(snd[e]) * H + k] + Bn[int64_t(rcv[e]) * H + k];
    Z[i] = z;
  }
  fp h = fn >= 0 ? cst * d_act(fn, z) : z;
  if (masked) h = mlp_mask(r[e], r_max, apply_cutoff, cut[e]) * h;
  Hs[i] = h;
}
// P = dE/d(masked last hidden activation) = GR W_out^T [E, w]: G = mask * P * cst * act'(Z), and (cutoff on the
// output) dE/dr += dcut * <P, cst * act(Z)> (= dcut * <GR, unmasked output>). One warp per edge.
__global__ void k_mlp_gact_last(int64_t E, int w, int fn, fp cst, fp r_max, int apply_cutoff, const double* r,
                                const fp* cut, const fp* dcut, const fp* P, const fp* Z, fp* G, fp* gr) {
  const int64_t e = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (e >= E) return;
  const bool on = r[e] < r_max;
  const fp m = on ? (apply_cutoff ? fp(1) : cut[e]) : fp(0);
  const bool want = on && !apply_cutoff;
  fp acc = 0;
  for (int k = lane; k < w; k += 32) {
    const int64_t i = e * w + k;
    const fp p = P[i], z = Z[i];
    if (want) acc += p * (fn >= 0 ? cst * d_act(fn, z) : z);
    fp g = m * p;
    if (fn >= 0) g *= cst * d_dact(fn, z);
    G[i] = g;
  }
  if (want) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) gr[e] += dcut[e] * acc;
  }
}
// gA[n] += sum over edges sent by n; gB[n] += sum over edges received by n
__global__ void k_mlp_gnodes(int64_t N, int64_t H, const int64_t* send_ptr, const int32_t* send_edges,
                             const int64_t* row_ptr, const fp* G, fp* gA, fp* gB) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * H) return;
  const int64_t n = i / H, k = i % H;
  if (gA) {
    fp a = 0;
    for (int64_t q = send_ptr[n]; q < send_ptr[n + 1]; ++q) a += G[int64_t(send_edges[q]) * H + k];
    gA[i] += a;
  }
  if (gB) {
    fp b = 0;
    for (int64_t e = row_ptr[n]; e < row_ptr[n + 1]; ++e) b += G[e * H + k];
    gB[i] += b;
  }
}
// ---------------------------------------------------------------- exact radial MLP (#23)
// radial="exact", or the fallback when the spline tables exceed the budget: the radial MLP of RadialOp::exact
// evaluated per edge on the device, in forward mode in r. A [2 Ne, w] activation holds the values in rows
// [0, Ne) and their d/dr in rows [Ne, 2 Ne), so one GEMM per layer carries both. The result is materialised
// as Wm = R[E, n_out] and dWm = dR/dr for the conv's materialised-weight path and edge_sum.
__device__ __forceinline__ fp warp_allsum(fp v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// layer input: [basis (with the cutoff when apply_cutoff), src[Z_s], tgt[Z_t]] and its d/dr (pair inputs are
// constant in r)
__global__ void k_rex_in(int64_t Ne, BasisDev B, const int32_t* snd, const int32_t* rcv, const int32_t* species,
                         const double* r, int pw, const fp* src, const fp* tgt, int w, fp* X) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= Ne) return;
  const int s = species[snd[e]], t = species[rcv[e]];
  fp* h = X + e * w;
  fp* d = X + (Ne + e) * w;
  d_basis(B, r[e], s, t, h, d);
  for (int k = 0; k < pw; ++k) {
    h[B.n_basis + k] = src[s * pw + k];
    h[B.n_basis + pw + k] = tgt[t * pw + k];
    d[B.n_basis + k] = d[B.n_basis + pw + k] = 0;
  }
}
struct RexLayerDev {
  const fp *b, *lng, *lnb;  // bias, LayerNorm scale and shift (each optional)
  fp eps, cst;
  int act;
};
// The output cutoff folded into the input rows of a group's last (plain linear) layer, so that its GEMM writes the
// final weights (#23 follow-up): fold 1 zeroes rows past r_cut (the basis carries the cutoff), fold 2 multiplies by
// the cutoff c(r) in forward mode (x' = c x, dx' = c dx + c' x), as k_rex_out does after the layer.
struct RexFold {
  const double* r = nullptr;
  double r_cut = 0;
  int cut_p = 0, mode = 0;  // 0 none, 1 zero past r_cut, 2 multiply by the cutoff
};
__device__ __forceinline__ void rex_fold(const RexFold& F, int64_t e, fp& v, fp& dv) {
  if (!F.mode) return;
  const double re = F.r[e];
  if (re >= F.r_cut) {
    v = dv = 0;
  } else if (F.mode == 2) {
    double c, dc;
    d_poly_cutoff(re, F.r_cut, F.cut_p, c, dc);
    dv = dv * fp(c) + v * fp(dc);
    v = v * fp(c);
  }
}
// bias and activation (no LayerNorm) with their forward-mode derivatives, in place on Z: one thread per element
__global__ void k_rex_act(int64_t Ne, int w, RexLayerDev L, RexFold F, fp* Z) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= Ne * w) return;
  const int64_t e = i / w;
  const int o = int(i - e * w);
  fp v = Z[i] + (L.b ? L.b[o] : fp(0)), dv = Z[Ne * w + i];
  if (L.act >= 0) {
    dv = L.cst * d_dact(L.act, v) * dv;
    v = L.cst * d_act(L.act, v);
  }
  rex_fold(F, e, v, dv);
  Z[i] = v;
  Z[Ne * w + i] = dv;
}
// bias, LayerNorm and activation with their forward-mode derivatives, in place on Z (one warp per edge)
__global__ void k_rex_layer(int64_t Ne, int w, RexLayerDev L, RexFold F, fp* Z) {
  const int64_t e = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (e >= Ne) return;
  fp* z = Z + e * w;
  fp* dz = Z + (Ne + e) * w;
  fp mu = 0, dmu = 0, inv = 1, cov = 0;
  if (L.lng) {
    for (int o = lane; o < w; o += 32) {
      mu += z[o] + (L.b ? L.b[o] : fp(0));
      dmu += dz[o];
    }
    mu = warp_allsum(mu) / w;
    dmu = warp_allsum(dmu) / w;
    fp var = 0;
    for (int o = lane; o < w; o += 32) {
      const fp c = z[o] + (L.b ? L.b[o] : fp(0)) - mu;
      var += c * c;
      cov += c * (dz[o] - dmu);
    }
    var = warp_allsum(var) / w;
    cov = warp_allsum(cov) / w;
    inv = fp(1) / sqrt(var + L.eps);
  }
  for (int o = lane; o < w; o += 32) {
    fp v = z[o] + (L.b ? L.b[o] : fp(0)), dv = dz[o];
    if (L.lng) {
      const fp xh = (v - mu) * inv;
      const fp dxh = (dv - dmu) * inv - xh * cov * inv * inv;
      v = xh * L.lng[o] + L.lnb[o];
      dv = dxh * L.lng[o];
    }
    if (L.act >= 0) {
      dv = L.cst * d_dact(L.act, v) * dv;
      v = L.cst * d_act(L.act, v);
    }
    rex_fold(F, e, v, dv);
    z[o] = v;
    dz[o] = dv;
  }
}
// a group's columns: post tanh(x^2), the output cutoff (when the basis carries none), zero past r_cut
__global__ void k_rex_out(int64_t Ne, int w, int ncol, int64_t col, int64_t n_out, int post, int apply_cutoff,
                          int cut_p, double r_cut, const double* r, const fp* X, fp* Wm, fp* dWm) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= Ne * ncol) return;
  const int64_t e = i / ncol, o = i % ncol;
  fp v = X[e * w + o], dv = X[(Ne + e) * w + o];
  if (post == 1) {
    const fp tt = tanh(v * v);
    dv = (1 - tt * tt) * 2 * v * dv;
    v = tt;
  }
  const double re = r[e];
  if (!apply_cutoff) {
    double c, dc;
    d_poly_cutoff(re, r_cut, cut_p, c, dc);
    dv = dv * fp(c) + v * fp(dc);
    v = v * fp(c);
  }
  if (re >= r_cut) v = dv = 0;  // inactive edge (Verlet skin), as RadialOp::eval
  Wm[e * n_out + col + o] = v;
  dWm[e * n_out + col + o] = dv;
}
__global__ void k_node_input(int64_t N, int64_t D, const int64_t* node_perm, const double* src,
                             fp* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * D) return;
  const int64_t j = i / D, k = i % D;
  dst[i] = src[node_perm[j] * D + k];
}
// one row per system (the joint embedding of per-system features, #23): row of node j is src[system[j]]
__global__ void k_node_input_sys(int64_t N, int64_t D, const int32_t* system, const double* src, fp* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * D) return;
  const int64_t j = i / D, k = i % D;
  dst[i] = fp(src[int64_t(system[j]) * D + k]);
}

// ---------------------------------------------------------------- convolution
struct ConvDev {
  int n_ins, C;
  const int64_t *in_off, *out_off, *wcol;  // per instruction (per-node offsets)
  const int32_t *d1, *d2, *sh_off, *q0;   // q0: [n_ins+1] entry ranges
  const int32_t *eM, *em1, *em2;
  const fp* ecg;
  int n_out_blk;
  const int64_t *ob_off;  // out blocks: per-node offset
  const int32_t* ob_d;    // and 2l+1
  int64_t out_dim, in_dim;
  int n_in_blk;
  const int64_t* ib_off;
  const int32_t* ib_d;
  // Per-edge T[M,m1] = sum_m2 cg * Y[m2] (one entry t per (path, M, m1) with any nonzero CG).
  // Staged in shared memory once per edge and shared by all channels.
  int nT, nco, nci, slabs;  // output / input component counts, 32-channel slabs
  const int32_t *comp_ptr, *grp_k, *grp_t0, *grp_t1;  // forward: output comp -> groups (path, T range)
  const int64_t *ic_off, *oc_off;  // per component: per-node block offset
  const int32_t *ic_d, *ic_m, *oc_d, *oc_m;  // per component: block width (2l+1) and m
  int J = 1;  // backward receiver pass: blocks per node (edges are split round-robin)
  int dbg;  // TM_DBG_CONV timing experiments (results are wrong when set)
  const int32_t *tptr, *pm2;  // entry t sums pairs [tptr[t], tptr[t+1]): cg * Y[pm2]
  const fp* pcg;
  const int32_t *gk_ptr, *gM, *gt_ptr, *tm1;  // forward: groups (path, M) -> entries (m1)
  const int32_t *sk_ptr, *sm1, *sg_ptr, *sord_t, *sord_M;  // sender pass: groups (path, m1) -> (t, M)
};

__device__ __forceinline__ void conv_stage_T(const ConvDev& c, const fp* __restrict__ Ye,
                                             fp* __restrict__ Ts, int u, int B) {
  for (int t = u; t < c.nT; t += B) {
    fp a = 0;
    for (int p = c.tptr[t]; p < c.tptr[t + 1]; ++p) a += c.pcg[p] * Ye[c.pm2[p]];
    Ts[t] = a;
  }
}

// Weights come from the spline table, or (Wm != nullptr) from a materialised
// [E, wstride] edge value: feature-dependent radial weights of the Att block (gradient gWm), or the exact
// radial MLP (#23; dWm = dW/dr, so the receiver pass adds dE/dr directly).
struct WSrc {
  const fp* Wm = nullptr;
  fp* gWm = nullptr;
  const fp* dWm = nullptr;
  int64_t wstride = 0;
  int64_t ovw = 0;  // gWm is not zeroed: write instead of add (every (edge, column) is written once)
};

// Forward convolution. A block is (node n, 32-channel slab); lane = channel, warp = owner of a subset of
// the output components (cid % 4 == warp), so accumulators never conflict and live in a small shared array.
// Per edge the block cooperatively stages T[M,m1] (all threads), this slab's input components (warp w loads
// components w, w+4, ...) and the path weights (warp w evaluates paths w, w+4, ...). Barriers separate
// staging from consumption and prevent the next edge from overwriting the single-buffered inputs.
__global__ void k_conv_fwd(int64_t N, int64_t NH, ConvDev c, DSpline sp, WSrc ws,
                           const int64_t* __restrict__ row_ptr,
                           const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                           const int32_t* __restrict__ species_r,
                           const double* __restrict__ r, const fp* __restrict__ Y, int nY,
                           const fp* __restrict__ H, fp* __restrict__ O) {
  extern __shared__ fp sm[];
  const int64_t n = blockIdx.x / c.slabs;
  const int slab = blockIdx.x % c.slabs;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, B = 128;
  const int C = c.C;
  const int u = slab * 32 + lane;
  const bool ok = u < C;
  const int nco = c.nco, nci = c.nci;
  fp* acc = sm;                         // [nco][32]
  fp* Tbuf = acc + nco * 32;            // [2][nT]
  fp* hs = Tbuf + 2 * c.nT;             // [nci][32]
  fp* wsm = hs + nci * 32;              // [n_ins][32]
  for (int i = tid; i < nco * 32; i += B) acc[i] = 0;
  int par = 0;
  for (int64_t e = row_ptr[n]; e < row_ptr[n + 1]; ++e) {
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    const int64_t s = snd[e];
    if (!ws.Wm && !sp.locate(species[s], species_r[n], r[e], row, t, ih)) continue;  // uniform
    fp* Ts = Tbuf + par * c.nT;
    conv_stage_T(c, Y + e * nY, Ts, tid, B);
    if (ok) {
      for (int cc = wid; cc < nci; cc += 4)
        hs[cc * 32 + lane] = H[NH * c.ic_off[cc] + (s * c.ic_d[cc] + c.ic_m[cc]) * int64_t(C) + u];
#pragma unroll 2
      for (int k = wid; k < c.n_ins; k += 4)
        wsm[k * 32 + lane] = ws.Wm ? ws.Wm[e * ws.wstride + c.wcol[k] + u] : sp.val(row, t, c.wcol[k] + u);
    }
    __syncthreads();
    par ^= 1;
    for (int cid = wid; cid < nco; cid += 4) {
      fp a = 0;
      for (int g = c.comp_ptr[cid]; g < c.comp_ptr[cid + 1]; ++g) {
        fp o = 0;
        for (int q = c.grp_t0[g]; q < c.grp_t1[g]; ++q) o += Ts[q] * hs[c.tm1[q] * 32 + lane];
        a += wsm[c.grp_k[g] * 32 + lane] * o;
      }
      acc[cid * 32 + lane] += a;
    }
    __syncthreads();  // all warps must finish reading hs/wsm before the next edge stages them
  }
  if (ok) {
    for (int cid = wid; cid < nco; cid += 4)
      O[N * c.oc_off[cid] + (n * c.oc_d[cid] + c.oc_m[cid]) * int64_t(C) + u] = acc[cid * 32 + lane];
  }
}

// receiver pass of the backward: dE/dY[e] and dE/dr[e]
//
// Per edge, each channel thread accumulates its share of (gY[0..nY), gr) in its own shared-memory
// column (no per-thread local arrays), then the channel sum is a warp-shuffle reduction followed by
// a fixed-order sum over warps (one __syncthreads per edge; partials are fp-buffered).
template <int J>
__global__ void k_conv_bwd_recv(int64_t N, int64_t NH, ConvDev c, DSpline sp, WSrc ws,
                                const int64_t* __restrict__ row_ptr,
                                const int32_t* __restrict__ snd, const int32_t* __restrict__ species,
                                const int32_t* __restrict__ species_r,
                                const double* __restrict__ r, const fp* __restrict__ Y, int nY,
                                const fp* __restrict__ H, const fp* __restrict__ GO,
                                fp* __restrict__ gY, fp* __restrict__ gr) {
  extern __shared__ fp sm[];  // [(nY+1) * B] per-thread columns, then [2][(nY+1) * nwarp] partials
  const int64_t n = blockIdx.x / J;
  const int chunk = blockIdx.x % J;
  const int u = threadIdx.x, B = blockDim.x;
  const int nw = B >> 5, lane = u & 31, wid = u >> 5;
  const int C = c.C;
  const int nv = nY + 1;
  fp* col = sm + u;  // col[k * B]
  fp* part = sm + size_t(nv) * B;
  int par = 0;
  for (int64_t e = row_ptr[n] + chunk; e < row_ptr[n + 1]; e += J) {
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    const int64_t s = snd[e];
    const bool active = ws.Wm ? true : sp.locate(species[s], species_r[n], r[e], row, t, ih);
    if (!active) continue;  // uniform across the block
    for (int k = 0; k < nv; ++k) col[k * B] = 0;
    fp grp = 0;
    if (u < C) {
      const fp* Ye = Y + e * nY;
      for (int k = 0; k < c.n_ins; ++k) {
        const int64_t wc = c.wcol[k] + u;
        const fp w = ws.Wm ? ws.Wm[e * ws.wstride + wc] : sp.val(row, t, wc);
        const fp dw = ws.Wm ? (ws.dWm ? ws.dWm[e * ws.wstride + wc] : fp(0)) : sp.der(row, t, ih, wc);
        const fp* hb = H + NH * c.in_off[k] + s * c.d1[k] * C + u;
        const fp* gob = GO + N * c.out_off[k] + n * c.d2[k] * C + u;
        fp gw = 0;
        for (int q = c.q0[k]; q < c.q0[k + 1]; ++q) {
          const fp hg = hb[int64_t(c.em1[q]) * C] * gob[int64_t(c.eM[q]) * C];
          const int m2 = c.sh_off[k] + c.em2[q];
          gw += c.ecg[q] * Ye[m2] * hg;
          col[m2 * B] += c.ecg[q] * hg * w;
        }
        if (ws.gWm) {  // thread-exclusive column
          fp* q = ws.gWm + e * ws.wstride + wc;
          if (ws.ovw) *q = gw;
          else *q += gw;
        }
        if (!ws.Wm || ws.dWm) grp += gw * dw;
      }
    }
    col[nY * B] = grp;
    fp* pp = part + par * (nv * nw);
    for (int k = 0; k < nv; ++k) {
      fp v = col[k * B];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (lane == 0) pp[k * nw + wid] = v;
    }
    __syncthreads();
    for (int k = u; k < nv; k += B) {
      fp v = 0;
      for (int w_ = 0; w_ < nw; ++w_) v += pp[k * nw + w_];
      if (k < nY) gY[e * nY + k] += v;
      else gr[e] += v;
    }
    par ^= 1;
  }
}

// sender pass of the backward: dE/dH (gather over edges grouped by sender)
__global__ void k_conv_bwd_send_blk(int64_t N, int64_t NH, int64_t n0, const int32_t* __restrict__ snodes,
                                ConvDev c, DSpline sp, WSrc ws,
                                const int64_t* __restrict__ send_ptr,
                                const int32_t* __restrict__ send_edges,
                                const int32_t* __restrict__ rcv, const int64_t* __restrict__ vrow,
                                const int32_t* __restrict__ species,
                                const double* __restrict__ r, const fp* __restrict__ Y, int nY,
                                const fp* __restrict__ GO, fp* __restrict__ GH) {
  extern __shared__ fp acc[];  // [in_dim] per node, then Ts[2][nT]
  fp* Tbuf = acc + c.in_dim;
  const int64_t b_ = blockIdx.x;
  const int64_t s = snodes ? snodes[b_] : b_;
  const int u = threadIdx.x, B = blockDim.x;
  const int C = c.C;
  for (int64_t k = u; k < c.in_dim; k += B) acc[k] = 0;
  int par = 0;
  for (int64_t q0 = send_ptr[b_]; q0 < send_ptr[b_ + 1]; ++q0) {
    const int64_t e = send_edges[q0];
    const int64_t n = rcv ? int64_t(rcv[e]) : n0 + csr_row(vrow, N, e);
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    if (!ws.Wm && !sp.locate(species[s], species[n], r[e], row, t, ih)) continue;  // uniform
    fp* Ts = Tbuf + par * c.nT;
    conv_stage_T(c, Y + e * nY, Ts, u, B);
    __syncthreads();
    par ^= 1;
    if (u < C) {
      for (int k = 0; k < c.n_ins; ++k) {
        const fp w = ws.Wm ? ws.Wm[e * ws.wstride + c.wcol[k] + u] : sp.val(row, t, c.wcol[k] + u);
        const fp* gob = GO + N * c.out_off[k] + (n - n0) * c.d2[k] * C + u;
        fp* gh = acc + c.in_off[k] + u;
        for (int g = c.sk_ptr[k]; g < c.sk_ptr[k + 1]; ++g) {
          fp o = 0;
          for (int q = c.sg_ptr[g]; q < c.sg_ptr[g + 1]; ++q)
            o += Ts[c.sord_t[q]] * gob[int64_t(c.sord_M[q]) * C];
          gh[int64_t(c.sm1[g]) * C] += w * o;
        }
      }
    }
  }
  __syncthreads();
  if (u < C) {
    for (int b = 0; b < c.n_in_blk; ++b) {
      const int64_t w_ = int64_t(c.ib_d[b]) * C;
      fp* dst = GH + NH * c.ib_off[b] + s * w_;
      for (int64_t k = u; k < w_; k += C) dst[k] += acc[c.ib_off[b] + k];
    }
  }
}

// sender pass of the backward: dE/dH (gather over edges grouped by sender).
// A block is (sender s, 32-channel slab); each warp takes every 4th edge of s and keeps its own
// accumulators; the 4 warp partials are summed in fixed order at the end (deterministic).
__global__ void k_conv_bwd_send(int64_t N, int64_t NH, int64_t n0, const int32_t* __restrict__ snodes,
                                ConvDev c, DSpline sp, WSrc ws,
                                const int64_t* __restrict__ send_ptr,
                                const int32_t* __restrict__ send_edges,
                                const int32_t* __restrict__ rcv, const int64_t* __restrict__ vrow,
                                const int32_t* __restrict__ species,
                                const double* __restrict__ r, const fp* __restrict__ Y, int nY,
                                const fp* __restrict__ GO, fp* __restrict__ GH) {
  extern __shared__ fp sm[];  // per warp: [2][nT] T, [n_ins][32] weights;  then partial acc [4][nci][32]
  const int64_t b_ = blockIdx.x / c.slabs;
  const int64_t s = snodes ? snodes[b_] : b_;
  const int slab = blockIdx.x % c.slabs;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int C = c.C, nci = c.nci;
  const int u = slab * 32 + lane;
  const bool ok = u < C;
  fp* wbase = sm + size_t(wid) * (2 * c.nT + size_t(c.n_ins) * 32);
  fp* wsm = wbase + 2 * c.nT;
  fp* part = sm + size_t(4) * (2 * c.nT + size_t(c.n_ins) * 32);  // [4][nci][32]
  fp* acc = part + size_t(wid) * nci * 32;
  for (int i = 0; i < nci; ++i) acc[i * 32 + lane] = 0;
  int par = 0;
  for (int64_t q0 = send_ptr[b_] + wid; q0 < send_ptr[b_ + 1]; q0 += 4) {
    const int64_t e = send_edges[q0];
    const int64_t n = rcv ? int64_t(rcv[e]) : n0 + csr_row(vrow, N, e);
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    if (!ws.Wm && !sp.locate(species[s], species[n], r[e], row, t, ih)) continue;
    fp* Ts = wbase + par * c.nT;
    conv_stage_T(c, Y + e * nY, Ts, lane, 32);
    if (ok)
      for (int k = 0; k < c.n_ins; ++k)
        wsm[k * 32 + lane] = ws.Wm ? ws.Wm[e * ws.wstride + c.wcol[k] + u] : sp.val(row, t, c.wcol[k] + u);
    __syncwarp();
    par ^= 1;
    if (ok) {
      for (int k = 0; k < c.n_ins; ++k) {
        const fp w = wsm[k * 32 + lane];
        const fp* gob = GO + N * c.out_off[k] + (n - n0) * c.d2[k] * C + u;
        fp* gh = acc + (c.in_off[k] / C) * 32 + lane;
#pragma unroll 2
        for (int g = c.sk_ptr[k]; g < c.sk_ptr[k + 1]; ++g) {
          fp o = 0;
#pragma unroll 4
          for (int q = c.sg_ptr[g]; q < c.sg_ptr[g + 1]; ++q)
            o += Ts[c.sord_t[q]] * gob[int64_t(c.sord_M[q]) * C];
          gh[int64_t(c.sm1[g]) * 32] += w * o;
        }
      }
    }
  }
  __syncthreads();
  if (ok) {
    for (int cc = wid; cc < nci; cc += 4) {
      fp v = 0;
      for (int w_ = 0; w_ < 4; ++w_) v += part[(w_ * nci + cc) * 32 + lane];
      GH[NH * c.ic_off[cc] + (s * c.ic_d[cc] + c.ic_m[cc]) * int64_t(C) + u] += v;
    }
  }
}

// ---------------------------------------------------------------- symmetric contraction
struct SymBlockDev {
  int L, n_mono, n_store;
  int64_t P, out_off;
  const int32_t *parent, *last, *pM, *pmono;
  const fp* coef;  // [n_slots][P][C]
};
struct SymDev {
  int C, n_comp, agnostic;
  const int64_t* comp_off;  // per-node offset of the component's block
  const int32_t *comp_d, *comp_m, *el_slot;
};

__device__ __forceinline__ void sym_gather(const SymDev& d, const fp* in, int64_t N, int64_t n,
                                           int u, fp* X) {
  for (int i = 0; i < d.n_comp; ++i)
    X[i] = in[N * d.comp_off[i] + (n * d.comp_d[i] + d.comp_m[i]) * int64_t(d.C) + u];
}

__global__ void k_symcon_fwd(int64_t N, SymDev d, SymBlockDev b, const int32_t* species,
                             const fp* __restrict__ in, fp* __restrict__ O) {
  const int64_t n = blockIdx.x;
  const int u = threadIdx.x;
  if (u >= d.C) return;
  fp X[kMaxComp], V[kMaxStore], acc[2 * kMaxL + 1];
  sym_gather(d, in, N, n, u, X);
  for (int i = 0; i < b.n_store; ++i) V[i] = b.parent[i] < 0 ? X[b.last[i]] : V[b.parent[i]] * X[b.last[i]];
  const int dd = 2 * b.L + 1;
  for (int M = 0; M < dd; ++M) acc[M] = 0;
  const int slot = d.el_slot[d.agnostic ? 0 : species[n]];
  const fp* cf = b.coef + int64_t(slot) * b.P * d.C + u;
  for (int64_t q = 0; q < b.P; ++q) {
    const int mo = b.pmono[q];
    fp v;
    if (mo < b.n_store) v = V[mo];
    else v = b.parent[mo] < 0 ? X[b.last[mo]] : V[b.parent[mo]] * X[b.last[mo]];
    acc[b.pM[q]] += cf[q * d.C] * v;
  }
  fp* o = O + N * b.out_off + n * dd * int64_t(d.C) + u;
  for (int M = 0; M < dd; ++M) o[M * int64_t(d.C)] = acc[M];
}

__global__ void k_symcon_bwd(int64_t N, SymDev d, SymBlockDev b, const int32_t* species,
                             const fp* __restrict__ in, const fp* __restrict__ GO,
                             fp* __restrict__ GX) {
  const int64_t n = blockIdx.x;
  const int u = threadIdx.x;
  if (u >= d.C) return;
  fp X[kMaxComp], V[kMaxStore], GV[kMaxStore], gx[kMaxComp], go[2 * kMaxL + 1];
  sym_gather(d, in, N, n, u, X);
  for (int i = 0; i < b.n_store; ++i) {
    V[i] = b.parent[i] < 0 ? X[b.last[i]] : V[b.parent[i]] * X[b.last[i]];
    GV[i] = 0;
  }
  for (int i = 0; i < d.n_comp; ++i) gx[i] = 0;
  const int dd = 2 * b.L + 1;
  const fp* gob = GO + N * b.out_off + n * dd * int64_t(d.C) + u;
  for (int M = 0; M < dd; ++M) go[M] = gob[M * int64_t(d.C)];
  const int slot = d.el_slot[d.agnostic ? 0 : species[n]];
  const fp* cf = b.coef + int64_t(slot) * b.P * d.C + u;
  for (int64_t q = 0; q < b.P; ++q) {
    const int mo = b.pmono[q];
    const fp gv = cf[q * d.C] * go[b.pM[q]];
    if (mo < b.n_store) {
      GV[mo] += gv;
    } else if (b.parent[mo] < 0) {
      gx[b.last[mo]] += gv;
    } else {
      gx[b.last[mo]] += gv * V[b.parent[mo]];
      GV[b.parent[mo]] += gv * X[b.last[mo]];
    }
  }
  for (int i = b.n_store - 1; i >= 0; --i) {
    if (b.parent[i] < 0) {
      gx[b.last[i]] += GV[i];
    } else {
      gx[b.last[i]] += GV[i] * V[b.parent[i]];
      GV[b.parent[i]] += GV[i] * X[b.last[i]];
    }
  }
  for (int i = 0; i < d.n_comp; ++i)
    GX[N * d.comp_off[i] + (n * d.comp_d[i] + d.comp_m[i]) * int64_t(d.C) + u] += gx[i];
}

// Depth-first walk of the union monomial forest of every output block (#23, TM_SYMCON_DFS): one thread per
// (node, channel), one launch for all blocks. A monomial's value and gradient live only while its subtree is walked,
// so per-thread state is the walk depth (<= correlation) instead of every stored monomial (the kernels above keep
// up to kMaxStore values and gradients per thread in local memory). walk[4 i] = {last component, depth, first pair,
// end pair} in preorder; pair p = {output slot, coefficient row in the concatenated table [n_slots][P_total][C]}.
constexpr int kWalkDepth = 8;
constexpr int kWalkOut = 64;  // output components of all blocks
struct SymWalkDev {
  int n_walk, n_out, P_total, ovw;
  const int32_t *walk, *pairs;
  const fp* coef;
  const int64_t* out_off;     // per output slot: block offset (times N)
  const int32_t *out_d, *out_m;
};
__global__ void k_symcon_fwd_walk(int64_t N, SymDev d, SymWalkDev w, const int32_t* species,
                                  const fp* __restrict__ in, fp* __restrict__ O) {
  const int64_t gid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= N * d.C) return;
  const int64_t n = gid / d.C;
  const int u = int(gid % d.C);
  fp X[kMaxComp], val[kWalkDepth], acc[kWalkOut];
  sym_gather(d, in, N, n, u, X);
  for (int s = 0; s < w.n_out; ++s) acc[s] = 0;
  const int slot = d.el_slot[d.agnostic ? 0 : species[n]];
  const fp* cf = w.coef + int64_t(slot) * w.P_total * d.C + u;
  for (int i = 0; i < w.n_walk; ++i) {
    const int4 t = reinterpret_cast<const int4*>(w.walk)[i];
    const fp v = t.y == 0 ? X[t.x] : val[t.y - 1] * X[t.x];
    val[t.y] = v;
    for (int p = t.z; p < t.w; ++p) {
      const int2 pr = reinterpret_cast<const int2*>(w.pairs)[p];
      acc[pr.x] += cf[int64_t(pr.y) * d.C] * v;
    }
  }
  for (int s = 0; s < w.n_out; ++s)
    O[N * w.out_off[s] + (n * w.out_d[s] + w.out_m[s]) * int64_t(d.C) + u] = acc[s];
}
__global__ void k_symcon_bwd_walk(int64_t N, SymDev d, SymWalkDev w, const int32_t* species,
                                  const fp* __restrict__ in, const fp* __restrict__ GO,
                                  fp* __restrict__ GX) {
  const int64_t gid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= N * d.C) return;
  const int64_t n = gid / d.C;
  const int u = int(gid % d.C);
  fp X[kMaxComp], gx[kMaxComp], go[kWalkOut], val[kWalkDepth], g[kWalkDepth];
  int lst[kWalkDepth];
  sym_gather(d, in, N, n, u, X);
  for (int i = 0; i < d.n_comp; ++i) gx[i] = 0;
  for (int s = 0; s < w.n_out; ++s)
    go[s] = GO[N * w.out_off[s] + (n * w.out_d[s] + w.out_m[s]) * int64_t(d.C) + u];
  const int slot = d.el_slot[d.agnostic ? 0 : species[n]];
  const fp* cf = w.coef + int64_t(slot) * w.P_total * d.C + u;
  int top = -1;
  auto finish = [&](int k) {
    if (k == 0) {
      gx[lst[0]] += g[0];
    } else {
      gx[lst[k]] += g[k] * val[k - 1];
      g[k - 1] += g[k] * X[lst[k]];
    }
  };
  for (int i = 0; i < w.n_walk; ++i) {
    const int4 t = reinterpret_cast<const int4*>(w.walk)[i];
    for (; top >= t.y; --top) finish(top);
    val[t.y] = t.y == 0 ? X[t.x] : val[t.y - 1] * X[t.x];
    lst[t.y] = t.x;
    fp gg = 0;
    for (int p = t.z; p < t.w; ++p) {
      const int2 pr = reinterpret_cast<const int2*>(w.pairs)[p];
      gg += cf[int64_t(pr.y) * d.C] * go[pr.x];
    }
    g[t.y] = gg;
    top = t.y;
  }
  for (; top >= 0; --top) finish(top);
  for (int i = 0; i < d.n_comp; ++i) {
    fp* dst = GX + N * d.comp_off[i] + (n * d.comp_d[i] + d.comp_m[i]) * int64_t(d.C) + u;
    *dst = (w.ovw ? fp(0) : *dst) + gx[i];
  }
}

// ============================================================================ ops
struct CEmbed : COp {
  Irreps ir;
  DBuf<fp> table;
  explicit CEmbed(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) {
    table.upload(p.reals("table"));
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t n = E.gv.N * ir.dim;
    if (n)
      k_embed<<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, ir.dim, E.gv.species.p, table.p,
                                                     E.val(out).data.p);
  }
};

struct CLinear : COp {
  Irreps ir_in, ir_out;
  std::vector<std::pair<int, int>> paths;
  std::vector<DBuf<fp>> W;
  std::vector<std::pair<int, DBuf<fp>>> bias;
  bool per_elem;
  CLinear(const Params& p, bool elem) : per_elem(elem) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    const auto& pp = p.ints("paths");
    for (size_t k = 0; k < pp.size() / 2; ++k) {
      paths.push_back({int(pp[2 * k]), int(pp[2 * k + 1])});
      DBuf<fp> w;
      w.upload(p.reals("w" + std::to_string(k)));
      W.push_back(std::move(w));
    }
    if (p.has("bias_blocks"))
      for (auto bo : p.ints("bias_blocks")) {
        DBuf<fp> b;
        b.upload(p.reals("b" + std::to_string(bo)));
        bias.push_back({int(bo), std::move(b)});
      }
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    const fp* x = E.val(in[0]).data.p;
    fp* y = E.val(out).data.p;
    // the first path into an output block overwrites it (beta 0); blocks no path writes are zeroed
    std::vector<char> written(ir_out.b.size(), 0);
    for (size_t k = 0; k < paths.size(); ++k) written[size_t(paths[k].second)] = 1;  // (element ranges cover all rows)
    for (size_t b = 0; b < ir_out.b.size(); ++b)
      if (!written[b])
        CK(cudaMemsetAsync(y + N * ir_out.b[b].off, 0, sizeof(fp) * N * ir_out.block_dim(int(b)), E.stream));
    std::vector<char> first(ir_out.b.size(), 1);
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const double beta = first[size_t(bo)] ? 0.0 : 1.0;
      first[size_t(bo)] = 0;
      if (!per_elem) {
        E.gemm(false, false, N * d, Bo.mul, Bi.mul, 1.0, x + N * Bi.off, Bi.mul, W[k].p, Bo.mul,
               beta, y + N * Bo.off, Bo.mul);
      } else {
        const auto& ep = E.gv.elem_ptr_h;  // range e holds element e % n_elements (ghost ranges follow, #40)
        for (size_t e = 0; e + 1 < ep.size(); ++e) {
          const int64_t a = ep[e], b = ep[e + 1];
          if (b == a) continue;
          E.gemm(false, false, (b - a) * d, Bo.mul, Bi.mul, 1.0, x + N * Bi.off + a * d * Bi.mul,
                 Bi.mul, W[k].p + int64_t(e % size_t(E.n_elements)) * Bi.mul * Bo.mul, Bo.mul, beta,
                 y + N * Bo.off + a * d * Bo.mul, Bo.mul);
        }
      }
    }
    for (auto& bb : bias) {
      const auto& Bo = ir_out.b[bb.first];
      k_bias<<<nblocks(N * Bo.mul, 256), 256, 0, E.stream>>>(N, Bo.mul, bb.second.p,
                                                             y + N * Bo.off);
    }
  }
  void backward(CudaEngineImpl& E) override {
    DValue& X = E.val(in[0]);
    if (!X.needs_grad) return;
    const int64_t N = E.gv.N;
    const fp* gy = E.val(out).grad.p;
    fp* gx = X.grad.p;
    std::vector<char> first(ir_in.b.size(), ovw(0) ? 1 : 0);  // overwrite: the first path into a block sets it
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[bi];
      const auto& Bo = ir_out.b[bo];
      const int64_t d = 2 * Bi.l + 1;
      const double beta = first[size_t(bi)] ? 0.0 : 1.0;
      first[size_t(bi)] = 0;
      if (!per_elem) {
        E.gemm(false, true, N * d, Bi.mul, Bo.mul, 1.0, gy + N * Bo.off, Bo.mul, W[k].p, Bo.mul,
               beta, gx + N * Bi.off, Bi.mul);
      } else {
        const auto& ep = E.gv.elem_ptr_h;  // range e holds element e % n_elements (ghost ranges follow, #40)
        for (size_t e = 0; e + 1 < ep.size(); ++e) {
          const int64_t a = ep[e], b = ep[e + 1];
          if (b == a) continue;
          E.gemm(false, true, (b - a) * d, Bi.mul, Bo.mul, 1.0, gy + N * Bo.off + a * d * Bo.mul,
                 Bo.mul, W[k].p + int64_t(e % size_t(E.n_elements)) * Bi.mul * Bo.mul, Bo.mul, beta,
                 gx + N * Bi.off + a * d * Bi.mul, Bi.mul);
        }
      }
    }
  }
  bool may_overwrite(int q) const override {  // every input block is the source of some path
    if (q != 0) return false;
    std::vector<char> hit(ir_in.b.size(), 0);
    for (const auto& pq : paths) hit[size_t(pq.first)] = 1;
    return std::all_of(hit.begin(), hit.end(), [](char c) { return c != 0; });
  }
};

struct CAdd : COp {
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = E.val(in[0]).kind;
    E.val(out).ir = E.val(in[0]).ir;
    E.val(out).cols = E.val(in[0]).cols;
  }
  int64_t size(CudaEngineImpl& E) { return E.gv.N * E.val(out).width(); }
  void forward(CudaEngineImpl& E) override {
    const int64_t n = size(E);
    k_add<<<nblocks(n, 256), 256, 0, E.stream>>>(n, E.val(in[0]).data.p, E.val(in[1]).data.p,
                                                 E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t n = size(E);
    for (int k = 0; k < 2; ++k)
      if (E.val(in[k]).needs_grad)
        k_axpy<<<nblocks(n, 256), 256, 0, E.stream>>>(n, 1.0, E.val(out).grad.p,
                                                      E.val(in[k]).grad.p);
  }
};

struct CAct : COp {
  int fn;
  fp cst;
  explicit CAct(const Params& p) : fn(int(p.i("fn"))), cst(p.f("cst")) {}
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = E.val(in[0]).ir;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t n = E.gv.N * E.val(out).width();
    k_act<<<nblocks(n, 256), 256, 0, E.stream>>>(n, fn, cst, E.val(in[0]).data.p, E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    if (!E.val(in[0]).needs_grad) return;
    const int64_t n = E.gv.N * E.val(out).width();
    k_act_bwd<<<nblocks(n, 256), 256, 0, E.stream>>>(n, fn, cst, E.val(in[0]).data.p,
                                                     E.val(out).grad.p, E.val(in[0]).grad.p);
  }
};

struct CGate : COp {
  Irreps ir_in, ir_out;
  GateDev G{};
  DBuf<int64_t> in_off, out_off;
  DBuf<int32_t> d, mul, goff;
  explicit CGate(const Params& p) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    G.ns = int(p.i("n_scalars"));
    G.S0 = ir_in.b[0].mul;
    G.fs = int(p.ints("acts")[0]);
    G.fg = int(p.ints("acts")[1]);
    G.cs = p.reals("csts")[0];
    G.cg = p.reals("csts")[1];
    std::vector<int64_t> io, oo;
    std::vector<int32_t> vd, vm, vg;
    const auto& gg = p.ints("gated");
    for (size_t k = 0; k + 2 < gg.size(); k += 3) {
      io.push_back(ir_in.b[gg[k]].off);
      oo.push_back(ir_out.b[gg[k + 1]].off);
      vd.push_back(2 * ir_in.b[gg[k]].l + 1);
      vm.push_back(ir_in.b[gg[k]].mul);
      vg.push_back(int32_t(gg[k + 2]));
    }
    G.n_g = int(vd.size());
    in_off.upload(io); out_off.upload(oo); d.upload(vd); mul.upload(vm); goff.upload(vg);
    G.in_off = in_off.p; G.out_off = out_off.p; G.d = d.p; G.mul = mul.p; G.goff = goff.p;
  }
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
  }
  void forward(CudaEngineImpl& E) override {
    if (E.gv.N)
      k_gate<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, G, E.val(in[0]).data.p, nullptr,
                                                    E.val(out).data.p, nullptr);
  }
  void backward(CudaEngineImpl& E) override {
    if (E.gv.N && E.val(in[0]).needs_grad)
      k_gate<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, G, E.val(in[0]).data.p,
                                                    E.val(out).grad.p, nullptr, E.val(in[0]).grad.p);
  }
};

struct CNlGate : CGate {
  NlGateDev R{};
  std::vector<int64_t> res_blocks;
  DBuf<int64_t> r_off;
  std::vector<int> gated_in;  // x block of each gated entry
  explicit CNlGate(const Params& p) : CGate(p), res_blocks(p.ints("res_blocks")) {
    R.a = p.f("a");
    R.b = p.f("b");
    const auto& gg = p.ints("gated");
    std::vector<char> cov(ir_in.b.size(), 0);
    cov[0] = 1;
    for (size_t k = 0; k + 2 < gg.size(); k += 3) {
      gated_in.push_back(int(gg[k]));
      cov[size_t(gg[k])] = 1;
    }
    for (int64_t rb : res_blocks)
      if (rb < 0 || rb >= int64_t(ir_in.b.size())) throw std::runtime_error("nl_gate: res block out of range");
    if (ir_in.b[0].l != 0 || !std::all_of(cov.begin(), cov.end(), [](char c) { return c != 0; }))
      throw std::runtime_error("nl_gate: every non-scalar input block must be gated");
  }
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }
  bool may_overwrite(int) const override { return in[0] != in[1] && in[0] != in[2] && in[1] != in[2]; }
  void declare(CudaEngineImpl& E) override {
    CGate::declare(E);
    const Irreps& im = E.val(in[0]).ir;
    const Irreps& ir = E.val(in[2]).ir;
    bool ok = im.b.size() == ir_in.b.size() && ir.b.size() == res_blocks.size();
    for (size_t k = 0; ok && k < im.b.size(); ++k) ok = im.b[k].mul == ir_in.b[k].mul && im.b[k].l == ir_in.b[k].l;
    for (size_t j = 0; ok && j < res_blocks.size(); ++j)
      ok = ir.b[j].mul == ir_in.b[size_t(res_blocks[j])].mul && ir.b[j].l == ir_in.b[size_t(res_blocks[j])].l;
    if (!ok) throw std::runtime_error("nl_gate: input irreps do not match the gate");
    std::vector<int64_t> roff_of(ir_in.b.size(), -1);  // x block -> res block offset
    for (size_t j = 0; j < res_blocks.size(); ++j) roff_of[size_t(res_blocks[j])] = ir.b[j].off;
    R.r0 = roff_of[0];
    std::vector<int64_t> ro;
    for (int bi : gated_in) ro.push_back(roff_of[size_t(bi)]);
    r_off.upload(ro);
    R.r_off = r_off.p;
  }
  void forward(CudaEngineImpl& E) override {
    if (E.gv.N)
      k_nl_gate<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, G, R, E.val(in[0]).data.p, E.val(in[1]).data.p,
                                                       E.val(in[2]).data.p, E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    DValue &M = E.val(in[0]), &Rh = E.val(in[1]), &Rs = E.val(in[2]);
    if (!E.gv.N || !(M.needs_grad || Rh.needs_grad || Rs.needs_grad)) return;
    k_nl_gate_bwd<<<unsigned(E.gv.N), 128, 0, E.stream>>>(
        E.gv.N, G, R, M.data.p, Rh.data.p, Rs.data.p, E.val(out).grad.p, M.needs_grad ? M.grad.p : nullptr,
        Rs.needs_grad ? Rs.grad.p : nullptr, Rh.needs_grad ? Rh.grad.p : nullptr, ovw(0), ovw(2), ovw(1));
  }
};

struct CudaRadial {
  RadialOp host;
  DBuf<fp> table;
  DBuf<int32_t> pair_table;
  DBuf<double2> pseg;  // RadialOp::pseg_rec
  DSpline sp{};
  // exact radial MLP (#23): radial="exact", or the spline tables over budget. Wm/dWm are [E, n_out]
  bool exact = false;
  DBuf<fp> Wm, dWm;
  explicit CudaRadial(const Params& p) : host(p) {}
};

struct CRadial : COp {
  CudaRadial R;
  // exact mode: device copies of the MLP and the basis. The forward-mode activations [2 chunk, max_width] (twice:
  // input and output of a layer) live in the engine's shared E.rex_scratch, evaluated chunk by chunk of edges
  struct DLayer {
    DBuf<fp> W, b, lng, lnb;
    RexLayerDev L{};
  };
  struct DGroup {
    std::vector<DLayer> layers;
    DBuf<fp> src, tgt;
  };
  std::vector<DGroup> dg;
  BasisDev B{};
  DBuf<fp> bw, radii;
  bool uploaded = false;
  explicit CRadial(const Params& p) : R(p) {}
  size_t workspace_bytes() const override { return (R.Wm.n + R.dWm.n) * sizeof(fp); }
  // edges per chunk of the forward: the two activation buffers stay within 1 GiB (TM_REX_CHUNK: edges, for tests).
  // OMAT-0 medium, 1080 atoms of SrTiO3 on an A100: unchunked 14.1/20.0 ms (fp32/fp64), 1 GiB 14.3/20.4 ms,
  // 256 MiB 15.0/22.0 ms
  static int64_t chunk_edges(int64_t mw) {
    static const int64_t env = [] { const char* v = std::getenv("TM_REX_CHUNK"); return v ? std::atoll(v) : 0; }();
    if (env > 0) return env;
    return std::max<int64_t>(1024, (int64_t(1) << 30) / (4 * std::max<int64_t>(mw, 1) * int64_t(sizeof(fp))));
  }
  void declare(CudaEngineImpl& E) override {
    auto& v = E.val(out);
    v.kind = Kind::Edge;
    v.cols = 0;
    v.provider = &R;
  }
  void upload_exact() {
    if (uploaded) return;
    uploaded = true;
    const RadialOp& h = R.host;
    if (!h.bw.empty()) bw.upload(h.bw);
    if (!h.radii.empty()) radii.upload(h.radii);
    B.basis = h.basis; B.n_basis = int(h.n_basis); B.cut_p = h.cut_p; B.transform = h.transform;
    B.apply_cutoff = h.apply_cutoff; B.prefactor = h.prefactor; B.gcoeff = h.gcoeff;
    B.cut_rmax = h.cut_rmax; B.tq = h.tq; B.tp = h.tp; B.ta = h.ta;
    B.talpha = h.talpha; B.bw = bw.p; B.radii = radii.p;
    dg.clear();
    dg.resize(h.groups.size());
    for (size_t g = 0; g < h.groups.size(); ++g) {
      const Group& G = h.groups[g];
      if (G.pair_inputs) {
        dg[g].src.upload(G.src);
        dg[g].tgt.upload(G.tgt);
      }
      dg[g].layers.resize(G.layers.size());
      for (size_t j = 0; j < G.layers.size(); ++j) {
        const Layer& L = G.layers[j];
        DLayer& D = dg[g].layers[j];
        D.W.upload(L.W);
        if (!L.b.empty()) D.b.upload(L.b);
        if (!L.ln_g.empty()) {
          D.lng.upload(L.ln_g);
          D.lnb.upload(L.ln_b);
        }
        D.L.b = L.b.empty() ? nullptr : D.b.p;
        D.L.lng = L.ln_g.empty() ? nullptr : D.lng.p;
        D.L.lnb = L.ln_g.empty() ? nullptr : D.lnb.p;
        D.L.eps = fp(L.ln_eps);
        D.L.cst = fp(L.cst);
        D.L.act = L.act;
      }
    }
  }
  void prepare(CudaEngineImpl& E) override {
    R.host.prepare_tables(E.n_elements, E.opt, E.present, E.spline_err, std::is_same_v<fp, float>,
                          RadialOp::pair_grid_enabled());
    if (std::string n = R.host.fallback_notice; !n.empty()) {  // the CPU's slowdown figure does not apply here
      if (const size_t at = n.find(RadialOp::kExactCostCpu), close = n.find(')', at);
          at != std::string::npos && close != std::string::npos) {
        char mem[320];
        snprintf(mem, sizeof mem,
                 "about 2x on MACE-OMAT-0 medium on an A100, and it keeps the radial weights and their r "
                 "derivatives of every edge on the GPU: %.1f KB per edge for this radial function, which tiling "
                 "cannot reduce, so it caps the system size)",
                 2.0 * double(R.host.n_out) * double(sizeof(fp)) / 1024.0);
        n.replace(at, close + 1 - at, mem);
      }
      E.notify(n);
    }
    if (!R.host.accuracy_notice.empty()) E.notify(R.host.accuracy_notice);
    if (!R.host.storage_notice.empty()) E.notify(R.host.storage_notice);
    const bool exact = !R.host.use_spline;
    if (exact != R.exact) E.plan_key[0] = -1;  // the exact MLP reads graph-sized geometry (no geometry tiles)
    R.exact = exact;
    DSpline& s = R.sp;
    s = DSpline{};
    s.n_out = R.host.n_out;
    s.n_el = R.host.n_el;
    s.r_cut = R.host.cut_rmax;
    if (exact) {
      R.table = DBuf<fp>();
      upload_exact();
      return;
    }
    R.Wm = DBuf<fp>();
    R.dWm = DBuf<fp>();
    {  // host rows are [4][n_out]; the device keeps [n_out][4] (one vector load per column)
      const auto t_il0 = std::chrono::steady_clock::now();
      const int64_t no = R.host.n_out, rows = no ? int64_t(R.host.table.size()) / (4 * no) : 0;
      // TM_TABLE_PAR=0 (A/B): the serial interleave into a zeroed vector plus the converting copy of
      // DBuf::upload(vector). Default: one uninitialised device-typed buffer filled by the rows in parallel
      // (MACE-OMAT-0 medium, three elements: 871 MB in fp32, three serial passes before).
      static const bool par = [] {
        const char* v = std::getenv("TM_TABLE_PAR");
        return !(v && std::string(v) == "0");
      }();
      if (par) {
        const size_t n = R.host.table.size();
        std::unique_ptr<fp[]> il(new fp[n]);
        const auto* src = R.host.table.data();
        fp* dst = il.get();
#ifdef TURBOMACE_OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t q = 0; q < rows; ++q)
          for (int64_t c = 0; c < no; ++c)
            for (int k = 0; k < 4; ++k) dst[size_t((q * no + c) * 4 + k)] = fp(src[size_t((q * 4 + k) * no + c)]);
        R.table.upload(il.get(), n);
      } else {
        std::vector<std::decay_t<decltype(R.host.table[0])>> il(R.host.table.size());
        for (int64_t q = 0; q < rows; ++q)
          for (int64_t c = 0; c < no; ++c)
            for (int k = 0; k < 4; ++k) il[size_t((q * no + c) * 4 + k)] = R.host.table[size_t((q * 4 + k) * no + c)];
        R.table.upload(il);
      }
      if (env_flag("TM_PROFILE"))
        fprintf(stderr, "spline tables: device layout + upload %.1f ms (%.0f MB)\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_il0).count(),
                double(R.host.table.size()) * sizeof(fp) / 1048576.0);
    }
    R.pair_table.upload(R.host.pair_table);
    s.table = R.table.p;
    s.pair_table = R.pair_table.p;
    s.n_int = R.host.n_int;
    s.seg_len = R.host.seg_len;
    s.inv_seg_len = R.host.inv_seg_len;
    for (int k = 0; k <= RadialOp::kSeg; ++k) s.seg_start[k] = R.host.seg_start[k];
    for (int k = 0; k < RadialOp::kSeg; ++k) {
      s.seg_n[k] = R.host.seg_n[k];
      s.seg_inv_h[k] = R.host.seg_inv_h[k];
    }
    if (R.host.per_pair) {
      static_assert(sizeof(RadialOp::PairSeg) == sizeof(double2));
      R.pseg.upload(reinterpret_cast<const double2*>(R.host.pseg_rec.data()), R.host.pseg_rec.size());
      s.pseg = R.pseg.p;
      s.pseg_len = R.host.pseg_len;
      s.inv_pseg_len = R.host.inv_pseg_len;
      s.nsp = R.host.nsp;
    }
  }
  // A group is "direct" (#23 follow-up; TM_REX_DIRECT=0 disables) when it has at least two layers, its last layer is
  // a plain linear map (no bias, LayerNorm or activation) and it has no post function: the output cutoff is folded
  // into the previous layer's rows (RexFold) and the last GEMM writes straight into Wm/dWm, so neither the
  // [2 chunk, ncol] layer output in the scratch nor the k_rex_out pass over it remain, and the scratch only holds
  // the hidden widths (much larger chunks in the same 1 GiB).
  static bool direct_on() {
    static const bool on = [] { const char* v = std::getenv("TM_REX_DIRECT"); return !(v && std::string(v) == "0"); }();
    return on;
  }
  static bool direct(const Group& G) {
    if (!direct_on() || G.layers.size() < 2 || G.post != 0) return false;
    const Layer& L = G.layers.back();
    return L.b.empty() && L.ln_g.empty() && L.act < 0 && L.n_out == G.ncol;
  }
  // widest activation a chunk keeps in the scratch
  static int64_t scratch_width(const RadialOp& h) {
    if (!direct_on()) return h.max_width;
    int64_t mw = 1;
    for (const Group& G : h.groups) {
      mw = std::max(mw, h.n_basis + 2 * G.pair_w);
      for (size_t j = 0; j < G.layers.size(); ++j)
        if (j + 1 < G.layers.size() || !direct(G)) mw = std::max(mw, G.layers[j].n_out);
    }
    return mw;
  }
  void forward(CudaEngineImpl& E) override {
    if (!R.exact) return;
    const int64_t Ne = E.gv.E, no = R.host.n_out, mw = scratch_width(R.host);
    if (Ne == 0) return;
    if (!E.gv.r.p || !E.gv.receiver.p)
      throw std::runtime_error("exact radial MLP: graph-sized edge geometry is not available");
    R.Wm.ensure(size_t(Ne * no));
    R.dWm.ensure(size_t(Ne * no));
    const int64_t chunk = std::min(Ne, chunk_edges(mw)), half = 2 * chunk * mw;
    // groups without pair inputs share one basis input [2 chunk, n_basis] (TM_REX_DIRECT=0: per group, as before)
    const int64_t nb = R.host.n_basis, shared_in = direct_on() ? 2 * chunk * nb : 0;
    E.rex_scratch.ensure(size_t(2 * half + shared_in));
    fp* const P = E.rex_scratch.p;
    fp* const Q = E.rex_scratch.p + half;
    fp* const Bin = E.rex_scratch.p + 2 * half;
    for (int64_t e0 = 0; e0 < Ne; e0 += chunk) {
      const int64_t n = std::min(chunk, Ne - e0);  // edges [e0, e0 + n): offset views of the edge arrays
      const double* r = E.gv.r.p + e0;
      bool have_in = false;
      for (size_t g = 0; g < dg.size(); ++g) {
        const Group& G = R.host.groups[g];
        const bool dir = direct(G);
        int w = int(R.host.n_basis + 2 * G.pair_w);
        const bool share = shared_in && G.pair_w == 0 && !G.layers.empty();
        fp* const in = share ? Bin : P;
        if (!share || !have_in)
          k_rex_in<<<nblocks(n, 128), 128, 0, E.stream>>>(n, B, E.gv.sender.p + e0, E.gv.receiver.p + e0,
                                                          E.gv.species.p, r, int(G.pair_w), dg[g].src.p,
                                                          dg[g].tgt.p, w, in);
        have_in = have_in || share;
        fp* x = in;
        fp* z = Q;
        const size_t nl = G.layers.size();
        for (size_t j = 0; j < nl; ++j) {
          const int wo = int(G.layers[j].n_out);
          const Layer& L = G.layers[j];
          if (dir && j + 1 == nl) {  // values into Wm, d/dr into dWm (row stride n_out)
            E.gemm(false, false, n, wo, w, 1.0, x, w, dg[g].layers[j].W.p, wo, 0.0, R.Wm.p + e0 * no + G.col, no);
            E.gemm(false, false, n, wo, w, 1.0, x + n * w, w, dg[g].layers[j].W.p, wo, 0.0,
                   R.dWm.p + e0 * no + G.col, no);
            break;
          }
          E.gemm(false, false, 2 * n, wo, w, 1.0, x, w, dg[g].layers[j].W.p, wo, 0.0, z, wo);
          RexFold F;
          if (dir && j + 2 == nl) {  // input of the last layer
            F.r = r;
            F.r_cut = R.host.cut_rmax;
            F.cut_p = R.host.cut_p;
            F.mode = R.host.apply_cutoff ? 1 : 2;
          }
          if (!L.ln_g.empty() || !direct_on())
            k_rex_layer<<<nblocks(n * 32, 128), 128, 0, E.stream>>>(n, wo, dg[g].layers[j].L, F, z);
          else if (!L.b.empty() || L.act >= 0 || F.mode)  // nothing to do for a plain linear layer
            k_rex_act<<<nblocks(n * wo, 256), 256, 0, E.stream>>>(n, wo, dg[g].layers[j].L, F, z);
          x = z;  // the next layer's output goes to the other buffer (never the shared input)
          z = z == P ? Q : P;
          w = wo;
        }
        if (!dir)
          k_rex_out<<<nblocks(n * G.ncol, 256), 256, 0, E.stream>>>(
              n, w, int(G.ncol), G.col, no, G.post, R.host.apply_cutoff, R.host.cut_p, R.host.cut_rmax, r, x,
              R.Wm.p + e0 * no, R.dWm.p + e0 * no);
      }
    }
  }
};
bool radial_exact(const COp& op) {
  const auto* p = dynamic_cast<const CRadial*>(&op);
  return p && p->R.exact;
}
int64_t rex_need(const CudaEngineImpl& E, int64_t Ne) {
  int64_t per_edge = 0, scratch = 0;
  for (const auto& op : E.ops)
    if (const auto* p = dynamic_cast<const CRadial*>(op.get()); p && p->R.exact) {
      const int64_t mw = CRadial::scratch_width(p->R.host);
      per_edge += 2 * p->R.host.n_out;
      const int64_t ch = std::min(Ne, CRadial::chunk_edges(mw));
      scratch = std::max(scratch, 4 * ch * mw + (CRadial::direct_on() ? 2 * ch * p->R.host.n_basis : 0));
    }
  return (Ne * per_edge + scratch) * int64_t(sizeof(fp));
}
int64_t rex_held(const CudaEngineImpl& E) {
  int64_t b = int64_t(E.rex_scratch.n);
  for (const auto& op : E.ops)
    if (const auto* p = dynamic_cast<const CRadial*>(op.get())) b += int64_t(p->R.Wm.n + p->R.dWm.n);
  return b * int64_t(sizeof(fp));
}
const DSpline& spline_of(CudaEngineImpl& E, int id) {
  auto* p = static_cast<CudaRadial*>(E.val(id).provider);
  if (!p) throw std::runtime_error("value is not a radial function");
  return p->sp;
}

struct CEdgeSum : COp {
  int64_t col;
  explicit CEdgeSum(const Params& p) : col(p.i("col")) {}
  const CudaRadial& rad(CudaEngineImpl& E) const { return *static_cast<CudaRadial*>(E.val(in[0]).provider); }
  const fp* wm(CudaEngineImpl& E) const { return rad(E).exact ? rad(E).Wm.p : nullptr; }
  const fp* dwm(CudaEngineImpl& E) const { return rad(E).exact ? rad(E).dWm.p : nullptr; }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
  }
  void forward(CudaEngineImpl& E) override;  // after CNodeDiv (its consumer may do this forward)
  bool bwd_done = false;  // set by the consuming node_div when it did this backward (fused, this call only)
  void backward(CudaEngineImpl& E) override {
    if (bwd_done) {
      bwd_done = false;
      return;
    }
    k_edge_sum<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(
        E.gv.N, spline_of(E, in[0]), wm(E), dwm(E), col, E.gv.row_ptr.p, E.gv.sender.p, E.gv.species_all.p,
        E.gv.species.p, E.gv.r.p, E.val(out).grad.p, nullptr, E.val(E.r_id).grad.p);
  }
};

struct CNodeDiv : COp {
  fp a, b;
  DBuf<int64_t> boff, bw;
  int nb = 0;
  explicit CNodeDiv(const Params& p) : a(p.f("a")), b(p.f("b")) {}
  void bwd_reads(std::vector<int>& v) const override {
    v.push_back(in[1]);
    v.push_back(out);
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = E.val(in[0]).ir;
    std::vector<int64_t> o, w;
    for (size_t k = 0; k < E.val(in[0]).ir.b.size(); ++k) {
      o.push_back(E.val(in[0]).ir.b[k].off);
      w.push_back(E.val(in[0]).ir.block_dim(int(k)));
    }
    nb = int(o.size());
    boff.upload(o);
    bw.upload(w);
    // vectorised kernels when every block offset and width is a multiple of the vector width
    static const bool vec_on = [] { const char* v = std::getenv("TM_NODE_DIV"); return !(v && std::string(v) == "0"); }();
    vb.nb = 0;
    bool ok = vec_on && nb <= kNdMaxBlocks;
    for (int k = 0; ok && k < nb; ++k) ok = o[size_t(k)] % kV == 0 && w[size_t(k)] % kV == 0;
    if (ok) {
      vb.nb = nb;
      for (int k = 0; k < nb; ++k) {
        vb.off[k] = o[size_t(k)] / kV;
        vb.w[k] = w[size_t(k)] / kV;
      }
    }
  }
  static constexpr int kV = std::is_same_v<fp, float> ? 4 : 2;
  // rho's producer when its backward can run inside this op's backward: TM_NODE_DIV unset or 2, rho made by an
  // edge_sum and read by no other op, an untiled plan (one view of the graph for both ops) and no halo
  CEdgeSum* fused_edge_sum(CudaEngineImpl& E);
  // the same for the forward: also no checkpoint replay (a replayed edge_sum must compute rho itself) and the
  // vectorised kernel's alignment
  CEdgeSum* fuse_fwd(CudaEngineImpl& E) {
    if (!vb.nb || E.checkpoint || !al(E.val(in[0]).data.p) || !al(E.val(out).data.p)) return nullptr;
    return fused_edge_sum(E);
  }
  static NdEdgeSum es_args(CudaEngineImpl& E, const CEdgeSum& es) {
    NdEdgeSum p;
    p.Wm = es.wm(E);
    p.dWm = es.dwm(E);
    p.col = es.col;
    p.row_ptr = E.gv.row_ptr.p;
    p.snd = E.gv.sender.p;
    p.species = E.gv.species_all.p;
    p.species_r = E.gv.species.p;
    p.r = E.gv.r.p;
    p.gr = E.val(E.r_id).grad.p;
    return p;
  }
  NdBlocks vb{};
  static bool al(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
  void forward(CudaEngineImpl& E) override {
    if (E.gv.N == 0) return;
    const fp* x = E.val(in[0]).data.p;
    fp* y = E.val(out).data.p;
    if (vb.nb && al(x) && al(y)) {
      if (CEdgeSum* es = fuse_fwd(E)) {
        k_node_div_es_v<kV><<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, vb, a, b, E.val(in[1]).data.p, x, y,
                                                                     spline_of(E, es->in[0]), es_args(E, *es));
        return;
      }
      k_node_div_v<kV><<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, vb, a, b, E.val(in[1]).data.p, x, y);
      return;
    }
    k_node_div<<<unsigned(E.gv.N), 128, 0, E.stream>>>(E.gv.N, nb, boff.p, bw.p, a, b,
                                                          E.val(in[1]).data.p, x, y);
  }
  void backward(CudaEngineImpl& E) override {
    DValue& X = E.val(in[0]);
    DValue& Rho = E.val(in[1]);
    if (E.gv.N == 0) return;
    fp* gx = X.needs_grad ? X.grad.p : nullptr;
    if (vb.nb && al(E.val(out).data.p) && al(E.val(out).grad.p) && (!gx || al(gx))) {
      CEdgeSum* es = fused_edge_sum(E);
      if (es && Rho.needs_grad) {
        k_node_div_bwd_v<kV, true><<<unsigned(E.gv.N), 128, 0, E.stream>>>(
            E.gv.N, vb, a, b, Rho.data.p, E.val(out).data.p, E.val(out).grad.p, gx, Rho.grad.p, ovw(0),
            spline_of(E, es->in[0]), es_args(E, *es));
        es->bwd_done = true;
        return;
      }
      k_node_div_bwd_v<kV><<<unsigned(E.gv.N), 128, 0, E.stream>>>(
          E.gv.N, vb, a, b, Rho.data.p, E.val(out).data.p, E.val(out).grad.p, gx,
          Rho.needs_grad ? Rho.grad.p : nullptr, ovw(0), DSpline{}, NdEdgeSum{});
      return;
    }
    k_node_div_bwd<<<unsigned(E.gv.N), 128, 0, E.stream>>>(
        E.gv.N, nb, boff.p, bw.p, a, b, Rho.data.p, E.val(out).data.p, E.val(out).grad.p,
        X.needs_grad ? X.grad.p : nullptr, Rho.needs_grad ? Rho.grad.p : nullptr, ovw(0));
  }
  bool may_overwrite(int q) const override { return q == 0 && in[0] != in[1]; }
};

CEdgeSum* CNodeDiv::fused_edge_sum(CudaEngineImpl& E) {
  static const bool on = [] { const char* v = std::getenv("TM_NODE_DIV"); return !v || std::string(v) != "1"; }();
  if (!on || !E.tsegs.empty()) return nullptr;
  CEdgeSum* es = nullptr;
  int uses = 0;
  for (auto& op : E.ops) {
    if (op->out == in[1]) es = dynamic_cast<CEdgeSum*>(op.get());
    for (int v : op->in) uses += v == in[1];
  }
  return uses == 1 ? es : nullptr;
}

void CEdgeSum::forward(CudaEngineImpl& E) {
  bwd_done = false;
  for (auto& op : E.ops)  // the consuming node_div computes rho itself (TM_NODE_DIV=2)
    if (auto* nd = dynamic_cast<CNodeDiv*>(op.get()); nd && nd->in[1] == out && nd->fuse_fwd(E) == this) return;
  k_edge_sum<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(
      E.gv.N, spline_of(E, in[0]), wm(E), dwm(E), col, E.gv.row_ptr.p, E.gv.sender.p, E.gv.species_all.p,
      E.gv.species.p, E.gv.r.p, nullptr, E.val(out).data.p, nullptr);
}

struct CZbl : COp {
  ZblParams z{};
  DBuf<double> radii, Z;
  explicit CZbl(const Params& p) {
    const auto& c = p.reals("c");
    for (int k = 0; k < 4; ++k) z.c[k] = c[k];
    z.p = int(p.i("p"));
    z.a_exp = p.f("a_exp");
    z.a_pref = p.f("a_prefactor");
    { const char* v = std::getenv("TM_ZBL_SKIP"); z.skip = !(v && std::string(v) == "0"); }
    radii.upload(p.reals("radii"));
    Z.upload(p.reals("Z"));
    z.radii = radii.p;
    z.Z = Z.p;
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
    z.r_cut = E.r_max;
  }
  void forward(CudaEngineImpl& E) override {
    k_zbl<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(E.gv.N, z, E.gv.row_ptr.p, E.gv.sender.p,
                                                     E.gv.species_all.p, E.gv.species.p, E.gv.r.p, nullptr,
                                                     E.val(out).data.p, nullptr);
  }
  void backward(CudaEngineImpl& E) override {
    k_zbl<<<nblocks(E.gv.N * 32, 128), 128, 0, E.stream>>>(E.gv.N, z, E.gv.row_ptr.p, E.gv.sender.p,
                                                     E.gv.species_all.p, E.gv.species.p, E.gv.r.p,
                                                     E.val(out).grad.p, nullptr, E.val(E.r_id).grad.p);
  }
};

struct CEnergy : COp {
  double scale, shift;
  int64_t n_scaled;
  DBuf<double> e0;
  explicit CEnergy(const Params& p)
      : scale(p.f("scale")), shift(p.f("shift")), n_scaled(p.i("n_scaled")) {
    e0.upload(p.reals("e0"));
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    fp* o = E.val(out).data.p;
    CK(cudaMemsetAsync(o, 0, sizeof(fp) * N, E.stream));
    for (int64_t k = 0; k < n_scaled; ++k)
      k_axpy<<<nblocks(N, 256), 256, 0, E.stream>>>(N, 1.0, E.val(in[k]).data.p, o);
    if (N) k_energy_final<<<nblocks(N, 256), 256, 0, E.stream>>>(
        N, scale, shift, e0.p, E.gv.species.p, o, E.final_node_energy.p + E.gv.n0);
    for (size_t k = size_t(n_scaled); k < in.size(); ++k)
      if (N) k_energy_add<<<nblocks(N, 256), 256, 0, E.stream>>>(
          N, E.val(in[k]).data.p, o, E.final_node_energy.p + E.gv.n0);
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t N = E.gv.N;
    for (size_t k = 0; k < in.size(); ++k)
      if (E.val(in[k]).needs_grad)
        k_axpy<<<nblocks(N, 256), 256, 0, E.stream>>>(
            N, int64_t(k) < n_scaled ? scale : 1.0, E.val(out).grad.p, E.val(in[k]).grad.p);
  }
};

struct CConv : COp {
  ConvOp host;
  ConvDev c{};
  // the receiver pass reads the node input H; Y and edge weights (in[1], in[2]) are edge values
  void bwd_reads(std::vector<int>& v) const override { v.insert(v.end(), in.begin(), in.end()); }
  DBuf<int64_t> in_off, out_off, wcol, ob_off, ib_off;
  DBuf<int32_t> d1, d2, sh_off, q0, eM, em1, em2, ob_d, ib_d;
  DBuf<fp> ecg;
  DBuf<int32_t> tptr, pm2, gk_ptr, gM, gt_ptr, tm1, sk_ptr, sm1, sg_ptr, sord_t, sord_M;
  DBuf<fp> pcg;
  cuda_detail::DriverModule jit_mod;  // NVRTC-specialised receiver backward (paths and CG baked in)
  CUfunction jit_recv = nullptr, jit_fwd = nullptr, jit_send = nullptr;
  CUfunction jit_recv_fused = nullptr;  // receiver pass that also forms dE/dH through reverse edges (#23 residual)
  DBuf<int> symf;                       // device flag: the graph of epoch sym_epoch is symmetric
  int64_t sym_epoch = -1;
  DBuf<fp> ghp;                         // per-chunk dE/dH partials of the fused pass (J > 1)
  int pair_sym = -1;                    // spline tables do not depend on the edge direction
  bool jit_tried = false;
  // the same kernels for materialised weights (WSrc: Att block, exact radial MLP; #23), built when first needed
  cuda_detail::DriverModule jit_mod_wm;
  CUfunction jit_recv_wm = nullptr, jit_fwd_wm = nullptr, jit_send_wm = nullptr;
  bool jit_wm_tried = false;
  DBuf<int32_t> comp_ptr, grp_k, grp_t0, grp_t1, ic_d, ic_m, oc_d, oc_m;
  DBuf<int64_t> ic_off, oc_off;
  int threads = 32;
  int n_groups_fwd = 0;
  explicit CConv(const Params& p) : host(p) {
    std::vector<int64_t> vin, vout, vw, vob, vib;
    std::vector<int32_t> vd1, vd2, vsh, vq0{0}, vM, vm1, vm2, vobd, vibd;
    std::vector<fp> vcg;
    for (const auto& I : host.ins) {
      vin.push_back(host.ir_in.b[I.in_block].off);
      vout.push_back(host.ir_out.b[I.out_block].off);
      vw.push_back(I.w_off);
      vd1.push_back(2 * host.ir_in.b[I.in_block].l + 1);
      vd2.push_back(2 * host.ir_out.b[I.out_block].l + 1);
      vsh.push_back(I.sh_off);
      for (size_t q = 0; q < I.cg.size(); ++q) {
        vM.push_back(I.M[q]);
        vm1.push_back(I.m1[q]);
        vm2.push_back(I.m2[q]);
        vcg.push_back(I.cg[q]);
      }
      vq0.push_back(int32_t(vcg.size()));
    }
    for (auto& B : host.ir_out.b) {
      vob.push_back(B.off);
      vobd.push_back(2 * B.l + 1);
    }
    for (auto& B : host.ir_in.b) {
      vib.push_back(B.off);
      vibd.push_back(2 * B.l + 1);
    }
    in_off.upload(vin); out_off.upload(vout); wcol.upload(vw); d1.upload(vd1); d2.upload(vd2);
    sh_off.upload(vsh); q0.upload(vq0); eM.upload(vM); em1.upload(vm1); em2.upload(vm2);
    ecg.upload(vcg); ob_off.upload(vob); ob_d.upload(vobd); ib_off.upload(vib); ib_d.upload(vibd);
    c.n_ins = int(host.ins.size());
    c.C = int(host.C);
    c.in_off = in_off.p; c.out_off = out_off.p; c.wcol = wcol.p; c.d1 = d1.p; c.d2 = d2.p;
    c.sh_off = sh_off.p; c.q0 = q0.p; c.eM = eM.p; c.em1 = em1.p; c.em2 = em2.p; c.ecg = ecg.p;
    c.n_out_blk = int(vob.size()); c.ob_off = ob_off.p; c.ob_d = ob_d.p;
    c.n_in_blk = int(vib.size()); c.ib_off = ib_off.p; c.ib_d = ib_d.p;
    c.out_dim = host.ir_out.dim;
    c.in_dim = host.ir_in.dim;
    build_T_tables();
    c.dbg = std::getenv("TM_DBG_CONV") ? std::atoi(std::getenv("TM_DBG_CONV")) : 0;
    for (auto& B : host.ir_out.b)
      if (B.mul != c.C) throw std::runtime_error("conv: non-uniform channel count");
    threads = pow2_at_least(c.C);
    if (threads > 1024) throw std::runtime_error("conv: more than 1024 channels");
  }
  // Group the sparse CG entries of every path by (M, m1): T[M,m1] = sum_m2 cg * Y[m2]. Forward groups
  // the entries by M; the sender pass regroups the same entries by m1.
  void build_T_tables() {
    std::vector<int32_t> v_tptr{0}, v_pm2, v_gk{0}, v_gM, v_gt{0}, v_tm1, v_sk{0}, v_sm1, v_sg{0},
        v_so_t, v_so_M;
    std::vector<fp> v_pcg;
    for (const auto& I : host.ins) {
      std::map<std::pair<int, int>, std::vector<std::pair<int, fp>>> ent;  // (M,m1) -> (m2,cg)
      for (size_t q = 0; q < I.cg.size(); ++q) ent[{I.M[q], I.m1[q]}].push_back({I.m2[q], I.cg[q]});
      const int32_t t0 = int32_t(v_tptr.size()) - 1;
      std::vector<std::pair<int, int>> keys;  // entry t0 + i -> (M, m1), sorted by (M, m1)
      for (auto& [key, lst] : ent) {
        keys.push_back(key);
        for (auto& [m2, cg] : lst) {
          v_pm2.push_back(int32_t(I.sh_off + m2));
          v_pcg.push_back(cg);
        }
        v_tptr.push_back(int32_t(v_pm2.size()));
      }
      for (size_t i = 0; i < keys.size(); ++i) {  // forward groups: consecutive entries with equal M
        if (i == 0 || keys[i].first != keys[i - 1].first) {
          if (i) v_gt.push_back(int32_t(t0 + i));
          v_gM.push_back(keys[i].first);
        }
        v_tm1.push_back(int32_t(host.ir_in.b[I.in_block].off / host.C + keys[i].second));
      }
      if (!keys.empty()) v_gt.push_back(int32_t(t0 + keys.size()));
      v_gk.push_back(int32_t(v_gM.size()));
      std::map<int, std::vector<std::pair<int, int>>> by_m1;  // m1 -> (t, M)
      for (size_t i = 0; i < keys.size(); ++i) by_m1[keys[i].second].push_back({int(t0 + i), keys[i].first});
      for (auto& [m1, lst] : by_m1) {
        v_sm1.push_back(m1);
        for (auto& [t, M] : lst) {
          v_so_t.push_back(t);
          v_so_M.push_back(M);
        }
        v_sg.push_back(int32_t(v_so_t.size()));
      }
      v_sk.push_back(int32_t(v_sm1.size()));
    }
    c.nT = int(v_tptr.size()) - 1;
    n_groups_fwd = int(v_gM.size());
    tptr.upload(v_tptr); pm2.upload(v_pm2); pcg.upload(v_pcg);
    gk_ptr.upload(v_gk); gM.upload(v_gM); gt_ptr.upload(v_gt); tm1.upload(v_tm1);
    sk_ptr.upload(v_sk); sm1.upload(v_sm1); sg_ptr.upload(v_sg); sord_t.upload(v_so_t);
    sord_M.upload(v_so_M);
    // forward: group the (path, M) groups by their target output component; warps own components
    {
      const int64_t Cc = host.C;
      c.nco = int(host.ir_out.dim / Cc);
      c.nci = int(host.ir_in.dim / Cc);
      c.slabs = int((Cc + 31) / 32);
      std::vector<std::vector<std::array<int32_t, 3>>> by_comp(size_t(c.nco));  // cid -> (k, t0, t1)
      for (size_t k = 0; k < host.ins.size(); ++k) {
        const int32_t cbase = int32_t(host.ir_out.b[host.ins[k].out_block].off / Cc);
        for (int g = v_gk[k]; g < v_gk[k + 1]; ++g)
          by_comp[size_t(cbase + v_gM[g])].push_back({int32_t(k), v_gt[g], v_gt[g + 1]});
      }
      std::vector<int32_t> cp{0}, gk_, g0, g1;
      for (auto& lst : by_comp) {
        for (auto& e3 : lst) {
          gk_.push_back(e3[0]);
          g0.push_back(e3[1]);
          g1.push_back(e3[2]);
        }
        cp.push_back(int32_t(gk_.size()));
      }
      std::vector<int64_t> ico, oco;
      std::vector<int32_t> icd, icm, ocd, ocm;
      for (auto& B : host.ir_in.b)
        for (int m = 0; m < 2 * B.l + 1; ++m) {
          ico.push_back(B.off);
          icd.push_back(2 * B.l + 1);
          icm.push_back(m);
        }
      for (auto& B : host.ir_out.b)
        for (int m = 0; m < 2 * B.l + 1; ++m) {
          oco.push_back(B.off);
          ocd.push_back(2 * B.l + 1);
          ocm.push_back(m);
        }
      comp_ptr.upload(cp); grp_k.upload(gk_); grp_t0.upload(g0); grp_t1.upload(g1);
      ic_off.upload(ico); ic_d.upload(icd); ic_m.upload(icm);
      oc_off.upload(oco); oc_d.upload(ocd); oc_m.upload(ocm);
      c.comp_ptr = comp_ptr.p; c.grp_k = grp_k.p; c.grp_t0 = grp_t0.p; c.grp_t1 = grp_t1.p;
      c.ic_off = ic_off.p; c.ic_d = ic_d.p; c.ic_m = ic_m.p;
      c.oc_off = oc_off.p; c.oc_d = oc_d.p; c.oc_m = oc_m.p;
    }
    c.tptr = tptr.p; c.pm2 = pm2.p; c.pcg = pcg.p;
    c.gk_ptr = gk_ptr.p; c.gM = gM.p; c.gt_ptr = gt_ptr.p; c.tm1 = tm1.p;
    c.sk_ptr = sk_ptr.p; c.sm1 = sm1.p; c.sg_ptr = sg_ptr.p; c.sord_t = sord_t.p; c.sord_M = sord_M.p;
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = host.ir_out;
  }
  size_t sh_fwd() const {
    return sizeof(fp) * (size_t(c.nco) * 32 + 2 * size_t(c.nT) + size_t(c.nci) * 32 + size_t(c.n_ins) * 32);
  }

  // ---- NVRTC specialisation of the receiver backward: every path, CG entry and component index becomes a
  // compile-time constant, so h / gout / Y live in registers and gY[m2] accumulate in registers.
  // an edge's harmonics y0..y{NY-1} from Ye: 16-byte vector loads when the row allows (rows start at
  // multiples of NY elements of a 256-byte aligned buffer), else one load per component (#34)
  static void gen_y_loads(std::ostringstream& o, int NY, const char* ind) {
    const bool f32 = std::is_same_v<fp, float>;
    const int vw = f32 ? 4 : 2;
    if (NY % vw != 0) {
      for (int k = 0; k < NY; ++k) o << ind << "const fp y" << k << " = Ye[" << k << "];\n";
      return;
    }
    const char* vt = f32 ? "float4" : "double2";
    const char* comp[] = {"x", "y", "z", "w"};
    for (int v = 0; v < NY / vw; ++v) {
      o << ind << "const " << vt << " yv" << v << " = reinterpret_cast<const " << vt << "*>(Ye)[" << v << "];\n";
      for (int c = 0; c < vw; ++c) o << ind << "const fp y" << v * vw + c << " = yv" << v << "." << comp[c] << ";\n";
    }
  }
  static constexpr int kRecvBatch = 4;
  // Channels per thread (E22): "want" 2 means several channels per thread where the channel count allows it:
  // 2 when C is a multiple of 64 (u and u + 32 in a 64-channel slab), else 3 when C is a multiple of 96 (one
  // warp covers 96 channels, e.g. MACE-OFF23 small); 3 or 1 can also be forced with TM_*_CPT.
  int pick_cpt(int want) const {
    if (want == 3) return host.C % 96 == 0 ? 3 : 1;
    if (want != 2) return 1;
    if (host.C % 64 == 0) return 2;
    return host.C % 96 == 0 ? 3 : 1;
  }
  int fwd_cpt() const {  // 2 measured no faster for the forward pass on 64k-channel models (more accumulators), so 1
    // there; 3 for 96k channels (MACE-OFF23 small: 1.5% faster per call)
    static const int env = [] { const char* v = std::getenv("TM_FWD_CPT"); return v ? std::atoi(v) : 0; }();
    if (env > 0) return pick_cpt(env);
    return host.C % 64 != 0 && host.C % 96 == 0 ? 3 : 1;
  }
  int send_cpt() const {
    static const int env = [] { const char* v = std::getenv("TM_SEND_CPT"); return v ? std::atoi(v) : 0; }();
    return pick_cpt(env > 0 ? env : 2);
  }
  // receiver-pass channels per thread: a thread handles u, u + C/CPT, ... (E22), sharing the per-edge work
  // TM_CONV_FUSE (#23 residual): 1 = fused sender pass (opt-in), 0 or unset = separate sender kernel
  static int conv_fuse_env() {
    static const int env = [] { const char* v = std::getenv("TM_CONV_FUSE"); return v && *v ? std::atoi(v) : 0; }();
    return env;
  }
  int recv_cpt() const {
    static const int env = [] { const char* v = std::getenv("TM_RECV_CPT"); return v ? std::atoi(v) : 0; }();
    return pick_cpt(env > 0 ? env : 2);
  }
  // receiver-pass block size: whole warps covering C / CPT channels (threads is C rounded up to a power of two)
  int recv_threads() const {
    const int k = recv_cpt();
    if (k == 3) return int((host.C / 3 + 31) / 32 * 32);
    return std::max(32, threads / k);
  }  // receiver-pass edges per barrier (JIT kernel)
  // wm: the variant for materialised weights (WSrc: the Att block's edge_mlp output, or the exact radial MLP,
  // #23) reads Wm[e * ws + col] instead of evaluating the spline; prelude: emit the shared definitions
  std::string gen_recv_src(int NY, bool wm, bool prelude, bool fused = false) const {
    std::ostringstream o;
    o.precision(17);
    const char* K = wm ? "_wm" : "";
    int nyp = 16;
    while (nyp < NY) nyp *= 2;
    if (nyp > 32) nyp = 0;  // very large lmax: plain shuffle trees
    if (prelude) {
    o << "typedef " << (std::is_same_v<fp, float> ? "float" : "double") << " fp;\n";
    o << "#define FP32 " << (std::is_same_v<fp, float> ? 1 : 0) << "\n";
    o << "#define NY " << NY << "\n#define NYP " << (nyp ? nyp : NY) << "\n#define KSEG " << RadialOp::kSeg << "\n";
    o << "#define RB " << kRecvBatch << "\n#define CPT " << recv_cpt() << "\n";
    o << R"SRC(
struct DSpline {
  const fp* table; const int* pair_table; long long n_int, n_out; int n_el;
  double r_cut, seg_len, inv_seg_len; long long seg_start[KSEG + 1]; int seg_n[KSEG]; double seg_inv_h[KSEG];
  const double2* pseg;  // per-pair grids or null: [n_el * n_el][nsp] {inv_h, (start, n)}
  double pseg_len, inv_pseg_len; int nsp;
  __device__ __forceinline__ bool locate(int s, int t, double r, const fp*& row, fp& tt, fp& ih) const {
    if (r >= r_cut) return false;
    if (pseg) {
      int sg = int(r * inv_pseg_len);
      if (sg >= nsp) sg = nsp - 1;
      const double2 rec = __ldg(pseg + (s * n_el + t) * nsp + sg);
      const double inv_h = rec.x;
      const int2 sn = *reinterpret_cast<const int2*>(&rec.y);
      const double x = (r - sg * pseg_len) * inv_h;
      long long i = (long long)x;
      if (i >= sn.y) i = sn.y - 1;
      tt = fp(x - double(i));
      ih = fp(inv_h);
      row = table + ((long long)sn.x + i) * 4 * n_out;
      return true;
    }
    const int tab = pair_table[s * n_el + t];
    int sg = int(r * inv_seg_len);
    if (sg >= KSEG) sg = KSEG - 1;
    const double x = (r - sg * seg_len) * seg_inv_h[sg];
    long long i = (long long)x;
    if (i >= seg_n[sg]) i = seg_n[sg] - 1;
    tt = fp(x - double(i));
    ih = fp(seg_inv_h[sg]);
    row = table + ((unsigned long long)tab * n_int + seg_start[sg] + i) * 4 * n_out;
    return true;
  }
  __device__ __forceinline__ void coef(const fp* row, long long c, fp& a, fp& b, fp& cc, fp& d) const {
#if FP32
    const float4 v = reinterpret_cast<const float4*>(row)[c];
    a = v.x; b = v.y; cc = v.z; d = v.w;
#else
    const double2 v0 = reinterpret_cast<const double2*>(row)[2 * c], v1 = reinterpret_cast<const double2*>(row)[2 * c + 1];
    a = v0.x; b = v0.y; cc = v1.x; d = v1.y;
#endif
  }
  __device__ __forceinline__ fp val(const fp* row, fp t, long long c) const {
    fp a, b, cc, d; coef(row, c, a, b, cc, d);
    return a + t * (b + t * (cc + t * d));
  }
  __device__ __forceinline__ fp der(const fp* row, fp t, fp ih, long long c) const {
    fp a, b, cc, d; coef(row, c, a, b, cc, d); (void)a;
    return (b + t * (2 * cc + 3 * t * d)) * ih;
  }
};
struct WSrc { const fp* Wm; fp* gWm; const fp* dWm; long long ws; long long ovw; };
__device__ __forceinline__ long long csr_row(const long long* __restrict__ row_ptr, long long n, long long e) {
  long long lo = 0, hi = n - 1;
  while (lo < hi) {
    const long long mid = (lo + hi + 1) >> 1;
    if (row_ptr[mid] <= e) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}
)SRC";
    }
    o << "extern \"C\" __global__ void conv_recv" << (fused ? "_fused" : "") << "_jit" << K << R"SRC((long long N, long long NH, int C, int J, DSpline sp,
    WSrc wm, const long long* __restrict__ row_ptr, const int* __restrict__ snd, const int* __restrict__ species,
    const int* __restrict__ species_r, const double* __restrict__ r, const fp* __restrict__ Y, const fp* __restrict__ H,
    const fp* __restrict__ GO, fp* __restrict__ gY, fp* __restrict__ gr)SRC";
    if (fused) o << ", fp* __restrict__ GH, fp* __restrict__ GHp, const int* __restrict__ symf";
    o << R"SRC() {
  // Warp partials of RB edges go to one half of a ring; one barrier then sums and writes all of them, while
  // the next RB edges fill the other half (#34: one barrier per RB edges instead of per edge).
  extern __shared__ char smraw[];
  long long* eids = reinterpret_cast<long long*>(smraw);  // [2][RB] edge of each slot
  fp* part = reinterpret_cast<fp*>(smraw + sizeof(long long) * 2 * RB);  // [2][RB][(NY+1) * nw]
  const long long n = blockIdx.x / J;
  const int chunk = blockIdx.x % J;
  const int u = threadIdx.x, lane = u & 31, wid = u >> 5, nw = blockDim.x >> 5;
  const int UC = C / CPT;  // channels u, u + UC, ... of this thread
  int par = 0, cnt = 0;
  auto flush = [&]() {
    __syncthreads();
    const fp* pb = part + par * RB * ((NY + 1) * nw);
    for (int q = u; q < cnt * (NY + 1); q += blockDim.x) {
      const int slot = q / (NY + 1), k = q - slot * (NY + 1);
      const fp* ps = pb + slot * ((NY + 1) * nw);
      fp v = 0;
      for (int w_ = 0; w_ < nw; ++w_) v += ps[k * nw + w_];
      const long long ee = eids[par * RB + slot];
      if (k < NY) gY[ee * NY + k] += v; else gr[ee] += v;
    }
    par ^= 1;
    cnt = 0;
  };
)SRC";
    {  // dE/dout of the block's receiver, loaded once for all its edges (#34)
      std::set<std::pair<int, int>> gos;
      for (const auto& I : host.ins)
        for (size_t q = 0; q < I.cg.size(); ++q) gos.insert({I.out_block, I.M[q]});
      for (const auto& [b, m] : gos) {
        const auto& B = host.ir_out.b[b];
        o << "  fp go" << b << "_" << m << "[CPT];\n#pragma unroll\n  for (int cc = 0; cc < CPT; ++cc) go" << b << "_" << m
          << "[cc] = u < UC ? GO[N * " << B.off << "LL + n * " << 2 * B.l + 1 << "LL * C + " << m
          << "LL * C + u + cc * UC] : (fp)0;\n";
      }
    }
    const int nci = int(host.ir_in.dim / host.C);
    if (fused)  // dE/dH of this node through the reverse edges (#23 residual): fz is uniform (graph symmetric)
      o << "  const bool fz = *symf != 0;\n  fp hacc[CPT][" << nci << "];\n#pragma unroll\n  for (int cc = 0; cc < CPT; ++cc)\n"
           "#pragma unroll\n    for (int k = 0; k < " << nci << "; ++k) hacc[cc][k] = 0;\n";
    o << R"SRC(  for (long long e = row_ptr[n] + chunk; e < row_ptr[n + 1]; e += J) {
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    const long long s = snd[e];
)SRC";
    if (!wm) o << "    if (!sp.locate(species[s], species_r[n], r[e], row, t, ih)) continue;  // uniform\n";
    o << R"SRC(    fp gyl[NYP];
#pragma unroll
    for (int k = 0; k < NYP; ++k) gyl[k] = 0;
    fp grp = 0;
    if (u < UC) {
      const fp* Ye = Y + e * NY;
)SRC";
    gen_y_loads(o, NY, "      ");
    o << "#pragma unroll\n      for (int cc = 0; cc < CPT; ++cc) {\n      const int uc = u + cc * UC;\n";
    for (const auto& I : host.ins) {
      const int in_off = int(host.ir_in.b[I.in_block].off), d1 = 2 * host.ir_in.b[I.in_block].l + 1;
      std::set<int> m1s, Ms;
      std::set<std::pair<int, int>> hgs;
      std::map<int, std::vector<size_t>> by_m2;  // t[m2] = sum_q cg h g: one FMA per CG entry
      for (size_t q = 0; q < I.cg.size(); ++q) {
        m1s.insert(I.m1[q]);
        Ms.insert(I.M[q]);
        hgs.insert({I.m1[q], I.M[q]});
        by_m2[I.sh_off + I.m2[q]].push_back(q);
      }
      o << "      {\n        const long long col = " << I.w_off << "LL + uc;\n";
      if (wm)
        o << "        const fp w = wm.Wm[e * wm.ws + col], dw = wm.dWm ? wm.dWm[e * wm.ws + col] : (fp)0;\n";
      else
        o << "        const fp w = sp.val(row, t, col), dw = sp.der(row, t, ih, col);\n";
      o << "        const fp* hb = H + NH * " << in_off << "LL + s * " << d1 << "LL * C + uc;\n";
      for (int m : m1s) o << "        const fp h" << m << " = hb[" << m << "LL * C];\n";
      for (int m : Ms) o << "        const fp g" << m << " = go" << I.out_block << "_" << m << "[cc];\n";
      for (const auto& [a, b] : hgs) o << "        const fp hg" << a << "_" << b << " = h" << a << " * g" << b << ";\n";
      o << "        fp gw = 0;\n";
      for (const auto& [m2, qs] : by_m2) {
        o << "        { fp tq = (fp)" << I.cg[qs[0]] << " * hg" << I.m1[qs[0]] << "_" << I.M[qs[0]] << ";";
        for (size_t i = 1; i < qs.size(); ++i)
          o << " tq += (fp)" << I.cg[qs[i]] << " * hg" << I.m1[qs[i]] << "_" << I.M[qs[i]] << ";";
        o << " gw += y" << m2 << " * tq; gyl[" << m2 << "] += w * tq; }\n";
      }
      if (wm)
        o << "        if (wm.gWm) { fp* q = wm.gWm + e * wm.ws + col; if (wm.ovw) *q = gw; else *q += gw; }\n";
      o << "        grp += gw * dw;\n";
      if (fused) {  // reverse edge n -> s: the same weight, Y(-x) = (-1)^l Y(x), dE/dout of s
        int lsh = 0;
        while ((lsh + 1) * (lsh + 1) <= I.sh_off) ++lsh;  // sh block l from its offset l^2
        const int out_off = int(host.ir_out.b[I.out_block].off), d2 = 2 * host.ir_out.b[I.out_block].l + 1;
        const int ibase = int(host.ir_in.b[I.in_block].off / host.C);
        std::map<std::pair<int, int>, std::vector<size_t>> by_pair;
        for (size_t q = 0; q < I.cg.size(); ++q) by_pair[{I.m1[q], I.M[q]}].push_back(q);
        std::map<int, std::vector<std::pair<int, int>>> by_m1;
        for (const auto& kv : by_pair) by_m1[kv.first.first].push_back(kv.first);
        o << "        if (fz) {\n          const fp* gs = GO + N * " << out_off << "LL + s * " << d2 << "LL * C + uc;\n";
        o << "          const fp wr = " << (lsh % 2 ? "-w" : "w") << ";\n";
        for (int m : Ms) o << "          const fp q" << m << " = gs[" << m << "LL * C];\n";
        for (const auto& [m1, prs] : by_m1) {
          o << "          { fp z = 0;\n";
          for (const auto& pr : prs) {
            const auto& qs = by_pair[pr];
            o << "            { fp c = (fp)" << I.cg[qs[0]] << " * y" << I.sh_off + I.m2[qs[0]] << ";";
            for (size_t i = 1; i < qs.size(); ++i) o << " c += (fp)" << I.cg[qs[i]] << " * y" << I.sh_off + I.m2[qs[i]] << ";";
            o << " z += c * q" << pr.second << "; }\n";
          }
          o << "            hacc[cc][" << ibase + m1 << "] += wr * z; }\n";
        }
        o << "        }\n";
      }
      o << "      }\n";
    }
    o << "      }\n";  // channels of this thread
    o << "    }\n    fp* pp = part + (par * RB + cnt) * ((NY + 1) * nw);\n";
    if (nyp) {
      // butterfly transpose-reduce: after log2(NYP) exchange stages lane l holds the lane-sum of component l
      for (int ob = nyp / 2; ob >= 1; ob >>= 1) {
        o << "    {\n      const bool up = (lane & " << ob << ") != 0;\n";
        for (int i = 0; i < ob; ++i)
          o << "      { const fp snd = up ? gyl[" << i << "] : gyl[" << i + ob << "]; const fp keep = up ? gyl[" << i + ob
            << "] : gyl[" << i << "]; gyl[" << i << "] = keep + __shfl_xor_sync(0xffffffffu, snd, " << ob << "); }\n";
        o << "    }\n";
      }
      if (nyp == 16) o << "    gyl[0] += __shfl_xor_sync(0xffffffffu, gyl[0], 16);\n";
      o << "    if (lane < NY) pp[lane * nw + wid] = gyl[0];\n";
    } else {
      o << "#pragma unroll\n    for (int k = 0; k < NY; ++k) {\n      fp v = gyl[k];\n#pragma unroll\n"
           "      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);\n"
           "      if (lane == 0) pp[k * nw + wid] = v;\n    }\n";
    }
    o << R"SRC(    {
      fp v = grp;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (lane == 0) pp[NY * nw + wid] = v;
    }
    if (u == 0) eids[par * RB + cnt] = e;
    if (++cnt == RB) flush();
  }
  if (cnt) flush();
)SRC";
    if (fused) {  // GH rows of node n (untiled: NH == N); with J chunks, per-chunk partials summed by k_add_parts
      o << "  if (fz && u < UC) {\n#pragma unroll\n    for (int cc = 0; cc < CPT; ++cc) {\n      const int uc = u + cc * UC;\n";
      for (const auto& B : host.ir_in.b) {
        const int d = 2 * B.l + 1;
        for (int m = 0; m < d; ++m) {
          o << "      { const long long ix = N * " << B.off << "LL + (n * " << d << "LL + " << m << ") * C + uc;\n";
          o << "        if (GHp) GHp[(long long)chunk * N * " << host.ir_in.dim << "LL + ix] = hacc[cc][" << B.off / host.C + m
            << "]; else GH[ix] += hacc[cc][" << B.off / host.C + m << "]; }\n";
        }
      }
      o << "    }\n  }\n";
    }
    o << "}\n";
    return o.str();
  }

  // acc[out] += w * sum_q cg y_m2 x_in through the warp-uniform c(m1,M) = sum_m2 cg y_m2: one FMA per CG entry,
  // then one per (m1, M) pair. Forward: x = h (in m1), out M. Sender pass (send): x = g (in M), out m1.
  template <class Ins>
  static void gen_contract(std::ostringstream& o, const Ins& I, bool send, int base, int cpt = 0) {
    std::map<std::pair<int, int>, std::vector<size_t>> by_pair;
    for (size_t q = 0; q < I.cg.size(); ++q) by_pair[{I.m1[q], I.M[q]}].push_back(q);
    std::map<int, std::vector<std::pair<int, int>>> by_out;
    for (const auto& kv : by_pair) by_out[send ? kv.first.first : kv.first.second].push_back(kv.first);
    // cpt > 0: names carry a channel suffix (w_c, g<M>_c, acc[c][...]) and c(m1,M) is shared by the channels
    const int nc = std::max(cpt, 1);
    auto sfx = [&](int cc) { return cpt ? "_" + std::to_string(cc) : std::string(); };
    for (const auto& [out, prs] : by_out) {
      o << "      {\n";
      for (int cc = 0; cc < nc; ++cc) o << "        fp z" << sfx(cc) << " = 0;\n";
      for (const auto& pr : prs) {
        const auto& qs = by_pair[pr];
        o << "        { fp c = (fp)" << I.cg[qs[0]] << " * y" << I.sh_off + I.m2[qs[0]] << ";";
        for (size_t i = 1; i < qs.size(); ++i) o << " c += (fp)" << I.cg[qs[i]] << " * y" << I.sh_off + I.m2[qs[i]] << ";";
        for (int cc = 0; cc < nc; ++cc)
          o << " z" << sfx(cc) << " += c * " << (send ? "g" : "h") << (send ? pr.second : pr.first) << sfx(cc) << ";";
        o << " }\n";
      }
      for (int cc = 0; cc < nc; ++cc)
        o << "        acc" << (cpt ? "[" + std::to_string(cc) + "]" : std::string()) << "[" << base + out << "] += w" << sfx(cc)
          << " * z" << sfx(cc) << ";\n";
      o << "      }\n";
    }
  }
  // Forward / sender-backward: a warp owns (node, 32-channel slab); every accumulator is a register, no barriers.
  std::string gen_fwd_kernel(int NY, bool wm) const {
    std::ostringstream o;
    o.precision(17);
    const int64_t Cc = host.C;
    const int nco = int(host.ir_out.dim / Cc);
    const int cpt = fwd_cpt();
    o << "#define NCO " << nco << "\n#define FCPT " << cpt << "\n";
    o << R"SRC(
)SRC";
    o << "extern \"C\" __global__ void conv_fwd_jit" << (wm ? "_wm" : "") << R"SRC((long long N, long long NH, int C, DSpline sp,
    WSrc wm, const long long* __restrict__ row_ptr, const int* __restrict__ snd, const int* __restrict__ species,
    const int* __restrict__ species_r, const double* __restrict__ r,
    const fp* __restrict__ Y, const fp* __restrict__ H, fp* __restrict__ O) {
  const long long wid = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int slabs = (C + 32 * FCPT - 1) / (32 * FCPT);
  const long long n = wid / slabs;
  if (n >= N) return;
  const int u = (int)(wid % slabs) * 32 * FCPT + lane;
  if (u >= C) return;
  fp acc[FCPT][NCO];
#pragma unroll
  for (int cc = 0; cc < FCPT; ++cc)
#pragma unroll
    for (int k = 0; k < NCO; ++k) acc[cc][k] = 0;
  for (long long e = row_ptr[n]; e < row_ptr[n + 1]; ++e) {
    const fp* row = nullptr;
    fp t = 0, ih = 0;
    const long long s = snd[e];
)SRC";
    if (!wm) o << "    if (!sp.locate(species[s], species_r[n], r[e], row, t, ih)) continue;\n";
    o << "    const fp* Ye = Y + e * NY;\n";
    for (int k = 0; k < NY; ++k) o << "    const fp y" << k << " = Ye[" << k << "];\n";
    for (const auto& I : host.ins) {
      const int in_off = int(host.ir_in.b[I.in_block].off), d1 = 2 * host.ir_in.b[I.in_block].l + 1;
      const int cbase = int(host.ir_out.b[I.out_block].off / Cc);
      std::set<int> m1s;
      for (size_t q = 0; q < I.cg.size(); ++q) m1s.insert(I.m1[q]);
      o << "    {\n      const fp* hb = H + NH * " << in_off << "LL + s * " << d1 << "LL * C + u;\n";
      for (int cc = 0; cc < cpt; ++cc) {
        if (wm)
          o << "      const fp w_" << cc << " = wm.Wm[e * wm.ws + " << I.w_off << "LL + u + " << 32 * cc << "];\n";
        else
          o << "      const fp w_" << cc << " = sp.val(row, t, " << I.w_off << "LL + u + " << 32 * cc << ");\n";
        for (int m : m1s) o << "      const fp h" << m << "_" << cc << " = hb[" << m << "LL * C + " << 32 * cc << "];\n";
      }
      gen_contract(o, I, false, cbase, cpt);
      o << "    }\n";
    }
    o << "  }\n";
    for (const auto& B : host.ir_out.b) {
      const int d = 2 * B.l + 1;
      for (int m = 0; m < d; ++m)
        for (int cc = 0; cc < cpt; ++cc)
          o << "  O[N * " << B.off << "LL + (n * " << d << "LL + " << m << ") * C + u + " << 32 * cc << "] = acc[" << cc
            << "][" << B.off / Cc + m << "];\n";
    }
    o << "}\n";
    return o.str();
  }
  std::string gen_send_kernel(int NY, bool wm) const {
    std::ostringstream o;
    o.precision(17);
    const int64_t Cc = host.C;
    const int nci = int(host.ir_in.dim / Cc);
    const int cpt = send_cpt();  // channels per thread: u and u + 32 of a 64-channel slab (E22)
    o << "#define NCI " << nci << "\n#define SCPT " << cpt << "\n";
    o << R"SRC(
)SRC";
    o << "extern \"C\" __global__ void conv_send_jit" << (wm ? "_wm" : "") << R"SRC((long long N, long long NH, long long n0,
    long long NS, const int* __restrict__ snodes, int C, DSpline sp, WSrc wm, const long long* __restrict__ send_ptr,
    const int* __restrict__ send_edges, const int* __restrict__ rcv, const long long* __restrict__ vrow,
    const int* __restrict__ species,
    const double* __restrict__ r, const fp* __restrict__ Y, const fp* __restrict__ GO, fp* __restrict__ GH,
    const int* __restrict__ skip) {
  if (skip && *skip) return;  // the fused receiver pass formed dE/dH (#23 residual)
  const long long wid = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int slabs = (C + 32 * SCPT - 1) / (32 * SCPT);
  const long long b_ = wid / slabs;
  if (b_ >= NS) return;
  const long long s = snodes ? (long long)snodes[b_] : b_;
  const int u = (int)(wid % slabs) * 32 * SCPT + lane;
  if (u >= C) return;
  fp acc[SCPT][NCI];
#pragma unroll
  for (int cc = 0; cc < SCPT; ++cc)
#pragma unroll
    for (int k = 0; k < NCI; ++k) acc[cc][k] = 0;
  for (long long q0 = send_ptr[b_]; q0 < send_ptr[b_ + 1]; ++q0) {
    const long long e = send_edges[q0];
    const long long n = rcv ? (long long)rcv[e] : n0 + csr_row(vrow, N, e);
    const fp* row = nullptr;
    fp t = 0, ih = 0;
)SRC";
    if (!wm) o << "    if (!sp.locate(species[s], species[n], r[e], row, t, ih)) continue;\n";
    o << "    const fp* Ye = Y + e * NY;\n";
    for (int k = 0; k < NY; ++k) o << "    const fp y" << k << " = Ye[" << k << "];\n";
    for (const auto& I : host.ins) {
      const int out_off = int(host.ir_out.b[I.out_block].off), d2 = 2 * host.ir_out.b[I.out_block].l + 1;
      const int ibase = int(host.ir_in.b[I.in_block].off / Cc);
      std::set<int> Ms;
      for (size_t q = 0; q < I.cg.size(); ++q) Ms.insert(I.M[q]);
      o << "    {\n      const fp* gb = GO + N * " << out_off << "LL + (n - n0) * " << d2 << "LL * C + u;\n";
      for (int cc = 0; cc < cpt; ++cc) {
        if (wm)
          o << "      const fp w_" << cc << " = wm.Wm[e * wm.ws + " << I.w_off << "LL + u + " << 32 * cc << "];\n";
        else
          o << "      const fp w_" << cc << " = sp.val(row, t, " << I.w_off << "LL + u + " << 32 * cc << ");\n";
        for (int m : Ms) o << "      const fp g" << m << "_" << cc << " = gb[" << m << "LL * C + " << 32 * cc << "];\n";
      }
      gen_contract(o, I, true, ibase, cpt);
      o << "    }\n";
    }
    o << "  }\n";
    for (const auto& B : host.ir_in.b) {
      const int d = 2 * B.l + 1;
      for (int m = 0; m < d; ++m)
        for (int cc = 0; cc < cpt; ++cc)
          o << "  GH[NH * " << B.off << "LL + (s * " << d << "LL + " << m << ") * C + u + " << 32 * cc << "] += acc[" << cc
            << "][" << B.off / Cc + m << "];\n";
    }
    o << "}\n";
    return o.str();
  }
  void build_jit_recv(CudaEngineImpl& E, bool wm) {
    const char* en = std::getenv("TM_JIT");
    if (en && std::string(en) == "0") return;
    const int NY = int(E.values[0].cols);
    const bool want_fused = !wm && conv_fuse_env() == 1;  // opt-in (TM_CONV_FUSE=1): only then compiled
    const std::string src = gen_recv_src(NY, wm, true) + gen_fwd_kernel(NY, wm) + gen_send_kernel(NY, wm) +
                            (want_fused ? gen_recv_src(NY, false, false, true) : std::string());
    cuda_detail::DriverModule& mod = wm ? jit_mod_wm : jit_mod;
    CUfunction& f_recv = wm ? jit_recv_wm : jit_recv;
    CUfunction& f_fwd = wm ? jit_fwd_wm : jit_fwd;
    CUfunction& f_send = wm ? jit_send_wm : jit_send;
    const std::string sfx = wm ? "_wm" : "";
    int maj = 0, mnr = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, E.device);
    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, E.device);
    const std::string arch = "--gpu-architecture=sm_" + std::to_string(maj * 10 + mnr);
    const char* opts[] = {arch.c_str(), "--std=c++17", "-default-device"};
    cuda_detail::NvrtcProgram prog;
    const char* conv_notice =
        "a convolution layer could not use the NVRTC-specialised kernels (see the NVRTC message on "
        "standard error, if any; check that libnvrtc is available): using the generic CUDA kernels, "
        "which are several times slower";
    if (nvrtcCreateProgram(&prog.handle, src.c_str(), "conv_recv.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) {
      E.notify(conv_notice);
      return;
    }
    const nvrtcResult rc = nvrtcCompileProgram(prog, 3, opts);
    if (rc != NVRTC_SUCCESS) {
      size_t ls = 0;
      nvrtcGetProgramLogSize(prog, &ls);
      std::string log(ls, '\0');
      nvrtcGetProgramLog(prog, log.data());
      fprintf(stderr, "turbomace: NVRTC receiver kernel failed (using the generic kernel):\n%s\n", log.c_str());
      E.notify(conv_notice);
      return;
    }
    size_t n = 0;
    nvrtcGetCUBINSize(prog, &n);
    std::vector<char> cubin(n);
    nvrtcGetCUBIN(prog, cubin.data());
    cudaFree(nullptr);  // make sure the primary context is current for the driver API
    if (mod.load(cubin.data()) != CUDA_SUCCESS ||
        cuModuleGetFunction(&f_recv, mod, ("conv_recv_jit" + sfx).c_str()) != CUDA_SUCCESS ||
        cuModuleGetFunction(&f_fwd, mod, ("conv_fwd_jit" + sfx).c_str()) != CUDA_SUCCESS ||
        cuModuleGetFunction(&f_send, mod, ("conv_send_jit" + sfx).c_str()) != CUDA_SUCCESS ||
        (want_fused && cuModuleGetFunction(&jit_recv_fused, mod, "conv_recv_fused_jit") != CUDA_SUCCESS)) {
      fprintf(stderr, "turbomace: loading the NVRTC receiver kernel failed (using the generic kernel)\n");
      f_recv = f_fwd = f_send = nullptr;
      if (!wm) jit_recv_fused = nullptr;
      mod.reset();
      E.notify(conv_notice);
    }
    if (env_flag("TM_DEBUG") && f_recv)
      fprintf(stderr, "conv: NVRTC kernels%s ready (%zu bytes of source)\n", wm ? " (materialised weights)" : "", src.size());
  }
  size_t sh_send_blk() const { return sizeof(fp) * (size_t(c.in_dim) + 2 * size_t(c.nT)); }
  size_t sh_send() const {
    return sizeof(fp) * (4 * (2 * size_t(c.nT) + size_t(c.n_ins) * 32) + 4 * size_t(c.nci) * 32);
  }
  // the receiver pass writes every column of every edge of a materialised edge value that only this conv
  // reads (Att block), so its gradient needs no zeroing (#23 att)
  bool gw_full = false;
  void prepare(CudaEngineImpl& E) override {
    {
      const DValue& v = E.val(in[2]);
      int readers = 0;
      for (const auto& op : E.ops)
        for (int k : op->in) readers += k == in[2];
      std::vector<char> hit(size_t(std::max<int64_t>(v.cols, 0)), 0);
      bool ok = !v.provider && v.kind == Kind::Edge && readers == 1;
      for (const auto& I : host.ins)
        for (int64_t u = 0; ok && u < host.C; ++u) {
          const int64_t col = I.w_off + u;
          ok = col >= 0 && col < v.cols && !hit[size_t(col)];
          if (ok) hit[size_t(col)] = 1;
        }
      for (char h : hit) ok = ok && h;
      gw_full = ok;
    }
    const size_t sh_f = sh_fwd();
    const size_t sh_b = sh_send();
    if (std::max(sh_f, sh_b) > E.max_shared)
      throw std::runtime_error("conv: per-node accumulator exceeds shared memory");
    CK(cudaFuncSetAttribute(k_conv_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_f)));
    const bool wm = !spline_w(E);  // materialised weights: edge_mlp output or the exact radial MLP (#23)
    if (wm && !jit_wm_tried && jit_materialised()) {
      jit_wm_tried = true;
      build_jit_recv(E, true);
    } else if (!wm && !jit_tried) {
      jit_tried = true;
      build_jit_recv(E, false);
    }
    {
      const size_t sh_r = sizeof(fp) * size_t(E.values[0].cols + 1) * (threads + 2 * (threads / 32));
      if (sh_r > 48 * 1024) {
        CK(cudaFuncSetAttribute(k_conv_bwd_recv<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_r)));
        CK(cudaFuncSetAttribute(k_conv_bwd_recv<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_r)));
        CK(cudaFuncSetAttribute(k_conv_bwd_recv<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_r)));
        CK(cudaFuncSetAttribute(k_conv_bwd_recv<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_r)));
      }
    }
    if (env_flag("TM_DEBUG")) {
      int nb_f = 0, nb_s = 0, nb_r = 0;
      const size_t sh_r = sizeof(fp) * size_t(E.values[0].cols + 1) * (threads + 2 * (threads / 32));
      CK(cudaFuncSetAttribute(k_conv_bwd_recv<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_r)));
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_f, k_conv_fwd, 128, sh_f));
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_s, k_conv_bwd_send, 128, sh_b));
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_r, k_conv_bwd_recv<1>, threads, sh_r));
      fprintf(stderr,
              "conv: n_ins %d Q %zu nT %d groups %d C %d in_dim %lld out_dim %lld threads %d | smem fwd %zu send %zu recv %zu "
              "| blocks/SM fwd %d send %d recv %d\n",
              c.n_ins, size_t(host.ins.empty() ? 0 : [&] { size_t q = 0; for (auto& I : host.ins) q += I.cg.size(); return q; }()), c.nT, n_groups_fwd, c.C, (long long)c.in_dim, (long long)c.out_dim, threads, sh_f, sh_b, sh_r,
              nb_f, nb_s, nb_r);
    }
    CK(cudaFuncSetAttribute(k_conv_bwd_send, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_b)));
    CK(cudaFuncSetAttribute(k_conv_bwd_send_blk, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sh_send_blk())));
  }
  WSrc wsrc(CudaEngineImpl& E) {
    WSrc w;
    DValue& v = E.val(in[2]);
    if (!v.provider) {
      w.Wm = v.data.p;
      w.gWm = v.needs_grad ? v.grad.p : nullptr;
      w.wstride = v.cols;
      w.ovw = v.grad_overwrite ? 1 : 0;
    } else if (const auto* R = static_cast<const CudaRadial*>(v.provider); R->exact) {
      w.Wm = R->Wm.p;  // exact radial MLP (#23): materialised weights and dW/dr
      w.dWm = R->dWm.p;
      w.wstride = R->host.n_out;
    }
    return w;
  }
  DSpline spl(CudaEngineImpl& E) { return E.val(in[2]).provider ? spline_of(E, in[2]) : DSpline{}; }
  // the weights come from spline tables (else from a materialised WSrc)
  bool spline_w(CudaEngineImpl& E) const {
    const void* p = E.val(in[2]).provider;
    return p && !static_cast<const CudaRadial*>(p)->exact;
  }
  // NVRTC kernels for materialised weights (#23 O1); TM_JIT_WM=0 keeps the generic kernels for them (A/B)
  static bool jit_materialised() {
    static const bool on = [] { const char* v = std::getenv("TM_JIT_WM"); return !(v && std::string(v) == "0"); }();
    return on;
  }
  CUfunction k_fwd(CudaEngineImpl& E) const { return spline_w(E) ? jit_fwd : jit_fwd_wm; }
  CUfunction k_recv(CudaEngineImpl& E) const { return spline_w(E) ? jit_recv : jit_recv_wm; }
  CUfunction k_send(CudaEngineImpl& E) const { return spline_w(E) ? jit_send : jit_send_wm; }
  void forward(CudaEngineImpl& E) override {
    if (E.gv.N == 0) return;
    const DValue& Yv = E.val(in[1]);
    if (CUfunction kf = k_fwd(E)) {
      long long Nn = E.gv.N, NHn = E.gv.NH;
      int Ci = int(c.C);
      DSpline sp = spl(E);
      WSrc ws = wsrc(E);
      const void* a_row = E.gv.row_ptr.p; const void* a_snd = E.gv.sender.p; const void* a_sp = E.gv.species_all.p;
      const void* a_spr = E.gv.species.p;
      const void* a_r = E.gv.r.p; const void* a_Y = Yv.data.p; const void* a_H = E.val(in[0]).data.p;
      void* a_O = E.val(out).data.p;
      void* args[] = {&Nn, &NHn, &Ci, &sp, &ws, &a_row, &a_snd, &a_sp, &a_spr, &a_r, &a_Y, &a_H, &a_O};
      const long long warps = Nn * ((c.C + 32 * fwd_cpt() - 1) / (32 * fwd_cpt()));
      if (cuLaunchKernel(kf, unsigned((warps + 3) / 4), 1, 1, 128, 1, 1, 0, E.stream, args, nullptr) != CUDA_SUCCESS)
        throw cuda_detail::RuntimeError("NVRTC forward kernel launch failed");
      return;
    }
    k_conv_fwd<<<unsigned(E.gv.N * c.slabs), 128, sh_fwd(), E.stream>>>(
        E.gv.N, E.gv.NH, c, spl(E), wsrc(E), E.gv.row_ptr.p, E.gv.sender.p, E.gv.species_all.p, E.gv.species.p,
        E.gv.r.p, Yv.data.p, int(Yv.cols), E.val(in[0]).data.p, E.val(out).data.p);
  }
  // Fused sender pass (opt-in with TM_CONV_FUSE=1, #23 residual): spline weights that do not depend on the edge
  // direction, the whole graph (untiled, no tile view), dE/dH wanted. Whether the graph is symmetric is decided
  // on the device (symf); without it the receiver kernel skips the extra work and the sender kernel runs.
  bool fused_ok(CudaEngineImpl& E, const DValue& Hv) {
    // opt-in (TM_CONV_FUSE=1): with two channels per receiver thread (C = 128) the extra registers made the
    // receiver pass slower than the two passes it replaces (OMAT-0 medium 1080 atoms 4.14 -> 4.52 ms); with
    // three (MACE-OFF23 small) it was not faster than opt-base in alternating rounds (fp32 8.63 vs 8.28 ms,
    // fp64 8.27 vs 7.17 ms at 12288 / 5184 atoms of water).
    if (conv_fuse_env() != 1) return false;
    if (!jit_recv_fused || !Hv.needs_grad || !spline_w(E)) return false;
    if (E.gv.n0 != 0 || E.gv.N != E.g.N || E.gv.NH != E.g.N || E.geo_tiled || !E.g.receiver.p || !E.g.vec.p) return false;
    if (pair_sym < 0) {
      const auto& R = static_cast<const CudaRadial*>(E.val(in[2]).provider)->host;
      pair_sym = 1;
      for (int a = 0; a < R.n_el; ++a)
        for (int b = 0; b < R.n_el; ++b)
          if (R.pair_table[size_t(a) * R.n_el + b] != R.pair_table[size_t(b) * R.n_el + a]) pair_sym = 0;
    }
    return pair_sym == 1;
  }
  void backward(CudaEngineImpl& E) override {
    if (E.gv.N == 0) return;
    DValue& Hv = E.val(in[0]);
    DValue& Yv = E.val(in[1]);
    const int nY = int(Yv.cols);
    const size_t sh_recv = sizeof(fp) * size_t(nY + 1) * (threads + 2 * (threads / 32));
    (void)sh_recv;
    // edge chunks per receiver: enough blocks for about 32 per SM, so small tiles do not leave a part-empty wave
    int J = 1;
    while (J < 8 && E.gv.N * J < int64_t(E.n_sm) * 32) J *= 2;
    E.mark("  conv recv pass");
    const bool fz = fused_ok(E, Hv);
    if (fz && sym_epoch != E.graph_epoch) {  // once per graph: is every edge paired with its reverse?
      symf.ensure(1);
      CK(cudaMemsetAsync(symf.p, 1, sizeof(int), E.stream));
      k_sym_check<<<nblocks(E.g.E, 128), 128, 0, E.stream>>>(E.g.E, E.g.row_ptr.p, E.g.sender.p, E.g.receiver.p,
                                                           E.g.vec.p, symf.p);
      sym_epoch = E.graph_epoch;
    }
    if (CUfunction kr = fz ? jit_recv_fused : k_recv(E)) {  // NVRTC-specialised kernel
      long long Nn = E.gv.N, NHn = E.gv.NH;
      int Ci = int(c.C), Ji = J;
      DSpline sp = spl(E);
      WSrc ws = wsrc(E);
      const void* a_row = E.gv.row_ptr.p; const void* a_snd = E.gv.sender.p; const void* a_sp = E.gv.species_all.p;
      const void* a_spr = E.gv.species.p;
      const void* a_r = E.gv.r.p; const void* a_Y = Yv.data.p; const void* a_H = Hv.data.p;
      const void* a_GO = E.val(out).grad.p; void* a_gY = Yv.grad.p; void* a_gr = E.val(E.r_id).grad.p;
      if (fz && J > 1) ghp.ensure(size_t(J) * size_t(E.gv.N) * size_t(c.in_dim));
      void* a_GH = Hv.grad.p; void* a_GHp = fz && J > 1 ? ghp.p : nullptr; const void* a_sym = symf.p;
      void* args[] = {&Nn, &NHn, &Ci, &Ji, &sp, &ws, &a_row, &a_snd, &a_sp, &a_spr, &a_r, &a_Y, &a_H, &a_GO, &a_gY, &a_gr,
                      &a_GH, &a_GHp, &a_sym};
      const int rthreads = recv_threads();
      const unsigned sh = unsigned(sizeof(long long) * 2 * kRecvBatch + sizeof(fp) * 2 * kRecvBatch * (nY + 1) * (rthreads / 32));
      if (cuLaunchKernel(kr, unsigned(E.gv.N * J), 1, 1, unsigned(rthreads), 1, 1, sh, E.stream, args, nullptr) !=
          CUDA_SUCCESS)
        throw cuda_detail::RuntimeError("NVRTC receiver kernel launch failed");
      if (fz && J > 1) {
        const int64_t nn = E.gv.N * c.in_dim;
        k_add_parts<<<nblocks(nn, 256), 256, 0, E.stream>>>(nn, J, ghp.p, Hv.grad.p, symf.p);
      }
    } else {
    const int Jp = J >= 8 ? 8 : J >= 4 ? 4 : J >= 2 ? 2 : 1;  // template instances
#define TM_RECV(JJ)                                                                                       \
  k_conv_bwd_recv<JJ><<<unsigned(E.gv.N * JJ), threads, sh_recv, E.stream>>>(                              \
      E.gv.N, E.gv.NH, c, spl(E), wsrc(E), E.gv.row_ptr.p, E.gv.sender.p, E.gv.species_all.p, E.gv.species.p, \
      E.gv.r.p, Yv.data.p, nY, Hv.data.p, E.val(out).grad.p, Yv.grad.p, E.val(E.r_id).grad.p)
    if (Jp == 8) TM_RECV(8);
    else if (Jp == 4) TM_RECV(4);
    else if (Jp == 2) TM_RECV(2);
    else TM_RECV(1);
#undef TM_RECV
    }
    E.unmark();
    if (Hv.needs_grad && E.gv.n_snd == 0) return;
    E.mark("  conv send pass");
    struct Unmark {
      CudaEngineImpl& e;
      ~Unmark() { e.unmark(); }
    } unmark_send{E};
    if (CUfunction ks = k_send(E); Hv.needs_grad && ks) {
      long long Nn = E.gv.N, NHn = E.gv.NH, n0 = E.gv.n0, NS = E.gv.n_snd;
      int Ci = int(c.C);
      DSpline sp = spl(E);
      WSrc ws = wsrc(E);
      const void* a_sn = E.gv.snodes.p;
      const void* a_sptr = E.gv.send_ptr.p; const void* a_se = E.gv.send_edges32.p; const void* a_rcv = E.gv.receiver.p;
      const void* a_vrow = E.gv.row_ptr.p;
      const void* a_sp = E.gv.species_all.p; const void* a_r = E.gv.r.p; const void* a_Y = Yv.data.p;
      const void* a_GO = E.val(out).grad.p; void* a_GH = Hv.grad.p;
      const void* a_skip = fz ? symf.p : nullptr;  // the fused receiver pass did this (if the graph is symmetric)
      void* args[] = {&Nn, &NHn, &n0, &NS, &a_sn, &Ci, &sp, &ws, &a_sptr, &a_se, &a_rcv, &a_vrow, &a_sp, &a_r, &a_Y, &a_GO,
                      &a_GH, &a_skip};
      const int slabs = int((c.C + 32 * send_cpt() - 1) / (32 * send_cpt()));
      auto launch = [&] {
        const long long warps = NS * slabs;
        if (warps && cuLaunchKernel(ks, unsigned((warps + 3) / 4), 1, 1, 128, 1, 1, 0, E.stream, args, nullptr) !=
                         CUDA_SUCCESS)
          throw cuda_detail::RuntimeError("NVRTC sender kernel launch failed");
      };
      if (!E.chunks.empty() && E.gv.n0 == 0 && E.gv.N == E.g.N) {  // untiled, in receiver blocks (#36)
        for (const auto& ch : E.chunks) {
          NS = ch.nsnd;
          a_sn = E.c_snodes.p + ch.snode_off;
          a_sptr = E.c_sptr.p + ch.sptr_off;
          a_se = E.c_sedges.p;
          launch();
        }
      } else {
        launch();
      }
    } else if (Hv.needs_grad) {
      if (E.gv.n_snd < 5 * E.n_sm)  // small systems: (sender, slab) blocks fill the GPU
        k_conv_bwd_send<<<unsigned(E.gv.n_snd * c.slabs), 128, sh_send(), E.stream>>>(
            E.gv.N, E.gv.NH, E.gv.n0, E.gv.snodes.p, c, spl(E), wsrc(E), E.gv.send_ptr.p, E.gv.send_edges32.p,
            E.gv.receiver.p, E.gv.row_ptr.p, E.gv.species_all.p, E.gv.r.p, Yv.data.p, nY, E.val(out).grad.p,
            Hv.grad.p);
      else
        k_conv_bwd_send_blk<<<unsigned(E.gv.n_snd), threads, sh_send_blk(), E.stream>>>(
            E.gv.N, E.gv.NH, E.gv.n0, E.gv.snodes.p, c, spl(E), wsrc(E), E.gv.send_ptr.p, E.gv.send_edges32.p,
            E.gv.receiver.p, E.gv.row_ptr.p, E.gv.species_all.p, E.gv.r.p, Yv.data.p, nY, E.val(out).grad.p,
            Hv.grad.p);
    }
  }
};

// Compile `src` with NVRTC for the engine's device and load the cubin; returns false (after logging) on failure.
bool nvrtc_load(const std::string& src, const char* name, int device, cuda_detail::DriverModule& mod) {
  int maj = 0, mnr = 0;
  cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device);
  cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, device);
  const std::string arch = "--gpu-architecture=sm_" + std::to_string(maj * 10 + mnr);
  const char* opts[] = {arch.c_str(), "--std=c++17", "-default-device"};
  cuda_detail::NvrtcProgram prog;
  if (nvrtcCreateProgram(&prog.handle, src.c_str(), name, 0, nullptr, nullptr) != NVRTC_SUCCESS) return false;
  if (nvrtcCompileProgram(prog, 3, opts) != NVRTC_SUCCESS) {
    size_t ls = 0;
    nvrtcGetProgramLogSize(prog, &ls);
    std::string log(ls, '\0');
    nvrtcGetProgramLog(prog, log.data());
    fprintf(stderr, "turbomace: NVRTC %s failed (using the generic kernel):\n%s\n", name, log.c_str());
    return false;
  }
  size_t n = 0;
  nvrtcGetCUBINSize(prog, &n);
  std::vector<char> cubin(n);
  nvrtcGetCUBIN(prog, cubin.data());
  cudaFree(nullptr);  // make sure the primary context is current for the driver API
  return mod.load(cubin.data()) == CUDA_SUCCESS;
}

struct CSymcon : COp {
  void bwd_reads(std::vector<int>& v) const override { v.push_back(in[0]); }
  SymconOp host;
  SymDev d{};
  DBuf<int64_t> comp_off;
  DBuf<int32_t> comp_d, comp_m, el_slot;
  struct Blk {
    SymBlockDev dev{};
    DBuf<int32_t> parent, last, pM, pmono;
    DBuf<fp> coef;
  };
  std::vector<Blk> blks;
  int threads = 32;
  cuda_detail::DriverModule jit_mod;  // NVRTC-specialised kernels (monomials, entries and indices baked in)
  CUfunction jit_fwd = nullptr, jit_bwd = nullptr;  // the (first) forward and backward kernels
  // depth-first walk split into parts (one module per kernel, launched in order)
  std::vector<std::unique_ptr<cuda_detail::DriverModule>> part_mods;
  std::vector<CUfunction> part_fwd, part_bwd;
  bool jit_tried = false;
  // depth-first walk of the union monomial forest (#23): NVRTC code generation and the generic walk kernels.
  // TM_SYMCON_DFS=0 restores the per-block kernels with every stored monomial live (A/B).
  const bool dfs = [] {
    const char* e = std::getenv("TM_SYMCON_DFS");
    return !(e && std::string(e) == "0");
  }();
  bool walk_ok = false;  // the generic walk kernels can run this model
  SymWalkDev wd{};
  DBuf<int32_t> w_walk, w_pairs, w_out_d, w_out_m;
  DBuf<int64_t> w_out_off;
  DBuf<fp> w_coef;  // [n_slots][P_total][C]
  explicit CSymcon(const Params& p) : host(p) {
    std::vector<int64_t> co;
    std::vector<int32_t> cd;
    for (int i = 0; i < host.n_comp; ++i) {
      co.push_back(host.ir_in.b[host.comp_block[i]].off);
      cd.push_back(2 * host.ir_in.b[host.comp_block[i]].l + 1);
    }
    comp_off.upload(co);
    comp_d.upload(cd);
    comp_m.upload(host.comp_m);
    d.C = int(host.C);
    d.n_comp = int(host.n_comp);
    d.agnostic = host.agnostic;
    d.comp_off = comp_off.p;
    d.comp_d = comp_d.p;
    d.comp_m = comp_m.p;
    if (host.n_comp > kMaxComp) throw std::runtime_error("symcon: too many input components");
    threads = pow2_at_least(d.C);
    blks.resize(host.blocks.size());
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = host.ir_out;
  }
  void prepare(CudaEngineImpl& E) override {
    host.prepare_coefs(E.n_elements, E.present);
    el_slot.upload(host.el_slot);
    d.el_slot = el_slot.p;
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const auto& B = host.blocks[b];
      Blk& K = blks[b];
      int n_store = 0;
      for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
      if (n_store > kMaxStore) throw std::runtime_error("symcon: too many stored monomials");
      if (B.L > kMaxL) throw std::runtime_error("symcon: output l too large");
      K.parent.upload(B.parent);
      K.last.upload(B.last);
      K.pM.upload(B.pM);
      K.pmono.upload(B.pmono);
      K.coef.upload(B.coef);
      K.dev.L = B.L;
      K.dev.n_mono = int(B.n_mono);
      K.dev.n_store = n_store;
      K.dev.P = int64_t(B.pM.size());
      K.dev.out_off = host.ir_out.b[b].off;
      K.dev.parent = K.parent.p;
      K.dev.last = K.last.p;
      K.dev.pM = K.pM.p;
      K.dev.pmono = K.pmono.p;
      K.dev.coef = K.coef.p;
    }
    if (dfs) build_walk();
    if (!jit_tried) {
      jit_tried = true;
      build_jit(E);
    }
    if (dfs && walk_ok && !jit_fwd) upload_walk();
  }

  // the union monomial forest is built by the host op (SymconOp::build_walk)
  void build_walk() { walk_ok = host.n_out <= kWalkOut && host.max_depth <= kWalkDepth; }

  // device tables of the generic walk kernels (only when the NVRTC kernels are not used)
  void upload_walk() {
    std::vector<int32_t> wk, pr, od, om;
    std::vector<int64_t> oo;
    for (const auto& w : host.walk) wk.insert(wk.end(), {w.last, w.depth, w.pb, w.pe});
    for (const auto& p : host.wpairs) pr.insert(pr.end(), {p.slot, p.qg});
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const int dd = 2 * host.blocks[b].L + 1;
      for (int m = 0; m < dd; ++m) {
        oo.push_back(host.ir_out.b[b].off);
        od.push_back(dd);
        om.push_back(m);
      }
    }
    w_walk.upload(wk);
    w_pairs.upload(pr);
    w_out_d.upload(od);
    w_out_m.upload(om);
    w_out_off.upload(oo);
    w_coef.upload(host.coef_all);
    wd.n_walk = int(host.walk.size());
    wd.n_out = host.n_out;
    wd.P_total = int(host.P_total);
    wd.walk = w_walk.p;
    wd.pairs = w_pairs.p;
    wd.coef = w_coef.p;
    wd.out_off = w_out_off.p;
    wd.out_d = w_out_d.p;
    wd.out_m = w_out_m.p;
  }

  // NVRTC source of the depth-first walk over preorder nodes [i0, i1) (one part; large walks are split so each
  // kernel stays small: NVVM compile time grows faster than linearly with the kernel size). One scope per monomial
  // holds its value w<depth> (backward: also its gradient g<depth>), so the live state is the walk depth plus the
  // accumulators. The ancestors of i0 outside the part are reopened (values recomputed, no pairs). Part 0 writes
  // every output (and honours ovw for every input gradient); later parts add what they touch, launched in order.
  std::string gen_part_dfs(int i0, int i1, bool fwd) const {
    const auto& W = host.walk;
    const auto& WP = host.wpairs;
    const bool first = i0 == 0;
    std::ostringstream o;
    o.precision(17);
    o << "typedef " << (std::is_same_v<fp, float> ? "float" : "double") << " fp;\n";
    std::string params;
    for (size_t b = 0; b < host.blocks.size(); ++b) params += ", const fp* __restrict__ cf" + std::to_string(b);
    if (fwd)
      o << "extern \"C\" __global__ void symcon_fwd_jit(long long N, int C, const int* __restrict__ species, "
           "const int* __restrict__ el_slot, const fp* __restrict__ in, fp* __restrict__ O"
        << params << ") {\n";
    else
      o << "extern \"C\" __global__ void symcon_bwd_jit(long long N, int C, const int* __restrict__ species, "
           "const int* __restrict__ el_slot, const fp* __restrict__ in, const fp* __restrict__ GO, "
           "fp* __restrict__ GX"
        << params << ", int ovw) {\n";
    o << "  const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n  if (gid >= N * C) return;\n"
      << "  const long long n = gid / C;\n  const int u = (int)(gid % C);\n";
    // ancestors of i0 (the nearest earlier node of each smaller depth)
    std::vector<int> anc(size_t(W[size_t(i0)].depth), -1);
    for (int j = i0 - 1, need = W[size_t(i0)].depth - 1; j >= 0 && need >= 0; --j)
      if (W[size_t(j)].depth == need) anc[size_t(need--)] = j;
    std::vector<char> comp_used(size_t(host.n_comp), 0), slot_used(size_t(host.n_out), 0), blk_used(host.blocks.size(), 0);
    for (int a : anc) comp_used[size_t(W[size_t(a)].last)] = 1;
    for (int i = i0; i < i1; ++i) {
      comp_used[size_t(W[size_t(i)].last)] = 1;
      for (int p = W[size_t(i)].pb; p < W[size_t(i)].pe; ++p) {
        slot_used[size_t(WP[size_t(p)].slot)] = 1;
        blk_used[size_t(WP[size_t(p)].blk)] = 1;
      }
    }
    for (int i = 0; i < host.n_comp; ++i) {
      if (!comp_used[size_t(i)]) continue;
      const auto& B = host.ir_in.b[host.comp_block[i]];
      o << "  const fp x" << i << " = in[N * " << B.off << "LL + (n * " << 2 * B.l + 1 << "LL + " << host.comp_m[i]
        << ") * C + u];\n";
    }
    o << "  const int slot = el_slot[" << (host.agnostic ? "0" : "species[n]") << "];\n";
    for (size_t b = 0; b < host.blocks.size(); ++b)
      if (blk_used[b])
        o << "  const fp* c" << b << " = cf" << b << " + (long long)slot * " << host.blocks[b].pM.size()
          << "LL * C + u;\n";
    auto wexpr = [](const SymconOp::WalkNode& w) {
      return w.depth == 0 ? "x" + std::to_string(w.last)
                          : "w" + std::to_string(w.depth - 1) + " * x" + std::to_string(w.last);
    };
    auto out_at = [&](int b, int m, const char* arr) {
      const int dd = 2 * host.blocks[size_t(b)].L + 1;
      return std::string(arr) + "[N * " + std::to_string(host.ir_out.b[size_t(b)].off) + "LL + (n * " +
             std::to_string(dd) + "LL + " + std::to_string(m) + ") * C + u]";
    };
    std::vector<int32_t> lasts;  // last component of each open scope
    if (fwd) {
      for (int sl = 0; sl < host.n_out; ++sl)
        if (first || slot_used[size_t(sl)]) o << "  fp a" << sl << " = 0;\n";
      for (int a : anc) o << "{ const fp w" << W[size_t(a)].depth << " = " << wexpr(W[size_t(a)]) << ";\n";
      int open = int(anc.size());
      for (int i = i0; i < i1; ++i) {
        const auto& w = W[size_t(i)];
        for (; open > w.depth; --open) o << "}\n";
        o << "{ const fp w" << w.depth << " = " << wexpr(w) << ";\n";
        for (int p = w.pb; p < w.pe; ++p)
          o << "a" << WP[size_t(p)].slot << " += c" << WP[size_t(p)].blk << "[" << WP[size_t(p)].q << "LL * C] * w"
            << w.depth << ";\n";
        open = w.depth + 1;
      }
      for (; open > 0; --open) o << "}\n";
      for (size_t b = 0; b < host.blocks.size(); ++b)
        for (int m = 0; m < 2 * host.blocks[b].L + 1; ++m) {
          const int sl = host.slot_base[b] + m;
          if (first) o << "  " << out_at(int(b), m, "O") << " = a" << sl << ";\n";
          else if (slot_used[size_t(sl)]) o << "  " << out_at(int(b), m, "O") << " += a" << sl << ";\n";
        }
    } else {
      for (int i = 0; i < host.n_comp; ++i)
        if (comp_used[size_t(i)]) o << "  fp gx" << i << " = 0;\n";
      for (size_t b = 0; b < host.blocks.size(); ++b)
        for (int m = 0; m < 2 * host.blocks[b].L + 1; ++m)
          if (slot_used[size_t(host.slot_base[b] + m)])
            o << "  const fp go" << host.slot_base[b] + m << " = " << out_at(int(b), m, "GO") << ";\n";
      auto close = [&]() {
        const int k = int(lasts.size()) - 1;
        const int l = lasts.back();
        if (k == 0) o << "gx" << l << " += g0; }\n";
        else
          o << "gx" << l << " += g" << k << " * w" << k - 1 << "; g" << k - 1 << " += g" << k << " * x" << l
            << "; }\n";
        lasts.pop_back();
      };
      for (int a : anc) {
        o << "{ const fp w" << W[size_t(a)].depth << " = " << wexpr(W[size_t(a)]) << "; fp g" << W[size_t(a)].depth
          << " = 0;\n";
        lasts.push_back(W[size_t(a)].last);
      }
      for (int i = i0; i < i1; ++i) {
        const auto& w = W[size_t(i)];
        while (int(lasts.size()) > w.depth) close();
        o << "{ const fp w" << w.depth << " = " << wexpr(w) << "; fp g" << w.depth << " = 0;\n";
        for (int p = w.pb; p < w.pe; ++p)
          o << "g" << w.depth << " += c" << WP[size_t(p)].blk << "[" << WP[size_t(p)].q << "LL * C] * go"
            << WP[size_t(p)].slot << ";\n";
        lasts.push_back(w.last);
      }
      while (!lasts.empty()) close();
      for (int i = 0; i < host.n_comp; ++i) {
        const auto& B = host.ir_in.b[host.comp_block[i]];
        const std::string at = "GX[N * " + std::to_string(B.off) + "LL + (n * " + std::to_string(2 * B.l + 1) +
                               "LL + " + std::to_string(host.comp_m[i]) + ") * C + u]";
        if (first)
          o << "  " << at << " = (ovw ? (fp)0 : " << at << ") + " << (comp_used[size_t(i)] ? "gx" + std::to_string(i) : "(fp)0")
            << ";\n";
        else if (comp_used[size_t(i)])
          o << "  " << at << " += gx" << i << ";\n";
      }
    }
    o << "}\n";
    return o.str();
  }

  // preorder ranges of at most `budget` lines (walk nodes plus pairs) each
  std::vector<std::pair<int, int>> dfs_parts(size_t budget) const {
    std::vector<std::pair<int, int>> parts;
    int start = 0;
    size_t acc = 0;
    for (int i = 0; i < int(host.walk.size()); ++i) {
      const size_t c = 1 + size_t(host.walk[size_t(i)].pe - host.walk[size_t(i)].pb);
      if (acc && acc + c > budget) {
        parts.push_back({start, i});
        start = i;
        acc = 0;
      }
      acc += c;
    }
    if (start < int(host.walk.size())) parts.push_back({start, int(host.walk.size())});
    return parts;
  }

  // monomial value expression of block B, monomial index `mo` (stored ones are v<i>, leaves are computed)
  static std::string sym_val(const Block& B, int n_store, int mo) {
    if (mo < n_store) return "v" + std::to_string(mo);
    const std::string x = "x" + std::to_string(B.last[mo]);
    return B.parent[mo] < 0 ? x : "v" + std::to_string(B.parent[mo]) + " * " + x;
  }
  std::string gen_src() const {
    std::ostringstream o;
    o.precision(17);
    o << "typedef " << (std::is_same_v<fp, float> ? "float" : "double") << " fp;\n";
    std::string params, args_cf;
    for (size_t b = 0; b < host.blocks.size(); ++b) params += ", const fp* __restrict__ cf" + std::to_string(b);
    auto gather = [&](bool grad_out) {
      std::ostringstream g;
      g << "  const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n  if (gid >= N * C) return;\n"
        << "  const long long n = gid / C;\n  const int u = (int)(gid % C);\n";
      for (int i = 0; i < host.n_comp; ++i) {
        const auto& B = host.ir_in.b[host.comp_block[i]];
        g << "  const fp x" << i << " = in[N * " << B.off << "LL + (n * " << 2 * B.l + 1 << "LL + " << host.comp_m[i]
          << ") * C + u];\n";
      }
      g << "  const int slot = el_slot[" << (host.agnostic ? "0" : "species[n]") << "];\n";
      (void)grad_out;
      return g.str();
    };
    auto vdefs = [&](const Block& B, int n_store, const char* ind) {
      std::ostringstream v;
      for (int i = 0; i < n_store; ++i)
        v << ind << "const fp v" << i << " = "
          << (B.parent[i] < 0 ? "x" + std::to_string(B.last[i])
                              : "v" + std::to_string(B.parent[i]) + " * x" + std::to_string(B.last[i]))
          << ";\n";
      return v.str();
    };
    // ---- forward
    o << "extern \"C\" __global__ void symcon_fwd_jit(long long N, int C, const int* __restrict__ species, "
         "const int* __restrict__ el_slot, const fp* __restrict__ in, fp* __restrict__ O"
      << params << ") {\n"
      << gather(false);
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const auto& B = host.blocks[b];
      int n_store = 0;
      for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
      const int dd = 2 * B.L + 1, P = int(B.pM.size());
      o << "  {\n    const fp* cf = cf" << b << " + (long long)slot * " << P << "LL * C + u;\n"
        << vdefs(B, n_store, "    ");
      for (int m = 0; m < dd; ++m) o << "    fp a" << m << " = 0;\n";
      for (int q = 0; q < P; ++q)
        o << "    a" << B.pM[q] << " += cf[" << q << "LL * C] * (" << sym_val(B, n_store, B.pmono[q]) << ");\n";
      for (int m = 0; m < dd; ++m)
        o << "    O[N * " << host.ir_out.b[b].off << "LL + (n * " << dd << "LL + " << m << ") * C + u] = a" << m << ";\n";
      o << "  }\n";
    }
    o << "}\n";
    // ---- backward
    o << "extern \"C\" __global__ void symcon_bwd_jit(long long N, int C, const int* __restrict__ species, "
         "const int* __restrict__ el_slot, const fp* __restrict__ in, const fp* __restrict__ GO, fp* __restrict__ GX"
      << params << ", int ovw) {\n"
      << gather(true);
    for (int i = 0; i < host.n_comp; ++i) o << "  fp gx" << i << " = 0;\n";
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const auto& B = host.blocks[b];
      int n_store = 0;
      for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
      const int dd = 2 * B.L + 1, P = int(B.pM.size());
      o << "  {\n    const fp* cf = cf" << b << " + (long long)slot * " << P << "LL * C + u;\n"
        << vdefs(B, n_store, "    ");
      for (int m = 0; m < dd; ++m)
        o << "    const fp go" << m << " = GO[N * " << host.ir_out.b[b].off << "LL + (n * " << dd << "LL + " << m
          << ") * C + u];\n";
      for (int i = 0; i < n_store; ++i) o << "    fp gv" << i << " = 0;\n";
      for (int q = 0; q < P; ++q) {
        const int mo = B.pmono[q];
        o << "    { const fp g = cf[" << q << "LL * C] * go" << B.pM[q] << "; ";
        if (mo < n_store) o << "gv" << mo << " += g;";
        else if (B.parent[mo] < 0) o << "gx" << B.last[mo] << " += g;";
        else
          o << "gx" << B.last[mo] << " += g * v" << B.parent[mo] << "; gv" << B.parent[mo] << " += g * x"
            << B.last[mo] << ";";
        o << " }\n";
      }
      for (int i = n_store - 1; i >= 0; --i) {
        if (B.parent[i] < 0) o << "    gx" << B.last[i] << " += gv" << i << ";\n";
        else
          o << "    gx" << B.last[i] << " += gv" << i << " * v" << B.parent[i] << "; gv" << B.parent[i] << " += gv" << i
            << " * x" << B.last[i] << ";\n";
      }
      o << "  }\n";
    }
    for (int i = 0; i < host.n_comp; ++i) {
      const auto& B = host.ir_in.b[host.comp_block[i]];
      const std::string at = "GX[N * " + std::to_string(B.off) + "LL + (n * " + std::to_string(2 * B.l + 1) + "LL + " +
                             std::to_string(host.comp_m[i]) + ") * C + u]";
      o << "  " << at << " = (ovw ? (fp)0 : " << at << ") + gx" << i << ";\n";
    }
    o << "}\n";
    return o.str();
  }
  // compile every part's forward and backward kernel (NVRTC programs in parallel threads), then load them
  bool build_parts(CudaEngineImpl& E) {
    const char* pe = std::getenv("TM_SYMCON_JIT_PART");
    const size_t budget = pe && *pe ? std::max<size_t>(1, size_t(std::atoll(pe))) : size_t(2000);
    const auto parts = dfs_parts(budget);
    const size_t np = parts.size();
    std::vector<std::string> srcs(2 * np);
    for (size_t k = 0; k < np; ++k) {
      srcs[2 * k] = gen_part_dfs(parts[k].first, parts[k].second, true);
      srcs[2 * k + 1] = gen_part_dfs(parts[k].first, parts[k].second, false);
    }
    std::vector<std::vector<char>> cubins(srcs.size());
    std::vector<char> ok(srcs.size(), 0);
    int maj = 0, mnr = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, E.device);
    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, E.device);
    const std::string arch = "--gpu-architecture=sm_" + std::to_string(maj * 10 + mnr);
    auto compile = [&](size_t j) {
      const char* opts[] = {arch.c_str(), "--std=c++17", "-default-device"};
      cuda_detail::NvrtcProgram prog;
      if (nvrtcCreateProgram(&prog.handle, srcs[j].c_str(), "symcon.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) return;
      if (nvrtcCompileProgram(prog, 3, opts) != NVRTC_SUCCESS) {
        size_t ls = 0;
        nvrtcGetProgramLogSize(prog, &ls);
        std::string log(ls, '\0');
        nvrtcGetProgramLog(prog, log.data());
        fprintf(stderr, "turbomace: NVRTC symcon.cu failed (using the generic kernel):\n%s\n", log.c_str());
        return;
      }
      size_t n = 0;
      nvrtcGetCUBINSize(prog, &n);
      cubins[j].resize(n);
      nvrtcGetCUBIN(prog, cubins[j].data());
      ok[j] = 1;
    };
    const size_t nthr = std::min<size_t>(srcs.size(), std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    if (nthr <= 1) {
      for (size_t j = 0; j < srcs.size(); ++j) compile(j);
    } else {
      std::atomic<size_t> next{0};
      std::vector<std::thread> pool;
      for (size_t t = 0; t < nthr; ++t)
        pool.emplace_back([&] {
          for (size_t j; (j = next.fetch_add(1)) < srcs.size();) compile(j);
        });
      for (auto& th : pool) th.join();
    }
    for (char c : ok)
      if (!c) return false;
    cudaFree(nullptr);  // make sure the primary context is current for the driver API
    std::vector<std::unique_ptr<cuda_detail::DriverModule>> mods;
    std::vector<CUfunction> fw, bw;
    for (size_t j = 0; j < srcs.size(); ++j) {
      mods.push_back(std::make_unique<cuda_detail::DriverModule>());
      CUfunction f = nullptr;
      if (mods.back()->load(cubins[j].data()) != CUDA_SUCCESS ||
          cuModuleGetFunction(&f, *mods.back(), j % 2 ? "symcon_bwd_jit" : "symcon_fwd_jit") != CUDA_SUCCESS)
        return false;
      (j % 2 ? bw : fw).push_back(f);
    }
    part_mods = std::move(mods);
    part_fwd = std::move(fw);
    part_bwd = std::move(bw);
    jit_fwd = part_fwd[0];
    jit_bwd = part_bwd[0];
    return true;
  }

  void build_jit(CudaEngineImpl& E) {
    const char* en = std::getenv("TM_JIT");
    if (en && std::string(en) == "0") return;
    // keep the generated code small: very large monomial sets fall back to the generic kernels
    const char* symcon_size_notice =
        "the symmetric contraction of this model is too large for the NVRTC-specialised kernels "
        "(limits: 160 stored monomials, 1500 entries per block, 64 input components, 4000 in total): "
        "using the generic CUDA kernels, which are much slower";
    const char* symcon_fail_notice =
        "the symmetric contraction could not use the NVRTC-specialised kernels (see the NVRTC "
        "message on standard error, if any; check that libnvrtc is available): using the generic "
        "CUDA kernels, which are much slower";
    // depth-first walk: the generated code has one line per monomial and per pair, and its live state is the
    // walk depth, so only the code size is limited (TM_SYMCON_JIT_MAX, default 20000 lines, compiled in parts of
    // TM_SYMCON_JIT_PART = 2000 lines per kernel)
    const char* symcon_dfs_notice =
        "the symmetric contraction of this model is too large for the NVRTC-specialised kernels "
        "(limit: TM_SYMCON_JIT_MAX monomials plus coefficient entries, default 20000, and 64 input components): "
        "using the generic depth-first CUDA kernels, which are slower";
    if (dfs) {
      const char* lim_env = std::getenv("TM_SYMCON_JIT_MAX");
      const size_t lim = lim_env && *lim_env ? size_t(std::atoll(lim_env)) : size_t(20000);
      if (host.n_comp > 64 || host.n_out > 64 || host.walk.size() + host.wpairs.size() > lim) {
        E.notify(walk_ok ? symcon_dfs_notice : symcon_size_notice);
        return;
      }
    } else {
      size_t total = 0;
      for (const auto& B : host.blocks) {
        int n_store = 0;
        for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
        if (n_store > 160 || B.pM.size() > 1500) {
          E.notify(symcon_size_notice);
          return;
        }
        total += B.pM.size() + size_t(n_store);
      }
      if (host.n_comp > 64 || total > 4000) {
        E.notify(symcon_size_notice);
        return;
      }
    }
    if (dfs) {
      if (!build_parts(E)) E.notify(symcon_fail_notice);
    } else {
      if (!nvrtc_load(gen_src(), "symcon.cu", E.device, jit_mod)) {
        E.notify(symcon_fail_notice);
        return;
      }
      if (cuModuleGetFunction(&jit_fwd, jit_mod, "symcon_fwd_jit") != CUDA_SUCCESS ||
          cuModuleGetFunction(&jit_bwd, jit_mod, "symcon_bwd_jit") != CUDA_SUCCESS) {
        jit_fwd = jit_bwd = nullptr;
        jit_mod.reset();
        E.notify(symcon_fail_notice);
      }
      part_fwd = {jit_fwd};
      part_bwd = {jit_bwd};
    }
    if (env_flag("TM_DEBUG") && jit_fwd) {
      int rf = 0, lf = 0, rb = 0, lb = 0;
      cuFuncGetAttribute(&rf, CU_FUNC_ATTRIBUTE_NUM_REGS, jit_fwd);
      cuFuncGetAttribute(&lf, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, jit_fwd);
      cuFuncGetAttribute(&rb, CU_FUNC_ATTRIBUTE_NUM_REGS, jit_bwd);
      cuFuncGetAttribute(&lb, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, jit_bwd);
      fprintf(stderr, "symcon: NVRTC kernels ready (%s; %zu walk nodes, %zu pairs, %zu part(s); registers/local "
              "bytes of the first fwd %d/%d, bwd %d/%d)\n", dfs ? "depth-first" : "stored monomials", host.walk.size(),
              host.wpairs.size(), part_fwd.size(), rf, lf, rb, lb);
    }
  }
  void forward(CudaEngineImpl& E) override {
    if (E.gv.N == 0) return;
    if (jit_fwd) {
      long long Nn = E.gv.N;
      int Ci = d.C;
      const void* a_sp = E.gv.species.p; const void* a_el = el_slot.p;
      const void* a_in = E.val(in[0]).data.p; void* a_O = E.val(out).data.p;
      std::vector<const void*> cfs;
      for (auto& K : blks) cfs.push_back(K.coef.p);
      std::vector<void*> args = {&Nn, &Ci, &a_sp, &a_el, &a_in, &a_O};
      for (auto& c_ : cfs) args.push_back(&c_);
      const long long thr = Nn * Ci;
      for (CUfunction f : part_fwd)
        if (cuLaunchKernel(f, unsigned((thr + 127) / 128), 1, 1, 128, 1, 1, 0, E.stream, args.data(), nullptr) != CUDA_SUCCESS)
          throw cuda_detail::RuntimeError("NVRTC symcon forward launch failed");
      return;
    }
    if (use_walk()) {
      const int64_t thr = E.gv.N * d.C;
      k_symcon_fwd_walk<<<nblocks(thr, 128), 128, 0, E.stream>>>(E.gv.N, d, wd, E.gv.species.p,
                                                                 E.val(in[0]).data.p, E.val(out).data.p);
      return;
    }
    for (auto& K : blks)
      k_symcon_fwd<<<unsigned(E.gv.N), threads, 0, E.stream>>>(E.gv.N, d, K.dev, E.gv.species.p,
                                                              E.val(in[0]).data.p, E.val(out).data.p);
  }
  bool use_walk() const { return dfs && walk_ok && !jit_fwd; }
  void backward(CudaEngineImpl& E) override {
    if (E.gv.N == 0 || !E.val(in[0]).needs_grad) return;
    if (jit_bwd) {
      long long Nn = E.gv.N;
      int Ci = d.C;
      const void* a_sp = E.gv.species.p; const void* a_el = el_slot.p;
      const void* a_in = E.val(in[0]).data.p; const void* a_GO = E.val(out).grad.p; void* a_GX = E.val(in[0]).grad.p;
      std::vector<const void*> cfs;
      for (auto& K : blks) cfs.push_back(K.coef.p);
      std::vector<void*> args = {&Nn, &Ci, &a_sp, &a_el, &a_in, &a_GO, &a_GX};
      for (auto& c_ : cfs) args.push_back(&c_);
      int ovw_i = ovw(0) ? 1 : 0;  // every (node, channel) thread writes every input component
      args.push_back(&ovw_i);
      const long long thr = Nn * Ci;
      for (CUfunction f : part_bwd)
        if (cuLaunchKernel(f, unsigned((thr + 127) / 128), 1, 1, 128, 1, 1, 0, E.stream, args.data(), nullptr) != CUDA_SUCCESS)
          throw cuda_detail::RuntimeError("NVRTC symcon backward launch failed");
      return;
    }
    if (use_walk()) {
      SymWalkDev w = wd;
      w.ovw = ovw(0) ? 1 : 0;
      const int64_t thr = E.gv.N * d.C;
      k_symcon_bwd_walk<<<nblocks(thr, 128), 128, 0, E.stream>>>(E.gv.N, d, w, E.gv.species.p, E.val(in[0]).data.p,
                                                                 E.val(out).grad.p, E.val(in[0]).grad.p);
      return;
    }
    for (auto& K : blks)
      k_symcon_bwd<<<unsigned(E.gv.N), threads, 0, E.stream>>>(
          E.gv.N, d, K.dev, E.gv.species.p, E.val(in[0]).data.p, E.val(out).grad.p,
          E.val(in[0]).grad.p);
  }
  // the NVRTC and the walk kernels write every component of every row once; the per-block generic kernels accumulate
  bool may_overwrite(int q) const override { return q == 0 && (jit_bwd != nullptr || use_walk()); }
};

struct CEdgeMlp : COp {
  RadialOp host;  // basis parameters
  BasisDev B{};
  DBuf<fp> bw, radii;
  std::vector<DBuf<fp>> W;
  std::vector<int64_t> width;
  std::vector<int> act;
  std::vector<fp> cst;
  int64_t nb, K;
  fp r_max;
  DBuf<fp> F, dF, cut, dcut, G, Gp, gF;
  std::vector<DBuf<fp>> Z, Hs;
  size_t workspace_bytes() const override {
    size_t n = F.n + dF.n + cut.n + dcut.n + G.n + Gp.n + gF.n + Hb.n;
    for (const auto& b : Z) n += b.n;
    for (const auto& b : Hs) n += b.n;
    return n * sizeof(fp);
  }
  explicit CEdgeMlp(const Params& p) : host(p) {
    nb = host.n_basis;
    K = p.i("n_out");
    r_max = p.f("r_max");
    const auto& a = p.ints("mlp_acts");
    const auto& c = p.reals("mlp_csts");
    for (size_t j = 0; j < a.size(); ++j) {
      const std::string key = j == 0 ? "w_r" : "w" + std::to_string(j);
      DBuf<fp> w;
      w.upload(p.reals(key));
      W.push_back(std::move(w));
      width.push_back(p.shape.at(key)[1]);
      act.push_back(int(a[j]));
      cst.push_back(c[j]);
    }
    Z.resize(W.size());
    Hs.resize(W.size());
    if (!host.bw.empty()) bw.upload(host.bw);
    if (!host.radii.empty()) radii.upload(host.radii);
    B.basis = host.basis; B.n_basis = int(nb); B.cut_p = host.cut_p; B.transform = host.transform;
    B.apply_cutoff = host.apply_cutoff; B.prefactor = host.prefactor; B.gcoeff = host.gcoeff;
    B.cut_rmax = host.cut_rmax; B.tq = host.tq; B.tp = host.tp; B.ta = host.ta;
    B.talpha = host.talpha; B.bw = bw.p; B.radii = radii.p;
  }
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::Edge;
    E.val(out).cols = K;
  }
  // lean path (#23 att): last layer linear and at least one hidden layer; TM_ATT_MLP=0 keeps the old path (A/B)
  DBuf<fp> Hb;  // the current hidden activation (masked for the last hidden layer)
  bool lean() const {
    static const bool on = [] { const char* v = std::getenv("TM_ATT_MLP"); return !(v && std::string(v) == "0"); }();
    return on && W.size() >= 2 && act.back() < 0;
  }
  void forward_lean(CudaEngineImpl& E) {
    const int64_t Ne = E.gv.E;
    const size_t L = W.size();
    F.ensure(Ne * nb); dF.ensure(Ne * nb); cut.ensure(Ne); dcut.ensure(Ne);
    k_mlp_feats<<<nblocks(Ne, 128), 128, 0, E.stream>>>(Ne, B, E.gv.sender.p, E.gv.receiver.p,
                                                        E.gv.species.p, E.gv.r.p, F.p, dF.p, cut.p, dcut.p);
    int64_t maxh = 0;
    for (size_t j = 0; j + 1 < L; ++j) maxh = std::max(maxh, width[j]);
    Hb.ensure(Ne * maxh);
    for (size_t j = 0; j + 1 < L; ++j) {
      const int64_t w = width[j];
      Z[j].ensure(Ne * w);
      if (j == 0) E.gemm(false, false, Ne, w, nb, 1.0, F.p, nb, W[0].p, w, 0.0, Z[0].p, w);
      else E.gemm(false, false, Ne, w, width[j - 1], 1.0, Hb.p, width[j - 1], W[j].p, w, 0.0, Z[j].p, w);
      k_mlp_act_fused<<<nblocks(Ne * w, 256), 256, 0, E.stream>>>(
          Ne, w, E.gv.sender.p, E.gv.receiver.p, j == 0 ? E.val(in[1]).data.p : nullptr,
          j == 0 ? E.val(in[2]).data.p : nullptr, act[j], cst[j], j + 2 == L ? 1 : 0, r_max, B.apply_cutoff,
          E.gv.r.p, cut.p, Z[j].p, Hb.p);
    }
    E.gemm(false, false, Ne, K, width[L - 2], 1.0, Hb.p, width[L - 2], W[L - 1].p, K, 0.0, E.val(out).data.p, K);
  }
  void backward_lean(CudaEngineImpl& E) {
    const int64_t Ne = E.gv.E, N = E.gv.N;
    const size_t L = W.size();
    fp* gr = E.val(E.r_id).grad.p;
    int64_t maxh = 0;
    for (size_t j = 0; j + 1 < L; ++j) maxh = std::max(maxh, width[j]);
    // dE/dz lives in Hb (the forward activations are not read again) and Gp: no third [E, max hidden] buffer
    Hb.ensure(Ne * maxh);
    Gp.ensure(Ne * maxh);
    fp* g = Hb.p;
    fp* gp = Gp.p;
    const int64_t wl = width[L - 2];
    // P = GR W_out^T into Gp, then G = mask * P * act'
    E.gemm(false, true, Ne, wl, K, 1.0, E.val(out).grad.p, K, W[L - 1].p, K, 0.0, Gp.p, wl);
    k_mlp_gact_last<<<nblocks(Ne * 32, 256), 256, 0, E.stream>>>(Ne, int(wl), act[L - 2], cst[L - 2], r_max,
                                                                B.apply_cutoff, E.gv.r.p, cut.p, dcut.p, Gp.p,
                                                                Z[L - 2].p, g, gr);
    for (size_t j = L - 2; j > 0; --j) {
      E.gemm(false, true, Ne, width[j - 1], width[j], 1.0, g, width[j], W[j].p, width[j], 0.0, gp, width[j - 1]);
      std::swap(g, gp);
      if (act[j - 1] >= 0)
        k_mlp_dact<<<nblocks(Ne * width[j - 1], 256), 256, 0, E.stream>>>(Ne * width[j - 1], act[j - 1],
                                                                          cst[j - 1], Z[j - 1].p, g);
    }
    gF.ensure(Ne * nb);
    E.gemm(false, true, Ne, nb, width[0], 1.0, g, width[0], W[0].p, width[0], 0.0, gF.p, nb);
    k_mlp_gr<<<nblocks(Ne, 128), 128, 0, E.stream>>>(Ne, int(nb), gF.p, dF.p, gr);
    DValue& Av = E.val(in[1]);
    DValue& Bv = E.val(in[2]);
    if (N && (Av.needs_grad || Bv.needs_grad))
      k_mlp_gnodes<<<nblocks(N * width[0], 256), 256, 0, E.stream>>>(
          N, width[0], E.gv.send_ptr.p, E.gv.send_edges32.p, E.gv.row_ptr.p, g,
          Av.needs_grad ? Av.grad.p : nullptr, Bv.needs_grad ? Bv.grad.p : nullptr);
  }
  void forward(CudaEngineImpl& E) override {
    const int64_t Ne = E.gv.E;
    if (Ne == 0) return;
    if (lean()) return forward_lean(E);
    F.ensure(Ne * nb); dF.ensure(Ne * nb); cut.ensure(Ne); dcut.ensure(Ne);
    k_mlp_feats<<<nblocks(Ne, 128), 128, 0, E.stream>>>(Ne, B, E.gv.sender.p, E.gv.receiver.p,
                                                        E.gv.species.p, E.gv.r.p, F.p, dF.p, cut.p, dcut.p);
    const size_t L = W.size();
    Z[0].ensure(Ne * width[0]);
    E.gemm(false, false, Ne, width[0], nb, 1.0, F.p, nb, W[0].p, width[0], 0.0, Z[0].p, width[0]);
    k_mlp_addnodes<<<nblocks(Ne * width[0], 256), 256, 0, E.stream>>>(
        Ne, width[0], E.gv.sender.p, E.gv.receiver.p, E.val(in[1]).data.p, E.val(in[2]).data.p, Z[0].p);
    for (size_t j = 0; j < L; ++j) {
      const int64_t n = Ne * width[j];
      Hs[j].ensure(n);
      if (act[j] >= 0)
        k_act<<<nblocks(n, 256), 256, 0, E.stream>>>(n, act[j], cst[j], Z[j].p, Hs[j].p);
      else
        CK(cudaMemcpyAsync(Hs[j].p, Z[j].p, n * sizeof(fp), cudaMemcpyDeviceToDevice, E.stream));
      if (j + 1 < L) {
        Z[j + 1].ensure(Ne * width[j + 1]);
        E.gemm(false, false, Ne, width[j + 1], width[j], 1.0, Hs[j].p, width[j], W[j + 1].p,
               width[j + 1], 0.0, Z[j + 1].p, width[j + 1]);
      }
    }
    k_mlp_out<<<nblocks(Ne * K, 256), 256, 0, E.stream>>>(Ne, K, r_max, B.apply_cutoff, E.gv.r.p,
                                                          cut.p, Hs[L - 1].p, E.val(out).data.p);
  }
  void backward(CudaEngineImpl& E) override {
    const int64_t Ne = E.gv.E, N = E.gv.N;
    if (Ne == 0) return;
    if (lean()) return backward_lean(E);
    const size_t L = W.size();
    fp* gr = E.val(E.r_id).grad.p;
    int64_t maxw = 0;
    for (auto w : width) maxw = std::max(maxw, w);
    G.ensure(Ne * maxw);
    Gp.ensure(Ne * maxw);
    k_mlp_gout<<<nblocks(Ne, 128), 128, 0, E.stream>>>(Ne, K, r_max, B.apply_cutoff, E.gv.r.p, cut.p,
                                                       dcut.p, E.val(out).grad.p, Hs[L - 1].p, G.p, gr);
    for (size_t j = L; j-- > 0;) {
      if (act[j] >= 0)
        k_mlp_dact<<<nblocks(Ne * width[j], 256), 256, 0, E.stream>>>(Ne * width[j], act[j], cst[j],
                                                                      Z[j].p, G.p);
      if (j == 0) break;
      E.gemm(false, true, Ne, width[j - 1], width[j], 1.0, G.p, width[j], W[j].p, width[j], 0.0,
             Gp.p, width[j - 1]);
      std::swap(G, Gp);
    }
    gF.ensure(Ne * nb);
    E.gemm(false, true, Ne, nb, width[0], 1.0, G.p, width[0], W[0].p, width[0], 0.0, gF.p, nb);
    k_mlp_gr<<<nblocks(Ne, 128), 128, 0, E.stream>>>(Ne, int(nb), gF.p, dF.p, gr);
    DValue& Av = E.val(in[1]);
    DValue& Bv = E.val(in[2]);
    if (N && (Av.needs_grad || Bv.needs_grad))
      k_mlp_gnodes<<<nblocks(N * width[0], 256), 256, 0, E.stream>>>(
          N, width[0], E.gv.send_ptr.p, E.gv.send_edges32.p, E.gv.row_ptr.p, G.p,
          Av.needs_grad ? Av.grad.p : nullptr, Bv.needs_grad ? Bv.grad.p : nullptr);
  }
};

struct CNodeInput : COp {
  Irreps ir;
  explicit CNodeInput(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) {}
  void declare(CudaEngineImpl& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
  }
  void forward(CudaEngineImpl& E) override {
    auto it = E.inputs.find(out);
    const bool per_sys = it != E.inputs.end() && it->second.per_system;
    // per-atom rows cover the graph's nodes (NH; the view's rows when untiled), per-system rows its systems
    if (it == E.inputs.end() || it->second.n != (per_sys ? E.g.S : E.gv.NH) * ir.dim)
      throw std::runtime_error("node_input: missing or wrong-size input");
    const int64_t n = E.gv.N * ir.dim;
    if (n && per_sys)
      k_node_input_sys<<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, ir.dim, E.g.system.p + E.gv.n0,
                                                              it->second.p, E.val(out).data.p);
    else if (n)
      k_node_input<<<nblocks(n, 256), 256, 0, E.stream>>>(E.gv.N, ir.dim, E.gv.node_perm.p,
                                                          it->second.p, E.val(out).data.p);
  }
};

std::unique_ptr<COp> make_cuda_op(const std::string& kind, const Params& p) {
  if (kind == "embed") return std::make_unique<CEmbed>(p);
  if (kind == "linear") return std::make_unique<CLinear>(p, false);
  if (kind == "elem_linear") return std::make_unique<CLinear>(p, true);
  if (kind == "add") return std::make_unique<CAdd>();
  if (kind == "act") return std::make_unique<CAct>(p);
  if (kind == "gate") return std::make_unique<CGate>(p);
  if (kind == "nl_gate") return std::make_unique<CNlGate>(p);
  if (kind == "radial") return std::make_unique<CRadial>(p);
  if (kind == "edge_sum") return std::make_unique<CEdgeSum>(p);
  if (kind == "node_div") return std::make_unique<CNodeDiv>(p);
  if (kind == "zbl") return std::make_unique<CZbl>(p);
  if (kind == "energy") return std::make_unique<CEnergy>(p);
  if (kind == "conv") return std::make_unique<CConv>(p);
  if (kind == "symcon") return std::make_unique<CSymcon>(p);
  if (kind == "edge_mlp") return std::make_unique<CEdgeMlp>(p);
  if (kind == "node_input") return std::make_unique<CNodeInput>(p);
  throw std::runtime_error("CUDA backend: unknown op '" + kind + "'");
}

}  // namespace


// ============================================================================ profiling
// TM_PROFILE=1: CUDA-event timing of every op (forward / backward) and of the host graph build,
// printed to stderr after each compute() call. Forces a stream sync per call, so it is off by default.
namespace {
inline bool profile_enabled() {
  static const bool on = env_flag("TM_PROFILE");
  return on;
}
struct CudaProf {
  bool on;
  cudaStream_t st;
  struct Rec {
    std::string name;
    cudaEvent_t a, b;
  };
  std::vector<Rec> recs;
  std::vector<size_t> open;  // nested sections (an op may mark parts of itself, e.g. the conv passes)
  fp host_graph_ms = 0;
  explicit CudaProf(cudaStream_t s) : on(profile_enabled()), st(s) {}
  void begin(const std::string& name) {
    if (!on) return;
    Rec r{name, nullptr, nullptr};
    cudaEventCreate(&r.a);
    cudaEventCreate(&r.b);
    cudaEventRecord(r.a, st);
    open.push_back(recs.size());
    recs.push_back(r);
  }
  void end() {
    if (!on || open.empty()) return;
    cudaEventRecord(recs[open.back()].b, st);
    open.pop_back();
  }
  ~CudaProf() {
    if (!on) return;
    cudaStreamSynchronize(st);
    fp tot = 0;
    // entries with the same name (e.g. one per receiver tile) are summed, in order of first appearance
    std::vector<std::string> order;
    std::map<std::string, std::pair<double, int>> sum;
    for (auto& r : recs) {
      float ms = 0;
      cudaEventElapsedTime(&ms, r.a, r.b);
      if (!sum.count(r.name)) order.push_back(r.name);
      sum[r.name].first += ms;
      sum[r.name].second += 1;
      tot += ms;
      cudaEventDestroy(r.a);
      cudaEventDestroy(r.b);
    }
    for (const auto& name : order) {
      const auto& [ms, n] = sum[name];
      if (n > 1) fprintf(stderr, "cuda %-24s %9.3f ms  (%d x)\n", name.c_str(), ms, n);
      else fprintf(stderr, "cuda %-24s %9.3f ms\n", name.c_str(), ms);
    }
    fprintf(stderr, "cuda %-18s %8.3f ms  (device sum; host graph build %.3f ms)\n", "TOTAL", tot,
            host_graph_ms);
  }
};
}  // namespace

}  // namespace TM_NS
using namespace TM_NS;

// ============================================================================ public API
TM_ENGINE::TM_ENGINE(int n_values, int n_elements, int sh_lmax, double r_max, int device)
    : impl(std::make_unique<CudaEngineImpl>()) {
  auto& E = *impl;
  E.device = device;
  CK(cudaSetDevice(device));
  CB(cublasCreate(&E.blas));
  int optin = 0;
  CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  E.max_shared = size_t(std::max(optin, 48 * 1024));
  CK(cudaDeviceGetAttribute(&E.n_sm, cudaDevAttrMultiProcessorCount, device));
  if (sh_lmax > sph::kMaxL) throw std::runtime_error("sh_lmax above generated maximum");
  E.sh_lmax = sh_lmax;
  E.n_elements = n_elements;
  E.r_max = r_max;
  E.values.resize(size_t(n_values));
  E.values[0].kind = Kind::Edge;
  E.values[0].cols = int64_t(sh_lmax + 1) * (sh_lmax + 1);
  E.values[0].needs_grad = true;
  E.values[1].kind = Kind::Edge;
  E.values[1].cols = 1;
  E.values[1].needs_grad = true;
}

TM_ENGINE::~TM_ENGINE() {
  int previous = -1;
  cudaGetDevice(&previous);
  impl.reset();
  if (previous >= 0) cudaSetDevice(previous);
}

void TM_ENGINE::add_op(const std::string& kind, std::vector<int> in, int out, const Params& p) {
  CK(cudaSetDevice(impl->device));
  auto op = make_cuda_op(kind, p);
  op->tag = kind;
  op->in = std::move(in);
  op->out = out;
  op->declare(*impl);
  bool ng = false;
  for (int i : op->in) ng = ng || impl->val(i).needs_grad;
  impl->val(out).needs_grad = impl->val(out).needs_grad || ng;
  impl->ops.push_back(std::move(op));
  impl->prepared = false;
  impl->drop_graph();
}
void TM_ENGINE::set_options(const Options& o) {
  impl->require_usable();
  o.validate();
  if (o.spline_rmin >= double(impl->r_max))
    throw std::invalid_argument("spline_rmin must be below the model cutoff");
  impl->opt = o;
  impl->prepared = false;
  CK(cudaSetDevice(impl->device));
  impl->drop_graph();
}
void TM_ENGINE::set_present_elements(const std::vector<int32_t>& els) {
  impl->require_usable();
  std::vector<int32_t> sorted = els;
  std::sort(sorted.begin(), sorted.end());
  if (impl->prepared && sorted == impl->present) return;  // same set: keep the spline tables and graph
  impl->present = std::move(sorted);
  impl->prepared = false;
  CK(cudaSetDevice(impl->device));
  impl->drop_graph();
}
double TM_ENGINE::spline_error() const { return impl->spline_err; }
std::vector<std::string> TM_ENGINE::notices() const { return impl->notices; }
void TM_ENGINE::set_checkpointing(bool on) {
  impl->require_usable();
  if (impl->checkpoint == on) return;
  impl->checkpoint = on;
  impl->plan_key[0] = -1;
  impl->drop_graph();
}
bool TM_ENGINE::checkpointing() const { return impl->checkpoint; }
void TM_ENGINE::set_tile_rows(int64_t rows) {
  impl->require_usable();
  if (rows < 0) throw std::invalid_argument("tile_rows must be non-negative (0 turns tiling off)");
  if (impl->tile_rows == rows) return;
  impl->tile_rows = rows;
  impl->tile_key[0] = -1;
  impl->plan_key[0] = -1;
  impl->drop_graph();
}
int64_t TM_ENGINE::tile_rows() const { return impl->tile_rows; }
void TM_ENGINE::set_image_cells(uintptr_t cells) { impl->image_cells = reinterpret_cast<const double*>(cells); }
void TM_ENGINE::prepare_graph(int64_t N, int64_t E, int64_t S, uintptr_t species, uintptr_t system, uintptr_t sender,
                              uintptr_t receiver, uintptr_t image_shifts, int64_t nl_version, uintptr_t stream) {
  struct Flag {
    bool& f;
    ~Flag() { f = false; }
  } guard{impl->graph_only};
  impl->graph_only = true;
  compute(N, E, S, 0, species, system, sender, receiver, image_shifts, nl_version, false, false, 0, 0, 0, 0, stream);
}
bool TM_ENGINE::graph_owned() const { return impl->g.internal_shifts; }
void TM_ENGINE::release_workspace() {
  CK(cudaSetDevice(impl->device));
  if (impl->stream) CK(cudaStreamSynchronize(impl->stream));  // no kernel may still use the buffers
  impl->release_workspace();
}
void TM_ENGINE::set_auto_tile(bool on) {
  impl->auto_tile = on;
  impl->plan_key[0] = -1;
  impl->choose_key[0] = -1;
}
bool TM_ENGINE::auto_tile() const { return impl->auto_tile; }
void TM_ENGINE::set_keep_tiles(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("keep_tiles must be -1 (auto), 0 or 1");
  impl->keep_mode = mode;
  impl->plan_key[0] = -1;
  impl->keep_key[0] = -1;
  impl->drop_graph();
}
int TM_ENGINE::keep_tiles() const { return impl->keep_mode; }
void TM_ENGINE::set_tf32(bool on) {  // dense layers on TF32 tensor cores (float32 engine; no effect in float64)
  auto& E = *impl;
  E.require_usable();
  CK(cudaSetDevice(E.device));
  CB(cublasSetMathMode(E.blas, on ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));
  E.tf32 = on;
  E.drop_graph();  // a captured graph holds the old GEMM kernels
}
bool TM_ENGINE::tf32() const { return impl->tf32; }
void TM_ENGINE::set_tile_geometry(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("tile_geometry must be -1 (auto), 0 or 1");
  impl->geo_mode = mode;
  impl->plan_key[0] = -1;
  impl->geo_key[0] = -1;
  impl->drop_graph();
}
int TM_ENGINE::tile_geometry() const { return impl->geo_mode; }
bool TM_ENGINE::geometry_tiled() const { return impl->geo_tiled; }
void TM_ENGINE::set_lazy_tile_lists(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("lazy_tile_lists must be -1 (auto), 0 or 1");
  impl->lazy_mode = mode;
  impl->plan_key[0] = -1;
  impl->tile_key[0] = -1;
  impl->drop_graph();
}
int TM_ENGINE::lazy_tile_lists() const { return impl->lazy_mode; }
bool TM_ENGINE::tile_lists_lazy() const { return impl->lazy_lists; }
void TM_ENGINE::set_keep_narrow(int64_t cols) {
  if (cols < 0) throw std::invalid_argument("keep_narrow must be non-negative (0: replay everything)");
  impl->narrow_keep = cols;
  impl->plan_key[0] = -1;
  impl->keep_key[0] = -1;
  impl->choose_key[0] = -1;
  impl->drop_graph();
}
int64_t TM_ENGINE::keep_narrow() const { return impl->narrow_keep; }
void TM_ENGINE::set_sender_chunk_rows(int64_t rows) {
  if (rows < 0) throw std::invalid_argument("sender_chunk_rows must be non-negative (0: one sender pass)");
  impl->sender_chunk = rows;
  impl->chunk_key[0] = -1;
  impl->drop_graph();
}
int64_t TM_ENGINE::sender_chunk_rows() const { return impl->sender_chunk; }
void TM_ENGINE::set_node_virial(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("node_virial must be -1 (auto), 0 or 1");
  impl->node_virial = mode;
  impl->drop_graph();
}
int TM_ENGINE::node_virial() const { return impl->node_virial; }
void TM_ENGINE::set_regen_edges(int mode) {
  if (mode < -1 || mode > 1) throw std::invalid_argument("regen_edges must be -1 (auto), 0 or 1");
  impl->regen_mode = mode;
  if (!mode) {  // the cell list is only kept for regeneration
    impl->cl_pos = DBuf<double>();
    impl->cl_xw = DBuf<double>();
    impl->cl_sys = DBuf<int64_t>();
    impl->cl_bin = DBuf<int64_t>();
    impl->cl_order = DBuf<int64_t>();
    impl->cl_bstart = DBuf<int64_t>();
    impl->cl_wrap = DBuf<int32_t>();
    impl->cl_inv = DBuf<int32_t>();
    impl->cl_tab = DBuf<char>();
    impl->cells_version = -1;
  }
  impl->plan_key[0] = -1;
  impl->tile_key[0] = -1;
  impl->drop_graph();
}
int TM_ENGINE::regen_edges() const { return impl->regen_mode; }
void TM_ENGINE::set_owned_rows(int64_t n_owned, int64_t n_total) {
  if (n_owned >= 0 && n_owned > n_total) throw std::invalid_argument("set_owned_rows: more owned rows than rows");
  impl->owned_rows = n_owned < 0 ? -1 : n_owned;
  impl->owned_total = n_owned < 0 ? -1 : n_total;
  impl->cover_full = false;
}
static __global__ void k_inv_perm(int64_t N, const int64_t* __restrict__ perm, int32_t* inv);
static __global__ void k_map_local(int64_t n, const int32_t* __restrict__ inv, int32_t* idx);
static __global__ void k_mark_ghost(int64_t n, const int32_t* __restrict__ idx, uint8_t* flag);
void TM_ENGINE::set_halo(const std::vector<int64_t>& send_off, uintptr_t send_idx, const std::vector<int64_t>& recv_off,
                         uintptr_t recv_idx, uintptr_t sendbuf, uintptr_t recvbuf, int64_t capacity,
                         std::function<void(int, int64_t)> callback) {
  auto& E = *impl;
  E.require_usable();
  CK(cudaSetDevice(E.device));
  if (send_off.empty() || recv_off.size() != send_off.size())
    throw std::invalid_argument("set_halo: send_off and recv_off need one prefix offset per peer plus one");
  const int64_t N = E.g.N, ns = send_off.back(), nr = recv_off.back();
  if (!N) throw std::invalid_argument("set_halo needs the prepared graph of this rank (prepare_graph)");
  auto local = [&](DBuf<int32_t>& dst, uintptr_t src, int64_t n) {  // input order -> internal order
    dst.ensure_exact(size_t(std::max<int64_t>(n, 1)));
    if (!n) return;
    CK(cudaMemcpyAsync(dst.p, reinterpret_cast<const void*>(src), size_t(n) * 4, cudaMemcpyDeviceToDevice, E.stream));
    E.cl_inv.ensure_exact(size_t(N));
    k_inv_perm<<<nblocks(N, 256), 256, 0, E.stream>>>(N, E.g.node_perm.p, E.cl_inv.p);
    k_map_local<<<nblocks(n, 256), 256, 0, E.stream>>>(n, E.cl_inv.p, dst.p);
  };
  local(E.halo.send_idx, send_idx, ns);
  local(E.halo.recv_idx, recv_idx, nr);
  E.halo.ghost.ensure_exact(size_t(N));
  CK(cudaMemsetAsync(E.halo.ghost.p, 0, size_t(N), E.stream));
  if (nr) k_mark_ghost<<<nblocks(nr, 256), 256, 0, E.stream>>>(nr, E.halo.recv_idx.p, E.halo.ghost.p);
  CK(cudaStreamSynchronize(E.stream));
  E.halo.send_off = send_off;
  E.halo.recv_off = recv_off;
  E.halo.sendbuf = reinterpret_cast<fp*>(sendbuf);
  E.halo.recvbuf = reinterpret_cast<fp*>(recvbuf);
  E.halo.cap = capacity;
  E.halo.cb = std::move(callback);
  E.halo.on = true;
  E.drop_graph();  // a captured CUDA graph cannot call back into the host
}
int64_t TM_ENGINE::halo_width() const {  // floats per row of the widest exchanged layer input
  auto& E = *impl;
  int64_t w = 0;
  for (int i = 0; i < int(E.ops.size()); ++i)
    for (int v : E.halo_values(i, true)) w = std::max(w, E.values[size_t(v)].width());
  return w;
}
void TM_ENGINE::clear_halo() {
  impl->halo = CudaEngineImpl::Halo{};
  impl->drop_graph();
}
void TM_ENGINE::set_cell_list(int64_t N, int64_t S, uintptr_t positions, uintptr_t system, uintptr_t tab, uintptr_t bin_id,
                              uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t bin_start, int64_t n_bin_start,
                              double cutoff, bool self_interaction, uintptr_t stream) {
  auto& E = *impl;
  E.require_usable();
  CK(cudaSetDevice(E.device));
  if (N != E.g.N || !E.g.internal_shifts)
    throw std::invalid_argument("set_cell_list needs the graph prepared from this cell list's search (prepare_graph)");
  cudaStream_t st = stream ? reinterpret_cast<cudaStream_t>(stream) : E.stream;
  auto copy = [&](auto& dst, uintptr_t src, size_t n) {
    dst.ensure_exact(std::max<size_t>(n, 1));
    if (n) CK(cudaMemcpyAsync(dst.p, reinterpret_cast<const void*>(src), n * sizeof(*dst.p), cudaMemcpyDeviceToDevice, st));
  };
  copy(E.cl_pos, positions, size_t(3 * N));  // kept for the record; the search used the wrapped positions
  copy(E.cl_sys, system, size_t(N));
  copy(E.cl_tab, tab, size_t(S) * sizeof(NlSys));
  copy(E.cl_bin, bin_id, size_t(N));
  copy(E.cl_wrap, wrap, size_t(3 * N));
  copy(E.cl_xw, xw, size_t(3 * N));
  copy(E.cl_order, order, size_t(N));
  copy(E.cl_bstart, bin_start, size_t(n_bin_start));
  E.cl_inv.ensure_exact(size_t(std::max<int64_t>(N, 1)));
  if (N) k_inv_perm<<<nblocks(N, 256), 256, 0, st>>>(N, E.g.node_perm.p, E.cl_inv.p);
  CK(cudaStreamSynchronize(st));
  E.cl_cut = cutoff;
  E.cl_self = self_interaction;
  E.cells_version = E.version;
}
void TM_ENGINE::set_recompute_inputs(bool on) {
  impl->recompute_inputs = on;
  impl->plan_key[0] = -1;
  impl->keep_key[0] = -1;
  impl->choose_key[0] = -1;
  impl->drop_graph();
}
bool TM_ENGINE::recompute_inputs() const { return impl->recompute_inputs; }
void TM_ENGINE::set_regrow_tiles(bool on) {
  impl->regrow_tiles = on;
  impl->choose_key[0] = -1;
}
bool TM_ENGINE::regrow_tiles() const { return impl->regrow_tiles; }
// Ops a tiled layer can run row by row (besides its leading conv)
static const std::set<std::string>& row_local_ops() {
  static const std::set<std::string> s = {"linear", "elem_linear", "add", "act", "gate", "nl_gate", "node_div",
                                          "symcon", "edge_sum", "zbl", "energy"};
  return s;
}

// The schedule is a list of events: geometry, forward of every op, the start of the backward pass (the
// energy gradient is seeded), then for each op in reverse an optional replay block (checkpointing, #24)
// followed by its backward. Times are positions in that list. Intervals are inclusive, so an op's inputs
// and outputs never share memory and a buffer read and a buffer written in the same step differ.
//
// Checkpointing: ops are split into segments at each conv (one per interaction layer). For every segment
// except the first (before any conv) and the last, the values the segment's own backward reads, and the
// ops of the segment that produce them, are recomputed just before the segment's backward instead of
// being kept from the forward pass. A replayed value has a forward buffer and a replay buffer; reads
// after the replay use the latter. Which segments are chosen only affects memory: replayed ops are pure
// functions of values that are kept alive for them, so results are unchanged.
int64_t CudaEngineImpl::plan(int64_t N, bool grads, int64_t tr, bool dry) {
  tr = tr > 0 && tr < N ? tr : 0;
  if (!dry && plan_key[0] == N && plan_key[1] == int64_t(checkpoint) && plan_key[2] == int64_t(grads) &&
      plan_key[3] == tr && plan_key[4] == int64_t(tile_keep) && plan_key[5] == version)
    return arena_used;
  static const bool enabled = [] {  // TM_PLAN=0: every value in its own buffer (A/B and debugging)
    const char* e = std::getenv("TM_PLAN");
    return !(e && std::string(e) == "0");
  }();
  reorder_ops(tr > 0 && enabled);
  const int n_ops = int(ops.size()), n_val = int(values.size());
  auto planned = [&](int k) {
    const DValue& v = values[size_t(k)];
    return enabled && v.kind != Kind::Edge && !v.provider && v.width() > 0;
  };
  std::vector<int> producer(static_cast<size_t>(n_val), -1);
  for (int i = 0; i < n_ops; ++i)
    if (ops[size_t(i)]->out >= 0) producer[size_t(ops[size_t(i)]->out)] = i;
  std::vector<char> runs(static_cast<size_t>(n_ops), 0);
  std::vector<std::vector<int>> reads(static_cast<size_t>(n_ops));
  for (int i = 0; i < n_ops; ++i) {
    for (int k : ops[size_t(i)]->in) runs[size_t(i)] = runs[size_t(i)] || values[size_t(k)].needs_grad;
    runs[size_t(i)] = runs[size_t(i)] && grads;
    if (runs[size_t(i)]) ops[size_t(i)]->bwd_reads(reads[size_t(i)]);
  }

  // segments: a new one starts at every conv (one per interaction layer)
  std::vector<int> seg(static_cast<size_t>(n_ops), 0);
  for (int i = 0, s = 0; i < n_ops; ++i) {
    if (ops[size_t(i)]->tag == "conv") ++s;
    seg[size_t(i)] = s;
  }
  const int last_seg = n_ops ? seg[size_t(n_ops - 1)] : 0;

  // tiled segments (#25): a conv followed only by row-local ops, the conv input not read row by row
  tsegs.clear();
  tseg_first.assign(size_t(n_ops), -1);
  tseg_last.assign(size_t(n_ops), -1);
  std::vector<int> tseg_of(static_cast<size_t>(n_ops), -1);
  std::vector<char> conv_input(static_cast<size_t>(n_val), 0);
  for (int i = 0; i < n_ops; ++i)
    if (ops[size_t(i)]->tag == "conv") conv_input[size_t(ops[size_t(i)]->in[0])] = 1;
  if (tr && enabled)
    for (int k = 1; k <= last_seg; ++k) {
      int a = -1, b = -1;
      for (int i = 0; i < n_ops; ++i)
        if (seg[size_t(i)] == k) {
          if (a < 0) a = i;
          b = i;
        }
      bool ok = a >= 0 && ops[size_t(a)]->tag == "conv";
      for (int i = a + 1; ok && i <= b; ++i) {
        ok = row_local_ops().count(ops[size_t(i)]->tag) > 0;
        for (int v : ops[size_t(i)]->in) ok = ok && !conv_input[size_t(v)];
      }
      if (!ok) continue;
      TSeg ts;
      ts.first = a;
      ts.last = b;
      ts.d_off.assign(size_t(n_val), -1);
      ts.g_off.assign(size_t(n_val), -1);
      std::set<int> touched;
      for (int i = a; i <= b; ++i) {
        if (ops[size_t(i)]->out >= 0) touched.insert(ops[size_t(i)]->out);
        if (i > a)
          for (int v : ops[size_t(i)]->in) touched.insert(v);
      }
      for (int v : touched) {
        if (!planned(v) || producer[size_t(v)] < 0) continue;
        const int p = producer[size_t(v)];
        bool local = p >= a && p <= b && !conv_input[size_t(v)];
        for (int i = 0; i < n_ops && local; ++i)
          for (int u : ops[size_t(i)]->in) local = local && (u != v || (i >= a && i <= b));
        (local ? ts.local : ts.proxied).push_back(v);
      }
      tseg_first[size_t(a)] = tseg_last[size_t(b)] = int(tsegs.size());
      for (int i = a; i <= b; ++i) tseg_of[size_t(i)] = int(tsegs.size());
      tsegs.push_back(std::move(ts));
    }
  auto is_local = [&](int i, int v) {  // value v is tile-local in the tiled segment of op i
    const int t = tseg_of[size_t(i)];
    if (t < 0) return false;
    const auto& L = tsegs[size_t(t)].local;
    return std::find(L.begin(), L.end(), v) != L.end();
  };
  std::vector<char> local_any(static_cast<size_t>(n_val), 0);
  for (const TSeg& ts : tsegs)
    for (int v : ts.local) local_any[size_t(v)] = 1;
  for (TSeg& ts : tsegs) {  // per tile: replayed (or kept) values, rows copied in and out
    std::vector<char> rep(static_cast<size_t>(n_ops), 0);
    std::vector<int> stack;
    ts.keep.clear();
    for (int i = ts.first; i <= ts.last; ++i)
      if (runs[size_t(i)])
        for (int v : reads[size_t(i)])
          if (is_local(i, v)) {
            // replaying: narrow values (a readout's hidden layer, edge sums) are kept anyway, so their producer
            // chains are not replayed and do not hold graph-sized inputs (a skip connection) alive (#35)
            const bool keep_all = (tile_keep >> (&ts - tsegs.data())) & 1u;
            if (!keep_all && values[size_t(v)].width() > narrow_keep) stack.push_back(producer[size_t(v)]);
            else if (std::find(ts.keep.begin(), ts.keep.end(), v) == ts.keep.end()) ts.keep.push_back(v);
          }
    while (!stack.empty()) {
      const int j = stack.back();
      stack.pop_back();
      if (rep[size_t(j)]) continue;
      rep[size_t(j)] = 1;
      for (int v : ops[size_t(j)]->in)
        if (is_local(j, v)) stack.push_back(producer[size_t(v)]);
    }
    std::set<int> bg, gp;
    for (int i = ts.first; i <= ts.last; ++i) {
      const COp& op = *ops[size_t(i)];
      if (rep[size_t(i)]) {
        ts.replay.push_back(i);
        for (int v : op.in)
          if (i != ts.first || v != op.in[0]) bg.insert(v);
      }
      if (runs[size_t(i)]) {
        for (int v : reads[size_t(i)])
          if (i != ts.first || v != op.in[0]) bg.insert(v);
        if (op.out >= 0) gp.insert(op.out);
        for (int v : op.in)
          if (values[size_t(v)].needs_grad && (i != ts.first || v != op.in[0])) gp.insert(v);
      }
    }
    for (int v : ts.proxied) {
      const int p = producer[size_t(v)];
      if (p >= ts.first && p <= ts.last) ts.fwd_scatter.push_back(v);
      else ts.fwd_gather.push_back(v);
      if (bg.count(v)) ts.bwd_gather.push_back(v);
      if (gp.count(v)) ts.gprox.push_back(v);
    }
    if (std::find(ts.local.begin(), ts.local.end(), E_id) != ts.local.end()) ts.seed_energy = grads;
    if (env_flag("TM_DEBUG") && !dry) {
      fprintf(stderr, "tile seg %d-%d:", ts.first, ts.last);
      for (int v : ts.local)
        fprintf(stderr, " %s%d(%s,%lld)", std::find(ts.keep.begin(), ts.keep.end(), v) != ts.keep.end() ? "*" : "", v,
                ops[size_t(producer[size_t(v)])]->tag.c_str(), (long long)values[size_t(v)].width());
      fprintf(stderr, " | replay");
      for (int j : ts.replay) fprintf(stderr, " %s", ops[size_t(j)]->tag.c_str());
      fprintf(stderr, "\n");
    }
  }

  // checkpoint replay (#24) for the middle segments that are not tiled
  replay_before.assign(size_t(n_ops), {});
  std::vector<char> replayed(static_cast<size_t>(n_ops), 0);
  if (checkpoint && grads && enabled)
    for (int k = 1; k < last_seg; ++k) {
      int top = -1;
      bool tiled = false;
      std::vector<int> stack;
      for (int i = 0; i < n_ops; ++i)
        if (seg[size_t(i)] == k) {
          top = i;
          tiled = tiled || tseg_of[size_t(i)] >= 0;
          for (int v : reads[size_t(i)])
            if (planned(v) && producer[size_t(v)] >= 0 && seg[size_t(producer[size_t(v)])] == k)
              stack.push_back(producer[size_t(v)]);
        }
      if (tiled) continue;
      while (!stack.empty()) {  // producers inside the segment of everything a replayed op reads
        const int j = stack.back();
        stack.pop_back();
        if (replayed[size_t(j)]) continue;
        replayed[size_t(j)] = 1;
        for (int v : ops[size_t(j)]->in)
          if (producer[size_t(v)] >= 0 && seg[size_t(producer[size_t(v)])] == k) stack.push_back(producer[size_t(v)]);
      }
      for (int j = 0; j < n_ops; ++j)
        if (replayed[size_t(j)] && seg[size_t(j)] == k) replay_before[size_t(top)].push_back(j);
    }

  // A replaying tiled layer's graph-sized inputs that the ops before the first conv make from graph inputs
  // alone (the species embedding and its projection) are recomputed just before the layer's backward instead
  // of being held through the later layers (#35). Pure, cheap ops; same values.
  if (grads && enabled && recompute_inputs)
    for (size_t ti = 0; ti < tsegs.size(); ++ti) {
      const TSeg& ts = tsegs[ti];
      if ((tile_keep >> ti) & 1u) continue;
      std::set<int> want(ts.bwd_gather.begin(), ts.bwd_gather.end());
      want.insert(ops[size_t(ts.first)]->in[0]);
      std::set<int> chain;
      for (int v : want) {
        const int p = producer[size_t(v)];
        if (p < 0 || seg[size_t(p)] != 0 || !planned(v)) continue;
        std::set<int> c;
        std::vector<int> st{p};
        bool ok = true;
        while (!st.empty() && ok) {
          const int j = st.back();
          st.pop_back();
          if (!c.insert(j).second) continue;
          for (int u : ops[size_t(j)]->in) {
            const int q = producer[size_t(u)];
            if (q < 0) continue;  // a graph input
            if (seg[size_t(q)] != 0 || !planned(u)) ok = false;
            else st.push_back(q);
          }
        }
        if (ok) chain.insert(c.begin(), c.end());
      }
      for (int j : chain)
        if (!replayed[size_t(j)]) {
          replayed[size_t(j)] = 1;
          replay_before[size_t(ts.last)].push_back(j);  // program order (std::set)
        }
    }

  // event times
  std::vector<int> t_fwd(static_cast<size_t>(n_ops)), t_bwd(static_cast<size_t>(n_ops), -1),
      t_rep(static_cast<size_t>(n_ops), -1);
  int t = 1;  // 0: geometry
  for (int i = 0; i < n_ops; ++i) t_fwd[size_t(i)] = t++;
  const int T0 = t++;
  for (int i = n_ops - 1; i >= 0; --i) {
    for (int j : replay_before[size_t(i)]) t_rep[size_t(j)] = t++;
    if (runs[size_t(i)]) t_bwd[size_t(i)] = t++;
  }
  // a tiled segment runs all its ops for every tile: its forward and backward are one span each
  std::vector<int> f_lo(static_cast<size_t>(n_ops)), f_hi(static_cast<size_t>(n_ops)), b_lo(static_cast<size_t>(n_ops)),
      b_hi(static_cast<size_t>(n_ops));
  for (int i = 0; i < n_ops; ++i) {
    f_lo[size_t(i)] = f_hi[size_t(i)] = t_fwd[size_t(i)];
    b_lo[size_t(i)] = b_hi[size_t(i)] = t_bwd[size_t(i)];
  }
  for (TSeg& ts : tsegs) {
    int blo = INT32_MAX, bhi = -1;
    for (int i = ts.first; i <= ts.last; ++i)
      if (t_bwd[size_t(i)] >= 0) {
        blo = std::min(blo, t_bwd[size_t(i)]);
        bhi = std::max(bhi, t_bwd[size_t(i)]);
      }
    for (int i = ts.first; i <= ts.last; ++i) {
      f_lo[size_t(i)] = t_fwd[size_t(ts.first)];
      f_hi[size_t(i)] = t_fwd[size_t(ts.last)];
      b_lo[size_t(i)] = bhi >= 0 ? blo : -1;
      b_hi[size_t(i)] = bhi;
    }
  }

  // lifetimes: forward buffer, replay buffer (replayed values) and gradient of every graph-sized value
  struct Life {
    int lo = INT32_MAX, hi = -1;
    void add(int x) {
      lo = std::min(lo, x);
      hi = std::max(hi, x);
    }
  };
  std::vector<Life> d_fwd(static_cast<size_t>(n_val)), d_rep(static_cast<size_t>(n_val)), g(static_cast<size_t>(n_val));
  auto read = [&](int v, int when) {
    const int p = producer[size_t(v)];
    if (p >= 0 && t_rep[size_t(p)] >= 0 && when > t_rep[size_t(p)]) d_rep[size_t(v)].add(when);
    else d_fwd[size_t(v)].add(when);
  };
  for (int i = 0; i < n_ops; ++i) {
    const COp& op = *ops[size_t(i)];
    const int fl = f_lo[size_t(i)], fh = f_hi[size_t(i)], bl = b_lo[size_t(i)], bh = b_hi[size_t(i)];
    if (op.out >= 0 && !is_local(i, op.out)) {
      d_fwd[size_t(op.out)].add(fl);
      d_fwd[size_t(op.out)].add(fh);
      if (t_rep[size_t(i)] >= 0) d_rep[size_t(op.out)].add(t_rep[size_t(i)]);
    }
    for (int k : op.in) {
      if (is_local(i, k)) continue;
      read(k, fl);
      read(k, fh);
      if (t_rep[size_t(i)] >= 0) read(k, t_rep[size_t(i)]);
      if (runs[size_t(i)] && values[size_t(k)].needs_grad) {  // backward of op i accumulates into grad k
        g[size_t(k)].add(bl);
        g[size_t(k)].add(bh);
      }
    }
    if (runs[size_t(i)]) {
      for (int k : reads[size_t(i)])
        if (!is_local(i, k)) {
          read(k, bl);
          read(k, bh);
        }
      if (op.out >= 0 && !is_local(i, op.out)) {  // backward of op i reads its output gradient
        g[size_t(op.out)].add(bl);
        g[size_t(op.out)].add(bh);
      }
    }
  }
  for (const TSeg& ts : tsegs)  // inputs of a tile's replayed ops are read during the whole block
    for (int j : ts.replay)
      for (int k : ops[size_t(j)]->in)
        if (!is_local(j, k)) {
          read(k, b_lo[size_t(j)]);
          read(k, b_hi[size_t(j)]);
        }
  energy_tiled = E_id < n_val && local_any[size_t(E_id)];
  geo_tiled = false;
  y_tiled = !tsegs.empty();
  for (int i = 0; i < n_ops && y_tiled; ++i) {
    const bool conv = ops[size_t(i)]->tag == "conv";
    if (conv && tseg_first[size_t(i)] < 0) y_tiled = false;
    for (size_t q = 0; q < ops[size_t(i)]->in.size(); ++q)
      if (ops[size_t(i)]->in[q] == Y_id && !(conv && q == 1)) y_tiled = false;
  }
  if (geo_off) y_tiled = false;  // graph-sized geometry and harmonics chosen (choose_geo)
  geo_tiled = y_tiled;  // and nothing outside a tiled layer reads edge geometry (r or its value)
  static const std::set<std::string> geometry_ops = {"conv", "edge_sum", "zbl", "edge_mlp"};
  for (int i = 0; i < n_ops && geo_tiled; ++i) {
    const COp& op = *ops[size_t(i)];
    bool reads = geometry_ops.count(op.tag) > 0;
    // radial only provides spline tables; the exact MLP (#23) materialises its weights from graph-sized geometry
    for (int v : op.in) reads = reads || (v == r_id && (op.tag != "radial" || radial_exact(op)));
    if (reads && tseg_of[size_t(i)] < 0) geo_tiled = false;
  }
  if (grads && E_id < n_val && values[size_t(E_id)].needs_grad && !energy_tiled) g[size_t(E_id)].add(T0);

  struct Buf {
    fp** dst;
    int64_t size, off;
    int lo, hi;
  };
  std::vector<Buf> bufs;
  keep_glob.assign(size_t(n_val), nullptr);
  for (const TSeg& ts : tsegs)  // kept values live from the layer's forward to the end of its backward
    for (int v : ts.keep) {
      const int lo = t_fwd[size_t(ts.first)];
      int hi = lo;
      for (int i = ts.first; i <= ts.last; ++i) hi = std::max({hi, f_hi[size_t(i)], b_hi[size_t(i)]});
      bufs.push_back({&keep_glob[size_t(v)], (N * values[size_t(v)].width() + 63) / 64 * 64, 0, lo, hi});
    }
  data_fwd.assign(size_t(n_val), nullptr);
  data_rep.assign(size_t(n_val), nullptr);
  grad_glob.assign(size_t(n_val), nullptr);
  auto align = [](int64_t n) { return (n + 63) / 64 * 64; };  // 256 B in fp32
  for (int k = 0; k < n_val; ++k) {
    DValue& v = values[size_t(k)];
    const int64_t n = N * v.width();
    if (v.kind == Kind::Edge) continue;  // edge values are sized by compute() (Ne rows), not here
    if (!planned(k) || producer[size_t(k)] < 0) {  // not planned: own buffers, zeroed up front
      if (dry) continue;
      v.data.ensure(size_t(n));
      if (v.needs_grad) v.grad.ensure(size_t(n));
      continue;
    }
    if (local_any[size_t(k)]) continue;  // tile buffers only
    bufs.push_back({&data_fwd[size_t(k)], align(n), 0, d_fwd[size_t(k)].lo, d_fwd[size_t(k)].hi});
    if (d_rep[size_t(k)].hi >= 0)
      bufs.push_back({&data_rep[size_t(k)], align(n), 0, d_rep[size_t(k)].lo, d_rep[size_t(k)].hi});
    if (grads && v.needs_grad && g[size_t(k)].hi >= 0)
      bufs.push_back({&grad_glob[size_t(k)], align(n), 0, g[size_t(k)].lo, g[size_t(k)].hi});
  }
  // first fit by decreasing size: lowest offset that does not overlap a placed buffer live at the same time
  std::vector<size_t> order(bufs.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return bufs[a].size > bufs[b].size; });
  std::vector<size_t> placed;
  int64_t total = 0;
  for (size_t i : order) {
    Buf& b = bufs[i];
    std::vector<std::pair<int64_t, int64_t>> busy;
    for (size_t j : placed)
      if (bufs[j].lo <= b.hi && b.lo <= bufs[j].hi) busy.push_back({bufs[j].off, bufs[j].off + bufs[j].size});
    std::sort(busy.begin(), busy.end());
    int64_t off = 0;
    for (const auto& [a, e] : busy) {
      if (off + b.size <= a) break;
      off = std::max(off, e);
    }
    b.off = off;
    total = std::max(total, off + b.size);
    placed.push_back(i);
  }
  // Tile arena (#34): every tiled segment lays out its buffers from offset 0 (segments never run at the same
  // time), and inside a segment by lifetime over one tile's schedule: the forward ops, then the replayed ops
  // and the backward ops in reverse. Local values have a forward and a backward (replay) data buffer and a
  // gradient that is zeroed when its lifetime starts; proxies keep one buffer for the whole tile.
  int64_t tile_total = 0;
  if (!dry)
    for (auto& op : ops) op->overwrite.assign(op->in.size(), 0);
  // the op whose backward first writes gradient k overwrites it instead of a zeroing pass, when it can (#34)
  auto try_overwrite = [&](int i, int k) {
    COp& op = *ops[size_t(i)];
    int q = -1, uses = 0;
    for (size_t j = 0; j < op.in.size(); ++j)
      if (op.in[j] == k) {
        q = int(j);
        ++uses;
      }
    if (dry || uses != 1 || !op.may_overwrite(q)) return false;
    op.overwrite[size_t(q)] = 1;
    return true;
  };
  for (TSeg& ts : tsegs) {
    ts.d_off_b.assign(size_t(n_val), -1);
    ts.zero_at.clear();
    ts.seed_at = -1;
    const int m = ts.last - ts.first + 1, F = m;
    std::vector<int> rpos(static_cast<size_t>(n_ops), -1);
    for (size_t q = 0; q < ts.replay.size(); ++q) rpos[size_t(ts.replay[q])] = int(q);
    const int nrep = int(ts.replay.size()), T = F + 1 + nrep + m;
    auto tf = [&](int j) { return j - ts.first; };
    auto tr_ = [&](int j) { return F + 1 + rpos[size_t(j)]; };
    auto tb = [&](int j) { return F + 1 + nrep + (ts.last - j); };
    struct TBuf {
      int v, kind;  // 0 forward data, 1 backward data, 2 gradient, 3 proxy data, 4 proxy gradient
      int64_t size, off;
      int lo, hi;
    };
    std::vector<TBuf> tb_list;
    auto in_seg = [&](int j) { return j >= ts.first && j <= ts.last; };
    for (int v : ts.local) {
      const int p = producer[size_t(v)];
      const int64_t sz = align(tr * values[size_t(v)].width());
      int fhi = tf(p), bhi = -1, glo = INT32_MAX, ghi = -1;
      for (int j = ts.first; j <= ts.last; ++j) {
        const COp& op = *ops[size_t(j)];
        const bool reads_in = std::find(op.in.begin(), op.in.end(), v) != op.in.end();
        if (reads_in) {
          fhi = std::max(fhi, tf(j));
          if (rpos[size_t(j)] >= 0) bhi = std::max(bhi, tr_(j));
          if (runs[size_t(j)] && values[size_t(v)].needs_grad) {
            glo = std::min(glo, tb(j));
            ghi = std::max(ghi, tb(j));
          }
        }
        if (runs[size_t(j)] && std::find(reads[size_t(j)].begin(), reads[size_t(j)].end(), v) != reads[size_t(j)].end())
          bhi = std::max(bhi, tb(j));
      }
      const bool kept = std::find(ts.keep.begin(), ts.keep.end(), v) != ts.keep.end();
      // a kept value lives in its keep buffer (tile_bind): no tile buffer beyond the forward schedule, none in
      // the backward (#39)
      tb_list.push_back({v, 0, kept ? 0 : sz, 0, tf(p), fhi});
      if (rpos[size_t(p)] >= 0) tb_list.push_back({v, 1, sz, 0, tr_(p), std::max(tr_(p), bhi)});
      if (grads && values[size_t(v)].needs_grad && runs[size_t(p)]) {  // the producer's backward reads it
        glo = std::min(glo, tb(p));
        ghi = std::max(ghi, tb(p));
      }
      if (grads && values[size_t(v)].needs_grad && ghi >= 0) tb_list.push_back({v, 2, sz, 0, glo, ghi});
    }
    for (int v : ts.proxied) {
      const int64_t sz = align(tr * values[size_t(v)].width());
      tb_list.push_back({v, 3, sz, 0, 0, T});
      const bool has_grad = grads && values[size_t(v)].needs_grad && g[size_t(v)].hi >= 0;
      if (std::find(ts.gprox.begin(), ts.gprox.end(), v) != ts.gprox.end() && has_grad)
        tb_list.push_back({v, 4, sz, 0, F + 1, T});
    }
    std::vector<size_t> ord(tb_list.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return tb_list[a].size > tb_list[b].size; });
    std::vector<size_t> done;
    int64_t top = 0;
    for (size_t i : ord) {
      TBuf& b = tb_list[i];
      std::vector<std::pair<int64_t, int64_t>> busy;
      for (size_t j : done)
        if (tb_list[j].lo <= b.hi && b.lo <= tb_list[j].hi)
          busy.push_back({tb_list[j].off, tb_list[j].off + tb_list[j].size});
      std::sort(busy.begin(), busy.end());
      int64_t off = 0;
      for (const auto& [a, e] : busy) {
        if (off + b.size <= a) break;
        off = std::max(off, e);
      }
      b.off = off;
      top = std::max(top, off + b.size);
      done.push_back(i);
    }
    for (const TBuf& b : tb_list) {
      if (b.kind == 0 || b.kind == 3) ts.d_off[size_t(b.v)] = b.off;
      else if (b.kind == 1) ts.d_off_b[size_t(b.v)] = b.off;
      else ts.g_off[size_t(b.v)] = b.off;
      if (b.kind == 2) {  // zero (or seed) a local gradient right before its first backward step
        const int j = ts.last - (b.lo - (F + 1 + nrep));
        if (ts.seed_energy && b.v == E_id) ts.seed_at = j;
        else if (!try_overwrite(j, b.v)) ts.zero_at[j].push_back({b.off, values[size_t(b.v)].width()});
      }
    }
    (void)in_seg;
    tile_total = std::max(tile_total, top);
  }
  if (dry) {
    plan_key[0] = -1;  // the state above belongs to the dry run: the next real call plans again
    return total + tile_total;
  }
  if (geo_tiled) {  // graph-sized edge state a fully tiled plan never reads: free it before the arena (#33)
    DGraph& gr = this->g;  // (the local g holds gradient lifetimes)
    gr.receiver = DBuf<int32_t>();
    gr.has_receiver = false;
    gr.send_edges32 = DBuf<int32_t>();
    gr.send_ptr = DBuf<int64_t>();
    gr.sys_edges = DBuf<int32_t>();
    gr.sys_edge_ptr = DBuf<int64_t>();
    gr.has_transpose = gr.has_sys_edges = false;
    gr.vec = DBuf<double>();
    gr.r = DBuf<double>();
    g_vec = DBuf<double>();
    if (regen_want) {  // senders and image shifts are rebuilt per tile (#35): drop them before the arena
      regen_active = true;
      if (gr.sender.p) {
        static const bool check = env_flag("TM_REGEN_CHECK");
        if (check) check_regen();
        gr.sender = DBuf<int32_t>();
        gr.ishp = DBuf<uint8_t>();
        gr.ish8 = DBuf<int8_t>();
        gr.ish32 = DBuf<int32_t>();
      }
    }
  }

  if (env_flag("TM_DEBUG")) {  // what is live when the node arena peaks
    int tmax = 0;
    int64_t best = -1;
    for (int tt = 0; tt <= t; ++tt) {
      int64_t sum = 0;
      for (const Buf& b : bufs)
        if (b.lo <= tt && tt <= b.hi) sum += b.size;
      if (sum > best) {
        best = sum;
        tmax = tt;
      }
    }
    fprintf(stderr, "arena: %.2f KB/atom total, peak %.2f KB/atom at t=%d of %d:", N ? total * 4.0 / 1024 / N : 0.0,
            N ? best * 4.0 / 1024 / N : 0.0, tmax, t);
    for (const Buf& b : bufs)
      if (b.lo <= tmax && tmax <= b.hi) {
        int k = -1;
        const char* kind = "?";
        for (int q = 0; q < n_val; ++q) {
          if (b.dst == &data_fwd[size_t(q)]) { k = q; kind = "data"; }
          if (b.dst == &data_rep[size_t(q)]) { k = q; kind = "replay"; }
          if (b.dst == &grad_glob[size_t(q)]) { k = q; kind = "grad"; }
          if (b.dst == &keep_glob[size_t(q)]) { k = q; kind = "keep"; }
        }
        fprintf(stderr, " %d.%s(%s,%.2f KB,[%d,%d])", k, kind,
                k >= 0 && producer[size_t(k)] >= 0 ? ops[size_t(producer[size_t(k)])]->tag.c_str() : "-",
                N ? b.size * 4.0 / 1024 / N : 0.0, b.lo, b.hi);
      }
    fprintf(stderr, "\n");
  }
  fp* const old = arena.p;
  size_t want = size_t(std::max<int64_t>(total, 1));
  if (arena.p && want > arena.n) {
    // a re-plan that needs a little more (atoms migrating between domains, #39): 2% headroom when it fits, so
    // the next rebuilds reuse the allocation instead of freeing and allocating tens of GB each time
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t extra = want / 50;
    if (double(free_b) + double(arena.n) * sizeof(fp) > double(want + extra) * sizeof(fp) + double(size_t(1) << 30))
      want += extra;
  }
  arena.ensure_exact(want);
  if (arena.p != old) stale_graph();  // a captured graph holds the old addresses
  arena_used = total;
  for (const Buf& b : bufs) *b.dst = arena.p + b.off;
  if (tile_total) {
    fp* const told = tile_arena.p;
    tile_arena.ensure_exact(size_t(tile_total));
    if (tile_arena.p != told) stale_graph();
  }

  zero_before.assign(size_t(n_ops), {});
  zero_init.clear();
  for (TSeg& ts : tsegs) ts.zero_block.clear();
  for (int k = 0; k < n_val; ++k) {
    DValue& v = values[size_t(k)];
    if (!planned(k) || producer[size_t(k)] < 0) continue;
    const int64_t n = N * v.width();
    if (local_any[size_t(k)]) {  // bound to tile buffers inside its segment only
      v.data.view(nullptr, 0);
      v.grad.view(nullptr, 0);
      continue;
    }
    v.data.view(data_fwd[size_t(k)], size_t(n));
    v.grad.view(grad_glob[size_t(k)], grad_glob[size_t(k)] ? size_t(n) : 0);
    if (!grad_glob[size_t(k)]) continue;
    const int lo = g[size_t(k)].lo;
    if (lo == T0) {
      zero_init.push_back({grad_glob[size_t(k)], n});
      continue;
    }
    bool done = false;
    for (TSeg& ts : tsegs)
      if (b_lo[size_t(ts.first)] >= 0 && lo >= b_lo[size_t(ts.first)] && lo <= b_hi[size_t(ts.first)]) {
        ts.zero_block.push_back({grad_glob[size_t(k)], n});
        done = true;
      }
    if (done) continue;
    for (int i = 0; i < n_ops; ++i)
      if (t_bwd[size_t(i)] == lo) {
        const bool ow = tseg_of[size_t(i)] < 0 && try_overwrite(i, k);
        if (!ow) zero_before[size_t(i)].push_back({grad_glob[size_t(k)], n});
        if (env_flag("TM_DEBUG"))
          fprintf(stderr, "grad %d (width %lld): first writer %s%s\n", k, (long long)v.width(),
                  ops[size_t(i)]->tag.c_str(), ow ? " overwrites" : " after zeroing");
      }
  }
  plan_key[0] = N;
  plan_key[1] = int64_t(checkpoint);
  plan_key[2] = int64_t(grads);
  plan_key[3] = tr;
  plan_key[4] = int64_t(tile_keep);
  plan_key[5] = version;  // a new graph plans again (it frees graph-sized edge state, #33/#35)
  active_tile_rows = tr;
  return total;
}

// Tiled plans move every row-local op to the end of the earliest segment (conv to conv) that already holds
// all its inputs, e.g. a layer's readout that the program lists after the next conv; values that otherwise
// cross a layer boundary then stay tile-local. A moved op lands after everything it followed in its new
// segment, so the gradient contributions to its inputs keep their reverse order. Untiled plans use the
// program order, so they stay bit-identical.
void CudaEngineImpl::reorder_ops(bool tiled) {
  for (size_t i = 0; i < ops.size(); ++i)
    if (ops[i]->order < 0) ops[i]->order = int(i);
  std::stable_sort(ops.begin(), ops.end(), [](const auto& a, const auto& b) { return a->order < b->order; });
  if (!tiled) return;
  const int n_ops = int(ops.size());
  std::vector<int> prod_seg(values.size(), 0);
  std::vector<std::vector<int>> segs(1);
  for (int i = 0; i < n_ops; ++i) {
    const COp& op = *ops[size_t(i)];
    if (op.tag == "conv") segs.emplace_back();
    int at = int(segs.size()) - 1;
    if (op.tag != "conv" && row_local_ops().count(op.tag)) {
      int need = 0;
      for (int v : op.in) need = std::max(need, prod_seg[size_t(v)]);
      at = std::min(at, need);
    }
    segs[size_t(at)].push_back(i);
    if (op.out >= 0) prod_seg[size_t(op.out)] = at;
  }
  // a row-local op that reads only edge values (ZBL) goes to the layer of its first consumer, right after
  // that layer's conv, so that nothing outside a tiled layer reads edge geometry (#29)
  std::vector<int> cons_seg(values.size(), INT32_MAX);
  for (size_t k = 0; k < segs.size(); ++k)
    for (int i : segs[k])
      for (int v : ops[size_t(i)]->in) cons_seg[size_t(v)] = std::min(cons_seg[size_t(v)], int(k));
  for (size_t k = 0; k < segs.size(); ++k)
    for (size_t q = 0; q < segs[k].size(); ++q) {
      const COp& op = *ops[size_t(segs[k][q])];
      if (op.tag == "conv" || !row_local_ops().count(op.tag) || op.out < 0) continue;
      bool edge_only = !op.in.empty();
      for (int v : op.in) edge_only = edge_only && values[size_t(v)].kind == Kind::Edge;
      const int to = cons_seg[size_t(op.out)];
      if (!edge_only || to == INT32_MAX || to <= int(k) || segs[size_t(to)].empty() ||
          ops[size_t(segs[size_t(to)][0])]->tag != "conv")
        continue;
      const int i = segs[k][q];
      segs[k].erase(segs[k].begin() + q--);
      segs[size_t(to)].insert(segs[size_t(to)].begin() + 1, i);
    }
  std::vector<std::unique_ptr<COp>> moved;
  for (const auto& sg : segs)
    for (int i : sg) moved.push_back(std::move(ops[size_t(i)]));
  bool changed = false;
  for (size_t i = 0; i < moved.size(); ++i) changed = changed || moved[i]->order != int(i);
  ops = std::move(moved);
  if (changed) stale_graph();
}

// Tile only if the untiled plan does not fit: free device memory plus what the engine holds now for the
// buffers that differ between the two (node arena, tile arena, harmonics), with a 15% margin and room for
// edge geometry that grows with Ne. The largest power-of-two tile whose tiled plan fits wins (fewer, larger
// tiles are faster, but beyond 32k rows the tile arena grows without a measurable gain, so that is the cap);
// if none fits, the smallest is used and the allocation reports out-of-memory.
int64_t CudaEngineImpl::choose_tile_rows(int64_t N, int64_t Ne, bool grads) {
  int64_t* key = choose_key;
  int64_t& chosen = chosen_rows;
  if (key[0] == N && key[1] == Ne && key[2] == int64_t(grads) && key[3] == int64_t(checkpoint)) {
    if (!chosen_fallback || regrown || last_free_after < 0 || !regrow_tiles) return chosen;
    // A call with these tiles has run: grow them while the extra estimated need stays within half of what
    // was actually free at its end above a reserve (the absolute estimate is conservative by a few GiB at 12M
    // atoms, the difference between tile sizes is not).
    regrown = true;
    // measured, not estimated: a 1 GiB reserve is enough here (the estimate-based fallback keeps 2 GiB)
    const double slack = 0.5 * std::max(0.0, double(last_free_after) - double(int64_t(1) << 30));
    const uint32_t keep0 = tile_keep;
    tile_keep = 0;
    const double base = double(tiled_need(N, Ne, grads, chosen));
    for (int64_t rows = int64_t(1) << 15; rows > chosen; rows >>= 1)
      if (rows < N && double(tiled_need(N, Ne, grads, rows)) - base <= slack) {
        chosen = rows;
        break;
      }
    tile_keep = keep0;
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "tiles: regrown from measured free memory to %lld rows (slack %.2f GiB)\n", (long long)chosen,
              slack / 1073741824.0);
    return chosen;
  }
  chosen_fallback = regrown = false;
  last_free_after = -1;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const DValue& Yv = values[size_t(Y_id)];
  const int64_t nY = Yv.cols, fsz = int64_t(sizeof(fp));
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = bytes(arena) + bytes(tile_arena) + bytes(Yv.data.own) + bytes(Yv.grad.own) + bytes(tile_y) +
                       bytes(tile_gy);
  const int64_t geo_held = bytes(g.vec) + bytes(g.r) + bytes(g_vec) + bytes(tile_vec) + bytes(tile_r) +
                           bytes(tile_dvec) + rex_held(*this);
  const double avail = 0.85 * double(int64_t(free_b) + held + geo_held);
  // graph-sized edge geometry (vec, r, dE/dvec, the r value and its gradient) unless the plan tiles it (#29)
  const int64_t geometry = Ne * (56 + 2 * fsz);
  const int64_t untiled =
      plan(N, grads, 0, true) * fsz + Ne * nY * fsz * (grads ? 2 : 1) + geometry + rex_need(*this, Ne);
  chosen = 0;
  if (double(untiled) > avail) {
    chosen = 1024;
    const uint32_t keep0 = tile_keep;
    tile_keep = 0;  // the tile size is chosen for the replaying plan; keeping is decided afterwards
    for (int64_t rows = int64_t(1) << 15; rows >= 1024; rows >>= 1) {
      if (rows >= N) continue;
      const int64_t need = tiled_need(N, Ne, grads, rows);
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "tiles: %lld rows need %.2f GiB of %.2f GiB (free %.2f, held %.2f)\n", (long long)rows,
                need / 1073741824.0, avail / 1073741824.0, free_b / 1073741824.0, (held + geo_held) / 1073741824.0);
      if (double(need) <= avail) {
        chosen = rows;
        break;
      }
    }
    if (chosen == 1024 && N > 1024) {
      chosen_fallback = true;
      // Nothing fits under the margin (a system near the capacity limit). The estimate is conservative and
      // small tiles are slow (12.3M atoms: 1k rows 76 s, 16k rows 56 s per call), so grow the tiles while the
      // extra need over 1k rows stays within half of what is left above a 2 GiB reserve.
      const double raw = double(int64_t(free_b) + held + geo_held), base = double(tiled_need(N, Ne, grads, 1024));
      const double slack = 0.5 * std::max(0.0, raw - base - double(int64_t(2) << 30));
      for (int64_t rows = int64_t(1) << 15; rows > 1024; rows >>= 1)
        if (rows < N && double(tiled_need(N, Ne, grads, rows)) - base <= slack) {
          chosen = rows;
          break;
        }
      if (env_flag("TM_DEBUG"))
        fprintf(stderr, "tiles: nothing fits the margin; %lld rows (slack %.2f GiB)\n", (long long)chosen,
                slack / 1073741824.0);
    }
    tile_keep = keep0;
  }
  key[0] = N;
  key[1] = Ne;
  key[2] = int64_t(grads);
  key[3] = int64_t(checkpoint);
  return chosen;
}

int64_t CudaEngineImpl::tiled_need(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  const int64_t nY = values[size_t(Y_id)].cols, fsz = int64_t(sizeof(fp));
  const int64_t per_row_edges = N ? (Ne + N - 1) / N : 0;
  const int64_t arena_elems = plan(N, grads, rows, true);
  const int64_t tile_edges = 2 * rows * per_row_edges;  // the largest tile, with room for uneven tiles
  // the exact radial MLP's per-edge weights are graph-sized whatever the tiles (rex_need, #23)
  return arena_elems * fsz + tile_edges * (nY * fsz * (grads ? 2 : 1) + 56 + fsz) +
         (geo_tiled ? N * 96 : Ne * (56 + 2 * fsz)) + (y_tiled ? 0 : Ne * nY * fsz * (grads ? 2 : 1)) +
         rex_need(*this, Ne);
}

bool CudaEngineImpl::choose_geo(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  if (!rows) return false;
  if (geo_mode >= 0) return geo_mode == 0;
  if (lazy_lists) return false;  // memory is short already
  if (geo_key[0] == N && geo_key[1] == Ne && geo_key[2] == int64_t(grads) && geo_key[3] == rows &&
      geo_key[4] == int64_t(checkpoint) && geo_key[5] == int64_t(tile_keep))
    return geo_chosen;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const DValue& Yv = values[size_t(Y_id)];
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = bytes(arena) + bytes(tile_arena) + bytes(Yv.data.own) + bytes(Yv.grad.own) + bytes(tile_y) +
                       bytes(tile_gy) + bytes(g.vec) + bytes(g.r) + bytes(g_vec) + bytes(tile_vec) + bytes(tile_r) +
                       bytes(tile_dvec) + rex_held(*this);
  const double avail = 0.85 * double(int64_t(free_b) + held);
  const bool off0 = geo_off;
  geo_off = true;
  const double need = double(tiled_need(N, Ne, grads, rows));
  geo_off = off0;
  geo_chosen = need <= avail;
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "tile geometry: graph-sized plan needs %.2f GiB of %.2f GiB -> %s\n", need / 1073741824.0,
            avail / 1073741824.0, geo_chosen ? "graph-sized" : "per tile");
  geo_key[0] = N;
  geo_key[1] = Ne;
  geo_key[2] = int64_t(grads);
  geo_key[3] = rows;
  geo_key[4] = int64_t(checkpoint);
  geo_key[5] = int64_t(tile_keep);
  return geo_chosen;
}

// Lazy tile sender lists (#35): forced, or (automatic) when the plan with every tile's sender lists kept would
// not fit with a 2 GiB reserve. The lists take 4 bytes per edge plus 12 per sender and tile (a sender appears
// in about two tiles).
bool CudaEngineImpl::choose_lazy(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  if (!rows || !grads) return false;
  if (lazy_mode >= 0) return lazy_mode == 1;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const DValue& Yv = values[size_t(Y_id)];
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = bytes(arena) + bytes(tile_arena) + bytes(Yv.data.own) + bytes(Yv.grad.own) + bytes(tile_y) +
                       bytes(tile_gy) + bytes(g.vec) + bytes(g.r) + bytes(g_vec) + bytes(tile_vec) + bytes(tile_r) +
                       bytes(tile_dvec) + bytes(t_snodes) + bytes(t_sedges) + bytes(t_sptr) + rex_held(*this);
  const uint32_t keep0 = tile_keep;
  tile_keep = 0;
  const double need = double(tiled_need(N, Ne, grads, rows)) + 4.0 * double(Ne) + 24.0 * double(N);
  tile_keep = keep0;
  const double room = double(int64_t(free_b) + held) - double(int64_t(2) << 30);
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "tile lists: plan with kept lists needs %.2f GiB of %.2f GiB -> %s\n", need / 1073741824.0,
            room / 1073741824.0, need > room ? "built per tile" : "kept");
  return need > room;
}

uint32_t CudaEngineImpl::choose_keep(int64_t N, int64_t Ne, bool grads, int64_t rows) {
  if (!grads || !rows) return 0;
  if (keep_mode >= 0) return keep_mode == 1 ? ~0u : 0u;
  if (keep_key[0] == N && keep_key[1] == Ne && keep_key[2] == int64_t(grads) && keep_key[3] == rows &&
      keep_key[4] == int64_t(checkpoint))
    return keep_chosen;
  auto bytes = [](const auto& b) { return int64_t(b.n * sizeof(*b.p)); };
  const DValue& Yv = values[size_t(Y_id)];
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  const int64_t held = bytes(arena) + bytes(tile_arena) + bytes(Yv.data.own) + bytes(Yv.grad.own) + bytes(tile_y) +
                       bytes(tile_gy) + bytes(g.vec) + bytes(g.r) + bytes(g_vec) + bytes(tile_vec) + bytes(tile_r) +
                       bytes(tile_dvec) + rex_held(*this);
  // the dry-run estimate matches the real peak to about 0.1 GiB (MACE-OFF23 small, 5.18M atoms): a fixed reserve
  // of 3 GiB or 5% instead of 15%, which made 5.18M atoms replay a layer that fitted (#39)
  const double total_room = double(int64_t(free_b) + held);
  const double avail = total_room - std::max(3.0 * 1073741824.0, 0.05 * total_room);
  // every layer if that fits, else the most layers that fit (least memory among equals), else none
  tile_keep = 0;
  tiled_need(N, Ne, grads, rows);  // segment count
  const int nseg = std::min<int>(int(tsegs.size()), 16);
  keep_chosen = 0;
  int best_bits = 0;
  double best_need = 0;
  for (uint32_t m = 1; m < (1u << nseg); ++m) {
    const int bits = __builtin_popcount(m);
    if (bits < best_bits) continue;
    tile_keep = m;
    const double need = double(tiled_need(N, Ne, grads, rows));
    if (need <= avail && (bits > best_bits || need < best_need)) {
      keep_chosen = m;
      best_bits = bits;
      best_need = need;
    }
  }
  if (env_flag("TM_DEBUG")) {
    tile_keep = ~0u;
    fprintf(stderr, "tile keep: keeping every layer needs %.2f GiB of %.2f GiB (free + held %.2f) -> mask %u\n",
            double(tiled_need(N, Ne, grads, rows)) / 1073741824.0, avail / 1073741824.0, total_room / 1073741824.0,
            keep_chosen);
  }
  tile_keep = 0;
  keep_key[0] = N;
  keep_key[1] = Ne;
  keep_key[2] = int64_t(grads);
  keep_key[3] = rows;
  keep_key[4] = int64_t(checkpoint);
  return keep_chosen;
}

namespace {
int key_bits(int64_t max_key) {  // radix bits that cover keys in [0, max_key]
  int b = 1;
  while (b < 32 && (int64_t(1) << b) <= max_key) ++b;
  return b;
}
// stable sort of (key, value) pairs by key; keys in [0, max_key]
void sort_pairs(cudaStream_t st, int64_t n, int64_t max_key, const int32_t* kin, int32_t* kout, const int32_t* vin,
                int32_t* vout) {
  if (n == 0) return;
  size_t tb = 0;
  CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, kin, kout, vin, vout, int(n), 0, key_bits(max_key), st));
  DBuf<char> tmp;
  tmp.ensure(std::max<size_t>(tb, 1));
  CK(cub::DeviceRadixSort::SortPairs(tmp.p, tb, kin, kout, vin, vout, int(n), 0, key_bits(max_key), st));
}
// ptr[0..K] = exclusive prefix sum of how often each key in [0, K) occurs (CSR offsets of sorted keys)
void key_offsets(cudaStream_t st, int64_t n, const int32_t* key, int64_t K, DBuf<int64_t>& ptr) {
  DBuf<int32_t> cnt;
  cnt.ensure(size_t(K + 1));
  CK(cudaMemsetAsync(cnt.p, 0, size_t(K + 1) * sizeof(int32_t), st));
  if (n) k_count<<<nblocks(n, 256), 256, 0, st>>>(n, key, cnt.p);
  ptr.ensure(size_t(K + 1));
  size_t tb = 0;
  CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, cnt.p, ptr.p, int(K + 1), st));
  DBuf<char> tmp;
  tmp.ensure(std::max<size_t>(tb, 1));
  CK(cub::DeviceScan::ExclusiveSum(tmp.p, tb, cnt.p, ptr.p, int(K + 1), st));
}
}  // namespace

// The internal graph on the device (#28): the same orders as build_graph_host's stable counting sorts (nodes
// by species, edges by internal receiver, the sender transpose, per-system node and edge lists), so results
// are bit-identical. Returns false when an index or system is invalid; the caller then uses the host path,
// which reports the exact error.
// Rows the receiver tiles cover. A domain's ghost rows (set_owned_rows, #40) sort after the owned ones and receive
// no edges; when the halo exchange fills their layer inputs and every conv starts a tiled segment, nothing reads
// their tiled-layer outputs, so the tiles stop at the owned rows.
int64_t CudaEngineImpl::tile_cover() const {
  const int64_t NA = g.n_active;
  if (cover_full || !halo.on || g.owned_built < 0 || NA <= 0 || NA >= g.N) return g.N;
  if (row_ptr_h.size() != size_t(g.N + 1) || row_ptr_h[size_t(NA)] != g.E) return g.N;
  return NA;
}

// node sort keys: species, ghosts (rows from owned on, input order) after the owned rows (#40)
static __global__ void k_split_key(int64_t n, int64_t owned, int n_el, const int32_t* __restrict__ sp, int32_t* key) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) key[i] = sp[i] + (i >= owned ? n_el : 0);
}
static __global__ void k_mod32(int64_t n, int m, int32_t* p) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) p[i] %= m;
}

bool build_graph_device(CudaEngineImpl& E, int64_t N, int64_t Ne, int64_t S, const int32_t* species,
                        const int32_t* system, const int32_t* sender, const int32_t* receiver) {
  const int64_t max_index = std::numeric_limits<int32_t>::max();
  if (N <= 0 || Ne < 0 || S <= 0 || N > max_index || Ne > max_index || S > max_index) return false;
  cudaStream_t st = E.stream;
  DGraph& g = E.g;
  {
    DBuf<int> err;
    err.ensure(1);
    CK(cudaMemsetAsync(err.p, 0, sizeof(int), st));
    k_graph_check<<<nblocks(std::max(N, Ne), 256), 256, 0, st>>>(N, Ne, S, E.n_elements, species, system, sender,
                                                                 receiver, err.p);
    int h = 0;
    CK(cudaMemcpyAsync(&h, err.p, sizeof(int), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (h) return false;
  }
  DBuf<int32_t> iota, perm, inv, k1, v1;
  iota.ensure(size_t(std::max(N, Ne)));
  k_iota32<<<nblocks(std::max(N, Ne), 256), 256, 0, st>>>(std::max(N, Ne), iota.p);
  // nodes: stable by species; owned rows set (#40): by (ghost, species)
  perm.ensure(size_t(N));
  inv.ensure(size_t(N));
  g.species.ensure(size_t(N));
  const bool split = E.split_rows(N);
  const int n_keys = split ? 2 * E.n_elements : E.n_elements;
  DBuf<int32_t> skey;
  if (split) {
    skey.ensure(size_t(N));
    k_split_key<<<nblocks(N, 256), 256, 0, st>>>(N, E.owned_rows, E.n_elements, species, skey.p);
  }
  sort_pairs(st, N, n_keys - 1, split ? skey.p : species, g.species.p, iota.p, perm.p);
  g.node_perm.ensure(size_t(N));
  k_widen<<<nblocks(N, 256), 256, 0, st>>>(N, perm.p, g.node_perm.p);
  k_scatter_inv<<<nblocks(N, 256), 256, 0, st>>>(N, perm.p, inv.p);
  g.system.ensure(size_t(N));
  k_gather32<<<nblocks(N, 256), 256, 0, st>>>(N, perm.p, system, g.system.p);
  DBuf<int64_t> elem;
  key_offsets(st, N, g.species.p, n_keys, elem);
  if (split) k_mod32<<<nblocks(N, 256), 256, 0, st>>>(N, E.n_elements, g.species.p);
  // edges: stable by internal receiver
  k1.ensure(size_t(std::max<int64_t>(Ne, 1)));
  v1.ensure(size_t(std::max<int64_t>(Ne, 1)));
  g.receiver.ensure(size_t(Ne));
  g.sender.ensure(size_t(Ne));
  g.edge_perm.ensure(size_t(Ne));
  if (Ne) {
    k_remap32<<<nblocks(Ne, 256), 256, 0, st>>>(Ne, nullptr, receiver, inv.p, k1.p);
    sort_pairs(st, Ne, N - 1, k1.p, g.receiver.p, iota.p, g.edge_perm.p);
    CK(cudaMemcpyAsync(v1.p, g.edge_perm.p, size_t(Ne) * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
    k_remap32<<<nblocks(Ne, 256), 256, 0, st>>>(Ne, v1.p, sender, inv.p, g.sender.p);
  }
  key_offsets(st, Ne, g.receiver.p, N, g.row_ptr);
  // per-system node lists (the sender transpose and per-system edge lists are added on first use)
  g.sys_nodes.ensure(size_t(N));
  sort_pairs(st, N, S - 1, g.system.p, perm.p, iota.p, g.sys_nodes.p);
  key_offsets(st, N, g.system.p, S, g.sys_node_ptr);
  g.has_transpose = g.has_sys_edges = false;
  g.has_receiver = true;
  // host copies: element ranges and row_ptr
  g.elem_ptr_h.resize(size_t(n_keys + 1));
  E.row_ptr_h.resize(size_t(N + 1));
  CK(cudaMemcpyAsync(g.elem_ptr_h.data(), elem.p, g.elem_ptr_h.size() * 8, cudaMemcpyDeviceToHost, st));
  CK(cudaMemcpyAsync(E.row_ptr_h.data(), g.row_ptr.p, E.row_ptr_h.size() * 8, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));  // the scratch buffers above are freed on return
  g.n_active = split ? g.elem_ptr_h[size_t(E.n_elements)] : N;
  g.owned_built = split ? E.owned_rows : -1;
  return true;
}

// receiver of every internal edge from row_ptr (tiled plans drop the array, #33)
static __global__ void k_expand_rows(int64_t N, const int64_t* __restrict__ row_ptr, int32_t* rcv) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= N) return;
  for (int64_t e = row_ptr[n]; e < row_ptr[n + 1]; ++e) rcv[e] = int32_t(n);
}
// receivers of one tile's edges [e0, ...): out[e - e0] (#34: no binary search per edge in the tile's kernels)
static __global__ void k_tile_rcv(int64_t nt, const int64_t* __restrict__ row_ptr, int64_t n0, int64_t e0,
                                  int32_t* out) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= nt) return;
  for (int64_t e = row_ptr[n]; e < row_ptr[n + 1]; ++e) out[e - e0] = int32_t(n0 + n);
}
void tile_receiver(CudaEngineImpl& E, const CudaEngineImpl::Tile& t) {
  if (E.g.receiver.p) return;  // the view already points at the graph's receiver array
  const int64_t nt = t.n1 - t.n0, e0 = E.row_ptr_h[size_t(t.n0)];
  E.tile_rcv.ensure_exact(size_t(std::max<int64_t>(E.tile_max_edges, 1)));
  if (nt) k_tile_rcv<<<nblocks(nt, 128), 128, 0, E.stream>>>(nt, E.g.row_ptr.p + t.n0, t.n0, e0, E.tile_rcv.p);
  E.gv.receiver.p = E.tile_rcv.p - e0;  // indexed by the global edge id
}
void ensure_receiver(CudaEngineImpl& E) {
  DGraph& g = E.g;
  if (g.has_receiver) return;
  g.receiver.ensure(size_t(std::max<int64_t>(g.E, 1)));
  if (g.N) k_expand_rows<<<nblocks(g.N, 128), 128, 0, E.stream>>>(g.N, g.row_ptr.p, g.receiver.p);
  g.has_receiver = true;
}

// the sender transpose of a device-built graph: internal edge ids stable by sender, as build_graph_host (#30)
void ensure_transpose(CudaEngineImpl& E) {
  DGraph& g = E.g;
  if (g.has_transpose) return;
  const int64_t Ne = g.E;
  DBuf<int32_t> iota, keys;
  iota.ensure(size_t(std::max<int64_t>(Ne, 1)));
  keys.ensure(size_t(std::max<int64_t>(Ne, 1)));
  if (Ne) k_iota32<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, iota.p);
  g.send_edges32.ensure(size_t(Ne));
  sort_pairs(E.stream, Ne, g.N - 1, g.sender.p, keys.p, iota.p, g.send_edges32.p);
  key_offsets(E.stream, Ne, g.sender.p, g.N, g.send_ptr);
  CK(cudaStreamSynchronize(E.stream));  // scratch freed on return
  g.has_transpose = true;
}
// per-system edge lists of a device-built graph (internal edge ids stable by the receiver's system) (#30)
void ensure_sys_edges(CudaEngineImpl& E) {
  DGraph& g = E.g;
  if (g.has_sys_edges) return;
  const int64_t Ne = g.E;
  DBuf<int32_t> iota, keys, out;
  iota.ensure(size_t(std::max<int64_t>(Ne, 1)));
  keys.ensure(size_t(std::max<int64_t>(Ne, 1)));
  out.ensure(size_t(std::max<int64_t>(Ne, 1)));
  if (Ne) {
    k_iota32<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, iota.p);
    k_gather32<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, g.receiver.p, g.system.p, keys.p);
  }
  g.sys_edges.ensure(size_t(Ne));
  sort_pairs(E.stream, Ne, g.S - 1, keys.p, out.p, iota.p, g.sys_edges.p);
  key_offsets(E.stream, Ne, keys.p, g.S, g.sys_edge_ptr);
  CK(cudaStreamSynchronize(E.stream));
  g.has_sys_edges = true;
}

void CudaEngineImpl::build_tiles() {
  const int64_t NA = tile_cover();  // the owned rows only when the ghosts are skipped (#40)
  if (tile_key[0] == version && tile_key[1] == active_tile_rows && tile_key[2] == int64_t(lazy_lists) &&
      tile_key[3] == NA && !tiles.empty())
    return;
  tiles.clear();
  tile_max_edges = 0;
  const int64_t R = active_tile_rows, T = (NA + R - 1) / R, Ne = g.E;
  std::vector<int64_t> seg(size_t(T + 1));
  for (int64_t t = 0; t < T; ++t) {
    seg[size_t(t)] = row_ptr_h[size_t(t * R)];
    tile_max_edges = std::max(tile_max_edges, row_ptr_h[size_t(std::min(NA, (t + 1) * R))] - seg[size_t(t)]);
  }
  seg[size_t(T)] = Ne;
  if (lazy_lists) {  // only the ranges; each tile's lists are built when needed (tile_lists)
    t_snodes = DBuf<int32_t>();
    t_sedges = DBuf<int32_t>();
    t_sptr = DBuf<int64_t>();
    for (int64_t t = 0; t < T; ++t) tiles.push_back({t * R, std::min(NA, (t + 1) * R), 0, 0, 0});
    tile_key[0] = version;
    tile_key[1] = active_tile_rows;
    tile_key[2] = 1;
    tile_key[3] = NA;
    return;
  }
  build_sender_lists(R, seg, tiles, t_snodes, t_sptr, t_sedges, NA);
  tile_key[0] = version;
  tile_key[1] = active_tile_rows;
  tile_key[2] = 0;
  tile_key[3] = NA;
}

// Receiver blocks of R rows: each block's edges stable-sorted by sender, its senders and where their edges start
// (CUB segmented sort on the device; the order build_tiles and tile_lists give). seg: each block's first edge.
void CudaEngineImpl::build_sender_lists(int64_t R, const std::vector<int64_t>& seg, std::vector<Tile>& out,
                                        DBuf<int32_t>& snodes, DBuf<int64_t>& sptr, DBuf<int32_t>& sedges,
                                        int64_t rows) {
  if (rows < 0) rows = g.N;
  const int64_t T = int64_t(seg.size()) - 1, Ne = g.E;
  out.clear();
  DBuf<int64_t> dseg, idx, off;
  dseg.upload(seg);
  // each tile's edges (a contiguous range) stable-sorted by sender: a fixed summation order per sender
  DBuf<int32_t> iota, keys, flag;
  iota.ensure(size_t(std::max<int64_t>(Ne, 1)));
  keys.ensure(size_t(std::max<int64_t>(Ne, 1)));
  sedges.ensure(size_t(std::max<int64_t>(Ne, 1)));
  if (Ne) {
    k_iota32<<<nblocks(Ne, 256), 256, 0, stream>>>(Ne, iota.p);
    size_t tb = 0;
    CK(cub::DeviceSegmentedRadixSort::SortPairs(nullptr, tb, g.sender.p, keys.p, iota.p, sedges.p, int(Ne), int(T),
                                                dseg.p, dseg.p + 1, 0, key_bits(g.N - 1), stream));
    DBuf<char> tmp;
    tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceSegmentedRadixSort::SortPairs(tmp.p, tb, g.sender.p, keys.p, iota.p, sedges.p, int(Ne), int(T),
                                                dseg.p, dseg.p + 1, 0, key_bits(g.N - 1), stream));
  }
  // runs of equal sender within a tile: the tile's senders and where their edges start
  flag.ensure(size_t(Ne + 1));
  k_run_flags<<<nblocks(Ne + 1, 256), 256, 0, stream>>>(Ne, keys.p, flag.p);
  k_mark<<<nblocks(T, 256), 256, 0, stream>>>(T, dseg.p, Ne, flag.p);
  idx.ensure(size_t(Ne + 1));
  {
    size_t tb = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, flag.p, idx.p, int(Ne + 1), stream));
    DBuf<char> tmp;
    tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceScan::ExclusiveSum(tmp.p, tb, flag.p, idx.p, int(Ne + 1), stream));
  }
  off.ensure(size_t(T + 1));
  k_gather64<<<nblocks(T + 1, 256), 256, 0, stream>>>(T + 1, dseg.p, idx.p, off.p);
  std::vector<int64_t> off_h(size_t(T + 1));
  CK(cudaMemcpyAsync(off_h.data(), off.p, off_h.size() * 8, cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));
  const int64_t U = off_h[size_t(T)];
  snodes.ensure(size_t(std::max<int64_t>(U, 1)));
  sptr.ensure(size_t(U + 1));
  if (Ne) k_runs<<<nblocks(Ne, 256), 256, 0, stream>>>(Ne, flag.p, idx.p, keys.p, snodes.p, sptr.p);
  CK(cudaMemcpyAsync(sptr.p + U, &seg[size_t(T)], 8, cudaMemcpyHostToDevice, stream));
  CK(cudaStreamSynchronize(stream));  // seg is a host temporary
  for (int64_t t = 0; t < T; ++t) {
    const int64_t n0 = t * R, n1 = std::min(rows, n0 + R);
    out.push_back({n0, n1, off_h[size_t(t)], off_h[size_t(t + 1)] - off_h[size_t(t)], off_h[size_t(t)]});
  }
}

static __global__ void k_iota32_from(int64_t n, int64_t base, int32_t* o) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) o[i] = int32_t(base + i);
}
static __global__ void k_set64(int64_t* p, int64_t v) { *p = v; }

// Edge regeneration (#35). The neighbour search emits, for each sender i (one warp), its neighbours lane by lane
// in bin-offset order; the graph keeps them stable-sorted by receiver. A receiver j's edges are rebuilt from j's
// own neighbourhood: the pair test is symmetric, and each candidate i is tested exactly as i's warp tested it
// (mirrored bin wrap, nl_pair_r2), then keyed by (i, lane, offset) as i's warp emitted it.
template <bool WRITE>
static __device__ int64_t regen_lane(int64_t j, int lane, const NlSys& T, int64_t bin_j, const int32_t* __restrict__ wrap,
                                     const double* __restrict__ xw, const int64_t* __restrict__ order,
                                     const int64_t* __restrict__ bin_start, double rc2, bool self_inter, int64_t out,
                                     unsigned long long* key, int32_t* val, int32_t* osnd, int32_t* osh) {
  const int n0 = T.n[0], n1 = T.n[1], n2 = T.n[2];
  int64_t lb = bin_j - T.bin_off;
  const int b2 = int(lb % n2);
  lb /= n2;
  const int b1 = int(lb % n1);
  const int b0 = int(lb / n1);
  const int w0 = 2 * T.reach[0] + 1, w1 = 2 * T.reach[1] + 1, w2 = 2 * T.reach[2] + 1;
  const int64_t n_off = int64_t(w0) * w1 * w2;
  int64_t cnt = 0;
  for (int64_t o = lane; o < n_off; o += 32) {
    const int dc = int(o % w2) - T.reach[2];
    const int64_t rest = o / w2;
    const int db = int(rest % w1) - T.reach[1];
    const int da = int(rest / w1) - T.reach[0];
    int q0 = 0, q1 = 0, q2 = 0, l0 = b0 + da, l1 = b1 + db, l2 = b2 + dc;
    if (T.periodic[0]) {
      q0 = l0 >= 0 ? l0 / n0 : -((-l0 + n0 - 1) / n0);
      l0 -= q0 * n0;
    } else if (l0 < 0 || l0 >= n0) {
      continue;
    }
    if (T.periodic[1]) {
      q1 = l1 >= 0 ? l1 / n1 : -((-l1 + n1 - 1) / n1);
      l1 -= q1 * n1;
    } else if (l1 < 0 || l1 >= n1) {
      continue;
    }
    if (T.periodic[2]) {
      q2 = l2 >= 0 ? l2 / n2 : -((-l2 + n2 - 1) / n2);
      l2 -= q2 * n2;
    } else if (l2 < 0 || l2 >= n2) {
      continue;
    }
    // seen from the sender i: offset -(da, db, dc), wrap -(q0, q1, q2)
    const int64_t o_i = (int64_t(-da + T.reach[0]) * w1 + (-db + T.reach[1])) * w2 + (-dc + T.reach[2]);
    const int64_t cell_id = T.bin_off + (int64_t(l0) * n1 + l1) * n2 + l2;
    for (int64_t t = bin_start[cell_id]; t < bin_start[cell_id + 1]; ++t) {
      const int64_t i = order[t];
      if (!(nl_pair_r2(T, -q0, -q1, -q2, xw + 3 * j, xw + 3 * i) < rc2)) continue;
      if (j == i && q0 == 0 && q1 == 0 && q2 == 0 && !self_inter) continue;
      if (WRITE) {
        const int64_t k = out + cnt;
        key[k] = ((unsigned long long)i << 21) | ((unsigned long long)(o_i & 31) << 16) | (unsigned long long)(o_i >> 5);
        val[k] = int32_t(k);
        osnd[k] = int32_t(i);
        osh[3 * k] = -q0 - wrap[3 * j] + wrap[3 * i];
        osh[3 * k + 1] = -q1 - wrap[3 * j + 1] + wrap[3 * i + 1];
        osh[3 * k + 2] = -q2 - wrap[3 * j + 2] + wrap[3 * i + 2];
      }
      ++cnt;
    }
  }
  return cnt;
}
// one warp per receiver of the tile: its edges, unsorted, into its slots of the tile (row_ptr - e0)
static __global__ void k_regen_edges(int64_t n0, int64_t nt, const int64_t* __restrict__ row_ptr, int64_t e0,
                                     const int64_t* __restrict__ node_perm, const int64_t* __restrict__ sys,
                                     const NlSys* __restrict__ tab, const int64_t* __restrict__ bin_id,
                                     const int32_t* __restrict__ wrap, const double* __restrict__ xw,
                                     const int64_t* __restrict__ order, const int64_t* __restrict__ bin_start, double rc2,
                                     bool self_inter, unsigned long long* key, int32_t* val, int32_t* osnd, int32_t* osh,
                                     int* err) {
  const int lane = threadIdx.x & 31;
  const int64_t r = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (r >= nt) return;
  const int64_t n = n0 + r, j = node_perm[n];
  if (row_ptr[n + 1] == row_ptr[n]) return;  // no edges to rebuild (also a domain's ghost rows, #38)
  const NlSys& T = tab[sys[j]];
  const int64_t mine = regen_lane<false>(j, lane, T, bin_id[j], wrap, xw, order, bin_start, rc2, self_inter, 0,
                                         key, val, osnd, osh);
  int64_t inclusive = mine;
  for (int d = 1; d < 32; d <<= 1) {
    const int64_t up = __shfl_up_sync(0xffffffffu, inclusive, d);
    if (lane >= d) inclusive += up;
  }
  const int64_t total = __shfl_sync(0xffffffffu, inclusive, 31);
  if (total != row_ptr[n + 1] - row_ptr[n]) {  // not the graph the cell list built
    if (lane == 0) atomicOr(err, 32);
    return;
  }
  regen_lane<true>(j, lane, T, bin_id[j], wrap, xw, order, bin_start, rc2, self_inter, row_ptr[n] - e0 + inclusive - mine,
                   key, val, osnd, osh);
}
// Faster path (receivers with up to kRegenWarp edges): one warp per receiver appends its edges to shared memory
// in any order (one scan, a shared counter), bitonic-sorts them by key there and writes the tile slots directly.
// Keys are unique per receiver, so the result does not depend on the order of the appends.
constexpr int kRegenWarp = 256;
static __global__ void k_regen_warp(int64_t n0, int64_t nt, const int64_t* __restrict__ row_ptr, int64_t e0,
                                    const int64_t* __restrict__ node_perm, const int64_t* __restrict__ sys,
                                    const NlSys* __restrict__ tab, const int64_t* __restrict__ bin_id,
                                    const int32_t* __restrict__ wrap, const double* __restrict__ xw,
                                    const int64_t* __restrict__ order, const int64_t* __restrict__ bin_start, double rc2,
                                    bool self_inter, const int32_t* __restrict__ inv, int32_t* snd_out, int32_t* sh_out,
                                    int* err) {
  __shared__ unsigned long long skey[4][kRegenWarp];
  __shared__ int32_t ssnd[4][kRegenWarp], ssh[4][kRegenWarp][3];
  __shared__ int16_t sidx[4][kRegenWarp];
  __shared__ int scnt[4];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int64_t r = int64_t(blockIdx.x) * 4 + w;
  if (r >= nt) return;
  const int64_t n = n0 + r, j = node_perm[n], L = row_ptr[n + 1] - row_ptr[n];
  if (L == 0) return;  // no edges to rebuild (also a domain's ghost rows, #38)
  if (lane == 0) scnt[w] = 0;
  __syncwarp();
  const NlSys& T = tab[sys[j]];
  const int nb0 = T.n[0], nb1 = T.n[1], nb2 = T.n[2];
  int64_t lb = bin_id[j] - T.bin_off;
  const int b2 = int(lb % nb2);
  lb /= nb2;
  const int b1 = int(lb % nb1);
  const int b0 = int(lb / nb1);
  const int w0 = 2 * T.reach[0] + 1, w1 = 2 * T.reach[1] + 1, w2 = 2 * T.reach[2] + 1;
  const int64_t n_off = int64_t(w0) * w1 * w2;
  for (int64_t o = lane; o < n_off; o += 32) {
    const int dc = int(o % w2) - T.reach[2];
    const int64_t rest = o / w2;
    const int db = int(rest % w1) - T.reach[1];
    const int da = int(rest / w1) - T.reach[0];
    int q0 = 0, q1 = 0, q2 = 0, l0 = b0 + da, l1 = b1 + db, l2 = b2 + dc;
    if (T.periodic[0]) {
      q0 = l0 >= 0 ? l0 / nb0 : -((-l0 + nb0 - 1) / nb0);
      l0 -= q0 * nb0;
    } else if (l0 < 0 || l0 >= nb0) {
      continue;
    }
    if (T.periodic[1]) {
      q1 = l1 >= 0 ? l1 / nb1 : -((-l1 + nb1 - 1) / nb1);
      l1 -= q1 * nb1;
    } else if (l1 < 0 || l1 >= nb1) {
      continue;
    }
    if (T.periodic[2]) {
      q2 = l2 >= 0 ? l2 / nb2 : -((-l2 + nb2 - 1) / nb2);
      l2 -= q2 * nb2;
    } else if (l2 < 0 || l2 >= nb2) {
      continue;
    }
    const int64_t o_i = (int64_t(-da + T.reach[0]) * w1 + (-db + T.reach[1])) * w2 + (-dc + T.reach[2]);
    const int64_t cell_id = T.bin_off + (int64_t(l0) * nb1 + l1) * nb2 + l2;
    for (int64_t t = bin_start[cell_id]; t < bin_start[cell_id + 1]; ++t) {
      const int64_t i = order[t];
      if (!(nl_pair_r2(T, -q0, -q1, -q2, xw + 3 * j, xw + 3 * i) < rc2)) continue;
      if (j == i && q0 == 0 && q1 == 0 && q2 == 0 && !self_inter) continue;
      const int k = atomicAdd(&scnt[w], 1);
      if (k < kRegenWarp) {
        skey[w][k] = ((unsigned long long)i << 21) | ((unsigned long long)(o_i & 31) << 16) | (unsigned long long)(o_i >> 5);
        ssnd[w][k] = int32_t(i);
        ssh[w][k][0] = -q0 - wrap[3 * j] + wrap[3 * i];
        ssh[w][k][1] = -q1 - wrap[3 * j + 1] + wrap[3 * i + 1];
        ssh[w][k][2] = -q2 - wrap[3 * j + 2] + wrap[3 * i + 2];
      }
    }
  }
  __syncwarp();
  if (scnt[w] != L) {  // not the graph the cell list built
    if (lane == 0) atomicOr(err, 32);
    return;
  }
  int P = 1;
  while (P < L) P <<= 1;
  for (int k = lane; k < P; k += 32) {
    if (k >= L) skey[w][k] = ~0ull;
    sidx[w][k] = int16_t(k);
  }
  __syncwarp();
  for (int size = 2; size <= P; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int k = lane; k < P; k += 32) {
        const int partner = k ^ stride;
        if (partner > k) {
          const bool up = (k & size) == 0;
          const unsigned long long a = skey[w][k], b = skey[w][partner];
          if ((a > b) == up) {
            skey[w][k] = b;
            skey[w][partner] = a;
            const int16_t ti = sidx[w][k];
            sidx[w][k] = sidx[w][partner];
            sidx[w][partner] = ti;
          }
        }
      }
      __syncwarp();
    }
  const int64_t base = row_ptr[n] - e0;
  for (int k = lane; k < L; k += 32) {
    const int q = sidx[w][k];
    snd_out[base + k] = inv[ssnd[w][q]];
    for (int c = 0; c < 3; ++c) sh_out[3 * (base + k) + c] = ssh[w][q][c];
  }
}
static __global__ void k_regen_seg(int64_t nt, const int64_t* __restrict__ row_ptr, int64_t n0, int64_t e0, int64_t* seg) {
  const int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r <= nt) seg[r] = row_ptr[n0 + r] - e0;
}
static __global__ void k_regen_gather(int64_t ne, const int32_t* __restrict__ src, const int32_t* __restrict__ osnd,
                                      const int32_t* __restrict__ osh, const int32_t* __restrict__ inv, int32_t* snd,
                                      int32_t* sh) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= ne) return;
  const int32_t q = src[k];
  snd[k] = inv[osnd[q]];
  for (int c = 0; c < 3; ++c) sh[3 * k + c] = osh[3 * q + c];
}
static __global__ void k_inv_perm(int64_t N, const int64_t* __restrict__ perm, int32_t* inv) {
  const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < N) inv[perm[n]] = int32_t(n);
}
// TM_REGEN_CHECK: a tile's regenerated senders and shifts against the stored graph
static __global__ void k_regen_cmp(int64_t ne, int64_t e0, const int32_t* __restrict__ snd, const int32_t* __restrict__ sh,
                                   const int32_t* __restrict__ gs, const uint8_t* __restrict__ isp,
                                   const int8_t* __restrict__ is8, const int32_t* __restrict__ is32,
                                   unsigned long long* bad) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= ne) return;
  const int64_t e = e0 + k;
  int s[3];
  if (isp) {
    const int c = isp[e];
    s[0] = c / 9 - 1; s[1] = (c / 3) % 3 - 1; s[2] = c % 3 - 1;
  } else {
    for (int a = 0; a < 3; ++a) s[a] = is8 ? int(is8[3 * e + a]) : is32[3 * e + a];
  }
  if (snd[k] != gs[e] || sh[3 * k] != s[0] || sh[3 * k + 1] != s[1] || sh[3 * k + 2] != s[2]) atomicAdd(bad, 1ull);
}


// halo rows (#38): row k of the packed buffer is node idx[k] of a NodeFeat/Node value (blocks of `dim` columns at
// N * off; up to 8 blocks; `width` = sum of dims), columns q0 .. q0 + cw of the row (#39: the exchange runs in column
// chunks that fit the buffers)
struct HaloBlocks {
  int nb;
  int64_t off[8], dim[8], cum[8];
};
static __global__ void k_halo_pack(int64_t rows, const int32_t* __restrict__ idx, int64_t N, HaloBlocks B,
                                   int64_t q0, int64_t cw, const fp* __restrict__ src, fp* dst, bool zero_src) {
  const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= rows * cw) return;
  const int64_t k = g / cw, q = q0 + g - k * cw;
  int b = 0;
  while (b + 1 < B.nb && q >= B.cum[b + 1]) ++b;
  const int64_t at = N * B.off[b] + int64_t(idx[k]) * B.dim[b] + (q - B.cum[b]);
  dst[g] = src[at];
  if (zero_src) const_cast<fp*>(src)[at] = fp(0);
}
static __global__ void k_halo_unpack(int64_t rows, const int32_t* __restrict__ idx, int64_t N, HaloBlocks B,
                                     int64_t q0, int64_t cw, const fp* __restrict__ src, fp* dst, bool add) {
  const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= rows * cw) return;
  const int64_t k = g / cw, q = q0 + g - k * cw;
  int b = 0;
  while (b + 1 < B.nb && q >= B.cum[b + 1]) ++b;
  const int64_t at = N * B.off[b] + int64_t(idx[k]) * B.dim[b] + (q - B.cum[b]);
  dst[at] = add ? dst[at] + src[g] : src[g];
}
static __global__ void k_fill_owned(int64_t n, fp v, fp* y, const uint8_t* __restrict__ ghost) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = ghost[i] ? fp(0) : v;
}
static __global__ void k_mark_ghost(int64_t n, const int32_t* __restrict__ idx, uint8_t* flag) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) flag[idx[i]] = 1;
}
static __global__ void k_map_local(int64_t n, const int32_t* __restrict__ inv, int32_t* idx) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) idx[i] = inv[idx[i]];
}

static std::vector<int> sender_reads(const COp& op) {  // node values an op reads at its edges' senders
  if (op.tag == "conv") return {op.in[0]};
  if (op.tag == "edge_mlp") return {op.in[1]};
  return {};
}
std::vector<int> CudaEngineImpl::halo_values(int op, bool any) const {
  std::vector<int> out;
  if (!any && !halo.on) return out;
  const std::vector<int> mine = sender_reads(*ops[size_t(op)]);
  if (mine.empty()) return out;
  bool layer = false;  // a conv before: the values are made from neighbours' features
  for (int j = 0; j < op; ++j) layer = layer || ops[size_t(j)]->tag == "conv";
  if (!layer) return out;
  for (int v : mine) {
    bool first = true;  // exchanged once, before its first reader at senders (gradients back after its backward)
    for (int j = 0; j < op && first; ++j)
      for (int u : sender_reads(*ops[size_t(j)])) first = first && u != v;
    if (first && std::find(out.begin(), out.end(), v) == out.end()) out.push_back(v);
  }
  return out;
}

void CudaEngineImpl::halo_exchange(int v, bool reverse) {
  const DValue& d = values[size_t(v)];
  HaloBlocks B{};
  int64_t width = 0;
  if (d.kind == Kind::NodeFeat) {
    B.nb = int(d.ir.b.size());
    if (B.nb > 8) throw std::runtime_error("halo exchange supports up to 8 irreps blocks");
    for (int k = 0; k < B.nb; ++k) {
      B.off[k] = d.ir.b[size_t(k)].off;
      B.dim[k] = d.ir.block_dim(k);
      B.cum[k] = width;
      width += B.dim[k];
    }
  } else {
    B.nb = 1;
    B.off[0] = 0;
    B.dim[0] = B.cum[0] = 0;
    B.dim[0] = d.cols;
    width = d.cols;
  }
  const int64_t ns = halo.send_off.back(), nr = halo.recv_off.back(), rows_max = std::max<int64_t>({ns, nr, 1});
  if (rows_max > halo.cap) throw std::runtime_error("halo buffers are too small for one column of this exchange");
  const int64_t chunk = std::min(width, halo.cap / rows_max);  // columns per exchange (the callback gets this width)
  const int64_t N = g.N;
  for (int64_t q0 = 0; q0 < width; q0 += chunk) {
    const int64_t cw = std::min(chunk, width - q0);
    if (!reverse) {  // owned rows to the ranks that hold them as ghosts; ghost rows from their owners
      if (ns) k_halo_pack<<<nblocks(ns * cw, 256), 256, 0, stream>>>(ns, halo.send_idx.p, N, B, q0, cw, d.data.p,
                                                                     halo.sendbuf, false);
      CK(cudaStreamSynchronize(stream));
      halo.cb(0, cw);
      if (nr) k_halo_unpack<<<nblocks(nr * cw, 256), 256, 0, stream>>>(nr, halo.recv_idx.p, N, B, q0, cw,
                                                                       halo.recvbuf, d.data.p, false);
    } else {  // ghost rows' gradients back to their owners, added in peer order (a row can be a ghost on several)
      if (nr) k_halo_pack<<<nblocks(nr * cw, 256), 256, 0, stream>>>(nr, halo.recv_idx.p, N, B, q0, cw, d.grad.p,
                                                                     halo.sendbuf, true);
      CK(cudaStreamSynchronize(stream));
      halo.cb(1, cw);
      for (size_t r = 0; r + 1 < halo.send_off.size(); ++r) {
        const int64_t a = halo.send_off[r], rows = halo.send_off[r + 1] - a;
        if (rows)
          k_halo_unpack<<<nblocks(rows * cw, 256), 256, 0, stream>>>(rows, halo.send_idx.p + a, N, B, q0, cw,
                                                                      halo.recvbuf + a * cw, d.grad.p, true);
      }
    }
  }
}
void CudaEngineImpl::tile_edges(const Tile& t) {
  if (!regen_active) return;
  const int64_t n0 = t.n0, nt = t.n1 - t.n0, e0 = row_ptr_h[size_t(n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
  const size_t cap = size_t(std::max<int64_t>(tile_max_edges, 1));
  tile_snd.ensure(cap);
  tile_sh.ensure(3 * cap);
  int64_t maxdeg = 0;  // host row_ptr: the warp path holds a receiver's edges in shared memory
  for (int64_t n = n0; n < t.n1; ++n) maxdeg = std::max(maxdeg, row_ptr_h[size_t(n + 1)] - row_ptr_h[size_t(n)]);
  if (maxdeg <= kRegenWarp) {
    if (nt)
      k_regen_warp<<<nblocks(nt, 4), 128, 0, stream>>>(n0, nt, g.row_ptr.p, e0, g.node_perm.p, cl_sys.p,
                                                        reinterpret_cast<const NlSys*>(cl_tab.p), cl_bin.p, cl_wrap.p,
                                                        cl_xw.p, cl_order.p, cl_bstart.p, cl_cut * cl_cut, cl_self,
                                                        cl_inv.p, tile_snd.p, tile_sh.p, geometry_error.p);
    gv.sender.p = tile_snd.p - e0;
    return;
  }
  rg_key.ensure(cap);
  rg_key2.ensure(cap);
  rg_val.ensure(cap);
  rg_val2.ensure(cap);
  rg_snd.ensure(cap);
  rg_sh.ensure(3 * cap);
  rg_seg.ensure(size_t(std::max<int64_t>(active_tile_rows, 1) + 1));
  if (nt) {
    k_regen_edges<<<nblocks(nt, 4), 128, 0, stream>>>(n0, nt, g.row_ptr.p, e0, g.node_perm.p, cl_sys.p,
                                                       reinterpret_cast<const NlSys*>(cl_tab.p), cl_bin.p, cl_wrap.p,
                                                       cl_xw.p, cl_order.p, cl_bstart.p, cl_cut * cl_cut, cl_self,
                                                       rg_key.p, rg_val.p, rg_snd.p, rg_sh.p, geometry_error.p);
    k_regen_seg<<<nblocks(nt + 1, 256), 256, 0, stream>>>(nt, g.row_ptr.p, n0, e0, rg_seg.p);
  }
  if (ne) {
    size_t tb = 0;
    const int bits = 21 + key_bits(g.N);
    CK(cub::DeviceSegmentedRadixSort::SortPairs(nullptr, tb, rg_key.p, rg_key2.p, rg_val.p, rg_val2.p, int(ne), int(nt),
                                                rg_seg.p, rg_seg.p + 1, 0, bits, stream));
    rg_tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceSegmentedRadixSort::SortPairs(rg_tmp.p, tb, rg_key.p, rg_key2.p, rg_val.p, rg_val2.p, int(ne), int(nt),
                                                rg_seg.p, rg_seg.p + 1, 0, bits, stream));
    k_regen_gather<<<nblocks(ne, 256), 256, 0, stream>>>(ne, rg_val2.p, rg_snd.p, rg_sh.p, cl_inv.p, tile_snd.p, tile_sh.p);
  }
  gv.sender.p = tile_snd.p - e0;  // kernels index senders by the global edge id
}

void CudaEngineImpl::check_regen() {
  DBuf<unsigned long long> bad;
  bad.ensure(1);
  CK(cudaMemsetAsync(bad.p, 0, 8, stream));
  geometry_error.ensure(1);
  CK(cudaMemsetAsync(geometry_error.p, 0, sizeof(int), stream));
  for (const Tile& t : tiles) {
    const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
    tile_edges(t);
    if (ne)
      k_regen_cmp<<<nblocks(ne, 256), 256, 0, stream>>>(ne, e0, tile_snd.p, tile_sh.p, g.sender.p, g.ishp.p, g.ish8.p,
                                                        g.ish32.p, bad.p);
  }
  unsigned long long nbad = 0;
  int err = 0;
  CK(cudaMemcpyAsync(&nbad, bad.p, 8, cudaMemcpyDeviceToHost, stream));
  CK(cudaMemcpyAsync(&err, geometry_error.p, 4, cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));
  full_view();
  if (nbad || (err & 32))
    throw std::runtime_error("regenerated edges differ from the stored graph in " + std::to_string(nbad) + " edges");
  if (env_flag("TM_DEBUG")) fprintf(stderr, "regen: all %zu tiles match the stored graph\n", tiles.size());
}

// One tile's edges stable-sorted by sender (the same order build_tiles gives), its senders and where their
// edges start, in tile-sized buffers; costs a sort and one host sync per tile and pass (#35).
void CudaEngineImpl::tile_lists(const Tile& t) {
  if (!lazy_lists) return;
  const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
  const size_t cap = size_t(std::max<int64_t>(tile_max_edges, 1));
  lz_keys.ensure(cap);
  lz_vals.ensure(cap);
  ts_sedges.ensure(cap);
  ts_snodes.ensure(cap);
  lz_flag.ensure(cap + 1);
  lz_idx.ensure(cap + 1);
  ts_sptr.ensure(cap + 1);
  if (ne) {
    k_iota32_from<<<nblocks(ne, 256), 256, 0, stream>>>(ne, e0, lz_vals.p);
    size_t tb = 0;
    CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, gv.sender.p + e0, lz_keys.p, lz_vals.p, ts_sedges.p, int(ne), 0,
                                       key_bits(g.N - 1), stream));
    lz_tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceRadixSort::SortPairs(lz_tmp.p, tb, gv.sender.p + e0, lz_keys.p, lz_vals.p, ts_sedges.p, int(ne), 0,
                                       key_bits(g.N - 1), stream));
  }
  k_run_flags<<<nblocks(ne + 1, 256), 256, 0, stream>>>(ne, lz_keys.p, lz_flag.p);
  {
    size_t tb = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, lz_flag.p, lz_idx.p, int(ne + 1), stream));
    lz_tmp.ensure(std::max<size_t>(tb, 1));
    CK(cub::DeviceScan::ExclusiveSum(lz_tmp.p, tb, lz_flag.p, lz_idx.p, int(ne + 1), stream));
  }
  int64_t U = 0;
  CK(cudaMemcpyAsync(&U, lz_idx.p + ne, 8, cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));
  if (ne) k_runs<<<nblocks(ne, 256), 256, 0, stream>>>(ne, lz_flag.p, lz_idx.p, lz_keys.p, ts_snodes.p, ts_sptr.p);
  k_set64<<<1, 1, 0, stream>>>(ts_sptr.p + U, ne);
  gv.snodes.p = ts_snodes.p;
  gv.send_ptr.p = ts_sptr.p;
  gv.send_edges32.p = ts_sedges.p;
  gv.n_snd = U;
}

void CudaEngineImpl::tile_geom(const Tile& t, bool bwd) {
  const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
  if (ne)
    k_geom_tile<<<nblocks(ne, 128), 128, 0, stream>>>(e0, ne, cur_pos, cur_shifts, cur_ishifts, cur_cells,
                                                      g.system.p,
                                                      g.internal_shifts && !regen_active ? g.ishp.p : nullptr,
                                                      g.internal_shifts && !regen_active ? g.ish8.p : nullptr,
                                                      regen_active ? tile_sh.p - 3 * e0
                                                                   : g.internal_shifts ? g.ish32.p : nullptr,
                                                      t.n0, t.n1 - t.n0,
                                                      g.row_ptr.p, g.node_perm.p, g.edge_perm.p,
                                                      gv.sender.p, g.receiver.p, tile_vec.p, tile_r.p,
                                                      geometry_error.p);
  gv.r.p = tile_r.p - e0;  // kernels index r by the global edge id
  if (bwd) {
    if (ne) CK(cudaMemsetAsync(tile_gr.p, 0, size_t(ne) * sizeof(fp), stream));
    values[size_t(r_id)].grad.p = tile_gr.p - e0;
  }
}

void CudaEngineImpl::tile_sph(const Tile& t, bool bwd) {
  const int64_t e0 = row_ptr_h[size_t(t.n0)], ne = row_ptr_h[size_t(t.n1)] - e0;
  const int nY = int(values[size_t(Y_id)].cols);
  const double* vec = geo_tiled ? tile_vec.p - 3 * e0 : g.vec.p;
  const double* rr = geo_tiled ? tile_r.p - e0 : g.r.p;
  if (ne) k_sph_edges<<<nblocks(ne, 128), 128, 0, stream>>>(e0, ne, vec, rr, tile_y.p, sh_lmax, nY);
  // kernels index Y and dE/dY by the global edge id: shift the base so edge e0 is row 0
  values[size_t(Y_id)].data.p = tile_y.p - e0 * nY;
  if (bwd) {
    if (ne) CK(cudaMemsetAsync(tile_gy.p, 0, size_t(ne * nY) * sizeof(fp), stream));
    values[size_t(Y_id)].grad.p = tile_gy.p - e0 * nY;
  }
}

std::map<std::string, int64_t> TM_ENGINE::memory_report() const {
  const auto& E = *impl;
  std::map<std::string, int64_t> m;
  auto bytes = [](const auto& buf) { return int64_t(buf.n * sizeof(*buf.p)); };
  std::vector<std::string> producer(E.values.size());
  if (producer.size() > 1) producer[0] = "sph", producer[1] = "r";
  for (const auto& op : E.ops)
    if (op->out >= 0 && size_t(op->out) < producer.size()) producer[size_t(op->out)] = op->tag;
  // per value: the size of its data and gradient; node_values: what is allocated, i.e. the planned arena
  // (whose buffers overlap by lifetime, #22) plus any node value in its own buffer
  m["node_values"] = bytes(E.arena);
  m["node_arena_used"] = E.arena_used * int64_t(sizeof(fp));
  for (size_t i = 0; i < E.values.size(); ++i) {
    const DValue& v = E.values[i];
    const int64_t b = bytes(v.data) + bytes(v.grad);
    const int64_t owned = bytes(v.data.own) + bytes(v.grad.own);
    m[v.kind == Kind::Edge ? "edge_values" : "node_values"] += v.kind == Kind::Edge ? b : owned;
    if (b) m["value " + std::to_string(i) + " " + producer[i]] = b;
  }
  const DGraph& g = E.g;
  m["n_nodes"] = g.N;
  m["n_edges"] = g.E;
  m["graph_shifts"] = bytes(g.ishp) + bytes(g.ish8) + bytes(g.ish32);
  m["cell_list"] = bytes(E.cl_pos) + bytes(E.cl_xw) + bytes(E.cl_sys) + bytes(E.cl_bin) + bytes(E.cl_order) +
                   bytes(E.cl_bstart) + bytes(E.cl_wrap) + bytes(E.cl_inv) + bytes(E.cl_tab) + bytes(E.rg_key) +
                   bytes(E.rg_key2) + bytes(E.rg_val) + bytes(E.rg_val2) + bytes(E.rg_snd) + bytes(E.rg_sh) +
                   bytes(E.tile_snd) + bytes(E.tile_sh) + bytes(E.rg_seg) + bytes(E.rg_tmp);
  m["graph"] = bytes(g.species) + bytes(g.system) + bytes(g.sender) + bytes(g.receiver) +
               bytes(g.send_edges32) + bytes(g.row_ptr) + bytes(g.send_ptr) + bytes(g.node_perm) +
               bytes(g.edge_perm) + bytes(g.sys_node_ptr) + bytes(g.sys_edge_ptr) + bytes(g.sys_nodes) +
               bytes(g.sys_edges);
  m["edge_geometry"] = bytes(g.vec) + bytes(g.r) + bytes(E.g_vec);
  m["outputs"] = bytes(E.final_node_energy) + bytes(E.vir_part) + bytes(E.geometry_error);
  m["graph_replay_staging"] = bytes(E.st_pos) + bytes(E.st_shift) + bytes(E.st_cells) + bytes(E.st_en) + bytes(E.st_fo) +
                              bytes(E.st_vi) + bytes(E.st_ne);
  for (const auto& kv : E.st_in) m["graph_replay_staging"] += bytes(kv.second);
  int64_t ws = 0;
  for (const auto& op : E.ops) ws += int64_t(op->workspace_bytes());
  m["op_workspaces"] = ws;
  m["radial_exact_scratch"] = bytes(E.rex_scratch);
  m["tile_arena"] = bytes(E.tile_arena);
  m["tile_lists"] = bytes(E.t_snodes) + bytes(E.t_sedges) + bytes(E.t_sptr) + bytes(E.c_snodes) + bytes(E.c_sedges) +
                    bytes(E.c_sptr) + bytes(E.ts_snodes) + bytes(E.ts_sedges) + bytes(E.ts_sptr);
  m["tile_edges"] = bytes(E.tile_y) + bytes(E.tile_gy) + bytes(E.tile_vec) + bytes(E.tile_r) + bytes(E.tile_dvec) +
                    bytes(E.tile_gr);
  m["node_forces"] = bytes(E.f_int) + bytes(E.w_node) + bytes(E.tile_w) + bytes(E.vir_acc);
  m["tile_rows_active"] = E.active_tile_rows;
  size_t free_b = 0, total_b = 0;
  if (cudaSetDevice(E.device) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    m["device_used"] = int64_t(total_b - free_b);
    m["device_total"] = int64_t(total_b);
  }
  (void)cudaGetLastError();
  return m;
}
void TM_ENGINE::set_input_ptr(int id, uintptr_t ptr, int64_t n, bool per_system) {
  impl->inputs[id] = {reinterpret_cast<const double*>(ptr), n, per_system};
}
void TM_ENGINE::check_geometry() const {
  auto& E = *impl;
  E.require_usable();
  if (!E.geometry_error.p) return;  // no evaluation yet
  int error = 0;
  try {
    CK(cudaSetDevice(E.device));
    CK(cudaMemcpyAsync(&error, E.geometry_error.p, sizeof(error), cudaMemcpyDeviceToHost, E.stream));
    CK(cudaStreamSynchronize(E.stream));
  } catch (const cuda_detail::RuntimeError&) {
    E.poisoned = true;
    E.abort_compute(E.stream);
    throw;
  }
  if (error & 1) throw std::runtime_error("geometry: nonfinite position, shift, displacement or squared distance");
  if (error & 2) throw std::runtime_error("geometry: coincident atoms on an edge");
  if (error & 4) throw std::runtime_error("geometry: edge distance is too small to evaluate safely");
}

void TM_ENGINE::compute(int64_t N, int64_t Ne, int64_t S, uintptr_t positions, uintptr_t species,
                         uintptr_t system, uintptr_t sender, uintptr_t receiver, uintptr_t shifts,
                         int64_t nl_version, bool need_forces, bool need_virial, uintptr_t energy,
                         uintptr_t forces, uintptr_t virial, uintptr_t node_energy,
                         uintptr_t stream) {
  auto& E = *impl;
  E.require_usable();
  const cudaStream_t user = reinterpret_cast<cudaStream_t>(stream);
  try {
  CK(cudaSetDevice(E.device));
  E.stream = user;
  CB(cublasSetStream(E.blas, E.stream));
  DGraph& g = E.g;
  CudaProf prof(E.stream);
  if (prof.on) {
    E.prof_begin = [&prof](const char* n) { prof.begin(n); };
    E.prof_end = [&prof] { prof.end(); };
  } else {
    E.prof_begin = nullptr;
    E.prof_end = nullptr;
  }

  // ------------------------------------------------ graph (host sort on NL change)
  const auto t_graph0 = std::chrono::steady_clock::now();
  const bool rebuild = nl_version < 0 || nl_version != E.version || N != g.N || Ne != g.E || S != g.S ||
                       (E.split_rows(N) ? E.owned_rows : -1) != g.owned_built;
  if (rebuild || !E.prepared) E.stale_graph();
  // large graphs are built on the device (#28); small ones, and any graph the device check rejects (for the
  // host path's exact error), on the host
  static const int64_t device_graph_edges = [] {
    const char* v = std::getenv("TM_DEVICE_GRAPH_EDGES");
    return v ? std::atoll(v) : int64_t(1) << 18;
  }();
  bool built = false;
  if (rebuild && Ne >= device_graph_edges) {
    // The device build needs about 20 bytes per edge of scratch (sort keys, values, CUB temporaries). The
    // node arena and the tile buffers are not used during a rebuild and are sized again by the plan, so give
    // them back first when free memory is short (large tiled systems, #30).
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (double(free_b) < 1.25 * 24.0 * double(Ne)) E.release_workspace();
  }
  if (rebuild && Ne >= device_graph_edges)
    built = build_graph_device(E, N, Ne, S, reinterpret_cast<const int32_t*>(species),
                               reinterpret_cast<const int32_t*>(system), reinterpret_cast<const int32_t*>(sender),
                               reinterpret_cast<const int32_t*>(receiver));
  if (built) {
    g.N = N;
    g.E = Ne;
    g.S = S;
    E.version = nl_version;
    ++E.graph_epoch;
    std::vector<int32_t> need = E.present;
    for (size_t r = 0; r + 1 < g.elem_ptr_h.size(); ++r) {  // range r: element r % n_elements (#40)
      const int el = int(r % size_t(E.n_elements));
      if (g.elem_ptr_h[r + 1] > g.elem_ptr_h[r] && !std::binary_search(E.present.begin(), E.present.end(), el) &&
          std::find(need.begin(), need.end(), el) == need.end())
        need.push_back(el);
    }
    if (need.size() != E.present.size()) {
      std::sort(need.begin(), need.end());
      E.present = need;
      E.prepared = false;
    }
  }
  if (rebuild && !built) {
    std::vector<int32_t> sp(N), sy(N), sn(Ne), rc(Ne);
    if (N) {
      CK(cudaMemcpyAsync(sp.data(), (const void*)species, N * 4, cudaMemcpyDeviceToHost, E.stream));
      CK(cudaMemcpyAsync(sy.data(), (const void*)system, N * 4, cudaMemcpyDeviceToHost, E.stream));
    }
    if (Ne) {
      CK(cudaMemcpyAsync(sn.data(), (const void*)sender, Ne * 4, cudaMemcpyDeviceToHost, E.stream));
      CK(cudaMemcpyAsync(rc.data(), (const void*)receiver, Ne * 4, cudaMemcpyDeviceToHost, E.stream));
    }
    CK(cudaStreamSynchronize(E.stream));
    // owned rows set (#40): sort by (ghost, species); only valid species are keyed (the host build reports others)
    bool split = E.split_rows(N);
    for (int64_t i = 0; split && i < N; ++i) split = sp[size_t(i)] >= 0 && sp[size_t(i)] < E.n_elements;
    if (split)
      for (int64_t i = E.owned_rows; i < N; ++i) sp[size_t(i)] += E.n_elements;
    build_graph_host(E.hg, E.node_perm, E.node_inv, E.edge_perm, split ? 2 * E.n_elements : E.n_elements, N, Ne, S,
                     sp.data(), sy.data(), sn.data(), rc.data());
    if (split) {
      for (auto& v : E.hg.species) v %= E.n_elements;
      E.hg.n_el = E.n_elements;
    }
    // per-system node / edge lists (internal ids) for deterministic reductions
    std::vector<int64_t> snp(S + 1, 0), sep(S + 1, 0);
    for (int64_t j = 0; j < N; ++j) snp[E.hg.system[j] + 1]++;
    for (int64_t e = 0; e < Ne; ++e) sep[E.hg.system[E.hg.receiver[e]] + 1]++;
    for (int64_t s = 0; s < S; ++s) {
      snp[s + 1] += snp[s];
      sep[s + 1] += sep[s];
    }
    std::vector<int32_t> sn_list(N), se_list(Ne);
    {
      std::vector<int64_t> cn(snp.begin(), snp.end() - 1), ce(sep.begin(), sep.end() - 1);
      for (int64_t j = 0; j < N; ++j) sn_list[cn[E.hg.system[j]]++] = int32_t(j);
      for (int64_t e = 0; e < Ne; ++e) se_list[ce[E.hg.system[E.hg.receiver[e]]]++] = int32_t(e);
    }
    g.N = N;
    g.E = Ne;
    g.S = S;
    g.elem_ptr_h = E.hg.elem_ptr;
    g.n_active = split ? E.hg.elem_ptr[size_t(E.n_elements)] : N;
    g.owned_built = split ? E.owned_rows : -1;
    g.species.upload(E.hg.species);
    g.system.upload(E.hg.system);
    g.sender.upload(E.hg.sender);
    g.receiver.upload(E.hg.receiver);
    g.row_ptr.upload(E.hg.row_ptr);
    E.row_ptr_h = E.hg.row_ptr;
    g.send_ptr.upload(E.hg.send_ptr);
    g.send_edges32.upload(E.hg.send_edges);
    g.has_transpose = g.has_sys_edges = g.has_receiver = true;
    g.node_perm.upload(E.node_perm);
    g.edge_perm.upload(E.edge_perm);
    g.sys_node_ptr.upload(snp);
    g.sys_edge_ptr.upload(sep);
    g.sys_nodes.upload(sn_list);
    g.sys_edges.upload(se_list);
    E.version = nl_version;
    ++E.graph_epoch;
    // elements present in this graph extend the prepared set
    std::vector<int32_t> need = E.present;
    for (size_t r = 0; r + 1 < E.hg.elem_ptr.size(); ++r) {  // range r: element r % n_elements (#40)
      const int el = int(r % size_t(E.n_elements));
      if (E.hg.elem_ptr[r + 1] > E.hg.elem_ptr[r] && !std::binary_search(E.present.begin(), E.present.end(), el) &&
          std::find(need.begin(), need.end(), el) == need.end())
        need.push_back(el);
    }
    if (need.size() != E.present.size()) {
      std::sort(need.begin(), need.end());
      E.present = need;
      E.prepared = false;
    }
  }
  if (rebuild) g.internal_shifts = false;  // rebuilt from caller arrays: the caller's shifts are read
  if (E.graph_only) {  // prepare_graph (#32): keep the image shifts in internal order, then stop
    if (rebuild && shifts && Ne) {
      DBuf<int> wide;
      wide.ensure(1);
      CK(cudaMemsetAsync(wide.p, 0, sizeof(int), E.stream));
      g.ish32 = DBuf<int32_t>();
      g.ish8 = DBuf<int8_t>();
      g.ishp.ensure(size_t(Ne));
      k_own_shifts_packed<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, g.edge_perm.p, (const int32_t*)shifts, g.ishp.p,
                                                                  wide.p);
      int h = 0;
      CK(cudaMemcpyAsync(&h, wide.p, sizeof(int), cudaMemcpyDeviceToHost, E.stream));
      CK(cudaStreamSynchronize(E.stream));
      if (h) {  // an index beyond [-1, 1] (cells shorter than the cutoff): three int8
        g.ishp = DBuf<uint8_t>();
        CK(cudaMemsetAsync(wide.p, 0, sizeof(int), E.stream));
        g.ish8.ensure(size_t(3 * Ne));
        k_own_shifts<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, g.edge_perm.p, (const int32_t*)shifts, g.ish8.p,
                                                             nullptr, wide.p);
        CK(cudaMemcpyAsync(&h, wide.p, sizeof(int), cudaMemcpyDeviceToHost, E.stream));
        CK(cudaStreamSynchronize(E.stream));
      }
      if (h) {  // an index beyond int8: keep int32
        g.ish8 = DBuf<int8_t>();
        g.ish32.ensure(size_t(3 * Ne));
        k_own_shifts<<<nblocks(Ne, 256), 256, 0, E.stream>>>(Ne, g.edge_perm.p, (const int32_t*)shifts, nullptr,
                                                             g.ish32.p, nullptr);
        CK(cudaStreamSynchronize(E.stream));
      }
      g.edge_perm = DBuf<int32_t>();
      g.internal_shifts = true;
    }
    return;
  }
  if (g.internal_shifts && Ne && !E.image_cells)
    throw std::invalid_argument("a graph prepared with image shifts needs the cells of every call (#32)");
  E.full_view();
  if (!E.prepared) {
    E.spline_err = 0.0;
    for (auto& op : E.ops) op->prepare(E);
    E.prepared = true;
  }
  if (const int64_t rex = rex_need(E, Ne); rex > 0) {
    // The exact radial MLP (radial="exact" or the spline-budget fallback) keeps its weights for every edge, and
    // tiling cannot reduce that: say so up front instead of failing inside its forward (#23)
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const double room = double(free_b) + double(rex_held(E));
    if (double(rex) > room) {
      char buf[768];
      snprintf(buf, sizeof buf,
               "CUDA out of memory: the exact radial MLP (radial=\"exact\", or the fallback when the spline tables "
               "exceed spline_mem_budget) keeps the radial weights of every edge on the GPU, %.1f KB per edge: "
               "%.2f GiB for %lld edges, with %.2f GiB available. Tiling cannot reduce this. Let the spline "
               "tables fit (raise spline_tol or spline_mem_budget with model.engine.set_options, or use fewer "
               "distinct elements), or use a smaller system or more GPUs.",
               double(rex - rex_need(E, 0)) / double(std::max<int64_t>(Ne, 1)) / 1024.0, double(rex) / 1073741824.0,
               (long long)Ne, room / 1073741824.0);
      throw cuda_detail::OutOfMemory(buf);
    }
  }
  {
    const bool grads = need_forces || need_virial;
    int64_t rows = E.tile_rows;  // fixed by the user, or chosen when the untiled plan does not fit (#27)
    if (rows == 0 && E.auto_tile) rows = E.choose_tile_rows(N, Ne, grads);
    // a domain's ghosts (#40): tiled layers cover only the owned rows; untiled, one tile of them
    const bool skip_ghosts = !E.cover_full && E.tile_cover() < N;
    if (rows <= 0 && skip_ghosts) rows = E.tile_cover();
    E.active_tile_rows = rows > 0 && rows < N ? rows : 0;
    E.tile_keep = 0;
    const bool lazy = E.choose_lazy(N, Ne, grads, E.active_tile_rows);
    E.regen_want = E.regen_mode != 0 && (E.regen_mode == 1 || lazy) && E.active_tile_rows &&
                   E.cells_version == E.version && g.internal_shifts && E.cl_pos.p;
    E.regen_active = false;
    E.lazy_lists = E.regen_want || lazy;  // kept lists would need the stored senders
    E.tile_keep = E.choose_keep(N, Ne, grads, E.active_tile_rows);  // keep instead of replay when it fits
    if (const bool off = E.choose_geo(N, Ne, grads, E.active_tile_rows); off != E.geo_off) {
      E.geo_off = off;  // graph-sized geometry when it fits, after keep (#39)
      E.plan_key[0] = -1;
    }
    if (E.active_tile_rows) E.build_tiles();  // receiver tiles of tiled layers (#25)
    if (!E.active_tile_rows && grads && E.sender_chunk > 0 && N > E.sender_chunk) {
      E.build_chunks();
    } else if (!E.chunks.empty()) {
      E.chunks.clear();
      E.c_snodes = DBuf<int32_t>();
      E.c_sedges = DBuf<int32_t>();
      E.c_sptr = DBuf<int64_t>();
      E.chunk_key[0] = -1;
    }
    E.plan(N, grads, E.active_tile_rows);   // node values: arena offsets by lifetime (#22)
    if (skip_ghosts) {  // the ghosts' tiled-layer outputs are never computed: every conv must be tiled
      bool all = true;
      for (size_t i = 0; i < E.ops.size(); ++i)
        if (E.ops[i]->tag == "conv" && E.tseg_first[i] < 0) all = false;
      if (!all) {
        E.cover_full = true;  // this model: the tiles cover the ghosts as before
        E.build_tiles();
      }
    }
    E.regen_active = E.regen_want && E.geo_tiled;  // plan() dropped the stored senders and shifts
    if (!E.regen_active && !g.sender.p && Ne)
      throw std::runtime_error("the graph's edges were dropped for regeneration (regen_edges) but this call's plan is "
                               "not fully tiled: prepare the graph again");
  }
  const int nYc = int(E.values[E.Y_id].cols);
  for (size_t k = 0; k < E.values.size(); ++k) {
    DValue& v = E.values[k];
    if (v.kind != Kind::Edge) continue;
    if ((int(k) == E.Y_id && E.y_tiled) || (int(k) == E.r_id && E.geo_tiled)) {  // per tile only (#26, #29)
      v.data.own = DBuf<fp>();
      v.grad.own = DBuf<fp>();
      v.data.view(nullptr, 0);
      v.grad.view(nullptr, 0);
      continue;
    }
    v.data.ensure(size_t(Ne * v.cols));
    if (v.needs_grad) v.grad.ensure(size_t(Ne * v.cols));
  }
  if (E.geo_tiled) {  // tiles carry their own sender lists and accumulate forces and virial (#30)
    g.receiver = DBuf<int32_t>();  // tiled kernels find an edge's receiver in row_ptr (#33)
    g.has_receiver = false;
    g.send_edges32 = DBuf<int32_t>();
    g.send_ptr = DBuf<int64_t>();
    g.sys_edges = DBuf<int32_t>();
    g.sys_edge_ptr = DBuf<int64_t>();
    g.has_transpose = g.has_sys_edges = false;
  } else {
    ensure_receiver(E);
    ensure_transpose(E);
    if (need_virial) ensure_sys_edges(E);
  }
  if (E.geo_tiled) {  // geometry per tile only (#29)
    g.vec = DBuf<double>();
    g.r = DBuf<double>();
    E.g_vec = DBuf<double>();
    double* const v0 = E.tile_vec.p;
    E.tile_vec.ensure_exact(size_t(std::max<int64_t>(3 * E.tile_max_edges, 1)));
    E.tile_r.ensure_exact(size_t(std::max<int64_t>(E.tile_max_edges, 1)));
    if (need_forces || need_virial) {
      E.tile_dvec.ensure_exact(size_t(std::max<int64_t>(3 * E.tile_max_edges, 1)));
      E.tile_gr.ensure_exact(size_t(std::max<int64_t>(E.tile_max_edges, 1)));
      E.f_int.ensure(size_t(3 * N));
      E.vir_per_sys = S <= 64 && (E.node_virial == 0 || (E.node_virial < 0 && E.lazy_lists));
      if (E.vir_per_sys) {  // tile-sized receiver virials and per-system sums instead of 72 bytes per atom
        E.w_node = DBuf<double>();
        E.tile_w.ensure_exact(size_t(9 * std::max<int64_t>(E.active_tile_rows, 1)));
        E.vir_acc.ensure(size_t(9 * std::max<int64_t>(S, 1)));
      } else {
        E.tile_w = DBuf<double>();
        E.w_node.ensure(size_t(9 * N));
      }
    }
    if (E.tile_vec.p != v0) E.stale_graph();
  } else {
    g.vec.ensure(3 * Ne);
    g.r.ensure(Ne);
  }
  if (E.y_tiled) {
    fp* const y0 = E.tile_y.p;
    fp* const g0 = E.tile_gy.p;
    E.tile_y.ensure_exact(size_t(std::max<int64_t>(E.tile_max_edges * nYc, 1)));
    if (need_forces || need_virial) E.tile_gy.ensure_exact(size_t(std::max<int64_t>(E.tile_max_edges * nYc, 1)));
    if (E.tile_y.p != y0 || E.tile_gy.p != g0) E.stale_graph();
  }
  E.final_node_energy.ensure(size_t(N));
  E.geometry_error.ensure(1);
  prof.host_graph_ms =
      std::chrono::duration<fp, std::milli>(std::chrono::steady_clock::now() - t_graph0).count();

  const bool ishift = E.image_cells != nullptr;  // integer image shifts this call (#31)
  auto pipeline = [&](uintptr_t pos_p, uintptr_t shifts_p, uintptr_t cells_p, uintptr_t en_p, uintptr_t fo_p, uintptr_t vi_p,
                      uintptr_t ne_p) {
  // ------------------------------------------------ forward
  E.full_view();
  const int nY = int(E.values[0].cols);
  E.data_cur = E.data_fwd;
  for (size_t k = 0; k < E.data_fwd.size(); ++k)  // a replay (#24) left these on their replay buffers
    if (E.data_fwd[k]) E.values[k].data.p = E.data_fwd[k];
  prof.begin("geom");
  CK(cudaMemsetAsync(E.geometry_error.p, 0, sizeof(int), E.stream));
  E.cur_pos = (const double*)pos_p;
  E.cur_shifts = (const double*)shifts_p;
  E.cur_ishifts = ishift ? (const int32_t*)shifts_p : nullptr;
  E.cur_cells = ishift ? (const double*)cells_p : nullptr;
  const int64_t Ng = E.geo_tiled ? 0 : Ne;  // per-tile geometry: only the positions are checked here (#29)
  if (N || Ng)
    k_geom<<<nblocks(std::max(N, Ng), 128), 128, 0, E.stream>>>(
        N, Ng, (const double*)pos_p, (const double*)shifts_p, E.cur_ishifts, E.cur_cells, g.system.p,
        g.internal_shifts ? g.ishp.p : nullptr, g.internal_shifts ? g.ish8.p : nullptr,
        g.internal_shifts ? g.ish32.p : nullptr, g.node_perm.p,
        g.edge_perm.p,
        g.sender.p, g.receiver.p, g.vec.p, g.r.p, E.y_tiled ? nullptr : E.values[0].data.p, E.sh_lmax, nY,
        E.geometry_error.p);
  if (Ng) k_cvt<<<nblocks(Ng, 256), 256, 0, E.stream>>>(Ng, g.r.p, E.values[1].data.p);
  prof.end();
  for (int i = 0; i < int(E.ops.size());) {
    const int ti = E.tseg_first[size_t(i)];
    for (int hv : E.halo_values(i)) {  // this layer's inputs at ghosts from their owners (#38)
      prof.begin("halo forward");
      E.halo_exchange(hv, false);
      prof.end();
    }
    if (ti < 0) {
      prof.begin("fwd " + E.ops[size_t(i)]->tag);
      E.ops[size_t(i)]->forward(E);
      prof.end();
      ++i;
      continue;
    }
    const auto& ts = E.tsegs[size_t(ti)];  // a tiled layer (#25): all its ops, tile by tile
    for (const auto& t : E.tiles) {
      E.tile_view(t);
      tile_receiver(E, t);
      E.tile_edges(t);
      E.tile_bind(ts, true);
      prof.begin("tile fwd geometry+sph");
      if (E.geo_tiled) E.tile_geom(t, false);
      if (E.y_tiled) E.tile_sph(t, false);
      prof.end();
      prof.begin("tile fwd copy in/out");
      for (int v : ts.fwd_gather)
        E.tile_rows_copy(v, t, E.data_cur[size_t(v)], E.tile_arena.p + ts.d_off[size_t(v)], true);
      prof.end();
      for (int j = ts.first; j <= ts.last; ++j) {
        prof.begin("tile fwd " + E.ops[size_t(j)]->tag);
        E.ops[size_t(j)]->forward(E);
        prof.end();
      }
      prof.begin("tile fwd copy in/out");
      for (int v : ts.fwd_scatter)
        E.tile_rows_copy(v, t, E.data_cur[size_t(v)], E.tile_arena.p + ts.d_off[size_t(v)], false);
      prof.end();
    }
    E.tile_bind(ts, false);
    E.full_view();
    i = ts.last + 1;
  }
  prof.begin("sys_energy");
  const double* node_e = E.final_node_energy.p;
  if (const int64_t na = E.active_tile_rows && !E.tiles.empty() ? E.tiles.back().n1 : N; na < N)  // skipped ghosts carry no energy (#40)
    CK(cudaMemsetAsync(E.final_node_energy.p + na, 0, sizeof(double) * size_t(N - na), E.stream));
  if (S)
    k_sys_energy<<<unsigned(S), 256, 256 * sizeof(double), E.stream>>>(g.sys_node_ptr.p, g.sys_nodes.p,
                                                                       node_e, (double*)en_p);
  if (ne_p && N)
    k_node_scatter<<<nblocks(N, 256), 256, 0, E.stream>>>(N, g.node_perm.p, node_e,
                                                          (double*)ne_p);
  prof.end();
  if (!need_forces && !need_virial) return;
  prof.begin("bwd init");

  // ------------------------------------------------ backward
  // Gradients in their own buffers (edge values) and the seeded energy gradient are zeroed here; planned
  // node gradients are zeroed just before the backward of their first writer (E.zero_before).
  auto zero = [&](const std::vector<std::pair<fp*, int64_t>>& regions) {
    ZeroArgs za{};
    int64_t max_n = 0;
    auto flush = [&] {
      if (!za.nr) return;
      const unsigned gx = unsigned(std::min<int64_t>((max_n + 255) / 256, 1024));
      k_zero_multi<<<dim3(std::max(gx, 1u), unsigned(za.nr)), 256, 0, E.stream>>>(za);
      za.nr = 0;
      max_n = 0;
    };
    for (const auto& [p, n] : regions) {
      if (!n) continue;
      if (za.nr == 48) flush();
      za.r[za.nr++] = {p, n};
      max_n = std::max(max_n, n);
    }
    flush();
  };
  {
    static const bool ovw_on = [] { const char* v = std::getenv("TM_ATT_OVW"); return !(v && std::string(v) == "0"); }();
    for (auto& v : E.values) v.grad_overwrite = false;
    if (ovw_on && E.active_tile_rows == 0 && !E.checkpoint && !E.halo.on)
      for (auto& op : E.ops)
        if (const auto* cv = dynamic_cast<const CConv*>(op.get()); cv && cv->gw_full)
          E.val(cv->in[2]).grad_overwrite = true;
    std::vector<std::pair<fp*, int64_t>> regions = E.zero_init;
    for (auto& v : E.values)
      if (v.needs_grad && v.grad.p && v.grad.p == v.grad.own.p && !v.grad_overwrite)
        regions.push_back({v.grad.p, v.kind == Kind::Edge ? Ne * v.cols : N * v.width()});
    zero(regions);
  }
  if (!E.values[E.E_id].needs_grad) {
    if (fo_p && N) CK(cudaMemsetAsync((void*)fo_p, 0, 3 * N * sizeof(double), E.stream));
    if (vi_p && S) CK(cudaMemsetAsync((void*)vi_p, 0, 9 * S * sizeof(double), E.stream));
    return;
  }
  if (N && !E.energy_tiled) {
    if (E.halo.on)  // ghosts carry no energy (#38)
      k_fill_owned<<<nblocks(N, 256), 256, 0, E.stream>>>(N, 1.0, E.values[E.E_id].grad.p, E.halo.ghost.p);
    else
      k_fill<<<nblocks(N, 256), 256, 0, E.stream>>>(N, 1.0, E.values[E.E_id].grad.p);
  }
  if (!E.geo_tiled) E.g_vec.ensure(3 * Ne);
  if (E.geo_tiled) {  // tiles add forces and the per-atom virial (#29)
    if (N) CK(cudaMemsetAsync(E.f_int.p, 0, 3 * N * sizeof(double), E.stream));
    if (N && !E.vir_per_sys) CK(cudaMemsetAsync(E.w_node.p, 0, 9 * N * sizeof(double), E.stream));
    if (S && E.vir_per_sys) CK(cudaMemsetAsync(E.vir_acc.p, 0, 9 * S * sizeof(double), E.stream));
  } else if (E.y_tiled && Ne) {
    CK(cudaMemsetAsync(E.g_vec.p, 0, 3 * Ne * sizeof(double), E.stream));  // tiles add into it
  }
  prof.end();
  for (int i = int(E.ops.size()) - 1; i >= 0; --i) {
    if (const int ti = E.tseg_last[size_t(i)]; ti >= 0) {  // a tiled layer (#25)
      const auto& ts = E.tsegs[size_t(ti)];
      for (int j : E.replay_before[size_t(i)]) {  // graph-sized inputs recomputed from graph inputs (#35)
        COp& rop = *E.ops[size_t(j)];
        E.values[size_t(rop.out)].data.p = E.data_cur[size_t(rop.out)] = E.data_rep[size_t(rop.out)];
        prof.begin("replay " + rop.tag);
        rop.forward(E);
        prof.end();
      }
      prof.begin("tile bwd zero block");
      zero(ts.zero_block);
      prof.end();
      std::vector<std::pair<fp*, int64_t>> local_grads;
      for (const auto& t : E.tiles) {
        const int64_t nt = t.n1 - t.n0;
        E.tile_view(t);
        tile_receiver(E, t);
        E.tile_edges(t);
        E.tile_lists(t);
        E.tile_bind(ts, true, true);
        prof.begin("tile bwd geometry+sph");
        if (E.geo_tiled) E.tile_geom(t, true);
        if (E.y_tiled) E.tile_sph(t, true);
        prof.end();
        prof.begin("tile bwd copy in/zero");
        for (int v : ts.bwd_gather)
          E.tile_rows_copy(v, t, E.data_cur[size_t(v)], E.tile_arena.p + ts.d_off[size_t(v)], true);
        for (int v : ts.gprox)
          if (ts.g_off[size_t(v)] >= 0)
            E.tile_rows_copy(v, t, E.grad_glob[size_t(v)], E.tile_arena.p + ts.g_off[size_t(v)], true);
        prof.end();
        for (int j : ts.replay) {
          prof.begin("tile replay " + E.ops[size_t(j)]->tag);
          E.ops[size_t(j)]->forward(E);
          prof.end();
        }
        for (int j = ts.last; j >= ts.first; --j) {
          COp& op = *E.ops[size_t(j)];
          bool any = false;
          for (int k : op.in) any = any || E.val(k).needs_grad;
          if (any) {
            prof.begin("tile bwd " + op.tag);
            if (auto z = ts.zero_at.find(j); z != ts.zero_at.end()) {  // local gradients start here (#34)
              local_grads.clear();
              for (const auto& [off, w] : z->second) local_grads.push_back({E.tile_arena.p + off, nt * w});
              zero(local_grads);
            }
            if (ts.seed_at == j && nt)
              if (E.halo.on)
                k_fill_owned<<<nblocks(nt, 256), 256, 0, E.stream>>>(nt, 1.0, E.tile_arena.p + ts.g_off[size_t(E.E_id)],
                                                                      E.halo.ghost.p + t.n0);
              else
                k_fill<<<nblocks(nt, 256), 256, 0, E.stream>>>(nt, 1.0, E.tile_arena.p + ts.g_off[size_t(E.E_id)]);
            op.backward(E);
            prof.end();
          }
        }
        prof.begin("tile bwd copy out+forces");
        for (int v : ts.gprox)
          if (ts.g_off[size_t(v)] >= 0)
            E.tile_rows_copy(v, t, E.grad_glob[size_t(v)], E.tile_arena.p + ts.g_off[size_t(v)], false);
        const int64_t e0 = E.row_ptr_h[size_t(t.n0)], ne = E.row_ptr_h[size_t(t.n1)] - e0;
        if (E.geo_tiled) {  // this tile's dE/dvec straight into forces and the per-atom virial (#29)
          if (ne)
            k_tile_dvec<<<nblocks(ne, 128), 128, 0, E.stream>>>(ne, E.tile_vec.p, E.tile_r.p, E.tile_gy.p,
                                                                E.tile_gr.p, E.tile_dvec.p, E.sh_lmax, nY);
          if (t.n1 > t.n0)
            k_tile_recv_forces<<<nblocks(t.n1 - t.n0, 128), 128, 0, E.stream>>>(
                t.n1 - t.n0, t.n0, g.row_ptr.p, e0, E.tile_vec.p, E.tile_dvec.p, E.f_int.p,
                E.vir_per_sys ? E.tile_w.p - 9 * t.n0 : E.w_node.p, E.vir_per_sys);
          if (E.vir_per_sys && S && t.n1 > t.n0)
            k_tile_sys_virial<<<unsigned(S), 128, 9 * 128 * sizeof(double), E.stream>>>(t.n1 - t.n0, t.n0, g.system.p,
                                                                                    E.tile_w.p, E.vir_acc.p);
          if (E.gv.n_snd)
            k_tile_send_forces<<<nblocks(E.gv.n_snd, 128), 128, 0, E.stream>>>(
                E.gv.n_snd, E.gv.snodes.p, E.gv.send_ptr.p, E.gv.send_edges32.p, e0, E.tile_dvec.p, E.f_int.p);
        } else if (E.y_tiled && ne) {  // fold this tile's dE/dY into dE/dvec (#26)
          k_dvec_add<<<nblocks(ne, 128), 128, 0, E.stream>>>(e0, ne, g.vec.p, g.r.p, E.tile_gy.p, E.g_vec.p,
                                                             E.sh_lmax, nY);
        }
        prof.end();
      }
      E.tile_bind(ts, false);
      E.full_view();
      for (int hv : E.halo_values(ts.first)) {  // ghost rows' gradients to their owners (#38)
        prof.begin("halo reverse");
        E.halo_exchange(hv, true);
        prof.end();
      }
      i = ts.first;  // the loop's --i continues before the layer
      continue;
    }
    for (int j : E.replay_before[size_t(i)]) {  // recompute this layer's internals (#24)
      COp& rop = *E.ops[size_t(j)];
      E.values[size_t(rop.out)].data.p = E.data_cur[size_t(rop.out)] = E.data_rep[size_t(rop.out)];
      prof.begin("replay " + rop.tag);
      rop.forward(E);
      prof.end();
    }
    COp& op = *E.ops[size_t(i)];
    bool any = false;
    for (int k : op.in) any = any || E.val(k).needs_grad;
    if (any) {
      prof.begin("bwd " + op.tag);
      zero(E.zero_before[size_t(i)]);
      op.backward(E);
      prof.end();
    }
    for (int hv : E.halo_values(i)) {
      prof.begin("halo reverse");
      E.halo_exchange(hv, true);
      prof.end();
    }
  }
  prof.begin("bwd final");
  if (E.geo_tiled) {  // forces and virial were accumulated per tile (#29)
    if (need_forces && fo_p && N)
      k_scatter3<<<nblocks(N, 128), 128, 0, E.stream>>>(N, g.node_perm.p, E.f_int.p, (double*)fo_p);
    if (need_virial && vi_p && S && E.vir_per_sys)
      k_sys_virial_sym<<<nblocks(S, 64), 64, 0, E.stream>>>(S, E.vir_acc.p, (double*)vi_p);
    else if (need_virial && vi_p && S)
      k_sys_virial_nodes<<<unsigned(S), 128, 9 * 128 * sizeof(double), E.stream>>>(g.sys_node_ptr.p, g.sys_nodes.p,
                                                                                 E.w_node.p, (double*)vi_p);
    prof.end();
    if (E.chosen_fallback && !E.regrown) {  // with every buffer of this call allocated: what is left (#35)
      size_t f = 0, t = 0;
      CK(cudaMemGetInfo(&f, &t));
      E.last_free_after = int64_t(f);
    }
    return;
  }
  if (Ne)
    k_dvec<<<nblocks(Ne, 128), 128, 0, E.stream>>>(Ne, g.vec.p, g.r.p, E.y_tiled ? nullptr : E.values[0].grad.p,
                                                   E.values[1].grad.p, E.g_vec.p, E.sh_lmax, nY);
  if (need_forces && fo_p && N)
    k_forces<<<nblocks(N, 128), 128, 0, E.stream>>>(N, g.row_ptr.p, g.send_ptr.p, g.send_edges32.p,
                                                    g.node_perm.p, E.g_vec.p, (double*)fo_p);
  if (need_virial && vi_p && S)
  {
    const int chunks = int(std::max<int64_t>(1, std::min<int64_t>(64, (Ne / std::max<int64_t>(S, 1)) / 2048)));
    E.vir_part.ensure(size_t(S) * chunks * 9);
    k_sys_virial_part<<<unsigned(S * chunks), 128, 9 * 128 * sizeof(double), E.stream>>>(
        g.sys_edge_ptr.p, g.sys_edges.p, g.vec.p, E.g_vec.p, chunks, E.vir_part.p);
    k_sys_virial_fin<<<unsigned(S), 32, 0, E.stream>>>(chunks, E.vir_part.p, (double*)vi_p);
  }
  prof.end();
  };
  // Graph replay removes per-kernel launch cost; it only pays off when the CPU cannot launch the ~200 kernels
  // faster than the GPU runs them (small systems). TM_GRAPH=1 forces it on, TM_GRAPH=0 off; default: N < 256.
  static const int graph_mode = [] {
    const char* v = std::getenv("TM_GRAPH");
    return v ? std::atoi(v) : -1;
  }();
  const bool graphs_on = !E.halo.on && (graph_mode == 1 || (graph_mode < 0 && N < 256));  // no host callbacks in a graph
  // node inputs (the joint embedding) are staged like the positions, so their models replay graphs too (#23;
  // TM_INPUT_GRAPH=0: no graphs with node inputs, as before, A/B)
  static const bool input_graphs = [] {
    const char* v = std::getenv("TM_INPUT_GRAPH");
    return !(v && v[0] == '0');
  }();
  if (!graphs_on || (!E.inputs.empty() && !input_graphs) || prof.on || N == 0) {
    pipeline(positions, shifts, uintptr_t(E.image_cells), energy, forces, virial, node_energy);
    CK(cudaGetLastError());
    return;
  }
  const int64_t key[8] = {N, Ne, S, nl_version, int64_t(need_forces), int64_t(need_virial),
                          int64_t(node_energy != 0), int64_t(ishift)};
  auto same = [&](const int64_t* a) { return std::equal(a, a + 8, key); };
  E.st_pos.ensure(3 * size_t(N));
  E.st_shift.ensure(3 * size_t(Ne) + 1);
  E.st_en.ensure(size_t(S) + 1);
  E.st_fo.ensure(3 * size_t(N) + 1);
  E.st_vi.ensure(9 * size_t(S) + 1);
  E.st_ne.ensure(size_t(N) + 1);
  // the captured graph reads each node input from its staging buffer; replay only while those are the same
  bool inputs_same = E.st_in_cap.size() == E.inputs.size();
  for (const auto& [id, in] : E.inputs) {
    auto& b = E.st_in[id];
    b.ensure(size_t(in.n) + 1);
    auto c = E.st_in_cap.find(id);
    inputs_same = inputs_same && c != E.st_in_cap.end() && c->second == CudaEngineImpl::Input{b.p, in.n, in.per_system};
  }
  const bool replay = E.gexec && same(E.gkey) && inputs_same;
  if (!replay && !same(E.gwarm)) {  // first call for this key: run directly (warms cuBLAS etc.)
    pipeline(positions, shifts, uintptr_t(E.image_cells), energy, forces, virial, node_energy);
    CK(cudaGetLastError());
    std::copy(key, key + 8, E.gwarm);
    return;
  }
  // run on the engine's own stream (the caller's stream may be the legacy default, which cannot be captured)
  if (!E.gstream) {
    CK(cudaStreamCreateWithFlags(&E.gstream, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&E.ev_in, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&E.ev_out, cudaEventDisableTiming));
  }
  CK(cudaEventRecord(E.ev_in, user));
  CK(cudaStreamWaitEvent(E.gstream, E.ev_in, 0));
  E.stream = E.gstream;
  CB(cublasSetStream(E.blas, E.stream));
  CK(cudaMemcpyAsync(E.st_pos.p, (const void*)positions, 3 * N * 8, cudaMemcpyDeviceToDevice, E.stream));
  // integer image indices are 4 bytes each and come with the cells, which are staged too (#31)
  if (Ne && !g.internal_shifts)
    CK(cudaMemcpyAsync(E.st_shift.p, (const void*)shifts, 3 * Ne * (ishift ? 4 : 8), cudaMemcpyDeviceToDevice,
                       E.stream));
  if (ishift && S) {
    E.st_cells.ensure(9 * size_t(S));
    CK(cudaMemcpyAsync(E.st_cells.p, E.image_cells, 9 * S * 8, cudaMemcpyDeviceToDevice, E.stream));
  }
  struct RestoreInputs {  // the ops read the staged inputs; the caller's pointers are back after the call
    std::map<int, CudaEngineImpl::Input>& live;
    std::map<int, CudaEngineImpl::Input> user;
    ~RestoreInputs() { live = user; }
  } restore{E.inputs, E.inputs};
  for (auto& [id, in] : E.inputs) {
    auto& b = E.st_in[id];
    if (in.n) CK(cudaMemcpyAsync(b.p, in.p, size_t(in.n) * 8, cudaMemcpyDeviceToDevice, E.stream));
    in.p = b.p;
  }
  if (!replay) {
    if (!E.graph_update()) E.drop_graph();
    struct CapturedGraph {
      cudaGraph_t handle = nullptr;
      ~CapturedGraph() { if (handle) cudaGraphDestroy(handle); }
    } gr;
    CK(cudaStreamBeginCapture(E.stream, cudaStreamCaptureModeRelaxed));
    pipeline(uintptr_t(E.st_pos.p), uintptr_t(E.st_shift.p), uintptr_t(E.st_cells.p), uintptr_t(E.st_en.p),
             uintptr_t(E.st_fo.p),
             uintptr_t(E.st_vi.p), uintptr_t(E.st_ne.p));
    CK(cudaStreamEndCapture(E.stream, &gr.handle));
    bool updated = false;
    int why = -1;
    if (E.gexec) {
      cudaGraphExecUpdateResultInfo info{};
      updated = cudaGraphExecUpdate(E.gexec, gr.handle, &info) == cudaSuccess;
      why = int(info.result);
      if (!updated) {
        (void)cudaGetLastError();  // a topology change is not an error: instantiate afresh
        E.drop_graph();
      }
    }
    if (!updated) CK(cudaGraphInstantiate(&E.gexec, gr.handle, 0));
    if (env_flag("TM_DEBUG")) fprintf(stderr, "cuda graph: %s (update result %d)\n", updated ? "updated in place" : "instantiated", why);
    std::copy(key, key + 8, E.gkey);
    std::copy(key, key + 8, E.gwarm);
    // what the executable graph now reads (set after it is instantiated or updated in place, whichever path
    // made it; a stale st_in_cap would recapture every call, #23)
    E.st_in_cap = E.inputs;
    if (env_flag("TM_DEBUG") && !E.inputs.empty()) fprintf(stderr, "cuda graph: captured with node inputs\n");
  }
  CK(cudaGraphLaunch(E.gexec, E.stream));
  if (S) CK(cudaMemcpyAsync((void*)energy, E.st_en.p, S * 8, cudaMemcpyDeviceToDevice, E.stream));
  if (node_energy && N) CK(cudaMemcpyAsync((void*)node_energy, E.st_ne.p, N * 8, cudaMemcpyDeviceToDevice, E.stream));
  if (need_forces && forces && N) CK(cudaMemcpyAsync((void*)forces, E.st_fo.p, 3 * N * 8, cudaMemcpyDeviceToDevice, E.stream));
  if (need_virial && virial && S) CK(cudaMemcpyAsync((void*)virial, E.st_vi.p, 9 * S * 8, cudaMemcpyDeviceToDevice, E.stream));
  CK(cudaEventRecord(E.ev_out, E.gstream));
  CK(cudaStreamWaitEvent(user, E.ev_out, 0));
  E.stream = user;
  CB(cublasSetStream(E.blas, user));
  CK(cudaGetLastError());
  } catch (const cuda_detail::OutOfMemory&) {
    // abort_compute drops the graph, the cached graph version and the prepared tables, so the next
    // call rebuilds them like a freshly loaded engine; buffers that did grow are kept for reuse.
    E.abort_compute(user);
    throw;
  } catch (const cuda_detail::RuntimeError&) {
    E.poisoned = true;
    E.abort_compute(user);
    throw;
  } catch (const std::bad_alloc&) {
    E.poisoned = true;
    E.abort_compute(user);
    throw;
  } catch (...) {
    E.abort_compute(user);
    throw;
  }
}

}  // namespace turbomace
