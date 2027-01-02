// Private declarations shared by the CUDA engine's translation units: the engine state (CudaEngineImpl), the
// op interface (COp) and the helpers of more than one stage. The stage files are cuda_engine.cu (public API,
// compute, CUDA-graph replay), cuda_plan.cu (arena planning, tiling choices), cuda_graph.cu (device graph
// build, tiles, edge regeneration, halo), cuda_node_ops.cu (embedding, linear, activations, gates, energy),
// cuda_radial.cu (radial functions, edge_sum/node_div, ZBL, attention edge MLP), cuda_conv.cu and
// cuda_symcon.cu. Each is compiled twice: its *_f32.cu twin defines TM_REAL float before including it, so
// fp64 lives in namespace d64 and fp32 in f32. Kernels stay static (or in an anonymous namespace) in the file
// that launches them; device code used by more than one file is inline in cuda_kernels_common.cuh, so no
// relocatable device code is needed.

#pragma once

#include <cublas_v2.h>
#include <cuda.h>
#include <nvrtc.h>
#include <type_traits>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <mutex>
#include <tuple>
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
#ifdef CUB_WRAPPED_NAMESPACE  // CMake wraps CUB in a private namespace; `cub::` names that copy
namespace cub = CUB_NS_QUALIFIER;
#endif
#include <exception>
#include <stdexcept>
#include <thread>
#include <atomic>
#include <string>

#include "../arena_plan.hpp"
#include "../conv_schedule.hpp"
#include "../halo_schedule.hpp"
#include "../graph_metadata.hpp"
#include "../cpu/conv_host.hpp"
#include "../cpu/radial_host.hpp"
#include "../cpu/symcon_host.hpp"
#include "turbomace/cuda_engine.hpp"
#include "turbomace/cuda_neighbors.hpp"
#include "turbomace/math/sph_harm_gen.hpp"
#include "cuda_buffer.hpp"
#include "cuda_resources.hpp"
#include "cuda_target.hpp"
#include "cuda_compile.hpp"
#include "cuda_tc5.hpp"
#include "cuda_math.cuh"
#include "cuda_math_source.hpp"
#include "turbomace/env.hpp"
#include "turbomace/subnormal.hpp"

#ifndef TM_REAL
#define TM_REAL double
#define TM_NS d64
#define TM_ENGINE CudaEngine
#endif

namespace turbomace {
// Mode 3 only opts into split fp32 products on eligible linears of SM80 and SM100.
// Other dispatch decisions, particularly mixed-precision compensation,
// must see the same tuning overrides as when TM_LIN_TC is unset.
inline bool linear_tc_override() {
  const char* mode = std::getenv("TM_LIN_TC");
  return mode && std::atoi(mode) != 3;
}

// Shares of the room near the capacity limit that the tile growth may use: estimated on the first call
// (TM_TILE_GROW_SHARE), measured at the end of a call on the next (TM_TILE_REGROW_SHARE). 0.9 each: a smaller share
// runs smaller tiles near the limit, which is slower, and does not raise the capacity.
inline double tile_grow_share() {
  static const double v = [] {
    const char* e = std::getenv("TM_TILE_GROW_SHARE");
    return e && *e ? std::atof(e) : 0.9;
  }();
  return v;
}
inline double tile_regrow_share() {
  static const double v = [] {
    const char* e = std::getenv("TM_TILE_REGROW_SHARE");
    return e && *e ? std::atof(e) : 0.9;
  }();
  return v;
}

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

// helpers shared by the stage files (inline, external linkage: an unused one is not a warning)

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

using cuda_detail::nvrtc_architecture;

using DSpline = cuda_detail::DeviceSpline<fp, RadialOp::kSeg>;
using WSrc = cuda_detail::DeviceWeights<fp>;
using cuda_detail::RowRange;
using cuda_detail::csr_row;


// ============================================================================ engine state
// A value's data or gradient: its own grow-only buffer (edge values and anything not planned), or a
// range of the engine's node-value arena assigned by CudaEngineImpl::plan.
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
  // gradient is not zeroed and the conv writes instead of adding (att; set per call, TM_ATT_OVW=0 disables)
  bool grad_overwrite = false;
  bool folded = false;  // the output of a node_div folded into its linear (fold_node_divs): never computed
  int64_t width() const { return kind == Kind::NodeFeat ? ir.dim : cols; }
};

struct DGraph {
  int64_t N = 0, E = 0, S = 0;
  // host copy of the node ranges per element; with owned rows set (set_owned_rows) the nodes are sorted by
  // (ghost, species) and there are 2 * n_elements ranges: range r holds element r % n_elements
  std::vector<int64_t> elem_ptr_h;
  int64_t n_active = 0;  // rows before the ghosts in internal order (N without owned rows)
  int64_t owned_built = -1;  // the owned rows this graph was sorted for (-1: none)
  // TM_HALO_OVERLAP: owned rows sorted as (interior, boundary) before the ghosts, 3 * n_elements ranges;
  // interior rows [0, n_interior) have no ghost sender, boundary rows [n_interior, n_active) at least one
  bool split3 = false;
  int64_t n_interior = -1;
  DBuf<int32_t> species, system, sender, receiver, send_edges32, edge_perm;
  DBuf<int64_t> row_ptr, send_ptr, node_perm, sys_node_ptr, sys_edge_ptr;
  DBuf<int32_t> sys_nodes, sys_edges;
  // the sender transpose (send_ptr, send_edges32) and per-system edge lists are only needed by untiled
  // plans; graphs built on the device add them on first use
  bool has_transpose = false, has_sys_edges = false, has_receiver = true;
  // engine-owned image shifts in internal edge order (prepare_graph): int8 when every index fits,
  // else int32; with them edge_perm is not kept and the caller's edge arrays are not read again
  DBuf<uint8_t> ishp;  // all indices in [-1, 1]: one byte per edge, (i0+1)*9 + (i1+1)*3 + (i2+1)
  DBuf<int8_t> ish8;
  DBuf<int32_t> ish32;
  // counts-only graph (prepare_graph_counts): rows and row_ptr only; senders and image shifts are regenerated from
  // the cell list (tile_edges), or materialised in full by materialise_edges when a plan is not fully tiled
  bool counts_only = false;
  // built counts-only, whether or not materialise_edges has since filled the edges in (the host offload counts
  // senders per tile from them): automatic regen_edges keeps regenerating, so the plan drops them again
  bool counts_built = false;
  bool internal_shifts = false;
  DBuf<double> vec, r;  // edge geometry is float64 (unit vectors are vec * (1 / r), recomputed)
  // Rows with the active edges first (TM_SKIN_ROWS, k_geom_rows): slot p of a row holds the sender row_sender[p] and
  // that edge's geometry, row_end[n] ends receiver n's active slots, and send_slots is send_edges32 with each edge's
  // current slot (E, a slot that is always zero, for an inactive edge). send_pos inverts send_edges32, and row_mask
  // holds which edges were active in the last call, a bit each.
  DBuf<int32_t> row_sender, send_slots, send_pos, row_mask;
  DBuf<int64_t> row_end;
  int64_t rows_held() const {
    return 4 * int64_t(row_sender.n + send_slots.n + send_pos.n + row_mask.n) + 8 * int64_t(row_end.n);
  }
  void release_rows() {
    for (auto* b : {&row_sender, &send_slots, &send_pos, &row_mask}) *b = DBuf<int32_t>();
    row_end = DBuf<int64_t>();
  }
  double list_cutoff = 0;  // the list's radius, skin included (its own search or set_list_cutoff); 0: not known
  // Keep sort and scan storage across small builds and selected larger builds.
  static constexpr int64_t scratch_limit = int64_t(1) << 19;
  bool wide_scratch = false;
  DBuf<char> scr[10];
  DBuf<int64_t> scr_elem;
  // prepare_graph: edge_perm's buffer kept between small or wide device builds (g.edge_perm
  // itself must be empty once the shifts are internal: k_geom reads the caller's shifts through it when it is set), and
  // the width of the image indices the device build's check saw (0: all in [-1, 1], 1: int8, 2: int32, -1: not checked)
  DBuf<int32_t> edge_perm_keep;
  // regenerate once (TM_REGEN_ONCE round 2): the materialised senders and packed image shifts of the last
  // counts-only graph, kept across the next counts-only build so materialise_edges reuses them (no cudaMalloc per call)
  DBuf<int32_t> sender_keep;
  DBuf<uint8_t> ishp_keep;
  int shift_width = -1;
  cudaEvent_t scr_ev = nullptr;  // recorded after the last stream-ordered use of scr (destroyed with the engine)
  // Memory lent to the device builds of a large list in place of scr: the buffer of dE/dvec, which nothing reads from
  // the end of a call to the backward pass of the next (CudaEngineImpl::lend_scratch). A slot keeps its place for the
  // time of the loan. whole: the loan holds all that a build of this graph needs. loan_used: the bytes lent for the
  // current graph (memory_report: graph_scratch_lent).
  struct Loan {
    char* p = nullptr;
    size_t n = 0, used = 0;
    bool whole = false;
    size_t at[10] = {}, size[10] = {};
  } loan;
  size_t loan_used = 0;
  void* lent(int slot, size_t bytes) {
    if (!loan.p) return nullptr;
    if (loan.size[slot] < bytes) {
      bytes = (bytes + 255) / 256 * 256;
      if (bytes > loan.n - loan.used) return nullptr;
      loan.at[slot] = loan.used;
      loan.size[slot] = bytes;
      loan.used += bytes;
      loan_used = std::max(loan_used, loan.used);
    }
    return loan.p + loan.at[slot];
  }

  void release_scratch() {
    loan = {};
    for (auto& b : scr) b = DBuf<char>();
    scr_elem = DBuf<int64_t>();
    edge_perm_keep = DBuf<int32_t>();
    wide_scratch = false;
  }
};

// The rows the ops work on: the whole graph, or one receiver tile of a tiled layer. Ops index
// receivers 0..N-1 of the view; species, row_ptr and node_perm are offset by n0. Edge arrays and
// species_all stay global (senders can be anywhere), and NH is the graph's node count, the layout of
// graph-sized values such as a conv's input H. The sender pass of a conv backward visits n_snd senders:
// snodes[b] (or b itself when snodes is null), whose edges into the view are send_edges32[send_ptr[b] ..
// send_ptr[b + 1]) plus send_base: a lazily built tile's lists hold tile-local edge ids (send_base = the tile's
// first edge), so they stay within int32 when the graph has more than 2^31 edges; other lists hold global ids.
template <class T>
struct DPtr {
  T* p = nullptr;
};
struct GView {
  int64_t N = 0, E = 0, n0 = 0, NH = 0, n_snd = 0;
  int64_t send_base = 0;  // added to every send_edges32 entry to give the global edge id
  DPtr<const int32_t> species, species_all, sender, receiver, send_edges32, snodes;
  DPtr<const int64_t> row_ptr, send_ptr, node_perm;
  DPtr<const int64_t> row_end;  // set when the rows hold their active edges first (CudaEngineImpl::skin_rows)
  DPtr<const double> r;
  RowRange all_rows() const {
    static_assert(sizeof(int64_t) == sizeof(long long));
    const auto* begin = reinterpret_cast<const long long*>(row_ptr.p);
    return {begin, begin + 1};
  }
  RowRange rows() const {  // the edges a kernel has to visit
    RowRange rows = all_rows();
    if (row_end.p) rows.end = reinterpret_cast<const long long*>(row_end.p);
    return rows;
  }
  std::vector<int64_t> elem_ptr_h;
};

struct CudaEngineImpl;

// A node_div y = x / (a rho + b) folded into the linear that produces x (fold_node_divs, TM_LIN_DIV): the linear
// writes y in place of x (its output kernels multiply by 1 / (a rho + b), or it calls forward_inplace), and its
// backward first calls backward, which adds dE/drho (or does rho's edge_sum backward, as the node_div did) and
// scales dE/dy in place to dE/dx. The same arithmetic as the separate op, so the same bits.
struct NodeDivFold {
  fp a = 0, b = 1;
  int rho = -1;  // value id of rho (the linear's input 1)
  virtual ~NodeDivFold() = default;
  virtual void forward_inplace(CudaEngineImpl& E, fp* y) = 0;
  // set_grho: dE/drho is set instead of added to (the linear's overwrite flag of input 1)
  virtual void backward(CudaEngineImpl& E, const fp* y, fp* g, bool scale_g, bool set_grho) = 0;
  // this call's backward was done by y's one reader (TM_SYMCON_DIV: the symmetric contraction set dE/drho and wrote
  // dE/dy already scaled to dE/dx): backward and the linear's row scaling skip it; reset by the linear's backward
  bool by_consumer = false;
  int64_t consumer_calls = 0;  // (tests)
  // the plan keeps y until the linear's backward. False when y's reader does the node_div's backward (COp::takes_div):
  // nothing reads y after that reader then
  bool y_kept = true;
  // TM_SYMCON_DIVF: y's one reader scales x as it reads it, forward and backward (consumer_fwd_ok, set by that reader,
  // says whether it will this call); the linear asks consumer_fwd at the start of its forward and, when true
  // (fwd_by_consumer), writes x unscaled: no forward_inplace, no scale in its products
  std::function<bool(CudaEngineImpl&)> consumer_fwd_ok;
  bool fwd_by_consumer = false;
  int64_t consumer_fwd_calls = 0;  // (tests)
  bool consumer_fwd(CudaEngineImpl& E) { return fwd_by_consumer = consumer_fwd_ok && consumer_fwd_ok(E); }
};

// TM_SYMLIN (#746): a fused readout (CReadout, TM_FUSE bit 0) whose passes the symmetric contraction producing its
// input x does in its NVRTC tree kernels: the readout's fixed shape, and its arguments for one call and pass. The
// kernels' generated source repeats SymRoArgs field for field (CSymcon::ro_text).
constexpr int kSymRoMaxIn = 4;
struct SymRoShape {
  int K = 0, H = 0, UW = 0, HB = 0, fn = 0, n_in = 0, n_scaled = 0;
  int kind[kSymRoMaxIn] = {0, 0, 0, 0};
  bool e64 = false;  // (mixed precision) the forward's e1 and energy sum in double
};
struct SymRoArgs {
  const fp *A, *b1, *w2, *U;
  fp* o;
  double* fin;
  const double* e0;
  const fp* gE;
  fp* gU;
  const fp* ex[kSymRoMaxIn];
  fp* gx[kSymRoMaxIn];
  fp a[kSymRoMaxIn];
  fp b2, cst;
  double scale, shift;
  int ow[kSymRoMaxIn];
  int owU, pad;
};

struct COp {
  std::vector<int> in;
  int out = -1;
  int order = -1;  // position in the program (ops may be reordered for tiling)
  std::string tag;
  virtual ~COp() = default;
  virtual void declare(CudaEngineImpl&) = 0;
  virtual void prepare(CudaEngineImpl&) {}
  virtual void prepare_forward_choices(CudaEngineImpl&) {}
  // A convolution can request compact high coefficients on a disjoint
  // interval of a shared spline. Return false for unrelated readers.
  virtual bool conv_columns(int64_t&, int64_t&, bool&) const { return false; }
  // first call, before the radial tables are built: queue NVRTC programs this op will need in prepare (cuda_compile.hpp)
  virtual void prefetch_jit(CudaEngineImpl&, int64_t /*nodes*/) {}
  // every call, after the first preparation and outside graph capture: adopt background-compiled kernels
  virtual void poll_jit(CudaEngineImpl&, int64_t /*nodes*/) {}
  virtual void forward(CudaEngineImpl&) = 0;
  virtual void backward(CudaEngineImpl&) {}
  // Active radial interpolation and coefficient bytes (memory_report).
  virtual const char* radial_mode(size_t&) const { return nullptr; }
  virtual size_t workspace_bytes() const { return 0; }  // buffers that grow with the graph (memory_report)
  // An optional buffer outside the plan's estimate that the op holds between calls when it is large (CConv's basis
  // products): its bytes (0: none), and freeing it. The op does without it, or allocates it again.
  virtual int64_t large_held() const { return 0; }
  virtual void release_large(CudaEngineImpl&) {}
  // The op's own lists of the whole graph's edges, which only an untiled call reads (CConv's groups by sender element)
  virtual int64_t lists_held() const { return 0; }
  virtual void release_lists(CudaEngineImpl&) {}
  // A workspace of so many elements (0: none) for an untiled call of N nodes. The op fills it in its forward and it is
  // read up to the forward of `last` (set to this op by the caller). The backward of `last` fills it again, with nothing
  // kept from the first time, and it is read up to this op's. Node values are few at both ends of a call, so the plan
  // can place the two in the node arena. Where it does it sets work_n and the addresses, else the op allocates its own.
  // They are also the addresses of the op's output and its gradient, which a call that uses the workspace there must
  // neither read nor write.
  virtual int64_t arena_work(const CudaEngineImpl&, int64_t /*N*/, const COp*& /*last*/) const { return 0; }
  fp *work_fwd = nullptr, *work_bwd = nullptr;
  int64_t work_n = 0;
  // the first layer's convolution on large untiled graphs (TM_CONV_BLOCKS): its basis products P hold this many rows at a
  // time, and the linear that makes its products runs the edge kernels too, block by block. 0: all rows
  int64_t work_rows = 0;
  virtual bool basis_in_blocks() const { return false; }
  // Blocks of receivers (TM_CONV_BLOCKS). The output of a convolution on features with l > 0 and that output's gradient
  // are the widest node values of a layer, and often only the linear map after it reads them. On a large untiled graph
  // the plan then gives both one block's rows, and the two ops run block by block: the convolution's forward calls
  // forward_rows of the linear after each block of rows, and its backward calls backward_rows before each. Rows keep
  // their kernels and their order of summation. Only atomic additions to dE/dH arrive in another order.
  COp* block_with = nullptr;  // the other op of the pair (this call)
  int64_t block_rows = 0;     // rows in a block, 0: the whole graph at once
  // In the last layer (TM_LAST_BLOCKS) the output of the linear and that output's gradient hold one block's rows too, and
  // a pass of the convolution runs one block: the one from row block_at, up to row block_end at most
  bool block_last = false;
  int64_t block_at = 0, block_end = 0;
  // the passes an untiled call takes can run on ranges of rows (the convolution), the backward in calls of its own
  virtual bool blocks_ok(CudaEngineImpl&, bool /*grads*/) { return false; }
  virtual bool blocks_apart(CudaEngineImpl&) { return false; }
  // the linear: whether it can take its input in blocks, and its two passes on rows [r0, r1), whose input values and
  // input gradient start at the block's first row (the output is the whole graph's, or with block_last starts there too)
  virtual bool takes_rows() const { return false; }
  virtual void forward_rows(CudaEngineImpl&, int64_t /*r0*/, int64_t /*r1*/) {}
  virtual void backward_rows(CudaEngineImpl&, int64_t /*r0*/, int64_t /*r1*/) {}
  // values whose *data* backward() reads (the planner keeps them alive until then); output gradients and
  // input gradients are implied by in/out
  virtual void bwd_reads(std::vector<int>&) const {}
  // values that are no input of this op and whose data an untiled forward() may read (TM_SYMCON_DIVF: the density)
  virtual void fwd_reads(std::vector<int>&) const {}
  // Backward may overwrite (instead of accumulate into) the gradient of input q when it writes every element
  // of it. The planner sets overwrite[q] when this op is that gradient's first writer and then does not zero
  // it; with the flag clear, backward must accumulate as usual.
  virtual bool may_overwrite(int /*q*/) const { return false; }
  // the backward of an untiled call reads all it needs of a row of input q before it writes the row's gradient, and reads
  // no other rows then: the gradient may take the value's place, where nothing reads the value later (plan)
  virtual bool grad_in_place(int /*q*/) const { return false; }
  // a tiled call's backward reads the op's output only before it first writes input 0's gradient (when it overwrites
  // that gradient): the two may share memory (the tile arena)
  virtual bool bwd_out_first() const { return false; }
  // Halo overlap (TM_HALO_OVERLAP): the op can run the halo exchange of its input 0 itself, overlapping it with
  // the work that does not need the ghost rows (CConv). The engine then leaves that exchange to it (hx_now).
  virtual bool halo_delegate() const { return false; }
  // TM_CONV_BWD_FUSE (dv_on): backward calls dv_zero_y itself before it writes dE/dY and dE/dr rows, and writes
  // none otherwise (else the engine does, before the backward of any op reading the harmonics, and takes an op
  // reading the distances as writing their gradient)
  virtual bool dv_self() const { return false; }
  // this call's backward adds dE/dvec itself somewhere (TM_CONV_BWD_FUSE; read after the forward): else the call
  // keeps the rows' path, unchanged
  virtual bool dv_will(CudaEngineImpl&) const { return false; }
  // (TM_TILE_BASIS) the same in this call's tiles: the backward adds the tile's dE/dvec itself and writes no dE/dY
  virtual bool tile_dv() const { return false; }
  // and the choice itself, for a layer whose forward pass runs inside its backward pass (TSeg::once)
  virtual bool tile_choose(const CudaEngineImpl&) { return false; }
  // tiles of `rows` nodes take this op's fast path (CConv's radial basis): their layer is soon computed again, so its
  // values do not go through host memory (TSeg::again), and the backward pass does not read its input
  virtual bool tile_basis(const CudaEngineImpl&, int64_t /*rows*/) const { return false; }
  // fold_node_divs: take over the node_div f that reads this op's output (true: taken, the caller rewires)
  virtual bool fold_node_div(std::unique_ptr<NodeDivFold>& /*f*/) { return false; }
  // the node_div folded into this op (fold_node_divs), if any
  virtual NodeDivFold* div_fold() const { return nullptr; }
  // the node_div whose backward this op does whenever the plan is untiled and without checkpoints (TM_SYMCON_DIV)
  virtual NodeDivFold* takes_div(CudaEngineImpl&) const { return nullptr; }
  // a value (not an input) whose gradient backward() may also write (TM_SYMCON_DIV: the folded node_div's rho), so
  // the planner keeps it from this op's backward on; extra_ovw: this op is its first writer (no zeroing pass), and
  // backward must then set it, the whole of it, even when it does not do that work (zero it)
  virtual int bwd_grad_extra() const { return -1; }
  // values other than its output whose *gradient* backward() reads (TM_SYMLIN: the node energy's), kept until then
  virtual void bwd_grad_reads(std::vector<int>&) const {}
  // TM_SYMLIN: a fused readout's shape (false: not one) and its arguments for this call and pass; ro_by: the symmetric
  // contraction whose kernels may do its passes, which then skip when ro_by->ro_fused(E, pass) (a pure function of
  // the plan: the readout's backward runs before the contraction's)
  virtual bool ro_shape(CudaEngineImpl&, SymRoShape&) const { return false; }
  virtual void ro_args(CudaEngineImpl&, bool /*bwd*/, SymRoArgs&) const {}
  virtual bool ro_fused(CudaEngineImpl&, bool /*bwd*/) const { return false; }
  COp* ro_by = nullptr;
  bool extra_ovw = false;
  std::vector<char> overwrite;
  bool ovw(int q) const { return q < int(overwrite.size()) && overwrite[size_t(q)]; }
};

struct CudaEngineImpl {
  const int live_tick_ = ++cuda_detail::NvrtcPrefetch::live_engines();  // (~CudaEngineImpl: the last engine drains NVRTC)
  int device = 0;
  int sh_lmax = 0, n_elements = 0;
  fp r_max = 0;
  double r_max_d = 0;  // the cutoff as given (mace-torch's box around an open system)
  Options opt;
  std::vector<int32_t> present;
  double spline_err = 0;
  std::vector<double> basis_column_scale;
  const void* basis_scale_table=nullptr;
  std::vector<std::string> notices;  // fallbacks taken, reported to Python as TurboMACEWarning
  void notify(const std::string& m) {
    for (const auto& n : notices)
      if (n == m) return;
    notices.push_back(m);
  }
  int64_t subnormal_params = 0;  // subnormal parameter values kept by add_op (TM_FLUSH_SUBNORMAL=0), for the notice
  std::vector<DValue> values;
  std::vector<int> out_values;  // add_output: graph-sized data live to the end of the call
  bool outputs_ready = false;   // the last call's outputs can be read (node_output)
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
    gv.sender.p = skin_rows ? g.row_sender.p : g.sender.p;
    gv.receiver.p = g.receiver.p;  // (an edge moves only within its receiver's row)
    gv.send_edges32.p = skin_rows ? g.send_slots.p : g.send_edges32.p;
    gv.snodes.p = nullptr;
    gv.send_base = 0;
    gv.row_ptr.p = g.row_ptr.p;
    gv.row_end.p = skin_rows ? g.row_end.p : nullptr;
    gv.send_ptr.p = g.send_ptr.p;
    gv.node_perm.p = g.node_perm.p;
    gv.r.p = g.r.p;
    gv.elem_ptr_h = g.elem_ptr_h;
  }
  int64_t version = -1;
  int64_t graph_epoch = 0;  // incremented on every graph rebuild (the fused conv sender pass checks symmetry per epoch)
  bool prepared = false;
  // Why the engine refuses calls (require_usable, checked once per call): kFaultContext, a sticky CUDA
  // error lost this process's CUDA context (only a new process recovers); kFaultHalo, set_halo failed part way (set the
  // halo again or clear it). Every other failure is rolled back (fail) and leaves 0.
  enum { kFaultNone = 0, kFaultContext = 1, kFaultHalo = 2 };
  int fault = kFaultNone;
  cudaStream_t stream = nullptr;
  cublasHandle_t blas = nullptr;
  DBuf<double> g_vec, vir_part, final_node_energy;
  DBuf<unsigned> tail_fin;  // the last-block counter of k_forces_virial_small (TM_TAIL_FOLD)
  DBuf<unsigned> dvec_fin;  // and of k_dvec_vir (TM_DVEC_VIR, #756)
  DBuf<unsigned> tail_cnt;  // k_dvec_vir_forces' tickets and counts (TM_TAIL_FUSE, #746)
  DBuf<int> geometry_error;  // reset and written on the compute stream; checked only on request
  int* geometry_error_h = nullptr;  // pinned host copy of the flag, ready on stream completion
  int* geometry_error_mapped = nullptr;  // Mapped device alias for the folded energy kernel
  // TM_GX_DEFER (#746): compute_io's fixed-point flags (#766), copied to pinned memory behind the call and read after
  // its own synchronisation (conv_gx_flags_enqueue / conv_gx_flags_read); the convs they belong to
  int* gx_flags_h = nullptr;
  std::vector<void*> gx_pending;
  DBuf<fp> scratch;
  int Y_id = 0, r_id = 1, E_id = 2;
  size_t max_shared = 48 * 1024;
  int n_sm = 108;
  bool sm80 = false, sm100 = false;
  bool blas_linears = false;  // pre-Ampere device or PTX image
#if !defined(__HIPCC__)
  // Products on tcgen05 (cuda_tc5.hpp): data-centre Blackwell, plain fp32 (tc5_wanted, tc5_on)
  struct Tc5 {
    // a matrix split and packed for the kernel (tc5_pack): k inputs to n outputs
    struct Pack {
      const unsigned char* w = nullptr;
      const float* f = nullptr;
      int64_t k = 0, n = 0;
    };
    std::string arch;  // NVRTC's target with the instruction (empty: the card has none, or TM_LIN_TC5=0)
    bool tried = false, ready = false;
    cuda_detail::DriverModule module[3];  // one term per output; several; one of 192 inputs
    CUfunction kernel[3] = {};
    // by the fp32 matrix a product names (LinGemm::B, lsm::Term::w), and whether the product transposes it
    std::map<std::pair<const void*, bool>, Pack> packs;
  } tc5;
#endif
  // The opt-in search shares one set of compiled candidates. Graph executables
  // are invalidated separately on each change of launch configuration.
  struct ForwardSchedule {
    enum { Auto, Linear, Slab, Reuse, Pair, Four, Basis, Compact };
    bool mixed = false;
    int mode = Auto, secondary = Auto;
    int64_t atoms = 0, edges = 0, secondary_edges = 0, applied_epoch = -1;
    std::vector<int32_t> elements;
    // Prepared species can include absent elements. Match the live counts
    // used by the calibration cache even when the prepared set stays put.
    std::vector<int64_t> element_offsets;

    bool matches_graph(const CudaEngineImpl& e) const {
      return e.g.N == atoms && e.g.S == 1 && !e.tf32 && e.mixed == mixed &&
             e.present == elements && e.g.elem_ptr_h == element_offsets;
    }
    bool enabled() const { return mode || secondary; }
    int select(const CudaEngineImpl& e) const {
      if (!matches_graph(e)) return Auto;
      auto near = [&](int64_t count) { return e.g.E >= count - count / 16 && e.g.E <= count + count / 16; };
      if (near(edges)) return mode;
      return secondary && near(secondary_edges) ? secondary : Auto;
    }
  } fwd_schedule;
  int replay_warm_calls = 0;  // consecutive uses of gwarm for the extended replay window
  // CUDA graph replay of the whole pipeline (stable staged inputs/outputs); see CudaEngine::compute
  // Lifetime host counters. Capturing a graph records sender selections once.
  // Reusing its executable increments graph_replays without entering backward.
  int64_t graph_captures = 0, graph_replays = 0;
  int64_t sender_fixed = 0, sender_atomic = 0, sender_rows = 0, sender_other = 0, sender_overflows = 0;
  cudaGraphExec_t gexec = nullptr;
  cudaStream_t gstream = nullptr;  // capture needs a non-default stream
  cudaEvent_t ev_in = nullptr, ev_out = nullptr;
  int64_t gkey[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
  int64_t gwarm[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
  bool static_io = false;  // CudaEngine::set_static_io
  bool static_plan_ready = false;  // the previous static launch qualifies for untiled plan reuse
  // the position, energy, force, virial, cell and (edge-array graphs) shift addresses the captured graph uses (static
  // IO), and those of the last graph-eligible call (static IO of edge-array graphs needs two equal calls in a row)
  int64_t gio[7] = {};  // also key the mapped input address when embedding uploads positions
  int64_t io_last[6] = {0, 0, 0, 0, 0, 0};
  DBuf<double> st_pos, st_shift, st_en, st_fo, st_vi, st_ne;
  void drop_graph() {
    fwd_schedule.applied_epoch = -1;
    if (gexec) cudaGraphExecDestroy(gexec);
    gexec = nullptr;
    for (auto& k : gkey) k = -1;
    for (auto& k : gwarm) k = -1;
  }
  // TM_GRAPH_UPDATE=0: destroy and re-instantiate the executable graph whenever it goes stale, instead of
  // keeping it for cudaGraphExecUpdate (readout: a new neighbour-list version usually keeps the graph's
  // topology, so only kernel parameters and addresses change and the update skips the instantiation)
  static bool graph_update() {
    static const bool on = env_on("TM_GRAPH_UPDATE");
    return on;
  }
  // inside compute (new graph, plan or buffers): the captured graph must not be replayed, but its executable
  // stays for an in-place update by the next capture (it is never launched before that update succeeds)
  void stale_graph() {
    fwd_schedule.applied_epoch = -1;
    if (!graph_update()) { drop_graph(); return; }
    for (auto& k : gkey) k = -1;
    for (auto& k : gwarm) k = -1;
  }
  // node_input: device pointer, size and layout (per_system: one row per system, gathered by the graph's
  // system index); st_in: their graph-replay staging copies, st_in_cap: what the captured graph read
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
  // schedule, so buffers that are never live together overlap. A gradient is zeroed when its
  // lifetime starts: before the backward of its first writer (zero_before) or before the backward pass.
  DBuf<fp> arena;
  int64_t plan_key[11] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0};
  int64_t arena_used = 0;  // elements of the arena the current plan needs
  detail::PlacementCache placements;  // offsets of the last plans, for new lists of as many atoms
  // Blocks of receivers (COp::block_rows). TM_CONV_BLOCKS: the number of blocks, 0 or 1 off; unset, one for every
  // 65,536 atoms, at most 8, so that the kernels' last, partly idle waves stay well under 1% of a call. Where the whole
  // graph would not fit in memory otherwise (block_short), 8 blocks of at least 4,096 atoms, before any tiles.
  bool block_short = false;
  int64_t blocks_planned = 0;  // in the current plan (memory_report: conv_blocks)
  int64_t block_size(int64_t N) const;
  // Rows of receivers whose edges' harmonics are in memory at a time (TM_SPH_BLOCKS), 0: those of the whole graph. Where
  // only convolutions in blocks read them, each pass of a convolution makes a block's harmonics anew from the edge
  // vectors, with the arithmetic of k_geom. Unset, only where the graph would not fit otherwise (sph_short). Set by the
  // plan; sph_dry: by the last plan or dry run, for the estimates.
  int64_t sph_rows = 0, sph_dry = 0;
  bool sph_short = false;
  bool sph_whole = false;  // a convolution planned in blocks ran whole: the plans keep the whole graph's from then on
  int64_t sph_slots(int64_t rows, int64_t N, int64_t Ne) const;  // edges whose harmonics are in memory
  int64_t sph_need(int64_t N, int64_t Ne, bool grads) const;  // estimated bytes of the harmonics and their gradient
  void sph_block(int64_t r0, int64_t r1);  // the harmonics of the rows [r0, r1), still indexed by the edge's number
  void sph_all();  // those of the whole graph, for a convolution that cannot take its blocks
  // `way`: which of them the last call took (0 plain, 1 more blocks, 2 the harmonics in blocks too, -1 none), then this
  // one. That way may take 5% more, a third of the margin: the margin is for what the estimate leaves out, and the last
  // call has allocated that. The free memory varies a little between calls (20 MiB with 27,648 atoms on a B200), and the
  // choice must not change with it (every second call took tiles).
  bool blocks_fit(const std::function<int64_t()>& need, double avail, int& way);
  bool domain_fits(int64_t N, int64_t Ne, bool grads, double avail);
  int untiled_way = -1, ckpt_way = -1;  // (of choose_tile_rows and choose_checkpoint)
  // Bytes of the graph's edge arrays that an untiled call has yet to make: after a tiled call the next graph comes
  // without them (counts_only)
  int64_t edges_missing(int64_t Ne) const;
  std::vector<std::vector<std::pair<fp*, int64_t>>> zero_before;  // per op
  std::vector<std::pair<fp*, int64_t>> zero_init;
  bool checkpoint = false;                  // replay each layer's internals before its backward; this call
  bool ckpt_user = false;                   // engine.checkpointing
  int64_t reserve_ext = 0;  // engine.reserve_external: device bytes the caller keeps beside the engine, which
                            // room_held (so every chooser) and the regrow subtract
  // Untiled calls with gradients whose plan does not fit checkpoint automatically (W1): -1 when the untiled plan
  // does not fit (default), 0 never, 1 always (TM_AUTO_CKPT=0/1 sets the initial mode)
  int ckpt_mode = [] {
    const char* e = std::getenv("TM_AUTO_CKPT");
    return e ? (std::string(e) == "0" ? 0 : 1) : -1;
  }();
  int64_t ckpt_key[3] = {-1, -1, -1};
  bool ckpt_chosen = false;
  bool choose_checkpoint(int64_t N, int64_t Ne, bool grads);
  // device bytes a polar (long-range) call still has to allocate for its float64 position, dE/dpos [N, 3] and strain
  // gradient [S, 9] buffers (allocated ones are not in free memory); 0 without long-range ops
  int64_t lr_need_new(int64_t N) const;

  // Receiver tiling of interaction layers. A layer (segment starting at a conv whose other ops are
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
  // graph version, tile_rows, how the lists are held (0 kept, 1 lazy, 2 not built: owned_view, tile_ga) and covered rows
  int64_t tile_key[4] = {-1, -1, -1, -1};
  // owned rows: when a graph of owned_total rows is built, the rows from owned_rows on (input order) are
  // ghosts: they sort after the owned rows, and when every interaction layer is tiled the tiles cover only the
  // owned rows, so the ghosts' per-node layer work is skipped (their layer inputs come from the halo exchange)
  int64_t owned_rows = -1, owned_total = -1;
  bool split_rows(int64_t N) const { return owned_rows > 0 && owned_rows < N && owned_total == N; }
  // Core rows (set_core_rows): the graph is open and holds the surroundings of its first owned_rows atoms, and the energy
  // is that of those atoms. They are sorted as owned rows are. The last layer runs for them alone where it runs in
  // blocks (last_rows); otherwise every row runs, and the other atoms' energies have the weight 0 (repeated_weights).
  bool core = false, core_on = false;  // set; this call
  int core_way = 0;                    // the last such call: 1 the last layer's blocks, 2 weights
  DBuf<double> core_w;
  const double* core_weights(int64_t N);
  bool last_dry = false;  // what the last plan, a dry one too, found for the last layer (last_rows)
  bool last_in_blocks(int64_t N, bool grads);
  int64_t last_end() const { return core_on ? g.n_active : g.N; }  // the rows that the last layer's blocks cover
  bool cover_full = false;  // a conv outside every tiled segment: the tiles cover the ghosts too
  int64_t tile_cover() const;  // rows the tiles cover: g.n_active when the ghosts can be skipped, else g.N
  // the current view is the one tile of a domain's owned rows and holds every edge of the graph (TM_HALO_WHOLE)
  bool owned_view() const;
  bool domain_tile(int64_t rows) const;
  void whole_lists(int64_t rows);  // its sender lists, when build_tiles left them out
  // TM_TILE_ATOMIC: every conv of a tiled call adds its tile's dE/dH to the senders in the receiver pass, and so do the
  // tile's forces, as in an untiled call. No per-edge dE/dH rows (choose_ghbuf) and no sender lists of the tiles then
  bool tiles_atomic(int64_t rows);  // for tiles of so many rows, with the offload chosen (h_offload)
  bool tile_ga = false;             // this call
  bool whole_view = false;     // set by a conv while it runs that tile as an untiled graph
  DBuf<fp> tile_arena;
  struct TSeg {
    int first = 0, last = 0;
    std::vector<int> local, proxied, replay, fwd_gather, fwd_scatter, bwd_gather, gprox;
    std::vector<int> keep;  // local values the backward reads, kept graph-sized instead of replayed
    // host keep (W2, TM_TILE_HOST): replaying layer values (in keep too) held in a two-tile device ring and copied
    // to pinned host memory per tile in the forward and back in the backward; tiles whose copy runs skip the
    // replayed ops in hk_skip (the conv chain producing them), the others replay everything into the ring
    std::vector<int> hkeep, hk_skip;
    std::vector<int64_t> hk_off;  // per hkeep value: elements into the layer's row block (a tile row holds hk_w values)
    int64_t hk_w = 0;             // widths of the layer's hkeep values summed
    double hk_cost = 0.0;         // widths of the ops its host keep lets a tile skip (ranks layers for a partial keep)
    std::vector<int64_t> d_off, g_off;  // per value: offset of its tile buffer (-1: none)
    std::vector<int64_t> d_off_b;       // local values: data buffer in the backward pass (replayed values)
    // local gradients zeroed (offset, width) just before the backward of op j inside a tile, and the op
    // before whose backward the local energy gradient is seeded (tile buffers overlap by lifetime)
    std::map<int, std::vector<std::pair<int64_t, int64_t>>> zero_at;
    int seed_at = -1;
    std::vector<std::pair<fp*, int64_t>> zero_block;  // graph-sized gradients first written in the block
    bool seed_energy = false;  // the energy value is local: seed its gradient per tile
    // the last layer of a call with gradients (TM_TILE_LAST): nothing after it reads its values, so a tile's backward
    // follows its forward. The forward pass leaves the layer out, and its replay runs every op, once per tile
    bool once = false;
    // the layer does not fit, and its tiles are soon computed again in the backward pass (COp::tile_basis)
    bool again = false;
  };
  std::vector<TSeg> tsegs;
  std::vector<int> tseg_first, tseg_last;  // per op: tiled segment starting / ending at it, or -1
  // The last layer of a large untiled call in blocks of receivers (TM_LAST_BLOCKS). Nothing after it reads its values, so
  // one block's backward can follow its forward, and the layer's values and their gradients, the widest left at the peak
  // of a call, take one block's memory (last_mem, in the arena during the layer's backward). The forward pass leaves the
  // layer out. The convolution and the linear map after it run as in any blocks of receivers, with the kernels of a whole
  // graph, and the other ops on a view of the block's rows.
  TSeg last;
  int64_t last_rows = 0;  // rows in a block, 0: the layer runs as the others do
  fp* last_mem = nullptr;
  template <class Zero, class Prof>
  void last_layer(const Zero& zero, Prof& prof);
  std::vector<fp*> grad_glob;              // per value: its graph-sized gradient buffer (planned values)
  bool energy_tiled = false;
  // every conv is tiled and nothing else reads Y: harmonics and dE/dY live per tile only
  bool y_tiled = false;
  // Alchemical weights (set_alchemical_weights): alch_on while set (caller order, device: alch_uwn [N],
  // alch_uwe [E]); alch is this call's flag, read by the ops (weighted edge_sum and ZBL kernels, no node_div fusion,
  // no fused conv sender pass). Per call, internal order: alch_wn, alch_we, dE/dedge_w alch_ge (the weighted kernels
  // add to it in the backward pass), and the weighted node energies alch_en.
  // Nonuniform repeated classes weight the energy and its seed only. No
  // edge weights, edge gradients, or alchemical receiver kernels are needed.
  const double* repeated_weights = nullptr;
  int64_t repeated_n = 0;
  bool alch_on = false, alch = false, alch_grad_ready = false;
  int64_t alch_N = 0, alch_E = 0;
  DBuf<double> alch_uwn, alch_uwe, alch_wn, alch_we, alch_ge, alch_en;
  int64_t tile_max_edges = 0;
  DBuf<int32_t> tile_rcv;  // receivers of the current tile's edges when the graph-sized array is dropped
  DBuf<fp> tile_y, tile_gy;
  std::vector<int64_t> row_ptr_h;  // host copy of the internal row_ptr (tile edge ranges)
  void build_tiles();  // on the device: each tile's edges stable-sorted by sender
  void build_sender_lists(int64_t R, const std::vector<int64_t>& seg, std::vector<Tile>& out, DBuf<int32_t>& snodes,
                          DBuf<int64_t>& sptr, DBuf<int32_t>& sedges, int64_t rows = -1,
                          const int32_t* transpose = nullptr);
  // Untiled runs: the conv sender pass in blocks of this many receivers (0: one pass), each block's senders
  // over its own edges as tiles do; better cache reuse of the receivers' gradients, for 4 bytes per edge
  // Regenerated edges (engine.regen_edges): with the cell list of the neighbour search that built the graph
  // (set_cell_list), fully tiled plans drop the stored senders and image shifts and rebuild each tile's in the
  // same order whenever a pass needs them (tile_edges).
  int regen_mode = -1;  // -1: when tile lists are built lazily (memory is tight), 0 never, 1 always
  // Regenerate once (TM_REGEN_ONCE round 2): a call that would regenerate a counts-only graph's edges in every
  // pass (two forward, two backward per tile at two layers) instead materialises them once (materialise_edges: one
  // regeneration pass, 5 bytes per edge kept) when that fits beside the plan, the next counts-only neighbour search and
  // a reserve (choose_regen_once). The edges are the same in the same order, so results are bit-identical. Later calls on
  // the same graph keep them while that holds, and a call that regenerates instead frees them.
  // 0 off, 1 when it fits (default; it was opt-in until the capacity runs of 17 November), 2 always (tests).
  int regen_once_mode = [] {
    const char* e = std::getenv("TM_REGEN_ONCE");
    return e && *e ? std::max(0, std::min(2, std::atoi(e))) : 1;
  }();
  bool choose_regen_once(int64_t N, int64_t Ne, bool grads, int64_t rows);
  int64_t made_edges_held() const;  // bytes of the edges made by an earlier call, which this one may keep or free
  bool regen_once_fits(int64_t N, int64_t Ne, bool grads, int64_t rows, double room, bool debug);
  bool regen_once_possible(int64_t Ne, bool grads, int64_t rows) const;
  bool regen_want = false;  // this call: regenerate if the plan is fully tiled
  bool regen_active = false;
  int64_t cells_version = -1;
  DBuf<double> cl_xw;  // wrapped positions of the search (the unwrapped ones are not kept, W1)
  DBuf<int32_t> cl_sys, cl_bin, cl_order, cl_bstart;  // the search's int64 indices as int32
  DBuf<int32_t> cl_wrap, cl_inv;
  DBuf<char> cl_tab;
  double cl_cut = 0;
  bool cl_self = false;
  DBuf<unsigned long long> rg_key, rg_key2;
  DBuf<int32_t> rg_val, rg_val2, rg_snd, rg_sh, tile_snd, tile_sh;
  DBuf<int32_t> tile_snd1, tile_sh1;  // second set: the host offload's prefetch prepares the next tile's edges here
  DBuf<int64_t> rg_seg;
  DBuf<char> rg_tmp;
  const int32_t* cur_tile_sh = nullptr;  // the current tile's regenerated image shifts (tile_sh or tile_sh1)
  // regenerate tile t's edges into edge set b (0: tile_snd/tile_sh, 1: tile_snd1/tile_sh1) and bind them
  void tile_edges(const Tile& t, int b = 0);
  // Domain decomposition: this engine holds one rank's atoms, owned ones (receivers) and ghosts within one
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
    // polar models: sums over the ranks of device doubles (pointer, count), in place, and whether this rank
    // adds the terms every rank computes alike (the per-k-vector strain terms) to its strain derivatives
    std::function<void(uintptr_t, int64_t)> allreduce;
    bool lr_first = true;
  } halo;
  // `during` (first round only): run on this thread after the pack while the callback moves the rows on another
  // (TM_HALO_OVERLAP); its work must not touch the exchanged rows, and is queued before the round's unpack
  void halo_exchange(int v, bool reverse, const std::function<void()>& during = {});
  // TM_HALO_OVERLAP, read per call: 0 off; 1 interior/boundary node order and the conv overlapping its
  // exchanges with its interior rows; 2 the same order without the overlap (A/B, bit-identical to 1)
  int hx = 0;
  int hx_user = -1;  // set_halo_overlap: the mode when TM_HALO_OVERLAP is not set (-1: off)
  bool domain_tiled = false;  // the last call's owned rows ran in tiles, not counting the overlap's own two
  bool hx_now = false;   // the op being run does this layer's exchange itself (set by the main loops, cleared by it)
  // TM_CONV_BWD_FUSE (#746), per call: dv_on, the convs' backward kernels add each edge's dE/dvec to g_vec themselves
  // (zeroed at the backward's start) instead of writing dE/dY and dE/dr; dv_pend_y / dv_pend_r, some op wrote dE/dY
  // or dE/dr rows, which the dE/dvec pass then adds (dvec_edge's acc mode)
  bool dv_pair = false;  // basis reverse has consumed the other convolution's scalar and vector gradients
  bool dv_on = false, dv_pend_y = false, dv_pend_r = false;
  bool dv_first = false;  // no fused writer has run yet this call (the first may set dE/dvec, zeroed, instead of adding)
  int64_t dv_calls = 0;
  bool dv_y_zeroed = false;
  int dv_y_stride = 0;  // Physical gradient row width, set before the first writer. Forward Y stays full width.
  // dE/dY is allocated before the backward has chosen that width. Where the compact receiver may run
  // (CConv::compact_gy_ok) a call starts with the room for its four columns, and gy_room makes the rest before the
  // first writer of whole rows (TM_GY_ROOM=0: whole rows from the start). The buffer only grows, so an engine whose
  // calls write whole rows allocates twice in its first call and never again.
  bool gy_short() const {
    static const bool on = env_on("TM_GY_ROOM") && env_int("TM_CONV_BWD_FUSE", 1) != 0;
    return on && (sm80 || sm100) && sh_lmax == 3 && values[size_t(Y_id)].cols == 16 && !checkpoint &&
           !active_tile_rows && !lr && !alch && !halo.on && grad_out_values.empty();
  }
  void gy_room() {  // (only before the first write of a call: a growing buffer loses what it held)
    DValue& Y = values[size_t(Y_id)];
    if (!Y.needs_grad || Y.grad.p != Y.grad.own.p || Y.grad.own.n >= size_t(g.E * Y.cols)) return;
    Y.grad.ensure(size_t(g.E * Y.cols));
    stale_graph();  // a captured graph holds the old address
  }
  void dv_zero_y() {  // (once per call, before the first backward that writes the rows)
    dv_pend_y = dv_pend_r = true;
    if (y_tiled) {  // (the current tile's rows: tile_sph)
      const int64_t e0 = tile_e0(), ne = row_ptr_h[size_t(gv.n0 + gv.N)] - e0;
      values[size_t(Y_id)].grad.p = tile_gy.p - e0 * dv_y_stride;
      if (!std::exchange(dv_y_zeroed, true) && ne)
        CK(cudaMemsetAsync(tile_gy.p, 0, sizeof(fp) * size_t(ne) * dv_y_stride, stream));
      return;
    }
    if (dv_y_zeroed) return;
    dv_y_zeroed = true;
    if (dv_y_stride == int(values[size_t(Y_id)].cols)) gy_room();
    if (fp* p = values[size_t(Y_id)].grad.p; p && g.E)
      CK(cudaMemsetAsync(p, 0, sizeof(fp) * size_t(g.E) * dv_y_stride, stream));
  }
  bool hx_done = false;  // backward: the op did the reverse exchange
  cudaEvent_t hx_ev = nullptr;
  DBuf<int32_t> hx_iota;
  int64_t hx_calls[2] = {0, 0};  // overlapped forward / reverse exchanges (memory_report: halo_overlap_fwd/_bwd)
  // Warm-up: mode 1 overlaps only once an earlier call of this engine ran in the overlap's node order (hx_ran, set
  // when such a call reaches its forward pass; hx_warm, at the next call's start). The first call runs as mode 2 (the
  // same order and tiles, so the same bits): it loads cuBLAS's kernels on first use and sets up its workspaces. With
  // copy-engine P2P (NCCL_P2P_USE_CUDA_MEMCPY=1) that first-use work inside the overlapped interior tiles can
  // deadlock against NCCL's proxy thread
  bool hx_ran = false, hx_warm = false;
  // TM_HALO_TIME=1, read per call: per exchange round, the GPU's wait for the halo between two events on the
  // stream: from the pack (or, overlapped, the end of `during`'s work) to the unpack, i.e. the exchange's exposed
  // time; and the callback's wall time. Totals (fwd, bwd) in memory_report (halo_gap_*_us, halo_cb_us,
  // halo_rounds); the pairs are read when complete (hxt_drain: at the next call's start and in memory_report)
  bool hxt = false;
  struct HxtPair {
    cudaEvent_t a = nullptr, b = nullptr;
    int dir = 0;
  };
  mutable std::vector<HxtPair> hxt_pool;
  mutable size_t hxt_used = 0;
  mutable double hxt_gap_ms[2] = {0, 0}, hxt_cb_ms = 0;
  mutable int64_t hxt_rounds = 0;
  void hxt_drain() const {
    for (size_t k = 0; k < hxt_used; ++k) {
      float ms = 0;
      if (cudaEventSynchronize(hxt_pool[k].b) == cudaSuccess &&
          cudaEventElapsedTime(&ms, hxt_pool[k].a, hxt_pool[k].b) == cudaSuccess)
        hxt_gap_ms[hxt_pool[k].dir] += ms;
    }
    hxt_used = 0;
  }
  HxtPair& hxt_next(int dir) {
    if (hxt_used == hxt_pool.size()) {
      HxtPair p;
      CK(cudaEventCreate(&p.a));
      CK(cudaEventCreate(&p.b));
      hxt_pool.push_back(p);
    }
    HxtPair& p = hxt_pool[hxt_used++];
    p.dir = dir;
    return p;
  }
  // whether op i may do its own exchange: overlap on, a 3-class graph, untiled op, its one exchanged value its input 0
  bool hx_delegate(int i) const;
  // tiled layer starting at op i (a domain's owned rows: tiles cut at n_interior, cuda_engine.cu): the interior tiles
  // run beside its one exchange (forward), the boundary tiles first and the interior ones beside the return (backward);
  // not with host offload or host keep, whose buffers follow the tile order (hx_order: the same tile order, mode 2)
  bool hx_tiled(int i) const;
  bool hx_order(int i) const;
  // node values exchanged at op: in a layer after the first, the values op reads at edges' senders (conv's
  // features, edge_mlp's sender term), at their first such reader; with a halo set, or regardless (`any`)
  std::vector<int> halo_values(int op, bool any = false) const;
  void check_regen();  // TM_REGEN_CHECK: every tile's regenerated edges against the stored ones
  int64_t sender_chunk = 0;
  std::vector<Tile> chunks;
  DBuf<int32_t> c_snodes, c_sedges;
  DBuf<int64_t> c_sptr;
  int64_t chunk_key[2] = {-1, -1};
  void build_chunks(int64_t R) {  // R: sender_chunk, or gh_chunk (TM_CONV_GHBUF)
    // A negative caller version forces a rebuild every time. Reusing that sentinel can
    // otherwise carry sender ids and offsets into an unrelated graph of the same size.
    if (chunk_key[0] == graph_epoch && chunk_key[1] == R && !chunks.empty()) return;
    const int64_t T = (g.N + R - 1) / R;
    std::vector<int64_t> seg(size_t(T + 1));
    for (int64_t t = 0; t < T; ++t) seg[size_t(t)] = row_ptr_h[size_t(t * R)];
    seg[size_t(T)] = g.E;
    build_sender_lists(R, seg, chunks, c_snodes, c_sptr, c_sedges, -1, g.has_transpose ? g.send_edges32.p : nullptr);
    chunk_key[0] = graph_epoch;
    chunk_key[1] = R;
  }
  // Memory/speed trade-offs, each on its own switch:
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
  // grow_tiles (W2, TM_TILE_GROW=0 off): grow tiles the 15% margin held under 32k rows within half the headroom above
  // 2 GiB, and once more from the free memory measured after the first call (the regrow), as near the limit
  bool grow_tiles = env_on("TM_TILE_GROW");
  bool lazy_lists = false;
  DBuf<int32_t> lz_keys, lz_vals, lz_flag, ts_snodes, ts_sedges;
  DBuf<int64_t> lz_idx, ts_sptr;
  DBuf<int32_t> ts_snodes1, ts_sedges1;  // second set (host offload prefetch: the next tile's lists)
  DBuf<int64_t> ts_sptr1;
  int64_t ts_n[2] = {0, 0};              // senders in each set
  int64_t ts_base[2] = {0, 0};           // id base of each set (tile-local ids, the tile's first edge)
  DBuf<char> lz_tmp;
  // lazy_lists: this tile's sender lists into set b (0: ts_*, 1: ts_*1) and the view; senders of its edges by the
  // global edge id (nullptr: gv.sender)
  void tile_lists(const Tile& t, int b = 0, const int32_t* snd = nullptr, bool now = false);  // now: kept lists too
  void bind_lists(int b);  // the view's sender lists from set b
  bool choose_lazy(int64_t N, int64_t Ne, bool grads, int64_t rows, bool quiet = false);
  void tile_view(const Tile& t) {
    gv.N = t.n1 - t.n0;
    gv.n0 = t.n0;
    gv.NH = g.N;
    gv.E = g.E;
    gv.species.p = g.species.p + t.n0;
    gv.species_all.p = g.species.p;
    gv.row_ptr.p = g.row_ptr.p + t.n0;
    gv.row_end.p = nullptr;
    gv.node_perm.p = g.node_perm.p + t.n0;
    gv.sender.p = g.sender.p;
    gv.receiver.p = g.receiver.p;
    gv.r.p = g.r.p;
    gv.snodes.p = t_snodes.p + t.snode_off;
    gv.send_ptr.p = t_sptr.p + t.sptr_off;
    gv.send_edges32.p = t_sedges.p;
    gv.n_snd = t.nsnd;
    gv.send_base = 0;  // (kept lists hold global ids)
    gv.elem_ptr_h.resize(g.elem_ptr_h.size());
    for (size_t k = 0; k < g.elem_ptr_h.size(); ++k)
      gv.elem_ptr_h[k] = std::min(std::max(g.elem_ptr_h[k], t.n0), t.n1) - t.n0;
  }
  // point local and proxied values of a tiled segment at their tile buffers, or proxied ones back
  // Kept values live in their graph-sized keep buffers tile by tile: the current tile's rows at
  // gv.n0 * width, in the tile's own block layout, so the forward writes them and the backward reads them in
  // place (no copies). Nothing reads a keep buffer in graph row order.
  void bind_local(const TSeg& ts, fp* base, bool bwd) {
    for (int v : ts.local) {
      const int64_t d = bwd ? ts.d_off_b[size_t(v)] : ts.d_off[size_t(v)];
      values[size_t(v)].data.p = d >= 0 ? base + d : nullptr;
      values[size_t(v)].grad.p = ts.g_off[size_t(v)] >= 0 ? base + ts.g_off[size_t(v)] : nullptr;
    }
  }
  void bind_proxied(const TSeg& ts, fp* base, bool on) {
    for (int v : ts.proxied) {
      values[size_t(v)].data.p = on ? base + ts.d_off[size_t(v)] : data_cur[size_t(v)];
      if (ts.g_off[size_t(v)] >= 0)
        values[size_t(v)].grad.p = on ? base + ts.g_off[size_t(v)] : grad_glob[size_t(v)];
    }
  }
  void tile_bind(const TSeg& ts, bool on, bool bwd = false) {
    bind_local(ts, tile_arena.p, bwd);
    if (on) {
      const size_t ti = size_t(&ts - tsegs.data());
      const bool dev = hk_dev_tile(ti, size_t(cur_tile));  // device keep: the tile's own block (round 2)
      for (int v : ts.keep) {
        const auto h = std::find(ts.hkeep.begin(), ts.hkeep.end(), v);
        if (h != ts.hkeep.end() && dev)
          values[size_t(v)].data.p = hk_dev_at(ti, size_t(cur_tile), ts.hk_off[size_t(h - ts.hkeep.begin())], gv.N);
        else
          values[size_t(v)].data.p =
              keep_glob[size_t(v)] + (h != ts.hkeep.end() ? (cur_tile & 1) * hk_rows * values[size_t(v)].width()  // host keep: ring slot
                                                          : gv.n0 * values[size_t(v)].width());
      }
    }
    bind_proxied(ts, tile_arena.p, on);
  }
  // harmonics of the tile's edges into tile_y (and, in the backward pass, a zeroed tile_gy), bound as
  // value Y with the tile's first edge at row 0
  void tile_sph(const Tile& t, bool bwd);
  // every op that reads edge geometry is tiled: vec, r, dE/dr and dE/dvec live per tile, forces and the
  // per-atom virial are accumulated tile by tile
  bool geo_tiled = false;
  DBuf<double> tile_vec, tile_r, tile_dvec, f_int, w_node;
  // node_virial: -1 (default) keep the per-atom virial buffer unless tile lists are built lazily, 0 never (each
  // tile adds its receivers' virials to per-system sums; up to 64 systems), 1 always
  int node_virial = -1;
  bool vir_per_sys = false;
  DBuf<double> tile_w, vir_acc;
  DBuf<fp> tile_gr;
  // The tiled layer whose backward pass runs: one of its convs adds dE/dvec to tile_dvec itself (tile_dv, as dv_on for an
  // untiled call), the ops that read the harmonics (tile_y_reads), and whether each of them zeroes dE/dY before it writes
  // there (tile_y_self, dv_zero_y for each tile)
  bool tile_dv = false, tile_y_self = false;
  int tile_y_reads = 0;
  int64_t tile_dv_calls = 0, tile_compact_calls = 0;
  void tile_dv_set(const TSeg& ts) {
    static const bool on = env_int("TM_CONV_BWD_FUSE", 1) != 0;
    bool any = false;
    tile_y_reads = 0;
    tile_y_self = true;
    for (int j = ts.first; j <= ts.last; ++j) {
      COp& op = *ops[size_t(j)];
      // (a layer whose forward pass runs in its backward pass has not chosen in this call yet)
      any = (ts.once ? op.tile_choose(*this) : op.tile_dv()) || any;
      const int reads = int(std::count(op.in.begin(), op.in.end(), Y_id)) + (op.bwd_grad_extra() == Y_id);
      tile_y_reads += reads;
      tile_y_self = tile_y_self && (!reads || op.dv_self());
    }
    tile_dv = on && any && geo_tiled && y_tiled && !alch && !halo.on && !sh_yzx && sh_lmax <= 4;
    if (tile_dv) ++tile_dv_calls;
  }
  // displacement vectors and dE/dvec by global edge id: the whole graph's, or the current tile's
  int64_t tile_e0() const { return row_ptr_h[size_t(gv.n0)]; }
  const double* edge_vec() const { return geo_tiled ? tile_vec.p - 3 * tile_e0() : g.vec.p; }
  double* edge_dvec() const { return geo_tiled ? tile_dvec.p - 3 * tile_e0() : g_vec.p; }
  // per-edge spline locations of the NVRTC conv passes (TM_CONV_LOC, cuda_conv.cu): row index and (t, 1/h) pairs of
  // the current view's edges; graph-sized untiled, tile-sized tiled (conv_loc_prepare)
  DBuf<double> zbl_dv;  // ZBL dV/dr per edge from the forward, read by its backward (TM_ZBL_DV)
  DBuf<int32_t> loc_q;
  DBuf<fp> loc_t;
  // (TM_CONV_ORDER) the forward's per-position records: each receiver's edges in spline-row order, [3][loc_q.n]
  // (edge, sender, row) and their (t, 1/h) pairs
  DBuf<int32_t> loc_o;
  DBuf<fp> loc_ot;
  // This call's records: in those two buffers, or (TM_EDGE_SHARE) in dE/dvec's, for calls whose backward pass does not
  // read them: [2 ord_n] (t, 1/h), then [3][ord_n]
  bool ord_shared = false;
  int64_t ord_n = 0;
  int32_t* ord = nullptr;
  fp* ord_t = nullptr;
  static int64_t ord_rows(int64_t Ne) { return (Ne + 3) / 4 * 4; }
  void bind_order() {
    ord = nullptr;
    ord_t = nullptr;
    if (ord_shared) {
      ord_n = ord_rows(g.E);
      ord_t = reinterpret_cast<fp*>(g_vec.p);
      ord = reinterpret_cast<int32_t*>(ord_t + 2 * ord_n);
    } else if (loc_o.p && loc_ot.p) {
      ord_n = int64_t(loc_q.n);
      ord = loc_o.p;
      ord_t = loc_ot.p;
    }
  }
  // dE/dvec for this graph, with the slot inactive edges read and room for the records that share it
  void gvec_room() {
    const double* const p = g_vec.p;
    g.loan = {};  // (a loan would outlive the old block)
    size_t n = size_t(3 * (g.E + 1));
    if (ord_shared) n = std::max(n, size_t(ord_rows(g.E)) * (2 * sizeof(fp) + 3 * sizeof(int32_t)) / sizeof(double));
    g_vec.ensure(n);
    if (p && g_vec.p != p) stale_graph();  // a captured graph holds the old address
  }
  void lend_scratch(int64_t N, int64_t Ne);
  // (#760, TM_FUSE bit 2) the full view's locations in loc_q/loc_t: pipeline run loc_seq (counted per pipeline), for
  // spline provider R and sender arrays snd/sp; a conv pass that finds them current skips k_conv_loc
  int64_t loc_seq = 0;
  struct {
    int64_t seq = -1;
    const void *R = nullptr, *snd = nullptr, *sp = nullptr, *q = nullptr;
  } loc_key;
  int64_t loc_held() const {
    return int64_t((loc_q.n + loc_o.n) * sizeof(int32_t) + (loc_t.n + loc_ot.n) * sizeof(fp));
  }
  // fixed-point dE/dH sums of the conv receiver passes (#766, cuda_conv.cu): one buffer for every conv,
  // [H rows * in_dim][1 fp32 or 2 fp64 words] (flags in CConv::gx_bad), sized by conv_gx_prepare for untiled
  // calls whose convs all take that pass (gx_plan), which then need no per-edge dE/dH rows (choose_ghbuf)
  DBuf<unsigned long long> gx_sum;
  bool gx_plan = false;
  int64_t gx_held() const { return int64_t(gx_sum.n * sizeof(unsigned long long)); }
  // dead skin slots (#756, edge_dead_radius): k_geom writes no vec or Y row for them, so those buffers are zeroed once
  // per allocation (block address and size; [0] g.vec, [1] Y's data), and forgotten where they are freed
  const void* dead_zeroed[2] = {nullptr, nullptr};
  size_t dead_zeroed_n[2] = {0, 0};
  double r_dead = 0;  // this call's: +inf when no slot is skipped
  // TM_SKIN_ROWS: this call's geometry moves each row's active edges to its front (k_geom_rows). rows_epoch is the
  // graph whose arrays hold that order. active_count edges were active at the first call of graph active_epoch. The
  // kernel choices use it (live()) in place of the stored count: a value fixed per graph keeps a graph's schedule.
  bool skin_rows = false;
  int64_t rows_epoch = -1, active_epoch = -1, active_count = 0;
  int64_t rows_no_room = -1;  // the graph whose arrays did not fit in memory: its calls keep the list order
  int64_t live() const { return skin_rows && active_epoch == graph_epoch ? active_count : g.E; }
  int64_t edge_slots() const { return g.E + (skin_rows ? 1 : 0); }  // with the slot inactive edges read
  // Whether a graph of S structures takes the schedules tuned on single ones. They need the whole graph in one view and
  // read no system index, so on SM100 batches with as many atoms take them too (TM_BATCH_SCHEDULES=0: they do not).
  bool single_schedules(int64_t S) const {
    static const bool batches = env_int("TM_BATCH_SCHEDULES", 1) != 0;
    return S == 1 || (S > 1 && sm100 && batches);
  }
  bool single_schedules() const { return single_schedules(g.S); }
  int64_t given_version = -1;  // set_list_cutoff: the radius of the list with this graph version
  double given_cutoff = 0;
  DBuf<unsigned long long> active_total;
  bool skin_rows_ready(int64_t N, int64_t Ne, int64_t S, uintptr_t positions, uintptr_t shifts, uintptr_t packed_input,
                       int64_t packed_words);
  const double* cur_pos = nullptr;
  const double* cur_shifts = nullptr;
  // integer image shifts: set per call; shifts are then int32 indices and the vectors are
  // indices times these row-vector cells (S x 3 x 3) of the receiver's system
  const double* image_cells = nullptr;
  bool graph_only = false;  // prepare_graph: rebuild (and keep the image shifts), then return
  uintptr_t counts_in = 0;  // prepare_graph_counts: the search's per-atom degrees (device int64), else 0
  // prepare_graph_search: the engine's own search of a small list, written straight into the graph's arrays
  struct Search {
    static constexpr int64_t max_atoms = 4096;  // (cuda_nl_prep_small)
    DBuf<char> work;                            // bins, order, degrees, wrapped positions and wraps of the search
    DBuf<int64_t> bin_start;
    DBuf<int32_t> inv;
    int64_t* host = nullptr;  // page-locked: row_ptr [N + 1], then the search's status [4]
    int64_t host_n = 0;
    // the input the node arrays on the device were sorted from, while they belong to graph `epoch`
    std::vector<int32_t> species, system;
    std::vector<int64_t> elem_ptr;
    int64_t epoch = -1;
    bool wide = false;   // the last list had an image index outside [-1, 1]
    bool built = false;  // this call's graph arrays are filled: compute() takes them as they are
    int64_t calls = 0, node_sorts = 0;  // (tests)
    Search() = default;
    Search(const Search&) = delete;
    Search& operator=(const Search&) = delete;
    ~Search() {
      if (host) cudaFreeHost(host);
    }
  } srch;
  int64_t search_graph(int64_t N, int64_t S, uintptr_t pos, uintptr_t system64, uintptr_t tab, int64_t total_bins,
                       double cutoff, const int32_t* species, const int32_t* system);
  uintptr_t counts_ghost_in = 0;  // and, for a domain, each owned atom's ghost neighbours (boundary rows), else 0
  // positions (device float64 [N, 3], input order) for the spatial node order of the next device graph build:
  // compute()'s positions, or set_order_positions before prepare_graph(_counts); cleared after each build
  const double* order_pos = nullptr;
  void materialise_edges();  // counts-only graph -> senders and image shifts of every edge, by regeneration
  // give back the node arena and tile buffers; the next plan sizes them again
  int64_t large_held() const {
    int64_t b = 0;
    for (const auto& op : ops) b += op->large_held();
    return b;
  }
  int64_t lists_held() const {
    int64_t b = 0;
    for (const auto& op : ops) b += op->lists_held();
    return b;
  }
  // The large optional buffers were sized beside the plan of a graph of about this size: a plan for a larger or a
  // much smaller one, or the first with gradients, starts without them.
  int64_t large_key[3] = {0, 0, 0};
  void large_check(int64_t N, int64_t Ne, bool grads) {
    auto moved = [](int64_t a, int64_t b) { return a > b + b / 64 || a < b / 2; };
    if (!moved(N, large_key[0]) && !moved(Ne, large_key[1]) && int64_t(grads) <= large_key[2]) return;
    for (auto& op : ops) op->release_large(*this);
    large_key[0] = N;
    large_key[1] = Ne;
    large_key[2] = grads;
  }
  void release_workspace() {
    outputs_ready = false;
    for (auto& op : ops) op->release_large(*this);
    arena = DBuf<fp>();
    gh_edge = DBuf<fp>();
    gx_sum = DBuf<unsigned long long>();
    gh_sub_free();
    gh_key[0] = -1;
    tile_arena = DBuf<fp>();
    tile_y = DBuf<fp>();
    tile_gy = DBuf<fp>();
    tile_rcv = DBuf<int32_t>();
    tile_vec = DBuf<double>();
    tile_r = DBuf<double>();
    tile_dvec = DBuf<double>();
    tile_gr = DBuf<fp>();
    loc_q = DBuf<int32_t>();
    loc_t = DBuf<fp>();
    loc_o = DBuf<int32_t>();
    loc_ot = DBuf<fp>();
    g.release_scratch();
    g.release_rows();
    rows_epoch = -1;
    g.sender_keep = DBuf<int32_t>();
    g.ishp_keep = DBuf<uint8_t>();
    hk_dev = DBuf<fp>();
    for (auto* b : {&h_slot, &h_owner, &h_stamp, &h_miss, &h_midx, &h_free, &h_fidx, &h_flist, &h_csp, &h_csnd, &h_cnt,
                    &h_head, &h_mrow})
      *b = DBuf<int32_t>();
    h_stat = DBuf<unsigned long long>();
    h_tmp = DBuf<char>();  // (the pinned host buffer is host memory: kept for the next call)
    plan_key[0] = -1;
    drop_graph();
  }
  // Also what the last graph and its cell list left: these buffers only grow, and the graphs that follow may be far
  // smaller. The next call needs a new graph, as after a failed one.
  void release_graph() {
    release_workspace();
    cudaEvent_t const ev = g.scr_ev;
    g = DGraph();
    g.scr_ev = ev;
    for (DValue& v : values)
      if (v.kind == Kind::Edge) v.data = Slot(), v.grad = Slot();
    for (auto* b : {&g_vec, &f_int, &w_node, &tile_w, &vir_acc, &vir_part, &final_node_energy, &atom_w, &zbl_dv, &cl_xw,
                    &st_pos, &st_shift, &st_en, &st_fo, &st_vi, &st_ne})
      *b = DBuf<double>();
    for (auto* b : {&t_snodes, &t_sedges, &c_snodes, &c_sedges, &ts_snodes, &ts_sedges, &ts_snodes1, &ts_sedges1,
                    &lz_keys, &lz_vals, &lz_flag, &rg_val, &rg_val2, &rg_snd, &rg_sh, &tile_snd, &tile_sh, &tile_snd1,
                    &tile_sh1, &cl_sys, &cl_bin, &cl_order, &cl_bstart, &cl_wrap, &cl_inv})
      *b = DBuf<int32_t>();
    for (auto* b : {&t_sptr, &c_sptr, &ts_sptr, &ts_sptr1, &lz_idx, &rg_seg}) *b = DBuf<int64_t>();
    for (auto* b : {&lz_tmp, &rg_tmp, &cl_tab}) *b = DBuf<char>();
    for (auto* b : {&rg_key, &rg_key2}) *b = DBuf<unsigned long long>();
    scratch = DBuf<fp>();
    dead_zeroed[0] = dead_zeroed[1] = nullptr;
    version = cells_version = tile_key[0] = srch.epoch = -1;
    prepared = false;
    forget_choices();
  }
  // One workspace for engines that compute one after the other (CudaEngineT::share_workspace): the buffers of
  // each_workspace hold nothing that a later call needs, and move to the engine that computes (take_workspace)
  struct SharedWorkspace {
    std::mutex busy;                   // one engine's call at a time
    CudaEngineImpl* holder = nullptr;  // the engine that has the buffers
  };
  std::shared_ptr<SharedWorkspace> shared_ws;
  // when another engine took the buffers: their addresses and sizes, and the values that pointed into them
  std::vector<std::pair<const void*, size_t>> ws_lent;
  std::vector<std::tuple<Slot*, fp*, size_t>> ws_views;
  void take_workspace();
  void leave_workspace();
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
  bool auto_tile = true;          // tile only when the untiled plan does not fit
  int64_t active_tile_rows = 0;   // what the current plan uses
  int64_t choose_key[4] = {-1, -1, -1, -1}, chosen_rows = 0;
  // the estimate-based tile size was a fallback (nothing met the margin); the next call regrows the tiles from
  // the device memory actually left free once
  bool chosen_fallback = false, regrown = false;
  int64_t last_free_after = -1;  // device memory free at the end of the last fallback-tiled call
  // what the estimate of a fully tiled plan (tiled_need) may leave out: set by compute() before the choosers (forces
  // go straight into the caller's array; systems in the call) and by choose_tile_rows (no per-atom virial buffer)
  bool est_f_given = false, est_wnode_free = false;
  int64_t est_S = 0;
  // Keep instead of replay: the tile values a tiled layer's backward reads are copied out to
  // graph-sized buffers in the forward pass and back in the backward pass, so no tile replays its forward.
  // keep_mode -1: when the plan with them fits (default), 0: always replay, 1: always keep.
  int keep_mode = [] {
    const char* e = std::getenv("TM_TILE_KEEP");
    return e ? (std::string(e) == "0" ? 0 : 1) : -1;
  }();
  uint32_t tile_keep = 0;  // bit k: tiled segment k keeps instead of replaying
  // set while the forward pass runs a tiled layer's ops tile by tile (not replays): exact radial views then compute
  // the weights only, without dW/dr, which only the backward passes read (TM_REX_VALUES)
  bool rex_values = false;
  int64_t keep_key[6] = {-1, -1, -1, -1, -1, -1};  // N, Ne, grads, rows, checkpoint, regen wanted (TM_KEEP_REGEN)
  uint32_t keep_chosen = 0;
  std::vector<fp*> keep_glob;  // per value: its graph-sized kept copy
  uint32_t choose_keep(int64_t N, int64_t Ne, bool grads, int64_t rows);
  // in a domain of keep_short_rows rows at once: a value of the layer to replay instead of keep, -1 none, -2 to no use
  int keep_short = -1;
  int64_t keep_short_rows = 0;
  void keep_less(int value);
  // Host keep (W2): a replaying tiled layer keeps the output(s) of the conv's consumers (the linear after the conv:
  // 8 KB/atom on OMAT-0 medium, too large for the device at 10M atoms) in pinned host memory, written per tile on
  // hk_stream beside the forward and read back on it beside the previous tile's backward; such tiles replay only
  // the cheap row-local ops after them. hk_mode -1: when a layer replays, the device ring fits and host memory has
  // room (choose_hkeep), 0 never, 1 always (TM_TILE_HOST). hk_frac (TM_TILE_HOST_FRAC, default: from the budget): the share of
  // tiles copied, spread evenly; the others replay as before. Same values, so bit-identical at a fixed tile size.
  int hk_mode = [] {
    const char* e = std::getenv("TM_TILE_HOST");
    return e && *e ? (std::string(e) == "0" ? 0 : 1) : -1;
  }();
  // Budget (round 5 follow-up): pinned bytes of the automatic mode, TM_TILE_HOST_MB (MiB, may be fractional) or by
  // default a quarter of the host memory this process can still use (TM_TILE_HOST_SHARE: another share) (host_available: MemAvailable and the cgroup
  // limits, plus what the host keep already holds). As many tiles as fit are copied (hk_frac_run, then whole tiles
  // checked against the bytes, hk_select); under a quarter of the tiles the host keep is off. TM_TILE_HOST_FRAC
  // given explicitly (hk_frac >= 0) and TM_TILE_HOST=1 (fraction 1) ignore the budget but not the safety floor (4 GiB
  // or a tenth of the available host memory stays free).
  double hk_frac = [] {
    const char* e = std::getenv("TM_TILE_HOST_FRAC");
    return e && *e ? std::min(1.0, std::max(0.0, std::atof(e))) : -1.0;
  }();
  double hk_budget_mb = [] {
    const char* e = std::getenv("TM_TILE_HOST_MB");
    return e && *e ? std::max(0.0, std::atof(e)) : -1.0;
  }();
  // Share of the usable host memory the automatic budget takes (TM_TILE_HOST_SHARE). The default stays a quarter:
  // half keeps about twice the tiles (10.0M atoms fp32 in a 240 GB job: 24.4 -> 23.0 s per call) for twice the pinned
  // memory (59 -> 119 GiB), which is the caller's choice to make.
  double hk_share = [] {
    const char* e = std::getenv("TM_TILE_HOST_SHARE");
    return e && *e ? std::min(1.0, std::max(0.0, std::atof(e))) : 0.25;
  }();
  double hk_frac_run = 1.0;   // fraction of the tiles to copy this call (choose_hkeep)
  int64_t hk_cap = -1;        // most pinned bytes this call may use (-1: no cap)
  // Per host-keep layer (tseg index; tiled-speed round): its copied tiles, spread evenly over the tiles, the layers taking
  // the budget in order of replay saved per kept byte (hk_select); its rows sit in one region of the pinned buffer.
  std::vector<std::vector<char>> hk_sel_l;       // [layer][tile]: copied
  std::vector<std::vector<int64_t>> hk_rowoff_l;  // [layer][tile]: rows of the layer's copied tiles before it
  std::vector<int64_t> hk_base_l;                 // [layer]: elements before the layer's region
  // Device keep (TM_TILE_DEV_KEEP=1 round 2): tiles of host-keep layers the pinned budget left to replay keep the
  // same values in device memory left free by the plan (hk_dev, laid out like the pinned buffer). They are written and
  // read in place (tile_bind binds the tile's block instead of the ring slot), so no copies, and they skip the conv
  // chain in the replay as host-kept tiles do. Same values, so bit-identical at a fixed tile size.
  // On by default (TM_TILE_DEV_KEEP=0: off; it was opt-in until the capacity runs of 17 November).
  int hk_dev_mode = [] {
    const char* e = std::getenv("TM_TILE_DEV_KEEP");
    return e && *e ? std::max(0, std::min(1, std::atoi(e))) : 1;
  }();
  int64_t hk_dev_budget = 0;                       // bytes this call may use (choose_hk_dev)
  std::vector<std::vector<char>> hk_dsel_l;        // [layer][tile]: kept in device memory
  std::vector<std::vector<int64_t>> hk_drowoff_l;  // [layer][tile]: rows of the layer's device-kept tiles before it
  std::vector<int64_t> hk_dbase_l;                 // [layer]: elements before the layer's region of hk_dev
  int64_t hk_dev_need = 0, hk_dev_tiles = 0;       // elements and tiles (all layers) of the selection
  DBuf<fp> hk_dev;
  int64_t choose_hk_dev(int64_t N, int64_t Ne, bool grads, int64_t rows);
  bool hk_dev_tile(size_t ti, size_t t) const {
    return hk_run && ti < hk_dsel_l.size() && t < hk_dsel_l[ti].size() && hk_dsel_l[ti][t];
  }
  fp* hk_dev_at(size_t ti, size_t t, int64_t off, int64_t nt) const {
    return hk_dev.p + hk_dbase_l[ti] + hk_drowoff_l[ti][t] * tsegs[ti].hk_w + nt * off;
  }
  void hk_select();           // after the tiles are built: hk_sel_l, hk_rowoff_l, hk_base_l, hk_need (and hk_dsel_l ...)
  bool hk_plan = false;      // plan (and estimate) with host keep
  bool hk_run = false;       // this call copies (not under stream capture)
  int64_t hk_rows = 0;       // rows of a ring slot (the plan's tile rows)
  int64_t hk_need = 0, hk_need_dry = 0;  // host elements the plan (a dry run) needs
  int cur_tile = 0;          // index of the tile being bound (tile_bind)
  int64_t hk_copied = 0;     // tiles whose rows went to host memory in the last call (memory_report)
  fp* hk_host = nullptr;
  size_t hk_host_n = 0;
  cudaStream_t hk_stream = nullptr;
  cudaEvent_t hk_ev[7] = {};  // d2h done [slot], h2d done [2 + slot], slot free [4 + slot], fork [6]
  int64_t hk_key[6] = {-1, -1, -1, -1, -1, -1};
  bool hk_chosen = false;
  bool choose_hkeep(int64_t N, int64_t Ne, bool grads, int64_t rows);
  bool hk_tile(size_t ti, size_t t) const {  // layer ti's tile t is copied (hk_select)
    return hk_run && ti < hk_sel_l.size() && t < hk_sel_l[ti].size() && hk_sel_l[ti][t];
  }
  // tile t's block of value with width prefix `off` in the pinned buffer (tile rows nt; blocks follow each other)
  fp* hk_at(size_t ti, size_t t, int64_t off, int64_t nt) const {
    return hk_host + hk_base_l[ti] + hk_rowoff_l[ti][t] * tsegs[ti].hk_w + nt * off;
  }
  // The pinned buffer is page-locked host memory (posix_memalign, first-touched by several threads, then
  // cudaHostRegister: about 5x faster than cudaHostAlloc, 0.3 s per GB). Above 4 GiB (and unless forced) it is
  // prepared on a background thread and the calls replay until it is ready.
  // Progressive preparation (default for buffers above two chunks; TM_HK_PROGRESSIVE=0 prepares the whole buffer
  // before the call as before): the address range is reserved at once and hk_prog touches and registers it front to
  // back in chunks of TM_HK_CHUNK_MB (default 128) while the call runs. The copies fill the buffer front to back (tile
  // blocks follow each other), and each copy waits only until its own slice is ready (hk_wait). At 10.0M atoms fp32 the
  // whole-buffer preparation (59 GiB) was about 2.3 s of the first call.
  std::thread hk_prog;
  std::atomic<size_t> hk_ready{0};       // bytes from hk_host prepared (all of it after a failed registration)
  std::atomic<bool> hk_prog_stop{false};
  bool hk_chunked = false;               // hk_host was registered chunk by chunk (hk_regs), not as one range
  mutable double hk_wait_s = 0;         // TM_DEBUG: time the copies waited for their slices
  double hk_touch_s = 0, hk_reg_s = 0;   // TM_DEBUG: zero-filling and registration time of hk_prog
  std::vector<std::pair<void*, size_t>> hk_regs;  // registered chunks (written by hk_prog, read after it is joined)
  void hk_wait(const void* end) const;   // block until [hk_host, end) is prepared
  size_t hk_chunk_b = 0;                // chunk size of a progressive preparation (hk_chunked)
  // one copy between the device and [host, host + bytes) of the pinned buffer on hk_stream; with hk_chunked, one
  // cudaMemcpyAsync per registered chunk it touches: a range across two registrations is not one pinned range, and the
  // copy fails with an invalid argument (64 and 128 MB chunks, 256 MB tile slices)
  void hk_copy(void* dst, const void* src, size_t bytes, bool to_host) const;
  std::thread hk_thread;
  std::atomic<int> hk_state{0};  // background allocation: 0 none, 1 running, 2 done, 3 failed
  void* hk_pend = nullptr;
  size_t hk_pend_n = 0;
  size_t hk_fail_n = 0;  // a pinned allocation of this many values failed: not tried again (this size or larger)
  bool hk_ensure_host(int64_t elems);
  void hk_free_host();
  void hk_join();  // wait for a background allocation and adopt or drop its buffer
  void hk_events();
  // Tiled geometry recomputes edge geometry and harmonics per tile and per layer in both passes.
  // geo_mode -1: graph-sized geometry and harmonics when the plan with them fits (after keep_tiles; not with
  // lazy tile lists), 0: always graph-sized, 1: per tile whenever every layer is tiled (the old behaviour).
  bool tf32 = false;  // cuBLAS TF32 tensor-core math for the dense layers (opt-in)
  bool mixed = false;  // mixed precision (set_mixed; float32 engine): see cuda_engine.hpp
  bool replaying = false;  // the backward pass recomputes forward ops (checkpoint and tile replays; TM_SYMLIN)
  int geo_mode = -1;
  bool geo_off = false;  // this call: geometry and harmonics graph-sized although every layer is tiled
  int64_t geo_key[6] = {-1, -1, -1, -1, -1, -1};
  bool geo_chosen = false;
  bool choose_geo(int64_t N, int64_t Ne, bool grads, int64_t rows);
  int64_t tiled_need(int64_t N, int64_t Ne, bool grads, int64_t rows);  // bytes of a tiled plan (dry run)
  int64_t choose_tile_rows(int64_t N, int64_t Ne, bool grads);
  // Host offload of tiled layers' conv inputs (cuda_offload.cu). A tiled layer's input H (graph-sized; the
  // replayed conv forward and the receiver pass read it at the senders of every tile) is copied to pinned host
  // memory once its last forward reader has run, so its device buffer is free during the layer's backward; each
  // tile then fetches the rows of its senders into a device cache (one slot per row, kept across tiles, so rows
  // shared with the previous tile are not fetched again) and the conv reads H there through remapped senders.
  // h_mode -1: only when no tile size fits without it (the tile chooser's estimate and margin; default),
  // 0 never, 1 whenever tiled with gradients. Same results (bit-identical at a fixed tile size).
  int h_mode = [] {
    const char* e = std::getenv("TM_H_OFFLOAD");
    return e ? (std::string(e) == "0" ? 0 : 1) : -1;
  }();
  bool h_refuse = false, h_refuse_key = false;  // set_refuse_offload, and its value when choose_tile_rows last chose
  bool h_offload = false;  // this call: plan with the offload (choose_tile_rows / choose_offload)
  bool h_chosen = false;   // choose_tile_rows' offload decision for its key
  int64_t h_key[5] = {-1, -1, -1, -1, -1};  // choose_offload (fixed tile rows)
  bool h_key_chosen = false;
  struct HOff {
    int v = -1, seg = -1, from = -1, after = -1;  // value, tiled segment, op after which to copy / to join
    int64_t host_off = 0;                         // elements into h_host
    bool direct = false;  // stream the producing tiles directly to pinned storage (#817)
    bool late = false;  // domain halo: copied after its layer's forward exchange (h_store_value), not after `from`
  };
  std::vector<HOff> h_list;          // what the current plan offloads (host_offload_active: non-empty)
  std::vector<int> h_seg;            // per tiled segment: index into h_list, or -1
  std::vector<fp*> h_cache_glob;     // per value: its device row cache (node arena, the layer's backward only)
  int64_t h_cap = 0;                 // cache rows: the most distinct senders of any tile
  int64_t h_host_need = 0, h_aux_need = 0;  // pinned host bytes; device bytes besides the arena (plan, also dry)
  fp* h_host = nullptr;              // pinned host buffer (mapped), h_host_n elements
  bool h_host_reg = false;           // made by posix_memalign + cudaHostRegister (hk_pinned_alloc), not cudaHostAlloc
  fp* h_host_dev = nullptr;          // its address on the device
  size_t h_host_n = 0;
  // TM_H_CHUNKED (default on; 0: one allocation and registration before the call): h_host is
  // zero-filled and registered (mapped) chunk by chunk on h_prog beside the call, as the host keep's progressive
  // preparation; each device-to-host copy waits for its chunks (h_wait), the backward's row copies for all of it
  std::thread h_prog;
  std::atomic<size_t> h_ready{0};  // bytes from h_host registered (all of it once h_prog failed or finished)
  std::atomic<bool> h_prog_stop{false}, h_prog_failed{false};
  bool h_chunked = false;
  double h_touch_s = 0, h_reg_s = 0, h_wait_s = 0;  // TM_DEBUG
  std::vector<std::pair<void*, size_t>> h_regs;   // registered chunks (written by h_prog, read after it is joined)
  void h_wait(size_t end_bytes);                  // until [0, end_bytes) of h_host is registered
  DBuf<int32_t> h_slot, h_owner, h_stamp, h_miss, h_midx, h_free, h_fidx, h_flist, h_csp, h_csnd, h_cnt, h_head;
  DBuf<int32_t> h_mrow;             // the current assignment's misses (rows), k-th miss -> slot h_flist[k]
  DBuf<unsigned long long> h_stat;  // rows fetched in the current block (TM_DEBUG)
  // Prefetch (TM_H_PREFETCH=0: off, A/B): tile t+1's sender lists (and regenerated edges) are built and its misses
  // assigned to slots before tile t computes, and their rows are copied on h_stream beside tile t; slots that tile t
  // reads are not given to tile t+1 (the cache holds both tiles' senders). Same values, so the same bits.
  bool h_prefetch = env_on("TM_H_PREFETCH");
  cudaEvent_t h_pev[3] = {nullptr, nullptr, nullptr};  // copy of an even / odd tile done; assignment done
  int64_t h_last_nsnd = 0;                             // senders of the tile assigned last
  // tile t's senders into the row cache: assign its misses to slots (stream), copy their rows (on h_stream when
  // side, else stream); keep_from: slots stamped with this tile id or later are not reassigned
  void h_assign(const int32_t* snodes, int64_t nsnd, int tid, int keep_from, int k, bool side);
  void h_prepare(const Tile& t, int tid, int k);  // prefetch: tile t's edges, lists (set tid & 1) and rows
  void h_bind(const Tile& t, int tid, int k);     // the current tile (after tile_view): its set, rows and slots
  DBuf<char> h_tmp;
  std::map<int64_t, int64_t> h_nsnd;  // tile rows -> most distinct senders of a tile (graph version h_nsnd_key)
  int64_t h_nsnd_key[2] = {-1, -1};
  int h_bound = -1;  // value whose cached rows the conv reads in the current tile (-1: none)
  const fp* h_buf = nullptr;
  const int32_t* h_snd_v = nullptr;  // cache slot of each edge's sender, indexed by the global edge id
  cudaStream_t h_stream = nullptr;   // device-to-host copies run beside the forward pass
  std::vector<cudaEvent_t> h_ev;     // per h_list entry: copy may start, copy done
  int64_t h_senders(int64_t rows);   // most distinct senders of a tile of `rows` receivers
  int64_t h_held() const;            // device bytes of the offload's own buffers
  bool h_host_room(int64_t bytes) const;
  bool h_ensure_host(int64_t bytes);  // false: no room or the pinned allocation failed
  void h_free_host();
  void h_release_pinned();  // frees h_host (no throw)
  void h_make_stream();             // h_stream at the highest priority
  void h_store(int op);              // after op's forward (or its tiled block): start / join copies
  void h_store_tile(const HOff& h, const Tile& t, const fp* src);
  void h_store_value(int v);         // after v's forward halo exchange: start the copies of `late` entries of v
  void h_copy(size_t k);             // start the copy of h_list[k] on h_stream (after the compute stream's work)
  void h_begin(int k);               // before the tiled backward block of h_list[k]: empty cache
  void h_tile(const Tile& t, int tid, int k);  // fetch this tile's sender rows, bind them for the conv
  void h_end(int k);                 // after that block (TM_DEBUG: rows fetched)
  bool choose_offload(int64_t N, int64_t Ne, bool grads, int64_t rows);
  // exact radial MLP: Wm/dWm are graph-sized per exact radial op in untiled calls (tiled: per view, Vm/dVm),
  // plus one shared forward scratch of at most CRadial::chunk_edges edges; rex_need(E, Ne) is the planned total
  // untiled (rex_view_need per tile), rex_held(E) what is allocated now
  DBuf<fp> rex_scratch;
  // Long-range (polar) ops (cuda_polar.cu): lr is set by their declare(). They read the atom positions in internal
  // order (lr_pos, filled by lr_begin each call) and the per-system inputs (sysin, host copies from
  // set_system_inputs), and add dE/dpos (g_pos, internal order) and their strain derivatives (g_strain [S,9]),
  // which compute adds to the forces and the symmetrised virial. Polar programs run untiled, without
  // checkpointing or CUDA-graph replay. sh_yzx: edge harmonics of (y, z, x) (PolarMACE's frame).
  bool lr = false;
  bool sh_yzx = false;
  double* atom_vir_out = nullptr;  // set_atom_virial_output: [N][9], caller order
  std::function<void(int)> stage_hook;  // set_stage_hook: phase marks, each after a stream synchronisation
  void stage_mark(int phase) {
    if (!stage_hook) return;
    CK(cudaStreamSynchronize(stream));
    stage_hook(phase);
  }
  DBuf<double> atom_w;             // its internal-order sums when tiles add them (geo_tiled)
  struct SysIn {
    std::vector<double> cells, pbc, charge, spin, field;
  } sysin;
  DBuf<double> lr_pos, g_pos, g_strain;
  int64_t call_id = 0;
  std::shared_ptr<void> lr_geom;  // LrGeomC (cuda_polar.cu)
  // graph replay of polar models: the long-range ops' k-space cutoff and periodic handling (set when they are
  // declared), the per-system inputs of the last call and their epoch, which is part of the graph key, so that a change
  // runs directly once (uploading the new values outside any capture) before the next capture
  double lr_kc = 0;
  int lr_handling = 0;
  SysIn lr_seen;
  int64_t lr_epoch = 0;
  // MACEField models: the field_input op sets field_model. field_prepare (cuda_node_ops.cu) stages each
  // system's external field (sysin.field, zero when absent) in field_dev before the pipeline, outside any graph capture,
  // so a replayed graph reads the current field; a new buffer address advances lr_epoch (part of the graph key).
  // grad_out_values (add_grad_output): node values whose gradient the plan keeps to the end of a call with a backward
  // pass (last_grads), for grad_system_sums (the field input's: dE/dfield).
  bool field_model = false;
  DBuf<double> field_dev;
  std::vector<double> field_host;
  std::vector<int> grad_out_values;
  bool last_grads = false;
  bool grads_now = false;  // this call has a backward pass (set before its forward; TM_SYMCON_DIVF)
  // Per-edge dE/dH rows of the conv sender pass (TM_CONV_GHBUF, W3): the receiver pass writes each edge's
  // contribution to dE/dH[sender] ([E][nci * C]) and the sender pass only sums them per sender. gh_mode -1 auto
  // (calls with gradients whose plan plus the buffer fits under the chooser's margin, untiled or, away from the capacity
  // limit, one tile's edges: choose_ghbuf), 0 off, 1 every such call without checking the room. gh_cols: the
  // widest conv input (nci * C) with the variant, 0 none; gh_rows: the edges the buffer holds this call.
  int gh_mode = [] { const char* v = std::getenv("TM_CONV_GHBUF"); return v && *v && std::string(v) != "auto" ? (std::atoi(v) ? 1 : 0) : -1; }();
  bool gh_active = false;  // this call
  int64_t gh_cols = 0;
  int64_t gh_rows = 0;
  int64_t gh_chunk = 0;  // receiver blocks of this many rows when the whole call's (untiled) or tile's rows do not fit: untiled, the sender lists in chunks; tiled, per-block sender lists built inside each tile (gh_sub_build)
  // Tiled receiver blocks (fp64 at 1M atoms: a tile's rows do not fit beside the plan): the tile's sender-sorted edge list
  // split by receiver block, one stable radix pass by block, in tile-sized scratch kept between calls
  struct GhSub {
    int64_t n0, n1, ns, snode_off, sptr_off;
  };
  DBuf<int32_t> gs_sedges, gs_snodes, gs_keys, gs_flag;
  DBuf<int64_t> gs_sptr, gs_idx, gs_seg, gs_off;
  DBuf<uint16_t> gs_blk, gs_blk_s;
  DBuf<char> gs_tmp;
  int64_t gh_sub_held() const {
    return int64_t(gs_sedges.n * 4 + gs_snodes.n * 4 + gs_keys.n * 4 + gs_flag.n * 4 + gs_sptr.n * 8 + gs_idx.n * 8 +
                   gs_seg.n * 8 + gs_off.n * 8 + gs_blk.n * 2 + gs_blk_s.n * 2 + gs_tmp.n);
  }
  void gh_sub_free() {
    gs_sedges = DBuf<int32_t>(); gs_snodes = DBuf<int32_t>(); gs_keys = DBuf<int32_t>(); gs_flag = DBuf<int32_t>();
    gs_sptr = DBuf<int64_t>(); gs_idx = DBuf<int64_t>(); gs_seg = DBuf<int64_t>(); gs_off = DBuf<int64_t>();
    gs_blk = DBuf<uint16_t>(); gs_blk_s = DBuf<uint16_t>(); gs_tmp = DBuf<char>();
  }
  void gh_sub_reserve(int64_t edges, int64_t blocks);  // allocate the scratch for tiles of up to `edges` edges
  // blocks of R rows of the tile [n0, n1): sed = the tile's sender-sorted edge list (global edge ids)
  void gh_sub_build(int64_t n0, int64_t n1, const int32_t* sed, int64_t R, std::vector<GhSub>& out,
                    int64_t sbase = 0);  // sbase: added to the ids in sed (and so in gs_sedges)
  // device bytes the choosers count as reclaimable: the buffers this engine holds between calls and that the estimates
  // count (see room_held in cuda_plan.cu); `who` names the chooser for TM_DEBUG
  int64_t room_held(const char* who, size_t free_b, bool graph_arrays = false) const;
  DBuf<fp> gh_edge;
  int64_t gh_key[7] = {-1, -1, -1, -1, -1, -1, -1};
  bool gh_chosen = false;
  int64_t gh_room = 0;  // free memory plus the buffers this call reuses, as choose_ghbuf last measured it
  int64_t gh_chunk_chosen = 0, gh_rows_chosen = 0;  // choose_ghbuf's for its key
  bool choose_ghbuf(int64_t N, int64_t Ne, bool grads);

  static constexpr const char* kContextLostText =
      "a sticky CUDA error (an illegal address, a failed kernel, ...) lost this process's CUDA context: every later "
      "CUDA call in the process fails, so the engine is unusable; start a new process (reloading the model in this "
      "process is not enough)";
  // call: an evaluation (compute), which also needs a valid halo; set_halo and clear_halo repair that
  void require_usable(bool call = false) const {
    if (fault == kFaultNone || (fault == kFaultHalo && !call)) return;
    if (fault == kFaultContext) throw std::runtime_error(std::string("CUDA engine is unusable: ") + kContextLostText);
    throw std::runtime_error("CUDA engine has no valid domain halo: an earlier set_halo failed part way; call set_halo "
                             "again (or clear_halo) before the next call");
  }
  // Error path only (never on a successful call), on the engine's device: can CUDA still run work? A sticky error is
  // returned by every later call, so after clearing the last error a device-wide sync either succeeds or reports it.
  // A stream being captured by the caller cannot be probed this way (the sync would invalidate the capture): the error
  // code alone decides then.
  static bool context_ok(cudaStream_t user) noexcept {
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(user, &capturing) == cudaSuccess && capturing != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return true;
    }
    (void)cudaGetLastError();
    cudaError_t s = cudaDeviceSynchronize();
    if (s == cudaSuccess) return true;
    if (cuda_detail::is_sticky(s)) return false;
    (void)cudaGetLastError();
    s = cudaDeviceSynchronize();
    (void)cudaGetLastError();
    return s == cudaSuccess;
  }
  // Called from inside a catch handler: roll the call back as for an out-of-memory error (abort_compute: no
  // graph, graph version, prepared tables, plan or memory-based choices survive it, so the next call rebuilds them as a
  // freshly loaded engine does; grown buffers are kept) and rethrow. The engine stays usable unless the CUDA context is
  // lost (a sticky code, or CUDA still failing after the rollback): then it refuses every later call and the error says
  // so. `sticky`: the failure was a sticky error (cuda_detail::ContextLost). Out-of-memory errors and host exceptions
  // (std::bad_alloc, rejected inputs) take abort_compute alone: they say nothing about the context, and a sticky
  // error behind them is reported by the next call's first CUDA check.
  [[noreturn]] void fail(cudaStream_t user, bool sticky = false) {
    abort_compute(user);
    if (!sticky && context_ok(user)) throw;
    fault = kFaultContext;
    try {
      throw;
    } catch (const std::exception& e) {
      throw cuda_detail::ContextLost(std::string(e.what()) + " (" + kContextLostText + ")");
    } catch (...) {
      throw cuda_detail::ContextLost(kContextLostText);
    }
  }
  // Every choice made from the free device memory (tile rows and host offload, checkpointing, offload at fixed tile
  // rows, keep, tiled geometry, host keep, the conv gH buffer) is decided again on the next call. The choosers cache
  // their decision by graph size, not by graph version, so without this a decision stays with every later graph of
  // that size.
  void forget_choices() {
    choose_key[0] = ckpt_key[0] = keep_key[0] = hk_key[0] = geo_key[0] = h_key[0] = gh_key[0] = -1;
    chosen_fallback = regrown = false;
    last_free_after = -1;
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
    if (h_stream) cudaStreamSynchronize(h_stream);
    if (hk_stream) cudaStreamSynchronize(hk_stream);
    h_bound = -1;
    cudaStreamSynchronize(user);
    drop_graph();
    version = -1;
    prepared = false;
    rex_values = false;  // an error inside the tiled forward loop must not leave values-only views on
    plan_key[0] = -1;
    // the choices of the failed call were made from the memory free then (another process, or a caller's tensors,
    // may have held most of it) and did not fit: the next call chooses as a freshly loaded engine would
    forget_choices();
    stream = user;
    if (blas) cublasSetStream(blas, user);
  }
  ~CudaEngineImpl() {
    // Also runs if the public constructor throws after acquiring only some of these resources.
    cuda_detail::NvrtcPrefetch::get().drop(this);
    if (--cuda_detail::NvrtcPrefetch::live_engines() == 0) cuda_detail::NvrtcPrefetch::get().drain();
    cudaSetDevice(device);
    cudaStreamSynchronize(stream);
    if (gstream) cudaStreamSynchronize(gstream);
    if (h_stream) cudaStreamSynchronize(h_stream);
    if (hk_stream) cudaStreamSynchronize(hk_stream);
    drop_graph();
    if (h_host) h_release_pinned();
    hk_join();
    hk_free_host();
    for (cudaEvent_t e : hk_ev)
      if (e) cudaEventDestroy(e);
    if (hk_stream) cudaStreamDestroy(hk_stream);
    for (cudaEvent_t e : h_ev) cudaEventDestroy(e);
    for (cudaEvent_t e : h_pev)
      if (e) cudaEventDestroy(e);
    if (h_stream) cudaStreamDestroy(h_stream);
    ops.clear();  // modules cannot be unloaded while kernels/graph launches are still in flight
    if (blas) cublasDestroy(blas);
    if (ev_in) cudaEventDestroy(ev_in);
    if (ev_out) cudaEventDestroy(ev_out);
    if (g.scr_ev) cudaEventDestroy(g.scr_ev);
    if (hx_ev) cudaEventDestroy(hx_ev);
    for (auto& p : hxt_pool) {
      cudaEventDestroy(p.a);
      cudaEventDestroy(p.b);
    }
    if (gstream) cudaStreamDestroy(gstream);
    if (geometry_error_h) cudaFreeHost(geometry_error_h);
    if (gx_flags_h) cudaFreeHost(gx_flags_h);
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

// ============================================================================ shared between stages
// The scalar convolution fits a basis from its original coefficients. Only the
// disjoint angular view can use packed spline records.
// The same check can run at NVRTC prefetch, before the target table exists.
inline std::pair<int, int> compact_cd_columns(CudaEngineImpl& E, int out, int64_t width) {
  if (sizeof(fp) != 8 || !E.opt.spline || E.opt.spline_tol != 1e-7 || E.alch ||
      width < 1024 || width > INT_MAX || env_flag("TM_DETERMINISTIC") ||
      !env_on("TM_SPLINE_PLANES") || !env_on("TM_TABLE_DEVICE") || !env_on("TM_JIT"))
    return {};
  int readers = 0, angular = 0;
  int64_t begin = 0, end = 0, scalar_end = 0;
  for (const auto& op : E.ops) {
    if (op->in.size() < 3 || op->in[2] != out) continue;
    bool high = false;
    int64_t lo = 0, hi = 0;
    if (!op->conv_columns(lo, hi, high)) continue;
    if (lo < 0 || hi <= lo || hi > width) return {};
    ++readers;
    if (high) {
      begin = lo;
      end = hi;
      ++angular;
    } else {
      scalar_end = hi;
    }
  }
  if (readers != 2 || angular != 1 || begin < scalar_end || (end - begin) % 32 != 0) return {};
  // Without the dead angular channels of its last layer, MP-0 medium reads 256 of these 1,280 columns. The table still
  // has all of them, in the same records.
  if (width == 1792 && begin == 512 && end == 768) end = width;
  // Only the two qualified 128-channel layouts. All other programs
  // retain the original paired table.
  if (!(width == 1792 && begin == 512 && end == 1792) &&
      !(width == 1794 && begin == 513 && end == 1793)) return {};
  return {int(begin), int(end)};
}

struct CudaRadial {
  RadialOp host;
  DBuf<fp> table;
  DBuf<int32_t> pair_table;
  DBuf<double2> pseg;  // RadialOp::pseg_rec
  DSpline sp{};
  // exact radial MLP: radial="exact", or the spline tables over budget. Wm/dWm are [E, n_out] (untiled calls)
  bool exact = false;
  DBuf<fp> Wm, dWm;
  // Per-view weights (TM_REX_VIEW): in a tiled call the radial op materialises nothing; each consumer (conv,
  // edge_sum) asks rex_view for the groups covering its columns over the edges of the current view (a tile), held
  // in Vm/dVm [view edges, v_c1 - v_c0]. The weights depend only on the geometry, so a request for the view, columns
  // and call (stamp, advanced by the radial op's forward) already held is not recomputed (the replay of a tile right
  // before its backward, the receiver and sender passes). span: the widest column range a consumer asks for
  // (planner estimates); owner: the CRadial op
  bool lazy = false;
  bool view_full = true;  // this plan has a consumer outside every tiled segment
  DBuf<fp> Vm, dVm;
  int64_t stamp = 0, v_stamp = -1, v_e0 = -1, v_ne = -1, v_c0 = -1, v_c1 = -1, span = 0;
  bool v_der = false;  // the held view has dW/dr too (a values-only view, TM_REX_VALUES, serves no backward pass)
  COp* owner = nullptr;
  explicit CudaRadial(const Params& p) : host(p) {}
  // Quintic B-spline tables: 1 always, -1 in place of cubic tables over the memory budget, 0 never (TM_BSPLINE)
  static int bspline_rows() {
#ifdef __HIPCC__
    return 0;
#else
    const char* force = std::getenv("TM_CUDA_QUINTIC");
    return force && *force ? 0 : RadialOp::bspline_mode();
#endif
  }
};
inline const DSpline& spline_of(CudaEngineImpl& E, int id) {
  auto* p = static_cast<CudaRadial*>(E.val(id).provider);
  if (!p) throw std::runtime_error("value is not a radial function");
  return p->sp;
}

// Op factories of the stage files: nullptr when `kind` is not theirs (make_cuda_op in cuda_engine.cu tries each).
std::unique_ptr<COp> make_cuda_node_op(const std::string& kind, const Params& p);    // cuda_node_ops.cu
std::unique_ptr<COp> make_cuda_radial_op(const std::string& kind, const Params& p);  // cuda_radial.cu
std::unique_ptr<COp> make_cuda_conv_op(const std::string& kind, const Params& p);    // cuda_conv.cu
std::unique_ptr<COp> make_cuda_symcon_op(const std::string& kind, const Params& p);  // cuda_symcon.cu
std::unique_ptr<COp> make_cuda_polar_op(const std::string& kind, const Params& p);   // cuda_polar.cu
// cuda_polar.cu: positions of the call in internal order (forward), zeroed position / strain gradients (backward),
// bytes of the shared long-range geometry
void lr_prepare(CudaEngineImpl& E, const double* pos);  // pos: positions in input order (device)
bool lr_boxed(const CudaEngineImpl& E);                 // a system runs in mace-torch's box: no graph
void lr_begin(CudaEngineImpl& E, const double* pos);
void lr_backward_begin(CudaEngineImpl& E);
size_t lr_geom_bytes(const CudaEngineImpl& E);
// cuda_node_ops.cu, MACEField models: stage the S systems' fields in field_dev (before the pipeline, outside any
// capture); after a call with a backward pass, the per-system sums of the gradient of node value id into out [S, width]
void field_prepare(CudaEngineImpl& E, int64_t S);
void grad_system_sums(const CudaEngineImpl& E, int id, int64_t S, double* out);
// k_act (cuda_node_ops.cu), also run by the attention edge MLP's original path (TM_ATT_MLP=0)
void launch_act(int64_t n, int fn, fp cst, const fp* x, fp* y, cudaStream_t st);
// a folded node_div's scale in lin_gemms (fp64): mode 1, the outputs times 1 / (a rho + b); 2, the A rows times it as
// they are read; row r of an entry belongs to node r / (m / N) (LinGemm::nodes: n0 + r / (m / nodes))
struct LinScale {
  const fp* rs = nullptr;
  fp a = 0, b = 1;
  int mode = 0;
  int64_t N = 0;
};
bool ampere_linear_image();
// cuda_node_ops.cu: C = A B (row-major, A [m, k], B [k, n], C row stride ldc) on the 3xTF32 kernel; false: not
// applicable (fp64, TM_REX_TC=0, shapes/alignment), use E.gemm
bool tc_gemm(CudaEngineImpl& E, int64_t m, int64_t n, int64_t k, const fp* A, const fp* B, fp* C, int64_t ldc);
// cuda_node_ops.cu: GEMMs in one launch, each distinct C = the sum of its entries' A B (row-major, dense); false: not
// applicable (nothing launched), make them with tc_gemm / E.gemm
struct LinGemm {
  const fp* A;
  const fp* B;
  fp* C;
  int64_t m, n, k;
  // (LinScale: the entry's rows are those of nodes n0 .. n0 + nodes, nodes 0: all N; the conv basis's per-element
  // ranges, TM_CONV_BASIS_ELEM)
  int64_t n0 = 0, nodes = 0;
};
// (dry: only whether the call would take the products, nothing launched; sc: LinScale)
bool lin_gemms(CudaEngineImpl& E, const std::vector<LinGemm>& g, const LinScale* sc = nullptr, bool dry = false, bool trim40 = false);
#if defined(__HIPCC__)
inline bool tc5_wanted(const CudaEngineImpl&) { return false; }
inline void tc5_card(CudaEngineImpl&) {}
inline void tc5_prefetch(CudaEngineImpl&) {}
inline void tc5_prepare(CudaEngineImpl&) {}
#else
// cuda_node_ops.cu, products on tcgen05 (cuda_tc5.hpp). tc5_card: whether the card has the instruction. tc5_wanted: this
// engine would use it. tc5_prefetch, tc5_prepare: compile the kernels. tc5_on: this call takes them. tc5_pack: nb
// matrices B, [k][n] or (trans) [n][k], as the kernel's weights, tc5_bytes and tc5_factors each.
void tc5_card(CudaEngineImpl& E);
void tc5_prefetch(CudaEngineImpl& E);
void tc5_prepare(CudaEngineImpl& E);
bool tc5_wanted(const CudaEngineImpl& E);
bool tc5_on(const CudaEngineImpl& E);
inline int64_t tc5_bytes(int64_t k, int64_t n) { return (n + 127) / 128 * ((k + 63) / 64) * tc5::HALF; }
inline int64_t tc5_factors(int64_t k, int64_t n) { return (n + 127) / 128 * k; }
template <class T>
void tc5_pack(CudaEngineImpl& E, const T* B, int64_t nb, int64_t k, int64_t n, bool trans, unsigned char* w, float* f);
#endif
// cuda_node_ops.cu, mixed precision (#746, fp32): mx_split_b writes B [k, n] (row-major) as split-fp16 weights for
// k_lin_mx ([n][k] high halves at w, the low ones at w + hoff) and their exponent to *sh (amax: scratch), all on the
// stream; mx_gemms: each distinct C (row stride n) = the sum of its entries' A B on k_lin_mx (B: such weights, their
// exponent dsh[slot]); false: not applicable (nothing launched)
struct MxGemm {
  const fp* A;
  const uint16_t* B;
  fp* C;
  int64_t m, n, k;
  int slot;
  bool ref = false;  // plain fp32, rows of scalars: lsm::Seg::ref, with the rests of B hoff after its low halves
};
void mx_split_b(CudaEngineImpl& E, const fp* B, int64_t k, int64_t n, uint16_t* w, int64_t hoff, unsigned* amax,
                int* sh, bool rest = false);
bool mx_gemms(CudaEngineImpl& E, const std::vector<MxGemm>& g, int64_t hoff, const int* dsh, bool trim40);
// exact radial MLP (cuda_radial.cu): is op an exact-mode radial; planned and held bytes (see rex_scratch)
bool radial_exact(const COp& op);
int64_t rex_need(const CudaEngineImpl& E, int64_t Ne);
int64_t rex_held(const CudaEngineImpl& E, std::map<std::string, int64_t>* report = nullptr);
// per-view exact radial weights (TM_REX_VIEW): on (env); planned bytes for `edges` tile edges,
// using `Ne` for providers with an untiled consumer (plan sets view_full); the weights of
// columns [c0, c1) (widened to whole groups) for the edges of E.gv, indexed by the global edge id and the absolute
// column as the materialised Wm; rex_register records a consumer's range (prepare)
bool rex_view_on();
int64_t rex_view_need(const CudaEngineImpl& E, int64_t Ne, int64_t edges);
cuda_detail::DeviceWeights<fp> rex_view(CudaEngineImpl& E, CudaRadial& R, int64_t c0, int64_t c1);
void rex_register(CudaRadial& R, int64_t c0, int64_t c1);
// cuda_conv.cu: the edge-weight input of a conv whose receiver pass writes every column of its gradient
// (CConv::gw_full, the Att block), else -1
int conv_gw_full_input(const COp& op);
// the edge value whose gradient may share its data buffer this call (TM_ATT_ALIAS), or -1
int conv_alias_input(CudaEngineImpl& E, const COp& op);
// cuda_conv.cu, per-edge spline locations (TM_CONV_LOC): on (env); bytes of the buffer for edges (0: not used by
// this model); size it for this call before the plan (graph-sized untiled, tile-sized with tile rows)
bool conv_loc_env();
bool conv_order_env();  // the conv forward walks each receiver's edges in spline-row order (TM_CONV_ORDER)
bool edge_share_env();  // dE/dvec's buffer holds working memory until the backward pass (TM_EDGE_SHARE)
bool conv_whole_all(CudaEngineImpl& E);  // every conv of a domain's owned_view adds dE/dH in its receiver pass
bool conv_tiles_atomic(CudaEngineImpl& E, int64_t rows);  // every conv can in tiles of so many rows
bool conv_atomic_on();   // conv dE/dH by atomics in the receiver pass (untiled; unless TM_DETERMINISTIC=1)
bool conv_ghskip_env();  // TM_CONV_GHSKIP: no per-edge dE/dH rows past the cutoff (default on)
int64_t conv_loc_bytes(const CudaEngineImpl& E, int64_t edges, bool untiled_grads = false);
// cuda_conv.cu, fixed-point dE/dH (#766): every conv that needs dE/dH takes the fixed-point receiver pass on an
// untiled call (so no per-edge rows); the bytes of its sums for N rows (0 where not); size them for this call
bool conv_fixed_all(CudaEngineImpl& E);
// the convolutions of an untiled call of N atoms, and its other ops, read edges only through GView::rows (TM_SKIN_ROWS)
bool conv_rows_only(CudaEngineImpl& E, int64_t N);
bool radial_rows_only(const CudaEngineImpl& E);
int64_t conv_gx_bytes(CudaEngineImpl& E, int64_t N);
void conv_gx_prepare(CudaEngineImpl& E, int64_t N);
bool conv_gx_overflow(CudaEngineImpl& E);  // after a call: a conv's fixed-point pass out of range (then the rows)
int conv_gx_flags_enqueue(CudaEngineImpl& E);  // TM_GX_DEFER: the same flags to pinned memory, no synchronisation
bool conv_gx_flags_read(CudaEngineImpl& E);    // after the caller's synchronisation: as conv_gx_overflow's result
void conv_loc_prepare(CudaEngineImpl& E, int64_t Ne, bool tiled, bool grads);
void zbl_dv_prepare(CudaEngineImpl& E, int64_t N, int64_t Ne, bool tiled);  // (TM_ZBL_DV, cuda_radial.cu)
int64_t zbl_dv_bytes(const CudaEngineImpl& E, int64_t N, int64_t Ne);       // its bytes for an untiled graph
double edge_dead_radius(const CudaEngineImpl& E);  // cuda_radial.cu: skin slots from it are dead (#756)
// cuda_radial.cu (TM_LIN_DIV, default on): fold every node_div whose input is a linear's output read by nothing
// else into that linear, before the first plan (idempotent; the node_div's output value is left unused)
void fold_node_divs(CudaEngineImpl& E);
// cuda_node_ops.cu (TM_FUSE, #760): fold chains of node ops into fewer launches (the readout tail into an elem_linear and
// one readout op, an embedding's linear into the next linear's per-element bias), after fold_node_divs (idempotent)
void fuse_node_ops(CudaEngineImpl& E);
// cuda_node_ops.cu: a plain linear read only by linears composed into them (TM_LIN_COMPOSE, #763); in program order,
// before any plan, after fold_node_divs
void compose_linears(CudaEngineImpl& E);
// Whether plain fp32 computes its eligible linear layers from split fp16 products (TM_LIN_TC): 3 on SM80 and SM100, and
// by default on an A100.
inline bool split_linears(const CudaEngineImpl& E, int mode) {
  return mode == 3 ? E.sm80 || E.sm100 : mode == -1 && E.sm80 && E.n_sm == 108;
}
// cuda_radial.cu (TM_EDGE_SUM2, #746): two edge_sum ops of one radial computed in one launch each way (after
// compose_linears, before any plan)
void fuse_edge_sums(CudaEngineImpl& E);
// cuda_node_ops.cu: a plain linear (shared weights, no bias) whose work a first conv's basis path takes over
// (TM_CONV_BASIS_FOLD, cuda_conv.cu): fills f with its blocks, paths and weights and sets its hook (an empty hook
// clears it). The linear's forward and backward call the hook first; true means the conv did that work this call.
// False, with nothing set, when op is not such a linear. A node_div folded into the linear (fold_node_divs, #751)
// stays the linear's: the hook applies its scale through div_fwd after the products and div_bwd before them.
struct LinearFoldView {
  const Irreps* ir_in = nullptr;
  const Irreps* ir_out = nullptr;
  std::vector<std::pair<int, int>> paths;  // (input block, output block)
  std::vector<const fp*> W;                // per path: [mul_in][mul_out], row-major (per_elem: [n_elements] of them)
  bool trim40 = false;  // nonscalar W columns [40,128) are zero in feature precision
  bool per_elem = false;                   // an elem_linear (TM_CONV_BASIS_ELEM)
  std::function<bool()> taken;             // true when the linear's inputs are no longer x (and a folded rho)
  // the folded node_div (none: no-ops): its scale on the linear's output y in place; and its backward, dE/drho and
  // dE/dy scaled in place to the dE/d(unscaled y) the products read
  // (div_bwd's flag false: dE/drho only, the products scaling dE/dy as they read it); div_scale: the folded node_div's
  // rho, a and b (false: none)
  std::function<void(CudaEngineImpl&, fp*)> div_fwd;
  std::function<void(CudaEngineImpl&, bool)> div_bwd;
  std::function<bool(CudaEngineImpl&, LinScale&)> div_scale;
};
bool linear_trim40(const COp& op);
bool linear_fold(COp& op, LinearFoldView& f, std::function<bool(CudaEngineImpl&, bool)> hook);

}  // namespace TM_NS

// cuda_graph.cu: the device graph build and the lazily added graph arrays, used by compute (cuda_engine.cu)
bool build_graph_device(TM_NS::CudaEngineImpl& E, int64_t N, int64_t Ne, int64_t S, const int32_t* species,
                        const int32_t* system, const int32_t* sender, const int32_t* receiver,
                        const int32_t* shifts = nullptr);  // shifts: also record their width (g.shift_width)
bool build_graph_counts_device(TM_NS::CudaEngineImpl& E, int64_t N, int64_t Ne, int64_t S, const int32_t* species,
                               const int32_t* system, const int64_t* counts, const int64_t* ghost_counts = nullptr);
void tile_receiver(TM_NS::CudaEngineImpl& E, const TM_NS::CudaEngineImpl::Tile& t);
void ensure_receiver(TM_NS::CudaEngineImpl& E);
void ensure_transpose(TM_NS::CudaEngineImpl& E);
void ensure_sys_edges(TM_NS::CudaEngineImpl& E);

}  // namespace turbomace
