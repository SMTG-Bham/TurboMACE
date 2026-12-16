#pragma once
// Private header of the Metal backend, shared by its Objective-C++ translation units (compiled with
// -fobjc-arc):
//   metal_engine.mm     engine lifecycle, public API, graph staging and the host-array compute()
//   metal_pipelines.mm  pipeline states, run-time shader compilation (fast-math options) and MPS GEMMs
//   metal_encode.mm     the ops (command encoding, model-specialised kernels from specialise.hpp) and
//                       encode_network
//   metal_device.mm     the resident-MPS-tensor path (compute_device)
//   metal_graph.mm      the device graph: cell-list search, engine-owned graphs (prepare_graph*), owned geometry
//
// The helpers below lived in an anonymous namespace when the backend was one file; they are in
// metal_impl (with a using-directive, so name lookup is unchanged) because several files share them.
// The shader struct mirrors (GateDev ... SplineLoc) live only here and must match kernels.hpp.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "../cpu/conv_host.hpp"
#include "../cpu/radial_host.hpp"
#include "../cpu/symcon_host.hpp"
#include "../conv_schedule.hpp"
#include "../graph_metadata.hpp"
#include "kernels.hpp"
#include "specialise.hpp"
#include "sph_msl.hpp"
#include "turbomace/env.hpp"
#include "turbomace/math/sph_harm_gen.hpp"
#include "turbomace/metal_engine.hpp"
#include "turbomace/subnormal.hpp"

namespace turbomace {

namespace metal_impl {

constexpr int kMaxY = (sph::kMaxL + 1) * (sph::kMaxL + 1);

[[noreturn]] inline void fail(const std::string& m) { throw std::runtime_error("Metal backend: " + m); }

inline int pow2_at_least(int x) {
  int p = 32;
  while (p < x) p *= 2;
  return p;
}
inline int32_t to_i32(int64_t v, const char* what) {
  if (v < 0 || v > INT32_MAX) fail(std::string(what) + " exceeds the int32 range");
  return int32_t(v);
}

// Host loops over many edges / atoms. GCD, so the build needs no OpenMP runtime for this file.
template <class F>
void par_for(int64_t n, F&& f) {
  if (n < 2048) {
    for (int64_t i = 0; i < n; ++i) f(i);
    return;
  }
  const int64_t nch = std::min<int64_t>(64, (n + 1023) / 1024);
  dispatch_apply(size_t(nch), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
    const int64_t a = n * int64_t(c) / nch, b = n * (int64_t(c) + 1) / nch;
    for (int64_t i = a; i < b; ++i) f(i);
  });
}

// f(c) for c in [0, nch), in parallel even when nch is small (par_for runs short loops serially): for loops whose
// iterations are chunks of work that are fixed by the caller (deterministic reductions).
template <class F>
void par_chunks(int64_t nch, F&& f) {
  if (nch <= 1) {
    if (nch == 1) f(int64_t(0));
    return;
  }
  dispatch_apply(size_t(nch), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) { f(int64_t(c)); });
}

// One device per process (all buffers are created on it).
extern id<MTLDevice> g_device;  // defined in metal_engine.mm

// ---------------------------------------------------------------- buffers
template <class T>
struct MBuf {
  id<MTLBuffer> buf = nil;
  size_t n = 0;    // capacity in elements
  size_t off = 0;  // byte offset: nonzero for a view into a shared arena buffer
  T* p() const { return buf ? reinterpret_cast<T*>(static_cast<char*>([buf contents]) + off) : nullptr; }
  void ensure(size_t m) {  // grow-only; contents are not preserved when it grows
    if (m <= n && buf) return;
    const size_t cap = std::max<size_t>(m + m / 4, 4);
    if (cap > SIZE_MAX / sizeof(T) || cap * sizeof(T) > [g_device maxBufferLength])
      fail("buffer of " + std::to_string(cap * sizeof(T) >> 20) + " MB exceeds the device limit");
    buf = [g_device newBufferWithLength:cap * sizeof(T) options:MTLResourceStorageModeShared];
    if (!buf) fail("buffer allocation failed");
    n = cap;
  }
  void release() {  // drop the buffer (a command buffer that still uses it keeps it alive)
    buf = nil;
    n = 0;
    off = 0;
  }
  int64_t bytes() const { return buf ? int64_t(n * sizeof(T)) : 0; }  // capacity (of the view, for a view)
  template <class V>
  void upload(const std::vector<V>& v) {
    ensure(v.size());
    T* d = p();
    for (size_t i = 0; i < v.size(); ++i) d[i] = T(v[i]);
  }
};

struct Slice {  // a buffer bound at a byte offset
  id<MTLBuffer> b = nil;
  size_t off = 0;
};
template <class T>
inline Slice at(const MBuf<T>& m, int64_t elem_off = 0) {
  return Slice{m.buf, m.off + size_t(elem_off) * sizeof(T)};
}

inline void set_arg(id<MTLComputeCommandEncoder> e, int i, const Slice& s) {
  [e setBuffer:s.b offset:s.off atIndex:NSUInteger(i)];
}
template <class T>
inline void set_arg(id<MTLComputeCommandEncoder> e, int i, const MBuf<T>& b) {
  [e setBuffer:b.buf offset:b.off atIndex:NSUInteger(i)];
}
template <class T>
inline void set_arg(id<MTLComputeCommandEncoder> e, int i, const T& v) {
  static_assert(std::is_trivially_copyable_v<T>);
  [e setBytes:&v length:sizeof(T) atIndex:NSUInteger(i)];
}
template <class... A>
inline void set_args(id<MTLComputeCommandEncoder> e, const A&... a) {
  int i = 0;
  (set_arg(e, i++, a), ...);
}
// Scalars must have exactly the width the kernel declares (long / int / float).
inline int64_t L(int64_t v) { return v; }
inline int32_t I(int64_t v) { return int32_t(v); }
inline float F(double v) { return float(v); }

// ---------------------------------------------------------------- structs shared with kernels.hpp
struct GateDev {
  int ns, S0, n_g, fs, fg;
  float cs, cg;
};
struct NlGateDev {
  int ns, S0, n_g, fs, fg, r0off, gm, gr, grho;
  float cs, cg, a, b;
};
struct NdBlocksDev {  // vectorised node_div: the block table in float4 vectors
  static constexpr int kMax = 8;
  int nb;
  int off[kMax], w[kMax];
};
struct ZblDev {
  float c[4];
  float a_exp, a_pref, r_cut;
  int p;
};
struct BasisDev {
  int basis, n_basis, cut_p, transform, apply_cutoff;
  float prefactor, gcoeff, cut_rmax, tq, tp, ta, talpha;
};
struct ConvDev {
  int n_ins, C, nT, nco, nci, slabs, n_in_blk, in_dim, J, use_wm;
  int wstride;
  int o_in_off, o_out_off, o_wcol, o_d1, o_d2, o_sh_off, o_q0, o_eM, o_em1, o_em2;
  int o_tptr, o_pm2, o_comp_ptr, o_grp_k, o_grp_t0, o_grp_t1, o_tm1;
  int o_ic_off, o_ic_d, o_ic_m, o_oc_off, o_oc_d, o_oc_m;
  int o_sk_ptr, o_sm1, o_sg_ptr, o_sord_t, o_sord_M, o_ib_off, o_ib_d;
  int f_ecg, f_pcg;
};
struct SymDev {
  int C, n_comp, agnostic;
};
struct SymBlockDev {
  int L, n_store, out_off, P;
};
struct SplineLoc {
  float r_cut, seg_len, inv_seg_len;
  int n_el, n_int;
  int seg_start[RadialOp::kSeg + 1];
  int seg_n[RadialOp::kSeg];
  float seg_inv_h[RadialOp::kSeg];
  // per-pair grids (RadialOp::per_pair): nsp > 0, segments of pseg_len, records in the pseg buffer
  int nsp;
  float pseg_len, inv_pseg_len;
};
// RadialOp::PairSeg in float32 for the device locate: [ordered pair s * n_el + t][segment]
struct PairSegF {
  float inv_h;
  int start, n, pad;
};
static_assert(RadialOp::kSeg == 32, "k_locate hard-codes 32 spline segments");

}  // namespace metal_impl
using namespace metal_impl;

// ============================================================================ engine state
struct MValue {
  Kind kind = Kind::NodeFeat;
  Irreps ir;
  int64_t cols = 1;
  bool needs_grad = false;
  MBuf<float> data, grad;
  void* provider = nullptr;  // MRadial*
  int64_t width() const { return kind == Kind::NodeFeat ? ir.dim : cols; }
};

struct MGraph {
  int64_t N = 0, E = 0, S = 0;
  std::vector<int64_t> elem_ptr_h;
  MBuf<int32_t> species, sender, receiver, row_ptr, send_ptr, send_edges;
  // device-resident path only (built lazily after a graph rebuild)
  bool dev_ready = false;
  MBuf<int32_t> node_perm32, edge_perm32, sys_node_ptr, sys_nodes, sys_edge_ptr, sys_edges;
  // engine-owned graph (metal_graph.mm): integer image shifts [E, 3] in internal edge order and the system of
  // every internal node. host_edges is false after a GPU build until a host consumer copies the edges into the
  // host Graph (ensure_host_edges); internal edge ids are then the search's (edge_perm is the identity).
  bool owned = false, host_edges = true, device_built = false;
  MBuf<int32_t> img, node_sys;
};

// State of one cell-list search (metal_graph.mm): its command queue and library, and the buffers kept between the
// count and the fill pass.
struct MetalNlState {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> lib = nil;
  std::map<std::string, id<MTLComputePipelineState>> psos;
  int64_t N = 0, S = 0, total_bins = 0, n_edges = -1;
  float rc = 0;
  bool self_inter = false, mapped = false;
  metal_impl::Slice pos;  // float32 positions the search read (a caller's buffer or pos32)
  metal_impl::MBuf<float> pos32;
  metal_impl::MBuf<int32_t> sys, tab, bin_id, wrap, bin_count, slot, bin_start, order, counts, starts, status, bad_j,
      recv_order, send_map, scratch, etmp;
  metal_impl::MBuf<int64_t> total;
  explicit MetalNlState(id<MTLDevice> d);
  id<MTLComputePipelineState> pso(const char* name);
  // count pass (and everything before it); recv_order / send_map: receivers in that order, senders mapped
  int64_t count(const MetalNlInput& in, const int32_t* recv_order, const int32_t* send_map);
  void fill(metal_impl::Slice snd, metal_impl::Slice rcv, metal_impl::Slice shift);
  void check_status();  // raise the search's error flags (as the CUDA search words them)
};

struct MOp;
struct MPolarHost;  // metal_polar.mm
// The halo of a domain decomposition (MetalEngine::set_halo): the caller's rows, the internal rows of the
// current graph epoch (halo_map), and the host staging buffers of the exchange.
struct MHalo {
  bool on = false;
  std::vector<int64_t> send_off, recv_off;
  std::vector<int32_t> send_user, recv_user;
  int64_t max_cols = 0;
  std::function<void(int, int64_t, const float*, float*)> cb;
  std::vector<int64_t> send_idx, recv_idx, ghost_rows;  // internal rows; ghost_rows: the distinct receive rows
  int64_t mapped_epoch = -1, mapped_N = -1;
  std::vector<float> sendbuf, recvbuf;
  int exchanges = 0;  // exchanges (forward and reverse) of the last call (TM_TIMING)
  double exchange_ms = 0.0;  // their wall time: the GPU waits (wait_ms), the callbacks (cb_ms) and the packing
  double wait_ms = 0.0, cb_ms = 0.0;
};


struct MetalEngineImpl {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> lib = nil;
  std::map<std::string, id<MTLComputePipelineState>> psos;
  id<MTLCommandBuffer> cb = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  MBuf<int32_t> none;  // bound where a kernel argument is unused
  MBuf<float> nonef;
  double last_gpu_ms = 0;  // GPU time of the last flushed command buffer
  bool prof_on = false;
  std::map<std::string, int> dispatch_count;  // TM_TIMING: dispatches per kernel in the current call
  std::map<const void*, std::string> pso_names;
  std::vector<std::pair<std::string, double>>* prof_times = nullptr;
  void mark(const char* name) {  // TM_PROFILE: close the command buffer here and record its GPU time
    if (!prof_on || !prof_times) return;
    flush();
    prof_times->push_back({std::string("  ") + name, last_gpu_ms});
  }
  MBuf<float>& none_f() { return nonef; }

  int sh_lmax = 0, n_elements = 0;
  double r_max = 0;
  Options opt;
  std::vector<int32_t> present;
  double spline_err = 0;
  std::vector<std::string> notices;
  void notify(const std::string& m) {
    for (const auto& n : notices)
      if (n == m) return;
    notices.push_back(m);
  }
  int64_t subnormal_params = 0;  // subnormal parameter values kept by add_op (TM_FLUSH_SUBNORMAL=0), for the notice
  std::vector<MValue> values;
  std::vector<std::unique_ptr<MOp>> ops;
  Graph hg;  // host copy of the internal graph (also holds float64 vec / r / unit)
  std::vector<int64_t> node_perm, node_inv, edge_perm;
  MGraph g;
  int64_t version = -1;
  int64_t epoch = 0;  // incremented whenever the graph is rebuilt
  bool prepared = false;
  int Y_id = 0, r_id = 1, E_id = 2;
  size_t max_tg_mem = 32 * 1024;
  std::map<int, std::vector<double>> inputs;
  std::map<int, bool> input_per_system;  // set_input per_system: one row per system, gathered by MNodeInput
  std::vector<double> g_vec;
  // Metal has no float64 arithmetic: keep offsets on the host for the float64 API, and
  // split them for compensated device reduction before rounding the resident float32 outputs.
  std::vector<double> energy_offsets;
  MBuf<float> energy_offset_hi, energy_offset_lo;
  // device-resident path: float32 edge geometry and dE/dvec, and its shader library
  MBuf<float> dvec, dunit, dgvec, dforces, dvirial;
  MBuf<float> he;  // per-edge dE/dh shared by the convolution layers (receiver pass output)
  MBuf<float> grad_arena;  // storage of every value's gradient
  int64_t grad_arena_used = 0;
  id<MTLLibrary> dlib = nil;
  // long-range (polar) models (metal_polar.mm): the host float64 engine of the polar ops, the PolarMACE
  // harmonics frame (y, z, x) and the node values read back after a call (add_output)
  std::shared_ptr<MPolarHost> polar;
  // GPU work encoded since the last polar op (set by encoder() and gemm_mps); a polar op that finds it set waits for
  // the GPU (polar_syncs[0] forward, [1] backward, per call; reported by TM_PROFILE / TM_TIMING)
  bool gpu_since_host = false;
  int polar_syncs[2] = {0, 0};
  // execution order of the ops (polar_order, metal_polar.mm), of ops.size() ops and grouping on (1) / off (0)
  std::vector<MOp*> order;
  size_t order_ops = 0;
  int order_group = -1;
  std::string order_fallback;  // grouping on but the program order kept: why (reported with the sync counts)
  bool sh_yzx = false;
  std::vector<int> out_values;
  bool outputs_ready = false;  // the last call completed (node_output)
  // node values whose gradient is read back after a call (add_grad_output, grad_system_sums: MACEField's field
  // input), and whether the last completed call ran the backward pass that wrote it
  std::vector<int> grad_out_values;
  bool grad_ready = false;
  // the long-range sums of polar and MACELES models over a domain decomposition (set_halo_allreduce): the host
  // engine's (metal_polar.mm, polar_domain) while a halo is on
  std::function<void(double*, int64_t)> lr_reduce;
  bool lr_first = false;
  // engine-owned graph (metal_graph.mm): the cells of the calls on it, and the engine's own search
  std::vector<double> cells64, owned_shifts, owned_shifts_cells;  // owned_shifts: of graph epoch owned_shifts_epoch
  int64_t owned_shifts_epoch = -1;                                 // and cells owned_shifts_cells (host calls)
  MBuf<float> cells32;
  int64_t cells_S = -1;
  std::unique_ptr<MetalNlState> nl;
  MBuf<int32_t> geo_bad;  // [0] smallest invalid edge, [1] smallest nonfinite atom of the owned geometry

  MHalo halo;  // set_halo
  double* atom_vir = nullptr;   // set_atom_virial_output: [N][9] float64, host compute()
  MetalBufferRef atom_vir_dev;  // set_atom_virial_output_device: [N][9] float32, compute_device
  // Ghost rows skipped after the first interaction layer (as the CPU engine's skip_ghosts, TM_SKIP_GHOSTS): with a
  // halo the host graph sorts the ghosts (its receive rows) after the owned rows (split_built; elem_ptr then has
  // 2 n_elements + 1 ranges), owned_rows is their count (-1: not sorted, or a ghost receives edges), and
  // encode_network sets NA, the rows the row-local dispatches of the current op cover: N up to the first conv,
  // owned_rows from it on. Row kernels keep N as the block-major stride. skip_rows: owned_rows when the last call
  // skipped (its ghost node energies are zero), else -1.
  bool split_built = false;
  int64_t owned_rows = -1, NA = 0, skip_rows = -1;

  MValue& val(int id) { return values.at(size_t(id)); }

  // ---- command encoding
  id<MTLComputeCommandEncoder> encoder() {
    gpu_since_host = true;
    if (!cb) cb = [queue commandBuffer];
    if (!enc) enc = [cb computeCommandEncoder];
    return enc;
  }
  void end_encoder() {
    if (enc) [enc endEncoding];
    enc = nil;
  }
  // Replay of the small-call fixed cost (TM_METAL_REPLAY=0 turns it off; read at the start of every call):
  //   * the MPS GEMM kernels and matrix descriptors of a call are kept and replayed by the next calls on the same
  //     graph epoch instead of being rebuilt (about 1 us of CPU time per GEMM; a MACE-MP-0 step has about 50),
  //   * the command buffer is committed in growing chunks at op boundaries (commit_async), so the GPU starts on the
  //     first ops while the rest is still being encoded instead of after the whole step is encoded.
  // An indirect command buffer (the CUDA-graph analogue) cannot hold MPS kernels, and the non-MPS encoding it would
  // replace is about 0.03 ms of a 2.5 ms 64-atom step: the GPU execution dominates (see TM_TIMING).
  // Same kernels, arguments and order either way, so the results are bitwise identical.
  bool replay = true;
  // TM_METAL_FAST_GEMM=0 turns off (read at the start of every call): GEMMs with at most kSmallGemm output columns
  // (any row count: MPS takes 113 us for one column at 64-4096 rows), or at most kSmallGemm inner dimension and
  // kTransposedRows rows (above that MPS is faster), run in k_gemm_small instead of MPS; and the linear backward
  // uses pre-transposed weights at up to kTransposedRows rows (MPS is twice as slow with a transposed right operand
  // there, and as fast or faster above). Results may then differ from the MPS ones at float32 rounding level.
  bool fast_gemm = true;
  static constexpr int64_t kSmallGemm = 16, kTransposedRows = 2048;
  // MPS result guard: MPSMatrixMultiplication writes NaN into about 4 MiB of the result in the 8 MiB below a
  // 2 GiB-aligned GPU virtual address (and up to a few rows above it) when a large result matrix (58 MiB and more in
  // our tests; not 32 MiB) covers that address, whatever the inputs (macOS 27.2, M1 Max; reproduced outside
  // TurboMACE). The inputs may lie there, and our own kernels write there correctly. A result that comes within
  // kMpsBelow below such an address or kMpsAbove (plus 64 of its rows) above it is computed into gemm_scratch, which
  // lies away from them, and blitted into place: the same MPS kernel, so the same bits. (Metal places the buffers from
  // such an address upwards, so the window above it is kept tight.) Found as NaN energies from a 1728-atom attention model
  // whose 121 MB edge-MLP activations happened to cover one.
  // TM_TEST_METAL_GEMM_GUARD (read at the start of every call): 0 never, 1 for every MPS GEMM (tests).
  int gemm_guard = -1;
  MBuf<float> gemm_scratch;
  static constexpr uint64_t kMpsBoundary = uint64_t(1) << 31, kMpsBelow = uint64_t(16) << 20,
                            kMpsAbove = uint64_t(1) << 20;
  // the first multiple b of kMpsBoundary with lo < b + above, and whether [lo, lo + bytes) reaches b - below
  static uint64_t next_mps_boundary(uint64_t lo, uint64_t above) {
    const uint64_t from = lo + 1 > above ? lo + 1 - above : 0;
    return (from + kMpsBoundary - 1) / kMpsBoundary * kMpsBoundary;
  }
  static bool near_mps_boundary(uint64_t lo, uint64_t bytes, uint64_t below, uint64_t above) {
    return next_mps_boundary(lo, above) < lo + bytes + below;
  }
  Slice mps_scratch(size_t bytes, uint64_t below, uint64_t above);  // metal_pipelines.mm
  // TM_METAL_LIN_FUSED (read at the start of every call): the linear and element-linear layers run as one
  // k_lin_fused launch per layer and pass (every block, element and path) instead of one GEMM per block, path and
  // element (about 50 per MACE-MP-0 medium call, each with an MPS fixed cost of 20-40 us of GPU time). 0 off,
  // 1 at any size; default (-1) while the graph has at most kLinFusedMaxN nodes (faster there; on larger graphs the
  // MPS GEMMs are efficient and the fused kernel is slower). Single-GEMM layers with a short inner dimension stay
  // on k_gemm_small (MLinear::run_fused).
  int lin_fused = -1;
  // output tile of k_lin_fused: 32 x 32 up to kLinTile64N nodes (more threadgroups for small graphs), else 64 x 32
  // (fewer operand loads per multiply-add; 64 x 64 spills registers and is 1.5x slower per call);
  // TM_METAL_LIN_TILE=32 / 64 forces the tile height (for comparisons)
  int lin_tile = 0;
  static constexpr int64_t kLinTile64N = 256;
  static constexpr int64_t kLinFusedMaxN = 512;
  bool use_lin_fused(int64_t n_nodes) const { return lin_fused == 1 || (lin_fused == -1 && n_nodes <= kLinFusedMaxN); }
  std::vector<id<MTLCommandBuffer>> inflight;  // committed by commit_async, not yet waited for
  int cb_dispatches = 0;                       // dispatches encoded into the open command buffer
  std::map<std::tuple<bool, bool, int64_t, int64_t, int64_t, float, float>, MPSMatrixMultiplication*> mps_kernels;
  // keyed by the buffer's address: the cached MPSMatrix holds the buffer, so the address cannot be reused while cached
  std::map<std::tuple<const void*, size_t, int64_t, int64_t, int64_t>, MPSMatrix*> mps_matrices;
  int64_t mps_epoch = -1;
  void commit_async() {  // submit everything encoded so far without waiting (flush waits for it)
    end_encoder();
    cb_dispatches = 0;
    if (!cb) return;
    [cb commit];
    inflight.push_back(cb);
    cb = nil;
  }
  void flush() {  // submit everything encoded so far and wait for it
    commit_async();
    if (inflight.empty()) return;
    std::vector<id<MTLCommandBuffer>> done;
    done.swap(inflight);
    for (auto& c : done) [c waitUntilCompleted];
    last_gpu_ms = ([done.back() GPUEndTime] - [done.front() GPUStartTime]) * 1e3;
    for (auto& c : done)
      if ([c status] != MTLCommandBufferStatusCompleted) {
        NSString* d = [[c error] localizedDescription];
        fail(std::string("command buffer failed: ") + (d ? [d UTF8String] : "unknown error"));
      }
  }

  // quintic: the kernel reads the six-coefficient spline rows (MRadial::quintic)
  id<MTLComputePipelineState> pso(const std::string& name, id<MTLLibrary> from = nil, bool quintic = false);  // metal_pipelines.mm
  // fast_math only for sources without transcendental functions (the specialised conv / symmetric
  // contraction kernels are pure multiply-adds): it lets the compiler fuse them into FMAs
  id<MTLLibrary> compile(const std::string& src, const char* what, bool fast_math = false);  // metal_pipelines.mm

  template <class... A>
  void run_groups(id<MTLComputePipelineState> p, int64_t groups, int tg, size_t tgmem, const A&... a) {
    if (groups <= 0) return;
    if (size_t(tg) > [p maxTotalThreadsPerThreadgroup])
      fail("threadgroup of " + std::to_string(tg) + " threads exceeds the pipeline limit of " +
           std::to_string([p maxTotalThreadsPerThreadgroup]) + " (too many channels?)");
    if (tgmem > max_tg_mem)
      fail("a kernel needs " + std::to_string(tgmem) + " bytes of threadgroup memory, the device has " +
           std::to_string(max_tg_mem) + " (model too large for the generic Metal kernels)");
    auto e = encoder();
    ++cb_dispatches;
    ++dispatch_count[pso_names[(__bridge const void*)p]];
    [e setComputePipelineState:p];
    set_args(e, a...);
    if (tgmem) [e setThreadgroupMemoryLength:(tgmem + 15) & ~size_t(15) atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(NSUInteger(groups), 1, 1) threadsPerThreadgroup:MTLSizeMake(NSUInteger(tg), 1, 1)];
  }
  template <class... A>
  void run_1d(id<MTLComputePipelineState> p, int64_t n, const A&... a) {
    if (n <= 0) return;
    const int tg = int(std::min<NSUInteger>(256, [p maxTotalThreadsPerThreadgroup]));
    auto e = encoder();
    ++cb_dispatches;
    ++dispatch_count[pso_names[(__bridge const void*)p]];
    [e setComputePipelineState:p];
    set_args(e, a...);
    [e dispatchThreads:MTLSizeMake(NSUInteger(n), 1, 1) threadsPerThreadgroup:MTLSizeMake(NSUInteger(tg), 1, 1)];
  }

  // row-major C[m,n] = alpha op(A)[m,k] op(B)[k,n] + beta C (leading dimensions in elements), via MPS. A custom
  // simdgroup-matrix GEMM inside the compute encoder is slower than MPS on large graphs and no faster on small
  // ones, so the encoder switches around MPS calls are not the small-system floor.
  void gemm(bool tA, bool tB, int64_t m, int64_t n, int64_t k, float alpha, Slice A, int64_t lda, Slice B,
            int64_t ldb, float beta, Slice C, int64_t ldc) {
    if (m == 0 || n == 0 || k == 0) return;
    if (fast_gemm && !tA && (n <= kSmallGemm || (k <= kSmallGemm && m <= kTransposedRows))) {
      run_1d(pso("k_gemm_small"), m * n, L(m), I(n), I(k), F(alpha), F(beta), A, L(lda), B, L(ldb), I(tB ? 1 : 0), C,
             L(ldc));
      return;
    }
    gemm_mps(tA, tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
  }
  void gemm_mps(bool tA, bool tB, int64_t m, int64_t n, int64_t k, float alpha, Slice A, int64_t lda, Slice B,
                int64_t ldb, float beta, Slice C, int64_t ldc);  // metal_pipelines.mm
  void zero(const MBuf<float>& b, int64_t off_elems, int64_t n) {
    run_1d(pso("k_zero"), n, at(b, off_elems), L(n));
  }
};

struct MOp {
  std::vector<int> in;
  int out = -1;
  std::string tag;
  virtual ~MOp() = default;
  virtual void declare(MetalEngineImpl&) = 0;
  virtual void prepare(MetalEngineImpl&) {}
  virtual void forward(MetalEngineImpl&) = 0;
  virtual void backward(MetalEngineImpl&) {}
  // per-call buffers the op keeps between calls (sized by the graph and reallocated by the next call): reported by
  // memory_report, freed by release_workspace
  virtual int64_t workspace_bytes() const { return 0; }
  virtual void release_workspace() {}
};

namespace metal_impl {

using Eng = MetalEngineImpl;

struct MRadialExact;  // metal_radial_exact.mm

// Radial spline tables (built on the host by RadialOp). Every compute() locates each edge in the tables
// in float64 and stores (row, t, 1/h) next to the table.
// Exact mode (radial="exact", or the spline tables exceed the budget): the forward pass evaluates the radial
// MLP per edge and writes row e of `table` as (value, d/dr, 0, 0) per column with (row e, t = 0, 1/h = 1),
// so every consumer of the spline rows reads the exact values unchanged.
struct MRadial {
  RadialOp host;
  bool exact = false;
  bool quintic = false;  // the table rows hold six coefficients per column (else four, as the exact mode's rows)
  struct {                // the cubic tables of these elements exceeded the budget at this tolerance
    std::vector<int32_t> present;
    int64_t budget = -1;
    double tol = 0, rmin = 0;
  } cubic_over;
  std::shared_ptr<MRadialExact> ex;
  MBuf<float> table;
  MBuf<int32_t> loc_idx;
  MBuf<float> loc_t, loc_ih;
  MBuf<int32_t> pair_table;
  MBuf<PairSegF> pseg;  // per-pair grids: the segment records of every ordered element pair
  SplineLoc sploc{};
  explicit MRadial(const Params& p) : host(p) {}

  void fill_sploc() {  // constants of the device-side locate kernel
    const RadialOp& h = host;
    pair_table.upload(h.pair_table);
    sploc.nsp = 0;
    sploc.pseg_len = sploc.inv_pseg_len = 0.0f;
    if (h.per_pair) {
      std::vector<PairSegF> rec(h.pseg_rec.size());
      for (size_t k = 0; k < rec.size(); ++k) {
        const auto& q = h.pseg_rec[k];
        rec[k] = PairSegF{float(q.inv_h), q.start, q.n, 0};
      }
      pseg.upload(rec);
      sploc.nsp = h.nsp;
      sploc.pseg_len = float(h.pseg_len);
      sploc.inv_pseg_len = float(h.inv_pseg_len);
    } else {
      pseg.upload(std::vector<PairSegF>{PairSegF{0.0f, 0, 1, 0}});
    }
    sploc.r_cut = float(h.cut_rmax);
    sploc.seg_len = float(h.seg_len);
    sploc.inv_seg_len = float(h.inv_seg_len);
    sploc.n_el = h.n_el;
    sploc.n_int = to_i32(h.n_int, "spline intervals");
    for (int k = 0; k <= RadialOp::kSeg; ++k) sploc.seg_start[k] = to_i32(h.seg_start[k], "spline segment start");
    for (int k = 0; k < RadialOp::kSeg; ++k) {
      sploc.seg_n[k] = h.seg_n[k];
      sploc.seg_inv_h[k] = float(h.seg_inv_h[k]);
    }
  }

  void locate_edges(const Graph& hg, int64_t Ne) {
    loc_idx.ensure(size_t(Ne));
    loc_t.ensure(size_t(Ne));
    loc_ih.ensure(size_t(Ne));
    int32_t* li = loc_idx.p();
    float* lt = loc_t.p();
    float* lh = loc_ih.p();
    const RadialOp& h = host;
    par_for(Ne, [&](int64_t e) {
      const double r = hg.r[size_t(e)];
      li[e] = -1;
      lt[e] = 0;
      lh[e] = 0;
      if (r >= h.cut_rmax) return;
      const int s = hg.species[size_t(hg.sender[size_t(e)])], t = hg.species[size_t(hg.receiver[size_t(e)])];
      const int tab = h.pair_table[size_t(s) * h.n_el + t];
      if (tab < 0) return;
      // the host locate of the CPU engine (shared or per-pair grids); float after the float64 arithmetic
      int64_t row;
      double ts, inv_h;
      h.spline_locate(tab, r, row, ts, inv_h);
      lt[e] = float(ts);
      lh[e] = float(inv_h);
      li[e] = int32_t(row);
    });
  }
};
inline MRadial* radial_of(Eng& E, int id) {
  auto* p = static_cast<MRadial*>(E.val(id).provider);
  if (!p) fail("value is not a radial function");
  return p;
}

// metal_radial_exact.mm: upload the MLP and report the fallback (prepare); evaluate it for every edge (forward)
void exact_radial_prepare(MetalEngineImpl& E, MRadial& R);
void exact_radial_forward(MetalEngineImpl& E, MRadial& R);

struct MRadialOp : MOp {
  MRadial R;
  explicit MRadialOp(const Params& p) : R(p) {}
  // the edge locations (every call locates the edges again) and, in exact mode, the per-edge rows and activations
  int64_t workspace_bytes() const override;      // metal_radial_exact.mm
  void release_workspace() override;             // metal_radial_exact.mm
  int64_t table_bytes() const { return R.exact ? 0 : R.table.bytes(); }
  void declare(Eng& E) override {
    auto& v = E.val(out);
    v.kind = Kind::Edge;
    v.cols = 0;
    v.provider = &R;
  }
  void prepare(Eng& E) override {
    // per-pair grids as on the CPU and CUDA (TM_PAIR_GRID=0: one grid shared by every pair); a larger
    // element set reuses the tables of the pairs it has (TM_TABLE_INCR)
    // Cubic tables when they fit the memory budget, else quintic ones, which need fewer intervals for the same
    // tolerance but cost more per read, else the exact radial. TM_METAL_QUINTIC=0: never quintic, =1: always.
    const char* const force = std::getenv("TM_METAL_QUINTIC");
    const bool choose = !(force && *force) && E.opt.spline;
    bool quintic = force && *force && env_on("TM_METAL_QUINTIC");
    auto tables = [&] {
      R.host.prepare_tables(E.n_elements, E.opt, E.present, E.spline_err, true, RadialOp::pair_grid_enabled(), true,
                            false, false, nullptr, quintic, choose && !quintic);
    };
    if (choose) {
      // more elements only add tables: do not try the cubic ones again (it would drop the quintic ones to extend)
      auto& o = R.cubic_over;
      quintic = o.budget == E.opt.spline_mem_budget && o.tol == E.opt.spline_tol && o.rmin == E.opt.spline_rmin &&
                std::all_of(o.present.begin(), o.present.end(), [&](int32_t z) {
                  return std::find(E.present.begin(), E.present.end(), z) != E.present.end();
                });
    }
    tables();
    if (choose && !quintic && !R.host.use_spline) {
      R.cubic_over = {E.present, E.opt.spline_mem_budget, E.opt.spline_tol, E.opt.spline_rmin};
      quintic = true;
      tables();
    }
    if (!R.host.accuracy_notice.empty()) E.notify(R.host.accuracy_notice);
    if (!R.host.storage_notice.empty()) E.notify(R.host.storage_notice);
    R.exact = !R.host.use_spline;
    R.quintic = quintic && !R.exact;
    if (R.exact) {
      exact_radial_prepare(E, R);
      return;
    }
    // interleave the coefficients: [table][interval][nk][n_out] -> [table][interval][n_out][nk]
    {
      const auto& src = R.host.table;
      const int64_t n_out = R.host.n_out, nk = quintic ? 6 : 4, rows = int64_t(src.size()) / (nk * n_out);
      R.table.ensure(src.size());
      float* dst = R.table.p();
      const double* sp = src.data();
      par_for(rows, [&](int64_t r) {
        const double* a = sp + r * nk * n_out;
        float* b = dst + r * nk * n_out;
        for (int64_t c = 0; c < n_out; ++c)
          for (int64_t k = 0; k < nk; ++k) b[nk * c + k] = float(a[k * n_out + c]);
      });
    }
    R.fill_sploc();
  }
  void forward(Eng& E) override {
    if (R.exact) exact_radial_forward(E, R);
  }
};

// metal_encode.mm
std::unique_ptr<MOp> make_metal_op(const std::string& kind, const Params& p);
bool encode_network(MetalEngineImpl& E, int64_t N, int64_t Ne, bool need_grad, bool prof,
                    std::vector<std::pair<std::string, double>>& times);
// metal_polar.mm
std::unique_ptr<MOp> make_polar_metal_op(const std::string& kind, const Params& p);  // nullptr: not a polar op
bool polar_metal_kind(const std::string& kind);  // an op make_polar_metal_op builds (on the host float64 engine)
void polar_begin_call(MetalEngineImpl& E, const double* positions);  // positions [N,3], user order
void polar_end_call(MetalEngineImpl& E, double* forces, double* virial);  // - dE/dpos, + strain derivative
void polar_notices(MetalEngineImpl& E);  // fallbacks the polar ops took, into E.notices
const std::vector<MOp*>& polar_order(MetalEngineImpl& E);  // the ops in execution order (E.ops unless polar)
void polar_set_system_inputs(MetalEngineImpl& E, int64_t S, const double* cells, const double* pbc,
                             const double* charge, const double* spin, const double* field);
void polar_host_ensure(MetalEngineImpl& E);  // the host float64 engine (E.polar), created on first use
const double* polar_field(const MetalEngineImpl& E);  // external field [S,3] of set_system_inputs (null: none)
bool polar_long_range(const MetalEngineImpl& E);  // a long-range op reads the positions (lr_feat, lr_energy, lr_les)
void polar_domain(MetalEngineImpl& E, bool halo);  // the host engine's domain context: ghost mask, sums
// metal_engine.mm
// owned: no edge arrays, the graph the engine owns for nl_version (stage_owned says whether there is one)
void stage_graph(MetalEngineImpl& E, int64_t N, int64_t Ne, int64_t S, const int32_t* species,
                 const int32_t* system, const int32_t* sender, const int32_t* receiver, int64_t nl_version,
                 bool owned = false);
bool stage_owned(const MetalEngineImpl& E, int64_t N, int64_t Ne, int64_t S, int64_t nl_version);
void adopt_host_graph(MetalEngineImpl& E, int64_t N, int64_t Ne, int64_t S, const int32_t* species,
                      const int32_t* system, const int32_t* sender, const int32_t* receiver, int64_t nl_version);
void adopt_nodes(MetalEngineImpl& E, int64_t nl_version);
// metal_encode.mm: the halo's internal rows for the current graph (on a new epoch or halo), and one exchange of
// value v (reverse: its gradient) with the GPU work so far completed
bool skip_ghosts(const MetalEngineImpl& E);  // TM_SKIP_GHOSTS (default on) and a halo with receive rows
void halo_map(MetalEngineImpl& E);
void halo_exchange(MetalEngineImpl& E, int v, bool reverse);
std::vector<int> halo_values(const MetalEngineImpl& E, size_t op);
// metal_device.mm
void ensure_device_graph(MetalEngineImpl& E, int64_t N, int64_t Ne, int64_t S);
// Host access to regions of a caller's MTLBuffer (a torch MPS tensor). Recent PyTorch allocates MPS tensors in
// shared buffers, read and written in place; PyTorch 2.8 allocates them in private buffers, whose
// `contents` is no host address (nil or a small heap offset), so a region of any non-shared buffer goes through a
// shared staging copy (a blit on the GPU, completed before the call returns).
struct HostRegion {
  id<MTLBuffer> b = nil;
  size_t off = 0, bytes = 0;
  const char* p = nullptr;  // set by host_read: the region's host address (null for a nil buffer or no bytes)
};
// sets p of each region: in place in a shared buffer, the others copied into `stage` (one command buffer)
void host_read(std::initializer_list<HostRegion*> regions, id<MTLBuffer> __strong& stage);
void host_write(id<MTLBuffer> b, size_t off, const void* src, size_t bytes);  // src (host) into the region
// metal_graph.mm
void ensure_host_edges(MetalEngineImpl& E);  // the edges of a GPU-built graph, copied into the host Graph
void owned_shift(const MetalEngineImpl& E, int64_t e, double out[3]);  // float64 shift of internal edge e
void sys_edge_lists_device(MetalEngineImpl& E);  // ensure_device_graph's per-system edge list of a GPU build
void check_owned_geometry(MetalEngineImpl& E, int64_t N, const float* positions);  // after an owned device call

// The MPS wrapper synchronizes producers before entering the native engine. Both paths can
// therefore validate their shared-memory inputs without adding a device synchronization.
// shift(e, ue, k): component k of internal edge e's shift (ue its caller's id); edges [e0, e1) are checked,
// and the positions only when check_positions.
// 0 when internal edge e is valid, else the code of its first failed check (validate_geometry_with's messages)
template <typename Scalar, class Shift>
static int edge_geometry_error(const MetalEngineImpl& E, const Scalar* positions, const Shift& shift,
                               bool float_inverse, int64_t e) {
  const int64_t ue = E.edge_perm.empty() ? e : E.edge_perm[e];
  const int64_t s = E.node_perm[E.hg.sender[e]], r = E.node_perm[E.hg.receiver[e]];
  Scalar v[3];
  for (int k = 0; k < 3; ++k) {
    const Scalar sh = shift(e, ue, k);
    if (!std::isfinite(sh)) return 1;
    v[k] = positions[3 * r + k] - positions[3 * s + k] + sh;
    if (!std::isfinite(v[k])) return 2;
  }
  if (v[0] == 0 && v[1] == 0 && v[2] == 0) return 3;
  const Scalar r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (r2 == 0) return 4;
  if (!std::isfinite(r2)) return 5;
  const Scalar radius = std::sqrt(r2);
  // Radial spline location consumes a float radius on both Metal paths.
  if (float(radius) == 0 || (float_inverse && !std::isfinite(float(1.0 / radius)))) return 4;
  if (!std::isfinite(float(radius))) return 6;
  return 0;
}

template <typename Scalar, class Shift>
static void validate_geometry_with(MetalEngineImpl& E, int64_t N, const Scalar* positions, const Shift& shift,
                                   bool float_inverse, int64_t e0, int64_t e1, bool check_positions = true) {
  if (check_positions)
    for (int64_t i = 0; i < N; ++i)
      for (int k = 0; k < 3; ++k)
        if (!std::isfinite(positions[3 * i + k]))
          fail("geometry: nonfinite position for atom " + std::to_string(i));
  for (int64_t e = e0; e < e1; ++e) {
    const int err = edge_geometry_error(E, positions, shift, float_inverse, e);
    if (!err) continue;
    const std::string ue = std::to_string(E.edge_perm.empty() ? e : E.edge_perm[e]);
    switch (err) {
      case 1: fail("geometry: nonfinite shift for edge " + ue);
      case 2: fail("geometry: nonfinite displacement for edge " + ue);
      case 3:
        fail("geometry: coincident atoms " + std::to_string(E.node_perm[E.hg.sender[e]]) + " and " +
             std::to_string(E.node_perm[E.hg.receiver[e]]) + " on edge " + ue);
      case 5: fail("geometry: nonfinite squared distance for edge " + ue);
      case 6: fail("geometry: nonfinite float radius for edge " + ue);
      default: fail("geometry: edge " + ue + " distance is too small to evaluate safely");
    }
  }
}

// The edges are checked in parallel (TM_METAL_HOST_POST=0: serially, as before): the positions first, then every
// chunk finds its first invalid edge without raising, and the serial check runs from the first of them, so the
// error is the serial check's (the first invalid edge in edge order).
template <typename Scalar>
static void validate_geometry(MetalEngineImpl& E, int64_t N, int64_t Ne,
                              const Scalar* positions, const Scalar* shifts, bool float_inverse) {
  auto shift = [shifts](int64_t, int64_t ue, int k) { return shifts[3 * ue + k]; };
  if (Ne < 4096 || !env_on("TM_METAL_HOST_POST")) {
    validate_geometry_with(E, N, positions, shift, float_inverse, 0, Ne);
    return;
  }
  validate_geometry_with(E, N, positions, shift, float_inverse, 0, 0);  // the positions
  const int64_t nch = std::min<int64_t>(64, (Ne + 1023) / 1024);
  std::vector<int64_t> first(size_t(nch), Ne);
  par_chunks(nch, [&](int64_t c) {
    for (int64_t e = Ne * c / nch; e < Ne * (c + 1) / nch; ++e)
      if (edge_geometry_error(E, positions, shift, float_inverse, e)) {
        first[size_t(c)] = e;
        break;
      }
  });
  for (int64_t c = 0; c < nch; ++c)
    if (first[size_t(c)] < Ne) {
      validate_geometry_with(E, N, positions, shift, float_inverse, first[size_t(c)], Ne, false);
      return;
    }
}

}  // namespace metal_impl

}  // namespace turbomace
