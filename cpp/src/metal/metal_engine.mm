// Metal backend of the TurboMACE engine (Apple GPUs).
//
// Same op program and semantics as the CPU and CUDA backends (see engine.hpp), in float32 on the GPU:
// Apple GPUs have no float64. What stays float64 on the host (unified memory, so no copies):
//   * edge geometry (vec, r, unit, spherical harmonics) and the location of every edge in the spline
//     tables (the interval index needs float64 at large r),
//   * the per-system energy sum, dE/dvec from (dE/dY, dE/dr), the forces and the virial.
// The GPU runs everything in between (embedding, linears via MPS GEMMs, radial splines, convolutions,
// symmetric contractions, gates, readouts and their hand-written backward passes) as one command buffer.
//
// Shaders are compiled at engine start-up from the source in kernels.hpp (no offline Metal toolchain).
// These are the generic kernels of the CUDA backend ported one to one; the model-specialised (NVRTC-style)
// kernels are not ported yet.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../cpu/conv_host.hpp"
#include "../cpu/radial_host.hpp"
#include "../cpu/symcon_host.hpp"
#include "kernels.hpp"
#include "specialise.hpp"
#include "sph_msl.hpp"
#include "turbomace/env.hpp"
#include "turbomace/math/sph_harm_gen.hpp"
#include "turbomace/metal_engine.hpp"

namespace turbomace {

namespace {

constexpr int kMaxY = (sph::kMaxL + 1) * (sph::kMaxL + 1);

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("Metal backend: " + m); }

inline int pow2_at_least(int x) {
  int p = 32;
  while (p < x) p *= 2;
  return p;
}
inline bool env_off(const char* name) {  // switch explicitly set to 0
  const char* v = std::getenv(name);
  return v && std::string(v) == "0";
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

// One device per process (all buffers are created on it).
id<MTLDevice> g_device = nil;

id<MTLDevice> select_device(int index) {
  NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
  if (index < 0 || size_t(index) >= size_t([all count])) fail("device index out of range");
  id<MTLDevice> d = all[size_t(index)];
  if (g_device && g_device != d) fail("all Metal engines in a process must use the same device");
  g_device = d;
  return d;
}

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
};
static_assert(RadialOp::kSeg == 32, "k_locate hard-codes 32 spline segments");

}  // namespace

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
};

struct MOp;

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

  MValue& val(int id) { return values.at(size_t(id)); }

  // ---- command encoding
  id<MTLComputeCommandEncoder> encoder() {
    if (!cb) cb = [queue commandBuffer];
    if (!enc) enc = [cb computeCommandEncoder];
    return enc;
  }
  void end_encoder() {
    if (enc) [enc endEncoding];
    enc = nil;
  }
  void flush() {  // submit everything encoded so far and wait for it
    end_encoder();
    if (!cb) return;
    [cb commit];
    [cb waitUntilCompleted];
    last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      NSString* d = [[cb error] localizedDescription];
      cb = nil;
      fail(std::string("command buffer failed: ") + (d ? [d UTF8String] : "unknown error"));
    }
    cb = nil;
  }

  id<MTLComputePipelineState> pso(const std::string& name, id<MTLLibrary> from = nil) {
    const std::string key = name + "@" + (from ? std::to_string(reinterpret_cast<uintptr_t>((__bridge void*)from)) : "");
    auto it = psos.find(key);
    if (it != psos.end()) return it->second;
    id<MTLFunction> fn = [(from ? from : lib) newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) fail("kernel " + name + " not found");
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) fail("pipeline " + name + ": " + (err ? [[err localizedDescription] UTF8String] : "?"));
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "metal pipeline %-22s max threads/group %4lu  simd width %lu  static tg mem %lu B\n", name.c_str(),
              (unsigned long)[p maxTotalThreadsPerThreadgroup], (unsigned long)[p threadExecutionWidth],
              (unsigned long)[p staticThreadgroupMemoryLength]);
    psos[key] = p;
    pso_names[(__bridge const void*)p] = name;
    return p;
  }
  // fast_math only for sources without transcendental functions (the specialised conv / symmetric
  // contraction kernels are pure multiply-adds): it lets the compiler fuse them into FMAs
  id<MTLLibrary> compile(const std::string& src, const char* what, bool fast_math = false) {
    NSError* err = nil;
    MTLCompileOptions* o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    o.fastMathEnabled = fast_math ? YES : NO;  // NO: exp/tanh/pow keep their full float32 accuracy
#pragma clang diagnostic pop
    id<MTLLibrary> l = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&err];
    if (!l) fail(std::string("compiling ") + what + " shaders failed: " + (err ? [[err localizedDescription] UTF8String] : "?"));
    return l;
  }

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
    ++dispatch_count[pso_names[(__bridge const void*)p]];
    [e setComputePipelineState:p];
    set_args(e, a...);
    [e dispatchThreads:MTLSizeMake(NSUInteger(n), 1, 1) threadsPerThreadgroup:MTLSizeMake(NSUInteger(tg), 1, 1)];
  }

  // row-major C[m,n] = alpha op(A)[m,k] op(B)[k,n] + beta C (leading dimensions in elements), via MPS. A custom
  // simdgroup-matrix GEMM inside the compute encoder was tried twice: 20% slower than MPS at 512-1728 atoms and
  // within noise of it at 64 atoms, so the encoder switches around MPS calls are not the small-system floor.
  void gemm(bool tA, bool tB, int64_t m, int64_t n, int64_t k, float alpha, Slice A, int64_t lda, Slice B,
            int64_t ldb, float beta, Slice C, int64_t ldc) {
    if (m == 0 || n == 0 || k == 0) return;
    gemm_mps(tA, tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
  }
  void gemm_mps(bool tA, bool tB, int64_t m, int64_t n, int64_t k, float alpha, Slice A, int64_t lda, Slice B,
                int64_t ldb, float beta, Slice C, int64_t ldc) {
    ++dispatch_count["MPS gemm"];
    end_encoder();
    if (!cb) cb = [queue commandBuffer];
    @autoreleasepool {
      auto desc = [](int64_t rows, int64_t cols, int64_t ld) {
        return [MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(rows) columns:NSUInteger(cols)
                                                    rowBytes:NSUInteger(ld) * sizeof(float)
                                                    dataType:MPSDataTypeFloat32];
      };
      MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:A.b offset:A.off descriptor:desc(tA ? k : m, tA ? m : k, lda)];
      MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:B.b offset:B.off descriptor:desc(tB ? n : k, tB ? k : n, ldb)];
      MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:C.b offset:C.off descriptor:desc(m, n, ldc)];
      MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                                      transposeLeft:tA
                                                                     transposeRight:tB
                                                                         resultRows:NSUInteger(m)
                                                                      resultColumns:NSUInteger(n)
                                                                    interiorColumns:NSUInteger(k)
                                                                              alpha:double(alpha)
                                                                               beta:double(beta)];
      [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
    }
  }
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
};

namespace {

using Eng = MetalEngineImpl;

// Radial spline tables (built on the host by RadialOp). Every compute() locates each edge in the tables
// in float64 and stores (row, t, 1/h) next to the table.
struct MRadial {
  RadialOp host;
  MBuf<float> table;
  MBuf<int32_t> loc_idx;
  MBuf<float> loc_t, loc_ih;
  MBuf<int32_t> pair_table;
  SplineLoc sploc{};
  explicit MRadial(const Params& p) : host(p) {}

  void fill_sploc() {  // constants of the device-side locate kernel
    const RadialOp& h = host;
    pair_table.upload(h.pair_table);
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
      int sg = int(r * h.inv_seg_len);
      if (sg >= RadialOp::kSeg) sg = RadialOp::kSeg - 1;
      const double x = (r - sg * h.seg_len) * h.seg_inv_h[sg];
      int64_t i = int64_t(x);
      if (i >= h.seg_n[sg]) i = h.seg_n[sg] - 1;
      const int s = hg.species[size_t(hg.sender[size_t(e)])], t = hg.species[size_t(hg.receiver[size_t(e)])];
      const int tab = h.pair_table[size_t(s) * h.n_el + t];
      if (tab < 0) return;
      lt[e] = float(x - double(i));
      lh[e] = float(h.seg_inv_h[sg]);
      li[e] = int32_t(int64_t(tab) * h.n_int + h.seg_start[sg] + i);
    });
  }
};
MRadial* radial_of(Eng& E, int id) {
  auto* p = static_cast<MRadial*>(E.val(id).provider);
  if (!p) fail("value is not a radial function");
  return p;
}

// ============================================================================ ops
struct MEmbed : MOp {
  Irreps ir;
  MBuf<float> table;
  explicit MEmbed(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) { table.upload(p.reals("table")); }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
  }
  void forward(Eng& E) override {
    E.run_1d(E.pso("k_embed"), E.g.N * ir.dim, L(E.g.N), L(ir.dim), E.g.species, table, E.val(out).data);
  }
};

struct MLinear : MOp {
  Irreps ir_in, ir_out;
  std::vector<std::pair<int, int>> paths;
  std::vector<MBuf<float>> W;
  std::vector<std::pair<int, MBuf<float>>> bias;
  bool per_elem;
  MLinear(const Params& p, bool elem) : per_elem(elem) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    const auto& pp = p.ints("paths");
    for (size_t k = 0; k < pp.size() / 2; ++k) {
      paths.push_back({int(pp[2 * k]), int(pp[2 * k + 1])});
      MBuf<float> w;
      w.upload(p.reals("w" + std::to_string(k)));
      W.push_back(std::move(w));
    }
    if (p.has("bias_blocks"))
      for (auto bo : p.ints("bias_blocks")) {
        MBuf<float> b;
        b.upload(p.reals("b" + std::to_string(bo)));
        bias.push_back({int(bo), std::move(b)});
      }
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
  }
  void forward(Eng& E) override {
    const int64_t N = E.g.N;
    const MBuf<float>& x = E.val(in[0]).data;
    const MBuf<float>& y = E.val(out).data;
    E.zero(y, 0, N * ir_out.dim);
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[size_t(bi)];
      const auto& Bo = ir_out.b[size_t(bo)];
      const int64_t d = 2 * Bi.l + 1;
      if (!per_elem) {
        E.gemm(false, false, N * d, Bo.mul, Bi.mul, 1.0f, at(x, N * Bi.off), Bi.mul, at(W[k]), Bo.mul, 1.0f,
               at(y, N * Bo.off), Bo.mul);
      } else {
        const auto& ep = E.g.elem_ptr_h;
        for (size_t e = 0; e + 1 < ep.size(); ++e) {
          const int64_t a = ep[e], b = ep[e + 1];
          if (b == a) continue;
          E.gemm(false, false, (b - a) * d, Bo.mul, Bi.mul, 1.0f, at(x, N * Bi.off + a * d * Bi.mul), Bi.mul,
                 at(W[k], int64_t(e) * Bi.mul * Bo.mul), Bo.mul, 1.0f, at(y, N * Bo.off + a * d * Bo.mul), Bo.mul);
        }
      }
    }
    for (auto& bb : bias) {
      const auto& Bo = ir_out.b[size_t(bb.first)];
      E.run_1d(E.pso("k_bias"), N * Bo.mul, L(N), I(Bo.mul), bb.second, at(y, N * Bo.off));
    }
  }
  void backward(Eng& E) override {
    MValue& X = E.val(in[0]);
    if (!X.needs_grad) return;
    const int64_t N = E.g.N;
    const MBuf<float>& gy = E.val(out).grad;
    const MBuf<float>& gx = X.grad;
    for (size_t k = 0; k < paths.size(); ++k) {
      auto [bi, bo] = paths[k];
      const auto& Bi = ir_in.b[size_t(bi)];
      const auto& Bo = ir_out.b[size_t(bo)];
      const int64_t d = 2 * Bi.l + 1;
      if (!per_elem) {
        E.gemm(false, true, N * d, Bi.mul, Bo.mul, 1.0f, at(gy, N * Bo.off), Bo.mul, at(W[k]), Bo.mul, 1.0f,
               at(gx, N * Bi.off), Bi.mul);
      } else {
        const auto& ep = E.g.elem_ptr_h;
        for (size_t e = 0; e + 1 < ep.size(); ++e) {
          const int64_t a = ep[e], b = ep[e + 1];
          if (b == a) continue;
          E.gemm(false, true, (b - a) * d, Bi.mul, Bo.mul, 1.0f, at(gy, N * Bo.off + a * d * Bo.mul), Bo.mul,
                 at(W[k], int64_t(e) * Bi.mul * Bo.mul), Bo.mul, 1.0f, at(gx, N * Bi.off + a * d * Bi.mul), Bi.mul);
        }
      }
    }
  }
};

struct MAdd : MOp {
  void declare(Eng& E) override {
    E.val(out).kind = E.val(in[0]).kind;
    E.val(out).ir = E.val(in[0]).ir;
    E.val(out).cols = E.val(in[0]).cols;
  }
  void forward(Eng& E) override {
    const int64_t n = E.g.N * E.val(out).width();
    E.run_1d(E.pso("k_add"), n, L(n), E.val(in[0]).data, E.val(in[1]).data, E.val(out).data);
  }
  void backward(Eng& E) override {
    const int64_t n = E.g.N * E.val(out).width();
    for (int k = 0; k < 2; ++k)
      if (E.val(in[k]).needs_grad)
        E.run_1d(E.pso("k_axpy"), n, L(n), F(1.0), E.val(out).grad, E.val(in[k]).grad);
  }
};

struct MAct : MOp {
  int fn;
  float cst;
  explicit MAct(const Params& p) : fn(int(p.i("fn"))), cst(float(p.f("cst"))) {}
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = E.val(in[0]).ir;
  }
  void forward(Eng& E) override {
    const int64_t n = E.g.N * E.val(out).width();
    E.run_1d(E.pso("k_act"), n, L(n), I(fn), cst, E.val(in[0]).data, E.val(out).data);
  }
  void backward(Eng& E) override {
    if (!E.val(in[0]).needs_grad) return;
    const int64_t n = E.g.N * E.val(out).width();
    E.run_1d(E.pso("k_act_bwd"), n, L(n), I(fn), cst, E.val(in[0]).data, E.val(out).grad, E.val(in[0]).grad);
  }
};

struct MGate : MOp {
  Irreps ir_in, ir_out;
  GateDev G{};
  MBuf<int32_t> in_off, out_off, d, mul, goff;
  explicit MGate(const Params& p) {
    ir_in = Irreps::from(p.ints("irreps_in"));
    ir_out = Irreps::from(p.ints("irreps_out"));
    G.ns = int(p.i("n_scalars"));
    G.S0 = int(ir_in.b[0].mul);
    G.fs = int(p.ints("acts")[0]);
    G.fg = int(p.ints("acts")[1]);
    G.cs = float(p.reals("csts")[0]);
    G.cg = float(p.reals("csts")[1]);
    std::vector<int32_t> io, oo, vd, vm, vg;
    const auto& gg = p.ints("gated");
    for (size_t k = 0; k + 2 < gg.size(); k += 3) {
      io.push_back(to_i32(ir_in.b[size_t(gg[k])].off, "gate offset"));
      oo.push_back(to_i32(ir_out.b[size_t(gg[k + 1])].off, "gate offset"));
      vd.push_back(2 * ir_in.b[size_t(gg[k])].l + 1);
      vm.push_back(int32_t(ir_in.b[size_t(gg[k])].mul));
      vg.push_back(int32_t(gg[k + 2]));
    }
    G.n_g = int(vd.size());
    in_off.upload(io); out_off.upload(oo); d.upload(vd); mul.upload(vm); goff.upload(vg);
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir_out;
  }
  void forward(Eng& E) override {
    if (!E.g.N) return;
    const MBuf<float>& x = E.val(in[0]).data;
    E.run_groups(E.pso("k_gate"), E.g.N, 128, 0, L(E.g.N), G, in_off, out_off, d, mul, goff, x, x, E.val(out).data,
                 x, I(0));
  }
  void backward(Eng& E) override {
    if (!E.g.N || !E.val(in[0]).needs_grad) return;
    const MBuf<float>& x = E.val(in[0]).data;
    E.run_groups(E.pso("k_gate"), E.g.N, 128, 0, L(E.g.N), G, in_off, out_off, d, mul, goff, x,
                 E.val(out).grad, x, E.val(in[0]).grad, I(1));
  }
};

struct MRadialOp : MOp {
  MRadial R;
  explicit MRadialOp(const Params& p) : R(p) {}
  void declare(Eng& E) override {
    auto& v = E.val(out);
    v.kind = Kind::Edge;
    v.cols = 0;
    v.provider = &R;
  }
  void prepare(Eng& E) override {
    R.host.prepare_tables(E.n_elements, E.opt, E.present, E.spline_err, true);
    if (!R.host.accuracy_notice.empty()) E.notify(R.host.accuracy_notice);
    if (!R.host.storage_notice.empty()) E.notify(R.host.storage_notice);
    if (!R.host.use_spline)
      fail("the Metal backend needs radial spline tables: raise spline_mem_budget or spline_tol");
    // interleave the coefficients: [table][interval][4][n_out] -> [table][interval][n_out][4]
    {
      const auto& src = R.host.table;
      const int64_t n_out = R.host.n_out, rows = int64_t(src.size()) / (4 * n_out);
      R.table.ensure(src.size());
      float* dst = R.table.p();
      const double* sp = src.data();
      par_for(rows, [&](int64_t r) {
        const double* a = sp + r * 4 * n_out;
        float* b = dst + r * 4 * n_out;
        for (int64_t c = 0; c < n_out; ++c)
          for (int k = 0; k < 4; ++k) b[4 * c + k] = float(a[k * n_out + c]);
      });
    }
    R.fill_sploc();
  }
  void forward(Eng&) override {}
};

struct MEdgeSum : MOp {
  int64_t col;
  explicit MEdgeSum(const Params& p) : col(p.i("col")) {}
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
  }
  void run(Eng& E, bool bwd) {
    MRadial* R = radial_of(E, in[0]);
    const MBuf<float>& go = bwd ? E.val(out).grad : E.val(out).data;
    E.run_1d(E.pso("k_edge_sum"), E.g.N * 32, L(E.g.N), L(R->host.n_out), L(col), R->table, E.g.row_ptr,
             R->loc_idx, R->loc_t, R->loc_ih, go, E.val(out).data, E.val(E.r_id).grad, I(bwd));
  }
  void forward(Eng& E) override { run(E, false); }
  void backward(Eng& E) override { run(E, true); }
};

struct MNodeDiv : MOp {
  float a, b;
  MBuf<int32_t> boff, bw;
  int nb = 0;
  explicit MNodeDiv(const Params& p) : a(float(p.f("a"))), b(float(p.f("b"))) {}
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = E.val(in[0]).ir;
    std::vector<int32_t> o, w;
    const Irreps& ir = E.val(in[0]).ir;
    for (size_t k = 0; k < ir.b.size(); ++k) {
      o.push_back(to_i32(ir.b[k].off, "node_div offset"));
      w.push_back(to_i32(ir.block_dim(int(k)), "node_div width"));
    }
    nb = int(o.size());
    boff.upload(o);
    bw.upload(w);
  }
  void forward(Eng& E) override {
    E.run_groups(E.pso("k_node_div"), E.g.N, 128, 0, L(E.g.N), I(nb), boff, bw, a, b, E.val(in[1]).data,
                 E.val(in[0]).data, E.val(out).data);
  }
  void backward(Eng& E) override {
    MValue& X = E.val(in[0]);
    MValue& Rho = E.val(in[1]);
    E.run_groups(E.pso("k_node_div_bwd"), E.g.N, 128, 0, L(E.g.N), I(nb), boff, bw, a, b, Rho.data,
                 E.val(out).data, E.val(out).grad, X.needs_grad ? X.grad : E.none_f(), Rho.needs_grad ? Rho.grad : E.none_f(),
                 I(X.needs_grad), I(Rho.needs_grad));
  }
};

struct MZbl : MOp {
  ZblDev z{};
  MBuf<float> radii, Z;
  explicit MZbl(const Params& p) {
    const auto& c = p.reals("c");
    for (int k = 0; k < 4; ++k) z.c[k] = float(c[size_t(k)]);
    z.p = int(p.i("p"));
    z.a_exp = float(p.f("a_exp"));
    z.a_pref = float(p.f("a_prefactor"));
    radii.upload(p.reals("radii"));
    Z.upload(p.reals("Z"));
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
    z.r_cut = float(E.r_max);
  }
  void run(Eng& E, bool bwd) {
    const MBuf<float>& go = bwd ? E.val(out).grad : E.val(out).data;
    E.run_1d(E.pso("k_zbl"), E.g.N * 32, L(E.g.N), z, radii, Z, E.g.row_ptr, E.g.sender, E.g.species,
             E.val(E.r_id).data, go, E.val(out).data, E.val(E.r_id).grad, I(bwd));
  }
  void forward(Eng& E) override { run(E, false); }
  void backward(Eng& E) override { run(E, true); }
};

struct MEnergy : MOp {
  float scale;
  double shift;
  int64_t n_scaled;
  std::vector<double> e0;
  explicit MEnergy(const Params& p)
      : scale(float(p.f("scale"))), shift(p.f("shift")), n_scaled(p.i("n_scaled")), e0(p.reals("e0")) {}
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeScalar;
    E.val(out).cols = 1;
    E.energy_offsets.resize(e0.size());
    std::vector<float> hi(e0.size()), lo(e0.size());
    for (size_t k = 0; k < e0.size(); ++k) {
      E.energy_offsets[k] = e0[k] + shift;
      hi[k] = float(E.energy_offsets[k]);
      lo[k] = float(E.energy_offsets[k] - double(hi[k]));
    }
    E.energy_offset_hi.upload(hi);
    E.energy_offset_lo.upload(lo);
  }
  void forward(Eng& E) override {
    const int64_t N = E.g.N;
    const MBuf<float>& o = E.val(out).data;
    E.zero(o, 0, N);
    for (int64_t k = 0; k < n_scaled; ++k) E.run_1d(E.pso("k_axpy"), N, L(N), scale, E.val(in[size_t(k)]).data, o);
    for (size_t k = size_t(n_scaled); k < in.size(); ++k)
      E.run_1d(E.pso("k_axpy"), N, L(N), F(1.0), E.val(in[k]).data, o);
  }
  void backward(Eng& E) override {
    const int64_t N = E.g.N;
    for (size_t k = 0; k < in.size(); ++k)
      if (E.val(in[k]).needs_grad)
        E.run_1d(E.pso("k_axpy"), N, L(N), int64_t(k) < n_scaled ? scale : 1.0f, E.val(out).grad, E.val(in[k]).grad);
  }
};

constexpr size_t kHeBudget = size_t(1) << 30;  // bytes of per-edge dE/dh the fused backward may keep

struct MConv : MOp {
  ConvOp host;
  ConvDev c{};
  MBuf<int32_t> itab;
  MBuf<float> ftab;
  int threads = 32;
  id<MTLLibrary> jit = nil;  // model-specialised kernels (spline weights only); nil = generic kernels
  bool jit_tried = false;
  std::vector<int32_t> it;  // tables under construction
  std::vector<float> ft;

  template <class V>
  int addi(const V& v) {
    const int off = int(it.size());
    for (auto x : v) it.push_back(int32_t(x));
    return off;
  }
  template <class V>
  int addf(const V& v) {
    const int off = int(ft.size());
    for (auto x : v) ft.push_back(float(x));
    return off;
  }

  explicit MConv(const Params& p) : host(p) {
    std::vector<int32_t> vin, vout, vw, vd1, vd2, vsh, vq0{0}, vM, vm1, vm2, vib, vibd;
    std::vector<float> vcg;
    for (const auto& I_ : host.ins) {
      vin.push_back(to_i32(host.ir_in.b[size_t(I_.in_block)].off, "conv offset"));
      vout.push_back(to_i32(host.ir_out.b[size_t(I_.out_block)].off, "conv offset"));
      vw.push_back(to_i32(I_.w_off, "conv weight column"));
      vd1.push_back(2 * host.ir_in.b[size_t(I_.in_block)].l + 1);
      vd2.push_back(2 * host.ir_out.b[size_t(I_.out_block)].l + 1);
      vsh.push_back(I_.sh_off);
      for (size_t q = 0; q < I_.cg.size(); ++q) {
        vM.push_back(I_.M[q]);
        vm1.push_back(I_.m1[q]);
        vm2.push_back(I_.m2[q]);
        vcg.push_back(float(I_.cg[q]));
      }
      vq0.push_back(int32_t(vcg.size()));
    }
    for (auto& B : host.ir_in.b) {
      vib.push_back(to_i32(B.off, "conv offset"));
      vibd.push_back(2 * B.l + 1);
    }
    for (auto& B : host.ir_out.b)
      if (B.mul != host.C) fail("conv: non-uniform channel count");
    c.n_ins = int(host.ins.size());
    c.C = int(host.C);
    c.o_in_off = addi(vin); c.o_out_off = addi(vout); c.o_wcol = addi(vw); c.o_d1 = addi(vd1); c.o_d2 = addi(vd2);
    c.o_sh_off = addi(vsh); c.o_q0 = addi(vq0); c.o_eM = addi(vM); c.o_em1 = addi(vm1); c.o_em2 = addi(vm2);
    c.f_ecg = addf(vcg);
    c.n_in_blk = int(vib.size());
    c.o_ib_off = addi(vib); c.o_ib_d = addi(vibd);
    c.in_dim = to_i32(host.ir_in.dim, "conv input width");
    build_T_tables();
    itab.upload(it);
    ftab.upload(ft);
    it.clear(); it.shrink_to_fit();
    ft.clear(); ft.shrink_to_fit();
    threads = pow2_at_least(c.C);
    if (threads > 1024) fail("conv: more than 1024 channels");
  }

  // Group the sparse CG entries of every path by (M, m1): T[M,m1] = sum_m2 cg * Y[m2]. The forward groups the
  // entries by M; the sender pass regroups the same entries by m1 (same tables as the CUDA backend).
  void build_T_tables() {
    std::vector<int32_t> v_tptr{0}, v_pm2, v_gk{0}, v_gM, v_gt{0}, v_tm1, v_sk{0}, v_sm1, v_sg{0}, v_so_t, v_so_M;
    std::vector<float> v_pcg;
    for (const auto& I_ : host.ins) {
      std::map<std::pair<int, int>, std::vector<std::pair<int, double>>> ent;  // (M,m1) -> (m2,cg)
      for (size_t q = 0; q < I_.cg.size(); ++q) ent[{I_.M[q], I_.m1[q]}].push_back({I_.m2[q], I_.cg[q]});
      const int32_t t0 = int32_t(v_tptr.size()) - 1;
      std::vector<std::pair<int, int>> keys;  // entry t0 + i -> (M, m1), sorted by (M, m1)
      for (auto& [key, lst] : ent) {
        keys.push_back(key);
        for (auto& [m2, cg] : lst) {
          v_pm2.push_back(int32_t(I_.sh_off + m2));
          v_pcg.push_back(float(cg));
        }
        v_tptr.push_back(int32_t(v_pm2.size()));
      }
      for (size_t i = 0; i < keys.size(); ++i) {  // forward groups: consecutive entries with equal M
        if (i == 0 || keys[i].first != keys[i - 1].first) {
          if (i) v_gt.push_back(int32_t(t0 + int32_t(i)));
          v_gM.push_back(keys[i].first);
        }
        v_tm1.push_back(int32_t(host.ir_in.b[size_t(I_.in_block)].off / host.C + keys[i].second));
      }
      if (!keys.empty()) v_gt.push_back(int32_t(t0 + int32_t(keys.size())));
      v_gk.push_back(int32_t(v_gM.size()));
      std::map<int, std::vector<std::pair<int, int>>> by_m1;  // m1 -> (t, M)
      for (size_t i = 0; i < keys.size(); ++i) by_m1[keys[i].second].push_back({int(t0 + int32_t(i)), keys[i].first});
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
    c.o_tptr = addi(v_tptr); c.o_pm2 = addi(v_pm2); c.f_pcg = addf(v_pcg);
    c.o_tm1 = addi(v_tm1);
    c.o_sk_ptr = addi(v_sk); c.o_sm1 = addi(v_sm1); c.o_sg_ptr = addi(v_sg); c.o_sord_t = addi(v_so_t);
    c.o_sord_M = addi(v_so_M);
    // forward: group the (path, M) groups by their target output component; simdgroups own components
    const int64_t Cc = host.C;
    c.nco = int(host.ir_out.dim / Cc);
    c.nci = int(host.ir_in.dim / Cc);
    c.slabs = int((Cc + 31) / 32);
    std::vector<std::vector<std::array<int32_t, 3>>> by_comp(size_t(c.nco));  // cid -> (k, t0, t1)
    for (size_t k = 0; k < host.ins.size(); ++k) {
      const int32_t cbase = int32_t(host.ir_out.b[size_t(host.ins[k].out_block)].off / Cc);
      for (int g = v_gk[k]; g < v_gk[k + 1]; ++g)
        by_comp[size_t(cbase + v_gM[size_t(g)])].push_back({int32_t(k), v_gt[size_t(g)], v_gt[size_t(g) + 1]});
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
    std::vector<int32_t> ico, icd, icm, oco, ocd, ocm;
    for (auto& B : host.ir_in.b)
      for (int m = 0; m < 2 * B.l + 1; ++m) {
        ico.push_back(int32_t(B.off));
        icd.push_back(2 * B.l + 1);
        icm.push_back(m);
      }
    for (auto& B : host.ir_out.b)
      for (int m = 0; m < 2 * B.l + 1; ++m) {
        oco.push_back(int32_t(B.off));
        ocd.push_back(2 * B.l + 1);
        ocm.push_back(m);
      }
    c.o_comp_ptr = addi(cp); c.o_grp_k = addi(gk_); c.o_grp_t0 = addi(g0); c.o_grp_t1 = addi(g1);
    c.o_ic_off = addi(ico); c.o_ic_d = addi(icd); c.o_ic_m = addi(icm);
    c.o_oc_off = addi(oco); c.o_oc_d = addi(ocd); c.o_oc_m = addi(ocm);
  }

  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = host.ir_out;
  }
  size_t sh_fwd() const {
    return sizeof(float) * (size_t(c.nco) * 32 + 2 * size_t(c.nT) + size_t(c.nci) * 32 + size_t(c.n_ins) * 32);
  }
  size_t sh_send_blk() const { return sizeof(float) * (size_t(c.in_dim) + 2 * size_t(c.nT)); }
  size_t sh_send() const {
    return sizeof(float) * (4 * (2 * size_t(c.nT) + size_t(c.n_ins) * 32) + 4 * size_t(c.nci) * 32);
  }
  size_t sh_recv(int nY) const { return sizeof(float) * size_t(nY + 1) * size_t(threads + 2 * (threads / 32)); }
  void prepare(Eng& E) override {
    if (sh_fwd() > E.max_tg_mem)
      fail("conv: the forward kernel needs " + std::to_string(sh_fwd()) + " bytes of threadgroup memory (limit " +
           std::to_string(E.max_tg_mem) + ")");
    if (std::min(sh_send(), sh_send_blk()) > E.max_tg_mem)
      fail("conv: the sender kernels exceed the threadgroup memory");
    if (sh_recv(int(E.val(E.Y_id).cols)) > E.max_tg_mem)
      fail("conv: the receiver kernel exceeds the threadgroup memory");
    if (env_flag("TM_DEBUG") && !jit_tried) {
      size_t q = 0;
      for (const auto& I_ : host.ins) q += I_.cg.size();
      fprintf(stderr, "metal conv: %d paths, %zu CG entries, %d (M,m1) pairs, C=%d, in comps %d, out comps %d\n", c.n_ins, q,
              c.nT, c.C, c.nci, c.nco);
    }
    if (!jit_tried) {
      jit_tried = true;
      if (!env_off("TM_JIT")) {
        try {
          jit = E.compile(metal_src::gen_conv_src(host, int(E.val(E.Y_id).cols), env_flag("TM_FUSE")), "specialised convolution",
                          !env_off("TM_FASTMATH"));
        } catch (const std::exception& ex) {
          fprintf(stderr, "turbomace: %s\n", ex.what());
          E.notify("a convolution layer could not use the model-specialised Metal kernels (see the message on "
                   "standard error): using the generic Metal kernels, which are several times slower");
        }
      }
    }
  }
  int64_t sh_recv_jit(int nY) const { return int64_t(sizeof(float)) * 2 * (nY + 1) * (threads / 32); }

  // weights come from the spline table (per-edge location) or from a materialised edge value (Att block)
  void run_fwd(Eng& E) {
    MValue& Wv = E.val(in[2]);
    ConvDev cc = c;
    MRadial* R = Wv.provider ? radial_of(E, in[2]) : nullptr;
    cc.use_wm = R ? 0 : 1;
    cc.wstride = R ? 0 : int(Wv.cols);
    const MValue& Yv = E.val(in[1]);
    if (jit && R) {
      E.run_1d(E.pso("conv_fwd_jit", jit), E.g.N * c.slabs * 32, L(E.g.N), I(c.C), L(R->host.n_out), R->table,
               E.g.row_ptr, E.g.sender, R->loc_idx, R->loc_t, Yv.data, E.val(in[0]).data, E.val(out).data);
      return;
    }
    E.run_groups(E.pso("k_conv_fwd"), E.g.N * c.slabs, 128, sh_fwd(), L(E.g.N), cc, itab, ftab,
                 R ? R->table : E.none_f(), L(R ? R->host.n_out : 0), E.g.row_ptr, E.g.sender,
                 R ? R->loc_idx : E.none, R ? R->loc_t : E.none_f(), R ? E.none_f() : Wv.data, Yv.data,
                 I(Yv.cols), E.val(in[0]).data, E.val(out).data);
  }
  void forward(Eng& E) override {
    if (E.g.N == 0) return;
    run_fwd(E);
  }
  void backward(Eng& E) override {
    if (E.g.N == 0) return;
    MValue& Hv = E.val(in[0]);
    MValue& Yv = E.val(in[1]);
    MValue& Wv = E.val(in[2]);
    const int nY = int(Yv.cols);
    MRadial* R = Wv.provider ? radial_of(E, in[2]) : nullptr;
    ConvDev cc = c;
    cc.use_wm = R ? 0 : 1;
    cc.wstride = R ? 0 : int(Wv.cols);
    cc.J = int(std::max<int64_t>(1, std::min<int64_t>(8, (256 + E.g.N - 1) / E.g.N)));
    if (const char* jv = std::getenv("TM_RECV_J")) cc.J = std::max(1, std::atoi(jv));
    const MBuf<float>& tbl = R ? R->table : E.none_f();
    const int64_t n_out = R ? R->host.n_out : 0;
    if (jit && R) {
      // The receiver pass also stores dE/dh per edge, so the sender pass is a plain sum and does not read the
      // spline table again (unless the per-edge buffer would exceed the budget).
      const int64_t he_elems = E.g.E * c.nci * int64_t(c.C);
      const bool use_he = Hv.needs_grad && size_t(he_elems) * sizeof(float) <= kHeBudget && env_flag("TM_FUSE");  // fused is opt-in: the sender pass got cheap with float4 rows
      if (use_he) E.he.ensure(size_t(he_elems));
      E.run_groups(E.pso("conv_recv_jit", jit), E.g.N * cc.J, threads, size_t(sh_recv_jit(nY)), L(E.g.N), I(c.C),
                   I(cc.J), L(n_out), tbl, E.g.row_ptr, E.g.sender, R->loc_idx, R->loc_t, R->loc_ih, Yv.data,
                   Hv.data, E.val(out).grad, Yv.grad, E.val(E.r_id).grad, use_he ? E.he : E.none_f(), I(use_he));
      E.mark("conv receiver pass");
      if (use_he)
        E.run_1d(E.pso("k_conv_gather_he"), E.g.N * c.slabs * 32, L(E.g.N), cc, itab, E.g.send_ptr, E.g.send_edges,
                 R->loc_idx, E.he, Hv.grad);
      else if (Hv.needs_grad)
        E.run_1d(E.pso("conv_send_jit", jit), E.g.N * c.slabs * 32, L(E.g.N), I(c.C), L(n_out), tbl, E.g.send_ptr,
                 E.g.send_edges, E.g.receiver, R->loc_idx, R->loc_t, Yv.data, E.val(out).grad, Hv.grad);
      E.mark("conv sender pass");
      return;
    }
    E.run_groups(E.pso("k_conv_bwd_recv"), E.g.N * cc.J, threads, sh_recv(nY), L(E.g.N), cc, itab, ftab, tbl,
                 L(n_out), E.g.row_ptr, E.g.sender, R ? R->loc_idx : E.none, R ? R->loc_t : E.none_f(),
                 R ? R->loc_ih : E.none_f(), R ? E.none_f() : Wv.data,
                 (!R && Wv.needs_grad) ? Wv.grad : E.none_f(), I(!R && Wv.needs_grad), Yv.data, I(nY), Hv.data,
                 E.val(out).grad, Yv.grad, E.val(E.r_id).grad);
    if (!Hv.needs_grad) return;
    const bool blk = E.g.N >= 160 ? sh_send_blk() <= E.max_tg_mem : sh_send() > E.max_tg_mem;
    if (blk)
      E.run_groups(E.pso("k_conv_bwd_send_blk"), E.g.N, threads, sh_send_blk(), L(E.g.N), cc, itab, ftab, tbl,
                   L(n_out), E.g.send_ptr, E.g.send_edges, E.g.receiver, R ? R->loc_idx : E.none,
                   R ? R->loc_t : E.none_f(), R ? E.none_f() : Wv.data, Yv.data, I(nY), E.val(out).grad, Hv.grad);
    else
      E.run_groups(E.pso("k_conv_bwd_send"), E.g.N * c.slabs, 128, sh_send(), L(E.g.N), cc, itab, ftab, tbl,
                   L(n_out), E.g.send_ptr, E.g.send_edges, E.g.receiver, R ? R->loc_idx : E.none,
                   R ? R->loc_t : E.none_f(), R ? E.none_f() : Wv.data, Yv.data, I(nY), E.val(out).grad, Hv.grad);
  }
};

struct MSymcon : MOp {
  SymconOp host;
  SymDev d{};
  MBuf<int32_t> comp_off, comp_d, comp_m, el_slot;
  struct Blk {
    SymBlockDev dev{};
    MBuf<int32_t> parent, last, pM, pmono;
    MBuf<float> coef;
    MBuf<float> coef_jit;  // the coefficients in the order the specialised kernels consume them
  };
  std::vector<Blk> blks;
  int threads = 32;
  id<MTLLibrary> lib = nil;
  id<MTLLibrary> jit = nil;  // monomials and entries baked in; nil = generic kernels
  bool jit_tried = false;
  MBuf<int32_t> tile_start, tile_n;  // slot-uniform tiles of up to 8 atoms for the specialised kernels
  int n_tiles = 0;
  int64_t tiles_epoch = -1;
  explicit MSymcon(const Params& p) : host(p) {
    std::vector<int32_t> co, cd;
    for (int i = 0; i < host.n_comp; ++i) {
      co.push_back(to_i32(host.ir_in.b[size_t(host.comp_block[size_t(i)])].off, "symcon offset"));
      cd.push_back(2 * host.ir_in.b[size_t(host.comp_block[size_t(i)])].l + 1);
    }
    comp_off.upload(co);
    comp_d.upload(cd);
    comp_m.upload(host.comp_m);
    d.C = int(host.C);
    d.n_comp = int(host.n_comp);
    d.agnostic = host.agnostic;
    threads = pow2_at_least(d.C);
    if (threads > 1024) fail("symcon: more than 1024 channels");
    blks.resize(host.blocks.size());
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = host.ir_out;
  }
  void prepare(Eng& E) override {
    host.prepare_coefs(E.n_elements, E.present);
    el_slot.upload(host.el_slot);
    int max_store = 1, max_d = 1;
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const auto& B = host.blocks[b];
      Blk& K = blks[b];
      int n_store = 0;
      for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
      K.parent.upload(B.parent);
      K.last.upload(B.last);
      K.pM.upload(B.pM);
      K.pmono.upload(B.pmono);
      K.coef.upload(B.coef);
      K.dev.L = B.L;
      K.dev.n_store = n_store;
      K.dev.P = to_i32(int64_t(B.pM.size()), "symcon entries");
      K.dev.out_off = to_i32(host.ir_out.b[b].off, "symcon offset");
      max_store = std::max(max_store, n_store);
      max_d = std::max(max_d, 2 * B.L + 1);
    }
    std::ostringstream s;
    s << "#include <metal_stdlib>\nusing namespace metal;\ntypedef float fp;\n#define SYM_NCOMP " << std::max(1, d.n_comp)
      << "\n#define SYM_NSTORE " << max_store << "\n#define SYM_MAXD " << max_d << "\n"
      << metal_src::kSymcon;
    lib = E.compile(s.str(), "symmetric contraction");
    if (!jit_tried) {
      jit_tried = true;
      build_jit(E);
    }
    if (jit) permute_coefficients();  // the coefficients change with the present elements
  }
  // tiles of up to kSymTile consecutive atoms that share an element (atoms are sorted by element)
  void build_tiles(Eng& E) {
    if (tiles_epoch == E.epoch) return;
    std::vector<int32_t> ts, tn;
    const auto& ep = E.g.elem_ptr_h;
    for (size_t e = 0; e + 1 < ep.size(); ++e)
      for (int64_t a = ep[e]; a < ep[e + 1]; a += metal_src::kSymTile) {
        ts.push_back(int32_t(a));
        tn.push_back(int32_t(std::min<int64_t>(metal_src::kSymTile, ep[e + 1] - a)));
      }
    n_tiles = int(ts.size());
    tile_start.upload(ts);
    tile_n.upload(tn);
    tiles_epoch = E.epoch;
  }
  void run_jit(Eng& E, id<MTLComputePipelineState> pj, bool bwd) {
    auto e = E.encoder();
    [e setComputePipelineState:pj];
    int i = 0;
    set_arg(e, i++, L(E.g.N)); set_arg(e, i++, I(d.C)); set_arg(e, i++, E.g.species); set_arg(e, i++, el_slot);
    set_arg(e, i++, tile_start); set_arg(e, i++, tile_n); set_arg(e, i++, E.val(in[0]).data);
    set_arg(e, i++, bwd ? E.val(out).grad : E.val(out).data);
    for (auto& K : blks) set_arg(e, i++, K.coef_jit);
    if (bwd) set_arg(e, i++, E.val(in[0]).grad);
    const int slabs = (d.C + 31) / 32;
    [e setThreadgroupMemoryLength:size_t(2 * metal_src::kSymChunk * 32) * sizeof(float) atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(NSUInteger(n_tiles) * NSUInteger(slabs), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(NSUInteger(metal_src::kSymTile) * 32, 1, 1)];
  }
  // coefficient table in the consumption order of the specialised kernels: [slot][rank][C]
  void permute_coefficients() {
    for (size_t b = 0; b < host.blocks.size(); ++b) {
      const auto& B = host.blocks[b];
      const std::vector<int> order = metal_src::sym_entry_order(B);
      const size_t P = B.pM.size(), C = size_t(d.C);
      if (P == 0 || B.coef.empty()) continue;
      const size_t n_slots = B.coef.size() / (P * C);
      blks[b].coef_jit.ensure(B.coef.size());
      float* dst = blks[b].coef_jit.p();
      for (size_t sl = 0; sl < n_slots; ++sl)
        for (size_t k = 0; k < P; ++k)
          for (size_t u = 0; u < C; ++u) dst[(sl * P + k) * C + u] = float(B.coef[(sl * P + size_t(order[k])) * C + u]);
    }
  }
  void build_jit(Eng& E) {
    if (env_off("TM_JIT")) return;
    // keep the generated code small: very large monomial sets use the generic kernels
    size_t total = 0;
    bool small = host.n_comp <= 64 && host.blocks.size() <= 16;
    for (const auto& B : host.blocks) {
      int n_store = 0;
      for (auto pr : B.parent) n_store = std::max(n_store, pr + 1);
      if (n_store > 160 || B.pM.size() > 1500) small = false;
      total += B.pM.size() + size_t(n_store);
    }
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "metal symcon: %d components, %zu blocks, %zu entries+stored in total, specialised: %s\n", int(host.n_comp),
              host.blocks.size(), total, (small && total <= 4000) ? "yes" : "no");
    if (!small || total > 4000) {
      E.notify("the symmetric contraction of this model is too large for the model-specialised Metal kernels "
               "(limits: 160 stored monomials, 1500 entries per block, 64 input components, 4000 in total): "
               "using the generic Metal kernels, which are much slower");
      return;
    }
    try {
      jit = E.compile(metal_src::gen_symcon_src(host), "specialised symmetric contraction", !env_off("TM_FASTMATH"));
    } catch (const std::exception& ex) {
      fprintf(stderr, "turbomace: %s\n", ex.what());
      E.notify("the symmetric contraction could not use the model-specialised Metal kernels (see the message on "
               "standard error): using the generic Metal kernels, which are much slower");
    }
  }
  void forward(Eng& E) override {
    if (E.g.N == 0) return;
    if (jit) {
      build_tiles(E);
      auto pj = E.pso("symcon_fwd_jit", jit);
      run_jit(E, pj, false);
      return;
    }
    auto p = E.pso("k_symcon_fwd", lib);
    for (auto& K : blks)
      E.run_groups(p, E.g.N, threads, 0, L(E.g.N), d, K.dev, comp_off, comp_d, comp_m, el_slot, E.g.species,
                   K.parent, K.last, K.pM, K.pmono, K.coef, E.val(in[0]).data, E.val(out).data);
  }
  void backward(Eng& E) override {
    if (E.g.N == 0 || !E.val(in[0]).needs_grad) return;
    if (jit) {
      build_tiles(E);
      auto pj = E.pso("symcon_bwd_jit", jit);
      run_jit(E, pj, true);
      return;
    }
    auto p = E.pso("k_symcon_bwd", lib);
    for (auto& K : blks)
      E.run_groups(p, E.g.N, threads, 0, L(E.g.N), d, K.dev, comp_off, comp_d, comp_m, el_slot, E.g.species,
                   K.parent, K.last, K.pM, K.pmono, K.coef, E.val(in[0]).data, E.val(out).grad,
                   E.val(in[0]).grad);
  }
};

struct MEdgeMlp : MOp {
  RadialOp host;  // basis parameters
  BasisDev B{};
  MBuf<float> bw, radii;
  std::vector<MBuf<float>> W;
  std::vector<int64_t> width;
  std::vector<int> act;
  std::vector<float> cst;
  int64_t nb, K;
  float r_max;
  MBuf<float> F_, dF, cut, dcut, G, Gp, gF;
  std::vector<MBuf<float>> Z, Hs;
  explicit MEdgeMlp(const Params& p) : host(p) {
    nb = host.n_basis;
    K = p.i("n_out");
    r_max = float(p.f("r_max"));
    const auto& a = p.ints("mlp_acts");
    const auto& cs = p.reals("mlp_csts");
    for (size_t j = 0; j < a.size(); ++j) {
      const std::string key = j == 0 ? "w_r" : "w" + std::to_string(j);
      MBuf<float> w;
      w.upload(p.reals(key));
      W.push_back(std::move(w));
      width.push_back(p.shape.at(key)[1]);
      act.push_back(int(a[j]));
      cst.push_back(float(cs[j]));
    }
    Z.resize(W.size());
    Hs.resize(W.size());
    bw.upload(host.bw.empty() ? std::vector<double>{0.0} : host.bw);
    radii.upload(host.radii.empty() ? std::vector<double>{0.0} : host.radii);
    B.basis = host.basis; B.n_basis = int(nb); B.cut_p = host.cut_p; B.transform = host.transform;
    B.apply_cutoff = host.apply_cutoff; B.prefactor = float(host.prefactor); B.gcoeff = float(host.gcoeff);
    B.cut_rmax = float(host.cut_rmax); B.tq = float(host.tq); B.tp = float(host.tp); B.ta = float(host.ta);
    B.talpha = float(host.talpha);
  }
  void declare(Eng& E) override {
    E.val(out).kind = Kind::Edge;
    E.val(out).cols = K;
  }
  void forward(Eng& E) override {
    const int64_t Ne = E.g.E;
    if (Ne == 0) return;
    F_.ensure(size_t(Ne * nb)); dF.ensure(size_t(Ne * nb)); cut.ensure(size_t(Ne)); dcut.ensure(size_t(Ne));
    E.run_1d(E.pso("k_mlp_feats"), Ne, L(Ne), B, bw, radii, E.g.sender, E.g.receiver, E.g.species,
             E.val(E.r_id).data, F_, dF, cut, dcut);
    const size_t Lr = W.size();
    Z[0].ensure(size_t(Ne * width[0]));
    E.gemm(false, false, Ne, width[0], nb, 1.0f, at(F_), nb, at(W[0]), width[0], 0.0f, at(Z[0]), width[0]);
    E.run_1d(E.pso("k_mlp_addnodes"), Ne * width[0], L(Ne), L(width[0]), E.g.sender, E.g.receiver,
             E.val(in[1]).data, E.val(in[2]).data, Z[0]);
    for (size_t j = 0; j < Lr; ++j) {
      const int64_t n = Ne * width[j];
      Hs[j].ensure(size_t(n));
      if (act[j] >= 0) {
        E.run_1d(E.pso("k_act"), n, L(n), I(act[j]), cst[j], Z[j], Hs[j]);
      } else {  // identity: y = 1 * x
        E.run_1d(E.pso("k_act"), n, L(n), I(0), 1.0f, Z[j], Hs[j]);
      }
      if (j + 1 < Lr) {
        Z[j + 1].ensure(size_t(Ne * width[j + 1]));
        E.gemm(false, false, Ne, width[j + 1], width[j], 1.0f, at(Hs[j]), width[j], at(W[j + 1]), width[j + 1], 0.0f,
               at(Z[j + 1]), width[j + 1]);
      }
    }
    E.run_1d(E.pso("k_mlp_out"), Ne * K, L(Ne), L(K), r_max, I(B.apply_cutoff), E.val(E.r_id).data, cut,
             Hs[Lr - 1], E.val(out).data);
  }
  void backward(Eng& E) override {
    const int64_t Ne = E.g.E, N = E.g.N;
    if (Ne == 0) return;
    const size_t Lr = W.size();
    const MBuf<float>& gr = E.val(E.r_id).grad;
    int64_t maxw = 0;
    for (auto w : width) maxw = std::max(maxw, w);
    G.ensure(size_t(Ne * maxw));
    Gp.ensure(size_t(Ne * maxw));
    E.run_1d(E.pso("k_mlp_gout"), Ne, L(Ne), L(K), r_max, I(B.apply_cutoff), E.val(E.r_id).data, cut, dcut,
             E.val(out).grad, Hs[Lr - 1], G, gr);
    for (size_t j = Lr; j-- > 0;) {
      if (act[j] >= 0)
        E.run_1d(E.pso("k_mlp_dact"), Ne * width[j], L(Ne * width[j]), I(act[j]), cst[j], Z[j], G);
      if (j == 0) break;
      E.gemm(false, true, Ne, width[j - 1], width[j], 1.0f, at(G), width[j], at(W[j]), width[j], 0.0f, at(Gp),
             width[j - 1]);
      std::swap(G, Gp);
    }
    gF.ensure(size_t(Ne * nb));
    E.gemm(false, true, Ne, nb, width[0], 1.0f, at(G), width[0], at(W[0]), width[0], 0.0f, at(gF), nb);
    E.run_1d(E.pso("k_mlp_gr"), Ne, L(Ne), I(nb), gF, dF, gr);
    MValue& Av = E.val(in[1]);
    MValue& Bv = E.val(in[2]);
    if (N && (Av.needs_grad || Bv.needs_grad))
      E.run_1d(E.pso("k_mlp_gnodes"), N * width[0], L(N), L(width[0]), E.g.send_ptr, E.g.send_edges, E.g.row_ptr, G,
               Av.needs_grad ? Av.grad : E.none_f(), Bv.needs_grad ? Bv.grad : E.none_f(), I(Av.needs_grad),
               I(Bv.needs_grad));
  }
};

struct MNodeInput : MOp {
  Irreps ir;
  explicit MNodeInput(const Params& p) : ir(Irreps::from(p.ints("irreps_out"))) {}
  void declare(Eng& E) override {
    E.val(out).kind = Kind::NodeFeat;
    E.val(out).ir = ir;
  }
  void forward(Eng& E) override {  // host gather (unified memory), before the command buffer is committed
    auto it = E.inputs.find(out);
    const int64_t N = E.g.N, D = ir.dim;
    if (it == E.inputs.end() || int64_t(it->second.size()) != N * D) fail("node_input: missing or wrong-size input");
    float* dst = E.val(out).data.p();
    const double* src = it->second.data();
    const int64_t* perm = E.node_perm.data();
    par_for(N, [&](int64_t j) {
      for (int64_t k = 0; k < D; ++k) dst[j * D + k] = float(src[perm[j] * D + k]);
    });
  }
};

std::unique_ptr<MOp> make_metal_op(const std::string& kind, const Params& p) {
  if (kind == "embed") return std::make_unique<MEmbed>(p);
  if (kind == "linear") return std::make_unique<MLinear>(p, false);
  if (kind == "elem_linear") return std::make_unique<MLinear>(p, true);
  if (kind == "add") return std::make_unique<MAdd>();
  if (kind == "act") return std::make_unique<MAct>(p);
  if (kind == "gate") return std::make_unique<MGate>(p);
  if (kind == "radial") return std::make_unique<MRadialOp>(p);
  if (kind == "edge_sum") return std::make_unique<MEdgeSum>(p);
  if (kind == "node_div") return std::make_unique<MNodeDiv>(p);
  if (kind == "zbl") return std::make_unique<MZbl>(p);
  if (kind == "energy") return std::make_unique<MEnergy>(p);
  if (kind == "conv") return std::make_unique<MConv>(p);
  if (kind == "symcon") return std::make_unique<MSymcon>(p);
  if (kind == "edge_mlp") return std::make_unique<MEdgeMlp>(p);
  if (kind == "node_input") return std::make_unique<MNodeInput>(p);
  fail("unknown op '" + kind + "'");
}

}  // namespace

// ============================================================================ public API
std::vector<std::string> MetalEngine::list_devices() {
  std::vector<std::string> names;
  NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
  for (id<MTLDevice> d in all) names.push_back([[d name] UTF8String]);
  return names;
}

MetalEngine::MetalEngine(int n_values, int n_elements, int sh_lmax, double r_max, int device)
    : impl(std::make_unique<MetalEngineImpl>()) {
  auto& E = *impl;
  E.dev = select_device(device);
  E.queue = [E.dev newCommandQueue];
  if (!E.queue) fail("could not create a command queue");
  E.max_tg_mem = size_t([E.dev maxThreadgroupMemoryLength]);
  E.lib = E.compile(metal_src::kCommon, "common");
  E.none.ensure(4);
  E.nonef.ensure(4);
  if (sh_lmax > sph::kMaxL) fail("sh_lmax above generated maximum");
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

MetalEngine::~MetalEngine() = default;

std::string MetalEngine::device_name() const { return [[impl->dev name] UTF8String]; }

void MetalEngine::add_op(const std::string& kind, std::vector<int> in, int out, const Params& p) {
  auto op = make_metal_op(kind, p);
  op->tag = kind;
  op->in = std::move(in);
  op->out = out;
  op->declare(*impl);
  bool ng = false;
  for (int i : op->in) ng = ng || impl->val(i).needs_grad;
  impl->val(out).needs_grad = impl->val(out).needs_grad || ng;
  impl->ops.push_back(std::move(op));
  impl->prepared = false;
}
void MetalEngine::set_options(const Options& o) {
  o.validate();
  if (o.spline_rmin >= impl->r_max) throw std::invalid_argument("spline_rmin must be below the model cutoff");
  impl->opt = o;
  impl->prepared = false;
}
void MetalEngine::set_present_elements(const std::vector<int32_t>& els) {
  std::vector<int32_t> sorted = els;
  std::sort(sorted.begin(), sorted.end());
  if (impl->prepared && sorted == impl->present) return;  // same set: keep the spline tables
  impl->present = std::move(sorted);
  impl->prepared = false;
}
double MetalEngine::spline_error() const { return impl->spline_err; }
std::vector<std::string> MetalEngine::notices() const { return impl->notices; }
void MetalEngine::set_input(int id, const std::vector<double>& v) { impl->inputs[id] = v; }

// graph (host sort on neighbour-list change), op preparation and value buffers
// The MPS wrapper synchronizes producers before entering the native engine. Both paths can
// therefore validate their shared-memory inputs without adding a device synchronization.
template <typename Scalar>
static void validate_geometry(MetalEngineImpl& E, int64_t N, int64_t Ne,
                              const Scalar* positions, const Scalar* shifts, bool float_inverse) {
  for (int64_t i = 0; i < N; ++i)
    for (int k = 0; k < 3; ++k)
      if (!std::isfinite(positions[3 * i + k]))
        fail("geometry: nonfinite position for atom " + std::to_string(i));
  for (int64_t e = 0; e < Ne; ++e) {
    const int64_t ue = E.edge_perm[e];
    const int64_t s = E.node_perm[E.hg.sender[e]], r = E.node_perm[E.hg.receiver[e]];
    Scalar v[3];
    for (int k = 0; k < 3; ++k) {
      if (!std::isfinite(shifts[3 * ue + k]))
        fail("geometry: nonfinite shift for edge " + std::to_string(ue));
      v[k] = positions[3 * r + k] - positions[3 * s + k] + shifts[3 * ue + k];
      if (!std::isfinite(v[k]))
        fail("geometry: nonfinite displacement for edge " + std::to_string(ue));
    }
    if (v[0] == 0 && v[1] == 0 && v[2] == 0)
      fail("geometry: coincident atoms " + std::to_string(s) + " and " + std::to_string(r) +
           " on edge " + std::to_string(ue));
    const Scalar r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if (r2 == 0)
      fail("geometry: edge " + std::to_string(ue) + " distance is too small to evaluate safely");
    if (!std::isfinite(r2))
      fail("geometry: nonfinite squared distance for edge " + std::to_string(ue));
    const Scalar radius = std::sqrt(r2);
    // Radial spline location consumes a float radius on both Metal paths.
    if (float(radius) == 0 || (float_inverse && !std::isfinite(float(1.0 / radius))))
      fail("geometry: edge " + std::to_string(ue) + " distance is too small to evaluate safely");
    if (!std::isfinite(float(radius)))
      fail("geometry: nonfinite float radius for edge " + std::to_string(ue));
  }
}

static void stage_graph(MetalEngineImpl& E, int64_t N, int64_t Ne, int64_t S, const int32_t* species,
                        const int32_t* system, const int32_t* sender, const int32_t* receiver, int64_t nl_version) {
  MGraph& g = E.g;
  Graph& hg = E.hg;
  {
    if (N > INT32_MAX || Ne > INT32_MAX) fail("graph exceeds the int32 index range");
    const bool rebuild = nl_version < 0 || nl_version != E.version || N != g.N || Ne != g.E || S != g.S;
    if (rebuild) {
      build_graph_host(hg, E.node_perm, E.node_inv, E.edge_perm, E.n_elements, N, Ne, S, species, system, sender,
                       receiver);
      g.N = N;
      g.E = Ne;
      g.S = S;
      g.elem_ptr_h = hg.elem_ptr;
      g.species.upload(hg.species);
      g.sender.upload(hg.sender);
      g.receiver.upload(hg.receiver);
      g.row_ptr.upload(hg.row_ptr);
      g.send_ptr.upload(hg.send_ptr);
      g.send_edges.upload(hg.send_edges);
      g.dev_ready = false;
      ++E.epoch;
      E.version = nl_version;
      // elements present in this graph extend the prepared set
      std::vector<int32_t> need = E.present;
      for (int el = 0; el < E.n_elements; ++el)
        if (hg.elem_ptr[size_t(el) + 1] > hg.elem_ptr[size_t(el)] &&
            !std::binary_search(E.present.begin(), E.present.end(), el))
          need.push_back(el);
      if (need.size() != E.present.size()) {
        std::sort(need.begin(), need.end());
        E.present = need;
        E.prepared = false;
      }
    }
    if (!E.prepared) {
      E.spline_err = 0.0;
      for (auto& op : E.ops) op->prepare(E);
      E.prepared = true;
    }
    // All gradient buffers are views into one arena so a backward pass clears them with a single dispatch
    // (a small-system step is bound by the ~30 us per dispatch, and there were 31 separate clears).
    size_t arena_elems = 0;
    std::vector<size_t> grad_at(E.values.size(), 0);
    for (size_t i = 0; i < E.values.size(); ++i) {
      auto& v = E.values[i];
      const size_t n = v.kind == Kind::Edge ? size_t(Ne * v.cols) : size_t(N * v.width());
      v.data.ensure(n);
      if (v.needs_grad) {
        grad_at[i] = arena_elems;
        arena_elems += (n + 63) & ~size_t(63);  // 256-byte aligned views
      }
    }
    E.grad_arena.ensure(arena_elems);
    E.grad_arena_used = int64_t(arena_elems);
    for (size_t i = 0; i < E.values.size(); ++i) {
      auto& v = E.values[i];
      if (!v.needs_grad) continue;
      v.grad.buf = E.grad_arena.buf;
      v.grad.off = grad_at[i] * sizeof(float);
      v.grad.n = v.kind == Kind::Edge ? size_t(Ne * v.cols) : size_t(N * v.width());
    }

  }
}

// forward ops and (when forces or the virial are wanted) the backward pass, encoded into the command
// buffer; returns whether a backward pass was encoded
static bool encode_network(MetalEngineImpl& E, int64_t N, int64_t Ne, bool need_grad, bool prof,
                           std::vector<std::pair<std::string, double>>& times) {
  E.prof_on = prof;
  E.prof_times = &times;
  {
    auto step = [&](const std::string& name, auto&& fn) {
      if (!prof) {
        fn();
        return;
      }
      fn();
      E.flush();
      times.push_back({name, E.last_gpu_ms});
    };
    for (auto& op : E.ops) step("fwd " + op->tag, [&] { op->forward(E); });

    const bool want_grad = need_grad && E.values[size_t(E.E_id)].needs_grad;
    if (want_grad) {
      step("bwd init", [&] {
        E.zero(E.grad_arena, 0, E.grad_arena_used);
        if (N) E.run_1d(E.pso("k_fill"), N, L(N), F(1.0), E.values[size_t(E.E_id)].grad);
      });
      for (auto it = E.ops.rbegin(); it != E.ops.rend(); ++it) {
        bool any = false;
        for (int i : (*it)->in) any = any || E.val(i).needs_grad;
        if (any) step("bwd " + (*it)->tag, [&] { (*it)->backward(E); });
      }
    }
    return want_grad;
  }
}

// shader library, permutations, per-system lists and float32 edge buffers of the device kernels
static void ensure_device_graph(MetalEngineImpl& E, int64_t N, int64_t Ne, int64_t S) {
  MGraph& g = E.g;
  if (!E.dlib) {
      std::ostringstream src;
      src << metal_src::kDevice;
      std::string t = src.str();
      const std::string head = "typedef float fp;\n";  // the spherical harmonics go after the typedef
      t.insert(t.find(head) + head.size(), metal_src::kSph);
      E.dlib = E.compile(t, "device geometry");
    }
    if (!g.dev_ready) {  // permutations and per-system lists for the device kernels
      const Graph& hg = E.hg;
      g.node_perm32.upload(E.node_perm);
      g.edge_perm32.upload(E.edge_perm);
      std::vector<int32_t> snp(size_t(S + 1), 0), sep(size_t(S + 1), 0), sn_list(static_cast<size_t>(N)), se_list(static_cast<size_t>(Ne));
      for (int64_t j = 0; j < N; ++j) snp[size_t(hg.system[size_t(j)]) + 1]++;
      for (int64_t e = 0; e < Ne; ++e) sep[size_t(hg.system[size_t(hg.receiver[size_t(e)])]) + 1]++;
      for (int64_t k = 0; k < S; ++k) {
        snp[size_t(k) + 1] += snp[size_t(k)];
        sep[size_t(k) + 1] += sep[size_t(k)];
      }
      std::vector<int32_t> cn(snp.begin(), snp.end() - 1), ce(sep.begin(), sep.end() - 1);
      for (int64_t j = 0; j < N; ++j) sn_list[size_t(cn[size_t(hg.system[size_t(j)])]++)] = int32_t(j);
      for (int64_t e = 0; e < Ne; ++e) se_list[size_t(ce[size_t(hg.system[size_t(hg.receiver[size_t(e)])])]++)] = int32_t(e);
      g.sys_node_ptr.upload(snp);
      g.sys_edge_ptr.upload(sep);
      g.sys_nodes.upload(sn_list);
      g.sys_edges.upload(se_list);
      g.dev_ready = true;
    }
    E.dvec.ensure(size_t(3 * Ne));
    E.dunit.ensure(size_t(3 * Ne));
    E.dgvec.ensure(size_t(3 * Ne));
}

void MetalEngine::compute(int64_t N, int64_t Ne, int64_t S, const double* positions, const int32_t* species,
                          const int32_t* system, const int32_t* sender, const int32_t* receiver,
                          const double* shifts, int64_t nl_version, bool need_forces, bool need_virial,
                          double* energy, double* forces, double* virial, double* node_energy) {
  auto& E = *impl;
  MGraph& g = E.g;
  Graph& hg = E.hg;
  @autoreleasepool {
    static const bool prof = env_flag("TM_PROFILE");
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t_host0 = now();

    stage_graph(E, N, Ne, S, species, system, sender, receiver, nl_version);

    // Forces and the virial are float64 sums on the host by default. TM_GPU_FORCES=1 computes them on the GPU in
    // float32 instead (as the zero-copy path does): no measurable gain up to 14k atoms (host post-processing is
    // about 2-5 ms of a 35-300 ms step) and it gives up the float64 accumulation.
    static const bool gpu_forces = env_flag("TM_GPU_FORCES");
    const bool gpu_post = (need_forces || need_virial) && gpu_forces;
    validate_geometry(E, N, Ne, positions, shifts, gpu_post);
    if (gpu_post) ensure_device_graph(E, N, Ne, S);

    // ------------------------------------------------ geometry (float64 on the host)
    const int nY = int(E.values[0].cols);
    float* dvecp = gpu_post ? E.dvec.p() : nullptr;
    float* dunitp = gpu_post ? E.dunit.p() : nullptr;
    {
      float* Yp = E.values[0].data.p();
      float* rp = E.values[1].data.p();
      const int64_t* nperm = E.node_perm.data();
      const int64_t* eperm = E.edge_perm.data();
      const int L_ = E.sh_lmax;
      par_for(Ne, [&](int64_t e) {
        const int64_t ue = eperm[e];
        const int64_t s = nperm[hg.sender[size_t(e)]], t = nperm[hg.receiver[size_t(e)]];
        double v[3];
        for (int k = 0; k < 3; ++k) v[k] = positions[3 * t + k] - positions[3 * s + k] + shifts[3 * ue + k];
        const double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        const double inv = len > 0 ? 1.0 / len : 0.0;
        for (int k = 0; k < 3; ++k) {
          hg.vec[size_t(3 * e + k)] = v[k];
          hg.unit[size_t(3 * e + k)] = v[k] * inv;
        }
        hg.r[size_t(e)] = len;
        if (dvecp)
          for (int k = 0; k < 3; ++k) {
            dvecp[3 * e + k] = float(v[k]);
            dunitp[3 * e + k] = float(v[k] * inv);
          }
        double Yl[kMaxY];
        sph::eval<double>(L_, v[0] * inv, v[1] * inv, v[2] * inv, Yl);
        for (int k = 0; k < nY; ++k) Yp[e * nY + k] = float(Yl[k]);
        rp[e] = float(len);
      });
    }
    for (auto& op : E.ops)
      if (auto* r = dynamic_cast<MRadialOp*>(op.get())) r->R.locate_edges(hg, Ne);
    const double host_ms = prof ? ms(t_host0, now()) : 0.0;

    // ------------------------------------------------ forward (+ backward) on the GPU
    std::vector<std::pair<std::string, double>> times;
    const auto t_enc0 = now();
    const bool want_grad = encode_network(E, N, Ne, need_forces || need_virial, prof, times);
    if (want_grad && gpu_post) {
      E.dforces.ensure(size_t(3 * N));
      E.dvirial.ensure(size_t(9 * S));
      E.run_1d(E.pso("k_dvec", E.dlib), Ne, L(Ne), I(E.sh_lmax), I(nY), E.dunit, E.values[1].data,
               E.values[0].grad, E.values[1].grad, E.dgvec);
      if (need_forces && forces)
        E.run_1d(E.pso("k_forces", E.dlib), N, L(N), g.row_ptr, g.send_ptr, g.send_edges, g.node_perm32, E.dgvec,
                 E.dforces);
      if (need_virial && virial)
        E.run_groups(E.pso("k_sys_virial", E.dlib), S, 256, 0, g.sys_edge_ptr, g.sys_edges, E.dvec, E.dgvec,
                     E.dvirial);
    }
    const auto t_gpu0 = now();
    E.flush();
    const double gpu_tail_ms = ms(t_gpu0, now());
    static const bool timing = env_flag("TM_TIMING");
    if (timing) {
      int total = 0;
      for (auto& kv : E.dispatch_count) total += kv.second;
      static bool listed = false;
      if (!listed) {
        listed = true;
        fprintf(stderr, "metal dispatches per call (%d):", total);
        for (auto& kv : E.dispatch_count) fprintf(stderr, " %s=%d", kv.first.c_str(), kv.second);
        fprintf(stderr, "\n");
      }
      E.dispatch_count.clear();
    }
    if (timing)
      fprintf(stderr, "metal timing: host-prep %.2f ms | encode %.2f ms | commit+wait %.2f ms (GPU busy %.2f ms) | ",
              ms(t_host0, t_enc0), ms(t_enc0, t_gpu0), gpu_tail_ms, E.last_gpu_ms);

    // ------------------------------------------------ energies (float32 interactions, float64 offsets and sums)
    const float* node_e = E.values[size_t(E.E_id)].data.p();
    std::fill(energy, energy + S, 0.0);
    for (int64_t j = 0; j < N; ++j) {
      const double e = E.energy_offsets[size_t(hg.species[size_t(j)])] + double(node_e[j]);
      energy[hg.system[size_t(j)]] += e;
      if (node_energy) node_energy[E.node_perm[size_t(j)]] = e;
    }
    if (!need_forces && !need_virial) return;
    if (!E.values[size_t(E.E_id)].needs_grad) {  // energy independent of positions
      if (forces) std::fill(forces, forces + 3 * N, 0.0);
      if (virial) std::fill(virial, virial + 9 * S, 0.0);
      return;
    }

    const auto t_post0 = now();
    if (gpu_post) {  // float32 results of the GPU kernels, widened to the float64 API
      if (need_forces && forces) {
        const float* f = E.dforces.p();
        for (int64_t i = 0; i < 3 * N; ++i) forces[i] = double(f[i]);
      }
      if (need_virial && virial) {
        const float* w = E.dvirial.p();
        for (int64_t i = 0; i < 9 * S; ++i) virial[i] = double(w[i]);
      }
    } else {
    // ------------------------------------------------ dE/dvec, forces, virial (float64)
    E.g_vec.resize(size_t(3 * Ne));
    {
      const float* gY = E.values[0].grad.p();
      const float* gr = E.values[1].grad.p();
      const int L_ = E.sh_lmax;
      par_for(Ne, [&](int64_t e) {
        double Yb[kMaxY], G[3 * kMaxY];
        const double r = hg.r[size_t(e)];
        double o[3] = {0, 0, 0};
        if (r > 0) {
          sph::eval_grad<double>(L_, hg.unit[size_t(3 * e)], hg.unit[size_t(3 * e + 1)], hg.unit[size_t(3 * e + 2)],
                                 1.0 / r, Yb, G);
          for (int k = 0; k < nY; ++k) {
            const double w = gY[e * nY + k];
            o[0] += w * G[3 * k];
            o[1] += w * G[3 * k + 1];
            o[2] += w * G[3 * k + 2];
          }
          for (int k = 0; k < 3; ++k) o[k] += double(gr[e]) * hg.unit[size_t(3 * e + k)];
        }
        for (int k = 0; k < 3; ++k) E.g_vec[size_t(3 * e + k)] = o[k];
      });
    }
    const double* gv = E.g_vec.data();
    if (need_forces && forces) {
      par_for(N, [&](int64_t j) {
        double f[3] = {0, 0, 0};
        for (int64_t e = hg.row_ptr[size_t(j)]; e < hg.row_ptr[size_t(j) + 1]; ++e)
          for (int k = 0; k < 3; ++k) f[k] -= gv[3 * e + k];
        for (int64_t q = hg.send_ptr[size_t(j)]; q < hg.send_ptr[size_t(j) + 1]; ++q) {
          const int64_t e = hg.send_edges[size_t(q)];
          for (int k = 0; k < 3; ++k) f[k] += gv[3 * e + k];
        }
        const int64_t u = E.node_perm[size_t(j)];
        for (int k = 0; k < 3; ++k) forces[3 * u + k] = f[k];
      });
    }
    if (need_virial && virial) {
      // deterministic: fixed static chunks, partials summed in chunk order
      const int64_t nchunk = std::max<int64_t>(1, std::min<int64_t>(64, Ne / 4096));
      std::vector<double> part(size_t(nchunk * S * 9), 0.0);
      par_for(nchunk, [&](int64_t c) {
        const int64_t e0 = Ne * c / nchunk, e1 = Ne * (c + 1) / nchunk;
        double* P = part.data() + c * S * 9;
        for (int64_t e = e0; e < e1; ++e) {
          double* W = P + 9 * hg.system[size_t(hg.receiver[size_t(e)])];
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) W[3 * a + b] += hg.vec[size_t(3 * e + a)] * gv[3 * e + b];
        }
      });
      std::fill(virial, virial + 9 * S, 0.0);
      for (int64_t c = 0; c < nchunk; ++c)
        for (int64_t s = 0; s < S; ++s)
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
              const double* W = part.data() + (c * S + s) * 9;
              virial[9 * s + 3 * a + b] += 0.5 * (W[3 * a + b] + W[3 * b + a]);
            }
    }
    if (timing) fprintf(stderr, "host-post %.2f ms\n", ms(t_post0, now()));
    }
    if (prof) {
      double tot = host_ms;
      fprintf(stderr, "metal %-18s %8.3f ms\n", "host geometry", host_ms);
      for (auto& [n, t] : times) {
        fprintf(stderr, "metal %-18s %8.3f ms\n", n.c_str(), t);
        tot += t;
      }
      const double post = ms(t_post0, now());
      fprintf(stderr, "metal %-18s %8.3f ms\nmetal %-18s %8.3f ms\n", "gpu tail", gpu_tail_ms, "host forces", post);
    }
  }
}

void MetalEngine::compute_device(int64_t N, int64_t Ne, int64_t S, MetalBufferRef positions, MetalBufferRef species,
                                 MetalBufferRef system, MetalBufferRef sender, MetalBufferRef receiver,
                                 MetalBufferRef shifts, int64_t nl_version, bool need_forces, bool need_virial,
                                 MetalBufferRef energy, MetalBufferRef forces, MetalBufferRef virial,
                                 MetalBufferRef node_energy) {
  auto& E = *impl;
  MGraph& g = E.g;
  @autoreleasepool {
    static const bool prof = env_flag("TM_PROFILE");
    auto buf = [&](MetalBufferRef r, const char* what, size_t bytes, bool required) -> id<MTLBuffer> {
      if (!r.handle) {
        if (required) fail(std::string(what) + ": missing buffer");
        return nil;
      }
      id<MTLBuffer> b = (__bridge id<MTLBuffer>)reinterpret_cast<void*>(r.handle);
      if ([b device] != E.dev) fail(std::string(what) + " lives on a different Metal device than the engine");
      if (r.offset + bytes > [b length]) fail(std::string(what) + ": buffer is smaller than the array");
      return b;
    };
    auto sl = [](id<MTLBuffer> b, MetalBufferRef r) { return Slice{b, r.offset}; };
    auto hostp = [](id<MTLBuffer> b, MetalBufferRef r) { return static_cast<const char*>([b contents]) + r.offset; };
    if (N > INT32_MAX || Ne > INT32_MAX) fail("graph exceeds the int32 index range");
    id<MTLBuffer> bpos = buf(positions, "positions", size_t(N) * 12, true);
    id<MTLBuffer> bsp = buf(species, "species", size_t(N) * 4, true);
    id<MTLBuffer> bsy = buf(system, "system", size_t(N) * 4, true);
    id<MTLBuffer> bsn = buf(sender, "sender", size_t(Ne) * 4, true);
    id<MTLBuffer> brc = buf(receiver, "receiver", size_t(Ne) * 4, true);
    id<MTLBuffer> bsh = buf(shifts, "shifts", size_t(Ne) * 12, true);
    id<MTLBuffer> ben = buf(energy, "energy", size_t(S) * 4, true);
    id<MTLBuffer> bfo = need_forces ? buf(forces, "forces", size_t(N) * 12, true) : nil;
    id<MTLBuffer> bvi = need_virial ? buf(virial, "virial", size_t(S) * 36, true) : nil;
    id<MTLBuffer> bne = buf(node_energy, "node_energy", size_t(N) * 4, false);

    stage_graph(E, N, Ne, S, reinterpret_cast<const int32_t*>(hostp(bsp, species)),
                reinterpret_cast<const int32_t*>(hostp(bsy, system)),
                reinterpret_cast<const int32_t*>(hostp(bsn, sender)),
                reinterpret_cast<const int32_t*>(hostp(brc, receiver)), nl_version);
    validate_geometry(E, N, Ne, reinterpret_cast<const float*>(hostp(bpos, positions)),
                      reinterpret_cast<const float*>(hostp(bsh, shifts)), true);
    ensure_device_graph(E, N, Ne, S);
    const int nY = int(E.values[0].cols);
    const int L_ = E.sh_lmax;
    const MBuf<float>& Yv = E.values[0].data;
    const MBuf<float>& rv = E.values[1].data;
    E.run_1d(E.pso("k_geom", E.dlib), Ne, L(Ne), I(L_), I(nY), sl(bpos, positions), sl(bsh, shifts), g.node_perm32,
             g.edge_perm32, g.sender, g.receiver, E.dvec, E.dunit, rv, Yv);
    for (auto& op : E.ops)
      if (auto* r = dynamic_cast<MRadialOp*>(op.get())) {
        MRadial& R = r->R;
        R.loc_idx.ensure(size_t(Ne));
        R.loc_t.ensure(size_t(Ne));
        R.loc_ih.ensure(size_t(Ne));
        E.run_1d(E.pso("k_locate", E.dlib), Ne, L(Ne), R.sploc, R.pair_table, g.sender, g.receiver, g.species, rv,
                 R.loc_idx, R.loc_t, R.loc_ih);
      }

    std::vector<std::pair<std::string, double>> times;
    const bool want_grad = encode_network(E, N, Ne, need_forces || need_virial, prof, times);
    const MBuf<float>& node_e = E.values[size_t(E.E_id)].data;
    E.run_groups(E.pso("k_sys_energy", E.dlib), S, 256, 0, g.sys_node_ptr, g.sys_nodes, node_e,
                 sl(ben, energy), g.species, E.energy_offset_hi, E.energy_offset_lo);
    if (bne) E.run_1d(E.pso("k_node_scatter", E.dlib), N, L(N), g.node_perm32, node_e,
                      sl(bne, node_energy), g.species, E.energy_offset_hi, E.energy_offset_lo);
    if (want_grad) {
      const MBuf<float>& gY = E.values[0].grad;
      const MBuf<float>& gr = E.values[1].grad;
      E.run_1d(E.pso("k_dvec", E.dlib), Ne, L(Ne), I(L_), I(nY), E.dunit, rv, gY, gr, E.dgvec);
      if (need_forces)
        E.run_1d(E.pso("k_forces", E.dlib), N, L(N), g.row_ptr, g.send_ptr, g.send_edges, g.node_perm32, E.dgvec,
                 sl(bfo, forces));
      if (need_virial)
        E.run_groups(E.pso("k_sys_virial", E.dlib), S, 256, 0, g.sys_edge_ptr, g.sys_edges, E.dvec, E.dgvec,
                     sl(bvi, virial));
    } else {  // energy independent of positions
      if (need_forces) E.run_1d(E.pso("k_zero"), 3 * N, sl(bfo, forces), L(3 * N));
      if (need_virial) E.run_1d(E.pso("k_zero"), 9 * S, sl(bvi, virial), L(9 * S));
    }
    E.flush();
    if (prof) {
      for (auto& [n, t] : times) fprintf(stderr, "metal %-18s %8.3f ms\n", n.c_str(), t);
    }
  }
}

}  // namespace turbomace
