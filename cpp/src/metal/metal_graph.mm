// Metal backend: the device graph.
//
//   * MetalNlState: a batched cell-list neighbour search on the GPU (kernels in graph_kernels.hpp). The host builds
//     the bin table (turbomace.neighbors, one NlSys row per system); the GPU assigns the atoms to bins, sorts them
//     by bin (counting sort, then each bin sorted by atom index: the stable order), counts every receiver's
//     neighbours, scans the counts and fills the edges. One synchronisation between the count and the fill pass
//     (the edge count sizes the outputs).
//   * Engine-owned graphs: prepare_graph (the caller's edges, sorted on the host as stage_graph does) and
//     prepare_graph_search (the search run in the engine's node order: its count pass is the receiver CSR, its
//     fill pass the senders and image shifts; the sender transpose is a counting sort on the GPU). Later calls of
//     the same version pass no edge arrays: each shift is img[e] @ cell[system], on the GPU (k_geom_img) or in
//     float64 on the host (owned_shift).

#include "graph_kernels.hpp"
#include "metal_engine_impl.h"
#include "turbomace/cuda_neighbors.hpp"  // NlSys (plain C++: the bin-table row the host builds)

namespace turbomace {

namespace {

struct NlSysF {  // mirrors NlSysF in graph_kernels.hpp
  float cell[9], cinv[9], fmin[3], fscale[3];
  int32_t bin_off, n[3], reach[3], periodic[3];
};
static_assert(sizeof(NlSysF) == 136, "NlSysF must match graph_kernels.hpp");

// one compiled kGraph library per device and process (a search object is cheap to create)
id<MTLLibrary> graph_library(id<MTLDevice> dev) {
  static std::map<const void*, id<MTLLibrary>> libs;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto it = libs.find((__bridge const void*)dev);
  if (it != libs.end()) return it->second;
  NSError* err = nil;
  MTLCompileOptions* o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  o.fastMathEnabled = NO;
#pragma clang diagnostic pop
  id<MTLLibrary> l = [dev newLibraryWithSource:[NSString stringWithUTF8String:metal_src::kGraph] options:o error:&err];
  if (!l) fail(std::string("compiling graph shaders failed: ") + (err ? [[err localizedDescription] UTF8String] : "?"));
  libs[(__bridge const void*)dev] = l;
  return l;
}

id<MTLDevice> device_at(int index) {
  NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
  if ([all count] == 0)  // a VM or CI runner without a GPU: the build has Metal, the machine has none
    fail("no Metal device is visible on this machine; use device='cpu'");
  if (index < 0 || size_t(index) >= size_t([all count])) fail("device index out of range");
  id<MTLDevice> d = all[size_t(index)];
  if (g_device && g_device != d) fail("all Metal engines in a process must use the same device");
  g_device = d;
  return d;
}

// a command buffer with one compute encoder: dispatches in order, then commit and wait
struct Batch {
  MetalNlState& S;
  id<MTLCommandBuffer> cb;
  id<MTLComputeCommandEncoder> enc;
  explicit Batch(MetalNlState& s) : S(s) {
    cb = [S.queue commandBuffer];
    enc = [cb computeCommandEncoder];
  }
  template <class... A>
  void run(const char* k, int64_t n, const A&... a) {
    if (n <= 0) return;
    id<MTLComputePipelineState> p = S.pso(k);
    [enc setComputePipelineState:p];
    set_args(enc, a...);
    // a multiple of the SIMD width, so that k_nl_pairs' SIMD-groups (32 consecutive threads) share one receiver
    const NSUInteger tg = std::max<NSUInteger>(32, std::min<NSUInteger>(256, [p maxTotalThreadsPerThreadgroup]) / 32 * 32);
    [enc dispatchThreads:MTLSizeMake(NSUInteger(n), 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    split(k);
  }
  void split(const char* k) {  // TM_PROFILE: one command buffer per kernel, with its GPU time
    static const bool prof = env_flag("TM_PROFILE");
    if (!prof) return;
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    fprintf(stderr, "metal graph %-14s %8.3f ms\n", k, ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3);
    cb = [S.queue commandBuffer];
    enc = [cb computeCommandEncoder];
  }
  template <class... A>
  void one_group(const char* k, const A&... a) {  // the scans: one threadgroup of up to 1024 threads
    id<MTLComputePipelineState> p = S.pso(k);
    [enc setComputePipelineState:p];
    set_args(enc, a...);
    const NSUInteger tg = std::min<NSUInteger>(1024, [p maxTotalThreadsPerThreadgroup]);
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    split(k);
  }
  void finish() {
    [enc endEncoding];
    static const bool timing = env_flag("TM_TIMING");
    const auto t0 = std::chrono::steady_clock::now();
    [cb commit];
    [cb waitUntilCompleted];
    if (timing)
      fprintf(stderr, "metal graph: commit+wait %.3f ms (GPU busy %.3f ms)\n",
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
              ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3);
    if ([cb status] != MTLCommandBufferStatusCompleted) {
      NSString* d = [[cb error] localizedDescription];
      fail(std::string("neighbour list: command buffer failed: ") + (d ? [d UTF8String] : "unknown error"));
    }
  }
};

}  // namespace

// ============================================================================ the search
MetalNlState::MetalNlState(id<MTLDevice> d) : dev(d) {
  queue = [dev newCommandQueue];
  if (!queue) fail("could not create a command queue");
  lib = graph_library(dev);
}

id<MTLComputePipelineState> MetalNlState::pso(const char* name) {
  auto it = psos.find(name);
  if (it != psos.end()) return it->second;
  id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!f) fail(std::string("missing graph kernel ") + name);
  NSError* err = nil;
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
  if (!p) fail(std::string("pipeline ") + name + ": " + (err ? [[err localizedDescription] UTF8String] : "?"));
  if (std::string(name) == "k_nl_pairs" && [p threadExecutionWidth] != 32)  // one SIMD-group of 32 per receiver
    fail("the GPU neighbour search needs a SIMD width of 32 (this device has " +
         std::to_string([p threadExecutionWidth]) + "); use the host neighbour list (TM_METAL_GRAPH=0)");
  psos[name] = p;
  return p;
}

int64_t MetalNlState::count(const MetalNlInput& in, const int32_t* ro, const int32_t* sm) {
  n_edges = -1;
  N = in.n_atoms;
  S = in.n_systems;
  total_bins = in.total_bins;
  if (N < 0 || N > INT32_MAX) fail("neighbour list: atom count exceeds the int32 range");
  if (!(std::isfinite(in.cutoff) && in.cutoff > 0 && std::isfinite(in.cutoff * in.cutoff)) ||
      !(float(in.cutoff) > 0 && std::isfinite(float(in.cutoff))))
    throw std::runtime_error("neighbour list: cutoff and its square must be finite and positive");
  if (N == 0) {
    n_edges = 0;
    return 0;
  }
  if (S <= 0 || !in.system || !in.table) throw std::invalid_argument("neighbour list: missing systems or bin table");
  if (total_bins <= 0 || total_bins >= INT32_MAX) fail("neighbour list: bin count exceeds the int32 range");
  rc = float(in.cutoff);
  self_inter = in.self_interaction;
  mapped = ro != nullptr;
  // positions: the caller's float32 buffer, or float64 host positions rounded into pos32
  if (in.positions.handle) {
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)reinterpret_cast<void*>(in.positions.handle);
    if ([b device] != dev) fail("positions live on a different Metal device than the search");
    if (in.positions.offset + size_t(N) * 12 > [b length]) fail("positions: buffer is smaller than the array");
    pos = Slice{b, in.positions.offset};
  } else {
    if (!in.positions_host) throw std::invalid_argument("neighbour list: missing positions");
    pos32.ensure(size_t(3 * N));
    float* d = pos32.p();
    const double* h = in.positions_host;
    par_for(3 * N, [&](int64_t k) { d[k] = float(h[k]); });
    pos = at(pos32);
  }
  for (int64_t i = 0; i < N; ++i)
    if (in.system[i] < 0 || in.system[i] >= S)
      throw std::invalid_argument("neighbour list: system_idx must be in [0, number of cells)");
  sys.ensure(size_t(N));
  std::memcpy(sys.p(), in.system, size_t(N) * sizeof(int32_t));
  // float32 bin table
  tab.ensure(size_t(S) * sizeof(NlSysF) / 4);
  {
    const NlSys* src = static_cast<const NlSys*>(in.table);
    NlSysF* dst = reinterpret_cast<NlSysF*>(tab.p());
    for (int64_t s = 0; s < S; ++s) {
      NlSysF& t = dst[s];
      const NlSys& u = src[s];
      for (int k = 0; k < 9; ++k) {
        t.cell[k] = float(u.cell[k]);
        t.cinv[k] = float(u.cinv[k]);
      }
      for (int k = 0; k < 3; ++k) {
        t.fmin[k] = float(u.fmin[k]);
        t.fscale[k] = float(u.fscale[k]);
        t.n[k] = u.n[k];
        t.reach[k] = u.reach[k];
        t.periodic[k] = u.periodic[k];
        if (u.n[k] < 1) fail("neighbour list: bin table has an empty axis");
      }
      if (u.bin_off < 0 || u.bin_off + int64_t(u.n[0]) * u.n[1] * u.n[2] > total_bins)
        fail("neighbour list: bin table exceeds its bin count");
      t.bin_off = int32_t(u.bin_off);
    }
  }
  if (mapped) {
    recv_order.ensure(size_t(N));
    send_map.ensure(size_t(N));
    std::memcpy(recv_order.p(), ro, size_t(N) * sizeof(int32_t));
    std::memcpy(send_map.p(), sm, size_t(N) * sizeof(int32_t));
  }
  bin_id.ensure(size_t(N));
  wrap.ensure(size_t(3 * N));
  slot.ensure(size_t(N));
  order.ensure(size_t(N));
  counts.ensure(size_t(N));
  starts.ensure(size_t(N + 1));
  bad_j.ensure(size_t(N));
  bin_count.ensure(size_t(total_bins));
  bin_start.ensure(size_t(total_bins + 1));
  status.ensure(2);
  total.ensure(2);
  status.p()[0] = 0;
  status.p()[1] = INT32_MAX;
  const MBuf<int32_t>& ro_b = mapped ? recv_order : bin_id;  // bound but unread when not mapped
  const MBuf<int32_t>& sm_b = mapped ? send_map : bin_id;
  {
    Batch b(*this);
    b.run("k_g_fill", total_bins, L(total_bins), bin_count, I(0));
    b.run("k_g_fill", N, L(N), bad_j, I(INT32_MAX));
    b.run("k_nl_assign", N, L(N), pos, sys, tab, bin_id, wrap, bin_count, slot, status);
    b.one_group("k_g_scan", L(total_bins), bin_count, bin_start, at(total, 0));
    b.run("k_g_place", N, L(N), bin_id, slot, bin_start, order);
    b.run("k_g_seg_sort", total_bins, L(total_bins), bin_start, order);
    b.run("k_nl_pairs", 32 * N, L(N), I(0), pos, sys, tab, bin_id, wrap, order, bin_start, F(rc), I(self_inter),
          I(mapped), ro_b, sm_b, counts, starts, bin_id, bin_id, bin_id, status, bad_j);
    b.one_group("k_g_scan", L(N), counts, starts, at(total, 1));
    b.finish();
  }
  check_status();
  if (total.p()[1] > INT32_MAX) fail("neighbour list: more than 2^31 - 1 edges (int32 edge ids)");
  n_edges = total.p()[1];
  return n_edges;
}

void MetalNlState::check_status() {
  const int32_t flags = status.p()[0];
  if (flags & 1) throw std::runtime_error("neighbour list: nonfinite position");
  if (flags & 2) throw std::runtime_error("neighbour list: periodic wrap count exceeds int32 range");
  if (flags & 16) throw std::runtime_error("neighbour list: nonfinite wrapped or image position");
  if (flags & 4) {
    const int32_t i = status.p()[1];
    const int32_t j = (i >= 0 && i < N) ? bad_j.p()[i] : -1;
    throw std::runtime_error("neighbour list: coincident atoms " + std::to_string(i) + " and " + std::to_string(j));
  }
  if (flags & 8) throw std::runtime_error("neighbour list: image shift exceeds int32 range");
}

void MetalNlState::fill(Slice snd, Slice rcv, Slice shift) {
  if (n_edges < 0) fail("neighbour list: fill needs a count pass first");
  if (n_edges == 0) return;
  const MBuf<int32_t>& ro_b = mapped ? recv_order : bin_id;
  const MBuf<int32_t>& sm_b = mapped ? send_map : bin_id;
  etmp.ensure(size_t(4 * n_edges));  // search-order senders and shifts, ranked into place by k_nl_rank
  Batch b(*this);
  b.run("k_nl_pairs", 32 * N, L(N), I(1), pos, sys, tab, bin_id, wrap, order, bin_start, F(rc), I(self_inter), I(mapped),
        ro_b, sm_b, counts, starts, at(etmp, 0), rcv, at(etmp, n_edges), status, bad_j);
  b.run("k_nl_rank", n_edges, L(n_edges), starts, rcv, at(etmp, 0), at(etmp, n_edges), snd, shift);
  b.finish();
  check_status();
}

// ============================================================================ the search on its own
MetalNeighborSearch::MetalNeighborSearch(int device) {
  @autoreleasepool {
    st = std::make_unique<MetalNlState>(device_at(device));
  }
}
MetalNeighborSearch::~MetalNeighborSearch() = default;

int64_t MetalNeighborSearch::count(const MetalNlInput& in) {
  @autoreleasepool {
    return st->count(in, nullptr, nullptr);
  }
}

void MetalNeighborSearch::fill(MetalBufferRef sender, MetalBufferRef receiver, MetalBufferRef shifts) {
  @autoreleasepool {
    const int64_t E = st->n_edges;
    auto sl = [&](MetalBufferRef r, size_t bytes, const char* what) {
      id<MTLBuffer> b = (__bridge id<MTLBuffer>)reinterpret_cast<void*>(r.handle);
      if (!b) fail(std::string(what) + ": missing buffer");
      if ([b device] != st->dev) fail(std::string(what) + " lives on a different Metal device than the search");
      if (r.offset + bytes > [b length]) fail(std::string(what) + ": buffer is smaller than the array");
      return Slice{b, r.offset};
    };
    if (E <= 0) return;
    st->fill(sl(sender, size_t(E) * 4, "sender"), sl(receiver, size_t(E) * 4, "receiver"),
             sl(shifts, size_t(E) * 12, "shifts"));
  }
}

void MetalNeighborSearch::fill_host(int32_t* sender, int32_t* receiver, int32_t* shifts) {
  @autoreleasepool {
    const int64_t E = st->n_edges;
    if (E < 0) fail("neighbour list: fill needs a count pass first");
    if (E == 0) return;
    st->scratch.ensure(size_t(5 * E));
    st->fill(at(st->scratch, 0), at(st->scratch, E), at(st->scratch, 2 * E));
    const int32_t* d = st->scratch.p();
    std::memcpy(sender, d, size_t(E) * 4);
    std::memcpy(receiver, d + E, size_t(E) * 4);
    std::memcpy(shifts, d + 2 * E, size_t(E) * 12);
  }
}

// ============================================================================ engine-owned graphs
namespace metal_impl {

void ensure_host_edges(MetalEngineImpl& E) {
  MGraph& g = E.g;
  if (g.host_edges) return;
  Graph& hg = E.hg;
  const int64_t N = g.N, Ne = g.E;
  auto copy32 = [](const MBuf<int32_t>& b, int64_t n, auto& v) {
    v.resize(size_t(n));
    const int32_t* p = b.p();
    for (int64_t k = 0; k < n; ++k) v[size_t(k)] = p[k];
  };
  copy32(g.sender, Ne, hg.sender);
  copy32(g.receiver, Ne, hg.receiver);
  copy32(g.row_ptr, N + 1, hg.row_ptr);
  copy32(g.send_ptr, N + 1, hg.send_ptr);
  copy32(g.send_edges, Ne, hg.send_edges);
  hg.E = Ne;
  hg.vec.resize(size_t(3 * Ne));
  hg.r.resize(size_t(Ne));
  hg.unit.resize(size_t(3 * Ne));
  E.edge_perm.resize(size_t(Ne));
  for (int64_t e = 0; e < Ne; ++e) E.edge_perm[size_t(e)] = e;  // the search's edges are the internal ones
  g.host_edges = true;
}

void owned_shift(const MetalEngineImpl& E, int64_t e, double out[3]) {
  const int32_t* n = E.g.img.p() + 3 * e;
  const double* c = E.cells64.data() + 9 * size_t(E.hg.system[size_t(E.hg.receiver[size_t(e)])]);
  for (int k = 0; k < 3; ++k) out[k] = double(n[0]) * c[k] + double(n[1]) * c[3 + k] + double(n[2]) * c[6 + k];
}

// per-system node and edge lists of a GPU-built graph (k_sys_energy, k_sys_virial): the nodes of system s in
// ascending internal id, the edges of its receivers in ascending internal id (as ensure_device_graph's host loop)
void sys_edge_lists_device(MetalEngineImpl& E) {
  MGraph& g = E.g;
  const Graph& hg = E.hg;
  const int64_t N = g.N, S = g.S;
  const int32_t* row = g.row_ptr.p();
  std::vector<int32_t> snp(size_t(S + 1), 0), sep(size_t(S + 1), 0), sn_list(static_cast<size_t>(N)), base(static_cast<size_t>(N));
  for (int64_t j = 0; j < N; ++j) {
    snp[size_t(hg.system[size_t(j)]) + 1]++;
    sep[size_t(hg.system[size_t(j)]) + 1] += row[j + 1] - row[j];
  }
  for (int64_t k = 0; k < S; ++k) {
    snp[size_t(k) + 1] += snp[size_t(k)];
    sep[size_t(k) + 1] += sep[size_t(k)];
  }
  std::vector<int32_t> cn(snp.begin(), snp.end() - 1), ce(sep.begin(), sep.end() - 1);
  for (int64_t j = 0; j < N; ++j) {
    const int32_t s = hg.system[size_t(j)];
    sn_list[size_t(cn[size_t(s)]++)] = int32_t(j);
    base[size_t(j)] = ce[size_t(s)];
    ce[size_t(s)] += row[j + 1] - row[j];
  }
  g.sys_node_ptr.upload(snp);
  g.sys_edge_ptr.upload(sep);
  g.sys_nodes.upload(sn_list);
  g.sys_edges.ensure(size_t(std::max<int64_t>(g.E, 1)));
  if (!E.nl) E.nl = std::make_unique<MetalNlState>(E.dev);
  MBuf<int32_t>& b = E.nl->scratch;
  b.upload(base);
  Batch bt(*E.nl);
  bt.run("k_g_sys_edges", N, L(N), g.row_ptr, b, g.sys_edges);
  bt.finish();
}

// after an owned call on the GPU: raise the host validation's message for the first invalid atom or edge
void check_owned_geometry(MetalEngineImpl& E, int64_t N, const float* positions) {
  const int32_t bad_edge = E.geo_bad.p()[0], bad_atom = E.geo_bad.p()[1];
  if (bad_edge == INT32_MAX && bad_atom == INT32_MAX) return;
  E.outputs_ready = false;
  if (bad_atom != INT32_MAX) fail("geometry: nonfinite position for atom " + std::to_string(bad_atom));
  ensure_host_edges(E);
  const float* c32 = E.cells32.p();
  auto shift = [&](int64_t e, int64_t, int k) {
    const int32_t* n = E.g.img.p() + 3 * e;
    const float* c = c32 + 9 * size_t(E.hg.system[size_t(E.hg.receiver[size_t(e)])]);
    return float(n[0]) * c[k] + float(n[1]) * c[3 + k] + float(n[2]) * c[6 + k];
  };
  validate_geometry_with(E, N, positions, shift, true, bad_edge, int64_t(bad_edge) + 1, false);
  const int64_t ue = E.edge_perm.empty() ? bad_edge : E.edge_perm[size_t(bad_edge)];
  fail("geometry: edge " + std::to_string(ue) + " distance is too small to evaluate safely");
}

}  // namespace metal_impl

void MetalEngine::prepare_graph(int64_t N, int64_t Ne, int64_t S, const int32_t* species, const int32_t* system,
                                const int32_t* sender, const int32_t* receiver, const int32_t* image_shifts,
                                int64_t version) {
  auto& E = *impl;
  @autoreleasepool {
    if (version < 0) throw std::invalid_argument("prepare_graph needs a non-negative graph version");
    if (N < 0 || Ne < 0 || S < 0 || N > INT32_MAX || Ne > INT32_MAX || S > INT32_MAX)
      throw std::invalid_argument("prepare_graph: counts must be nonnegative and fit int32 indices");
    if (Ne > 0 && !(sender && receiver && image_shifts)) throw std::invalid_argument("prepare_graph: missing edges");
    E.g.owned = false;
    adopt_host_graph(E, N, Ne, S, species, system, sender, receiver, version);
    MGraph& g = E.g;
    g.img.ensure(size_t(std::max<int64_t>(3 * Ne, 3)));
    int32_t* img = g.img.p();
    const int64_t* ep = E.edge_perm.data();
    par_for(Ne, [&](int64_t k) {
      for (int a = 0; a < 3; ++a) img[3 * k + a] = image_shifts[3 * ep[k] + a];
    });
    g.node_sys.upload(E.hg.system);
    g.owned = true;
  }
}

int64_t MetalEngine::prepare_graph_search(const MetalNlInput& in, const int32_t* species, int64_t version) {
  auto& E = *impl;
  MGraph& g = E.g;
  Graph& hg = E.hg;
  @autoreleasepool {
    if (version < 0) throw std::invalid_argument("prepare_graph_search needs a non-negative graph version");
    const int64_t N = in.n_atoms, S = in.n_systems;
    if (N < 0 || S < 0 || N > INT32_MAX || S > INT32_MAX)
      throw std::invalid_argument("prepare_graph_search: counts must be nonnegative and fit int32 indices");
    // a failed build leaves no graph any call could take
    g.owned = false;
    E.version = -1;
    g.N = g.E = -1;
    // nodes: the host's stable sort by species (no edges yet)
    build_graph_host(hg, E.node_perm, E.node_inv, E.edge_perm, E.n_elements, N, 0, S, species, in.system, nullptr,
                     nullptr);
    std::vector<int32_t> ro(static_cast<size_t>(N)), sm(static_cast<size_t>(N));
    for (int64_t j = 0; j < N; ++j) {
      ro[size_t(j)] = int32_t(E.node_perm[size_t(j)]);
      sm[size_t(j)] = int32_t(E.node_inv[size_t(j)]);
    }
    if (!E.nl) E.nl = std::make_unique<MetalNlState>(E.dev);
    MetalNlState& nl = *E.nl;
    // receivers in the engine's node order: the count pass is the receiver CSR, the fill pass the internal edges
    const int64_t Ne = nl.count(in, ro.data(), sm.data());
    g.sender.ensure(size_t(std::max<int64_t>(Ne, 1)));
    g.receiver.ensure(size_t(std::max<int64_t>(Ne, 1)));
    g.img.ensure(size_t(std::max<int64_t>(3 * Ne, 3)));
    g.send_edges.ensure(size_t(std::max<int64_t>(Ne, 1)));
    g.row_ptr.ensure(size_t(N + 1));
    g.send_ptr.ensure(size_t(N + 1));
    if (N > 0) {
      nl.fill(at(g.sender), at(g.receiver), at(g.img));
      std::memcpy(g.row_ptr.p(), nl.starts.p(), size_t(N + 1) * sizeof(int32_t));
      // sender transpose: counting sort of the internal edges by sender, each sender's edges ascending
      nl.slot.ensure(size_t(std::max<int64_t>(Ne, 1)));
      nl.counts.ensure(size_t(N));
      Batch b(nl);
      b.run("k_g_fill", N, L(N), nl.counts, I(0));
      b.run("k_g_count", Ne, L(Ne), g.sender, nl.counts, nl.slot);
      b.one_group("k_g_scan", L(N), nl.counts, g.send_ptr, at(nl.total, 0));
      b.run("k_g_place", Ne, L(Ne), g.sender, nl.slot, g.send_ptr, g.send_edges);
      b.run("k_g_seg_sort", N, L(N), g.send_ptr, g.send_edges);
      b.finish();
    }
    hg.E = Ne;
    g.N = N;
    g.E = Ne;
    g.S = S;
    g.host_edges = Ne == 0;
    g.device_built = true;
    g.node_sys.upload(hg.system);
    adopt_nodes(E, version);
    g.owned = true;
    return Ne;
  }
}

void MetalEngine::set_cells(int64_t S, const double* cells) {
  auto& E = *impl;
  if (S < 0 || (S > 0 && !cells)) throw std::invalid_argument("set_cells: [n_systems, 3, 3] cells");
  E.cells64.assign(cells, cells + 9 * S);
  E.cells32.ensure(size_t(std::max<int64_t>(9 * S, 9)));
  for (int64_t k = 0; k < 9 * S; ++k) E.cells32.p()[k] = float(cells[k]);
  E.cells_S = S;
}

void MetalEngine::set_cells_f32(int64_t S, const float* cells) {
  auto& E = *impl;
  if (S < 0 || (S > 0 && !cells)) throw std::invalid_argument("set_cells: [n_systems, 3, 3] cells");
  E.cells64.resize(size_t(9 * S));
  E.cells32.ensure(size_t(std::max<int64_t>(9 * S, 9)));
  for (int64_t k = 0; k < 9 * S; ++k) {
    E.cells32.p()[k] = cells[k];
    E.cells64[size_t(k)] = double(cells[k]);
  }
  E.cells_S = S;
}

bool MetalEngine::owns_graph(int64_t version) const { return impl->g.owned && version >= 0 && version == impl->version; }

void MetalEngine::release_graph() { impl->g.owned = false; }

const void* MetalEngine::contents(MetalBufferRef r, size_t bytes, std::vector<char>& keep) {
  if (!r.handle) return nullptr;
  @autoreleasepool {
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)reinterpret_cast<void*>(r.handle);
    if (r.offset + bytes > [b length]) fail("buffer is smaller than the array");
    id<MTLBuffer> stage = nil;
    HostRegion h{b, r.offset, bytes};
    host_read({&h}, stage);
    if (!stage) return h.p;  // shared: in place
    keep.assign(h.p, h.p + bytes);
    return keep.data();
  }
}

}  // namespace turbomace
