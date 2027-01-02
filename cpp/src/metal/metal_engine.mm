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
//
// This file holds the engine lifecycle, the public API, graph staging and the host-array compute(); the
// shared definitions are in metal_engine_impl.h, the pipelines in metal_pipelines.mm, the ops in
// metal_encode.mm and the resident-MPS-tensor path in metal_device.mm.

#include "metal_engine_impl.h"

#include "../halo_schedule.hpp"

namespace turbomace {

namespace metal_impl {

// One device per process (all buffers are created on it).
id<MTLDevice> g_device = nil;

}  // namespace metal_impl

namespace {

id<MTLDevice> select_device(int index) {
  NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
  if ([all count] == 0)  // a VM or CI runner without a GPU: the build has Metal, the machine has none
    fail("no Metal device is visible on this machine; use device='cpu'");
  if (index < 0 || size_t(index) >= size_t([all count])) fail("device index out of range");
  id<MTLDevice> d = all[size_t(index)];
  if (g_device && g_device != d) fail("all Metal engines in a process must use the same device");
  g_device = d;
  return d;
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

// Subnormal parameters (subnormal.hpp): as the CPU engine, every real-valued parameter subnormal in fp32 is set
// to zero before the op is built (TM_FLUSH_SUBNORMAL=0 keeps them, with a notice); the polar ops, which run on the
// host float64 engine, in fp64 as there.
void MetalEngine::add_op(const std::string& kind, std::vector<int> in, int out, const Params& p) {
  Params q;
  int64_t kept = 0;
  bool flushed;
  if (polar_metal_kind(kind)) {
    flushed = flush_subnormal_params<double>(p, q, kept);
    if (!flushed) note_subnormal_params<double>(impl->notices, impl->subnormal_params, kept);
  } else {
    flushed = flush_subnormal_params<float>(p, q, kept);
    if (!flushed) note_subnormal_params<float>(impl->notices, impl->subnormal_params, kept);
  }
  auto op = make_metal_op(kind, flushed ? q : p);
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
int64_t MetalEngine::default_quintic_budget() {
  return quintic_limit([[NSProcessInfo processInfo] physicalMemory]);
}
void MetalEngine::set_options(const Options& o, bool automatic_budget) {
  o.validate();
  if (o.spline_rmin >= impl->r_max) throw std::invalid_argument("spline_rmin must be below the model cutoff");
  impl->opt = o;
  if (automatic_budget) impl->opt.spline_mem_budget = cubic_limit;
  impl->quintic_budget = automatic_budget ? default_quintic_budget() : o.spline_mem_budget;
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
void MetalEngine::set_input(int id, const std::vector<double>& v, bool per_system) {
  impl->inputs[id] = v;
  impl->input_per_system[id] = per_system;
}

// domain decomposition (the exchange is in metal_encode.mm)
void MetalEngine::set_halo(const std::vector<int64_t>& send_off, const int32_t* send_rows,
                           const std::vector<int64_t>& recv_off, const int32_t* recv_rows, int64_t max_cols,
                           HaloFn callback) {
  if (send_off.empty() || recv_off.size() != send_off.size())
    throw std::invalid_argument("set_halo: send_off and recv_off need one prefix offset per peer plus one");
  if (send_off[0] != 0 || recv_off[0] != 0) throw std::invalid_argument("set_halo: offsets must start at 0");
  for (size_t p = 0; p + 1 < send_off.size(); ++p)
    if (send_off[p + 1] < send_off[p] || recv_off[p + 1] < recv_off[p])
      throw std::invalid_argument("set_halo: offsets must not decrease");
  if (max_cols < 0) throw std::invalid_argument("set_halo: max_cols must be nonnegative");
  if (!callback) throw std::invalid_argument("set_halo: no callback");
  MHalo h;
  h.send_off = send_off;
  h.recv_off = recv_off;
  h.send_user.assign(send_rows, send_rows + send_off.back());
  h.recv_user.assign(recv_rows, recv_rows + recv_off.back());
  h.max_cols = max_cols;
  h.cb = std::move(callback);
  h.on = true;
  impl->halo = std::move(h);  // mapped_epoch -1: mapped to the internal rows at the next call
  // a graph sorted by the previous receive rows (skip_ghosts) is rebuilt at the next call; a graph without the sort
  // is rebuilt there too when the sort now applies (stage_graph)
  if (impl->split_built) impl->version = -1;
}
// a sorted graph is rebuilt at the next call (stage_graph: skip_ghosts no longer matches split_built)
void MetalEngine::clear_halo() {
  impl->halo = MHalo{};
  impl->lr_reduce = {};
  impl->lr_first = false;
  polar_domain(*impl, false);
}
void MetalEngine::set_atom_virial_output(double* p) { impl->atom_vir = p; }
void MetalEngine::set_atom_virial_output_device(MetalBufferRef r) { impl->atom_vir_dev = r; }

void MetalEngine::release_workspace() {
  auto& E = *impl;
  E.flush();  // nothing submitted may still be running on the buffers below
  E.outputs_ready = false;
  for (auto& v : E.values) {
    v.data.release();
    v.grad.release();  // a view of grad_arena
  }
  E.grad_arena.release();
  E.grad_arena_used = 0;
  E.he.release();
  E.gemm_scratch.release();
  for (MBuf<float>* m : {&E.dvec, &E.dunit, &E.dgvec, &E.dforces, &E.dvirial}) m->release();
  std::vector<double>().swap(E.g_vec);
  std::vector<float>().swap(E.halo.sendbuf);
  std::vector<float>().swap(E.halo.recvbuf);
  // the cached MPS matrices hold the buffers just released (keyed by address); the GEMM kernels hold none
  E.mps_matrices.clear();
  E.mps_epoch = -1;
  for (auto& op : E.ops) op->release_workspace();
}

std::map<std::string, int64_t> MetalEngine::memory_report() const {
  const auto& E = *impl;
  std::map<std::string, int64_t> m;
  auto vb = [](const auto& v) { return int64_t(v.capacity() * sizeof(v[0])); };
  // node_values / edge_values: the values' data (allocated per value); gradients: the one arena they share
  m["node_values"] = 0;
  m["edge_values"] = 0;
  for (size_t i = 0; i < E.values.size(); ++i) {
    const MValue& v = E.values[i];
    const int64_t b = v.data.bytes();
    m[v.kind == Kind::Edge ? "edge_values" : "node_values"] += b;
    if (b) {
      std::string producer = i == 0 ? "sph" : i == 1 ? "r" : "";
      for (const auto& op : E.ops)
        if (op->out == int(i)) producer = op->tag;
      m["value " + std::to_string(i) + " " + producer] = b;
    }
  }
  m["gradients"] = E.grad_arena.bytes();
  m["values_allocated"] = m["node_values"] + m["edge_values"] + m["gradients"];
  m["n_nodes"] = E.g.N;
  m["n_edges"] = E.g.E;
  const MGraph& g = E.g;
  int64_t gb = 0;
  for (const MBuf<int32_t>* b : {&g.species, &g.sender, &g.receiver, &g.row_ptr, &g.send_ptr, &g.send_edges,
                                  &g.node_perm32, &g.edge_perm32, &g.sys_node_ptr, &g.sys_nodes, &g.sys_edge_ptr,
                                  &g.sys_edges, &g.img, &g.node_sys})
    gb += b->bytes();
  const Graph& hg = E.hg;
  gb += vb(hg.species) + vb(hg.system) + vb(hg.elem_ptr) + vb(hg.sender) + vb(hg.receiver) + vb(hg.row_ptr) +
        vb(hg.send_ptr) + vb(hg.send_edges) + vb(E.node_perm) + vb(E.node_inv) + vb(E.edge_perm);
  m["graph"] = gb;
  m["edge_geometry"] = vb(hg.vec) + vb(hg.r) + vb(hg.unit) + vb(E.g_vec) + vb(E.owned_shifts) + E.dvec.bytes() +
                       E.dunit.bytes() + E.dgvec.bytes();
  m["outputs"] = E.dforces.bytes() + E.dvirial.bytes();
  int64_t ws = E.he.bytes() + E.gemm_scratch.bytes(), tables = 0;
  // Reconstruct the coefficient high-water mark of the last preparation. Operators replace their
  // buffers sequentially, so only one provider at a time holds both generations.
  int64_t live = 0;
  for (const auto& op : E.ops)
    if (const auto* r = dynamic_cast<const MRadialOp*>(op.get())) live += r->previous_table_bytes;
  int64_t peak = live;
  for (const auto& op : E.ops) {
    ws += op->workspace_bytes();
    if (const auto* r = dynamic_cast<const MRadialOp*>(op.get())) {
      const int64_t bytes = r->table_bytes();
      tables += bytes;
      peak = std::max(peak, live + bytes);
      live += bytes - r->previous_table_bytes;
      if (E.prepared) {
        const char* mode = r->R.exact ? "exact" : r->R.quintic ? "quintic" : "cubic";
        m["radial " + std::to_string(r->out) + " " + mode] = bytes;
      }
    }
  }
  m["op_workspaces"] = ws;
  m["spline_tables"] = tables;
  m["spline_tables_peak"] = peak;
  int64_t inp = 0;
  for (const auto& kv : E.inputs) inp += vb(kv.second);
  m["inputs"] = inp;
  m["halo"] = vb(E.halo.sendbuf) + vb(E.halo.recvbuf) + vb(E.halo.send_idx) + vb(E.halo.recv_idx) +
              vb(E.halo.ghost_rows) + vb(E.halo.send_user) + vb(E.halo.recv_user);
  m["mps_matrices_cached"] = int64_t(E.mps_matrices.size());
  return m;
}

std::map<std::string, double> MetalEngine::mps_boundary_selftest() {
  auto& E = *impl;
  E.flush();
  std::map<std::string, double> out;
  // a GEMM the size of the one that failed: [M x K] x [K x N] into a result buffer with a 2 GiB-aligned GPU
  // address inside it, the 8 MiB below that address inside too
  const int64_t M = 60000, N = 256, K = 256;
  const size_t bytes = size_t(M * N) * sizeof(float);
  MBuf<float> A, B, ref;
  A.ensure(size_t(M * K));
  B.ensure(size_t(K * N));
  ref.ensure(size_t(M * N));
  for (int64_t i = 0; i < M * K; ++i) A.p()[i] = float((i * 7919) % 1000) / 1000.0f;
  for (int64_t i = 0; i < K * N; ++i) B.p()[i] = float((i * 104729) % 1000) / 1000.0f - 0.5f;
  const uint64_t G = MetalEngineImpl::kMpsBoundary;
  // buffers with a 2 GiB-aligned GPU address inside them, 16 MiB below it and 1 MiB above it inside too: the result
  // of the GEMMs below, and an input of another one
  std::vector<id<MTLBuffer>> tried;
  auto covering = [&]() -> id<MTLBuffer> {
    for (int t = 0; t < 4 * int(G / bytes) + 16; ++t) {
      id<MTLBuffer> b = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (!b) break;
      const uint64_t a = [b gpuAddress], nb = (a / G + 1) * G;
      if (nb >= a + (16u << 20) && nb + (1u << 20) <= a + bytes) return b;
      tried.push_back(b);
    }
    return nil;
  };
  id<MTLBuffer> C = covering();
  id<MTLBuffer> Ain = C ? covering() : nil;
  tried.clear();
  out["found"] = C && Ain ? 1.0 : 0.0;
  if (!C || !Ain) return out;
  out["boundary_row"] = double((([C gpuAddress] / G + 1) * G - [C gpuAddress]) / (N * sizeof(float)));
  E.run_1d(E.pso("k_gemm_small"), M * N, L(M), I(N), I(K), F(1.0), F(0.0), at(A), L(K), at(B), L(N), I(0), at(ref),
           L(N));
  const int saved = E.gemm_guard;
  for (int mode : {0, -1, 1}) {  // never, near a boundary (the default), always
    memset([C contents], 0, bytes);
    E.gemm_guard = mode;
    E.gemm_mps(false, false, M, N, K, 1.0f, at(A), K, at(B), N, 0.0f, Slice{C, 0}, N);
    E.flush();
    const float* c = static_cast<const float*>([C contents]);
    int64_t bad = 0;
    double diff = 0, scale = 0;
    for (int64_t i = 0; i < M * N; ++i) {
      if (!std::isfinite(c[i])) ++bad;
      else diff = std::max(diff, double(std::fabs(c[i] - ref.p()[i])));
      scale = std::max(scale, double(std::fabs(ref.p()[i])));
    }
    const std::string tag = mode == 0 ? "off" : mode == -1 ? "auto" : "always";
    out["nonfinite_" + tag] = double(bad);
    out["max_rel_diff_" + tag] = diff / std::max(scale, 1e-30);
  }
  {  // an input that covers a boundary, the result away from it (the guard does not move inputs)
    memcpy([Ain contents], A.p(), bytes);
    MBuf<float> C2;
    C2.ensure(size_t(M * N));
    E.gemm_guard = 0;
    E.gemm_mps(false, false, M, N, K, 1.0f, Slice{Ain, 0}, K, at(B), N, 0.0f, at(C2), N);
    E.flush();
    int64_t bad = 0;
    double diff = 0, scale = 0;
    for (int64_t i = 0; i < M * N; ++i) {
      if (!std::isfinite(C2.p()[i])) ++bad;
      else diff = std::max(diff, double(std::fabs(C2.p()[i] - ref.p()[i])));
      scale = std::max(scale, double(std::fabs(ref.p()[i])));
    }
    out["nonfinite_input"] = double(bad);
    out["max_rel_diff_input"] = diff / std::max(scale, 1e-30);
  }
  E.gemm_guard = saved;
  E.mps_matrices.clear();  // they hold the test's buffers
  E.mps_epoch = -1;
  E.gemm_scratch.release();
  return out;
}
int64_t MetalEngine::halo_width() const {
  const auto& E = *impl;
  return detail::halo_width(
      E.ops.size(), [&](size_t i) { return halo_values(E, i); }, [&](int v) { return E.values[size_t(v)].width(); });
}

// long-range (polar) models (metal_polar.mm)
void MetalEngine::set_system_inputs(int64_t S, const double* cells, const double* pbc, const double* charge,
                                    const double* spin, const double* field) {
  polar_set_system_inputs(*impl, S, cells, pbc, charge, spin, field);
}
void MetalEngine::set_sh_frame(bool yzx) { impl->sh_yzx = yzx; }
void MetalEngine::add_output(int id) {
  if (impl->val(id).kind == Kind::Edge) throw std::invalid_argument("add_output: not a node value");
  auto& o = impl->out_values;
  if (std::find(o.begin(), o.end(), id) == o.end()) o.push_back(id);
}
void MetalEngine::set_halo_allreduce(std::function<void(double*, int64_t)> callback, bool first) {
  impl->lr_reduce = std::move(callback);
  impl->lr_first = first;
}
void MetalEngine::add_grad_output(int id) {
  if (impl->val(id).kind == Kind::Edge) throw std::invalid_argument("add_grad_output: not a node value");
  if (!impl->val(id).needs_grad)  // the gradient arena is planned from needs_grad (field_input sets it)
    throw std::invalid_argument("add_grad_output: value " + std::to_string(id) + " has no gradient");
  auto& o = impl->grad_out_values;
  if (std::find(o.begin(), o.end(), id) == o.end()) o.push_back(id);
}
void MetalEngine::grad_system_sums(int id, int64_t S, double* out) const {
  // as the CPU Engine's: each value has its own slot in the gradient arena, kept until the next call clears it
  const auto& o = impl->grad_out_values;
  if (std::find(o.begin(), o.end(), id) == o.end())
    throw std::invalid_argument("grad_system_sums: value " + std::to_string(id) + " is not a gradient output");
  const MValue& v = impl->val(id);
  const int64_t N = impl->g.N, w = v.width();
  if (!impl->outputs_ready || !impl->grad_ready || v.grad.n < size_t(N * w) ||
      int64_t(impl->hg.system.size()) != N)
    throw std::runtime_error("grad_system_sums: no gradient (the last call ran no backward pass)");
  std::vector<int64_t> base, stride;
  node_columns(v.kind == Kind::NodeFeat ? &v.ir : nullptr, w, N, {}, base, stride);
  std::fill(out, out + S * w, 0.0);
  const float* d = v.grad.p();
  const int32_t* sys = impl->hg.system.data();
  for (int64_t j = 0; j < N; ++j) {  // serial in node order: deterministic, float64 sums of the float32 rows
    const int64_t s = sys[j];
    if (s < 0 || s >= S) throw std::runtime_error("grad_system_sums: system index out of range");
    for (int64_t c = 0; c < w; ++c) out[s * w + c] += double(d[base[size_t(c)] + j * stride[size_t(c)]]);
  }
}
int64_t MetalEngine::value_width(int id) const { return impl->val(id).width(); }
int64_t MetalEngine::n_nodes() const { return impl->g.N; }
bool MetalEngine::outputs_ready() const { return impl->outputs_ready; }
void MetalEngine::node_output(int id, double* out, const std::vector<int>& cols) const {
  const auto& o = impl->out_values;
  if (std::find(o.begin(), o.end(), id) == o.end())
    throw std::invalid_argument("node_output: value " + std::to_string(id) + " is not an output (add_output)");
  const MValue& v = impl->val(id);
  const int64_t N = impl->g.N, w = v.width();
  if (!impl->outputs_ready || v.data.n < size_t(N * w))
    throw std::runtime_error("node_output: no values (no completed call)");
  std::vector<int64_t> base, stride;
  node_columns(v.kind == Kind::NodeFeat ? &v.ir : nullptr, w, N, cols, base, stride);
  const int64_t nc = int64_t(base.size());
  const float* d = v.data.p();
  const int64_t* nperm = impl->node_perm.data();
  for (int64_t j = 0; j < N; ++j)
    for (int64_t c = 0; c < nc; ++c) out[nperm[j] * nc + c] = double(d[base[size_t(c)] + j * stride[size_t(c)]]);
}

// graph (host sort on neighbour-list change), op preparation and value buffers
namespace metal_impl {

// the host-sorted graph of these arrays becomes the engine's (stage_graph on a rebuild, prepare_graph)
void adopt_host_graph(MetalEngineImpl& E, int64_t N, int64_t Ne, int64_t S, const int32_t* species,
                      const int32_t* system, const int32_t* sender, const int32_t* receiver, int64_t nl_version) {
  MGraph& g = E.g;
  Graph& hg = E.hg;
  // with a halo (skip_ghosts): the ghosts (its receive rows) after the owned rows, by (ghost, species), as the CPU
  // engine sorts them; only valid species and rows are keyed (the plain build reports the others)
  bool split = skip_ghosts(E);
  for (int64_t i = 0; split && i < N; ++i) split = species[i] >= 0 && species[i] < E.n_elements;
  for (int32_t r : E.halo.recv_user) split = split && r >= 0 && r < N;
  if (split) {
    std::vector<int32_t> key(species, species + N);  // class 1: the halo's receive rows (each once)
    for (int32_t r : E.halo.recv_user)
      if (key[size_t(r)] < E.n_elements) key[size_t(r)] += E.n_elements;
    build_graph_host_split(hg, E.node_perm, E.node_inv, E.edge_perm, E.n_elements, 2, N, Ne, S, key.data(), system,
                           sender, receiver);
  } else {
    build_graph_host(hg, E.node_perm, E.node_inv, E.edge_perm, E.n_elements, N, Ne, S, species, system, sender,
                     receiver);
  }
  hg.unit.resize(size_t(3 * Ne));
  g.owned = false;
  g.host_edges = true;
  g.device_built = false;
  g.N = N;
  g.E = Ne;
  g.S = S;
  g.sender.upload(hg.sender);
  g.receiver.upload(hg.receiver);
  g.row_ptr.upload(hg.row_ptr);
  g.send_ptr.upload(hg.send_ptr);
  g.send_edges.upload(hg.send_edges);
  adopt_nodes(E, nl_version);
  E.split_built = split;
  if (split) {
    // a ghost that receives edges is outside the halo contract (receivers are owned rows): its rows are then all
    // computed, as without the sort
    const int64_t own = hg.elem_ptr[size_t(E.n_elements)];
    E.owned_rows = hg.row_ptr[size_t(own)] == Ne ? own : -1;
  }
}

// node arrays of the new graph (hg.species, hg.elem_ptr, hg.system), its version, and the elements it adds
void adopt_nodes(MetalEngineImpl& E, int64_t nl_version) {
  MGraph& g = E.g;
  const Graph& hg = E.hg;
  g.elem_ptr_h = hg.elem_ptr;
  g.species.upload(hg.species);
  g.dev_ready = false;
  ++E.epoch;
  E.version = nl_version;
  E.split_built = false;  // adopt_host_graph sets them for a graph it sorts by (ghost, species)
  E.owned_rows = -1;
  // elements present in this graph extend the prepared set (ghost-split rows: element = range mod n_elements)
  if (detail::extend_present_elements(E.present, hg.elem_ptr, E.n_elements)) E.prepared = false;
}

bool stage_owned(const MetalEngineImpl& E, int64_t N, int64_t Ne, int64_t S, int64_t nl_version) {
  const MGraph& g = E.g;
  return g.owned && nl_version >= 0 && nl_version == E.version && N == g.N && Ne == g.E && S == g.S;
}

void stage_graph(MetalEngineImpl& E, int64_t N, int64_t Ne, int64_t S, const int32_t* species,
                 const int32_t* system, const int32_t* sender, const int32_t* receiver, int64_t nl_version,
                 bool owned) {
  MGraph& g = E.g;
  {
    if (N > INT32_MAX || Ne > INT32_MAX) fail("graph exceeds the int32 index range");
    if (owned) {  // no edge arrays: the graph prepare_graph / prepare_graph_search built for this version
      if (!stage_owned(E, N, Ne, S, nl_version))
        fail("no edge arrays: pass sender, receiver and shifts, or prepare the graph of this version, atom count "
             "and system count first (prepare_graph)");
      if (E.cells_S != S) fail("an engine-owned graph needs the cells of the call (set_cells, [n_systems, 3, 3])");
    } else {
      g.owned = false;  // explicit edges replace the graph the engine owned
      const bool rebuild = nl_version < 0 || nl_version != E.version || N != g.N || Ne != g.E || S != g.S ||
                           g.device_built || skip_ghosts(E) != E.split_built;
      if (rebuild) adopt_host_graph(E, N, Ne, S, species, system, sender, receiver, nl_version);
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

}  // namespace metal_impl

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

    E.outputs_ready = false;
    // no edge arrays: the engine-owned graph of this version (prepare_graph*), its shifts from the image indices
    const bool owned = sender == nullptr && receiver == nullptr && shifts == nullptr && Ne > 0;
    stage_graph(E, N, Ne, S, species, system, sender, receiver, nl_version, owned);
    if (owned) {  // the float64 shifts of the owned graph from its image indices and the cells, in the caller's
      ensure_host_edges(E);  // edge order (edge_perm), as an explicit call passes them; kept while graph and cells
      if (E.owned_shifts_epoch != E.epoch || E.owned_shifts_cells != E.cells64) {  // repeat (fixed-cell runs)
        E.owned_shifts.resize(size_t(3 * Ne));
        double* sh = E.owned_shifts.data();
        const int64_t* ep = E.edge_perm.data();
        par_for(Ne, [&](int64_t e) { owned_shift(E, e, sh + 3 * ep[e]); });
        E.owned_shifts_epoch = E.epoch;
        E.owned_shifts_cells = E.cells64;
      }
      shifts = E.owned_shifts.data();
    }

    // Forces and the virial are float64 sums on the host by default. TM_GPU_FORCES=1 computes them on the GPU in
    // float32 instead (as the zero-copy path does): no measurable gain up to 14k atoms (host post-processing is
    // about 2-5 ms of a 35-300 ms step) and it gives up the float64 accumulation.
    static const bool gpu_forces = env_flag("TM_GPU_FORCES");
    // polar models: float64 forces / virial on the host (the long-range ops add to them; metal_polar.mm)
    if (E.atom_vir && polar_long_range(E))  // host ops without positions (MACEField's field blocks) are fine
      fail("per-atom virials (set_atom_virial_output) are not available for polar models: the long-range strain "
           "terms belong to no atom");
    // per-atom virials are formed on the host from the float64 dE/dvec, as the CPU engine
    const bool gpu_post = (need_forces || need_virial) && gpu_forces && !E.polar && !E.sh_yzx && !E.atom_vir;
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
      const int c0 = E.sh_yzx ? 1 : 0, c1 = E.sh_yzx ? 2 : 1, c2 = E.sh_yzx ? 0 : 2;
      auto edge = [&](int64_t e, double* a) {  // a: the harmonics' arguments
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
        a[0] = v[c0] * inv;  // (y, z, x) in the PolarMACE frame
        a[1] = v[c1] * inv;
        a[2] = v[c2] * inv;
        rp[e] = float(len);
      };
      auto edge_y = [&](int64_t e) {
        double a[3], Yl[kMaxY];
        edge(e, a);
        sph::eval<double>(L_, a[0], a[1], a[2], Yl);
        for (int k = 0; k < nY; ++k) Yp[e * nY + k] = float(Yl[k]);
      };
      if (env_on("TM_METAL_HOST_POST") && nY == (L_ + 1) * (L_ + 1)) {
        // the harmonics four edges at a time in 4-lane float64 vectors (the same operations lane by lane)
        typedef double d4 __attribute__((ext_vector_type(4)));
        const int64_t nq = Ne / 4;
        const int64_t nch = Ne < 2048 ? 1 : std::min<int64_t>(64, (Ne + 1023) / 1024);
        par_chunks(nch, [&](int64_t c) {
          for (int64_t q = nq * c / nch; q < nq * (c + 1) / nch; ++q) {
            const int64_t e = 4 * q;
            d4 x, y, z;
            for (int l = 0; l < 4; ++l) {
              double a[3];
              edge(e + l, a);
              x[l] = a[0];
              y[l] = a[1];
              z[l] = a[2];
            }
            d4 Yl[kMaxY];
            sph::eval<d4>(L_, x, y, z, Yl);
            for (int l = 0; l < 4; ++l)
              for (int k = 0; k < nY; ++k) Yp[(e + l) * nY + k] = float(Yl[k][l]);
          }
        });
        for (int64_t e = 4 * nq; e < Ne; ++e) edge_y(e);
      } else {
        par_for(Ne, edge_y);
      }
    }
    for (auto& op : E.ops)
      if (auto* r = dynamic_cast<MRadialOp*>(op.get()); r && !r->R.exact) r->R.locate_edges(hg, Ne);
    polar_begin_call(E, positions);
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
    E.outputs_ready = true;
    E.grad_ready = want_grad;  // the gradients grad_system_sums reads (add_grad_output) were written
    polar_notices(E);
    const double gpu_tail_ms = ms(t_gpu0, now());
    static const bool timing = env_flag("TM_TIMING");
    if ((prof || timing) && E.polar) {  // GPU waits the polar ops needed (metal_polar.mm, polar_order)
      const std::string mode = E.order_group != 1 ? "off"
                               : E.order_fallback.empty() ? "on"
                                                          : "on, program order kept: " + E.order_fallback;
      fprintf(stderr, "metal polar syncs: forward %d backward %d (grouping %s)\n", E.polar_syncs[0],
              E.polar_syncs[1], mode.c_str());
    }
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
    if (timing && E.halo.on)
      fprintf(stderr,
              "metal halo: %d exchanges, %.2f ms (GPU waits %.2f, exchange callbacks %.2f), rows after layer 1: "
              "%lld of %lld | ",
              E.halo.exchanges, E.halo.exchange_ms, E.halo.wait_ms, E.halo.cb_ms,
              (long long)(E.skip_rows >= 0 ? E.skip_rows : N), (long long)N);
    if (timing)
      fprintf(stderr, "metal timing: host-prep %.2f ms | encode %.2f ms | commit+wait %.2f ms (GPU busy %.2f ms) | ",
              ms(t_host0, t_enc0), ms(t_enc0, t_gpu0), gpu_tail_ms, E.last_gpu_ms);

    // ------------------------------------------------ energies (float32 interactions, float64 offsets and sums)
    const float* node_e = E.values[size_t(E.E_id)].data.p();
    std::fill(energy, energy + S, 0.0);
    const int64_t n_energy = E.skip_rows >= 0 ? E.skip_rows : N;  // skipped ghost rows carry no energy (as the CPU)
    for (int64_t j = 0; j < N; ++j) {
      const double e =
          j < n_energy ? E.energy_offsets[size_t(hg.species[size_t(j)])] + double(node_e[j]) : 0.0;
      energy[hg.system[size_t(j)]] += e;
      if (node_energy) node_energy[E.node_perm[size_t(j)]] = e;
    }
    if (!need_forces && !need_virial) return;
    if (!E.values[size_t(E.E_id)].needs_grad) {  // energy independent of positions
      if (forces) std::fill(forces, forces + 3 * N, 0.0);
      if (virial) std::fill(virial, virial + 9 * S, 0.0);
      if (E.atom_vir) std::fill(E.atom_vir, E.atom_vir + 9 * N, 0.0);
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
    // Default: dE/dvec four edges at a time (the harmonics' gradient in 4-lane vectors, the model's lmax a
    // constant), forces in parallel from 512 atoms, the virial chunks in parallel with each system's sums in
    // registers. The same float64 operations in the same order per edge, atom and chunk as the scalar loops, so the
    // forces and the virial are bitwise the same. TM_METAL_HOST_POST=0: the scalar loops (read at every call; for A/B).
    const bool fast_post = env_on("TM_METAL_HOST_POST");
    E.g_vec.resize(size_t(3 * Ne));
    if (fast_post) {
      typedef double d4 __attribute__((ext_vector_type(4)));
      const float* gY = E.values[0].grad.p();
      const float* gr = E.values[1].grad.p();
      const double* u = hg.unit.data();
      const double* rr = hg.r.data();
      double* gvo = E.g_vec.data();
      const int Lsh = E.sh_lmax;
      const int c0 = E.sh_yzx ? 1 : 0, c1 = E.sh_yzx ? 2 : 1, c2 = E.sh_yzx ? 0 : 2;  // as in the forward
      auto one = [&](int64_t e) {  // one edge, scalar (zero-length edges and the tail)
        const double r = rr[e];
        double o[3] = {0, 0, 0};
        if (r > 0) {
          double Yb[kMaxY], G[3 * kMaxY];
          sph::eval_grad<double>(Lsh, u[3 * e + c0], u[3 * e + c1], u[3 * e + c2], 1.0 / r, Yb, G);
          for (int k = 0; k < nY; ++k) {
            const double w = gY[e * nY + k];
            o[c0] += w * G[3 * k];
            o[c1] += w * G[3 * k + 1];
            o[c2] += w * G[3 * k + 2];
          }
          for (int k = 0; k < 3; ++k) o[k] += double(gr[e]) * u[3 * e + k];
        }
        for (int k = 0; k < 3; ++k) gvo[3 * e + k] = o[k];
      };
      auto quads = [&](auto Lc) {
        constexpr int LC = decltype(Lc)::value;  // -1: lmax at run time
        const int ny = LC < 0 ? nY : (LC + 1) * (LC + 1);
        auto quad = [&](int64_t e) {  // edges e .. e+3
          for (int l = 0; l < 4; ++l)
            if (!(rr[e + l] > 0)) {
              for (int m = 0; m < 4; ++m) one(e + m);
              return;
            }
          d4 x, y, z, rv, g;
          for (int l = 0; l < 4; ++l) {
            x[l] = u[3 * (e + l) + c0];
            y[l] = u[3 * (e + l) + c1];
            z[l] = u[3 * (e + l) + c2];
            rv[l] = rr[e + l];
            g[l] = double(gr[e + l]);
          }
          const d4 inv = 1.0 / rv;
          d4 Yb[kMaxY], G[3 * kMaxY];
          sph::eval_grad<d4>(LC < 0 ? Lsh : LC, x, y, z, inv, Yb, G);
          d4 o[3] = {0, 0, 0};
          for (int k = 0; k < ny; ++k) {
            d4 w;
            for (int l = 0; l < 4; ++l) w[l] = double(gY[(e + l) * nY + k]);
            o[c0] += w * G[3 * k];
            o[c1] += w * G[3 * k + 1];
            o[c2] += w * G[3 * k + 2];
          }
          for (int k = 0; k < 3; ++k) {
            d4 uk;
            for (int l = 0; l < 4; ++l) uk[l] = u[3 * (e + l) + k];
            o[k] += g * uk;
            for (int l = 0; l < 4; ++l) gvo[3 * (e + l) + k] = o[k][l];
          }
        };
        // edge ranges aligned to 4, in parallel from 2048 edges (as par_for)
        const int64_t nq = Ne / 4;
        const int64_t nch = Ne < 2048 ? 1 : std::min<int64_t>(64, (Ne + 1023) / 1024);
        par_chunks(nch, [&](int64_t c) {
          for (int64_t q = nq * c / nch; q < nq * (c + 1) / nch; ++q) quad(4 * q);
        });
        for (int64_t e = 4 * nq; e < Ne; ++e) one(e);
      };
      switch (nY == (Lsh + 1) * (Lsh + 1) ? Lsh : -1) {
        case 1: quads(std::integral_constant<int, 1>{}); break;
        case 2: quads(std::integral_constant<int, 2>{}); break;
        case 3: quads(std::integral_constant<int, 3>{}); break;
        default: quads(std::integral_constant<int, -1>{}); break;
      }
    } else {
      const float* gY = E.values[0].grad.p();
      const float* gr = E.values[1].grad.p();
      const int L_ = E.sh_lmax;
      const int c0 = E.sh_yzx ? 1 : 0, c1 = E.sh_yzx ? 2 : 1, c2 = E.sh_yzx ? 0 : 2;  // as in the forward
      par_for(Ne, [&](int64_t e) {
        double Yb[kMaxY], G[3 * kMaxY];
        const double r = hg.r[size_t(e)];
        double o[3] = {0, 0, 0};
        if (r > 0) {
          sph::eval_grad<double>(L_, hg.unit[size_t(3 * e + c0)], hg.unit[size_t(3 * e + c1)],
                                 hg.unit[size_t(3 * e + c2)], 1.0 / r, Yb, G);
          for (int k = 0; k < nY; ++k) {  // gradient in the harmonics' frame, mapped back to (x, y, z)
            const double w = gY[e * nY + k];
            o[c0] += w * G[3 * k];
            o[c1] += w * G[3 * k + 1];
            o[c2] += w * G[3 * k + 2];
          }
          for (int k = 0; k < 3; ++k) o[k] += double(gr[e]) * hg.unit[size_t(3 * e + k)];
        }
        for (int k = 0; k < 3; ++k) E.g_vec[size_t(3 * e + k)] = o[k];
      });
    }
    const double* gv = E.g_vec.data();
    if (need_forces && forces) {
      auto atom = [&](int64_t j) {
        double f[3] = {0, 0, 0};
        for (int64_t e = hg.row_ptr[size_t(j)]; e < hg.row_ptr[size_t(j) + 1]; ++e)
          for (int k = 0; k < 3; ++k) f[k] -= gv[3 * e + k];
        for (int64_t q = hg.send_ptr[size_t(j)]; q < hg.send_ptr[size_t(j) + 1]; ++q) {
          const int64_t e = hg.send_edges[size_t(q)];
          for (int k = 0; k < 3; ++k) f[k] += gv[3 * e + k];
        }
        const int64_t u = E.node_perm[size_t(j)];
        for (int k = 0; k < 3; ++k) forces[3 * u + k] = f[k];
      };
      if (fast_post) {  // parallel from 512 atoms (par_for: 2048), about 45 edges per atom
        const int64_t nch = N < 512 ? 1 : std::min<int64_t>(64, (N + 63) / 64);
        par_chunks(nch, [&](int64_t c) {
          for (int64_t j = N * c / nch; j < N * (c + 1) / nch; ++j) atom(j);
        });
      } else {
        par_for(N, atom);
      }
    }
    if (double* av = E.atom_vir) {  // per-atom virials: half of each edge's symmetrised vec (x) dE/dvec to
      const double* vv = hg.vec.data();  // each end, as the CPU engine (each atom's sum in a fixed order)
      auto half = [&](double* W, int64_t e) {  // each off-diagonal pair formed once (an FMA contraction of the
        for (int a = 0; a < 3; ++a)              // two orders would round differently): exactly symmetric
          for (int b = a; b < 3; ++b) {
            const double w = 0.25 * (vv[3 * e + a] * gv[3 * e + b] + vv[3 * e + b] * gv[3 * e + a]);
            W[3 * a + b] += w;
            if (b != a) W[3 * b + a] += w;
          }
      };
      auto atom = [&](int64_t j) {
        double W[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int64_t e = hg.row_ptr[size_t(j)]; e < hg.row_ptr[size_t(j) + 1]; ++e) half(W, e);
        for (int64_t q = hg.send_ptr[size_t(j)]; q < hg.send_ptr[size_t(j) + 1]; ++q) half(W, hg.send_edges[size_t(q)]);
        const int64_t u = E.node_perm[size_t(j)];
        for (int k = 0; k < 9; ++k) av[9 * u + k] = W[k];
      };
      const int64_t nch = N < 512 ? 1 : std::min<int64_t>(64, (N + 63) / 64);  // as the forces: from 512 atoms
      par_chunks(nch, [&](int64_t c) {
        for (int64_t j = N * c / nch; j < N * (c + 1) / nch; ++j) atom(j);
      });
    }
    if (need_virial && virial) {
      // deterministic: fixed static chunks, partials summed in chunk order
      const int64_t nchunk = std::max<int64_t>(1, std::min<int64_t>(64, Ne / 4096));
      std::vector<double> part(size_t(nchunk * S * 9), 0.0);
      if (fast_post) {  // the chunks in parallel; a system's running sums in registers while its edges run
        const int32_t* sys = hg.system.data();  // (edges are sorted by receiver): the same additions in the same
        const int32_t* rcv = hg.receiver.data();  // order as accumulating in the partials directly
        const double* vv = hg.vec.data();
        par_chunks(nchunk, [&](int64_t c) {
          const int64_t e1 = Ne * (c + 1) / nchunk;
          double* P = part.data() + c * S * 9;
          for (int64_t e = Ne * c / nchunk; e < e1;) {
            const int32_t s0 = sys[rcv[e]];
            double* W = P + 9 * s0;
            double w[9];
            for (int k = 0; k < 9; ++k) w[k] = W[k];
            for (; e < e1 && sys[rcv[e]] == s0; ++e)
              for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) w[3 * a + b] += vv[3 * e + a] * gv[3 * e + b];
            for (int k = 0; k < 9; ++k) W[k] = w[k];
          }
        });
      } else {
        par_for(nchunk, [&](int64_t c) {
          const int64_t e0 = Ne * c / nchunk, e1 = Ne * (c + 1) / nchunk;
          double* P = part.data() + c * S * 9;
          for (int64_t e = e0; e < e1; ++e) {
            double* W = P + 9 * hg.system[size_t(hg.receiver[size_t(e)])];
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b) W[3 * a + b] += hg.vec[size_t(3 * e + a)] * gv[3 * e + b];
          }
        });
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
    polar_end_call(E, need_forces ? forces : nullptr, need_virial ? virial : nullptr);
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

}  // namespace turbomace
