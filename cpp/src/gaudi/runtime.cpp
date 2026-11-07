// Gaudi2 runtime for the first TurboMACE Gaudi backend (python/turbomace/gaudi): one device per
// process, device buffers, ELFs registered with the tm_bench_f32 glue and one compiled recipe per
// custom-kernel node and shape. A C API for ctypes; errors return nonzero / null and set tmg_error().
//
// Built by bench/gaudi/build.sh into build/gaudi/libtm_gaudi_rt.so (system g++, links libSynapse; it
// needs the glue library loaded before synInitialize, which tmg_init does).
#include "bench_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

using namespace tmg;

namespace {

std::string g_err;
std::unique_ptr<BenchGlue> g_glue;
std::unique_ptr<Device> g_dev;
void* g_stage = nullptr;  // pinned staging buffer for host copies
uint64_t g_stage_bytes = 0;
struct Node;
std::vector<Node*> g_nodes;  // destroyed by tmg_shutdown before the device

struct Node {
  std::unique_ptr<Graph> graph;
  std::unique_ptr<Recipe> recipe;
  std::vector<std::string> names;  // inputs then outputs; tensorName pointers point here
  size_t n_in = 0, n_out = 0;
};

template <class F>
int guard(F&& f) {
  try {
    f();
    return 0;
  } catch (const std::exception& e) {
    g_err = e.what();
    return 1;
  }
}

void ensure_stage(uint64_t bytes) {
  if (bytes <= g_stage_bytes) return;
  if (g_stage) synHostFree(g_dev->id, g_stage, 0);
  g_stage_bytes = std::max<uint64_t>(bytes, 64ull << 20);
  g_stage = g_dev->hmalloc(g_stage_bytes);
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) const char* tmg_error() { return g_err.c_str(); }

__attribute__((visibility("default"))) int tmg_init(const char* glue_path) {
  return guard([&] {
    if (g_dev) return;
    g_glue = std::make_unique<BenchGlue>(glue_path);
    g_dev = std::make_unique<Device>();
  });
}

__attribute__((visibility("default"))) uint32_t tmg_module() { return g_dev ? g_dev->module : 0xffffffffu; }

__attribute__((visibility("default"))) int tmg_register(uint64_t key, const char* elf_path) {
  return guard([&] { g_glue->add(key, elf_path); });
}

__attribute__((visibility("default"))) uint64_t tmg_malloc(uint64_t bytes) {
  uint64_t a = 0;
  if (guard([&] { a = g_dev->dmalloc(bytes ? bytes : 256); })) return 0;
  return a;
}

__attribute__((visibility("default"))) int tmg_free(uint64_t addr) {
  return guard([&] { SYN(synDeviceFree(g_dev->id, addr, 0)); });
}

__attribute__((visibility("default"))) int tmg_h2d(const void* host, uint64_t dev, uint64_t bytes) {
  return guard([&] {
    ensure_stage(bytes);
    std::memcpy(g_stage, host, bytes);
    g_dev->h2d(g_stage, dev, bytes);
    g_dev->sync();
  });
}

__attribute__((visibility("default"))) int tmg_d2h(uint64_t dev, void* host, uint64_t bytes) {
  return guard([&] {
    ensure_stage(bytes);
    g_dev->d2h(dev, g_stage, bytes);
    g_dev->sync();
    std::memcpy(host, g_stage, bytes);
  });
}

__attribute__((visibility("default"))) int tmg_sync() { return guard([&] { g_dev->sync(); }); }

// Pinned host memory the caller reads in place (no staging copy); freed by tmg_pinned_free/shutdown.
std::vector<void*> g_pinned;
__attribute__((visibility("default"))) void* tmg_pinned(uint64_t bytes) {
  void* p = nullptr;
  if (guard([&] { p = g_dev->hmalloc(bytes); g_pinned.push_back(p); })) return nullptr;
  return p;
}

__attribute__((visibility("default"))) int tmg_pinned_free(void* p) {
  return guard([&] {
    for (auto& q : g_pinned) if (q == p) q = nullptr;
    SYN(synHostFree(g_dev->id, p, 0));
  });
}

// Device-to-host copy straight into pinned memory from tmg_pinned.
__attribute__((visibility("default"))) int tmg_d2h_pinned(uint64_t dev, void* pinned, uint64_t bytes) {
  return guard([&] {
    g_dev->d2h(dev, pinned, bytes);
    g_dev->sync();
  });
}

// One custom-kernel node. dims: 5 entries per tensor (fastest first), ranks per tensor, dtypes
// 0 = float32, 1 = int32. Scalars are 32-bit words in kernel-argument order.
__attribute__((visibility("default"))) void* tmg_node(uint64_t key, uint32_t rank, const uint64_t* space,
                                                      uint32_t n_scalars, const uint32_t* scalars,
                                                      uint32_t n_in, uint32_t n_out, const uint64_t* dims,
                                                      const uint32_t* ranks, const uint32_t* dtypes) {
  auto node = std::make_unique<Node>();
  if (guard([&] {
        BenchParams bp;
        bp.variant = key;
        bp.rank = rank;
        for (uint32_t i = 0; i < rank; ++i) bp.geometry[i] = space[i];
        if (n_scalars > 32) throw std::runtime_error("too many scalars");
        for (uint32_t i = 0; i < n_scalars; ++i) bp.scalars[bp.n_scalars++] = scalars[i];
        node->graph = std::make_unique<Graph>();
        node->n_in = n_in;
        node->n_out = n_out;
        std::vector<synTensor> ti, to;
        for (uint32_t t = 0; t < n_in + n_out; ++t) {
          std::vector<uint64_t> d(dims + 5 * t, dims + 5 * t + ranks[t]);
          node->names.push_back((t < n_in ? "in" : "out") + std::to_string(t));
          auto h = node->graph->tensor(node->names.back(), d, dtypes[t] ? syn_type_int32 : syn_type_single, true);
          (t < n_in ? ti : to).push_back(h);
        }
        node->graph->node("tm_bench_f32", "k", ti, to, &bp, sizeof(bp));
        node->recipe = std::make_unique<Recipe>(*g_dev, *node->graph, "tm_node_" + std::to_string(key));
      }))
    return nullptr;
  g_nodes.push_back(node.get());
  return node.release();
}

// One fp32 GEMM node C[M, Nc] = op(A) op(B), row-major operands: A is [M, K] (ta = 0) or stored
// [K, M] (ta = 1); B is [K, Nc] (tb = 0) or stored [Nc, K] (tb = 1). Launch with (A, B, C).
__attribute__((visibility("default"))) void* tmg_gemm(uint64_t M, uint64_t K, uint64_t Nc, uint32_t ta,
                                                      uint32_t tb) {
  auto node = std::make_unique<Node>();
  if (guard([&] {
        node->graph = std::make_unique<Graph>();
        node->n_in = 2;
        node->n_out = 1;
        node->names = {"in0", "in1", "out2"};
        auto tA = node->graph->tensor("in0", ta ? std::vector<uint64_t>{M, K} : std::vector<uint64_t>{K, M},
                                      syn_type_single, true);
        auto tB = node->graph->tensor("in1", tb ? std::vector<uint64_t>{K, Nc} : std::vector<uint64_t>{Nc, K},
                                      syn_type_single, true);
        auto tC = node->graph->tensor("out2", {Nc, M}, syn_type_single, true);
        synGEMMParams gp(ta != 0, tb != 0);
        node->graph->node("gemm", "g", {tA, tB}, {tC}, &gp, sizeof(gp));
        node->recipe = std::make_unique<Recipe>(*g_dev, *node->graph, "tm_gemm");
      }))
    return nullptr;
  g_nodes.push_back(node.get());
  return node.release();
}

// One fp32 transpose node: in [d0, d1] (fastest first) -> out [d1, d0]. Launch with (in, out).
__attribute__((visibility("default"))) void* tmg_transpose(uint64_t d0, uint64_t d1) {
  auto node = std::make_unique<Node>();
  if (guard([&] {
        node->graph = std::make_unique<Graph>();
        node->n_in = 1;
        node->n_out = 1;
        node->names = {"in0", "out1"};
        auto ti = node->graph->tensor("in0", {d0, d1}, syn_type_single, true);
        auto to = node->graph->tensor("out1", {d1, d0}, syn_type_single, true);
        synTransposeParams tp{};
        tp.permutation[0] = TPD_Width;
        tp.permutation[1] = TPD_Channel;
        for (int i = 2; i < MAX_DIMENSIONS_NUM; ++i) tp.permutation[i] = TransposePermutationDim(i);
        tp.tensorDim = 2;
        node->graph->node("transpose", "t", {ti}, {to}, &tp, sizeof(tp));
        node->recipe = std::make_unique<Recipe>(*g_dev, *node->graph, "tm_transpose");
      }))
    return nullptr;
  g_nodes.push_back(node.get());
  return node.release();
}

// Host-to-device copy straight from pinned memory (tmg_pinned), no staging copy.
__attribute__((visibility("default"))) int tmg_h2d_pinned(const void* pinned, uint64_t dev, uint64_t bytes) {
  return guard([&] {
    g_dev->h2d(pinned, dev, bytes);
    g_dev->sync();
  });
}

// Host graph preparation for one neighbour list (no device involved), threaded with std::thread.
// Input: the native full list (i, j, S) with i ascending and pos[j] - pos[i] + S @ cell the pair
// vector. The list is symmetric, so it is read with receiver = i, sender = j and vector
// pos[i] - pos[j] - S @ cell: the same edge set, already grouped by receiver (no sort).
// Outputs (any host memory, typically pinned):
//   vec [3, E] float32 rows x, y, z (computed in float64, rounded once)
//   erow [E] int32, et [E] float32: spline interval floor(r / h) in [0, n_int - 1] and r / h - erow
//   snd [E] int32 (copy of j); rptr [N + 1]; sedge [E], sptr [N + 1]: edges grouped by sender,
//   stable (a counting sort), so every segment sum over them runs in a fixed order.
__attribute__((visibility("default"))) int tmg_graph_prep(
    int64_t N, int64_t E, const double* pos, const double* cell, const int32_t* ii, const int32_t* jj,
    const int32_t* S, double h, int32_t n_int, int32_t n_threads, float* vec, int32_t* erow, float* et,
    int32_t* snd, int32_t* rptr, int32_t* sedge, int32_t* sptr) {
  return guard([&] {
    const int T = std::max(1, std::min<int>(n_threads, 64));
    auto par = [&](auto&& f) {
      std::vector<std::thread> th;
      for (int b = 1; b < T; ++b) th.emplace_back(f, b);
      f(0);
      for (auto& t : th) t.join();
    };
    std::vector<std::string> err(T);
    par([&](int b) {
      const int64_t e0 = E * b / T, e1 = E * (b + 1) / T;
      for (int64_t e = e0; e < e1; ++e) {
        const int64_t i = ii[e], j = jj[e];
        if (i < 0 || i >= N || j < 0 || j >= N || (e > 0 && ii[e - 1] > ii[e])) {
          err[b] = "graph prep: receiver indices out of range or not ascending";
          return;
        }
        double v[3], r2 = 0;
        for (int k = 0; k < 3; ++k) {
          const double sh = S[3 * e] * cell[k] + S[3 * e + 1] * cell[3 + k] + S[3 * e + 2] * cell[6 + k];
          v[k] = pos[3 * i + k] - pos[3 * j + k] - sh;
          r2 += v[k] * v[k];
          vec[k * E + e] = float(v[k]);
        }
        const double x = std::sqrt(r2) / h;
        int64_t row = int64_t(std::floor(x));
        row = row < 0 ? 0 : (row >= n_int ? n_int - 1 : row);
        erow[e] = int32_t(row);
        et[e] = float(x - double(row));
        snd[e] = int32_t(j);
      }
    });
    for (auto& s : err)
      if (!s.empty()) throw std::runtime_error(s);
    // receiver CSR (ii ascending)
    {
      int64_t e = 0;
      for (int64_t n = 0; n <= N; ++n) {
        while (e < E && ii[e] < n) ++e;
        rptr[n] = int32_t(e);
      }
    }
    // sender grouping: per-block counts, offsets, stable scatter
    std::vector<int32_t> cnt(size_t(T) * size_t(N), 0);
    par([&](int b) {
      int32_t* c = cnt.data() + size_t(b) * N;
      for (int64_t e = E * b / T; e < E * (b + 1) / T; ++e) ++c[jj[e]];
    });
    int64_t run = 0;
    for (int64_t n = 0; n < N; ++n) {
      sptr[n] = int32_t(run);
      for (int b = 0; b < T; ++b) {
        int32_t& c = cnt[size_t(b) * N + n];
        const int32_t k = c;
        c = int32_t(run);
        run += k;
      }
    }
    sptr[N] = int32_t(run);
    par([&](int b) {
      int32_t* c = cnt.data() + size_t(b) * N;
      for (int64_t e = E * b / T; e < E * (b + 1) / T; ++e) sedge[c[jj[e]]++] = int32_t(e);
    });
  });
}

__attribute__((visibility("default"))) int tmg_launch(void* h, const uint64_t* addrs) {
  return guard([&] {
    Node* n = static_cast<Node*>(h);
    std::vector<std::pair<std::string, uint64_t>> b;
    for (size_t i = 0; i < n->names.size(); ++i) b.push_back({n->names[i], addrs[i]});
    auto info = n->recipe->bind(b);
    for (size_t i = 0; i < info.size(); ++i) info[i].tensorName = n->names[i].c_str();
    n->recipe->launch(info);
  });
}

__attribute__((visibility("default"))) void tmg_node_free(void* h) {
  for (auto& p : g_nodes) if (p == h) p = nullptr;
  delete static_cast<Node*>(h);
}

// Recipes, staging memory and the device, in that order; call before the process exits (the Python
// runtime registers it with atexit). Releasing the device from static destructors can hang.
__attribute__((visibility("default"))) int tmg_shutdown() {
  return guard([&] {
    for (auto* p : g_nodes) delete p;
    g_nodes.clear();
    for (auto* p : g_pinned) if (p) synHostFree(g_dev->id, p, 0);
    g_pinned.clear();
    if (g_stage) synHostFree(g_dev->id, g_stage, 0);
    g_stage = nullptr;
    g_stage_bytes = 0;
    g_dev.reset();
  });
}

}  // extern "C"
