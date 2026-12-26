// Gaudi2 runtime for the first TurboMACE Gaudi backend (python/turbomace/gaudi): one device per
// process, device buffers, ELFs registered with the tm_bench_f32 glue and one compiled recipe per
// custom-kernel node and shape. A C API for ctypes; errors return nonzero / null and set tmg_error().
//
// Built by bench/gaudi/build.sh into build/gaudi/libtm_gaudi_rt.so (system g++, links libSynapse; it
// needs the glue library loaded before synInitialize, which tmg_init does).
#include "bench_util.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <limits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

#include <dlfcn.h>
#include <map>
#include <set>
#include <unistd.h>

using namespace tmg;

namespace {

// Per thread: Python calls the runtime from several threads (compute_pipelined's twin model, MultiHPU,
// background fusion), and each reads the message of its own failed call (#405).
thread_local std::string g_err;
std::unique_ptr<BenchGlue> g_glue;
std::string g_glue_path;  // the glue library loaded by tmg_init (its bytes salt the recipe cache keys)
// Recipe prefetch (#166): files read with synRecipeDeSerialize by background threads before the recipes are asked
// for (the fused recipes of a plan, named in its memo); rcache_load takes a prefetched handle, waiting for one in
// flight. g_last_rc_path is the cache file of the last recipe rcache_load looked up (memos record it).
std::mutex g_pf_m;
std::condition_variable g_pf_cv;
std::map<std::string, synRecipeHandle> g_pf_ready;
std::set<std::string> g_pf_pending;
std::vector<std::thread> g_pf_threads;  // guarded by g_pf_m
bool g_pf_closed = false;               // set by tmg_shutdown: no prefetch after it
thread_local std::string g_last_rc_path;  // per thread, read right after the same thread's lookup (#405)
std::unique_ptr<Device> g_dev;
// Pinned staging buffer for host copies, shared by all threads: g_stage_m is held from ensure_stage to the
// copy's sync, so one thread cannot regrow (free) it or overwrite it under another's copy (#405).
std::mutex g_stage_m;
void* g_stage = nullptr;
uint64_t g_stage_bytes = 0;
struct Node;
std::vector<Node*> g_nodes;  // destroyed by tmg_shutdown before the device
std::mutex g_reg_m;  // guards g_nodes and g_plans (several Python threads may create nodes and plans)

struct Node {
  std::unique_ptr<Graph> graph;
  std::unique_ptr<Recipe> recipe;
  std::vector<std::string> names;  // inputs then outputs; tensorName pointers point here
  size_t n_in = 0, n_out = 0;
};

// Recipe disk cache (TM_GAUDI_RCACHE, a directory; empty or "0" disables): a recipe is stored under
// a 64-bit FNV-1a hash of its creation parameters and the driver version, and read back with
// synRecipeDeSerialize instead of compiling (kernel binaries travel inside recipes). Each new graph
// shape costs about 1.3-2.7 ms of compilation per recipe, 60 recipes per model and size.
std::string g_rcache;
std::atomic<uint64_t> g_rc_hits{0}, g_rc_miss{0};  // statistics, updated from several threads
std::atomic<double> g_rc_load_s{0}, g_rc_compile_s{0};

uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

template <class... T>
std::string sig_of(const char* kind, const T&... parts) {
  std::string s = kind;
  ((s += "|" + std::to_string(parts)), ...);
  return s;
}

template <class V>
void sig_add(std::string& s, const V* p, size_t n) {
  for (size_t i = 0; i < n; ++i) s += "," + std::to_string(p[i]);
}

std::unique_ptr<Recipe> make_recipe(Graph& g, const std::string& name, const std::string& sig,
                                     bool cache_failures = false);
// path of a fused recipe make_recipe compiled and did not queue for writing (empty if none)
thread_local std::string t_pending_write;
// a recipe for ``sig`` from the disk cache, or null (cache off or no file); throws a cached compile failure
std::unique_ptr<Recipe> rcache_load(const std::string& sig, bool cache_failures);

// Recipe files are written by a background thread (about 18 ms each on scratch; the calling step only
// pays the compilation). rcache_drain waits for the queue; it runs before any recipe is destroyed.
struct RcacheWriter {
  std::mutex m;
  std::condition_variable cv, idle;
  struct Item {
    synRecipeHandle r;
    std::string path;
    std::shared_ptr<Recipe> keep;  // fused recipes: kept alive until written (their plans can be freed first)
  };
  std::vector<Item> q;
  bool stop = false, busy = false;
  std::thread th;
  void push(synRecipeHandle r, std::string path, std::shared_ptr<Recipe> keep = nullptr) {
    {
      std::lock_guard<std::mutex> l(m);
      q.push_back({r, std::move(path), std::move(keep)});
      if (!th.joinable()) th = std::thread([this] { run(); });
    }
    cv.notify_one();
  }
  void run() {
    std::unique_lock<std::mutex> l(m);
    for (;;) {
      cv.wait(l, [this] { return stop || !q.empty(); });
      if (q.empty() && stop) return;
      auto item = q.front();
      q.erase(q.begin());
      busy = true;
      l.unlock();
      const std::string tmp = item.path + ".tmp" + std::to_string(::getpid());
      if (synRecipeSerialize(item.r, tmp.c_str()) == synSuccess) std::rename(tmp.c_str(), item.path.c_str());
      item.keep.reset();
      l.lock();
      busy = false;
      idle.notify_all();
    }
  }
  void drain() {
    std::unique_lock<std::mutex> l(m);
    idle.wait(l, [this] { return q.empty() && !busy; });
  }
  void join() {
    {
      std::lock_guard<std::mutex> l(m);
      stop = true;
    }
    cv.notify_one();
    if (th.joinable()) th.join();
  }
};
RcacheWriter g_rc_writer;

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
    g_glue_path = glue_path;
    g_dev = std::make_unique<Device>();
    const char* rc = std::getenv("TM_GAUDI_RCACHE");
    g_rcache = rc && *rc && std::string(rc) != "0" ? rc : "";
  });
}

// Cache statistics: hits, misses, seconds reading recipes, seconds compiling them.
__attribute__((visibility("default"))) void tmg_rcache_stats(uint64_t* hits, uint64_t* miss, double* load_s,
                                                            double* compile_s) {
  *hits = g_rc_hits;
  *miss = g_rc_miss;
  *load_s = g_rc_load_s;
  *compile_s = g_rc_compile_s;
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

void rec_bad();
void rec_copy(int kind, uint32_t stream, uint64_t src, uint64_t dst, uint64_t bytes);
void rec_event(int kind, uint32_t stream, uint32_t ev);

// A free while recording makes the plan unusable: launches recorded before it may hold the freed address
// (a buffer that grows mid-step), which a replay would then write into another buffer's memory.
__attribute__((visibility("default"))) int tmg_free(uint64_t addr) {
  return guard([&] {
    rec_bad();
    SYN(synDeviceFree(g_dev->id, addr, 0));
  });
}

__attribute__((visibility("default"))) int tmg_h2d(const void* host, uint64_t dev, uint64_t bytes) {
  return guard([&] {
    rec_bad();
    std::lock_guard<std::mutex> lk(g_stage_m);
    ensure_stage(bytes);
    std::memcpy(g_stage, host, bytes);
    g_dev->h2d(g_stage, dev, bytes);
    g_dev->sync();
  });
}

// tmg_h2d for a constant buffer filled once on first use (weights, tables, identity and selection
// matrices): a replay needs no copy, since the contents stay on the card and the host repeats the upload
// itself whenever they change (the plan key holds what decides them), so it neither records nor spoils
// a recording (#166: the first call's plan was discarded because of these uploads).
__attribute__((visibility("default"))) int tmg_h2d_const(const void* host, uint64_t dev, uint64_t bytes) {
  return guard([&] {
    std::lock_guard<std::mutex> lk(g_stage_m);
    ensure_stage(bytes);
    std::memcpy(g_stage, host, bytes);
    g_dev->h2d(g_stage, dev, bytes);
    g_dev->sync();
  });
}

__attribute__((visibility("default"))) int tmg_d2h(uint64_t dev, void* host, uint64_t bytes) {
  return guard([&] {
    rec_bad();
    std::lock_guard<std::mutex> lk(g_stage_m);
    ensure_stage(bytes);
    g_dev->d2h(dev, g_stage, bytes);
    g_dev->sync();
    std::memcpy(host, g_stage, bytes);
  });
}

__attribute__((visibility("default"))) int tmg_sync() { return guard([&] { g_dev->sync(); }); }

// Pinned host memory the caller reads in place (no staging copy); freed by tmg_pinned_free/shutdown.
// g_pinned_m guards the list: two threads (compute_pipelined, MultiHPU pipelined workers) grow their buffers (#405).
std::mutex g_pinned_m;
std::vector<void*> g_pinned;
__attribute__((visibility("default"))) void* tmg_pinned(uint64_t bytes) {
  void* p = nullptr;
  if (guard([&] {
        p = g_dev->hmalloc(bytes);
        std::lock_guard<std::mutex> l(g_pinned_m);
        for (auto& q : g_pinned)
          if (!q) {  // reuse a freed slot, so the list does not grow with every regrown buffer
            q = p;
            return;
          }
        g_pinned.push_back(p);
      }))
    return nullptr;
  return p;
}

__attribute__((visibility("default"))) int tmg_pinned_free(void* p) {
  return guard([&] {
    {
      std::lock_guard<std::mutex> l(g_pinned_m);
      for (auto& q : g_pinned) if (q == p) q = nullptr;
    }
    SYN(synHostFree(g_dev->id, p, 0));
  });
}

// Device-to-host copy straight into pinned memory from tmg_pinned.
__attribute__((visibility("default"))) int tmg_d2h_pinned(uint64_t dev, void* pinned, uint64_t bytes) {
  return guard([&] {
    g_dev->d2h(dev, pinned, bytes);
    g_dev->sync();
    rec_copy(2, 0, dev, uint64_t(pinned), bytes);
    rec_event(5, 0, 0);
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
        std::string sig = sig_of("node", key, rank, n_scalars, n_in, n_out);
        sig_add(sig, space, rank);
        sig_add(sig, scalars, n_scalars);
        sig_add(sig, dims, 5 * (n_in + n_out));
        sig_add(sig, ranks, n_in + n_out);
        sig_add(sig, dtypes, n_in + n_out);
        node->recipe = make_recipe(*node->graph, "tm_node_" + std::to_string(key), sig);
      }))
    return nullptr;
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    g_nodes.push_back(node.get());
  }
  return node.release();
}

// One custom-kernel node and n_gemm independent fp32 GEMMs in a single recipe, so the graph
// compiler can run the matrix engine during the TPC kernel (separate streams do not overlap: the
// device runs one recipe at a time). Custom node as tmg_node; GEMM g has (M, K, Nc, ta, tb) at
// gemm[5 g .. 5 g + 4]. Launch with the custom tensors, then (A, B, C) of each GEMM. The caller must
// make sure the GEMMs and the kernel touch no common memory except read-only inputs.
__attribute__((visibility("default"))) void* tmg_group(uint64_t key, uint32_t rank, const uint64_t* space,
                                                       uint32_t n_scalars, const uint32_t* scalars, uint32_t n_in,
                                                       uint32_t n_out, const uint64_t* dims, const uint32_t* ranks,
                                                       const uint32_t* dtypes, uint32_t n_gemm, const uint64_t* gemm) {
  auto node = std::make_unique<Node>();
  if (guard([&] {
        BenchParams bp;
        bp.variant = key;
        bp.rank = rank;
        for (uint32_t i = 0; i < rank; ++i) bp.geometry[i] = space[i];
        if (n_scalars > 32) throw std::runtime_error("too many scalars");
        for (uint32_t i = 0; i < n_scalars; ++i) bp.scalars[bp.n_scalars++] = scalars[i];
        node->graph = std::make_unique<Graph>();
        std::vector<synTensor> ti, to;
        for (uint32_t t = 0; t < n_in + n_out; ++t) {
          std::vector<uint64_t> d(dims + 5 * t, dims + 5 * t + ranks[t]);
          node->names.push_back((t < n_in ? "in" : "out") + std::to_string(t));
          auto h = node->graph->tensor(node->names.back(), d, dtypes[t] ? syn_type_int32 : syn_type_single, true);
          (t < n_in ? ti : to).push_back(h);
        }
        node->graph->node("tm_bench_f32", "k", ti, to, &bp, sizeof(bp));
        for (uint32_t g = 0; g < n_gemm; ++g) {
          const uint64_t M = gemm[5 * g], K = gemm[5 * g + 1], Nc = gemm[5 * g + 2];
          const bool ta = gemm[5 * g + 3] != 0, tb = gemm[5 * g + 4] != 0;
          const std::string p = "g" + std::to_string(g);
          node->names.push_back(p + "a");
          auto tA = node->graph->tensor(node->names.back(), ta ? std::vector<uint64_t>{M, K} : std::vector<uint64_t>{K, M},
                                        syn_type_single, true);
          node->names.push_back(p + "b");
          auto tB = node->graph->tensor(node->names.back(), tb ? std::vector<uint64_t>{K, Nc} : std::vector<uint64_t>{Nc, K},
                                        syn_type_single, true);
          node->names.push_back(p + "c");
          auto tC = node->graph->tensor(node->names.back(), {Nc, M}, syn_type_single, true);
          synGEMMParams gp(ta, tb);
          node->graph->node("gemm", p, {tA, tB}, {tC}, &gp, sizeof(gp));
        }
        std::string sig = sig_of("group", key, rank, n_scalars, n_in, n_out, n_gemm);
        sig_add(sig, space, rank);
        sig_add(sig, scalars, n_scalars);
        sig_add(sig, dims, 5 * (n_in + n_out));
        sig_add(sig, ranks, n_in + n_out);
        sig_add(sig, dtypes, n_in + n_out);
        sig_add(sig, gemm, 5 * n_gemm);
        node->recipe = make_recipe(*node->graph, "tm_group_" + std::to_string(key), sig);
      }))
    return nullptr;
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    g_nodes.push_back(node.get());
  }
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
        node->recipe = make_recipe(*node->graph, "tm_gemm", sig_of("gemm", M, K, Nc, ta, tb));
      }))
    return nullptr;
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    g_nodes.push_back(node.get());
  }
  return node.release();
}

// Probe for one recipe per step (docs/workflow/gaudi-ideas.md, H3): a chain of n custom nodes of one
// 2-input kernel, x_{i+1} = k(x_i, c), in a single graph, with the intermediates x_1..x_{n-1} as
// non-persistent tensors that the graph compiler places. Launch with (x_0, c, x_n).
__attribute__((visibility("default"))) void* tmg_probe_chain(uint64_t key, uint32_t rank, const uint64_t* space,
                                                             uint32_t n_scalars, const uint32_t* scalars, uint64_t L,
                                                             uint32_t n) {
  auto node = std::make_unique<Node>();
  if (guard([&] {
        BenchParams bp;
        bp.variant = key;
        bp.rank = rank;
        for (uint32_t i = 0; i < rank; ++i) bp.geometry[i] = space[i];
        for (uint32_t i = 0; i < n_scalars; ++i) bp.scalars[bp.n_scalars++] = scalars[i];
        node->graph = std::make_unique<Graph>();
        node->n_in = 2;
        node->n_out = 1;
        node->names = {"in0", "in1", "out2"};
        auto x = node->graph->tensor("in0", {L}, syn_type_single, true);
        auto c = node->graph->tensor("in1", {L}, syn_type_single, true);
        for (uint32_t i = 0; i < n; ++i) {
          const bool last = i + 1 == n;
          auto y = node->graph->tensor(last ? "out2" : "mid" + std::to_string(i), {L}, syn_type_single, last);
          node->graph->node("tm_bench_f32", "k" + std::to_string(i), {x, c}, {y}, &bp, sizeof(bp));
          x = y;
        }
        node->recipe = std::make_unique<Recipe>(*g_dev, *node->graph, "tm_chain");
      }))
    return nullptr;
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    g_nodes.push_back(node.get());
  }
  return node.release();
}

// GEMM with explicit data types (dt: 0 float32, 1 bfloat16, 2 float16) for A, B and C; otherwise as
// tmg_gemm. Used by the mixed-precision probes (split-bf16 GEMMs, docs/workflow/gaudi-ideas.md K6).
__attribute__((visibility("default"))) void* tmg_gemm_dt(uint64_t M, uint64_t K, uint64_t Nc, uint32_t ta, uint32_t tb,
                                                         uint32_t dta, uint32_t dtb, uint32_t dtc) {
  auto dt = [](uint32_t d) { return d == 1 ? syn_type_bf16 : d == 2 ? syn_type_fp16 : syn_type_single; };
  auto node = std::make_unique<Node>();
  if (guard([&] {
        node->graph = std::make_unique<Graph>();
        node->n_in = 2;
        node->n_out = 1;
        node->names = {"in0", "in1", "out2"};
        auto tA = node->graph->tensor("in0", ta ? std::vector<uint64_t>{M, K} : std::vector<uint64_t>{K, M}, dt(dta), true);
        auto tB = node->graph->tensor("in1", tb ? std::vector<uint64_t>{K, Nc} : std::vector<uint64_t>{Nc, K}, dt(dtb), true);
        auto tC = node->graph->tensor("out2", {Nc, M}, dt(dtc), true);
        synGEMMParams gp(ta != 0, tb != 0);
        node->graph->node("gemm", "g", {tA, tB}, {tC}, &gp, sizeof(gp));
        node->recipe = make_recipe(*node->graph, "tm_gemm_dt", sig_of("gemm_dt", M, K, Nc, ta, tb, dta, dtb, dtc));
      }))
    return nullptr;
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    g_nodes.push_back(node.get());
  }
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
        node->recipe = make_recipe(*node->graph, "tm_transpose", sig_of("transpose", d0, d1));
      }))
    return nullptr;
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    g_nodes.push_back(node.get());
  }
  return node.release();
}

// Host-to-device copy straight from pinned memory (tmg_pinned), no staging copy.
__attribute__((visibility("default"))) int tmg_h2d_pinned(const void* pinned, uint64_t dev, uint64_t bytes) {
  return guard([&] {
    g_dev->h2d(pinned, dev, bytes);
    g_dev->sync();
    rec_copy(1, 0, uint64_t(pinned), dev, bytes);
    rec_event(5, 0, 0);
  });
}

// ---------------------------------------------------------------------------------------------
// Host side of a step (no device involved), threaded with std::thread.
}  // extern "C"

namespace {

// par_for's workers persist, one set per calling thread (#168). Starting T - 1 new std::threads on every
// call maps a stack per thread under the address-space lock; while another thread page-faults fresh arrays
// (the skin-list build on the rebuild thread) those starts queue behind its faults. Per calling thread, so a
// step's host prep never waits for the rebuild thread's search. TM_GAUDI_POOL=0 or tmg_set_thread_pool(0):
// a new thread per block, as before. A par_for inside a worker (none today) runs that way too.
std::atomic<int> g_pool_on{-1};
thread_local bool t_pool_worker = false;

bool pool_on() {
  int v = g_pool_on.load(std::memory_order_relaxed);
  if (v < 0) {
    const char* s = std::getenv("TM_GAUDI_POOL");
    v = (s && std::strcmp(s, "0") == 0) ? 0 : 1;
    g_pool_on.store(v, std::memory_order_relaxed);
  }
  return v != 0;
}

class Pool {
 public:
  Pool() : pid_(::getpid()) {}
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;
  ~Pool() {  // at the calling thread's exit; no job runs then
    {
      std::lock_guard<std::mutex> l(m_);
      stop_ = true;
    }
    go_.notify_all();
    for (auto& t : th_) t.join();
  }
  bool forked() const { return pid_ != ::getpid(); }
  // f(0) on the calling thread, f(1..T-1) on the workers; returns when all are done and rethrows the
  // first exception (a body that throws on a plain std::thread ends the process)
  void run(int T, const std::function<void(int)>& f) {
    const int k = T - 1;
    while (int(th_.size()) < k) {
      const int id = int(th_.size()) + 1;
      const uint64_t g = gen_;  // only the calling thread writes gen_
      th_.emplace_back([this, id, g] { loop(id, g); });
    }
    {
      std::lock_guard<std::mutex> l(m_);
      job_ = &f;
      n_ = k;
      left_ = k;
      err_ = nullptr;
      ++gen_;
    }
    go_.notify_all();
    std::exception_ptr e;
    try {
      f(0);
    } catch (...) {
      e = std::current_exception();
    }
    std::unique_lock<std::mutex> l(m_);
    done_.wait(l, [this] { return left_ == 0; });
    job_ = nullptr;
    if (!e) e = err_;
    err_ = nullptr;
    l.unlock();
    if (e) std::rethrow_exception(e);
  }

 private:
  void loop(int id, uint64_t seen) {
    t_pool_worker = true;
    std::unique_lock<std::mutex> l(m_);
    for (;;) {
      go_.wait(l, [&] { return stop_ || (gen_ != seen && id <= n_); });
      if (stop_) return;
      seen = gen_;
      const std::function<void(int)>* f = job_;
      l.unlock();
      std::exception_ptr e;
      try {
        (*f)(id);
      } catch (...) {
        e = std::current_exception();
      }
      l.lock();
      if (e && !err_) err_ = e;
      if (--left_ == 0) done_.notify_one();
    }
  }
  std::mutex m_;
  std::condition_variable go_, done_;
  std::vector<std::thread> th_;
  const std::function<void(int)>* job_ = nullptr;
  uint64_t gen_ = 0;
  int n_ = 0, left_ = 0;
  bool stop_ = false;
  std::exception_ptr err_;
  const pid_t pid_;
};

Pool& thread_pool() {
  thread_local std::unique_ptr<Pool> p;
  if (p && p->forked()) p.release();  // a forked child has none of the parent's workers: drop them unjoined
  if (!p) p.reset(new Pool);
  return *p;
}

template <class F>
void par_for(int T, F&& f) {
  if (T <= 1) {
    f(0);
    return;
  }
  if (pool_on() && !t_pool_worker) {
    thread_pool().run(T, std::function<void(int)>(std::ref(f)));
    return;
  }
  std::vector<std::thread> th;
  for (int b = 1; b < T; ++b) th.emplace_back(f, b);
  f(0);
  for (auto& t : th) t.join();
}

int threads_of(int32_t n) { return std::max(1, std::min<int>(n, 64)); }

// Edges of the last tmg_neighbors call, left where the search wrote them: per-thread buffers of
// sender J, grouped by receiver (ascending within a chunk; IE holds each receiver's end in the
// buffer, one entry per atom); chunk c (receivers N c / nchunk .. N (c + 1) / nchunk) sits in buffer
// loc[c][0] at [loc[c][1], loc[c][2]) and starts at global edge off[c]. The image shift is not kept
// (it was 12 bytes per edge that nothing read; the coincidence check forms it when it needs it).
struct alignas(64) TBuf {
  std::vector<int32_t> J;
  std::vector<int64_t> IE;  // per receiver of this buffer's chunks, in order: end of its edges in J
  std::vector<float> V;  // edge vector pos[I] - pos[J] - S @ cell (x, y, z), from the search's float64 displacement
  std::vector<double> R;  // its length
  std::vector<std::array<int64_t, 4>> ranges;  // (chunk, first, end, first IE entry) in this buffer
};
struct NlState {
  std::vector<TBuf> tb;
  std::vector<std::array<int64_t, 4>> loc;
  std::vector<int64_t> off;
  int64_t N = 0, E = 0;
};
// The last tmg_neighbors list of the calling thread, for its tmg_graph_prep_last. Per thread (#405): two models
// run on two threads in compute_pipelined (and MultiHPU workers' pipelined chunks), and a shared state let one
// thread's search resize the other's buffers mid-read (glibc double free). The search and prep workers (par_for)
// reach it through a reference taken on the calling thread, never through g_nl itself.
thread_local NlState g_nl;

void sender_sort(int T, int64_t N, int64_t E, const int32_t* jj, int32_t* sedge, int32_t* sptr);

// Spline interval and offset of distance r: floor(r / h) and r / h - floor, clamped to the table.
// At and beyond r_max (skin lists) the edge sits at the last knot (t = 1), where the radial
// functions and their slopes vanish.
inline void spline_loc(double r, double h, int32_t n_int, int32_t* row, float* t) {
  const double x = r / h;
  if (!(x < double(n_int))) {
    *row = n_int - 1;
    *t = 1.0f;
    return;
  }
  const int64_t k = x > 0 ? int64_t(std::floor(x)) : 0;
  *row = int32_t(k);
  *t = float(x - double(k));
}

void graph_prep(int T, int64_t N, int64_t E, const double* pos, const double* cell, const int32_t* ii,
                const int32_t* jj, const int32_t* S, double h, int32_t n_int, float* vec, int32_t* erow,
                float* et, int32_t* snd, int32_t* rptr, int32_t* sedge, int32_t* sptr) {
  std::vector<std::string> err(T);
  par_for(T, [&](int b) {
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
      spline_loc(std::sqrt(r2), h, n_int, &erow[e], &et[e]);
      snd[e] = int32_t(j);
    }
  });
  for (auto& s : err)
    if (!s.empty()) throw std::runtime_error(s);
  {  // receiver CSR (ii ascending)
    int64_t e = 0;
    for (int64_t n = 0; n <= N; ++n) {
      while (e < E && ii[e] < n) ++e;
      rptr[n] = int32_t(e);
    }
  }
  sender_sort(T, N, E, jj, sedge, sptr);
}

// Edges grouped by sender, stable: per-block counts, offsets, scatter (a counting sort).
void sender_sort(int T, int64_t N, int64_t E, const int32_t* jj, int32_t* sedge, int32_t* sptr) {
  std::vector<int32_t> cnt(size_t(T) * size_t(N), 0);
  par_for(T, [&](int b) {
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
  par_for(T, [&](int b) {
    int32_t* c = cnt.data() + size_t(b) * N;
    for (int64_t e = E * b / T; e < E * (b + 1) / T; ++e) sedge[c[jj[e]]++] = int32_t(e);
  });
}

void inv3(const double* A, double* B) {
  const double det = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) +
                     A[2] * (A[3] * A[7] - A[4] * A[6]);
  if (!std::isfinite(det) || det == 0) throw std::runtime_error("neighbour list: singular cell");
  const double id = 1.0 / det;
  B[0] = (A[4] * A[8] - A[5] * A[7]) * id;
  B[1] = (A[2] * A[7] - A[1] * A[8]) * id;
  B[2] = (A[1] * A[5] - A[2] * A[4]) * id;
  B[3] = (A[5] * A[6] - A[3] * A[8]) * id;
  B[4] = (A[0] * A[8] - A[2] * A[6]) * id;
  B[5] = (A[2] * A[3] - A[0] * A[5]) * id;
  B[6] = (A[3] * A[7] - A[4] * A[6]) * id;
  B[7] = (A[1] * A[6] - A[0] * A[7]) * id;
  B[8] = (A[0] * A[4] - A[1] * A[3]) * id;
}

}  // namespace

extern "C" {

// Full neighbour list within ``cutoff`` (the same edge set and conventions as the engine's native
// list, cpp/src/neighbors.cpp): atoms wrapped into the cell along periodic directions, candidate
// points = atoms in the periodic images within the repeat range, binned at half the cutoff over
// the bounding box of the wrapped atoms +- cutoff. Only image points inside that box are built
// (the native list builds all of them and discards most), and every phase is threaded. Edges come
// grouped by receiver i in ascending order (fixed receiver chunks, concatenated in order, so the
// order does not depend on the thread count). Coincident atoms (zero original displacement,
// including periodic images) raise. Stores the edges for tmg_graph_prep_last; returns E.
__attribute__((visibility("default"))) int tmg_neighbors(int64_t N, const double* pos, const double* cell,
                                                         const int32_t* pbc, double cutoff, int32_t n_threads,
                                                         int64_t* E_out) {
  return guard([&] {
    const int T = threads_of(n_threads);
    const bool timing = std::getenv("TM_NL_TIMING") != nullptr;
    double tp = now_s();
    auto lap = [&](const char* what) {
      if (!timing) return;
      const double t = now_s();
      std::fprintf(stderr, "tmg_neighbors %-10s %.4f s\n", what, t - tp);
      tp = t;
    };
    g_nl.N = g_nl.E = 0;
    g_nl.loc.clear();
    g_nl.off.clear();
    *E_out = 0;
    if (N < 0 || N > std::numeric_limits<int32_t>::max()) throw std::runtime_error("neighbour list: too many atoms");
    const double rc2 = cutoff * cutoff;
    if (!std::isfinite(cutoff) || cutoff <= 0 || !std::isfinite(rc2) || rc2 == 0)
      throw std::runtime_error("neighbour list: cutoff and its square must be finite and positive");
    for (int k = 0; k < 9; ++k)
      if (!std::isfinite(cell[k])) throw std::runtime_error("neighbour list: cell must contain only finite values");
    if (N == 0) return;
    const bool any_pbc = pbc[0] || pbc[1] || pbc[2];
    double inv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int nrep[3] = {0, 0, 0};
    if (any_pbc) {
      inv3(cell, inv);
      for (int k = 0; k < 3; ++k) {
        if (!pbc[k]) continue;
        const double sp = 1.0 / std::sqrt(inv[k] * inv[k] + inv[3 + k] * inv[3 + k] + inv[6 + k] * inv[6 + k]);
        const double rep = std::ceil(cutoff / sp);
        if (!std::isfinite(rep) || rep > 1000) throw std::runtime_error("neighbour list: too many periodic images");
        nrep[k] = int(rep);
      }
    }
    std::vector<double> x(3 * N);
    std::vector<int32_t> wrap(3 * N, 0);
    std::vector<std::string> err(T);
    par_for(T, [&](int b) {
      for (int64_t i = N * b / T; i < N * (b + 1) / T; ++i) {
        double f[3];
        for (int k = 0; k < 3; ++k) {
          if (!std::isfinite(pos[3 * i + k])) {
            err[b] = "neighbour list: nonfinite position for atom " + std::to_string(i);
            return;
          }
          f[k] = pos[3 * i] * inv[k] + pos[3 * i + 1] * inv[3 + k] + pos[3 * i + 2] * inv[6 + k];
        }
        for (int k = 0; k < 3; ++k)
          if (any_pbc && pbc[k]) {
            const double w = std::floor(f[k]);
            if (!(w >= -2.0e9 && w <= 2.0e9)) {
              err[b] = "neighbour list: periodic wrap count exceeds int32 range";
              return;
            }
            wrap[3 * i + k] = int32_t(w);
            f[k] -= w;
          }
        for (int k = 0; k < 3; ++k)
          x[3 * i + k] = any_pbc ? f[0] * cell[k] + f[1] * cell[3 + k] + f[2] * cell[6 + k] : pos[3 * i + k];
      }
    });
    for (auto& s : err)
      if (!s.empty()) throw std::runtime_error(s);
    lap("wrap");
    double lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
      lo[k] = hi[k] = x[k];
      for (int64_t i = 1; i < N; ++i) {
        lo[k] = std::min(lo[k], x[3 * i + k]);
        hi[k] = std::max(hi[k], x[3 * i + k]);
      }
      lo[k] -= cutoff;
      hi[k] += cutoff;
      if (!std::isfinite(hi[k] - lo[k]) || hi[k] <= lo[k])
        throw std::runtime_error("neighbour list: coordinate range cannot represent a finite search box");
    }
    // image points inside the box, in (image, atom) order
    struct Pt {
      double p[3];
      int32_t atom;
      int32_t S[3];
    };
    std::vector<std::array<int, 3>> imgs;
    for (int a = -nrep[0]; a <= nrep[0]; ++a)
      for (int b = -nrep[1]; b <= nrep[1]; ++b)
        for (int c = -nrep[2]; c <= nrep[2]; ++c) imgs.push_back({a, b, c});
    std::vector<std::vector<Pt>> part(size_t(T) * imgs.size());
    par_for(T, [&](int b) {
      for (size_t m = 0; m < imgs.size(); ++m) {
        auto& out = part[m * T + b];
        const int* I = imgs[m].data();
        double off[3];
        for (int k = 0; k < 3; ++k) off[k] = I[0] * cell[k] + I[1] * cell[3 + k] + I[2] * cell[6 + k];
        for (int64_t i = N * b / T; i < N * (b + 1) / T; ++i) {
          Pt q;
          bool in = true;
          for (int k = 0; k < 3; ++k) {
            q.p[k] = x[3 * i + k] + off[k];
            in = in && q.p[k] >= lo[k] && q.p[k] < hi[k];
          }
          if (!in) continue;
          q.atom = int32_t(i);
          q.S[0] = I[0], q.S[1] = I[1], q.S[2] = I[2];
          out.push_back(q);
        }
      }
    });
    std::vector<Pt> pts;
    {
      size_t n = 0;
      for (auto& v : part) n += v.size();
      pts.reserve(n);
      for (auto& v : part) pts.insert(pts.end(), v.begin(), v.end());
      part.clear();
    }
    lap("images");
    constexpr double kSub = 2.0;
    int nb[3];
    for (int k = 0; k < 3; ++k) {
      const double count = (hi[k] - lo[k]) / (cutoff / kSub);
      nb[k] = count >= 1024 ? 1024 : std::max(1, int(count));
    }
    {
      const double max_bins = 8.0 * double(pts.size()) + 64.0;
      const double total = double(nb[0]) * nb[1] * nb[2];
      if (total > max_bins) {
        const double f = std::cbrt(max_bins / total);
        for (int k = 0; k < 3; ++k) nb[k] = std::max(1, int(nb[k] * f));
      }
    }
    int reach[3];
    for (int k = 0; k < 3; ++k) {
      const double width = (hi[k] - lo[k]) / nb[k];
      reach[k] = std::min(nb[k], std::max(1, int(std::ceil(cutoff / width))));
    }
    auto bin_of = [&](const double* p, int* b) {
      for (int k = 0; k < 3; ++k) {
        int v = int((p[k] - lo[k]) / (hi[k] - lo[k]) * nb[k]);
        b[k] = v < 0 ? 0 : (v >= nb[k] ? nb[k] - 1 : v);
      }
    };
    const int64_t nbins = int64_t(nb[0]) * nb[1] * nb[2];
    std::vector<int64_t> head(nbins + 1, 0);
    std::vector<int64_t> pbin(pts.size());
    par_for(T, [&](int b) {
      for (size_t q = pts.size() * b / T; q < pts.size() * (b + 1) / T; ++q) {
        int bb[3];
        bin_of(pts[q].p, bb);
        pbin[q] = (int64_t(bb[0]) * nb[1] + bb[1]) * nb[2] + bb[2];
      }
    });
    for (size_t q = 0; q < pts.size(); ++q) head[pbin[q] + 1]++;
    for (int64_t k = 0; k < nbins; ++k) head[k + 1] += head[k];
    // points stored in bin order, so a bin row (consecutive bins along the last axis) is one
    // contiguous range of memory
    std::vector<Pt> ptsb(pts.size());
    {
      std::vector<int64_t> cur(head.begin(), head.end() - 1);
      for (size_t q = 0; q < pts.size(); ++q) ptsb[cur[pbin[q]]++] = pts[q];
    }
    pts.clear();
    pts.shrink_to_fit();
    lap("bins");
    // pair search over fixed receiver chunks, claimed dynamically
    const int64_t nchunk = std::min<int64_t>(N, 1024);
    // Per-thread edge buffers (g_nl.tb), padded to separate cache lines and kept across calls
    // (capacity persists). Per-chunk vectors in one array scale badly: their headers share cache
    // lines and every push_back writes one; fresh vectors every call also page-fault on the
    // address-space lock.
    auto& tb = g_nl.tb;
    if (int(tb.size()) < T) tb.resize(T);
    std::vector<std::string> cerr(nchunk);
    std::atomic<int64_t> next{0};
    par_for(T, [&](int tid) {
      TBuf& B = tb[tid];
      B.J.clear();
      B.IE.clear();
      B.V.clear();
      B.R.clear();
      B.ranges.clear();
      for (int64_t chunk; (chunk = next.fetch_add(1)) < nchunk;) {
        const int64_t i0 = N * chunk / nchunk, i1 = N * (chunk + 1) / nchunk;
        const int64_t first = int64_t(B.J.size()), ie0 = int64_t(B.IE.size());
        for (int64_t i = i0; i < i1; ++i) {
          int b[3];
          bin_of(&x[3 * i], b);
          const double xi[3] = {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
          const int c0 = std::max(0, b[2] - reach[2]), c1 = std::min(nb[2] - 1, b[2] + reach[2]);
          for (int da = -reach[0]; da <= reach[0]; ++da)
            for (int db = -reach[1]; db <= reach[1]; ++db) {
              const int ba = b[0] + da, bb = b[1] + db;
              if (ba < 0 || bb < 0 || ba >= nb[0] || bb >= nb[1]) continue;
              const int64_t row = (int64_t(ba) * nb[1] + bb) * nb[2];
              for (int64_t t = head[row + c0]; t < head[row + c1 + 1]; ++t) {
                const Pt& q = ptsb[t];
                const double d0 = q.p[0] - xi[0], d1 = q.p[1] - xi[1], d2s = q.p[2] - xi[2];
                const double d2 = d0 * d0 + d1 * d1 + d2s * d2s;
                if (d2 >= rc2) continue;
                const int64_t j = q.atom;
                if (j == i && q.S[0] == 0 && q.S[1] == 0 && q.S[2] == 0) continue;
                // Exact check of the original displacement only for pairs that are (nearly) on top of
                // each other after wrapping: wrapping moves points by rounding (~1e-15 relative), so a
                // zero original displacement always gives a wrapped distance far below this bound.
                if (d2 < 1e-12 * rc2) {
                  bool coincident = true;
                  for (int k = 0; k < 3; ++k) {
                    int64_t S[3];
                    for (int a = 0; a < 3; ++a) S[a] = int64_t(q.S[a]) - wrap[3 * j + a] + wrap[3 * i + a];
                    const double image = S[0] * cell[k] + S[1] * cell[3 + k] + S[2] * cell[6 + k];
                    coincident = coincident && pos[3 * j + k] - pos[3 * i + k] + image == 0;
                  }
                  if (coincident && cerr[chunk].empty())
                    cerr[chunk] = "neighbour list: coincident atoms " + std::to_string(i) + " and " + std::to_string(j);
                }
                B.J.push_back(int32_t(j));
                // receiver i, sender j: vector x_i - q = -d (the wrapped displacement, float64)
                B.V.push_back(float(-d0));
                B.V.push_back(float(-d1));
                B.V.push_back(float(-d2s));
                B.R.push_back(std::sqrt(d2));
              }
            }
          B.IE.push_back(int64_t(B.J.size()));
        }
        B.ranges.push_back({chunk, first, int64_t(B.J.size()), ie0});
      }
    });
    lap("search");
    auto& loc = g_nl.loc;
    auto& off = g_nl.off;
    loc.assign(nchunk, {0, 0, 0, 0});
    for (int t = 0; t < T; ++t)
      for (auto& r : tb[t].ranges) loc[r[0]] = {t, r[1], r[2], r[3]};
    off.assign(nchunk + 1, 0);
    for (int64_t c = 0; c < nchunk; ++c) {
      if (!cerr[c].empty()) throw std::runtime_error(cerr[c]);
      off[c + 1] = off[c] + (loc[c][2] - loc[c][1]);
    }
    const int64_t E = off[nchunk];
    if (E > std::numeric_limits<int32_t>::max()) throw std::runtime_error("neighbour list: too many edges");
    g_nl.N = N;
    g_nl.E = E;
    lap("index");
    *E_out = E;
  });
}

// Graph arrays (see graph_prep) from the native full list (i, j, S): i ascending, pos[j] - pos[i] +
// S @ cell the pair vector. The list is symmetric, so it is read with receiver = i, sender = j and
// vector pos[i] - pos[j] - S @ cell: the same edge set, already grouped by receiver (no sort).
// Outputs (any host memory, typically pinned): vec [3, E] float32 rows x, y, z (float64, rounded
// once); erow [E] int32, et [E] float32 (spline interval floor(r / h) in [0, n_int - 1] and
// r / h - erow); snd [E] int32; rptr [N + 1]; sedge [E], sptr [N + 1]: edges grouped by sender,
// stable (a counting sort), so every segment sum over them runs in a fixed order.
__attribute__((visibility("default"))) int tmg_graph_prep(
    int64_t N, int64_t E, const double* pos, const double* cell, const int32_t* ii, const int32_t* jj,
    const int32_t* S, double h, int32_t n_int, int32_t n_threads, float* vec, int32_t* erow, float* et,
    int32_t* snd, int32_t* rptr, int32_t* sedge, int32_t* sptr) {
  return guard([&] {
    graph_prep(threads_of(n_threads), N, E, pos, cell, ii, jj, S, h, n_int, vec, erow, et, snd, rptr, sedge, sptr);
  });
}

// The same from the edges of the last tmg_neighbors call (same positions and cell), read straight
// from the search's per-thread buffers. With ``elem`` (a value per atom, e.g. its local element index)
// and ``esp`` non-null, esp[e] = elem[snd[e]] (the Z-path kernels read the sender's element contiguously:
// a scalar load from lsp[snd[e]] on the card is a scattered load, about 15 ns per edge).
__attribute__((visibility("default"))) int tmg_graph_prep_last(
    int64_t N, const double* pos, const double* cell, double h, int32_t n_int, int32_t n_threads, float* vec,
    int32_t* erow, float* et, int32_t* snd, int32_t* rptr, int32_t* sedge, int32_t* sptr, int32_t do_sender,
    int64_t vec_stride, const int32_t* elem, int32_t* esp) {
  return guard([&] {
    NlState& nl = g_nl;  // the calling thread's list; the par_for workers below have their own g_nl
    if (N != nl.N) throw std::runtime_error("graph prep: atom count differs from the last neighbour list");
    const double t0 = now_s();
    const int T = threads_of(n_threads);
    const int64_t E = nl.E, nchunk = int64_t(nl.loc.size());
    std::atomic<int64_t> nx{0};
    par_for(T, [&](int) {
      for (int64_t c; (c = nx.fetch_add(1)) < nchunk;) {
        const TBuf& B = nl.tb[nl.loc[c][0]];
        const int64_t f = nl.loc[c][1], n = nl.loc[c][2] - f, e0 = nl.off[c];
        // the search kept each edge's vector and length (from the wrapped float64 displacement, equal to
        // pos[i] - pos[j] - S @ cell up to the wrap's rounding): no position lookups here
        const float* V = &B.V[3 * f];
        for (int64_t k = 0; k < n; ++k) {
          const int64_t e = e0 + k;
          vec[e] = V[3 * k];
          vec[vec_stride + e] = V[3 * k + 1];
          vec[2 * vec_stride + e] = V[3 * k + 2];
          spline_loc(B.R[f + k], h, n_int, &erow[e], &et[e]);
          snd[e] = B.J[f + k];
          if (esp) esp[e] = elem[B.J[f + k]];
        }
        // receiver CSR for this chunk's receivers (the search recorded each receiver's end)
        const int64_t i0 = N * c / nchunk, i1 = N * (c + 1) / nchunk, ie0 = nl.loc[c][3];
        for (int64_t r = i0; r < i1; ++r) rptr[r] = int32_t(e0 + (r == i0 ? 0 : B.IE[ie0 + r - i0 - 1] - f));
      }
    });
    rptr[N] = int32_t(E);
    if (std::getenv("TM_NL_TIMING")) std::fprintf(stderr, "tmg_graph_prep_last edges %.4f s\n", now_s() - t0);
    if (do_sender) sender_sort(T, N, E, snd, sedge, sptr);
  });
}

// Graph arrays (as tmg_graph_prep) from arbitrary edges: receiver rcv, sender snd (any order) and
// Cartesian shift (float64 [E, 3]) with vector pos[rcv] - pos[snd] + shift. The edges are grouped by
// receiver with a stable counting sort; ``order`` [E] returns the input edge of each output edge.
// ``elem`` / ``esp`` as for tmg_graph_prep_last (both may be null).
__attribute__((visibility("default"))) int tmg_graph_prep_edges(
    int64_t N, int64_t E, const double* pos, const int32_t* rcv, const int32_t* sn, const double* shift,
    double h, int32_t n_int, int32_t n_threads, float* vec, int32_t* erow, float* et, int32_t* snd,
    int32_t* rptr, int32_t* sedge, int32_t* sptr, int32_t* order, int64_t vec_stride, const int32_t* elem,
    int32_t* esp) {
  return guard([&] {
    const int T = threads_of(n_threads);
    for (int64_t e = 0; e < E; ++e)
      if (rcv[e] < 0 || rcv[e] >= N || sn[e] < 0 || sn[e] >= N)
        throw std::runtime_error("graph prep: edge index out of range");
    sender_sort(T, N, E, rcv, order, rptr);
    par_for(T, [&](int b) {
      for (int64_t e = E * b / T; e < E * (b + 1) / T; ++e) {
        const int64_t o = order ? order[e] : e, i = rcv[o], j = sn[o];
        double r2 = 0;
        for (int q = 0; q < 3; ++q) {
          const double v = pos[3 * i + q] - pos[3 * j + q] + shift[3 * o + q];
          r2 += v * v;
          vec[q * vec_stride + e] = float(v);
        }
        spline_loc(std::sqrt(r2), h, n_int, &erow[e], &et[e]);
        snd[e] = int32_t(j);
        if (esp) esp[e] = elem[j];
      }
    });
    sender_sort(T, N, E, snd, sedge, sptr);
  });
}

// Edge vectors and spline locations only, for a topology already grouped by tmg_graph_prep_edges
// (``order``: input edge of each output edge): a Verlet-skin list reused between rebuilds keeps its
// receiver and sender arrays, so only the geometry changes (bitwise what tmg_graph_prep_edges writes).
__attribute__((visibility("default"))) int tmg_graph_vec(int64_t E, const double* pos, const int32_t* rcv,
                                                         const int32_t* sn, const double* shift, const int32_t* order,
                                                         double h, int32_t n_int, int32_t n_threads, float* vec,
                                                         int32_t* erow, float* et, int64_t vec_stride) {
  return guard([&] {
    const int T = threads_of(n_threads);
    par_for(T, [&](int b) {
      for (int64_t e = E * b / T; e < E * (b + 1) / T; ++e) {
        const int64_t o = order ? order[e] : e, i = rcv[o], j = sn[o];
        double r2 = 0;
        for (int q = 0; q < 3; ++q) {
          const double v = pos[3 * i + q] - pos[3 * j + q] + shift[3 * o + q];
          r2 += v * v;
          vec[q * vec_stride + e] = float(v);
        }
        spline_loc(std::sqrt(r2), h, n_int, &erow[e], &et[e]);
      }
    });
  });
}

// Live edges of a stored skin-list topology (grouped earlier by tmg_graph_prep_edges: ``order``,
// receiver CSR ``rptr_f``, sender grouping ``sedge_f``/``sptr_f`` of all E_f edges): edges with
// r < r_cut, in their stored order, with their receiver CSR, senders, sender elements, vectors and
// spline locations, and the sender grouping filtered from the stored one (relative order kept, so it
// equals a stable sort of the live edges). A null ``order`` means rcv, sn and shift are already in
// stored order (sequential reads). Edges at or beyond r_cut contribute exactly zero, so the
// compacted graph gives the same sums with fewer terms. ``live`` is int32 scratch of E_f entries.
// Two phases, because the vector layout's stride is the padded live count: phase 1 marks the live
// edges and writes ``rptr`` and the live count ``e_live``; phase 2 writes everything else.
__attribute__((visibility("default"))) int tmg_graph_live(
    int32_t phase, int64_t N, int64_t E_f, const double* pos, const int32_t* rcv, const int32_t* sn,
    const double* shift, const int32_t* order, const int32_t* rptr_f, const int32_t* sedge_f, const int32_t* sptr_f,
    double h, int32_t n_int, double r_cut, int32_t n_threads, float* vec, int32_t* erow, float* et, int32_t* snd,
    int32_t* rptr, int32_t* sedge, int32_t* sptr, int64_t vec_stride, const int32_t* elem, int32_t* esp,
    int32_t* live, int64_t* e_live) {
  return guard([&] {
    const int T = threads_of(n_threads);
    const double rc2 = r_cut * r_cut;
    if (phase == 2) goto write;
    // pass 1: live flags and counts per receiver
    par_for(T, [&](int b) {
      for (int64_t n = N * b / T; n < N * (b + 1) / T; ++n) {
        int32_t c = 0;
        for (int64_t e = rptr_f[n]; e < rptr_f[n + 1]; ++e) {
          const int64_t o = order ? order[e] : e, i = rcv[o], j = sn[o];
          double r2 = 0;
          for (int q = 0; q < 3; ++q) {
            const double v = pos[3 * i + q] - pos[3 * j + q] + shift[3 * o + q];
            r2 += v * v;
          }
          live[e] = r2 < rc2;
          c += live[e];
        }
        rptr[n + 1] = c;
      }
    });
    rptr[0] = 0;
    for (int64_t n = 0; n < N; ++n) rptr[n + 1] += rptr[n];
    *e_live = rptr[N];
    return;
  write:
    // pass 2: compacted edges in stored order; live[e] becomes the new index (or -1)
    par_for(T, [&](int b) {
      for (int64_t n = N * b / T; n < N * (b + 1) / T; ++n) {
        int32_t k = rptr[n];
        for (int64_t e = rptr_f[n]; e < rptr_f[n + 1]; ++e) {
          if (!live[e]) {
            live[e] = -1;
            continue;
          }
          const int64_t o = order ? order[e] : e, i = rcv[o], j = sn[o];
          double r2 = 0;
          for (int q = 0; q < 3; ++q) {
            const double v = pos[3 * i + q] - pos[3 * j + q] + shift[3 * o + q];
            r2 += v * v;
            vec[q * vec_stride + k] = float(v);
          }
          spline_loc(std::sqrt(r2), h, n_int, &erow[k], &et[k]);
          snd[k] = int32_t(j);
          if (esp) esp[k] = elem[j];
          live[e] = k++;
        }
      }
    });
    // passes 3-4: the stored sender grouping, filtered
    par_for(T, [&](int b) {
      for (int64_t s = N * b / T; s < N * (b + 1) / T; ++s) {
        int32_t c = 0;
        for (int64_t k = sptr_f[s]; k < sptr_f[s + 1]; ++k) c += live[sedge_f[k]] >= 0;
        sptr[s + 1] = c;
      }
    });
    sptr[0] = 0;
    for (int64_t s = 0; s < N; ++s) sptr[s + 1] += sptr[s];
    par_for(T, [&](int b) {
      for (int64_t s = N * b / T; s < N * (b + 1) / T; ++s) {
        int32_t w = sptr[s];
        for (int64_t k = sptr_f[s]; k < sptr_f[s + 1]; ++k) {
          const int32_t ne = live[sedge_f[k]];
          if (ne >= 0) sedge[w++] = ne;
        }
      }
    });
  });
}

// Slot order of the strided R1 hidden-layer backward (gen_conv.strided_slots): dst[16 b + i] =
// src[r_i nb + b] with r_i = 4 (i % 4) + i / 4, for an int32 and a float32 array of 16 nb entries.
__attribute__((visibility("default"))) int tmg_strided_slots(int64_t nb, const int32_t* si, const float* sf,
                                                             int32_t* di, float* df, int32_t n_threads) {
  return guard([&] {
    const int T = threads_of(n_threads);
    par_for(T, [&](int t) {
      for (int64_t b = nb * t / T; b < nb * (t + 1) / T; ++b)
        for (int i = 0; i < 16; ++i) {
          const int64_t src = int64_t(4 * (i % 4) + i / 4) * nb + b;
          di[16 * b + i] = si[src];
          df[16 * b + i] = sf[src];
        }
    });
  });
}

// The sender grouping alone (sedge, sptr from snd), for a graph prep run with do_sender = 0: the
// forward pass needs only the receiver arrays, so the host sorts while the card runs it.
// par_for's persistent workers on (1) or off (0: a new thread per block, as before); returns the previous
// setting (#168). The default is on unless TM_GAUDI_POOL=0. For A/Bs within one process.
__attribute__((visibility("default"))) int tmg_set_thread_pool(int32_t on) {
  const int prev = pool_on() ? 1 : 0;
  g_pool_on.store(on ? 1 : 0, std::memory_order_relaxed);
  return prev;
}

__attribute__((visibility("default"))) int tmg_sender_sort(int64_t N, int64_t E, const int32_t* snd, int32_t* sedge,
                                                           int32_t* sptr, int32_t n_threads) {
  return guard([&] { sender_sort(threads_of(n_threads), N, E, snd, sedge, sptr); });
}

// Copies queued on the stream without waiting (pinned host memory, which must stay valid until the
// stream reaches them; tmg_sync waits).
__attribute__((visibility("default"))) int tmg_h2d_async(const void* pinned, uint64_t dev, uint64_t bytes) {
  return guard([&] {
    g_dev->h2d(pinned, dev, bytes);
    rec_copy(1, 0, uint64_t(pinned), dev, bytes);
  });
}

__attribute__((visibility("default"))) int tmg_d2h_async(uint64_t dev, void* pinned, uint64_t bytes) {
  return guard([&] {
    g_dev->d2h(dev, pinned, bytes);
    rec_copy(2, 0, dev, uint64_t(pinned), bytes);
  });
}

// Streams: 0 is the device's stream; 1.. are created on first use. Events order work across them
// (record on one stream, wait on another); recipes on different streams may run concurrently
// (each recipe has its own workspace, but one recipe must not run on two streams at once).
std::vector<synStreamHandle> g_streams;
std::vector<synEventHandle> g_events;

synStreamHandle stream_of(uint32_t s) {
  if (s == 0) return g_dev->stream;
  while (g_streams.size() < s) {
    synStreamHandle h;
    SYN(synStreamCreateGeneric(&h, g_dev->id, 0));
    g_streams.push_back(h);
  }
  return g_streams[s - 1];
}

// The optional HCCL halo uses the same stream as the pack and scatter kernels (#433).
__attribute__((visibility("default"))) synStreamHandle tmg_compute_stream() { return stream_of(0); }

// Command recording (experiment): while g_rec is set, every queued launch, copy, event record and
// wait is appended to g_cmds with its bound tensor infos, so tmg_replay can issue the same step
// again from C without Python or name lookups (the CUDA-graph analogue). Host pointers and device
// addresses are replayed as recorded, so the caller must keep them valid and stable.
struct Cmd {
  int kind = 0;  // 0 launch, 1 h2d, 2 d2h, 3 record, 4 wait, 5 sync, 6 fused recipe (tmg_plan_fuse)
  Node* n = nullptr;
  std::shared_ptr<Recipe> rec;                       // kind 6
  std::shared_ptr<std::vector<std::string>> names;   // kind 6: tensor names the infos point at
  std::vector<synLaunchTensorInfoExt> info;
  uint32_t stream = 0, ev = 0;
  uint64_t src = 0, dst = 0, bytes = 0;
};
// recording is per thread (pipelined models record and replay on their own threads)
thread_local bool g_rec = false;
thread_local std::vector<Cmd> g_cmds;
std::vector<std::shared_ptr<Graph>> g_fused_graphs;  // graphs of fused recipes (released at shutdown)
std::vector<std::vector<Cmd>*> g_plans;

__attribute__((visibility("default"))) int tmg_launch_on(void* h, const uint64_t* addrs, uint32_t stream) {
  return guard([&] {
    Node* n = static_cast<Node*>(h);
    std::vector<std::pair<std::string, uint64_t>> b;
    for (size_t i = 0; i < n->names.size(); ++i) b.push_back({n->names[i], addrs[i]});
    auto info = n->recipe->bind(b);
    for (size_t i = 0; i < info.size(); ++i) info[i].tensorName = n->names[i].c_str();
    n->recipe->launch(info, stream_of(stream));
    if (g_rec) {
      Cmd c;
      c.kind = 0;
      c.n = n;
      c.info = info;
      c.stream = stream;
      g_cmds.push_back(std::move(c));
    }
  });
}

__attribute__((visibility("default"))) void tmg_rec_start() {
  g_rec = true;
  g_cmds.clear();
}

// Stop recording; returns a plan handle (or null if nothing was recorded).
__attribute__((visibility("default"))) void* tmg_rec_stop() {
  g_rec = false;
  if (g_cmds.empty()) return nullptr;
  auto* p = new std::vector<Cmd>(std::move(g_cmds));
  g_cmds.clear();
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    g_plans.push_back(p);
  }
  return p;
}

__attribute__((visibility("default"))) void tmg_plan_free(void* plan) {
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    for (auto& p : g_plans)
      if (p == plan) p = nullptr;
  }
  delete static_cast<std::vector<Cmd>*>(plan);
}

__attribute__((visibility("default"))) uint64_t tmg_plan_size(void* plan) {
  return plan ? static_cast<std::vector<Cmd>*>(plan)->size() : 0;
}

// flags bit 0: skip the recorded synchronisations (timing only: host buffers are then read late).
__attribute__((visibility("default"))) int tmg_replay_ex(void* plan, uint32_t flags) {
  return guard([&] {
    for (const Cmd& c : *static_cast<std::vector<Cmd>*>(plan)) {
      if ((flags & 1) && c.kind == 5) continue;
      switch (c.kind) {
        case 0: c.n->recipe->launch(c.info, stream_of(c.stream)); break;
        case 6: c.rec->launch(c.info, stream_of(c.stream)); break;
        case 1: SYN(synMemCopyAsync(stream_of(c.stream), c.src, c.bytes, c.dst, HOST_TO_DRAM)); break;
        case 2: SYN(synMemCopyAsync(stream_of(c.stream), c.src, c.bytes, c.dst, DRAM_TO_HOST)); break;
        case 3: SYN(synEventRecord(g_events[c.ev], stream_of(c.stream))); break;
        case 4: SYN(synStreamWaitEvent(stream_of(c.stream), g_events[c.ev], 0)); break;
        case 5:
          g_dev->sync();
          for (auto s : g_streams) SYN(synStreamSynchronize(s));
          break;
      }
    }
  });
}

__attribute__((visibility("default"))) int tmg_replay(void* plan) { return tmg_replay_ex(plan, 0); }

// Plan surgery for greedy fusion: the commands [i0, i1) of a plan as a new plan, and the concatenation
// of plans (each copied).
__attribute__((visibility("default"))) void* tmg_plan_slice(void* plan, uint64_t i0, uint64_t i1) {
  const auto& c = *static_cast<std::vector<Cmd>*>(plan);
  i1 = std::min<uint64_t>(i1, c.size());
  auto* p = new std::vector<Cmd>(c.begin() + std::min(i0, i1), c.begin() + i1);
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    g_plans.push_back(p);
  }
  return p;
}

__attribute__((visibility("default"))) void* tmg_plan_concat(void* const* plans, uint64_t n) {
  auto* p = new std::vector<Cmd>();
  for (uint64_t i = 0; i < n; ++i) {
    const auto& c = *static_cast<std::vector<Cmd>*>(plans[i]);
    p->insert(p->end(), c.begin(), c.end());
  }
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    g_plans.push_back(p);
  }
  return p;
}

// Kind of command i (0 launch, 1 h2d, 2 d2h, 3 record, 4 wait, 5 sync, 6 fused recipe; -1 past the end).
// An address-free fingerprint of a plan: command kinds, copy sizes and streams, and each launch's nodes
// (GUID, parameters, tensor indices) and tensor shapes. Plans recorded in different processes for the same
// step have the same fingerprint (used to remember how a plan was fused, runtime.plan_fuse_greedy).
__attribute__((visibility("default"))) uint64_t tmg_plan_hash(void* plan) {
  const auto& cmds = *static_cast<std::vector<Cmd>*>(plan);
  std::string s;
  for (const auto& c : cmds) {
    s += "|" + std::to_string(c.kind) + "," + std::to_string(c.stream) + "," + std::to_string(c.bytes);
    if (c.kind != 0 || !c.n || !c.n->graph) continue;
    for (const auto& sn : c.n->graph->subs) {
      s += ";" + sn.guid + ":";
      sig_add(s, sn.params.data(), sn.params.size());
      s += ":";
      sig_add(s, sn.in.data(), sn.in.size());
      s += ":";
      sig_add(s, sn.out.data(), sn.out.size());
    }
    for (const auto& t : c.n->graph->tdesc) {
      s += "/" + std::to_string(int(t.dt));
      sig_add(s, t.sizes.data(), t.sizes.size());
    }
  }
  return fnv1a(s);
}

__attribute__((visibility("default"))) int tmg_plan_kind(void* plan, uint64_t i) {
  const auto& c = *static_cast<std::vector<Cmd>*>(plan);
  return i < c.size() ? c[i].kind : -1;
}

// One recipe for a recorded plan (docs/workflow/gaudi-ideas.md, H3): every launch's nodes rebuilt in
// one graph, in recorded order (control dependencies from each launch's nodes to the next one's),
// tensors bound to their recorded addresses through one persistent section per buffer (views at
// offsets), uploads moved before the recipe and downloads after it when no launch in between
// touches their memory. Returns a new plan [uploads, recipe, downloads], or null (tmg_error says
// why) if the plan has events or a copy that cannot move. ``n_fused`` returns the launches fused.
__attribute__((visibility("default"))) void* tmg_plan_fuse(void* plan_h, uint64_t* n_fused) {
  std::vector<Cmd>* out = nullptr;
  if (guard([&] {
        const auto& cmds = *static_cast<std::vector<Cmd>*>(plan_h);
        struct Use {
          uint64_t addr, bytes;
          std::vector<uint64_t> sizes;
          synDataType dt;
          bool write;
        };
        auto esize = [](synDataType dt) { return dt == syn_type_bf16 || dt == syn_type_fp16 ? 2u : 4u; };
        // tensor uses of each launch
        std::vector<std::vector<Use>> uses;
        std::vector<size_t> launch_at;
        for (size_t ci = 0; ci < cmds.size(); ++ci) {
          const Cmd& c = cmds[ci];
          if (c.kind == 3 || c.kind == 4) throw std::runtime_error("plan has events (stream 1)");
          if (c.kind != 0) continue;
          const Graph& g = *c.n->graph;
          if (g.subs.empty()) throw std::runtime_error("launch without a recorded graph");
          std::vector<Use> u;
          for (size_t t = 0; t < g.tdesc.size(); ++t) {
            uint64_t addr = 0;
            for (const auto& inf : c.info)
              if (g.tdesc[t].name == inf.tensorName) addr = inf.pTensorAddress;
            if (!addr) throw std::runtime_error("tensor " + g.tdesc[t].name + " not bound");
            uint64_t b = esize(g.tdesc[t].dt);
            for (auto d : g.tdesc[t].sizes) b *= d;
            bool w = false;
            for (const auto& sn : g.subs)
              for (int o : sn.out) w |= o == int(t);
            u.push_back({addr, b, g.tdesc[t].sizes, g.tdesc[t].dt, w});
          }
          uses.push_back(std::move(u));
          launch_at.push_back(ci);
        }
        if (uses.empty()) throw std::runtime_error("no launches");
        auto overlaps = [](uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) { return a0 < b1 && b0 < a1; };
        // copies: uploads move to the front (no earlier launch may touch their memory), downloads to the
        // back (no later launch may write their memory)
        std::vector<Cmd> pre, post;
        size_t li = 0;
        for (size_t ci = 0; ci < cmds.size(); ++ci) {
          const Cmd& c = cmds[ci];
          if (c.kind == 0) {
            ++li;
            continue;
          }
          if (c.kind == 5) continue;
          if (c.kind == 1) {
            for (size_t k = 0; k < li; ++k)
              for (const auto& u : uses[k])
                if (overlaps(c.dst, c.dst + c.bytes, u.addr, u.addr + u.bytes))
                  throw std::runtime_error("an upload overwrites memory an earlier launch uses");
            pre.push_back(c);
          } else if (c.kind == 2) {
            for (size_t k = li; k < uses.size(); ++k)
              for (const auto& u : uses[k])
                if (u.write && overlaps(c.src, c.src + c.bytes, u.addr, u.addr + u.bytes))
                  throw std::runtime_error("a download reads memory a later launch writes");
            post.push_back(c);
          }
        }
        // buffers: union of overlapping address ranges, one persistent section each
        std::vector<std::pair<uint64_t, uint64_t>> iv;
        for (const auto& u : uses)
          for (const auto& x : u) iv.push_back({x.addr, x.addr + x.bytes});
        std::sort(iv.begin(), iv.end());
        std::vector<std::pair<uint64_t, uint64_t>> bufs;
        for (const auto& r : iv) {
          if (!bufs.empty() && r.first < bufs.back().second)
            bufs.back().second = std::max(bufs.back().second, r.second);
          else
            bufs.push_back(r);
        }
        auto buf_of = [&](uint64_t a) {
          auto it = std::upper_bound(bufs.begin(), bufs.end(), std::make_pair(a, ~uint64_t(0)));
          return size_t(it - bufs.begin() - 1);
        };
        // buffers numbered by first use, not by address: the graph (and its recipe-cache key below) is then
        // the same in every process that records the same plan, wherever the allocator put the buffers
        std::vector<int> canon(bufs.size(), -1);
        std::vector<size_t> order;
        for (const auto& u : uses)
          for (const auto& x : u) {
            const size_t b = buf_of(x.addr);
            if (canon[b] < 0) {
              canon[b] = int(order.size());
              order.push_back(b);
            }
          }
        // recipe-cache key: buffer sizes, then per launch its nodes (GUID, parameters incl. the kernel
        // variant and scalars, tensor indices) and tensor uses (buffer, offset in it, type, shape, write)
        std::string sig = "fused";
        for (size_t b : order) sig += "|" + std::to_string(bufs[b].second - bufs[b].first);
        for (size_t k = 0; k < uses.size(); ++k) {
          const Graph& g = *cmds[launch_at[k]].n->graph;
          sig += "|L";
          for (const auto& sn : g.subs) {
            sig += ";" + sn.guid + ":";
            sig_add(sig, sn.params.data(), sn.params.size());
            sig += ":";
            sig_add(sig, sn.in.data(), sn.in.size());
            sig += ":";
            sig_add(sig, sn.out.data(), sn.out.size());
          }
          for (const auto& x : uses[k]) {
            const size_t b = buf_of(x.addr);
            sig += "/" + std::to_string(canon[b]) + "," + std::to_string(x.addr - bufs[b].first) + "," +
                   std::to_string(int(x.dt)) + "," + std::to_string(int(x.write));
            sig_add(sig, x.sizes.data(), x.sizes.size());
          }
        }
        // a cached recipe needs only the tensor names and addresses: the same walk below without Synapse calls
        std::shared_ptr<Recipe> rec = rcache_load(sig, true);
        const bool dry = rec != nullptr;
        auto G = dry ? nullptr : std::make_shared<Graph>();
        std::vector<synSectionHandle> secs(bufs.size());
        if (!dry)
          for (size_t b : order) {
            SYN(synSectionCreate(&secs[b], 0, G->g));
            SYN(synSectionSetPersistent(secs[b], true));
            G->sections.push_back(secs[b]);
          }
        // one tensor per distinct (address, shape, type)
        auto names = std::make_shared<std::vector<std::string>>();
        std::vector<uint64_t> taddr;
        std::vector<synTensor> tens;
        std::vector<std::tuple<uint64_t, std::vector<uint64_t>, synDataType>> keys;
        // a graph tensor has one producer, so every write gets a new tensor over the same memory (reads take
        // the latest one); the control dependencies keep the recorded order
        std::vector<bool> produced;
        std::vector<uint64_t> tbytes;
        int n_reshape = 0;
        std::function<synTensor(const Use&, bool)> tensor_of = [&](const Use& u, bool write) -> synTensor {
          for (size_t k = keys.size(); k-- > 0;)
            if (std::get<0>(keys[k]) == u.addr && std::get<1>(keys[k]) == u.sizes && std::get<2>(keys[k]) == u.dt) {
              if (!write || !produced[k]) {
                if (write) produced[k] = true;
                return tens[k];
              }
              break;
            }
          if (!write) {
            // a read of memory written earlier in another shape: a logical reshape gives the data edge
            // Synapse's coherence check wants (control dependencies do not count there)
            for (size_t k = keys.size(); k-- > 0;) {
              if (!produced[k]) continue;
              const uint64_t a0 = taddr[k], a1 = a0 + tbytes[k];
              if (!(u.addr < a1 && a0 < u.addr + u.bytes)) continue;
              if (a0 != u.addr || tbytes[k] != u.bytes || std::get<2>(keys[k]) != u.dt) break;  // partial: no edge
              const synTensor src = tens[k];
              Use w = u;
              w.write = true;
              const synTensor dst = tensor_of(w, true);
              synNodeId id = 0;
              const std::string name = "reshape_" + std::to_string(n_reshape++);
              synTensor in[1] = {src}, outv[1] = {dst};
              if (!dry)
                SYN(synNodeCreateWithId(G->g, in, outv, 1, 1, nullptr, 0, "reshape", name.c_str(), &id, nullptr,
                                        nullptr));
              return dst;
            }
          }
          produced.push_back(write);
          tbytes.push_back(u.bytes);
          names->push_back("t" + std::to_string(keys.size()));
          synTensor t = nullptr;
          if (!dry) {
            SYN(synTensorHandleCreate(&t, G->g, DATA_TENSOR, names->back().c_str()));
            const size_t b = buf_of(u.addr);
            SYN(synTensorAssignToSection(t, secs[b], u.addr - bufs[b].first));
            synTensorGeometry geo{};
            geo.dims = uint32_t(u.sizes.size());
            for (size_t i = 0; i < u.sizes.size(); ++i) geo.sizes[i] = u.sizes[i];
            SYN(synTensorSetGeometry(t, &geo, synGeometrySizes));
            synTensorDeviceFullLayout lay{};
            lay.deviceDataType = u.dt;
            SYN(synTensorSetDeviceFullLayout(t, &lay));
            G->tensors.push_back(t);
          }
          keys.emplace_back(u.addr, u.sizes, u.dt);
          tens.push_back(t);
          taddr.push_back(u.addr);
          return t;
        };
        std::vector<synNodeId> prev;
        int nn = 0;
        for (size_t k = 0; k < uses.size(); ++k) {
          const Graph& g = *cmds[launch_at[k]].n->graph;
          std::vector<synNodeId> cur;
          for (const auto& sn : g.subs) {
            std::vector<synTensor> in, outv;
            for (int i : sn.in) in.push_back(tensor_of(uses[k][i], false));
            for (int o : sn.out) outv.push_back(tensor_of(uses[k][o], true));
            synNodeId id = 0;
            const std::string name = sn.name + "_" + std::to_string(nn++);
            if (dry) continue;
            SYN(synNodeCreateWithId(G->g, in.data(), outv.data(), uint32_t(in.size()), uint32_t(outv.size()),
                                    sn.params.empty() ? nullptr : sn.params.data(), uint32_t(sn.params.size()),
                                    sn.guid.c_str(), name.c_str(), &id, nullptr, nullptr));
            Graph::pin_builtin(G->g, id, sn.guid);
            // every node after the previous one: Synapse's coherence check wants all nodes that touch one
            // section connected, and buffers viewed whole by one launch and in parts by another share a
            // section (this gives up the MME/TPC overlap inside tmg_group recipes)
            if (!prev.empty()) SYN(synNodeDependencySet(G->g, prev.data(), &id, uint32_t(prev.size()), 1));
            prev = {id};
            cur.push_back(id);
          }
        }
        if (!dry) {
          t_pending_write.clear();
          rec = make_recipe(*G, "tm_fused", sig, true);
          if (!t_pending_write.empty()) g_rc_writer.push(rec->r, t_pending_write, rec);
        }
        std::vector<const char*> nm;
        for (auto& x : *names) nm.push_back(x.c_str());
        std::vector<uint64_t> ids(nm.size());
        SYN(synTensorRetrieveIds(rec->r, nm.data(), ids.data(), uint32_t(nm.size())));
        Cmd f;
        f.kind = 6;
        f.rec = rec;
        f.names = names;
        f.stream = 0;
        for (size_t i = 0; i < nm.size(); ++i) {
          synLaunchTensorInfoExt inf{};
          inf.tensorName = (*names)[i].c_str();
          inf.pTensorAddress = taddr[i];
          inf.tensorType = DATA_TENSOR;
          inf.tensorId = ids[i];
          f.info.push_back(inf);
        }
        out = new std::vector<Cmd>();
        for (auto& c : pre) out->push_back(c);
        out->push_back(std::move(f));
        for (auto& c : post) out->push_back(c);
        if (G) g_fused_graphs.push_back(G);
        *n_fused = uses.size();
      })) {
    delete out;
    return nullptr;
  }
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    g_plans.push_back(out);
  }
  return out;
}

void rec_copy(int kind, uint32_t stream, uint64_t src, uint64_t dst, uint64_t bytes) {
  if (!g_rec) return;
  Cmd c;
  c.kind = kind;
  c.stream = stream;
  c.src = src;
  c.dst = dst;
  c.bytes = bytes;
  g_cmds.push_back(std::move(c));
}

thread_local uint64_t g_rec_bad = 0;
void rec_bad() {
  if (g_rec) ++g_rec_bad;
}
__attribute__((visibility("default"))) uint64_t tmg_rec_bad() { return g_rec_bad; }

void rec_event(int kind, uint32_t stream, uint32_t ev) {
  if (!g_rec) return;
  Cmd c;
  c.kind = kind;
  c.stream = stream;
  c.ev = ev;
  g_cmds.push_back(std::move(c));
}

__attribute__((visibility("default"))) int tmg_launch(void* h, const uint64_t* addrs) {
  return tmg_launch_on(h, addrs, 0);
}

// Record event ``ev`` (created on first use) on ``stream``; make ``stream`` wait for event ``ev``.
// Queued copy on stream ``stream`` (pinned host memory; see tmg_h2d_async).
__attribute__((visibility("default"))) int tmg_h2d_on(const void* pinned, uint64_t dev, uint64_t bytes, uint32_t stream) {
  return guard([&] {
    SYN(synMemCopyAsync(stream_of(stream), uint64_t(pinned), bytes, dev, HOST_TO_DRAM));
    rec_copy(1, stream, uint64_t(pinned), dev, bytes);
  });
}

__attribute__((visibility("default"))) int tmg_record(uint32_t ev, uint32_t stream) {
  return guard([&] {
    while (g_events.size() <= ev) {
      synEventHandle e;
      SYN(synEventCreate(&e, g_dev->id, 0));
      g_events.push_back(e);
    }
    SYN(synEventRecord(g_events[ev], stream_of(stream)));
    rec_event(3, stream, ev);
  });
}

__attribute__((visibility("default"))) int tmg_wait(uint32_t stream, uint32_t ev) {
  return guard([&] {
    if (ev >= g_events.size()) throw std::runtime_error("tmg_wait: event never recorded");
    SYN(synStreamWaitEvent(stream_of(stream), g_events[ev], 0));
    rec_event(4, stream, ev);
  });
}

__attribute__((visibility("default"))) int tmg_sync_all() {
  return guard([&] {
    rec_event(5, 0, 0);
    g_dev->sync();
    for (auto s : g_streams) SYN(synStreamSynchronize(s));
  });
}

__attribute__((visibility("default"))) void tmg_node_free(void* h) {
  g_rc_writer.drain();
  {
    std::lock_guard<std::mutex> l(g_reg_m);
    for (auto& p : g_nodes) if (p == h) p = nullptr;
  }
  delete static_cast<Node*>(h);
}

// Recipes, staging memory and the device, in that order; call before the process exits (the Python
// runtime registers it with atexit). Releasing the device from static destructors can hang.
// Read the recipe files in ``paths`` (newline-separated) on a background thread, so that a later rcache_load of
// the same recipes takes the handles instead of reading the files (#166). Files already read or in flight, and
// files that do not exist, are skipped.
__attribute__((visibility("default"))) int tmg_rcache_prefetch(const char* paths) {
  return guard([&] {
    if (g_rcache.empty() || !paths) return;
    std::vector<std::string> todo;
    std::lock_guard<std::mutex> lk(g_pf_m);
    if (g_pf_closed) return;  // a late caller (Python prefetch thread) after shutdown
    {
      std::string all(paths);
      size_t at = 0;
      while (at < all.size()) {
        size_t nl = all.find('\n', at);
        std::string p = all.substr(at, nl == std::string::npos ? std::string::npos : nl - at);
        at = nl == std::string::npos ? all.size() : nl + 1;
        if (p.empty() || g_pf_ready.count(p) || g_pf_pending.count(p) || access(p.c_str(), R_OK) != 0) continue;
        g_pf_pending.insert(p);
        todo.push_back(p);
      }
    }
    if (todo.empty()) return;
    g_pf_threads.emplace_back([todo] {
      for (const auto& p : todo) {
        synRecipeHandle h = nullptr;
        if (synRecipeDeSerialize(&h, p.c_str()) != synSuccess) h = nullptr;
        std::lock_guard<std::mutex> lk(g_pf_m);
        g_pf_ready[p] = h;
        g_pf_pending.erase(p);
        g_pf_cv.notify_all();
      }
    });
  });
}

// Recipe files still being read by prefetch threads (0 when every prefetch so far has landed).
__attribute__((visibility("default"))) uint64_t tmg_rcache_pending() {
  std::lock_guard<std::mutex> lk(g_pf_m);
  return g_pf_pending.size();
}

// The cache file of the recipe the last rcache lookup asked for ("" if none).
__attribute__((visibility("default"))) const char* tmg_last_rcache_path() { return g_last_rc_path.c_str(); }

__attribute__((visibility("default"))) int tmg_shutdown() {
  return guard([&] {
    g_rc_writer.drain();  // queued recipe files refer to live recipes
    g_rc_writer.join();
    std::vector<std::thread> pf;
    {
      std::lock_guard<std::mutex> lk(g_pf_m);
      g_pf_closed = true;
      pf.swap(g_pf_threads);
    }
    for (auto& t : pf)
      if (t.joinable()) t.join();
    for (auto& kv : g_pf_ready)
      if (kv.second) synRecipeDestroy(kv.second);
    g_pf_ready.clear();
    for (auto* p : g_plans) delete p;  // plans point at nodes and hold fused recipes
    g_plans.clear();
    g_fused_graphs.clear();
    g_cmds.clear();
    g_rec = false;
    for (auto* p : g_nodes) delete p;
    g_nodes.clear();
    for (auto e : g_events) synEventDestroy(e);
    g_events.clear();
    for (auto st : g_streams) synStreamDestroy(st);
    g_streams.clear();
    for (auto* p : g_pinned) if (p) synHostFree(g_dev->id, p, 0);
    g_pinned.clear();
    if (g_stage) synHostFree(g_dev->id, g_stage, 0);
    g_stage = nullptr;
    g_stage_bytes = 0;
    g_dev.reset();
  });
}

}  // extern "C"

namespace {
// FNV-1a of a file's bytes ("" if it cannot be read)
std::string file_hash(const std::string& path) {
  FILE* f = path.empty() ? nullptr : std::fopen(path.c_str(), "rb");
  if (!f) return "";
  uint64_t h = 1469598103934665603ull;
  unsigned char buf[1 << 16];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0)
    for (size_t i = 0; i < n; ++i) {
      h ^= buf[i];
      h *= 1099511628211ull;
    }
  std::fclose(f);
  char hex[17];
  std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)h);
  return hex;
}

std::string rcache_path(const std::string& sig) {
  // initialised once, thread-safely (a static local's initialiser): two threads' first lookups raced on it (#405)
  static const std::string version = [] {
    std::string version;
    char v[256] = {0};
    if (synDriverGetVersion(v, sizeof(v)) == synSuccess) version = v;
    // the key holds the values of the glue library's parameters (glue.cpp, BenchParams), not their meaning, and a
    // stale recipe would run the old kernel binding: the bytes of the glue library and of this runtime salt every
    // key, so any rebuild that changes either starts a new cache (#152). The fixed tag is for format changes.
    Dl_info self{};
    const std::string rt_path = dladdr(reinterpret_cast<void*>(&file_hash), &self) && self.dli_fname ? self.dli_fname : "";
    version += "|tmg-rcache-3|glue:" + file_hash(g_glue_path) + "|rt:" + file_hash(rt_path);
    return version;
  }();
  char hex[17];
  std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)fnv1a(version + "|" + sig));
  return g_rcache + "/" + hex + ".recipe";
}

std::unique_ptr<Recipe> rcache_load(const std::string& sig, bool cache_failures) {
  if (g_rcache.empty()) return nullptr;
  const std::string path = rcache_path(sig);
  g_last_rc_path = path;
  {
    std::unique_lock<std::mutex> lk(g_pf_m);
    g_pf_cv.wait(lk, [&] { return !g_pf_pending.count(path); });
    auto it = g_pf_ready.find(path);
    if (it != g_pf_ready.end()) {
      synRecipeHandle h = it->second;
      g_pf_ready.erase(it);
      if (h) {
        ++g_rc_hits;
        return std::make_unique<Recipe>(*g_dev, h);
      }
    }
  }
  if (FILE* f = std::fopen(path.c_str(), "rb")) {
    std::fclose(f);
    const double t0 = now_s();
    synRecipeHandle h = nullptr;
    if (synRecipeDeSerialize(&h, path.c_str()) == synSuccess && h) {
      g_rc_load_s += now_s() - t0;
      ++g_rc_hits;
      return std::make_unique<Recipe>(*g_dev, h);
    }
  }
  // compile failures of fused plans are cached too (a ".fail" file holding the message): the greedy fusion
  // probes runs that Synapse rejects, and each rejection costs a compile attempt
  if (cache_failures)
    if (FILE* f = std::fopen((path + ".fail").c_str(), "rb")) {
      char msg[512] = {0};
      const size_t n = std::fread(msg, 1, sizeof(msg) - 1, f);
      std::fclose(f);
      ++g_rc_hits;
      throw std::runtime_error("cached compile failure: " + std::string(msg, n));
    }
  return nullptr;
}

std::unique_ptr<Recipe> make_recipe(Graph& g, const std::string& name, const std::string& sig, bool cache_failures) {
  if (g_rcache.empty()) {
    const double t0 = now_s();
    auto r = std::make_unique<Recipe>(*g_dev, g, name);
    g_rc_compile_s += now_s() - t0;
    return r;
  }
  static const bool log = [] {
    const char* v = std::getenv("TM_GAUDI_RCACHE_LOG");  // debugging: cache file, recipe name and key
    return v && *v && std::string(v) != "0";
  }();
  if (log) std::fprintf(stderr, "rcache %s %s %.200s\n", rcache_path(sig).c_str(), name.c_str(), sig.c_str());
  if (auto r = rcache_load(sig, cache_failures)) return r;
  const std::string path = rcache_path(sig), fail = path + ".fail";
  const double t0 = now_s();
  std::unique_ptr<Recipe> r;
  try {
    r = std::make_unique<Recipe>(*g_dev, g, name);
  } catch (const std::exception& e) {
    g_rc_compile_s += now_s() - t0;
    ++g_rc_miss;
    if (cache_failures) {
      const std::string tmp = fail + ".tmp" + std::to_string(::getpid());
      if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
        std::fputs(e.what(), f);
        std::fclose(f);
        std::rename(tmp.c_str(), fail.c_str());
      }
    }
    throw;
  }
  g_rc_compile_s += now_s() - t0;
  ++g_rc_miss;
  if (cache_failures)
    t_pending_write = path;  // the caller pushes it with a shared reference (see tmg_plan_fuse)
  else
    g_rc_writer.push(r->r, path);
  return r;
}
}  // namespace
