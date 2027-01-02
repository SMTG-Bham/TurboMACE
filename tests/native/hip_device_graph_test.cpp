// Execute generated index kernels serially using the native host builder as
// the oracle. The sort and scan API stand-ins exercise both double-buffer
// outcomes. Actual hipCUB stability and stream ordering need AMD hardware.
#include "hip_buffer.hpp"
#include "hip_device_graph.hpp"
#include "turbomace/engine.hpp"
#include "turbomace/env.hpp"
#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>
#include <utility>

using std::max;
using std::min;
using turbomace::env_int;
using turbomace::hip_detail::DeviceGraphPolicy;
using turbomace::hip_detail::verify_device_graph;
template <typename T> using DBuf = turbomace::hip_detail::DeviceBuffer<T>;

#define CK(expr) assert((expr) == hipSuccess)
#define __global__
struct Id { int x; };
Id blockIdx{0}, blockDim{256}, threadIdx{0};
int nblocks(int64_t n, int size) { return int((n + size - 1) / size); }
void atomicOr(int* p, int x) { *p |= x; }
void atomicAdd(int* p, int x) { *p += x; }
hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, int, hipStream_t) {
  std::memcpy(dst, src, bytes);
  return hipSuccess;
}
bool env_on_prefix(const char* key) { return !std::getenv(key); }
bool use_scratch_side = false;

namespace hipcub {
template <typename T> struct DoubleBuffer {
  T *a, *b;
  DoubleBuffer(T* x, T* y) : a(x), b(y) {}
  T* Current() const { return a; }
};
struct DeviceRadixSort {
  static int SortPairs(void* tmp, size_t& bytes, const int32_t* key, int32_t* dest, const int32_t* val,
                       int32_t* perm, int n, int begin, int end, hipStream_t) {
    if (!tmp) { bytes = 96; return hipSuccess; }
    assert(begin == 0 && end > 0 && end <= 31);
    std::vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    for (int i : ids) assert(key[i] >= 0 && key[i] < (int64_t(1) << end));
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return key[a] < key[b]; });
    for (int i = 0; i < n; ++i) {
      dest[i] = key[ids[i]];
      perm[i] = val[ids[i]];
    }
    return hipSuccess;
  }
  static int SortPairs(void* tmp, size_t& bytes, DoubleBuffer<int32_t>& key, DoubleBuffer<int32_t>& val,
                       int n, int begin, int end, hipStream_t st) {
    CK(SortPairs(tmp, bytes, key.a, key.b, val.a, val.b, n, begin, end, st));
    if (tmp && use_scratch_side) {
      std::copy_n(key.b, n, key.a);
      std::copy_n(val.b, n, val.a);
    } else if (tmp) {
      std::swap(key.a, key.b);
      std::swap(val.a, val.b);
    }
    return hipSuccess;
  }
};
struct DeviceScan {
  static int ExclusiveSum(void* tmp, size_t& bytes, int32_t* counts, int64_t* ptr, int k, hipStream_t) {
    if (!tmp) { bytes = 48; return hipSuccess; }
    std::exclusive_scan(counts, counts + k, ptr, int64_t(0));
    return hipSuccess;
  }
};
}  // namespace hipcub

#include "generated-device-graph.hpp"

void test_lists(int n, int m, int systems, int species_count, int width) {
  HipNativeEngineImpl e;
  e.n_elements = species_count;
  auto& g = e.g;
  g.N = n;
  g.E = m;
  g.S = systems;
  std::vector<int32_t> sp(n), sy(n), sn(m), rc(m), sh(3 * m);
  std::mt19937 rng(42);
  for (int i = 0; i < n; ++i) {
    sp[i] = (i % 3) ? species_count - 1 : 0;
    sy[i] = i % std::min(3, systems);
  }
  for (int i = 0; i < m; ++i) {
    rc[i] = (i % 4) ? n - 1 : int(rng() % n);
    do { sn[i] = int(rng() % n); } while (sy[sn[i]] != sy[rc[i]]);
    sh[3 * i] = i % 3 - 1;
  }
  if (width == 1) sh.back() = -127;
  if (width == 2) sh.back() = 128;
  auto build = [&] { return build_graph_device(e, n, m, systems, sp.data(), sy.data(), sn.data(),
                                               rc.data(), sh.data()); };
  auto reject = [&](int32_t& value, int32_t invalid) {
    const int32_t saved = std::exchange(value, invalid);
    assert(!build());
    value = saved;
  };
  reject(sp.front(), -1);
  reject(sy.front(), systems);
  reject(sn.front(), n);
  reject(rc.front(), -1);
  if (systems > 1) reject(sn.front(), (rc.front() + 1) % 3);
  assert(build() && g.shift_width == width);
  assert(!g.has_transpose && !g.has_sys_edges);
  ensure_transpose(e);
  ensure_sys_edges(e);
  assert(g.has_transpose && g.has_sys_edges);
  assert(g.hip_sort_bytes == 96);
  assert(g.hip_scan_bytes == (env_on_prefix("TM_SORTED_OFFSETS") ? 0u : 48u));
  turbomace::build_graph_host(e.hg, e.node_perm, e.node_inv, e.edge_perm, species_count, n, m,
                              systems, sp.data(), sy.data(), sn.data(), rc.data());
  std::vector<int64_t> np{0}, ep{0};
  std::vector<int32_t> nodes, edges;
  for (int system = 0; system < systems; ++system) {
    for (int i = 0; i < n; ++i) if (e.hg.system[i] == system) nodes.push_back(i);
    for (int i = 0; i < m; ++i) if (e.hg.system[e.hg.receiver[i]] == system) edges.push_back(i);
    np.push_back(int64_t(nodes.size()));
    ep.push_back(int64_t(edges.size()));
  }
  verify_device_graph(e, np, ep, nodes, edges);
  ++g.send_edges32.p[m - 1];
  try { verify_device_graph(e, np, ep, nodes, edges); assert(false); }
  catch (const std::runtime_error& err) { assert(std::string(err.what()).find("send_edges[") != std::string::npos); }
  if (g.scr_ev) CK(hipEventDestroy(g.scr_ev));
}

int main(int argc, char**) {
  assert(!DeviceGraphPolicy::parse(nullptr, nullptr).eligible(1, 1, 1, 1));
  const auto opt = DeviceGraphPolicy::parse("16", "1");
  assert(opt.verify && opt.eligible(5, 16, 1, 5) && !opt.eligible(5, 15, 1, 5));
  for (const char* wrong : {"", "-1", "1e4", "2147483647", "1 ", "0"}) {
    try { (void)DeviceGraphPolicy::parse(wrong, "1"); assert(false); }
    catch (const std::invalid_argument&) {}
  }
  for (int i = 0; i < 4; ++i) {
    int64_t dims[] = {3, 20, 5, 2};
    dims[i] = INT32_MAX;
    assert(!opt.eligible(dims[0], dims[1], dims[2], dims[3]));
  }
  if (argc == 2) {
    setenv("TM_GRAPH_SCRATCH", "0", 1);
    setenv("TM_SORTED_OFFSETS", "0", 1);
  } else {
    unsetenv("TM_GRAPH_SCRATCH");
    unsetenv("TM_SORTED_OFFSETS");
  }
  for (bool side : {false, true}) {
    use_scratch_side = side;
    for (int width : {0, 1, 2}) {
      test_lists(1, 1, 1, 1, width);
      test_lists(33, 64, 5, 3, width);
      test_lists(129, 301, 7, 17, width);
    }
  }
  assert(hip_test::allocations.empty());
}
