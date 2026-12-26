// Exercise the generated allocator, ownership paths and row cache without a GPU.
#include "hip_pinned.hpp"
#include <cassert>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <utility>
#include <vector>

namespace hip_detail = turbomace::hip_detail;
#ifdef SINGLE
using fp = float;
#else
using fp = double;
#endif

bool env_flag(const char*) { return false; }
constexpr int hipSuccess = 0, hipHostRegisterMapped = 2, hipHostMallocMapped = 2;
bool reg_fail = false, alloc_fail = false, map_fail = false, null_mapping = false;
int registrations = 0, allocations = 0, streams = 0;
fp device_alias[8];
int hipPeekAtLastError() { return 0; }
int hipGetLastError() { return 0; }
int hipSetDevice(int d) { assert(d == 3); return 0; }
int hipHostRegister(void* p, size_t bytes, unsigned flags) {
  assert(flags == hipHostRegisterMapped);
  for (size_t k = 0; k < bytes; ++k) assert(static_cast<char*>(p)[k] == 0);
  if (reg_fail) return 1;
  ++registrations;
  return 0;
}
int hipHostUnregister(void*) { assert(registrations == 1); --registrations; return 0; }
int hipHostMalloc(void** p, size_t bytes, unsigned flags) {
  assert(flags == hipHostMallocMapped);
  if (alloc_fail) return 1;
  *p = std::malloc(bytes);
  ++allocations;
  return 0;
}
int hipFreeHost(void* p) { assert(allocations == 1); --allocations; std::free(p); return 0; }
int hipHostGetDevicePointer(void** d, void*, unsigned) {
  *d = null_mapping ? nullptr : device_alias;
  return map_fail ? 1 : 0;
}
int hipStreamSynchronize(int s) { streams |= s; return 0; }
#define CK(expr) assert((expr) == hipSuccess)
template <class T> struct DBuf {};
struct HipNativeEngineImpl {
  int device = 3, stream = 1, h_stream = 2;
  bool enough = true;
  bool h_host_room(int64_t) const { return enough; }
  void stale_graph() {}
  fp *h_host = nullptr, *h_host_dev = nullptr;
  bool h_host_reg = false, h_chunked = false;
  size_t h_host_n = 0, h_ready = 0;
  std::thread h_prog;
  std::atomic<bool> h_prog_stop = false;
  std::vector<std::pair<void*,size_t>> h_regs;
  double h_touch_s = 0, h_reg_s = 0, h_wait_s = 0;
  DBuf<int32_t> h_slot, h_owner, h_stamp, h_miss, h_midx, h_free, h_fidx, h_flist, h_csp, h_csnd, h_cnt, h_head, h_mrow;
  DBuf<char> h_tmp;
  DBuf<unsigned long long> h_stat;
  bool h_ensure_host(int64_t bytes);
  void h_release_pinned();
  void h_free_host();
};

struct Dim { int x; } threadIdx, blockIdx{0}, blockDim{256}, gridDim{1};
struct alignas(16) uint4 { uint32_t u[4]; };
#define __global__
#include "hip_offload.inc"

void allocation() {
  HipNativeEngineImpl e;
  e.enough = false;
  assert(!e.h_ensure_host(64) && !e.h_host);
  e.enough = true;
  assert(e.h_ensure_host(64) && e.h_host_reg && e.h_host_dev == device_alias && e.h_host != e.h_host_dev);
  fp* held = e.h_host;
  assert(e.h_ensure_host(32) && held == e.h_host && registrations == 1);
  streams = 0;
  reg_fail = true;
  assert(e.h_ensure_host(128) && !e.h_host_reg && allocations == 1 && !registrations && streams == 3);
  alloc_fail = true;
  assert(!e.h_ensure_host(256) && !allocations && !e.h_host && !e.h_host_dev);
  alloc_fail = false;
  for (bool fallback : {true, false}) {
    reg_fail = fallback;
    for (bool missing : {true, false}) {
      null_mapping = missing;
      map_fail = !missing;
      assert(!e.h_ensure_host(64) && !allocations && !registrations && !e.h_host);
    }
  }
  map_fail = false;
  assert(e.h_ensure_host(64) && e.h_host_dev == device_alias);
  e.h_free_host();
  e.h_free_host();
  assert(!allocations && !registrations && !e.h_host && e.h_host_n == 0);
}

void prefetch() {
  // Two slabs per row, one vectorised and one with a scalar tail.
  constexpr int N = 10, cap = 4, w = 36, z = 35;
  int slot[N], owner[cap], stamp[cap], species[N], csp[cap], head = 0;
  unsigned long long fetched = 0;
  std::fill_n(slot, N, -1);
  std::fill_n(owner, cap, -1);
  std::fill_n(stamp, cap, -1);
  std::iota(species, species + N, 10);
  alignas(16) fp host[N * (w + z)], cache[cap * (w + z)]{};
  std::iota(host, host + N * (w + z), fp(1));
  HBlocks hb{2, {0, N * w}, {0, cap * w}, {w, z}, {1, 0}};
  auto verify = [&](int s) {
    const int j = slot[s];
    assert(j >= 0 && j < cap && owner[j] == s && species[s] == csp[j]);
    for (int i = 0; i < w; ++i) assert(cache[j*w+i] == host[s*w+i]);
    for (int i = 0; i < z; ++i) assert(cache[cap*w+j*z+i] == host[N*w+s*z+i]);
  };
  int prev[] = {0, 0};
  int tid = 0;
  for (int a : {0, 1, 3, 5, 7, 0}) {
    int senders[] = {a, a+1};
    int miss[3], midx[3], free[cap+1], fidx[cap+1], flist[cap], mrow[2];
    auto launch = [](auto f) { for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) f(); };
    launch([&]{ k_hc_mark(2, senders, slot, stamp, miss, tid); });
    launch([&]{ k_hc_free(cap, stamp, &head, free, std::max(0, tid-1)); });
    std::exclusive_scan(miss, miss+3, midx, 0);
    std::exclusive_scan(free, free+cap+1, fidx, 0);
    assert(fidx[cap] >= midx[2]);
    launch([&]{ k_hc_flist(cap, free, fidx, &head, flist); });
    launch([&]{ k_hc_assign(2, cap, senders, miss, midx, flist, species, slot, owner, stamp,
                              csp, &head, &fetched, mrow, tid); });
    launch([&]{ k_hc_copy(midx+2, mrow, flist, hb, host, cache); });
    if (tid) for (int s : prev) verify(s);  // still being read beside the next copy
    for (int s : senders) verify(s);
    int edges[] = {a+1, a, a+1}, remap[3];
    launch([&]{ k_hc_remap(3, edges, slot, remap); });
    for (int i = 0; i < 3; ++i) assert(remap[i] == slot[edges[i]]);
    std::copy_n(senders, 2, prev);
    ++tid;
  }
  assert(fetched == 11);
}

int main() { allocation(); prefetch(); }
