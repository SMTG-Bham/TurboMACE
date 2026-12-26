// Exercise the generated host-keep selection, preparation and transfer paths.
#include "hip_pinned.hpp"
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <numeric>
#include <utility>
#include <vector>

namespace hip_detail = turbomace::hip_detail;
using fp = double;
constexpr size_t MiB = 1 << 20;
constexpr int hipSuccess = 0, hipHostRegisterDefault = 0;
enum hipMemcpyKind { hipMemcpyDeviceToHost, hipMemcpyHostToDevice };
int hipSetDevice(int d) { assert(d == 7); return 0; }
int hipGetLastError() { return 0; }
bool env_on_prefix(const char*) { return true; }
bool env_flag(const char*) { return false; }
std::vector<void*> registered;
std::atomic<bool> inside = false, hold = false;
int fail_after = -1;
int hipHostRegister(void* p, size_t bytes, unsigned) {
  inside.store(true);
  while (hold.load()) std::this_thread::yield();
  assert(bytes <= MiB);
  if (int(registered.size()) == fail_after) return 1;
  registered.push_back(p);
  return 0;
}
int hipHostUnregister(void* p) {
  auto it = std::find(registered.begin(), registered.end(), p);
  assert(it != registered.end());
  registered.erase(it);
  return 0;
}
std::vector<std::function<void()>> pending;
int async_count = 0, blocking_count = 0;
int hipStreamSynchronize(int stream) {
  if (stream == 2) {
    for (auto& op : pending) op();
    pending.clear();
  }
  return 0;
}
int hipMemcpyAsync(void* d, const void* s, size_t n, hipMemcpyKind, int stream) {
  assert(stream == 2 && n <= MiB);
  ++async_count;
  pending.emplace_back([=]{ std::memcpy(d, s, n); });
  return 0;
}
int hipMemcpy(void* d, const void* s, size_t n, hipMemcpyKind) {
  assert(pending.empty() && n <= MiB);
  ++blocking_count;
  std::memcpy(d, s, n);
  return 0;
}
#define CK(expr) assert((expr) == 0)
void* hk_pinned_alloc(size_t, int) { return nullptr; }
struct Tile { int64_t n0, n1; };
struct Layer {
  int hk_w;
  double hk_cost;
  std::vector<int> hkeep{1};
  int first = 0, last = 1;
};

struct HipNativeEngineImpl {
  std::vector<Tile> tiles{{0,4},{4,8},{8,12},{12,15}};
  std::vector<Layer> tsegs{{2, 1.0}, {4, 8.0}};
  double hk_frac_run = 1;
  int64_t hk_cap = -1, hk_need = 0, hk_dev_need = 0, hk_dev_tiles = 0, hk_dev_budget = 0;
  std::vector<std::vector<char>> hk_sel_l, hk_dsel_l;
  std::vector<std::vector<int64_t>> hk_rowoff_l, hk_drowoff_l;
  std::vector<int64_t> hk_base_l, hk_dbase_l;
  void stale_graph() {}
  void hk_select();
  int stream = 1, hk_stream = 2, device = 7, hk_mode = 1;
  std::atomic<size_t> hk_ready{0}, hip_hk_pinned{0};
  std::atomic<bool> hk_prog_stop{false};
  std::atomic<int> hk_state{0};
  std::thread hk_prog, hk_thread;
  std::vector<std::pair<void*, size_t>> hk_regs;
  fp* hk_host = nullptr;
  void* hk_pend = nullptr;
  size_t hk_host_n = 0, hk_pend_n = 0, hk_fail_n = 0, hk_chunk_b = 0;
  bool hk_chunked = false;
  double hk_touch_s = 0, hk_reg_s = 0;
  mutable double hk_wait_s = 0;
  mutable int64_t hip_hk_pageable = 0;
  void hk_join();
  bool hk_ensure_host(int64_t elems);
  void hk_free_host();
  void hk_wait(const void* end) const;
  void hk_copy(void* d, const void* s, size_t n, bool to_host) const;
};
#include "host_keep.inc"

void selection() {
  HipNativeEngineImpl e;
  e.hk_select();
  assert(e.hk_need == 90 && e.hk_base_l[1] == 30);
  e.hk_cap = 60 * sizeof(fp);  // only the higher cost-per-byte layer fits
  e.hk_select();
  assert(e.hk_need == 60 && e.hk_base_l[1] == 0);
  assert(std::count(e.hk_sel_l[1].begin(), e.hk_sel_l[1].end(), 1) == 4);
  e.hk_cap = -1;
  e.hk_frac_run = 0.5;
  e.hk_select();
  assert(e.hk_need > 0 && e.hk_need <= 45 && !e.hk_dev_need);
  e.hk_cap = 1;
  e.hk_select();
  assert(e.hk_need == 0 && e.hk_base_l[1] == 0);
}

constexpr size_t bytes = 3 * MiB + 512;
void transfer(int fail) {
  HipNativeEngineImpl e;
  fail_after = fail;
  async_count = blocking_count = 0;
  assert(e.hk_ensure_host(bytes / sizeof(fp)));
  std::vector<fp> src(e.hk_host_n), dst(e.hk_host_n);
  std::iota(src.begin(), src.end(), fp(3));
  // Copy the first half chunk, then a range spanning registration boundaries.
  const size_t split = MiB / 2 / sizeof(fp);
  e.hk_wait(e.hk_host + split);
  e.hk_copy(e.hk_host, src.data(), split * sizeof(fp), true);
  e.hk_wait(e.hk_host + e.hk_host_n);
  e.hk_copy(e.hk_host + split, src.data() + split, bytes - split * sizeof(fp), true);
  e.hk_copy(dst.data(), e.hk_host, bytes, false);
  hipStreamSynchronize(2);
  const size_t pinned = fail < 0 ? bytes : size_t(fail) * MiB;
  assert(src == dst && e.hip_hk_pinned == pinned);
  assert(size_t(e.hip_hk_pageable) == 2 * (bytes - pinned));
  assert((async_count > 0) == (pinned > 0) && (blocking_count > 0) == (pinned < bytes));
  assert(e.hk_ensure_host(10) && e.hk_host_n == bytes / sizeof(fp));
  e.hk_free_host();
  e.hk_free_host();
  assert(!e.hk_host && !e.hk_chunked && registered.empty() && !e.hk_prog.joinable());
}

void cancel() {
  HipNativeEngineImpl e;
  fail_after = -1;
  inside = false;
  hold = true;
  assert(e.hk_ensure_host(bytes / sizeof(fp)));
  while (!inside.load()) std::this_thread::yield();
  std::thread release([&] {
    while (!e.hk_prog_stop.load()) std::this_thread::yield();
    hold = false;
  });
  e.hk_free_host();
  release.join();
  assert(registered.empty() && !e.hk_prog.joinable() && !e.hk_host);
  assert(!e.hk_ensure_host(32) && e.hk_fail_n == 32);  // small registration refused
}

int main() {
  setenv("TM_HK_CHUNK_MB", "1", 1);
  selection();
  for (int fail : {-1, 0, 1, 3}) transfer(fail);
  cancel();
}
