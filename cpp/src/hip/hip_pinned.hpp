#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <thread>

namespace turbomace::hip_detail {

// Touch each page before registration. If the process hits its thread quota,
// finish on the caller and join every worker before handing the range to HIP.
inline void first_touch(void* data, size_t bytes) {
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const size_t workers = std::max<size_t>(1, std::min<size_t>({size_t(16), size_t(hw), bytes >> 28}));
  const size_t step = (bytes / workers + 4095) / 4096 * 4096;
  std::thread threads[15];
  auto touch = [=](size_t k) {
    const size_t off = k * step;
    if (off < bytes) std::memset(static_cast<char*>(data) + off, 0, std::min(step, bytes - off));
  };
  size_t spawned = 0;
  try {
    for (; spawned + 1 < workers; ++spawned) threads[spawned] = std::thread(touch, spawned);
  } catch (...) {
    // Thread construction can fail for lack of memory or process resources.
  }
  for (size_t k = spawned; k < workers; ++k) touch(k);
  for (size_t k = 0; k < spawned; ++k) threads[k].join();
}

// Publish a contiguous prepared prefix as each registration completes.
// A failed registration leaves the remaining pages for synchronous copies.
// The worker owns hk_regs until joined. The compute thread reads only atomics.
template <class Engine, class SelectDevice, class Register>
bool prepare_tiles(Engine& e, void* p, size_t bytes, size_t chunk, SelectDevice select, Register pin) {
  using clock = std::chrono::steady_clock;
  if (!chunk || !bytes) return false;
  e.hip_hk_pinned = 0;
  e.hk_touch_s = e.hk_reg_s = e.hk_wait_s = 0;
  try {
    e.hk_regs.reserve(1 + (bytes - 1) / chunk);
    e.hk_prog = std::thread([&e, p, bytes, chunk, select, pin] {
      if (select()) {
        size_t off = 0;
        while (off < bytes && !e.hk_prog_stop.load()) {
          auto* addr = static_cast<char*>(p) + off;
          const size_t n = std::min(chunk, bytes - off);
          const auto t = clock::now();
          first_touch(addr, n);
          const auto u = clock::now();
          e.hk_touch_s += std::chrono::duration<double>(u - t).count();
          if (e.hk_prog_stop.load() || !pin(addr, n)) break;
          e.hk_reg_s += std::chrono::duration<double>(clock::now() - u).count();
          e.hk_regs.emplace_back(addr, n);
          off += n;
          e.hip_hk_pinned.store(off);
          e.hk_ready.store(off);
        }
      }
      e.hk_ready.store(bytes);
    });
  } catch (...) {
    return false;
  }
  return true;
}

}  // namespace turbomace::hip_detail
