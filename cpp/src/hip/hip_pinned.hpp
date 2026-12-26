#pragma once

#include <algorithm>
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

}  // namespace turbomace::hip_detail
