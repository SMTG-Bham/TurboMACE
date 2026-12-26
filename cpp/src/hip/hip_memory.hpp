#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstddef>
#include <map>
#include <mutex>
#include <stdexcept>

namespace turbomace::hip_detail {

// hipMemGetInfo includes current library and external allocations. Credit only
// buffers this engine's planner can reuse, less its explicit external reservation.
struct TileBudget {
  int64_t free_bytes = -1, available = -1, planned = -1, systems = -1;
  int64_t checks = 0, changes = 0;
  bool direct = false;

  bool observe(int64_t free_now, int64_t reusable_less_reserve, int64_t count, bool direct_force) {
    ++checks;
    free_bytes = free_now;
    const int64_t previous = available;
    available = std::max<int64_t>(0, free_now + reusable_less_reserve);
    // Never ignore a loss of room. Small positive fluctuations can wait
    // until 64 MiB have accumulated. A new graph could have used an
    // interim increase, so compare losses to the previous observation.
    if (planned >= 0 && count == systems && direct_force == direct &&
        available >= previous && available - planned < (int64_t(64) << 20)) return false;
    planned = available;
    systems = count;
    direct = direct_force;
    ++changes;
    return true;
  }

  int64_t regrow_free(int64_t previous) const { return std::min(previous, free_bytes); }
};

struct MemoryStats {
  size_t current_bytes = 0;
  size_t peak_bytes = 0;
};

// Requested capacities of successful DeviceBuffer allocations, per device and
// process. Excludes hipBLAS workspace, runtime/driver allocations, pinned host
// memory and external buffers. Failed frees stay counted conservatively because
// the runtime has not confirmed that the allocation was released.
inline constexpr const char* memory_scope = "process-wide DeviceBuffer allocated capacity per device";
inline constexpr const char* memory_exclusions =
    "dispersion contexts; hipBLAS workspace; runtime/driver allocations; pinned host memory; external buffers; allocation padding";

namespace memory_detail {
struct Registry {
  std::mutex mutex;
  std::map<int, MemoryStats> devices;
};
inline Registry& registry() {
  // Buffers may be destroyed during module/process teardown. Keep accounting
  // alive until process exit regardless of static-destructor ordering.
  static Registry* instance = new Registry;
  return *instance;
}
inline void prepare(int device) {
  auto& r = registry();
  std::lock_guard lock(r.mutex);
  r.devices.try_emplace(device);
}
inline void allocated(int device, size_t bytes) {
  auto& r = registry();
  std::lock_guard lock(r.mutex);
  auto& s = r.devices.at(device);  // prepared before calling the allocator
  s.current_bytes += bytes;
  if (s.current_bytes > s.peak_bytes) s.peak_bytes = s.current_bytes;
}
inline void freed(int device, size_t bytes) {
  auto& r = registry();
  std::lock_guard lock(r.mutex);
  auto& s = r.devices.at(device);
  assert(bytes <= s.current_bytes);
  s.current_bytes -= bytes;
}
}  // namespace memory_detail

inline MemoryStats memory_stats(int device) {
  if (device < 0) throw std::invalid_argument("HIP device index must be nonnegative");
  auto& r = memory_detail::registry();
  std::lock_guard lock(r.mutex);
  const auto found = r.devices.find(device);
  return found == r.devices.end() ? MemoryStats{} : found->second;
}
inline void reset_peak_memory_stats(int device) {
  if (device < 0) throw std::invalid_argument("HIP device index must be nonnegative");
  auto& r = memory_detail::registry();
  std::lock_guard lock(r.mutex);
  const auto found = r.devices.find(device);
  if (found != r.devices.end()) found->second.peak_bytes = found->second.current_bytes;
}

}  // namespace turbomace::hip_detail
