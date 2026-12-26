#pragma once
#include <charconv>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace turbomace::hip_detail {

// An optional byte ceiling for the extra allocation. The engine's normal
// free-memory check still applies, including when no ceiling is specified.
inline int64_t conv_buffer_budget(const char* value, const char* option = "TM_HIP_CONV_GHBUF_BYTES",
                                  int64_t fallback = std::numeric_limits<int64_t>::max()) {
  if (!value || !*value) return fallback;
  const char* end = value + std::char_traits<char>::length(value);
  int64_t result = 0;
  auto parsed = std::from_chars(value, end, result);
  if (parsed.ec != std::errc() || parsed.ptr != end || result < 0)
    throw std::invalid_argument(std::string("invalid ") + option);
  return result;
}

// The first implementation requires the complete transpose and a single
// zero-based view. No producer can use the arena for a partial receiver list.
template <class Real, class Engine>
bool plan_conv_buffer(Engine& e, int64_t n, int64_t edges, bool grads) {
  e.gh_chunk = e.gh_rows = 0;
  if (!e.gh_cols || !grads || n <= 0 || edges <= 0 || e.active_tile_rows || e.sender_chunk ||
      e.halo.on || e.owned_rows >= 0 || e.checkpoint || e.g.counts_only || e.g.counts_built ||
      e.geo_tiled || e.y_tiled || e.energy_tiled || e.h_offload || e.gx_plan || e.regen_active)
    return false;
  if (edges > INT32_MAX || n > UINT32_MAX / 256 ||
      e.gh_cols > e.hip_gh_budget / int64_t(sizeof(Real)) / edges) {
    ++e.hip_gh_refusals;
    return false;
  }

  // Re-evaluate headroom for every call. The shared planner accounts for
  // reusable buffers and the rest of this call, and reserves 15% headroom.
  // Keep the feature off in all other planning decisions, including tiling.
  struct Restore {
    int& mode;
    int previous;
    ~Restore() { mode = previous; }
  } restore{e.gh_mode, e.gh_mode};
  e.gh_mode = -1;
  e.gh_key[0] = -1;
  if (!e.choose_ghbuf(n, edges, grads) || e.gh_chunk || e.gh_rows != edges) {
    e.gh_chunk = e.gh_rows = 0;
    ++e.hip_gh_refusals;
    return false;
  }
  return true;
}

}  // namespace turbomace::hip_detail
