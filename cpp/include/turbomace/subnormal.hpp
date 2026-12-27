#pragma once
// Subnormal model parameters. A model may carry weights whose
// magnitude is below the smallest normal number of the engine's precision (MACE-MPA-0 medium: 3217 in fp64, 513 of
// them still subnormal after a float cast). Arithmetic that produces subnormal results takes a slow microcode path on
// x86 (MACE-MPA-0 fp64 on the CPU: the msg1 forward ~12x slower); GPUs handle them at full speed but may flush them
// (fp32 with fast math, Metal), so a backend that kept them could differ from one that did not. By default every
// engine sets each real-valued parameter with 0 < |x| < numeric_limits<T>::min() of its precision T to zero before
// the op is built; TM_FLUSH_SUBNORMAL=0 keeps the stored values and records one notice with their count.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "turbomace/engine.hpp"
#include "turbomace/env.hpp"

namespace turbomace {

// Same classification as _zero_projection._fp32_live. The tie at half
// the minimum fp32 subnormal rounds to signed zero. A cast or comparison
// in fp32 can instead flush the entire subnormal range on the host.
constexpr bool nonzero_in_fp32(double x) {
  return !(x >= -0x1p-150 && x <= 0x1p-150);
}

// Scans p for values subnormal in T. Returns true when some were found and TM_FLUSH_SUBNORMAL is on (the default):
// q is then a copy of p with them set to zero, to be built instead of p. Otherwise returns false and `kept` is the
// number of values that stay subnormal in T once cast (fp32: those the cast does not already make zero).
template <class T>
inline bool flush_subnormal_params(const Params& p, Params& q, int64_t& kept) {
  const double tiny = double(std::numeric_limits<T>::min());
  bool below = false;
  kept = 0;
  for (const auto& kv : p.F)
    for (double x : kv.second)
      if (x != 0 && std::abs(x) < tiny) {
        below = true;
        if (T(x) != T(0)) ++kept;
      }
  if (!below || !env_on_prefix("TM_FLUSH_SUBNORMAL")) return false;
  kept = 0;
  q = p;
  for (auto& kv : q.F)
    for (double& x : kv.second)
      if (x != 0 && std::abs(x) < tiny) x = 0.0;
  return true;
}

// Adds `add` kept values to the engine's running count `total` and replaces the engine's subnormal notice with one
// that gives the new count (one notice per engine, whatever the number of ops).
template <class T>
inline void note_subnormal_params(std::vector<std::string>& notices, int64_t& total, int64_t add) {
  if (add <= 0) return;
  total += add;
  static const char* kHead = "subnormal model parameters: ";
  notices.erase(std::remove_if(notices.begin(), notices.end(),
                               [](const std::string& n) { return n.rfind(kHead, 0) == 0; }),
                notices.end());
  char tbuf[32];
  std::snprintf(tbuf, sizeof tbuf, "%.3g", double(std::numeric_limits<T>::min()));
  notices.push_back(std::string(kHead) + std::to_string(total) + " weight values of this model are subnormal in " +
                    (sizeof(T) == 4 ? "fp32" : "fp64") + " (0 < |x| < " + tbuf +
                    "); arithmetic on them can be many times slower on x86 CPUs. They are kept because "
                    "TM_FLUSH_SUBNORMAL=0 is set; unset it before loading the model to set them to zero (the default; "
                    "a change far below rounding level).");
}

}  // namespace turbomace
