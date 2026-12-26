#pragma once

// Opt-in HIP event diagnostics. The bridge owns the result under its normal
// context lock. Each host submission calls the stages synchronously on that
// thread, even when the work they submit completes asynchronously.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>

namespace turbomace::hip_detail {

struct DispersionProfile {
  using Metrics = std::map<std::string, std::int64_t>;
  Metrics last;
  const bool enabled;

  DispersionProfile() : enabled(requested()) {}

  static bool requested() {
    const auto* flag = std::getenv("TM_HIP_DISPERSION_PROFILE");
    return flag && flag[0] == '1' && flag[1] == '\0';
  }

  // This pointer never crosses the host/device boundary. Scope restores it on
  // failure and keeps overlapping host submissions on other threads independent.
  inline static thread_local Metrics* active = nullptr;
  struct Scope {
    Metrics* previous = active;
    explicit Scope(DispersionProfile& profile) {
      active = profile.enabled ? &profile.last : nullptr;
      if (active) active->clear();
    }
    ~Scope() { active = previous; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
  };

  template <class Timer, class Stream>
  static void stages(Timer& timer, Stream& stream) {
    if (!active) return;
    timer.mark("reduce");
    stream.synchronize();
    std::map<std::string, double> milliseconds;
    timer.collect(milliseconds);
    for (const auto& stage : milliseconds) (*active)[stage.first + "_ns"] = std::llround(stage.second * 1e6);
  }

  template <class Info>
  static void charge(const Info& info) {
    if (!active) return;
    (*active)["eeq_minres"] = info.solver == "minres";
    (*active)["eeq_matrix_bytes"] = static_cast<std::int64_t>(info.matrix_bytes);
    (*active)["eeq_forward_iterations"] = info.forward_iterations;
    (*active)["eeq_adjoint_iterations"] = info.adjoint_iterations;
  }
};

}  // namespace turbomace::hip_detail
