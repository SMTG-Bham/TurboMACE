#pragma once
// Host part of Metal preparation. The caller supplies the storage for the float32 rows and keeps
// the previous buffer alive until the builder has copied the reusable segments.
#include "../cpu/radial_host.hpp"

namespace turbomace::metal_impl {

constexpr int64_t cubic_limit = int64_t(512) << 20;
constexpr int64_t quintic_limit(uint64_t total_bytes) {
  // A failed capacity query supplies zero. Free memory would make the numerical path load-dependent.
  return std::clamp<int64_t>(int64_t(total_bytes / 16), cubic_limit, int64_t(4) << 30);
}

struct SplineChoice {
  // Remember a failed cubic search so that extending a quintic table can reuse its rows.
  std::vector<int32_t> over;
  int64_t budget = -1;
  double tol = 0, rmin = 0;

  bool prepare(RadialOp& host, int n_elements, const std::vector<int32_t>& present, Options opt,
               int64_t quintic_budget, double& error) {
    const char* force = std::getenv("TM_METAL_QUINTIC");
    const bool choose = opt.spline && !(force && *force);
    bool quintic = force && *force && env_on("TM_METAL_QUINTIC");
    if (choose) {
      quintic = budget == opt.spline_mem_budget && tol == opt.spline_tol && rmin == opt.spline_rmin &&
                std::includes(present.begin(), present.end(), over.begin(), over.end());
    }
    auto build = [&] {
      if (quintic) opt.spline_mem_budget = quintic_budget;
      host.prepare_tables(n_elements, opt, present, error, true, RadialOp::pair_grid_enabled(), true,
                          false, false, nullptr, quintic, choose && !quintic);
    };
    build();
    if (choose && !quintic && !host.use_spline) {
      *this = {present, opt.spline_mem_budget, opt.spline_tol, opt.spline_rmin};
      quintic = true;
      build();
    }
    if (!host.use_spline) {
      host.float_rows = nullptr;
      host.table_cache = {};  // an exact fallback invalidates the per-segment reuse data
    }
    return quintic && host.use_spline;
  }
};

}  // namespace turbomace::metal_impl
