#pragma once
#include "hip_rtc_program.hpp"
#include <array>

namespace turbomace::hip_detail::rtc {

inline bool symcon_enabled() { return enabled("TM_HIP_RTC_SYMCON"); }

// The standalone DFS source has the same parameter layout for every part
// in a direction. Limit the number of coefficient pointers, the amount of
// emitted code and the number of independent driver modules.
class SymconKernels {
  static constexpr size_t max_blocks = 64, max_parts = 32;
  static constexpr size_t max_source = size_t(1) << 20, max_total = size_t(16) << 20;
  using Kernel = std::unique_ptr<PreparedKernel>;
  struct Part { Kernel forward, backward; };
  std::vector<Part> parts_;
  bool attempted_ = false;
  int nodes_ = 1;

  static size_t limit(const char* name, size_t maximum, size_t fallback) {
    const char* text = std::getenv(name);
    if (!text || !*text) return fallback;
    size_t result = 0;
    for (const char* p = text; *p; ++p) {
      if (*p < '0' || *p > '9') throw std::invalid_argument(std::string("invalid ") + name);
      result = std::min(maximum, result * 10 + size_t(*p - '0'));
    }
    return result;
  }

 public:
  template <class Engine, class Op>
  void prepare(Engine& E, const Op& op, bool fp32) {
    if (attempted_ || !symcon_enabled()) return;
    E.rtc_symcon.prepare(E, "symcon", [&](ProgramContext& context) {
      if (!op.use_walk()) throw std::invalid_argument("symmetric contraction requires an eligible DFS walk");
      const auto& host = op.host;
      // At most two nodes share a coefficient load. Shorten each program
      // to keep the extra live values within the tested register budget.
      const char* value = std::getenv("TM_HIP_SYMCON_NODES");
      if (value && *value && std::string(value) != "1" && std::string(value) != "2")
        throw std::invalid_argument("TM_HIP_SYMCON_NODES must be 1 or 2");
      nodes_ = value && *value == '2' ? 2 : 1;
      const size_t budget = limit("TM_SYMCON_JIT_PART", 2000, 128 / nodes_);
      const size_t total = limit("TM_SYMCON_JIT_MAX", 20000, 20000);
      if (!budget || host.n_comp > 64 || host.n_out > 64 || host.walk.empty() ||
          host.blocks.empty() || host.blocks.size() > max_blocks ||
          host.walk.size() > total || host.wpairs.size() > total - host.walk.size())
        throw std::invalid_argument("symmetric contraction exceeds HIPRTC walk limits");
      const auto parts = op.dfs_parts(budget);
      if (parts.empty() || parts.size() > max_parts)
        throw std::invalid_argument("symmetric contraction exceeds HIPRTC partition limit");
      std::vector<Part> staged;
      size_t bytes = 0;
      for (auto [begin, end] : parts) {
        // A monomial cannot be split between kernels.
        if (size_t(end - begin) + size_t(host.walk[end - 1].pe - host.walk[begin].pb) > budget)
          throw std::invalid_argument("symmetric contraction monomial exceeds HIPRTC part limit");
        auto kernel = [&](bool fwd) {
          auto src = op.gen_part_dfs(begin, end, fwd, nodes_);
          if (src.size() > max_source || src.size() > max_total - bytes)
            throw std::invalid_argument("symmetric contraction exceeds HIPRTC source limit");
          bytes += src.size();
          Request request{std::move(src), fwd ? "tm_symcon_fwd.hip" : "tm_symcon_bwd.hip",
                          context.target, fp32 ? "fp32" : "fp64", {}, context.runtime};
          return std::make_unique<PreparedKernel>(context, E.device, std::move(request),
                                                   fwd ? "symcon_fwd_jit" : "symcon_bwd_jit");
        };
        staged.push_back({kernel(true), kernel(false)});
      }
      parts_ = std::move(staged);
      E.hip_symcon_nodes = nodes_;
    });
    attempted_ = true;
  }

  template <class Engine, class Op>
  bool launch(Engine& E, Op& op, bool fwd) {
    if (parts_.empty()) return false;
    check_prior_error();
    int64_t n = E.gv.N;
    int channels = op.d.C;
    constexpr unsigned threads = 128;
    if (n == 0) return true;
    if (n < 0 || channels <= 0) return false;
    const uint64_t groups = (uint64_t(n) + nodes_ - 1) / nodes_;
    if (groups > uint64_t(UINT32_MAX - threads + 1) / unsigned(channels)) return false;
    const unsigned grid = (groups * channels + threads - 1) / threads;
    // The element set can change between calls. Use this preparation's
    // coefficient and slot pointers even when the modules are reused.
    std::array<void*, 8 + max_blocks> args{};
    size_t i = 0;
    args[i++] = &n;
    args[i++] = &channels;
    args[i++] = &E.gv.species.p;
    args[i++] = &op.el_slot.p;
    args[i++] = &E.val(op.in[0]).data.p;
    if (fwd) {
      args[i++] = &E.val(op.out).data.p;
    } else {
      args[i++] = &E.val(op.out).grad.p;
      args[i++] = &E.val(op.in[0]).grad.p;
    }
    for (auto& block : op.blks) args[i++] = &block.coef.p;
    int overwrite = !fwd && op.ovw(0);
    if (!fwd) args[i++] = &overwrite;
    for (auto& part : parts_)
      (fwd ? part.forward : part.backward)->launch(*E.rtc_symcon.context, grid, threads, args.data(), E.stream);
    return true;
  }
};

}  // namespace turbomace::hip_detail::rtc
