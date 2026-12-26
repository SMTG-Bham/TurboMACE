#pragma once
#include "hip_conv_buffer.hpp"
#include "hip_conv_locations.hpp"
#include "hip_conv_reverse.hpp"
#include "hip_conv_receiver.hpp"
#include "hip_rtc_program.hpp"

namespace turbomace::hip_detail::rtc {

inline bool conv_fwd_enabled() { return enabled("TM_HIP_RTC_CONV_FWD"); }
inline bool conv_recv_enabled() { return enabled("TM_HIP_RTC_CONV_RECV"); }

class ConvKernels {
  using Kernels = std::vector<std::unique_ptr<PreparedKernel>>;
  Kernels forward_, receiver_, buffered_, reverse_;
  bool tried_fwd_ = false, tried_recv_ = false, locations_ = false;
  int ny_ = 0;
  unsigned threads_ = 0, slabs_ = 0;

 public:
  template <class Real, class Engine, class Op>
  void prepare_forward(Engine& E, const Op& op, const char* math, conv::Layout layout) {
    if (tried_fwd_ || !conv_fwd_enabled()) return;
    E.rtc_conv_fwd.prepare(E, "convolution forward", [&](ProgramContext& context) {
      conv::validate(op.host);
      const auto p = detail::pack_conv_schedule<Real>(op.host);
      threads_ = conv::block_threads(op.host);
      slabs_ = unsigned((op.host.C + threads_ - 1) / threads_);
      const int outputs = conv::partition_size(std::getenv("TM_HIP_CONV_OUTPUTS"), 64, 16);
      if (p.nco > 32 * outputs) throw std::invalid_argument("too many HIPRTC forward parts");
      Kernels staged;
      for (int first = 0; first < p.nco; first += outputs) {
        auto src = conv::forward(op.host, p, math, layout, first, std::min(p.nco, first + outputs));
        if (src.size() > (size_t(1) << 20)) throw std::invalid_argument("HIPRTC convolution source exceeds 1 MiB");
        Request request{std::move(src), "tm_conv_fwd.hip", context.target,
                        sizeof(Real) == 4 ? "fp32" : "fp64", {}, context.runtime};
        staged.push_back(std::make_unique<PreparedKernel>(context, E.device, std::move(request), "tm_conv_fwd"));
      }
      forward_ = std::move(staged);
      E.hip_conv_fwd_parts += int64_t(forward_.size());
    });
    tried_fwd_ = true;
  }

  template <class Real, class Engine, class Op>
  void prepare(Engine& E, const Op& op, const char* math, conv::Layout layout) {
    if (!tried_fwd_ && !tried_recv_ && conv_fwd_enabled() && conv_recv_enabled() && enabled("TM_HIP_CONV_LOC")) {
      constexpr const char* option = "TM_HIP_CONV_LOC_BYTES";
      E.hip_loc_budget = conv_buffer_budget(std::getenv(option), option, 64LL << 20);
      locations_ = true;
    }
    layout.locations = locations_;
    prepare_forward<Real>(E, op, math, layout);
    if (tried_recv_ || !conv_recv_enabled()) return;
    auto prepare_variant = [&](ProgramContext& context, bool buffered, bool reverse = false) {
      conv::validate(op.host);
      ny_ = int(E.val(op.in[1]).cols);
      // The larger fp64 program spills on gfx1100. Keep each weight
      // derivative within a single part and accumulate the remaining
      // gradients across parts in the order of the model instructions.
      const int terms = conv::partition_size(std::getenv("TM_HIP_CONV_TERMS"), 2048, sizeof(Real) == 8 ? 56 : 128);
      // On gfx1100, larger reverse parts still spill with OMAT-0-medium.
      const auto parts = conv::receiver_parts(op.host, reverse ? std::min(terms, 32) : terms);
      Kernels staged;
      for (auto [first, last] : parts) {
        auto src = conv::receiver<Real>(op.host, ny_, math, layout, first, last, buffered, reverse);
        if (src.size() > (size_t(1) << 20)) throw std::invalid_argument("HIPRTC receiver source exceeds 1 MiB");
        Request request{std::move(src), "tm_conv_recv.hip", context.target,
                        sizeof(Real) == 4 ? "fp32" : "fp64", {}, context.runtime};
        staged.push_back(std::make_unique<PreparedKernel>(context, E.device, std::move(request), "tm_conv_recv"));
      }
      return staged;
    };
    E.rtc_conv_recv.prepare(E, "convolution receiver", [&](ProgramContext& context) {
      receiver_ = prepare_variant(context, false);
      E.hip_conv_recv_parts += int64_t(receiver_.size());
    });
    if (!receiver_.empty() && enabled("TM_HIP_CONV_GHBUF") && E.val(op.in[0]).needs_grad) {
      E.rtc_conv_buffer.prepare(E, "buffered convolution", [&](ProgramContext& context) {
        E.hip_gh_budget = conv_buffer_budget(std::getenv("TM_HIP_CONV_GHBUF_BYTES"));
        buffered_ = prepare_variant(context, true);
        E.gh_cols = std::max(E.gh_cols, int64_t(op.c.in_dim));
        E.hip_conv_buffer_parts += int64_t(buffered_.size());
      });
    }
    if (!receiver_.empty() && reverse_requested() && !locations_ && E.val(op.in[0]).needs_grad) {
      E.rtc_conv_reverse.prepare(E, "reverse-edge convolution", [&](ProgramContext& context) {
        reverse_ = prepare_variant(context, false, true);
        E.hip_conv_reverse_parts += int64_t(reverse_.size());
        ++E.hip_reverse_ops;
      });
    }
    tried_recv_ = true;
  }

  bool uses_locations() const { return locations_ && has_forward() && has_receiver(); }
  bool has_receiver() const { return !receiver_.empty(); }

  template <class Engine, class Op, class Input, class Spline, class Weights>
  bool receiver(Engine& E, Op& op, Input hi, Spline sp, Weights ws, int splits, bool& gather, bool& reversed) {
    if (receiver_.empty()) return false;
    check_prior_error();
    int64_t n = E.gv.N;
    const unsigned threads = 64;
    int groups = std::max(1, splits / 2);
    auto& y = E.val(op.in[1]);
    if (y.cols != ny_ || op.gen_rthreads != 32 || n <= 0 ||
        uint64_t(n) > UINT32_MAX / threads / unsigned(groups)) return false;
    auto rows = E.gv.rows();
    const bool reverse = !reverse_.empty() && !ws.Wm && op.reverse_eligible(E);
    const bool buffered = !buffered_.empty() && E.gh_active && E.gh_edge.p && E.gv.E == E.gh_rows &&
        E.gv.n0 == 0 && E.gv.NH == n && E.gv.n_snd > 0 && E.gv.send_base == 0 &&
        E.chunks.empty() && E.val(op.in[0]).needs_grad && op.c.in_dim <= E.gh_cols;
    if (buffered) {
      // Rows excluded by the cutoff or the active skin still exist in the
      // transpose. They must contribute zero on every invocation.
      const size_t count = size_t(E.gv.E) * size_t(op.c.in_dim);
      if (E.gh_edge.n < count) throw std::logic_error("HIP gradient buffer underallocated");
      check_hip(hipMemsetAsync(E.gh_edge.p, 0, count * sizeof(*E.gh_edge.p), E.stream), "zero edge gradients");
    }
    auto loc = op.locations(E, hi, sp, ws);
    void* args[] = {&loc.first, &loc.second, &n, &hi.NH, &sp, &ws, &rows, &hi.snd, &hi.sp, &E.gv.species.p,
                    &E.gv.r.p, &y.data.p, &groups, &hi.H, &E.val(op.out).grad.p, &y.grad.p, &E.val(E.r_id).grad.p,
                    reverse ? &E.val(op.in[0]).grad.p : &E.gh_edge.p};
    auto& family = reverse ? E.rtc_conv_reverse : buffered ? E.rtc_conv_buffer : E.rtc_conv_recv;
    const unsigned blocks = reverse ? unsigned((n+1)/2) : unsigned(n * groups);
    for (auto& kernel : reverse ? reverse_ : buffered ? buffered_ : receiver_)
      kernel->launch(*family.context, blocks, threads, args + (locations_ ? 0 : 2), E.stream);
    if (reverse) ++E.hip_reverse_passes;
    reversed = reverse;
    gather = buffered;
    return true;
  }

  bool has_forward() const { return !forward_.empty(); }

  template <class Engine, class Op, class Input, class Spline, class Weights>
  bool forward(Engine& E, Op& op, Input hi, Spline sp, Weights ws) {
    if (forward_.empty()) return false;
    check_prior_error();
    int64_t n = E.gv.N;
    if (n <= 0 || uint64_t(n) > UINT32_MAX / threads_ / slabs_) return false;
    auto rows = E.gv.rows();
    auto& y = E.val(op.in[1]);
    int ny = int(y.cols);
    auto loc = op.locations(E, hi, sp, ws);
    void* args[] = {&loc.first, &loc.second, &n, &hi.NH, &sp, &ws, &rows, &hi.snd, &hi.sp, &E.gv.species.p,
                    &E.gv.r.p, &y.data.p, &ny, &hi.H, &E.val(op.out).data.p};
    for (auto& kernel : forward_)
      kernel->launch(*E.rtc_conv_fwd.context, unsigned(n * slabs_), threads_, args + (locations_ ? 0 : 2), E.stream);
    return true;
  }
};

}  // namespace turbomace::hip_detail::rtc
