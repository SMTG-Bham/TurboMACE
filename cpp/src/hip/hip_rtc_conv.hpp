#pragma once
#include "hip_conv_receiver.hpp"
#include "hip_rtc_program.hpp"

namespace turbomace::hip_detail::rtc {

inline bool conv_fwd_enabled() { return enabled("TM_HIP_RTC_CONV_FWD"); }
inline bool conv_recv_enabled() { return enabled("TM_HIP_RTC_CONV_RECV"); }

class ConvKernels {
  using Kernels = std::vector<std::unique_ptr<PreparedKernel>>;
  Kernels forward_, receiver_;
  bool tried_fwd_ = false, tried_recv_ = false;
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
      const int outputs = conv::partition_size(std::getenv("TM_HIP_CONV_OUTPUTS"), 32, 16);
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
    prepare_forward<Real>(E, op, math, layout);
    if (tried_recv_ || !conv_recv_enabled()) return;
    E.rtc_conv_recv.prepare(E, "convolution receiver", [&](ProgramContext& context) {
      conv::validate(op.host);
      ny_ = int(E.val(op.in[1]).cols);
      // The larger fp64 program spills on gfx1100. Keep each weight
      // derivative within a single part and accumulate the remaining
      // gradients across parts in the order of the model instructions.
      const int terms = conv::partition_size(std::getenv("TM_HIP_CONV_TERMS"), 2048, sizeof(Real) == 8 ? 56 : 128);
      const auto parts = conv::receiver_parts(op.host, terms);
      Kernels staged;
      for (auto [first, last] : parts) {
        auto src = conv::receiver<Real>(op.host, ny_, math, layout, first, last);
        if (src.size() > (size_t(1) << 20)) throw std::invalid_argument("HIPRTC receiver source exceeds 1 MiB");
        Request request{std::move(src), "tm_conv_recv.hip", context.target,
                        sizeof(Real) == 4 ? "fp32" : "fp64", {}, context.runtime};
        staged.push_back(std::make_unique<PreparedKernel>(context, E.device, std::move(request), "tm_conv_recv"));
      }
      receiver_ = std::move(staged);
      E.hip_conv_recv_parts += int64_t(receiver_.size());
    });
    tried_recv_ = true;
  }

  bool has_receiver() const { return !receiver_.empty(); }

  template <class Engine, class Op, class Input, class Spline, class Weights>
  bool receiver(Engine& E, Op& op, Input hi, Spline sp, Weights ws, int splits) {
    if (receiver_.empty()) return false;
    check_prior_error();
    int64_t n = E.gv.N;
    const unsigned threads = 64;
    int groups = std::max(1, splits / 2);
    auto& y = E.val(op.in[1]);
    if (y.cols != ny_ || op.gen_rthreads != 32 || n <= 0 ||
        uint64_t(n) > UINT32_MAX / threads / unsigned(groups)) return false;
    auto rows = E.gv.rows();
    void* args[] = {&n, &hi.NH, &sp, &ws, &rows, &hi.snd, &hi.sp, &E.gv.species.p,
                    &E.gv.r.p, &y.data.p, &groups, &hi.H, &E.val(op.out).grad.p, &y.grad.p, &E.val(E.r_id).grad.p};
    for (auto& kernel : receiver_)
      kernel->launch(*E.rtc_conv_recv.context, unsigned(n * groups), threads, args, E.stream);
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
    void* args[] = {&n, &hi.NH, &sp, &ws, &rows, &hi.snd, &hi.sp, &E.gv.species.p,
                    &E.gv.r.p, &y.data.p, &ny, &hi.H, &E.val(op.out).data.p};
    for (auto& kernel : forward_)
      kernel->launch(*E.rtc_conv_fwd.context, unsigned(n * slabs_), threads_, args, E.stream);
    return true;
  }
};

}  // namespace turbomace::hip_detail::rtc
