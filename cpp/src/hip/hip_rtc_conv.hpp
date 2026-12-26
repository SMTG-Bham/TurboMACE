#pragma once
#include "hip_conv_source.hpp"
#include "hip_rtc_program.hpp"

namespace turbomace::hip_detail::rtc {

inline bool conv_fwd_enabled() { return enabled("TM_HIP_RTC_CONV_FWD"); }

class ConvKernels {
  using Kernels = std::vector<std::unique_ptr<PreparedKernel>>;
  Kernels forward_;
  bool tried_fwd_ = false;
  unsigned threads_ = 0, slabs_ = 0;

 public:
  template <class Real, class Engine, class Op>
  void prepare(Engine& E, const Op& op, const char* math, conv::Layout layout) {
    if (tried_fwd_ || !conv_fwd_enabled()) return;
    E.rtc_conv_fwd.prepare(E, "convolution forward", [&](ProgramContext& context) {
      conv::validate(op.host);
      const auto p = detail::pack_conv_schedule<Real>(op.host);
      threads_ = conv::block_threads(op.host);
      slabs_ = unsigned((op.host.C + threads_ - 1) / threads_);
      Kernels staged;
      for (int first = 0; first < p.nco; first += 16) {
        auto src = conv::forward(op.host, p, math, layout, first, std::min(p.nco, first + 16));
        if (src.size() > (size_t(1) << 20)) throw std::invalid_argument("HIPRTC convolution source exceeds 1 MiB");
        Request request{std::move(src), "tm_conv_fwd.hip", context.target,
                        sizeof(Real) == 4 ? "fp32" : "fp64", {}, context.runtime};
        staged.push_back(std::make_unique<PreparedKernel>(context, E.device, std::move(request), "tm_conv_fwd"));
      }
      forward_ = std::move(staged);
    });
    tried_fwd_ = true;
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
