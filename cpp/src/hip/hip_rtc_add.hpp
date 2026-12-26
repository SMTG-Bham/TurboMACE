#pragma once
#include "hip_rtc_context.hpp"

namespace turbomace::hip_detail::rtc {

using AddContext = ProgramContext;
inline bool add_enabled() { return enabled("TM_HIP_RTC_ADD"); }

inline Request add_request(int64_t width, bool fp32, const std::string& target, int runtime) {
  if (width <= 0 || width > (int64_t(1) << 30)) throw std::invalid_argument("invalid HIPRTC add feature width");
  const std::string scalar = fp32 ? "float" : "double";
  return {"extern \"C\" __global__ void tm_add(long long nodes, const " + scalar + "* a, const " + scalar +
          "* b, " + scalar + "* output) {\n"
          " const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
          " if (i < nodes * " + std::to_string(width) + "LL) output[i] = a[i] + b[i];\n}\n",
          "turbomace_add_w" + std::to_string(width) + ".hip", target, fp32 ? "fp32" : "fp64", {}, runtime};
}

class PreparedAdd {
 public:
  PreparedAdd(std::shared_ptr<AddContext> context, int device, int64_t width, bool fp32)
      : context_(context), module_(device), width_(width), scalar_bytes_(fp32 ? 4 : 8) {
    if (!context_) throw std::invalid_argument("HIPRTC add context is unavailable");
    const auto request = add_request(width, fp32, context_->target, context_->runtime);
    load_program(*context_, module_, request);
  }
  // False means the caller must run its existing output-overwriting generic
  // add. Any failed cleanup or unusable stream propagates instead of fallback.
  bool launch(int64_t nodes, const void* a, const void* b, void* output, hipStream_t stream,
              std::string& diagnostic) {
    if (!usable_) return false;
    check_prior_error();
    if (nodes < 0 || nodes > std::numeric_limits<int64_t>::max() / width_)
      throw std::overflow_error("HIPRTC add size overflow");
    const int64_t count = nodes * width_;
    if (!count) return true;
    if (uint64_t(count) > std::numeric_limits<size_t>::max() / scalar_bytes_)
      throw std::overflow_error("HIPRTC add byte size overflow");
    const size_t bytes = size_t(count) * scalar_bytes_;
    auto overlap = [bytes](const void* left, const void* right) {
      const auto x = reinterpret_cast<uintptr_t>(left), y = reinterpret_cast<uintptr_t>(right);
      return x <= y ? y - x < bytes : x - y < bytes;
    };
    // A failed in-place kernel could damage its input before generic recovery.
    if (overlap(output, a) || overlap(output, b)) return false;
    const uint64_t blocks = (uint64_t(count) + 255) / 256;
    if (blocks > std::numeric_limits<unsigned>::max()) return false;
    DeviceGuard guard(module_.device);
    hipDevice_t owner = -1;
    check_hip(hipStreamGetDevice(stream, &owner), "HIPRTC add caller stream");
    if (owner != module_.device) throw std::invalid_argument("HIPRTC add stream belongs to another device");
    void* arguments[] = {&nodes, &a, &b, &output};
    try {
      module_.launch("tm_add", unsigned(blocks), 1, 1, 256, 1, 1, 0, arguments, stream);
      ++context_->launches;
      return true;
    } catch (const std::exception& error) {
      diagnostic = error.what();
      module_.reset(); // Must succeed before selecting generic work.
      check_hip(hipStreamSynchronize(stream), "HIPRTC add fallback stream drain");
      usable_ = false;
      ++context_->fallbacks;
      return false;
    }
  }
 private:
  std::shared_ptr<AddContext> context_;
  Module module_;
  int64_t width_;
  size_t scalar_bytes_;
  bool usable_ = true;
};

} // namespace turbomace::hip_detail::rtc
