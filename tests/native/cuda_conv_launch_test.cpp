#include "cuda_conv_launch.hpp"

#include <cassert>

using turbomace::cuda_detail::ConvSenderLaunch;

int main() {
  constexpr size_t limit = 64 * 1024;
  constexpr ConvSenderLaunch both{limit, limit, limit};
  both.check(limit);
  static_assert(both.use_slabs(199, 40) && !both.use_slabs(200, 40));
  constexpr ConvSenderLaunch slabs{limit, limit + 8, limit};
  slabs.check(32 * 1024);
  static_assert(!slabs.block_fits() && slabs.use_slabs(1000000, 40));
  constexpr ConvSenderLaunch block{limit + 8, limit, limit};
  block.check(32 * 1024);
  static_assert(!block.slabs_fit() && !block.use_slabs(1, 40));

  auto reject = [](ConvSenderLaunch plan, size_t forward) {
    try {
      plan.check(forward);
      assert(false);
    } catch (const std::runtime_error& e) {
      const std::string message = e.what();
      for (size_t bytes : {plan.limit, plan.slab_bytes, plan.block_bytes, forward})
        assert(message.find(std::to_string(bytes)) != std::string::npos);
    }
  };
  reject({limit + 4, limit + 8, limit}, 512);
  reject(both, limit + 4);
}
