#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace turbomace::cuda_detail {

// The generic backward has two equivalent ways to accumulate a sender's
// channels. A wide input can exhaust shared memory in the per-node block.
// Many instructions can instead make the four partial sums too expensive.
struct ConvSenderLaunch {
  size_t slab_bytes, block_bytes, limit;
  constexpr bool slabs_fit() const { return slab_bytes <= limit; }
  constexpr bool block_fits() const { return block_bytes <= limit; }
  constexpr bool use_slabs(int64_t senders, int sms) const {
    return slabs_fit() && (!block_fits() || senders < 5LL * sms);
  }
  void check(size_t forward_bytes) const {
    if (forward_bytes > limit || (!slabs_fit() && !block_fits()))
      throw std::runtime_error("conv: device allows " + std::to_string(limit) +
                               " shared bytes per block, forward requires " + std::to_string(forward_bytes) +
                               ", sender requires " + std::to_string(slab_bytes) + " (slabs) or " +
                               std::to_string(block_bytes) + " (whole node)");
  }
};

}  // namespace turbomace::cuda_detail
