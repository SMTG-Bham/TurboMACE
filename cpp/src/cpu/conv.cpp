// See conv_host.hpp.
#include "conv_host.hpp"

namespace turbomace {

std::unique_ptr<Op> make_conv_op(const std::string& kind, const Params& p) {
  if (kind == "conv") return std::make_unique<ConvOp>(p);
  return nullptr;
}

}  // namespace turbomace
