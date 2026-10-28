// See symcon_host.hpp.
#include "symcon_host.hpp"

namespace turbomace {

TM_PREC_BEGIN
std::unique_ptr<Op> make_symcon_op(const std::string& kind, const Params& p) {
  if (kind == "symcon") return std::make_unique<SymconOp>(p);
  return nullptr;
}

TM_PREC_END

}  // namespace turbomace
