// Radial functions (CPU backend): see radial_host.hpp.
#include "radial_host.hpp"

namespace turbomace {

TM_PREC_BEGIN
RadialFn* get_radial(Engine& eng, int value_id) {
  auto* p = static_cast<RadialFn*>(eng.val(value_id).provider);
  if (!p) throw std::runtime_error("value is not a radial function");
  return p;
}

std::unique_ptr<Op> make_radial_op(const std::string& kind, const Params& p) {
  if (kind == "radial") return std::make_unique<RadialOp>(p);
  return nullptr;
}

TM_PREC_END

}  // namespace turbomace
