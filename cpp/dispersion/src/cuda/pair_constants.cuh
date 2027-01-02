// The host pair constants (core/pair_constants.hpp) in the 16-byte aligned device layout.
#pragma once

#include <cmath>
#include <vector>

#include "../core/pair_constants.hpp"
#include "views.cuh"

namespace vanderfast::cuda {

// ``alp3``: a third of the exponent of the three-body damping.
inline std::vector<PairConst> device_pair_constants(const std::vector<PairConstants>& host, double alp3) {
  std::vector<PairConst> out(host.size());
  for (std::size_t k = 0; k < host.size(); ++k) {
    const PairConstants& c = host[k];
    out[k] = PairConst{c.rc_cn, c.kappa, c.r0_6, c.r0_8, c.r0_atm, c.aux, std::pow(c.r0_atm, alp3)};
  }
  return out;
}

}  // namespace vanderfast::cuda
