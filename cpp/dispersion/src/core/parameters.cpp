#include "vanderfast/parameters.hpp"

#include <cfloat>
#include <cmath>
#include <cstring>
#include <string>

#include "vanderfast/error.hpp"

namespace vanderfast {

void D3Parameters::validate() const {
  const double values[] = {s6, s8, a1, a2, s9, alp, cutoffs.cn, cutoffs.disp2, cutoffs.disp3};
  for (double value : values) {
    if (!std::isfinite(value)) fail(ErrorCode::InvalidParameter, "parameters must be finite");
  }
  if (alp <= 0.0) fail(ErrorCode::InvalidParameter, "alp must be positive");
  if (damping < kRational || damping > kZeroModified) fail(ErrorCode::InvalidParameter, "unknown damping");
  if (!std::isfinite(rs6) || !std::isfinite(rs8) || !std::isfinite(d) || !std::isfinite(bet)) {
    fail(ErrorCode::InvalidParameter, "parameters must be finite");
  }
  if ((damping == kZero || damping == kZeroModified) && (rs6 <= 0.0 || (s8 != 0.0 && rs8 <= 0.0))) {
    fail(ErrorCode::InvalidParameter, "rs6 and rs8 must be positive");
  }
  if (damping == kD2 && (d <= 0.0 || s9 != 0.0)) fail(ErrorCode::InvalidParameter, "D2 needs d > 0 and no ATM");
  if (cutoffs.cn <= 0.0 || cutoffs.disp2 <= 0.0 || cutoffs.disp3 <= 0.0) {
    fail(ErrorCode::InvalidParameter, "cutoffs must be positive");
  }
}

bool D3Parameters::pair_active() const noexcept {
  return !(std::fabs(s6) < DBL_EPSILON && std::fabs(s8) < DBL_EPSILON);
}

bool D3Parameters::atm_active() const noexcept { return std::fabs(s9) >= DBL_EPSILON; }

std::uint64_t D3Parameters::fingerprint() const noexcept {
  // FNV-1a over the exact bit patterns of every value.
  const double values[] = {s6, s8, a1, a2, s9, alp, cutoffs.cn, cutoffs.disp2, cutoffs.disp3};
  std::uint64_t hash = 1469598103934665603ull;
  for (double value : values) {
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    for (int byte = 0; byte < 8; ++byte) {
      hash ^= (bits >> (8 * byte)) & 0xffu;
      hash *= 1099511628211ull;
    }
  }
  return hash;
}

}  // namespace vanderfast
