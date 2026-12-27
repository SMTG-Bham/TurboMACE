#include "turbomace/subnormal.hpp"

#include <cassert>
#include <cmath>
#include <limits>

using turbomace::nonzero_in_fp32;

int main() {
  constexpr double tie = 0x1p-150;
  static_assert(!nonzero_in_fp32(0.) && !nonzero_in_fp32(-0.));
  static_assert(!nonzero_in_fp32(tie) && !nonzero_in_fp32(-tie));
  static_assert(nonzero_in_fp32(0x1p-149) && nonzero_in_fp32(-0x1p-149));
  for (double sign : {-1., 1.}) {
    assert(!nonzero_in_fp32(sign * std::nextafter(tie, 0.)));
    assert(nonzero_in_fp32(sign * std::nextafter(tie, 1.)));
    assert(nonzero_in_fp32(sign * std::numeric_limits<double>::infinity()));
  }
  assert(nonzero_in_fp32(std::numeric_limits<double>::quiet_NaN()));
}
