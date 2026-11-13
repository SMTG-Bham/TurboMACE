#include "hip_subgroup.hpp"

#include <bit>
#include <cassert>
#include <initializer_list>
#include <limits>

using namespace turbomace::hip_detail;

static_assert(sizeof(LaneMask) == 8);
static_assert(logical_mask(0, 32) == 0xffffffffull);
static_assert(logical_mask(32, 64) == 0xffffffff00000000ull);
static_assert(logical_mask(63, 64) == 0xffffffff00000000ull);
static_assert(logical_mask(64, 64) == 0xffffffffull);

int main() {
  for (unsigned width : {32u, 64u}) {
    assert(supported_wave(width));
    for (unsigned thread = 0; thread != 1024; ++thread) {
      const auto mask = logical_mask(thread, width);
      assert(std::popcount(mask) == 32);
      assert(mask & (LaneMask{1} << (thread % width)));
      assert(logical_lane(thread) == (thread & 31u));
      assert(logical_group(thread) == (thread >> 5));
      // Exactly the lanes from this logical group are present, including the upper wave64 half.
      for (unsigned physical_lane = 0; physical_lane != width; ++physical_lane)
        assert(bool(mask & (LaneMask{1} << physical_lane)) == (physical_lane / 32 == (thread % width) / 32));
    }
  }
  for (unsigned invalid : {0u, 1u, 16u, 63u, 128u, std::numeric_limits<unsigned>::max()}) {
    assert(!supported_wave(invalid));
    assert(logical_mask(0, invalid) == 0);
  }
}
