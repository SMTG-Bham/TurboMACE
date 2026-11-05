#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace turbomace::detail {

// Keep explicitly requested elements and add occupied graph ranges. Owned and
// ghost ranges can both represent the same element, so range ids wrap modulo
// n_elements. The caller invalidates its prepared tables only when this grows.
inline bool extend_present_elements(std::vector<int32_t>& present, const std::vector<int64_t>& elem_ptr,
                                     int n_elements) {
  std::vector<int32_t> need = present;
  for (std::size_t r = 0; r + 1 < elem_ptr.size(); ++r) {
    const int element = int(r % std::size_t(n_elements));
    if (elem_ptr[r + 1] > elem_ptr[r] && !std::binary_search(present.begin(), present.end(), element) &&
        std::find(need.begin(), need.end(), element) == need.end())
      need.push_back(element);
  }
  if (need.size() == present.size()) return false;
  std::sort(need.begin(), need.end());
  present = need;
  return true;
}

}  // namespace turbomace::detail
