#include "graph_metadata.hpp"

#include <cassert>

int main() {
  using turbomace::detail::extend_present_elements;
  std::vector<int32_t> present{1, 3};
  // Owned ranges contain 0 and 2; ghost ranges contain 0 and 1. Requested
  // element 3 stays present even though no graph range contains it.
  const std::vector<int64_t> ranges{0, 1, 1, 2, 2, 3, 4, 4, 4};
  assert(extend_present_elements(present, ranges, 4));
  assert((present == std::vector<int32_t>{0, 1, 2, 3}));
  assert(!extend_present_elements(present, ranges, 4));
  std::vector<int32_t> repeated{1, 1};
  assert(!extend_present_elements(repeated, {0, 0, 1, 1, 1}, 4));
  assert((repeated == std::vector<int32_t>{1, 1}));
  assert(!extend_present_elements(present, {0, 0, 0, 0, 0}, 4));
  std::vector<int32_t> empty;
  assert(!extend_present_elements(empty, {0}, 0));
}
