// AlignedAlloc (#297): 64-byte alignment, value-initialising resize unless NoInit, growth keeps the contents, and
// allocators of different value types compare equal.
#include "turbomace/aligned_alloc.hpp"

#include <cassert>
#include <cstdint>
#include <vector>

int main() {
  using V = std::vector<double, turbomace::AlignedAlloc<double>>;
  using U = std::vector<float, turbomace::AlignedAlloc<float, true>>;
  for (size_t n : {size_t(1), size_t(7), size_t(1000), size_t(100000), size_t(1) << 22}) {
    V v;
    v.resize(n);
    assert(reinterpret_cast<uintptr_t>(v.data()) % 64 == 0);
    for (size_t i = 0; i < n; i += 97) assert(v[i] == 0.0);  // value-initialised
    U u(n, 1.0f);
    assert(reinterpret_cast<uintptr_t>(u.data()) % 64 == 0);
    u.resize(n * 2);  // reallocates and keeps the contents
    assert(reinterpret_cast<uintptr_t>(u.data()) % 64 == 0);
    assert(u[n - 1] == 1.0f);
  }
  turbomace::AlignedAlloc<double> a;
  turbomace::AlignedAlloc<int> b(a);
  assert(a == b);
  return 0;
}
