#include "arena_plan.hpp"

#include <cassert>
#include <random>

namespace {

struct Buffer { int64_t size, lo, hi, off = -1; };

// Independent small-case oracle: scan aligned candidate offsets one by one,
// rather than construct and merge the occupied ranges used by the planner.
int64_t brute_first_fit(std::vector<Buffer>& buffers, int64_t alignment) {
  std::vector<std::size_t> order(buffers.size());
  std::iota(order.begin(), order.end(), std::size_t(0));
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return buffers[a].size > buffers[b].size;
  });
  auto extent = [alignment](int64_t n) { return (n + alignment - 1) / alignment * alignment; };
  int64_t top = 0;
  for (std::size_t i : order) {
    auto& b = buffers[i];
    int64_t off = 0;
    for (;; off += alignment) {
      bool free = true;
      for (const auto& other : buffers)
        if (other.off >= 0 && other.lo <= b.hi && b.lo <= other.hi && extent(b.size) > 0 &&
            extent(other.size) > 0 && off < other.off + extent(other.size) && other.off < off + extent(b.size))
          free = false;
      if (free) break;
    }
    b.off = off;
    top = std::max(top, off + extent(b.size));
  }
  return top;
}

}  // namespace

int main() {
  std::vector<Buffer> empty;
  assert(turbomace::detail::place_lifetimes(empty) == 0);
  std::vector<Buffer> touching{{8, 0, 1}, {4, 1, 2}, {4, 2, 3}};
  assert(turbomace::detail::place_lifetimes(touching) == 12);
  assert(touching[0].off == 0 && touching[1].off == 8 && touching[2].off == 0);
  std::vector<Buffer> padded{{7, 0, 0}, {8, 0, 0}, {7, 0, 0}};
  assert(turbomace::detail::place_lifetimes(padded, 8) == 24);
  assert(padded[0].off == 8 && padded[1].off == 0 && padded[2].off == 16);
  std::mt19937 random(7);
  for (int alignment : {1, 4, 8})
    for (int trial = 0; trial < 100; ++trial) {
      std::vector<Buffer> actual;
      for (int j = 0; j < 16; ++j) {
        const int64_t lo = int64_t(random() % 6);
        actual.push_back({int64_t(random() % 14), lo, lo + int64_t(random() % 4)});
      }
      auto expected = actual;
      const int64_t top = brute_first_fit(expected, alignment);
      assert(turbomace::detail::place_lifetimes(actual, alignment) == top);
      for (std::size_t j = 0; j < actual.size(); ++j) assert(actual[j].off == expected[j].off);
    }
}
