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
  // place_lifetimes_best: valid placements between the most in use at one time and first fit by size
  auto extent = [](int64_t n, int64_t a) { return (n + a - 1) / a * a; };
  for (int alignment : {1, 8})
    for (int trial = 0; trial < 200; ++trial) {
      std::vector<Buffer> by_size;
      for (int j = 0; j < 20; ++j) {
        const int64_t lo = int64_t(random() % 12);
        by_size.push_back({int64_t(random() % 14), lo, lo + int64_t(random() % 6)});
      }
      auto best = by_size;
      const int64_t top = turbomace::detail::place_lifetimes(by_size, alignment);
      const int64_t total = turbomace::detail::place_lifetimes_best(best, nullptr, alignment);
      int64_t peak = 0, end = 0;
      for (int t = 0; t < 18; ++t) {
        int64_t live = 0;
        for (const auto& b : best) live += b.lo <= t && t <= b.hi ? extent(b.size, alignment) : 0;
        peak = std::max(peak, live);
      }
      for (std::size_t i = 0; i < best.size(); ++i) {
        const Buffer& a = best[i];
        assert(a.off >= 0 && a.off % alignment == 0);
        end = std::max(end, a.off + extent(a.size, alignment));
        for (std::size_t j = 0; j < i; ++j) {
          const Buffer& b = best[j];
          assert(a.hi < b.lo || b.hi < a.lo || a.off + extent(a.size, alignment) <= b.off ||
                 b.off + extent(b.size, alignment) <= a.off || !a.size || !b.size);
        }
      }
      assert(end == total && peak <= total && total <= top);
    }
  // The large arrays of MACE-OFF23 small on the CPU: harmonics and their gradient, then two layers' messages. First fit
  // by size leaves a quarter unused.
  std::vector<Buffer> layers{{676, -1, 29}, {676, 24, 32}, {96, 0, 29}, {1536, 2, 3}, {1536, 28, 29}, {1536, 3, 27},
                             {1536, 27, 28}, {96, 4, 12}, {96, 19, 27}, {96, 6, 24}, {96, 24, 25}, {1536, 7, 8},
                             {1536, 23, 24}, {1536, 8, 22}, {1536, 22, 23}};
  auto by_size = layers;
  const int64_t full = 676 + 3 * 96 + 3 * 1536;  // in use at time 22
  assert(turbomace::detail::place_lifetimes(by_size) > full * 6 / 5);
  const auto unplaced = layers;
  assert(turbomace::detail::place_lifetimes_best(layers) == full);

  // PlacementCache: the same buffers get the offsets, total and order of a new search without one, others are searched
  turbomace::detail::PlacementCache cache;
  int searches = 0;
  auto search = [&](std::vector<Buffer>& b, int* which) {
    ++searches;
    return turbomace::detail::place_lifetimes_best(b, which);
  };
  auto cached = [&](const std::vector<Buffer>& asked) {
    auto placed = asked, expected = asked;
    int which = -1, expected_which = -1;
    const int64_t total = cache.place(placed, &which, search);
    assert(total == turbomace::detail::place_lifetimes_best(expected, &expected_which) && which == expected_which);
    for (std::size_t i = 0; i < placed.size(); ++i) assert(placed[i].off == expected[i].off);
  };
  cached(unplaced);
  cached(unplaced);
  assert(searches == 1);
  auto changed = [&](auto&& change) {
    auto other = unplaced;
    change(other);
    return other;
  };
  const std::vector<std::vector<Buffer>> others{
      changed([](auto& b) { b[3].size += 64; }), changed([](auto& b) { b[3].hi += 1; }),
      changed([](auto& b) { b[4].lo -= 1; }), changed([](auto& b) { b.pop_back(); }), {}};
  for (const auto& other : others) cached(other);
  assert(searches == 6);
  for (const auto& other : others) cached(other);
  cached(unplaced);
  assert(searches == 6);
  for (int64_t k = 1; k <= 8; ++k) cached(changed([&](auto& b) { b[0].size += k; }));
  assert(searches == 14);
  cached(unplaced);  // (its place was taken by then)
  assert(searches == 15);
}
