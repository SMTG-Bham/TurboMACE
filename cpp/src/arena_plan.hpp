#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace turbomace::detail {

// First fit in stable, decreasing logical-size order. Buffers expose size,
// inclusive lifetime endpoints lo/hi, and an output off, all in caller units.
// Padding affects occupied ranges, not sort order (the CPU planner relies on
// that distinction); CUDA passes already padded sizes with alignment = 1.
template <class Buffer>
int64_t place_lifetimes(std::vector<Buffer>& buffers, int64_t alignment = 1) {
  auto padded = [alignment](int64_t size) { return (size + alignment - 1) / alignment * alignment; };
  std::vector<std::size_t> order(buffers.size());
  std::iota(order.begin(), order.end(), std::size_t(0));
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return buffers[a].size > buffers[b].size;
  });
  std::vector<std::size_t> placed;
  int64_t total = 0;
  for (std::size_t i : order) {
    Buffer& b = buffers[i];
    std::vector<std::pair<int64_t, int64_t>> busy;
    for (std::size_t j : placed) {
      const Buffer& other = buffers[j];
      if (other.lo <= b.hi && b.lo <= other.hi)
        busy.push_back({other.off, other.off + padded(other.size)});
    }
    std::sort(busy.begin(), busy.end());
    int64_t off = 0;
    for (const auto& [begin, end] : busy) {
      if (off + padded(b.size) <= begin) break;
      off = std::max(off, end);
    }
    b.off = off;
    total = std::max(total, off + padded(b.size));
    placed.push_back(i);
  }
  return total;
}

}  // namespace turbomace::detail
