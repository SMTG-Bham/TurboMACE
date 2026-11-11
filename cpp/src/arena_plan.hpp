#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace turbomace::detail {

// First fit in the given order. Buffers expose size, inclusive lifetime endpoints lo/hi, and an output off, all in
// caller units. Padding affects occupied ranges, not sort order.
template <class Buffer>
int64_t place_in_order(std::vector<Buffer>& buffers, const std::vector<std::size_t>& order, int64_t alignment = 1) {
  auto padded = [alignment](int64_t size) { return (size + alignment - 1) / alignment * alignment; };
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

// First fit in stable, decreasing logical-size order. Padding affects occupied ranges, not sort order (the CPU
// planner relies on that distinction); CUDA passes already padded sizes with alignment = 1.
template <class Buffer>
int64_t place_lifetimes(std::vector<Buffer>& buffers, int64_t alignment = 1) {
  std::vector<std::size_t> order(buffers.size());
  std::iota(order.begin(), order.end(), std::size_t(0));
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return buffers[a].size > buffers[b].size;
  });
  return place_in_order(buffers, order, alignment);
}

// The smallest of first fit in a few orders: decreasing size (place_lifetimes, kept on ties), decreasing size times
// lifetime, increasing start then decreasing size, and decreasing lifetime then size. First fit by size alone can
// leave a gap at the peak when long-lived and short-lived buffers of similar size interleave. Every order gives a
// valid placement (buffers live at the same time never overlap); which one won goes to *which (0-3).
template <class Buffer>
int64_t place_lifetimes_best(std::vector<Buffer>& buffers, int* which = nullptr) {
  std::vector<Buffer> best = buffers;
  int64_t best_total = place_lifetimes(best);
  int best_k = 0;
  const std::size_t n = buffers.size();
  auto len = [&](std::size_t i) { return int64_t(buffers[i].hi) - int64_t(buffers[i].lo) + 1; };
  for (int k = 1; k <= 3; ++k) {
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      const Buffer &x = buffers[a], &y = buffers[b];
      if (k == 1) return double(x.size) * double(len(a)) > double(y.size) * double(len(b));
      if (k == 2) return x.lo != y.lo ? x.lo < y.lo : x.size > y.size;
      return len(a) != len(b) ? len(a) > len(b) : x.size > y.size;
    });
    std::vector<Buffer> trial = buffers;
    const int64_t total = place_in_order(trial, order);
    if (total < best_total) {
      best_total = total;
      best = std::move(trial);
      best_k = k;
    }
  }
  buffers = std::move(best);
  if (which) *which = best_k;
  return best_total;
}

}  // namespace turbomace::detail
