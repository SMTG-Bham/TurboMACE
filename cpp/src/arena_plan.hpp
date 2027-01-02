#pragma once

#include <algorithm>
#include <array>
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
// lifetime, increasing start then decreasing size, decreasing lifetime then size, and twice the buffers of the fullest
// time first, by decreasing lifetime, then the others as in the first or in the fourth order. First fit by size alone can
// leave a gap at the peak when long-lived and short-lived buffers of similar size interleave. The buffers of the fullest
// time, placed first, have no gaps between them, and no placement is smaller than their sum: the search stops there.
// Every order gives a valid placement (buffers live at the same time never overlap); which one won goes to *which (0-5).
template <class Buffer>
int64_t place_lifetimes_best(std::vector<Buffer>& buffers, int* which = nullptr, int64_t alignment = 1) {
  std::vector<Buffer> best = buffers;
  int64_t best_total = place_lifetimes(best, alignment);
  int best_k = 0;
  const std::size_t n = buffers.size();
  auto len = [&](std::size_t i) { return int64_t(buffers[i].hi) - int64_t(buffers[i].lo) + 1; };
  int64_t peak = 0;
  std::vector<char> full(n, 0);
  for (const Buffer& at : buffers) {  // (some buffer starts at the fullest time)
    int64_t live = 0;
    for (const Buffer& b : buffers)
      if (b.lo <= at.lo && at.lo <= b.hi) live += (b.size + alignment - 1) / alignment * alignment;
    if (live <= peak) continue;
    peak = live;
    for (std::size_t i = 0; i < n; ++i) full[i] = buffers[i].lo <= at.lo && at.lo <= buffers[i].hi;
  }
  for (int k = 1; k <= 5 && best_total > peak; ++k) {
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      const Buffer &x = buffers[a], &y = buffers[b];
      if (k == 1) return double(x.size) * double(len(a)) > double(y.size) * double(len(b));
      if (k == 2) return x.lo != y.lo ? x.lo < y.lo : x.size > y.size;
      if (k >= 4 && full[a] != full[b]) return full[a] > full[b];
      if (k == 4 && !full[a]) return x.size > y.size;
      return len(a) != len(b) ? len(a) > len(b) : x.size > y.size;
    });
    std::vector<Buffer> trial = buffers;
    const int64_t total = place_in_order(trial, order, alignment);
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

// Placements found before, by the sizes and lifetimes they depend on. An engine plans again for every new neighbour list,
// mostly for the same buffers, and then takes their offsets instead of searching again.
class PlacementCache {
 public:
  // search(buffers, which) places the buffers and returns the total, and must always do so in the same way
  template <class Buffer, class Search>
  int64_t place(std::vector<Buffer>& buffers, int* which, Search&& search) {
    key_.clear();
    for (const Buffer& b : buffers) key_.insert(key_.end(), {int64_t(b.size), int64_t(b.lo), int64_t(b.hi)});
    for (const Entry& e : kept_)
      if (e.used && e.key == key_) {
        for (std::size_t i = 0; i < buffers.size(); ++i) buffers[i].off = e.off[i];
        if (which) *which = e.which;
        return e.total;
      }
    Entry& e = kept_[next_];
    next_ = (next_ + 1) % kept_.size();
    e.used = false;
    e.which = 0;
    e.total = search(buffers, &e.which);
    e.key = key_;
    e.off.clear();
    for (const Buffer& b : buffers) e.off.push_back(b.off);
    e.used = true;
    if (which) *which = e.which;
    return e.total;
  }

 private:
  struct Entry {
    bool used = false;
    std::vector<int64_t> key, off;
    int64_t total = 0;
    int which = 0;
  };
  // A call places up to three sets (the estimate, and the arena without and with the ops' workspaces), other ones with
  // gradients than without
  std::array<Entry, 8> kept_;
  std::size_t next_ = 0;
  std::vector<int64_t> key_;
};

}  // namespace turbomace::detail
