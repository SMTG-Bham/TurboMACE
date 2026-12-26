#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <numeric>
#include <tuple>
#include <vector>

namespace turbomace::hip_detail {

inline bool reverse_requested() {
  auto is = [](const char* key, const char* setting) {
    const auto* value = std::getenv(key);
    return value && std::string_view(value) == setting;
  };
  return is("TM_HIP_CONV_REVERSE", "1") && is("TM_HIP_RTC_CONV_RECV", "1") &&
         !is("TM_JIT", "0") && !is("TM_HIP_CONV_GHBUF", "1") && !is("TM_HIP_CONV_LOC", "1");
}

// Host-array trial only. For Cartesian shifts the edge (s,n,h) has the
// negated vector of (n,s,-h) for every position update. Require a unique
// partner, including for periodic self images. A topology version covers
// endpoints but NOT the shifts, so validate the pairing on every call.
class ReversePairs {
  std::vector<int32_t> forward_, reverse_;
  int64_t serial_ = -1;

 public:
  int64_t checks = 0, sorts = 0, rejected = 0;

  int64_t bytes() const {
    return int64_t(sizeof(int32_t) * (forward_.capacity() + reverse_.capacity()));
  }

  void release() {
    serial_ = -1;
    std::vector<int32_t>().swap(forward_);
    std::vector<int32_t>().swap(reverse_);
  }

  bool check(int64_t serial, int64_t nodes, int64_t edges, const int32_t* sender,
             const int32_t* receiver, const double* shifts) {
    ++checks;
    auto reject = [&] { ++rejected; return false; };
    if (serial < 0 || nodes <= 0 || edges <= 0 || edges > (1 << 20) || edges % 2 ||
        !sender || !receiver || !shifts)
      return reject();
    for (int64_t i = 0; i < edges; ++i) {
      if (sender[i] < 0 || sender[i] >= nodes || receiver[i] < 0 || receiver[i] >= nodes)
        return reject();
      for (int j = 0; j < 3; ++j)
        if (!std::isfinite(shifts[3*i+j])) return reject();
    }
    auto key = [&](int32_t i, bool reverse) {
      const double* h = shifts + 3*i;
      return reverse ? std::make_tuple(receiver[i],sender[i],-h[0],-h[1],-h[2])
                     : std::make_tuple(sender[i],receiver[i],h[0],h[1],h[2]);
    };
    auto valid = [&] {
      for (int64_t i = 0; i < edges; ++i) {
        if (forward_[i] == reverse_[i] || key(forward_[i],false) != key(reverse_[i],true)) return false;
        if (i && !(key(forward_[i-1],false) < key(forward_[i],false))) return false;
      }
      return true;
    };
    if (serial == serial_ && forward_.size() == size_t(edges) && valid()) return true;
    serial_ = -1;
    ++sorts;
    // At most two arrays of one million int32s, including after a resize.
    if (forward_.size() != size_t(edges) || reverse_.size() != size_t(edges)) {
      release();
      forward_.resize(size_t(edges));
      reverse_.resize(size_t(edges));
    }
    auto order = [&](auto& ids, bool reverse) {
      std::iota(ids.begin(), ids.end(), 0);
      std::sort(ids.begin(), ids.end(), [&](auto a, auto b) { return key(a,reverse) < key(b,reverse); });
    };
    order(forward_,false);
    order(reverse_,true);
    if (!valid()) return reject();
    serial_ = serial;
    return true;
  }
};

// A per-pair grid is indexed by the same table id. Ordered species inputs
// can have different tables and therefore different weights for the reverse.
template <class Radial>
bool reciprocal_spline(const Radial* radial) {
  if (!radial || radial->exact || !radial->sp.table) return false;
  const auto& table = radial->host.pair_table;
  const int64_t n = radial->host.n_el;
  if (n <= 0 || n > INT32_MAX || table.size() != size_t(n*n)) return false;
  for (int64_t a = 0; a < n; ++a)
    for (int64_t b = 0; b < a; ++b)
      if (table[a*n+b] != table[b*n+a]) return false;
  return true;
}

}  // namespace turbomace::hip_detail
