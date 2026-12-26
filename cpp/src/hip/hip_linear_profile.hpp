#pragma once

#include <array>
#include <cstddef>
#include <utility>
#include <cstdint>
#include <map>
#include <string>

namespace turbomace::hip_detail {

// Host submissions for one engine. Only populated in the separate TM_PROFILE
// process. Bound the state even when geometry changes on every call.
struct LinearProfile {
  bool enabled = false;
  using Shape = std::array<int64_t, 11>;
  static constexpr std::size_t capacity = 512;
  std::map<Shape, int64_t> shapes;
  int64_t dropped = 0;

  void record(const Shape& key) {
    auto pos = shapes.find(key);
    if (pos != shapes.end()) ++pos->second;
    else if (shapes.size() < capacity) shapes.emplace(key, 1);
    else ++dropped;
  }

  void product(bool element, bool ta, bool tb, int64_t m, int64_t n, int64_t k, int64_t lda,
               int64_t ldb, int64_t ldc, bool add) {
    if (enabled && m && n) record({0, element, ta, tb, m, n, k, lda, ldb, ldc, add});
  }

  void bias(bool element, int64_t m, int64_t n) {
    if (enabled && m && n) record({1, element, 0, 0, m, n, 0, 0, 0, n, 1});
  }

  void report(std::map<std::string, int64_t>& values) const {
    if (!enabled) return;
    values["hip_linear_dropped"] = dropped;
    for (const auto& [shape, count] : shapes) {
      std::string key = "hip_linear_shape";
      for (int64_t field : shape) key += "/" + std::to_string(field);
      values.emplace(std::move(key), count);
    }
  }
};

}  // namespace turbomace::hip_detail
