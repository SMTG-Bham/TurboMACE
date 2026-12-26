#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace turbomace::hip_detail::linear {

// No performance cutover is implicit. The limit applies to every row-major
// product in the operation, including the 2*l+1 components of each node.
inline int row_limit(const char* setting) {
  if (!setting || !*setting) return 0;
  int rows = 0;
  for (const char* p = setting; *p; ++p) {
    if (*p < '0' || *p > '9' || (rows = rows * 10 + (*p - '0')) > 256)
      throw std::invalid_argument("TM_HIP_LINEAR_ROWS must be an integer from 0 to 256");
  }
  return rows;
}

// Check the actual device and the explicit images in the build. An ISA
// listed with feature restrictions is eligible only on an exact match.
inline bool supported(std::string_view device, int wave, std::string_view images) {
  const auto arch = device.substr(0, device.find(':'));
  if (!((arch == "gfx90a" && wave == 64) || (arch == "gfx1100" && wave == 32))) return false;
  while (!images.empty()) {
    const auto end = images.find(',');
    const auto image = images.substr(0, end);
    if (image == arch || image == device) return true;
    if (end == std::string_view::npos) break;
    images.remove_prefix(end + 1);
  }
  return false;
}

constexpr int rows = 8, cols = 32, depth = 16, threads = 128;
constexpr int max_groups = 16, max_terms = 24, max_width = 512;

template <class Real>
struct Term {
  const Real* x;
  const Real* w;
  int k;
};

template <class Real>
struct Group {
  Real* y;
  int m, n, first, end, block_end;
};

// One group owns one block of output channels and one contiguous element
// range. Its terms are added in path order. No mutable device descriptors.
template <class Real>
struct Batch {
  Term<Real> terms[max_terms];
  Group<Real> groups[max_groups];
  int term_count, group_count, blocks;
  bool accumulate;
};

static_assert(std::is_trivially_copyable_v<Batch<double>> && sizeof(Batch<double>) <= 2048);

// Build the complete plan before enqueueing anything. Retain hipBLAS for
// uncovered blocks, partial ranges, large maps or descriptor overflow.
template <bool Backward, class Real, class Linear, class Graph>
bool plan(Batch<Real>& batch, const Linear& op, const Graph& graph, int elements, int limit,
          const Real* x, Real* y, bool accumulate) {
  using std::size_t;
  const int64_t nodes = graph.N;
  if (limit <= 0 || limit > 256 || nodes <= 0 || !x || !y || x == y || op.paths.empty() ||
      op.paths.size() > max_terms || op.paths.size() != op.W.size()) return false;
  const auto& src = Backward ? op.ir_out.b : op.ir_in.b;
  const auto& dst = Backward ? op.ir_in.b : op.ir_out.b;
  if (dst.empty() || dst.size() > max_groups || src.empty()) return false;
  const auto& ranges = graph.elem_ptr_h;
  if (op.per_elem && (elements <= 0 || ranges.size() < 2 || ranges.front() || ranges.back() != nodes))
    return false;
  const size_t count = op.per_elem ? ranges.size() - 1 : 1;
  // At least one group per nonempty range, each covering <= limit nodes.
  if (nodes > int64_t(limit) * max_groups) return false;
  batch.accumulate = accumulate;
  batch.term_count = batch.group_count = batch.blocks = 0;
  for (size_t e = 0; e < count; ++e) {
    const int64_t begin = op.per_elem ? ranges[e] : 0;
    const int64_t end = op.per_elem ? ranges[e + 1] : nodes;
    if (begin == end) continue;
    if (begin < 0 || end <= begin || end > nodes || end - begin > limit) return false;
    const int64_t species = op.per_elem ? int64_t(e % size_t(elements)) : 0;
    for (size_t b = 0; b < dst.size(); ++b) {
      const auto& out = dst[b];
      if (batch.group_count == max_groups || out.l < 0 || out.l > limit / 2 || out.off < 0 ||
          out.mul < 1 || out.mul > max_width) return false;
      const int dim = 2 * out.l + 1;
      const int m = int(end - begin) * dim;
      if (m > limit) return false;
      const int first = batch.term_count;
      for (size_t p = 0; p < op.paths.size(); ++p) {
        const auto& path = op.paths[p];
        const size_t s = size_t(Backward ? path.second : path.first);
        const size_t d = size_t(Backward ? path.first : path.second);
        if (s >= src.size() || d >= dst.size()) return false;
        if (d != b) continue;
        const auto& in = src[s];
        if (batch.term_count == max_terms || in.l != out.l || in.off < 0 || in.mul < 1 || in.mul > max_width ||
            !op.W[p].p || op.W[p].n < size_t((species + 1) * in.mul * out.mul)) return false;
        batch.terms[batch.term_count++] = {
            x + nodes * in.off + begin * dim * in.mul, op.W[p].p + species * in.mul * out.mul, in.mul};
      }
      if (batch.term_count == first) return false;
      batch.blocks += ((m + rows - 1) / rows) * ((out.mul + cols - 1) / cols);
      batch.groups[batch.group_count++] = {
          y + nodes * out.off + begin * dim * out.mul, m, out.mul, first, batch.term_count, batch.blocks};
    }
  }
  return batch.group_count != 0;
}

}  // namespace turbomace::hip_detail::linear
