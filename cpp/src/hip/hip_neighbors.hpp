#pragma once

#include "hip_resident.hpp"
#include "turbomace/hip_native_neighbors.hpp"
#include <cmath>
#include <limits>

namespace turbomace::hip_detail {

// Private boundary for the ROCm tensor implementation. The system ids are
// clamped and the table, bin offsets and edge starts built by that caller.
struct NeighborBuffers {
  int device = -1;
  std::vector<DeviceSpan> spans;

  NeighborBuffers(int64_t n, int64_t systems, uintptr_t stream) {
    if (n < 1 || systems < 1 || n > INT32_MAX || systems > INT32_MAX)
      throw std::invalid_argument("HIP neighbour counts must be positive and fit int32");
    check_hip(hipGetDevice(&device), "hipGetDevice");
    hipDevice_t owner = -1;
    check_hip(hipStreamGetDevice(reinterpret_cast<hipStream_t>(stream), &owner), "hipStreamGetDevice");
    if (owner != device) throw std::invalid_argument("HIP neighbour stream belongs to another device");
    spans.reserve(14);
  }
  template <class T> void add(uintptr_t p, int64_t count, bool output = false) {
    if (count < 1 || uint64_t(count) > std::numeric_limits<size_t>::max() / sizeof(T))
      throw std::invalid_argument("invalid HIP neighbour buffer size");
    auto span = device_span(p, size_t(count) * sizeof(T), alignof(T), device);
    if (output)
      for (auto previous : spans)
        if (overlaps(span, previous)) throw std::invalid_argument("HIP neighbour output aliases another buffer");
    spans.push_back(span);
  }
};

inline void neighbor_assign(int64_t n, uintptr_t pos, uintptr_t sys, uintptr_t tab, uintptr_t bin,
                            uintptr_t wrap, uintptr_t xw, uintptr_t err, uintptr_t stream, int64_t systems) {
  NeighborBuffers buffers(n, systems, stream);
  buffers.add<double>(pos, 3 * n);
  buffers.add<int64_t>(sys, n);
  buffers.add<NlSys>(tab, systems);
  buffers.add<int64_t>(bin, n, true);
  buffers.add<int32_t>(wrap, 3 * n, true);
  buffers.add<double>(xw, 3 * n, true);
  buffers.add<int32_t>(err, 1, true);
  hip_nl_assign(n, pos, sys, tab, bin, wrap, xw, err, stream);
}

template <bool Receiving = false>
inline void neighbor_pairs(bool fill, int64_t n, uintptr_t pos, uintptr_t sys, uintptr_t tab, uintptr_t bin,
                           uintptr_t wrap, uintptr_t xw, uintptr_t order, uintptr_t starts, double cutoff,
                           bool self, uintptr_t offsets, uintptr_t snd, uintptr_t rcv, uintptr_t shift,
                           uintptr_t err, uintptr_t bad, uintptr_t stream, int64_t limit, int64_t systems,
                           int64_t bins, int64_t edges) {
  NeighborBuffers buffers(n, systems, stream);
  if ((Receiving && fill) || !std::isfinite(cutoff) || cutoff <= 0 || bins < 1 || bins == INT64_MAX ||
      (fill ? (edges < 1 || edges > INT32_MAX) : (edges || snd || rcv || shift)))
    throw std::invalid_argument("invalid HIP neighbour search dimensions or cutoff");
  buffers.add<double>(pos, 3 * n);
  buffers.add<int64_t>(sys, n);
  buffers.add<NlSys>(tab, systems);
  buffers.add<int64_t>(bin, n);
  buffers.add<int32_t>(wrap, 3 * n);
  buffers.add<double>(xw, 3 * n);
  buffers.add<int64_t>(order, n);
  buffers.add<int64_t>(starts, bins + 1);
  buffers.add<int64_t>(offsets, n, !fill);
  buffers.add<int32_t>(err, 1, true);
  buffers.add<int64_t>(bad, 1, true);
  if (fill) {
    buffers.add<int32_t>(snd, edges, true);
    buffers.add<int32_t>(rcv, edges, true);
    buffers.add<int32_t>(shift, 3 * edges, true);
  }
  hip_nl_pairs(fill, n, pos, sys, tab, bin, wrap, xw, order, starts, cutoff, self, offsets,
               snd, rcv, shift, err, bad, stream, limit, Receiving);
}

}  // namespace turbomace::hip_detail
