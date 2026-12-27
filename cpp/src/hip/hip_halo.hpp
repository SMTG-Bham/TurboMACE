#pragma once

// The HIP exchange takes packed device buffers and a synchronous transport
// callback. Validate the supplied rows before the device maps them through
// the prepared graph's inverse permutation.
#include "hip_resident.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace turbomace::hip_detail {

struct HaloBuffers {
  DeviceSpan send{}, recv{};
  bool active() const { return send.bytes != 0; }
  void check_disjoint(DeviceSpan span) const {
    if (overlaps(send, span) || overlaps(recv, span))
      throw std::invalid_argument("HIP halo buffers overlap an input or output");
  }
};

inline int64_t halo_count(const std::vector<int64_t>& offsets) {
  if (offsets.empty() || offsets.front() != 0 || !std::is_sorted(offsets.begin(), offsets.end()) ||
      offsets.back() > std::numeric_limits<int32_t>::max())
    throw std::invalid_argument("HIP halo needs nondecreasing int32 prefix offsets starting at zero");
  return offsets.back();
}

inline void unique_halo_rows(int32_t* begin, int32_t* end, int64_t lo, int64_t hi) {
  if (begin == end) return;
  std::sort(begin, end);  // only the validation copy, never the caller's packing order
  if (*begin < lo || end[-1] >= hi)
    throw std::invalid_argument("HIP halo send rows must be owned and receive rows must be ghosts");
  if (std::adjacent_find(begin, end) != end)
    throw std::invalid_argument("duplicate HIP halo receive row or duplicate send row within one peer");
}

template <class Feature>
HaloBuffers check_halo(ResidentState& resident, hipStream_t stream, int64_t owned, int64_t total,
                       const std::vector<int64_t>& send_off, uintptr_t send_idx,
                       const std::vector<int64_t>& recv_off, uintptr_t recv_idx,
                       uintptr_t sendbuf, uintptr_t recvbuf, int64_t capacity) {
  const int device = resident.device;
  const int64_t ns = halo_count(send_off), nr = halo_count(recv_off);
  if (send_off.size() != recv_off.size() || nr != total - owned)
    throw std::invalid_argument("HIP halo needs matching peer counts and exactly one receive row per ghost");
  if (capacity < std::max<int64_t>({ns, nr, 1}) || capacity > INT64_MAX / int64_t(2 * sizeof(Feature)))
    throw std::invalid_argument("HIP halo capacity must fit at least one column and both buffers");
  const size_t bytes = size_t(capacity) * sizeof(Feature);
  HaloBuffers halo{device_span(sendbuf, bytes, alignof(Feature), device),
                   device_span(recvbuf, bytes, alignof(Feature), device)};
  if (overlaps(halo.send, halo.recv)) throw std::invalid_argument("HIP halo buffers must be disjoint");
  halo.check_disjoint(device_span(send_idx, size_t(ns) * 4, 4, device));
  halo.check_disjoint(device_span(recv_idx, size_t(nr) * 4, 4, device));

  std::vector<int32_t> sent(static_cast<size_t>(ns)), received(static_cast<size_t>(nr));
  auto download = [stream](std::vector<int32_t>& rows, uintptr_t src) {
    if (!rows.empty()) check_hip(hipMemcpyAsync(rows.data(), reinterpret_cast<const void*>(src),
                                                rows.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream),
                                "hipMemcpyAsync halo rows");
  };
  try {
    download(sent, send_idx);
    download(received, recv_idx);
    check_hip(hipStreamSynchronize(stream), "hipStreamSynchronize halo rows");
  } catch (...) {
    resident.drain_before_release(stream);
    throw;
  }
  // One thread adds each returned gradient in a peer segment. A row
  // shared by different peers is valid because peer kernels run in order.
  if (ns) {
    for (size_t p = 1; p < send_off.size(); ++p)
      unique_halo_rows(sent.data() + send_off[p - 1], sent.data() + send_off[p], 0, owned);
  }
  if (nr) unique_halo_rows(received.data(), received.data() + nr, owned, total);
  return halo;
}

}  // namespace turbomace::hip_detail
