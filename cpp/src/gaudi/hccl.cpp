// Optional HCCL entry points for the Gaudi2 domain halo (#433). Keep hcclUniqueId and
// the data-type and status enums on the SDK side of the ctypes boundary.
#include <hccl.h>
#include <synapse_api.h>

#include <cstdint>
#include <cstring>

#define TMG_HCCL_API extern "C" __attribute__((visibility("default")))

TMG_HCCL_API uint64_t tmg_hccl_id_size() { return sizeof(hcclUniqueId); }

TMG_HCCL_API int tmg_hccl_id(void* dst) {
  hcclUniqueId id{};
  const auto rc = hcclGetUniqueId(&id);
  if (rc == hcclSuccess) std::memcpy(dst, &id, sizeof(id));
  return rc;
}

TMG_HCCL_API int tmg_hccl_init(void** out, const void* src, int size, int rank) {
  hcclUniqueId id{};
  std::memcpy(&id, src, sizeof(id));
  hcclComm_t comm = nullptr;
  const auto rc = hcclCommInitRank(&comm, size, id, rank);
  if (rc == hcclSuccess) *out = comm;
  return rc;
}

TMG_HCCL_API int tmg_hccl_destroy(void* comm) {
  return hcclCommDestroy(static_cast<hcclComm_t>(comm));
}

TMG_HCCL_API int tmg_hccl_exchange(void* handle, synStreamHandle stream, int rank, int dirs, uint64_t cols,
                                  uint64_t send, const int64_t* so, const int32_t* dst,
                                  uint64_t recv, const int64_t* ro, const int32_t* src) {
  // The same direction pairs with itself. Skip empty segments, and copy local images on
  // the stream before starting an HCCL group. Offsets count rows, addresses count bytes.
  const uint64_t bytes = sizeof(float) * cols;
  bool remote = false;
  for (int d = 0; d < dirs; ++d) {
    if (dst[d] == rank) {
      if (src[d] != rank || so[d + 1] - so[d] != ro[d + 1] - ro[d]) return -1;
      const auto n = (so[d + 1] - so[d]) * bytes;
      if (n && synMemCopyAsync(stream, send + so[d] * bytes, n, recv + ro[d] * bytes, DRAM_TO_DRAM) != synSuccess)
        return -2;
    } else if (so[d + 1] != so[d] || ro[d + 1] != ro[d]) {
      remote = true;
    }
  }
  if (!remote) return 0;

  // Keep the posting order of Comm.exchange even when two directions go to the same peer.
  const auto comm = static_cast<hcclComm_t>(handle);
  auto rc = hcclGroupStart();
  if (rc != hcclSuccess) return rc;
  for (int d = 0; d < dirs && rc == hcclSuccess; ++d) {
    const auto n = (so[d + 1] - so[d]) * cols;
    if (n && dst[d] != rank)
      rc = hcclSend(reinterpret_cast<const void*>(send + so[d] * bytes), n, hcclFloat32, dst[d], comm, stream);
  }
  for (int d = 0; d < dirs && rc == hcclSuccess; ++d) {
    const auto n = (ro[d + 1] - ro[d]) * cols;
    if (n && src[d] != rank)
      rc = hcclRecv(reinterpret_cast<void*>(recv + ro[d] * bytes), n, hcclFloat32, src[d], comm, stream);
  }
  // Balance a successful group start even on a failed send or receive.
  const auto end = hcclGroupEnd();
  return rc == hcclSuccess ? end : rc;
}
