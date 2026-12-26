// A test double that pairs peer messages in posting order. Never shipped with the backend.
#pragma once
#include <cstdint>
#include <cstring>
#include <deque>
#include <utility>
#include <vector>

using hcclComm_t = void*;
struct hcclUniqueId { int seed; char padding[57]; };
enum { hcclSuccess = 0, hcclFloat32 = 7 };
extern "C" void* tmg_compute_stream();
inline int hcclGetUniqueId(hcclUniqueId* id) { id->seed = 512; return 0; }
inline int live = 0;
inline int hcclCommInitRank(hcclComm_t* out, int size, hcclUniqueId id, int rank) {
  if (id.seed != 512 || rank < 0 || rank >= size) return 1;
  *out = &live;
  live++;
  return 0;
}
inline int hcclCommDestroy(hcclComm_t comm) {
  if (comm != &live || !live) return 2;
  --live;
  return 0;
}
extern "C" int tmg_live_count() { return live; }
inline bool opened = false;
inline std::deque<std::pair<int, std::vector<float>>> messages;
inline int hcclGroupStart() {
  if (opened) return 3;
  opened = true;
  return 0;
}
inline int hcclGroupEnd() {
  if (!opened) return 4;
  opened = false;
  const bool ok = messages.empty();
  messages.clear();
  return ok ? 0 : 5;
}
inline int hcclSend(const void* p, size_t n, int dtype, int peer, hcclComm_t comm, void* stream) {
  if (!opened || !n || peer == 0 || dtype != hcclFloat32 || comm != &live || stream != tmg_compute_stream()) return 6;
  const float* x = static_cast<const float*>(p);
  messages.emplace_back(peer, std::vector<float>(x, x + n));
  return 0;
}
inline int hcclRecv(void* p, size_t n, int dtype, int peer, hcclComm_t comm, void* stream) {
  if (!opened || messages.empty() || peer == 0 || dtype != hcclFloat32 || comm != &live ||
      stream != tmg_compute_stream() || messages.front().first != peer || messages.front().second.size() != n) return 7;
  std::memcpy(p, messages.front().second.data(), sizeof(float) * n);
  messages.pop_front();
  return 0;
}
