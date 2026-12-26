// CPU loopback for tests of the ctypes bridge. Addresses stand for host buffers.
#pragma once
#include <cstdint>
#include <cstring>

using synStreamHandle = void*;
enum { synSuccess = 0, DRAM_TO_DRAM = 1 };

extern "C" void* tmg_compute_stream() { return reinterpret_cast<void*>(0x12345678ULL); }

inline int synMemCopyAsync(synStreamHandle stream, uint64_t src, uint64_t bytes, uint64_t dst, int mode) {
  if (stream != tmg_compute_stream() || mode != DRAM_TO_DRAM) return 1;
  std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<void*>(src), bytes);
  return synSuccess;
}
