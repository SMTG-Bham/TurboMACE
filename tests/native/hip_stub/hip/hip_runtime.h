// Host-only stand-in for ownership tests. This is not a HIP runtime or compiler check.
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>

enum hipError_t { hipSuccess = 0, hipErrorInvalidValue = 1, hipErrorOutOfMemory = 2, hipErrorNoDevice = 100 };
enum hipMemcpyKind { hipMemcpyHostToDevice, hipMemcpyDeviceToHost };
struct TestHipStream { int device; };
using hipStream_t = TestHipStream*;
inline constexpr unsigned hipStreamNonBlocking = 1;
struct hipDeviceProp_t {
  char name[256];
  char gcnArchName[256];
  int warpSize;
  size_t totalGlobalMem;
};

namespace hip_test {
struct Allocation { size_t bytes; int device; };
inline std::unordered_map<void*, Allocation> allocations;
inline std::unordered_map<hipStream_t, int> streams;
inline size_t malloc_calls = 0, free_calls = 0, stream_creates = 0, stream_destroys = 0;
inline int current_device = 0;
inline int device_count = 2;
inline int runtime_version = 70000000;
inline hipError_t last_error = hipSuccess;
inline std::string fail_operation;
inline hipError_t failure = hipErrorInvalidValue;

inline hipError_t maybe_fail(const char* operation) {
  if (fail_operation != operation) return hipSuccess;
  fail_operation.clear();
  return last_error = failure;
}
inline void inject(const char* operation, hipError_t result = hipErrorInvalidValue) {
  fail_operation = operation;
  failure = result;
}
inline void recover_orphan(void* pointer) {
  assert(allocations.erase(pointer) == 1);
  std::free(pointer);
}
}  // namespace hip_test

inline const char* hipGetErrorString(hipError_t) { return "injected HIP failure"; }
inline hipError_t hipGetLastError() { return std::exchange(hip_test::last_error, hipSuccess); }
inline hipError_t hipGetDeviceCount(int* count) {
  if (const auto result = hip_test::maybe_fail("hipGetDeviceCount"); result != hipSuccess) return result;
  *count = hip_test::device_count;
  return hipSuccess;
}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* properties, int device) {
  if (const auto result = hip_test::maybe_fail("hipGetDeviceProperties"); result != hipSuccess) return result;
  assert(device >= 0 && device < hip_test::device_count);
  std::snprintf(properties->name, sizeof(properties->name), "Mock AMD GPU %d", device);
  std::snprintf(properties->gcnArchName, sizeof(properties->gcnArchName), "%s", device == 0 ? "gfx90a" : "gfx1100");
  properties->warpSize = device == 0 ? 64 : 32;
  properties->totalGlobalMem = size_t(16) << 30;
  return hipSuccess;
}
inline hipError_t hipRuntimeGetVersion(int* version) {
  if (const auto result = hip_test::maybe_fail("hipRuntimeGetVersion"); result != hipSuccess) return result;
  *version = hip_test::runtime_version;
  return hipSuccess;
}
inline hipError_t hipGetDevice(int* device) {
  if (const auto result = hip_test::maybe_fail("hipGetDevice"); result != hipSuccess) return result;
  *device = hip_test::current_device;
  return hipSuccess;
}
inline hipError_t hipSetDevice(int device) {
  if (const auto result = hip_test::maybe_fail("hipSetDevice"); result != hipSuccess) return result;
  assert(device >= 0 && device < 4);
  hip_test::current_device = device;
  return hipSuccess;
}
inline hipError_t hipMemGetInfo(size_t* free, size_t* total) {
  if (const auto result = hip_test::maybe_fail("hipMemGetInfo"); result != hipSuccess) return result;
  *total = size_t(16) << 30;
  *free = size_t(8 + hip_test::current_device) << 30;
  return hipSuccess;
}
inline hipError_t hipMalloc(void** pointer, size_t bytes) {
  ++hip_test::malloc_calls;
  if (const auto result = hip_test::maybe_fail("hipMalloc"); result != hipSuccess) return result;
  // Record large capacity requests without allocating tens of MiB in a host-only test.
  *pointer = std::malloc(std::min(bytes, size_t(4096)));
  assert(*pointer);
  hip_test::allocations.emplace(*pointer, hip_test::Allocation{bytes, hip_test::current_device});
  return hipSuccess;
}
inline hipError_t hipFree(void* pointer) {
  ++hip_test::free_calls;
  assert(hip_test::allocations.at(pointer).device == hip_test::current_device);
  if (const auto result = hip_test::maybe_fail("hipFree"); result != hipSuccess) return result;
  hip_test::allocations.erase(pointer);
  std::free(pointer);
  return hipSuccess;
}
inline hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind direction) {
  if (const auto result = hip_test::maybe_fail("hipMemcpy"); result != hipSuccess) return result;
  void* device_pointer = direction == hipMemcpyHostToDevice ? dst : const_cast<void*>(src);
  const auto allocation = hip_test::allocations.at(device_pointer);
  assert(allocation.device == hip_test::current_device);
  assert(bytes <= allocation.bytes && bytes <= 4096);
  std::memcpy(dst, src, bytes);
  return hipSuccess;
}
inline hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned flags) {
  assert(flags == hipStreamNonBlocking);
  if (const auto result = hip_test::maybe_fail("hipStreamCreateWithFlags"); result != hipSuccess) return result;
  *stream = new TestHipStream{hip_test::current_device};
  hip_test::streams.emplace(*stream, hip_test::current_device);
  ++hip_test::stream_creates;
  return hipSuccess;
}
inline hipError_t hipStreamDestroy(hipStream_t stream) {
  assert(hip_test::streams.at(stream) == hip_test::current_device);
  if (const auto result = hip_test::maybe_fail("hipStreamDestroy"); result != hipSuccess) return result;
  hip_test::streams.erase(stream);
  delete stream;
  ++hip_test::stream_destroys;
  return hipSuccess;
}
