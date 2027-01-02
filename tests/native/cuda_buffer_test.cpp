#include "cuda_buffer.hpp"

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>

namespace {
std::unordered_map<void*, size_t> allocations;
size_t malloc_calls = 0, free_calls = 0;
bool fail_next_allocation = false;
bool fail_next_free = false;
cudaError_t last_error = cudaSuccess;  // as the runtime, a failed call is also the "last error"
}  // namespace

const char* cudaGetErrorString(cudaError_t) { return "injected allocation failure"; }

cudaError_t cudaGetLastError() { return std::exchange(last_error, cudaSuccess); }

cudaError_t cudaMalloc(void** ptr, size_t bytes) {
  ++malloc_calls;
  // Simulate a memory budget that cannot hold the old and new buffers together.
  assert(allocations.empty());
  if (fail_next_allocation) {
    fail_next_allocation = false;
    return last_error = cudaErrorMemoryAllocation;
  }
  *ptr = std::malloc(bytes);
  assert(*ptr);
  allocations.emplace(*ptr, bytes);
  return cudaSuccess;
}

cudaError_t cudaFree(void* ptr) {
  ++free_calls;
  if (fail_next_free) {  // the allocation stays with the (fake) runtime, as after a real failure
    fail_next_free = false;
    return last_error = cudaErrorInvalidValue;
  }
  assert(allocations.erase(ptr) == 1);
  std::free(ptr);
  return cudaSuccess;
}

size_t syncs = 0;
cudaError_t cudaDeviceSynchronize() {
  ++syncs;
  return cudaSuccess;
}

// An external allocator (device_allocator(), e.g. PyTorch's caching allocator): its own pool
std::unordered_map<void*, size_t> ext_blocks;
size_t ext_allocs = 0, ext_frees = 0;
bool ext_fail = false;
void* ext_alloc(size_t bytes) {
  ++ext_allocs;
  if (ext_fail) return nullptr;
  void* p = std::malloc(bytes);
  ext_blocks.emplace(p, bytes);
  return p;
}
void ext_free(void* p) {
  ++ext_frees;
  assert(ext_blocks.erase(p) == 1);
  std::free(p);
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) {
  assert((allocations.count(dst) ? allocations.at(dst) : ext_blocks.at(dst)) >= bytes);
  std::memcpy(dst, src, bytes);
  return cudaSuccess;
}

template <class T>
void check_overflow_preserves_buffer(size_t requested, bool exact = false) {
  turbomace::cuda_detail::DeviceBuffer<T> buffer;
  const T value = T(7);
  buffer.upload(&value, 1);
  T* original = buffer.p;
  const size_t capacity = buffer.n;
  const size_t before_malloc = malloc_calls, before_free = free_calls;
  bool rejected = false;
  try {
    if (exact)
      buffer.ensure_exact(requested);
    else
      buffer.ensure(requested);
  } catch (const std::overflow_error&) {
    rejected = true;
  }
  assert(rejected);
  assert(buffer.p == original && buffer.n == capacity && buffer.p[0] == value);
  assert(malloc_calls == before_malloc && free_calls == before_free);
}

int main() {
  using turbomace::cuda_detail::DeviceBuffer;
  {
    DeviceBuffer<int> buffer;
    buffer.ensure(0);
    assert(buffer.p == nullptr && buffer.n == 0 && malloc_calls == 0);
    buffer.ensure(8);
    assert(buffer.p && buffer.n >= 8);
    const size_t before_free = free_calls;
    fail_next_allocation = true;
    bool failed = false;
    try {
      buffer.ensure(32);
    } catch (const std::runtime_error&) {
      failed = true;
    }
    assert(failed && free_calls == before_free + 1 && allocations.empty());
    assert(buffer.p == nullptr && buffer.n == 0);
    // the failure must not stay behind as the runtime's last error, where the next check would see it
    assert(last_error == cudaSuccess);

    // A smaller retry must allocate instead of trusting the old capacity.
    const size_t before_malloc = malloc_calls;
    buffer.upload(std::vector<int>{3, 5, 7, 11});
    assert(malloc_calls == before_malloc + 1 && buffer.p && buffer.n >= 4);
    assert(buffer.p[0] == 3 && buffer.p[3] == 11);
    buffer.ensure(16);
    assert(buffer.p && buffer.n >= 16);
    const size_t after_growth = malloc_calls;
    buffer.ensure(buffer.n);
    assert(malloc_calls == after_growth);

    DeviceBuffer<int> moved(std::move(buffer));
    assert(buffer.p == nullptr && buffer.n == 0);
    assert(moved.p && moved.n >= 16);
  }
  assert(allocations.empty());
  // A failing cudaFree must leave the buffer empty and must not be followed by a second free of the
  // same pointer when the buffer is destroyed (issue: dangling pointer after a failed free).
  size_t frees_after_failure = 0;
  void* leaked = nullptr;
  {
    DeviceBuffer<int> buffer;
    buffer.ensure(8);
    leaked = buffer.p;
    fail_next_free = true;
    bool failed = false;
    try {
      buffer.ensure(64);
    } catch (const std::runtime_error&) {
      failed = true;
    }
    assert(failed && buffer.p == nullptr && buffer.n == 0);
    frees_after_failure = free_calls;
  }
  assert(free_calls == frees_after_failure);  // the destructor freed nothing
  assert(allocations.erase(leaked) == 1);     // only the injected failure kept the allocation
  std::free(leaked);
  assert(allocations.empty());
  // Headroom: a quarter, at most 512 KiB up to 16 MiB, 1/32 above.
  {
    const size_t mib = size_t(1) << 20;
    const size_t cases[][2] = {{mib, mib / 4}, {2 * mib, mib / 2}, {12 * mib, mib / 2}, {16 * mib, mib / 2},
                               {96 * mib, 3 * mib}};
    for (const auto& c : cases) {
      DeviceBuffer<double> buffer;
      buffer.ensure(c[0] / sizeof(double));
      assert(buffer.n * sizeof(double) == c[0] + c[1]);
      const size_t before_malloc = malloc_calls;
      buffer.ensure((c[0] + c[1]) / sizeof(double));  // growth within the headroom keeps the block
      assert(malloc_calls == before_malloc);
    }
  }
  assert(allocations.empty());
  // Overflow in the requested byte count, growth headroom, or its byte count.
  const size_t maximum = std::numeric_limits<size_t>::max();
  check_overflow_preserves_buffer<int>(maximum / sizeof(int) + 1);
  check_overflow_preserves_buffer<char>(maximum);
  check_overflow_preserves_buffer<int>(maximum / sizeof(int));
  // The arena uses exact growth and must reject byte-count overflow before releasing live storage.
  check_overflow_preserves_buffer<int>(maximum / sizeof(int) + 1, true);
  assert(allocations.empty());
  // Error classes: an allocation failure is OutOfMemory, a sticky error (the context is lost) ContextLost,
  // anything else a plain RuntimeError; each clears the runtime's last error.
  using turbomace::cuda_detail::ContextLost;
  using turbomace::cuda_detail::OutOfMemory;
  using turbomace::cuda_detail::RuntimeError;
  assert(turbomace::cuda_detail::is_sticky(cudaErrorIllegalAddress));
  assert(turbomace::cuda_detail::is_sticky(cudaErrorLaunchFailure));
  assert(!turbomace::cuda_detail::is_sticky(cudaErrorInvalidValue));
  assert(!turbomace::cuda_detail::is_sticky(cudaErrorMemoryAllocation));
  assert(!turbomace::cuda_detail::is_sticky(cudaSuccess));
  auto thrown = [](cudaError_t code) -> int {  // 0 RuntimeError, 1 OutOfMemory, 2 ContextLost
    last_error = code;
    try {
      turbomace::cuda_detail::throw_cuda_error(code, "injected");
    } catch (const OutOfMemory&) {
      return 1;
    } catch (const ContextLost&) {
      return 2;
    } catch (const RuntimeError&) {
      return 0;
    }
    return -1;
  };
  assert(thrown(cudaErrorMemoryAllocation) == 1 && last_error == cudaSuccess);
  assert(thrown(cudaErrorIllegalAddress) == 2 && last_error == cudaSuccess);
  assert(thrown(cudaErrorLaunchFailure) == 2);
  assert(thrown(cudaErrorInvalidValue) == 0 && last_error == cudaSuccess);

  // The external allocator: blocks come from it while it is set, each block goes back to the allocator it came
  // from (also after the allocator changes), the device is synchronized before a block is given back, and a failed
  // allocation is an out-of-memory error that leaves the buffer empty.
  using turbomace::cuda_detail::device_allocator;
  {
    DeviceBuffer<int> own, ext;
    own.ensure(8);  // cudaMalloc
    device_allocator() = {ext_alloc, ext_free};
    ext.upload(std::vector<int>{1, 2, 3});
    assert(ext_allocs == 1 && ext_blocks.count(ext.p) && allocations.size() == 1 && ext.p[2] == 3);
    const size_t s0 = syncs;
    ext.ensure_exact(ext.n + 100);  // grows through the external allocator
    assert(ext_allocs == 2 && ext_frees == 1 && syncs == s0 + 1 && ext_blocks.size() == 1);
    own.ensure(64);  // the cudaMalloc block goes back to cudaFree, the new one comes from the allocator
    assert(allocations.empty() && ext_blocks.size() == 2 && ext_allocs == 3);
    ext_fail = true;
    bool oom = false;
    try {
      ext.ensure(100000);
    } catch (const turbomace::cuda_detail::OutOfMemory&) {
      oom = true;
    }
    ext_fail = false;
    assert(oom && ext.p == nullptr && ext.n == 0 && ext_blocks.size() == 1);
    ext.ensure(4);
    device_allocator() = {};  // unset: new blocks from cudaMalloc, the held ones still go back to the allocator
    DeviceBuffer<int> moved(std::move(ext));
    moved.ensure(moved.n + 1000);
    assert(allocations.size() == 1 && ext_blocks.size() == 1);  // (own's block is still external)
  }
  assert(allocations.empty() && ext_blocks.empty() && ext_allocs == ext_frees + 1);  // (+1: the failed allocation)
}
