#include "hip_buffer.hpp"

#include <cassert>
#include <limits>
#include <utility>

using namespace turbomace::hip_detail;

template <class Exception, class Function>
void expect_error(Function function) {
  bool caught = false;
  try { function(); } catch (const Exception&) { caught = true; }
  assert(caught);
}

template <class T>
void check_overflow(size_t count, bool exact = false) {
  DeviceBuffer<T> buffer(1);
  const T value = 7;
  buffer.upload(&value, 1);
  T* const original = buffer.p;
  const size_t before_malloc = hip_test::malloc_calls, before_free = hip_test::free_calls;
  expect_error<std::overflow_error>([&] { exact ? buffer.ensure_exact(count) : buffer.ensure(count); });
  assert(buffer.p == original && buffer.p[0] == value);
  assert(hip_test::malloc_calls == before_malloc && hip_test::free_calls == before_free);
}

int main() {
  hip_test::current_device = 2;
  {
    DeviceBuffer<int> buffer(1);
    buffer.ensure(0);
    assert(!buffer.p && !buffer.n && hip_test::malloc_calls == 0);
    buffer.upload(std::vector<int>{3, 5, 7, 11});
    assert(buffer.device == 1 && buffer.n == 5 && buffer.bytes() == 20);
    assert(hip_test::current_device == 2);
    int result[4] = {};
    buffer.download(result, 4);
    assert(result[0] == 3 && result[3] == 11 && hip_test::current_device == 2);
    const auto before = hip_test::malloc_calls;
    buffer.ensure(4);
    assert(hip_test::malloc_calls == before);
    expect_error<std::out_of_range>([&] { buffer.download(result, 6); });
    expect_error<std::invalid_argument>([&] { buffer.download(nullptr, 1); });
    expect_error<std::invalid_argument>([&] { buffer.upload(nullptr, 1); });

    hip_test::inject("hipMalloc", hipErrorOutOfMemory);
    const auto freed = hip_test::free_calls;
    expect_error<OutOfMemory>([&] { buffer.ensure(32); });
    assert(!buffer.p && !buffer.n && hip_test::allocations.empty());
    assert(hip_test::free_calls == freed + 1 && hip_test::current_device == 2);
    assert(hipGetLastError() == hipSuccess);
    buffer.ensure_exact(2);
    assert(buffer.p && buffer.n == 2);  // retry smaller than the old allocation
    hip_test::inject("hipMemcpy");
    expect_error<RuntimeError>([&] { buffer.download(result, 1); });
    assert(buffer.p && buffer.n == 2 && hip_test::current_device == 2);
    DeviceBuffer<int> moved(std::move(buffer));
    assert(!buffer.p && !buffer.n && buffer.device == -1);
    assert(moved.n == 2 && moved.device == 1);
    buffer = std::move(moved);
    assert(buffer.p && !moved.p && buffer.device == 1);
    buffer.release();
    assert(!buffer.p && !buffer.n && hip_test::current_device == 2);
  }
  assert(hip_test::allocations.empty());
  {
    DeviceBuffer<double> implicit;
    implicit.ensure(8);
    assert(implicit.device == 2);
    hip_test::current_device = 0;  // destruction must still free on device 2
  }
  assert(hip_test::current_device == 0 && hip_test::allocations.empty());
  {
    DeviceBuffer<int> first(1), second(3);
    first.ensure(4);
    second.ensure(8);
    const auto first_pointer = first.p, second_pointer = second.p;
    first = std::move(second);
    assert(first.p == second_pointer && first.device == 3);
    assert(second.p == first_pointer && second.device == 1);
  }
  assert(hip_test::current_device == 0 && hip_test::allocations.empty());
  {
    DeviceBuffer<int> buffer;
    hip_test::inject("hipGetDevice");
    expect_error<RuntimeError>([&] { buffer.ensure(8); });
    assert(!buffer.p && !buffer.n && buffer.device == -1);
    buffer.ensure(2);
    assert(buffer.p && buffer.device == 0);
  }
  {
    DeviceBuffer<char> large(3);
    const size_t count = (size_t(64) << 20) + 32;
    large.ensure(count);
    assert(large.n == count + count / 32);
    DeviceBuffer<char> medium(3);  // a quarter, but at most 512 KiB
    medium.ensure(size_t(8) << 20);
    assert(medium.n == size_t(17) << 19);
  }
  // A failing free relinquishes ownership once; destruction must not double-free it.
  void* orphan = nullptr;
  size_t frees = 0;
  {
    DeviceBuffer<int> buffer(1);
    buffer.ensure(8);
    orphan = buffer.p;
    hip_test::inject("hipFree");
    expect_error<RuntimeError>([&] { buffer.ensure(64); });
    assert(!buffer.p && !buffer.n && hip_test::current_device == 0);
    frees = hip_test::free_calls;
  }
  assert(hip_test::free_calls == frees);
  hip_test::recover_orphan(orphan);
  // Selecting the owner can also fail: do not attempt to free on the caller's device.
  {
    DeviceBuffer<int> buffer(1);
    buffer.ensure(8);
    const auto original = buffer.p;
    const auto capacity = buffer.n;
    const auto before_free = hip_test::free_calls;
    hip_test::inject("hipSetDevice");
    expect_error<RuntimeError>([&] { buffer.release(); });
    assert(buffer.p == original && buffer.n == capacity && hip_test::current_device == 0);
    assert(hip_test::free_calls == before_free);
    buffer.release();
    assert(!buffer.p && !buffer.n && hip_test::current_device == 0);
  }
  const size_t maximum = std::numeric_limits<size_t>::max();
  check_overflow<int>(maximum / sizeof(int) + 1);
  check_overflow<int>(maximum / sizeof(int));
  check_overflow<char>(maximum);
  check_overflow<int>(maximum / sizeof(int) + 1, true);
  assert(hip_test::allocations.empty());
  expect_error<std::invalid_argument>([] { DeviceBuffer<int> invalid(-2); });
}
