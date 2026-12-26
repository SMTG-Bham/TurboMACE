#include "hip_buffer.hpp"

#include <barrier>
#include <cassert>
#include <thread>
#include <vector>

using namespace turbomace::hip_detail;

int main() {
  assert(memory_stats(0).current_bytes == 0 && memory_stats(0).peak_bytes == 0);
  {
    TileBudget budget;
    constexpr int64_t MiB = int64_t(1) << 20;
    assert(budget.observe(800 * MiB, 200 * MiB, 1, true));
    assert(!budget.observe(700 * MiB, 300 * MiB, 1, true));
    assert(budget.regrow_free(800 * MiB) == 700 * MiB);
    assert(budget.regrow_free(500 * MiB) == 500 * MiB);
    assert(!budget.observe(710 * MiB, 300 * MiB, 1, true));
    assert(budget.observe(764 * MiB, 300 * MiB, 1, true));  // accumulated increase
    assert(!budget.observe(780 * MiB, 300 * MiB, 1, true));
    assert(budget.observe(779 * MiB, 300 * MiB, 1, true));  // loss within the growth threshold
    assert(budget.observe(764 * MiB - 1, 300 * MiB, 1, true));
    assert(budget.observe(764 * MiB - 1, 300 * MiB, 65, true));
    assert(budget.observe(764 * MiB - 1, 300 * MiB, 65, false));
    assert(budget.observe(10 * MiB, -100 * MiB, 65, false));
    assert(budget.available == 0 && budget.changes == 7 && budget.checks == 10);
  }
  reset_peak_memory_stats(99);  // no runtime initialization or allocation required
  assert(memory_stats(99).peak_bytes == 0);
  {
    DeviceBuffer<double> first(0), second(1);
    first.ensure_exact(4);
    second.ensure_exact(8);
    assert(memory_stats(0).current_bytes == 32 && memory_stats(0).peak_bytes == 32);
    assert(memory_stats(1).current_bytes == 64 && memory_stats(1).peak_bytes == 64);
    first.ensure_exact(2);  // retained capacity remains counted
    assert(memory_stats(0).current_bytes == 32);
    DeviceBuffer<double> moved(std::move(first));
    moved = std::move(second);  // swaps device ownership, without allocating/freeing
    assert(memory_stats(0).current_bytes == 32 && memory_stats(1).current_bytes == 64);
    second.ensure_exact(12);  // the device-0 buffer
    assert(memory_stats(0).current_bytes == 96 && memory_stats(0).peak_bytes == 96);
    hip_test::inject("hipMalloc", hipErrorOutOfMemory);
    try { second.ensure_exact(100); assert(false); } catch (const OutOfMemory&) {}
    assert(memory_stats(0).current_bytes == 0 && memory_stats(0).peak_bytes == 96);
    second.ensure_exact(2);
    reset_peak_memory_stats(0);
    assert(memory_stats(0).current_bytes == 16 && memory_stats(0).peak_bytes == 16);
  }
  assert(memory_stats(0).current_bytes == 0 && memory_stats(1).current_bytes == 0);
  assert(memory_stats(1).peak_bytes == 64);
  {
    DeviceBuffer<int> failed_free(0);
    failed_free.ensure_exact(8);
    void* orphan = failed_free.p;
    hip_test::inject("hipFree");
    try { failed_free.release(); assert(false); } catch (const RuntimeError&) {}
    assert(!failed_free.p);
    assert(memory_stats(0).current_bytes == 32);  // unknown release, conservatively retained
    reset_peak_memory_stats(0);
    assert(memory_stats(0).peak_bytes == 32);
    hip_test::recover_orphan(orphan);  // test-only runtime cleanup, not an acknowledged DeviceBuffer free
  }
  assert(memory_stats(0).current_bytes == 32 && memory_stats(0).peak_bytes == 32);

  // The stand-in HIP allocator is deliberately single-threaded. Exercise the
  // independent accounting events concurrently, including consistent snapshots.
  constexpr int count = 6;
  constexpr size_t total = count * (count + 1) / 2;
  std::barrier phase(count);
  memory_detail::prepare(7);
  std::vector<std::thread> workers;
  for (int i = 0; i < count; ++i)
    workers.emplace_back([&, i] {
      for (int round = 0; round < 64; ++round) {
        memory_detail::allocated(7, size_t(i + 1));
        phase.arrive_and_wait();
        const auto full = memory_stats(7);
        assert(full.current_bytes == total && full.peak_bytes == total);
        phase.arrive_and_wait();
        memory_detail::freed(7, size_t(i + 1));
        phase.arrive_and_wait();
        assert(memory_stats(7).current_bytes == 0);
        phase.arrive_and_wait();
      }
    });
  for (auto& worker : workers) worker.join();
  reset_peak_memory_stats(7);
  assert(memory_stats(7).peak_bytes == 0);
  assert(hip_test::allocations.empty());
  try { memory_stats(-1); assert(false); } catch (const std::invalid_argument&) {}
  try { reset_peak_memory_stats(-1); assert(false); } catch (const std::invalid_argument&) {}
}
