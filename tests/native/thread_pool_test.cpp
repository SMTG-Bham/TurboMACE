#include "turbomace/thread_pool.hpp"

#include <cassert>
#include <set>

using turbomace::ThreadPool;
using turbomace::separate_threads;

int main() {
  const int a = 0, b = 0;  // two engines
  {  // a run on one structure, with a new list now and then
    ThreadPool p;
    for (int i = 0; i < ThreadPool::kSteady; ++i) assert(!p.steady(&a, 1000, false));
    for (int i = 0; i < 1000; ++i) assert(p.steady(&a, 1000 + i % 7, i % 20 == 19));
    assert(!p.steady(&a, 2000, false));  // another structure
    assert(!p.steady(&a, 1000, false));
  }
  {  // new lists in every call, and back and forth between structures or engines
    ThreadPool p;
    for (int i = 0; i < 1000; ++i) assert(!p.steady(&a, 1000, true));
    for (int i = 0; i < 1000; ++i) assert(!p.steady(&a, i % 2 ? 1000 : 2000, false));
    for (int i = 0; i < 1000; ++i) assert(!p.steady(i % 2 ? &a : &b, 1000, false));
  }
  assert(turbomace::empty_loop_ms(2) > 0);

#ifdef __linux__
  cpu_set_t all;
  assert(sched_getaffinity(0, sizeof all, &all) == 0);
  const int n = std::min(4, CPU_COUNT(&all));
  if (n < 2) return 0;
  const auto places = [&] {
    std::vector<int> at(size_t(n), -1);
#pragma omp parallel num_threads(n)
    at[size_t(omp_get_thread_num())] = sched_getcpu();
    return at;
  };
  const auto cores = [&] {
    const auto at = places();
    return std::set<int>(at.begin(), at.end()).size();
  };
  const auto bound = [&] {
    int count = 0;
#pragma omp parallel num_threads(n) reduction(+ : count)
    {
      cpu_set_t mine;
      count += sched_getaffinity(0, sizeof mine, &mine) != 0 || !CPU_EQUAL(&mine, &all);
    }
    return count;
  };
  const auto pin = [&](const cpu_set_t& first, const cpu_set_t& then) {
#pragma omp parallel num_threads(n)
    {
      sched_setaffinity(0, sizeof first, &first);
      sched_setaffinity(0, sizeof then, &then);
    }
  };
  cpu_set_t one;
  CPU_ZERO(&one);
  CPU_SET(sched_getcpu(), &one);
  bool separated = false;  // other programs may move the threads at any time
  for (int i = 0; i < 100 && !separated; ++i) {
    pin(one, all);
    separated = separate_threads(n) > 0 && cores() == size_t(n);
  }
  assert(separated);
  assert(bound() == 0);  // no thread stays bound

  if (n == CPU_COUNT(&all)) {
    pin(one, all);
    {
      const turbomace::HoldThreads hold(n);
      const auto before = places();
      assert(std::set<int>(before.begin(), before.end()).size() == size_t(n));
      for (int i = 0; i < 20; ++i) assert(places() == before);
    }
    assert(bound() == 0);
    const turbomace::HoldThreads fewer(n - 1);  // does nothing: the kernel has a free core for them
    assert(bound() == 0);
  }

#pragma omp parallel num_threads(n)
  if (omp_get_thread_num() > 0) sched_setaffinity(0, sizeof one, &one);
  assert(separate_threads(n) == 0 && cores() <= 2);  // threads that someone bound stay where they are
  pin(all, all);
#endif
}
