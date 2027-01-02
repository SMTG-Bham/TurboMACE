#include "turbomace/thread_pool.hpp"

#include <cassert>
#include <set>

using turbomace::ThreadPool;
using turbomace::separate_threads;

int main() {
  // Runs a call that would be fastest with `want` of at most `most` threads; the number it gets.
  const auto call = [](ThreadPool& p, int want, int most) {
    const int n = p.settle(want, most);
    p.start(n);
    return n;
  };
  {  // more threads at once, fewer after a few calls, and then at once for the rest of a search
    ThreadPool p;
    assert(call(p, 4, 4) == 4);
    for (int i = 1; i < ThreadPool::kSettle; ++i) assert(call(p, 2, 4) == 4);
    for (int i = 0; i < 3; ++i) assert(call(p, 2, 4) == 2);
    assert(call(p, 1, 4) == 1);
    assert(call(p, 4, 4) == 4);
    assert(call(p, 2, 2) == 2);  // the caller's limit counts at once
  }
  {  // back and forth between structures: always the larger number
    ThreadPool p;
    for (int i = 0; i < 200; ++i) assert(call(p, i % 2 ? 1 : 3, 4) == 3);
  }
  assert(turbomace::empty_loop_ms(2) > 0);

#ifdef __linux__
  cpu_set_t all;
  assert(sched_getaffinity(0, sizeof all, &all) == 0);
  const int n = std::min(4, CPU_COUNT(&all));
  if (n < 2) return 0;
  const auto cores = [&] {
    std::vector<int> at(size_t(n), -1);
#pragma omp parallel num_threads(n)
    at[size_t(omp_get_thread_num())] = sched_getcpu();
    return std::set<int>(at.begin(), at.end()).size();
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
  int free = 0;
#pragma omp parallel num_threads(n) reduction(+ : free)
  {
    cpu_set_t mine;
    free += sched_getaffinity(0, sizeof mine, &mine) == 0 && CPU_EQUAL(&mine, &all);
  }
  assert(free == n);  // no thread stays bound

#pragma omp parallel num_threads(n)
  if (omp_get_thread_num() > 0) sched_setaffinity(0, sizeof one, &one);
  assert(separate_threads(n) == 0 && cores() <= 2);  // threads that someone bound stay where they are
  pin(all, all);
#endif
}
