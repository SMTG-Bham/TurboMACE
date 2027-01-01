#include "turbomace/thread_tuner.hpp"

#include <cassert>
#include <functional>

using turbomace::ThreadTuner;

// Run `calls` calls of a graph whose time with n threads is ms(n); the count of the last call.
static int run(ThreadTuner& t, int64_t work, int kind, int most, int calls, const std::function<double(int)>& ms) {
  int n = 0;
  for (int i = 0; i < calls; ++i) t.record(ms(n = t.choose(work, kind, most)));
  return n;
}

int main() {
  // 20 ms of work, and every thread adds 0.1 ms: fastest with 14 of 96 / 2^k threads
  const auto small = [](int n) { return 20. / n + 0.1 * n; };
  {
    ThreadTuner t;
    assert(t.choose(1000, 1, 96) == 96);  // the first call on a graph takes all threads
    t.record(small(96));
    assert(run(t, 1000, 1, 96, 40, small) == 12);
    assert(t.choose(1100, 1, 96) == 12);  // rebuilt lists of the same system keep the count
    assert(t.choose(1000, 0, 96) == 96);  // other outputs and limits are searched on their own
    assert(t.choose(1000, 1, 8) == 8);
    assert(t.choose(5000, 1, 96) == 96);
    assert(t.choose(1000, 1, 1) == 1);
    t.record(1.);  // nothing to learn with one thread
    assert(t.choose(1000, 1, 96) == 12);
  }
  {  // large graphs keep all threads, and a long call is never tried with fewer
    ThreadTuner t;
    assert(run(t, 1 << 20, 1, 96, 40, [](int n) { return 2000. / n + 0.05 * n; }) == 96);
    int fewest = 96;
    run(t, 1 << 24, 1, 96, 40, [&](int n) { return fewest = n < fewest ? n : fewest, 300. + n; });
    assert(fewest == 96);
  }
  {  // one slow call, as by a list build or a busy machine, changes nothing
    ThreadTuner t;
    int i = 0;
    assert(run(t, 1000, 1, 96, 40, [&](int n) { return small(n) * (++i % 3 == 0 ? 10 : 1); }) == 12);
  }
  {  // equal times keep more threads
    ThreadTuner t;
    assert(run(t, 1000, 1, 64, 40, [](int) { return 1.; }) == 64);
  }
  {  // down to one thread, and back up when the load of the machine has changed
    ThreadTuner t;
    assert(run(t, 1000, 1, 16, 40, [](int n) { return double(n); }) == 1);
    assert(run(t, 1000, 1, 16, 3 * ThreadTuner::kAgain, [](int n) { return 16. / n; }) == 16);
  }
  {  // a call without a record (it built tables, or failed) is not counted
    ThreadTuner t;
    for (int i = 0; i < 10; ++i) assert(t.choose(1000, 1, 96) == 96);
    assert(run(t, 1000, 1, 96, 40, small) == 12);
  }
  {  // time added after the call counts: 120 ms of other parallel work is fastest with more threads
    ThreadTuner t;
    for (int i = 0; i < 40; ++i) {
      const int n = t.choose(1000, 1, 96);
      assert(i < 30 || n == 48);
      t.record(small(n));
      t.add(120. / n);
    }
  }
  {  // more sizes than are remembered
    ThreadTuner t;
    for (int k = 0; k < 3; ++k)
      for (int64_t work = 100; work < int64_t(1) << 40; work *= 2) assert(run(t, work, 1, 96, 40, small) == 12);
  }
}
