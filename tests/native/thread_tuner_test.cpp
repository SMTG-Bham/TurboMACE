#include "turbomace/thread_tuner.hpp"

#include <cassert>
#include <functional>

using turbomace::ThreadTuner;

// Run `calls` calls of a graph whose time with n threads is ms(n); the count of the last call.
static int run(ThreadTuner& t, int64_t work, int kind, int most, int calls, const std::function<double(int)>& ms) {
  int n = 0;
  for (int i = 0; i < calls; ++i) t.record(ms(n = t.choose(work, 1000, kind, most)));
  return n;
}

int main() {
  // 20 ms of work, and every thread adds 0.1 ms: fastest with 14 of 96 / 2^k threads
  const auto small = [](int n) { return 20. / n + 0.1 * n; };
  {
    ThreadTuner t;
    assert(t.choose(1000, 1000, 1, 96) == 96);  // the first call on a graph takes all threads
    t.record(small(96));
    assert(run(t, 1000, 1, 96, 40, small) == 12);
    assert(t.choose(1100, 1000, 1, 96) == 12);  // rebuilt lists of the same system keep the count
    assert(t.choose(1000, 1000, 0, 96) == 96);  // other outputs and limits are searched on their own
    assert(t.choose(1000, 1000, 1, 8) == 8);
    assert(t.choose(5000, 1000, 1, 96) == 96);
    assert(t.choose(1000, 1000, 1, 1) == 1);
    t.record(1.);  // nothing to learn with one thread
    assert(t.choose(1000, 1000, 1, 96) == 12);
  }
  {  // never more threads than atoms, as each thread takes whole atoms, and not another count for every size
    ThreadTuner t;
    const auto few = [](int n) { return 0.3 * (1 + 39 / n) + 0.002 * n; };  // 40 atoms of 0.3 ms
    assert(t.choose(2000, 40, 1, 96) == 40);
    t.record(few(40));
    for (int i = 0; i < 40; ++i) t.record(few(t.choose(2000, 40, 1, 96)));
    assert(t.choose(2100, 43, 1, 96) == 40);
    assert(t.choose(2000, 40, 1, 24) == 24);
    assert(t.choose(50, 1, 1, 96) == 1);
  }
  {  // large graphs keep all threads, and calls much longer than their loops need to start are never tried with fewer
    ThreadTuner t;
    assert(run(t, 1 << 20, 1, 96, 30, [](int n) { return 2000. / n + 0.05 * n; }) == 96);
    const auto loop_ms = [](int n) { return 2e-4 * n; };
    int tried = 0;
    for (int i = 0; i < 200; ++i) {
      tried += t.choose(1 << 24, 1000, 1, 96, loop_ms) != 96;
      t.record(4.);
    }
    assert(tried == 0);
    for (int i = 0; i < 40; ++i) t.record(small(t.choose(1000, 1000, 1, 96, loop_ms)) / 10);
    assert(t.choose(1000, 1000, 1, 96, loop_ms) == 12);
  }
  {  // a large graph whose calls stall, as each loop waits for a core that another program holds, is searched soon
    ThreadTuner t;
    bool stalled = false;
    static double loop;
    const auto loop_ms = [](int) { return loop; };
    const auto ms = [&](int n) { return stalled && n == 96 ? 300. : 700. / n; };
    for (int i = 0; i < 400; ++i) loop = 0.02, t.record(ms(t.choose(1 << 20, 1000, 1, 96, loop_ms)));
    stalled = true, loop = 3;
    int slow = 0;
    for (int i = 0; i < 20; ++i) {
      const int n = t.choose(1 << 20, 1000, 1, 96, loop_ms);
      slow += n == 96;
      t.record(ms(n));
    }
    assert(slow < 12 && t.choose(1 << 20, 1000, 1, 96, loop_ms) == 48);
  }
  {  // one slow call, as by a list build or a busy machine, changes nothing
    ThreadTuner t;
    int i = 0;
    assert(run(t, 1000, 1, 96, 40, [&](int n) { return small(n) * (++i % 3 == 0 ? 10 : 1); }) == 12);
  }
  {  // equal times keep more threads
    ThreadTuner t;
    assert(run(t, 1000, 1, 64, 30, [](int) { return 1.; }) == 64);
  }
  {  // half of the threads are no faster, a quarter of them are: 56 threads on two sockets, 28 on one
    ThreadTuner t;
    assert(run(t, 1000, 1, 112, 40, [](int n) { return n == 28 ? 2.6 : 3.8; }) == 28);
  }
  {  // down to one thread, and back up when the load of the machine has changed
    ThreadTuner t;
    assert(run(t, 1000, 1, 16, 40, [](int n) { return double(n); }) == 1);
    assert(run(t, 1000, 1, 16, 3 * ThreadTuner::kAgainMost, [](int n) { return 16. / n; }) == 16);
  }
  {  // all calls with one count slowed for a while by another program: that count is timed again before it is left
    for (int from = 1; from < 12; ++from) {
      ThreadTuner t;
      int i = 0;
      assert(run(t, 1000, 1, 72, 12 + from, [&](int n) { return ++i >= from && i < from + 3 ? 90. : 1500. / n; }) == 72);
      assert(run(t, 1000, 1, 72, 200, [](int n) { return 1500. / n; }) == 72);
    }
  }
  {  // the search is repeated less and less often
    ThreadTuner t;
    int tried = 0;
    run(t, 1000, 1, 96, 20000, [&](int n) { return tried += n != 12, small(n); });
    assert(tried < 100);
  }
  {  // a call without a record (it built tables, or failed) is not counted
    ThreadTuner t;
    for (int i = 0; i < 10; ++i) assert(t.choose(1000, 1000, 1, 96) == 96);
    assert(run(t, 1000, 1, 96, 40, small) == 12);
  }
  {  // time added after the call counts: 120 ms of other parallel work is fastest with more threads
    ThreadTuner t;
    for (int i = 0; i < 40; ++i) {
      const int n = t.choose(1000, 1000, 1, 96);
      assert(i < 30 || n == 48);
      t.record(small(n));
      t.add(120. / n);
    }
  }
  {  // structures of different sizes share an entry: their time per atom and edge decides
    ThreadTuner t;
    int n = 0;
    for (int i = 0; i < 30; ++i) {
      const int64_t work = 1000 + (i * 7919) % 240;
      n = t.choose(work, 1000, 1, 64);
      t.record(1e-3 * double(work) * (64. / n));
    }
    assert(n == 64);
  }
  {  // more sizes than are remembered
    ThreadTuner t;
    for (int k = 0; k < 3; ++k)
      for (int64_t work = 100; work < int64_t(1) << 40; work *= 2) assert(run(t, work, 1, 96, 40, small) == 12);
  }
}
