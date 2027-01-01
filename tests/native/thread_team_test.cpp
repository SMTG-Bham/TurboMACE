// The loops of an engine call with and without a thread team: every iteration once, equal parts in the order of the
// threads, short loops on the calling thread, and exceptions that leave the team usable.
#include "turbomace/thread_team.hpp"

#include <cassert>
#include <stdexcept>

using namespace turbomace;

static void check(int threads, bool on) {
  constexpr int64_t n = 1000;
  std::vector<int> times(n, 0), owner(n, -1);
  std::atomic<int64_t> sum = 0;
  par::with_team(on, [&] {
    for (int k = 0; k < 50; ++k) {
      TM_FOR(i, 0, n, tm_always) {
        ++times[size_t(i)];
        owner[size_t(i)] = tm_thread_id();
      };
      TM_FOR_DYN(i, 5, n, 7, tm_always) { sum += i; };
      TM_FOR(i, 0, 3, tm_always) { ++times[size_t(i)]; };  // fewer iterations than threads
      TM_FOR(i, 0, 0, tm_always) { assert(false && i); };
      TM_FOR(i, 0, 10, 1.) {  // not worth the others
        assert(tm_thread_id() == 0);
        ++times[size_t(i)];
      };
    }
  });
  for (int64_t i = 0; i < n; ++i) assert(times[size_t(i)] == 50 * (1 + (i < 3) + (i < 10)));
  for (int64_t i = 1; i < n; ++i) assert(owner[size_t(i)] >= owner[size_t(i - 1)]);
  assert(owner[0] == 0 && owner[n - 1] == threads - 1);
  assert(sum == 50 * (999 * 1000 / 2 - 10));
}

int main() {
  for (const int threads : {1, 2, 3, 9, 20}) {  // one, two and three levels of the tree, also with more threads than cores
    omp_set_num_threads(threads);
    for (int rep = 0; rep < 5; ++rep)
      for (const bool on : {false, true}) {
        check(threads, on);
        assert(!par::team);
        bool caught = false;
        try {
          par::with_team(on, [&] { throw std::runtime_error("stop"); });
        } catch (const std::runtime_error&) {
          caught = true;
        }
        assert(caught && !par::team);
      }
  }
}
