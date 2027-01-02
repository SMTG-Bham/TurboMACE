#pragma once
// The OpenMP threads that wait between the calls of one thread: how many there are, and where they run.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <vector>

#ifdef TURBOMACE_OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sched.h>
#endif

#include "turbomace/env.hpp"

namespace turbomace {

// Gives each of `threads` threads a core of its own and returns how many had to move. Right after threads start, and now
// and then later, the kernel leaves two of them on one core and another core idle, for seconds on a node with two
// sockets. As a waiting thread does not give up its core, each loop then takes milliseconds. Bound threads
// (OMP_PROC_BIND) stay where they are, and the others are free to move again afterwards. Linux only.
inline int separate_threads(int threads) {
#if defined(__linux__) && defined(TURBOMACE_OPENMP)
  cpu_set_t all;
  if (threads < 2 || omp_in_parallel() || omp_get_proc_bind() != omp_proc_bind_false ||
      sched_getaffinity(0, sizeof all, &all) != 0 || CPU_COUNT(&all) < 2)
    return 0;
  std::vector<int> at(size_t(threads), -1), to(size_t(threads), -1), second;
#pragma omp parallel num_threads(threads)
  at[size_t(omp_get_thread_num())] = sched_getcpu();
  cpu_set_t used;
  CPU_ZERO(&used);
  for (int t = 0; t < threads; ++t) {
    const int c = at[size_t(t)];
    if (c < 0 || c >= CPU_SETSIZE) continue;
    if (CPU_ISSET(c, &used)) second.push_back(t);
    CPU_SET(c, &used);
  }
  if (second.empty()) return 0;
  const auto free = [&](int c) { return c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &all) && !CPU_ISSET(c, &used); };
  for (int t : second)  // to the free core with the nearest number, which is often on the same socket
    for (int c = at[size_t(t)], d = 1; d < CPU_SETSIZE; ++d) {
      const int f = free(c + d) ? c + d : free(c - d) ? c - d : -1;
      if (f < 0) continue;
      CPU_SET(f, &used);
      to[size_t(t)] = f;
      break;
    }
  int moved = 0;
#pragma omp parallel num_threads(threads) reduction(+ : moved)
  {
    const int f = to[size_t(omp_get_thread_num())];
    cpu_set_t mine, one;
    if (f >= 0 && sched_getaffinity(0, sizeof mine, &mine) == 0 && CPU_EQUAL(&mine, &all)) {
      CPU_ZERO(&one);
      CPU_SET(f, &one);
      if (sched_setaffinity(0, sizeof one, &one) == 0) {  // moves the thread now
        sched_setaffinity(0, sizeof mine, &mine);         // and lets the kernel move it again
        moved = 1;
      }
    }
  }
  return moved;
#else
  (void)threads;
  return 0;
#endif
}

// The time in ms to hand an empty loop to `threads` threads and to wait for them, which each loop of a call costs beside
// its work: the median of a few.
inline double empty_loop_ms(int threads) {
#ifdef TURBOMACE_OPENMP
  using Clock = std::chrono::steady_clock;
  double ms[15];
  for (double& x : ms) {
    const Clock::time_point start = Clock::now();
#pragma omp parallel num_threads(threads)
    std::atomic_signal_fence(std::memory_order_seq_cst);  // an empty region could be removed
    x = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
  std::nth_element(ms, ms + 7, ms + 15);
  return ms[7];
#else
  (void)threads;
  return 0;
#endif
}

class ThreadPool {
 public:
  static constexpr int kSteady = 100;     // calls on one structure before their number of threads is searched
  static constexpr int kNewGraph = 8;     // such calls that a new neighbour list costs
  static constexpr int kLooks = 3;        // calls whose threads are looked at after a change of their number,
  static constexpr int kLookAgain = 64;   // and one in so many calls
  static constexpr double kSlow = 2.0;    // or after a call that took this many times as long as usual
  static constexpr int kMostPause = 1024;

  // The threads of the calling thread, shared by all engines that it calls.
  static ThreadPool& mine() {
    static thread_local ThreadPool pool;
    return pool;
  }

  // Whether the calls of this thread are a long run on one structure, as in MD: kSteady calls of one engine on a graph
  // of about the same size, with a new neighbour list in a few of them only. libgomp ends the threads that a loop leaves
  // out and starts them again for the next larger loop, which takes milliseconds on a large node. A program that goes
  // back and forth between structures, models or other loops therefore keeps one number of threads.
  bool steady(const void* engine, int64_t work, bool new_graph) {
    if (engine != engine_ || 4 * std::llabs(work - work_) > work_) {
      engine_ = engine, work_ = work, steady_ = 0;
    } else {
      steady_ = std::clamp(steady_ + (new_graph ? -kNewGraph : 1), 0, 2 * kSteady);
    }
    return steady_ >= kSteady;
  }

  // Before a call on `threads` threads: separates them if two share a core.
  void start(int threads) {
    static const bool on = env_on("TM_SEPARATE_THREADS");
    if (threads != threads_) threads_ = threads, looks_ = kLooks, pause_ = again_ = 0;
    if (++calls_ % kLookAgain == 0) looks_ = std::max(looks_, 1);
    if (pause_ > 0) --pause_;
    else if (on && looks_ > 0) look();
  }

  // After a call: its time per atom and edge.
  void note(double ms) {
    if (usual_ > 0 && ms > kSlow * usual_) looks_ = std::max(looks_, 1);
    usual_ = usual_ > 0 ? std::min(1.02 * usual_, ms) : ms;
  }

 private:
  void look() {
    --looks_;
    if (separate_threads(threads_) == 0) {
      again_ = 0;
      return;
    }
    looks_ = std::max(looks_, 1);
    if (++again_ > kLooks) pause_ = std::min(kMostPause, 1 << std::min(again_ - kLooks, 10));  // it does not help
  }

  const void* engine_ = nullptr;
  int64_t work_ = 0;
  int threads_ = 0, steady_ = 0, looks_ = 0, pause_ = 0, again_ = 0;
  unsigned calls_ = 0;
  double usual_ = 0;
};

}  // namespace turbomace
