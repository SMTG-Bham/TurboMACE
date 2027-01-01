#pragma once
// Loops over the threads of a CPU engine call.
//
// An OpenMP region wakes its threads and waits for them one after the other: 15 to 80 us for 72 to 112 threads, and a
// call has 30 to 60 loops. The passes of a call therefore run in one region (with_team). Thread 0 runs the engine's code
// and the others wait for its loops, which reach them, and report back, along a tree of cache lines.
//
//   TM_FOR(n, 0, N, ns) { body };              iterations [0, N) in equal parts, one for each thread
//   TM_FOR_DYN(n, 0, N, grain, ns) { body };   parts of `grain` iterations for whoever is free
//
// The body is a lambda: `return` goes on with the next iteration. It must not throw. `ns` is about the time of the loop
// on one thread (see tm_worth), or tm_always. Outside with_team a loop is an OpenMP region of its own.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <thread>
#include <type_traits>
#include <vector>

#include "turbomace/env.hpp"
#include "turbomace/parallel.hpp"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace turbomace::par {

// For timing only, until one way of waiting is chosen.
inline const int64_t yield_us = env_int("TM_TEAM_YIELD_US", 20), sleep_us = env_int("TM_TEAM_SLEEP_US", 10000);

class Team {
 public:
  using Job = void (*)(void* body, int thread, int threads);

  explicit Team(int threads) : go_(size_t(threads)), done_(size_t(threads)) {}

  // Thread 0: runs job(body, t, threads) on every thread t and returns when all have finished.
  void run(Job job, void* body) {
    pass(0, job, body, ++round_);
    job(body, 0, threads_);
    wait_below(0, round_);
  }
  void begin(int threads) { threads_ = threads; }  // thread 0, before the first run
  void end() { pass(0, nullptr, nullptr, ++round_); }  // thread 0: the others leave work()
  void work(int thread) {                              // the other threads
    Line& from = go_[size_t((thread - 1) / kWidth)];
    for (uint32_t round = 1;; ++round) {
      wait_for(from.round, round);
      const Job job = from.job;
      void* const body = from.body;
      const int threads = from.threads;
      if (kWidth * thread + 1 < threads) {
        threads_of(thread) = threads;
        pass_to(thread, job, body, round, threads);
      }
      if (!job) return;
      job(body, thread, threads);
      wait_below(thread, round, threads);
      done_[size_t(thread)].round.store(round, std::memory_order_release);
    }
  }

 private:
  static constexpr int kWidth = 8;  // threads that wait on one cache line
  struct alignas(128) Line {
    std::atomic<uint32_t> round{0};
    int threads = 0;
    Job job = nullptr;
    void* body = nullptr;
  };
  struct alignas(128) Flag {
    std::atomic<uint32_t> round{0};
  };
  int& threads_of(int thread) { return go_[size_t(thread)].threads; }
  void pass_to(int thread, Job job, void* body, uint32_t round, int threads) {
    Line& l = go_[size_t(thread)];
    l.threads = threads;
    l.job = job;
    l.body = body;
    l.round.store(round);  // sequentially consistent: notify_all then sees every thread that is going to sleep
    l.round.notify_all();
  }
  void pass(int thread, Job job, void* body, uint32_t round) { pass_to(thread, job, body, round, threads_); }
  void wait_below(int thread, uint32_t round) { wait_below(thread, round, threads_); }
  void wait_below(int thread, uint32_t round, int threads) {
    const int first = kWidth * thread + 1;
    for (int c = first; c < first + kWidth && c < threads; ++c)
      while (!wait_a_while(done_[size_t(c)].round, round)) {
      }
  }
  static void wait_for(std::atomic<uint32_t>& line, uint32_t round) {
    if (wait_a_while(line, round)) return;
    for (uint32_t now; (now = line.load(std::memory_order_acquire)) != round;) line.wait(now, std::memory_order_acquire);
  }
  // Waits for `round`; false after 10 ms without it. Loops follow each other within microseconds. A thread that has
  // waited for 20 us offers its core to others: the one that it waits for may be next in line there, and would get the
  // core only after some milliseconds. It does not sleep yet, because a thread that wakes up can land on a busy core.
  static bool wait_a_while(const std::atomic<uint32_t>& line, uint32_t round) {
    using Clock = std::chrono::steady_clock;
    const auto here = [&](int times) {
      for (int i = 0; i < times; ++i) {
        if (line.load(std::memory_order_acquire) == round) return true;
        pause();
      }
      return false;
    };
    if (here(64)) return true;
    const Clock::time_point start = Clock::now();
    while (Clock::now() - start < std::chrono::microseconds(std::min(yield_us, sleep_us)))
      if (here(16)) return true;
    while (Clock::now() - start < std::chrono::microseconds(sleep_us)) {
      if (here(1)) return true;
      std::this_thread::yield();
    }
    return false;
  }
  static void pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
  }

  std::vector<Line> go_;    // go_[t] is written by thread t and read by threads kWidth t + 1 ... kWidth t + kWidth
  std::vector<Flag> done_;  // the last round that thread t and all threads below it have finished
  int threads_ = 1;
  uint32_t round_ = 0;
};

// The team of the engine call that runs on this thread (thread 0 of the team), or nullptr.
inline thread_local Team* team = nullptr;

// Runs f(), the passes of an engine call, on this thread with the loops' threads at hand. An exception leaves f() as
// usual.
template <class F>
void with_team(bool on, F&& f) {
#ifdef TURBOMACE_OPENMP
  const int threads = omp_get_max_threads();
  if (on && threads > 1 && !omp_in_parallel()) {
    Team t(threads);
    std::exception_ptr error;
#pragma omp parallel num_threads(threads)
    {
      if (const int me = omp_get_thread_num()) {
        t.work(me);
      } else {
        t.begin(omp_get_num_threads());
        team = &t;
        try {
          f();
        } catch (...) {
          error = std::current_exception();
        }
        team = nullptr;
        t.end();
      }
    }
    if (error) std::rethrow_exception(error);
    return;
  }
#else
  (void)on;
#endif
  f();
}

// Whether a loop of about `ns` nanoseconds gains from all threads.
static inline bool worth(double ns) {
  return team ? ns > 1000. + 50. * tm_max_threads() : tm_worth(ns);
}

struct Static {
  int64_t a, b;
  double ns;
  template <class F>
  void operator=(F&& f) {
    if (b <= a) return;
    if (!worth(ns)) {
      for (int64_t i = a; i < b; ++i) f(i);
      return;
    }
    struct Body {
      std::remove_reference_t<F>* f;
      int64_t a, b;
    } body{&f, a, b};
    const auto part = [](void* p, int t, int threads) {  // the parts of schedule(static)
      const Body s = *static_cast<Body*>(p);
      const int64_t n = s.b - s.a, q = n / threads, r = n % threads;
      const int64_t i0 = s.a + q * t + std::min<int64_t>(t, r), i1 = i0 + q + (t < r ? 1 : 0);
      for (int64_t i = i0; i < i1; ++i) (*s.f)(i);
    };
    if (team) return team->run(part, &body);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel
    part(&body, omp_get_thread_num(), omp_get_num_threads());
#else
    part(&body, 0, 1);
#endif
  }
};

struct Dynamic {
  int64_t a, b, grain;
  double ns;
  template <class F>
  void operator=(F&& f) {
    if (b <= a) return;
    if (!worth(ns)) {
      for (int64_t i = a; i < b; ++i) f(i);
      return;
    }
    struct Body {
      std::remove_reference_t<F>* f;
      int64_t b, grain;
      alignas(64) std::atomic<int64_t> next;
    } body{&f, b, std::max<int64_t>(1, grain), a};
    const auto part = [](void* p, int, int) {
      Body& s = *static_cast<Body*>(p);
      for (int64_t i; (i = s.next.fetch_add(s.grain, std::memory_order_relaxed)) < s.b;)
        for (const int64_t e = std::min(s.b, i + s.grain); i < e; ++i) (*s.f)(i);
    };
    if (team) return team->run(part, &body);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel
    part(&body, omp_get_thread_num(), omp_get_num_threads());
#else
    part(&body, 0, 1);
#endif
  }
};

}  // namespace turbomace::par

inline constexpr double tm_always = 1e300;
#define TM_FOR(i, a, b, ns) turbomace::par::Static{a, b, double(ns)} = [&](const int64_t i)
#define TM_FOR_DYN(i, a, b, grain, ns) turbomace::par::Dynamic{a, b, grain, double(ns)} = [&](const int64_t i)
