#pragma once
// How the CPU ops hand out the rows of their loops (nodes, or senders in a sender pass) to the threads. The results
// never depend on which thread computes a row.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

#include "turbomace/parallel.hpp"

namespace tm_rows {

// f(a, b) for rows [a, b) that cover [0, n), on all threads. Every thread has a share of equal length, the same one in
// each loop over these rows, so that it finds what it wrote before in its own caches. It takes half of what is left of
// it at a time, at most `most` rows, and then helps the threads after it with theirs. With fewer rows than threads those
// without a share stay out of the way, as all others start as soon as they do.
struct alignas(64) OwnShare {
  std::atomic<uint64_t> taken{0};  // the loop's number, and the rows taken in that loop (others: none yet)
};
template <class F>
void shared_rows(int64_t n, int64_t most, const F& f) {
  static thread_local std::vector<OwnShare> shares;
  static thread_local uint32_t loop = 0;
  if (int(shares.size()) < tm_max_threads()) shares = std::vector<OwnShare>(size_t(tm_max_threads()));
  const uint64_t number = uint64_t(++loop) << 32;
  OwnShare* const all = shares.data();
  const int room = int(shares.size());
#ifdef TURBOMACE_OPENMP
#pragma omp parallel num_threads(std::min(room, tm_max_threads()))
#endif
  {
    int t = 0, T = 1;
#ifdef TURBOMACE_OPENMP
    t = omp_get_thread_num(), T = omp_get_num_threads();
#endif
    for (int k = 0; k < T; ++k) {
      const int s = t + k < T ? t + k : t + k - T;
      const int64_t lo = n * s / T, len = n * (s + 1) / T - lo;
      if (k == 0 && len == 0) break;
      uint64_t v = all[s].taken.load(std::memory_order_relaxed);
      for (;;) {
        const int64_t done = (v & ~uint64_t(0xFFFFFFFF)) == number ? int64_t(v & 0xFFFFFFFF) : 0;
        if (done >= len) break;
        const int64_t some = std::min(most, k ? 1 + (len - done) / 4 : (len - done + 1) / 2);
        if (!all[s].taken.compare_exchange_weak(v, number | uint64_t(done + some), std::memory_order_relaxed)) continue;
        f(lo + done, lo + done + some);
        v = all[s].taken.load(std::memory_order_relaxed);
      }
    }
  }
}

}  // namespace tm_rows

// TM_CONV_LOOP(var, count, chunk) { body }: a parallel loop over var in [0, count), in chunks that the threads take as
// they become free.
#ifdef TURBOMACE_OPENMP
#define TM_CONV_LOOP(var, count, chunk)                \
  TM_PRAGMA(omp parallel for schedule(dynamic, chunk)) \
  for (int64_t var = 0; var < (count); ++var)
#else
#define TM_CONV_LOOP(var, count, chunk) for (int64_t var = 0; var < (count); ++var)
#endif
