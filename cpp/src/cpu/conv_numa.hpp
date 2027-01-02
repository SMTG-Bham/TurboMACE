#pragma once
// NUMA-split dynamic schedule of the CPU conv node loops (TM_CONV_NUMA).
//
// The conv's node loops hand out chunks of rows (nodes, or senders in the sender pass) to the threads as they
// become free, which balances the uneven cost per row. When the team spans several NUMA nodes (a run over both
// sockets of a two-socket machine), one shared counter makes the threads of every socket walk the same part of the
// rows at the same time, so the neighbour rows they read sit in both sockets' caches and move between them.
// Here the rows are cut into one contiguous share per NUMA node, in proportion to the team's threads on that node,
// and each node's threads take chunks of their own share first; a thread whose share is finished takes chunks of
// the others' shares, so the load stays balanced. Every row is still taken exactly once, by one thread, and the
// conv's result never depends on which thread computes a row: results are bit-identical to the single counter.
//
// The split applies only when the OpenMP threads may run on CPUs of more than one NUMA node (read once; Linux
// only). Otherwise, and with TM_CONV_NUMA=0, the loops hand out the chunks as before (schedule(dynamic) over the
// rows, see TM_CONV_LOOP below).
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "turbomace/env.hpp"
#include "turbomace/parallel.hpp"

#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace tm_conv_numa {

constexpr int kMaxNodes = 8;  // threads on node k >= kMaxNodes - 1 share the last group

#if defined(__linux__)
// The number of NUMA nodes (/sys/devices/system/node) that hold the CPUs the OpenMP threads may run on.
// Those CPUs are the union of the OpenMP places when places are defined (OMP_PLACES / OMP_PROC_BIND: the runtime
// has then already pinned the calling thread to its own place, so its affinity mask alone would show one core),
// else the calling thread's affinity mask.
inline int affinity_nodes() {
  cpu_set_t set;
  CPU_ZERO(&set);
  bool have = false;
#ifdef TURBOMACE_OPENMP
  const int places = omp_get_num_places();
  for (int pl = 0; pl < places; ++pl) {
    const int np = omp_get_place_num_procs(pl);
    if (np <= 0) continue;
    std::vector<int> ids(static_cast<size_t>(np));
    omp_get_place_proc_ids(pl, ids.data());
    for (int id : ids)
      if (id >= 0 && id < CPU_SETSIZE) CPU_SET(id, &set), have = true;
  }
#endif
  if (!have && sched_getaffinity(0, sizeof(set), &set) != 0) return 1;
  int count = 0;
  for (int node = 0; node < 1024; ++node) {
    char path[96];
    std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    FILE* f = std::fopen(path, "r");
    if (!f) {
      if (node > 64) break;  // node numbers can have gaps; stop well past the last one
      continue;
    }
    char buf[4096];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[n] = 0;
    // cpulist: "0-35,72-107"
    bool used = false;
    for (char* p = buf; *p && !used;) {
      char* end = nullptr;
      const long a = std::strtol(p, &end, 10);
      if (end == p) break;
      long b = a;
      p = end;
      if (*p == '-') {
        b = std::strtol(p + 1, &end, 10);
        p = end;
      }
      for (long c = a; c <= b && !used; ++c)
        if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(int(c), &set)) used = true;
      while (*p == ',' || *p == '\n' || *p == ' ') ++p;
    }
    count += used;
  }
  return std::max(count, 1);
}
#endif

// 0: one share (TM_CONV_NUMA=0, or one NUMA node); 1: split by the threads' NUMA nodes (default when the process
// may run on more than one node); 2: TM_CONV_NUMA=2, split into two shares by thread number (first half of the team,
// second half) on any machine, so tests exercise the shares and the stealing without a two-socket node.
struct Mode {
  int mode = 0, shares = 1;  // shares: how many there are if threads run on all these nodes
};
inline Mode split_mode() {
  static const Mode mode = []() -> Mode {
    const char* v = std::getenv("TM_CONV_NUMA");
    if (v && v[0] == '0') return {0, 1};
    if (v && v[0] == '2') return {2, 2};
#if defined(__linux__) && defined(TURBOMACE_OPENMP)
    const int nodes = std::min(affinity_nodes(), kMaxNodes);
    return {nodes > 1, nodes};
#else
    return {0, 1};
#endif
  }();
  return mode;
}

inline int current_node(int mode) {
#ifdef TURBOMACE_OPENMP
  if (mode == 2) return omp_get_thread_num() * 2 / omp_get_num_threads();
#endif
#if defined(__linux__) && defined(SYS_getcpu)
  unsigned cpu = 0, node = 0;
  if (syscall(SYS_getcpu, &cpu, &node, nullptr) == 0) return node < unsigned(kMaxNodes) ? int(node) : kMaxNodes - 1;
#endif
  (void)mode;
  return 0;
}

// Shared state of one loop; built before the parallel region, joined by every thread of the team.
struct Split {
  int64_t n;      // rows
  int64_t chunk;  // rows per grab
  int mode;
  bool split;
  int64_t nq;     // chunks (the OpenMP loop's trip count): ceil(n / chunk), or with the split the sum over the shares
  alignas(64) std::atomic<int64_t> next[kMaxNodes];
  alignas(64) std::atomic<int> threads[kMaxNodes];
  int64_t hi[kMaxNodes];
  const int64_t* before;  // [n + 1] the work before each row, for shares of equal work; null: shares of equal length
  Split(int64_t rows, int c, const int64_t* work_before = nullptr)
      : n(rows), chunk(c < 1 ? 1 : c), mode(split_mode().mode), split(mode != 0), nq((rows + chunk - 1) / chunk),
        before(work_before) {
    for (int g = 0; g < kMaxNodes; ++g) {
      next[g].store(g == 0 ? 0 : n, std::memory_order_relaxed);
      threads[g].store(0, std::memory_order_relaxed);
      hi[g] = n;
    }
  }
  // Called once by every thread at the start of the region; returns the thread's share (its NUMA node). With the
  // split, the shares are set after all threads have registered: share g holds rows [N*t(<g)/T, N*t(<=g)/T).
  int join() {
    if (!split) return 0;
    const int node = current_node(mode);
    threads[node].fetch_add(1, std::memory_order_relaxed);
#ifdef TURBOMACE_OPENMP
#pragma omp barrier
#pragma omp single
#endif
    {
      int T = 0;
      for (int g = 0; g < kMaxNodes; ++g) T += threads[g].load(std::memory_order_relaxed);
      int64_t lo = 0, cum = 0, q = 0;
      for (int g = 0; g < kMaxNodes; ++g) {
        cum += threads[g].load(std::memory_order_relaxed);
        const int64_t h = cum == T ? n : before ? std::lower_bound(before, before + n, before[0] + (before[n] - before[0]) * cum / T) - before : n * cum / T;
        next[g].store(lo, std::memory_order_relaxed);
        hi[g] = h;
        q += (h - lo + chunk - 1) / chunk;
        lo = h;
      }
      nq = q;
    }  // the single's implicit barrier publishes the shares and nq
    return node;
  }
  // Rows [a, b) of chunk number q: without the split rows [q chunk, (q + 1) chunk); with it the next chunk of the
  // thread's share (or of another share, once its own is done).
  void chunk_rows(int node, int64_t q, int64_t& a, int64_t& b) {
    if (!split) {
      a = q * chunk;
      b = a + chunk < n ? a + chunk : n;
      return;
    }
    if (!take(node, a, b)) a = b = 0;  // not reached: there are as many chunk numbers as chunks
  }
  // Next chunk [a, b): from the thread's own share, else from the others' (each row is handed out once).
  bool take(int node, int64_t& a, int64_t& b) {
    const int G = split ? kMaxNodes : 1;
    for (int k = 0; k < G; ++k) {
      const int g = (node + k) % kMaxNodes;
      if (next[g].load(std::memory_order_relaxed) >= hi[g]) continue;
      const int64_t x = next[g].fetch_add(chunk, std::memory_order_relaxed);
      if (x < hi[g]) {
        a = x;
        b = x + chunk < hi[g] ? x + chunk : hi[g];
        return true;
      }
    }
    return false;
  }
};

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

// f(a, b) for rows [a, b) that cover [0, n), on all threads: a thread takes up to `most` rows of its socket's share, and
// fewer as the share runs out, so that threads finish together. Then it helps with the other shares.
template <class F>
void guided_rows(int64_t n, int64_t most, const F& f) {
  static const bool own_shares = turbomace::env_on("TM_NODE_SHARES");
  if (own_shares && n < (int64_t(1) << 32)) return shared_rows(n, most, f);
  Split split(n, 1);
#ifdef TURBOMACE_OPENMP
#pragma omp parallel
#endif
  {
    const int own = split.join();
#ifdef TURBOMACE_OPENMP
    const int team = omp_get_num_threads();
#else
    const int team = 1;
#endif
    for (int k = 0; k < (split.split ? kMaxNodes : 1); ++k) {
      const int s = (own + k) % kMaxNodes;
      const int64_t threads = split.split ? std::max(1, split.threads[s].load(std::memory_order_relaxed)) : team;
      int64_t a = split.next[s].load(std::memory_order_relaxed);
      while (a < split.hi[s]) {
        const int64_t b = a + std::min(most, 1 + (split.hi[s] - a) / (4 * threads));
        if (!split.next[s].compare_exchange_weak(a, b, std::memory_order_relaxed)) continue;
        f(a, std::min(b, split.hi[s]));
        a = split.next[s].load(std::memory_order_relaxed);
      }
    }
  }
}

}  // namespace tm_conv_numa

// TM_CONV_LOOP(var, count, chunk) { body } TM_CONV_LOOP_END(var): a parallel loop over var in [0, count). The chunks
// are numbered 0 .. nq-1 and handed out by an OpenMP loop with schedule(dynamic, 1), so without the split this is the
// loop as it always ran (schedule(dynamic, chunk) over the rows: chunk q is rows [q chunk, (q + 1) chunk)). With the
// split, the thread that gets a chunk number takes its rows from its own node's share (Split::take; there are as many
// numbers as chunks in all shares, so it always finds one). The body may `continue` (to the next row); it must not
// `break` or `return`. TM_CONV_LOOP_WORK: with the work before each row (Split::before), for rows of different sizes.
#define TM_CONV_LOOP(var, count, c) TM_CONV_LOOP_WORK(var, count, c, nullptr)
#ifdef TURBOMACE_OPENMP
#define TM_CONV_LOOP_WORK(var, count, c, work)                                         \
  tm_conv_numa::Split tm_split_##var(count, c, work);                                  \
  TM_PRAGMA(omp parallel)                                                              \
  {                                                                                    \
    const int tm_share_##var = tm_split_##var.join();                                  \
    const int64_t tm_nq_##var = tm_split_##var.nq;                                     \
    TM_PRAGMA(omp for schedule(dynamic, 1))                                            \
    for (int64_t tm_q_##var = 0; tm_q_##var < tm_nq_##var; ++tm_q_##var) {             \
      int64_t tm_a_##var = 0, tm_b_##var = 0;                                          \
      tm_split_##var.chunk_rows(tm_share_##var, tm_q_##var, tm_a_##var, tm_b_##var);   \
      for (int64_t var = tm_a_##var; var < tm_b_##var; ++var)
#define TM_CONV_LOOP_END(var) \
  }                           \
  }
#else
#define TM_CONV_LOOP_WORK(var, count, c, work) for (int64_t var = 0; var < (count); ++var)
#define TM_CONV_LOOP_END(var)
#endif
