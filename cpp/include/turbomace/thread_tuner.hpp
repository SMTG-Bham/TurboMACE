#pragma once
// How many OpenMP threads a CPU engine call should use when nobody asked for a number.
//
// A call has about 50 parallel regions. Starting and ending each of them costs more with every thread, so a small
// structure on a large node is slower on all cores than on a few, and how much depends on the machine and on what else
// runs on it. The tuner therefore measures: the first calls on a graph run with all threads, then with half of them and
// so on, as long as that saves time. Results have the same bits with any number of threads.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace turbomace {

class ThreadTuner {
 public:
  static constexpr int kTimed = 2;          // timed calls per count, the faster one counts
  static constexpr double kGain = 0.97;     // fewer threads have to take less than this part of the time
  static constexpr double kLongMs = 200.0;  // longer calls keep all threads: trying would cost more than it finds
  static constexpr int kAgain = 4096;       // calls until the search is repeated, as the load of the machine changes
  static constexpr size_t kGraphs = 32;     // remembered graph sizes

  // Threads for a call on a graph with `work` atoms and edges; `kind` tells calls with other outputs apart.
  int choose(int64_t work, int kind, int most) {
    settle();
    if (most < 2) return most;
    for (Size& s : sizes_)
      if (s.kind == kind && s.most == most && 4 * std::llabs(work - s.work) <= s.work) now_ = &s;
    if (!now_) {
      if (sizes_.size() == kGraphs) sizes_.erase(sizes_.begin());
      if (sizes_.capacity() < kGraphs) sizes_.reserve(kGraphs);  // now_ stays valid
      sizes_.push_back(Size{work, kind, most});
      now_ = &sizes_.back();
      now_->start(most);
    }
    return now_->threads;
  }

  // The time of the call that choose() was asked about. Leave out calls that also built tables.
  void record(double ms) {
    if (now_) ms_ = ms, timed_ = true;
  }
  // Time spent after that call on the same number of threads (the host's dispersion correction).
  void add(double ms) { ms_ += ms; }

 private:
  struct Size {
    int64_t work;
    int kind, most;
    int threads = 0, best = 0, left = 0;
    double ms = 0, best_ms = 0;
    bool found = false;
    void attempt(int n) {
      threads = n;
      left = kTimed + 1;
      ms = std::numeric_limits<double>::infinity();
    }
    void start(int n) {
      found = false;
      best = 0;
      attempt(n);
    }
  };
  // Counts the time of the last call, which is complete when the next one starts.
  void settle() {
    Size* const last = timed_ ? now_ : nullptr;
    now_ = nullptr;
    timed_ = false;
    if (!last) return;
    Size& s = *last;
    if (s.found) {
      if (--s.left <= 0) s.start(std::min(s.most, 4 * s.threads));
      return;
    }
    if (s.left-- > kTimed) return;  // the first call with another count starts or ends threads
    s.ms = std::min(s.ms, ms_);
    if (s.left > 0) return;
    const bool better = s.best == 0 || s.ms < kGain * s.best_ms;
    if (better) s.best = s.threads, s.best_ms = s.ms;
    if (better && s.threads > 1 && s.ms < kLongMs) {
      s.attempt(s.threads / 2);
    } else {
      s.found = true;
      s.threads = s.best;
      s.left = kAgain;
    }
  }

  std::vector<Size> sizes_;
  Size* now_ = nullptr;  // the entry of the last call
  double ms_ = 0;        // and its time, once it is known
  bool timed_ = false;
};

}  // namespace turbomace
