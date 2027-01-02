#pragma once
// How many OpenMP threads a CPU engine call should use when nobody asked for a number.
//
// A call has 7 to 50 parallel regions. Starting and ending each of them costs more with every thread, so a small
// structure on a large node is slower on all cores than on a few, and how much depends on the machine and on what else
// runs on it. The tuner therefore measures: the first calls on a graph run with all threads, but at most one for each
// atom, as the atoms are what the threads share, then with half of them and so on, as long as that saves time. Before it settles it times the next larger number again, because a program that
// held a core for a moment may have slowed the first attempt. Results have the same bits with any number of threads.
//
// Half of the threads need twice as long for the work itself, so they can only win where starting and ending the loops
// is most of the time. Longer calls keep all threads and are not searched: on a large node each change of the number
// ends or starts threads, and the new ones are often on cores far from the memory that the old ones filled.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace turbomace {

class ThreadTuner {
 public:
  static constexpr int kTimed = 2;           // timed calls per count, the faster one counts
  static constexpr double kGain = 0.95;      // fewer threads have to take less than this part of the time
  static constexpr double kNear = 1.15;      // about the same time: a quarter of the threads may still save some
  static constexpr double kLoops = 150;      // calls longer than this many empty loops keep all threads
  static constexpr int kAgain = 1024;        // calls until the neighbours of the chosen count are tried again, as the
  static constexpr int kAgainMost = 65536;   // load of the machine changes: twice as many each time, up to this,
  static constexpr double kStalled = 3.0;    // or at once after kTimed + 1 calls in a row of this many times the best time
  static constexpr size_t kGraphs = 32;      // remembered graph sizes

  // Threads for a call on a graph with `work` atoms and edges, `atoms` of them atoms; `kind` tells calls with other
  // outputs apart.
  // loop_ms(n) is the time of an empty loop on n threads; without it graphs of any size are searched.
  int choose(int64_t work, int64_t atoms, int kind, int most, double (*loop_ms)(int) = nullptr) {
    settle(loop_ms);
    if (most < 2) return most;
    for (Size& s : sizes_)
      if (s.kind == kind && s.most == most && 4 * std::llabs(work - s.work) <= s.work) now_ = &s;
    if (!now_) {
      if (sizes_.size() == kGraphs) sizes_.erase(sizes_.begin());
      if (sizes_.capacity() < kGraphs) sizes_.reserve(kGraphs);  // now_ stays valid
      sizes_.push_back(Size{work, kind, most, int(std::clamp<int64_t>(atoms, 1, most))});
      now_ = &sizes_.back();
      now_->start(0);
    }
    scale_ = double(now_->work) / double(std::max<int64_t>(work, 1));
    return now_->threads();
  }

  // The time of the call that choose() was asked about. Leave out calls that also built tables.
  void record(double ms) {
    if (now_) ms_ = ms * scale_, timed_ = true;
  }
  // Time spent after that call on the same number of threads (the host's dispersion correction).
  void add(double ms) { ms_ += ms * scale_; }

 private:
  struct Size {
    int64_t work;
    int kind, most;
    int first;                // the count that the search starts from
    int half = 0, best = -1;  // how often `first` is halved: now, and for the best time so far
    int left = 0, again = kAgain, stalled = 0;
    double ms = 0, best_ms = 0;
    enum { Fewer, More, Found } state = Fewer;
    int threads() const { return std::max(1, first >> half); }
    void attempt(int h) {
      half = h;
      left = kTimed + 1;
      ms = std::numeric_limits<double>::infinity();
    }
    void start(int h) {
      state = Fewer;
      best = -1;
      attempt(h);
    }
  };
  // Counts the time of the last call, which is complete when the next one starts.
  void settle(double (*loop_ms)(int)) {
    Size* const last = timed_ ? now_ : nullptr;
    now_ = nullptr;
    timed_ = false;
    if (!last) return;
    Size& s = *last;
    if (s.state == Size::Found) {
      s.stalled = ms_ > kStalled * s.best_ms ? s.stalled + 1 : 0;
      const bool stalled = s.stalled > kTimed;
      if (!stalled && --s.left > 0) return;
      s.again = stalled ? kAgain : std::min(2 * s.again, kAgainMost);
      s.stalled = 0;
      s.start(s.half);
      return;
    }
    if (s.left-- > kTimed) return;  // the first call with another count starts or ends threads
    s.ms = std::min(s.ms, ms_);
    if (s.left > 0) return;
    const bool worth = s.half > 0 || !loop_ms || s.ms < kLoops * loop_ms(s.first);
    const bool better = s.best < 0 || (s.state == Size::Fewer ? s.ms < kGain * s.best_ms : kGain * s.ms <= s.best_ms);
    if (better) s.best = s.half, s.best_ms = s.ms;
    const bool near = s.half == s.best + 1 && s.ms < kNear * s.best_ms;
    if (s.state == Size::Fewer && (better || near) && s.threads() > 1 && worth) return s.attempt(s.half + 1);
    if (s.best > 0 && (better || s.state == Size::Fewer)) {
      s.state = Size::More;
      return s.attempt(s.best - 1);
    }
    s.state = Size::Found;
    s.half = s.best;
    s.left = s.again;
  }

  std::vector<Size> sizes_;
  Size* now_ = nullptr;  // the entry of the last call
  double ms_ = 0;        // and its time, once it is known, for the size of the entry
  double scale_ = 1;     // size of the entry / size of the graph: a list of structures has graphs of many sizes
  bool timed_ = false;
};

}  // namespace turbomace
