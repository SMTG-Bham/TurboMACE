#pragma once

#include <condition_variable>
#include <mutex>

// Host emulation schedules many more lanes than a CI machine has CPU
// cores. Park each lane until the last arrival. Spin and backoff in a
// library barrier can otherwise dominate the whole kernel on macOS.
class HipHostBarrier {
  std::mutex mutex_;
  std::condition_variable ready_;
  const int lanes_;
  int waiting_ = 0;
  unsigned generation_ = 0;

 public:
  explicit HipHostBarrier(int lanes = 32) : lanes_(lanes) {}
  void arrive_and_wait() {
    std::unique_lock lock(mutex_);
    if (++waiting_ == lanes_) {
      waiting_ = 0;
      ++generation_;
      lock.unlock();
      ready_.notify_all();
    } else {
      const unsigned old = generation_;
      ready_.wait(lock, [&] { return old != generation_; });
    }
  }
};
