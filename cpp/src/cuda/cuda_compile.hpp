#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cuda_kernel_cache.hpp"
#include "cuda_resources.hpp"
#include "turbomace/env.hpp"

namespace turbomace::cuda_detail {

struct NvrtcHeader {
  const char* name;
  const char* source;
};

// The NVRTC options of every TurboMACE program (part of the cache key).
struct NvrtcOptions {
  const char* v[3];
  explicit NvrtcOptions(const std::string& architecture) : v{architecture.c_str(), "--std=c++17", "-default-device"} {}
  static constexpr int n = 3;
};

inline kernel_cache::Key nvrtc_cache_key(const std::string& source, const char* name, const std::string& architecture,
                                         const NvrtcHeader* header) {
  const NvrtcOptions opt(architecture);
  return kernel_cache::make_key(source, name, header ? &header->name : nullptr, header ? &header->source : nullptr,
                                header ? 1 : 0, opt.v, NvrtcOptions::n);
}

// Process-wide counters of the cubin cache (read by tests through _core._kernel_cache_stats); kc_helpers: NVRTC
// helper processes started (cuda_nvrtc_helper.hpp).
enum KernelCacheCounter { kc_hits, kc_compiles, kc_stores, kc_reloads, kc_helpers, kc_count };
inline std::atomic<long>& kernel_cache_counter(int i) {
  static std::atomic<long> c[kc_count];
  return c[i];
}

// Compile `source` to a cubin for `architecture`, through the on-disk cache (cuda_kernel_cache.hpp). `cached`
// (optional) tells whether the cubin came from the cache; a caller whose cuModuleLoadData rejects a cached cubin
// calls again with `refresh` (skip the cache read, compile and overwrite the entry).
//
// Compilation is independent of the calling thread's CUDA context. In
// particular, Symcon compiles parts concurrently and loads all resulting
// modules later on the engine thread, only after every part has succeeded.
// `known` (optional): the program's cache key (nvrtc_cache_key of the same arguments), when the caller has it already
// (hashing the multi-node symcon sources, 0.2-0.4 MB each, is not free).
inline bool compile_nvrtc_run(const std::string& source, const char* name, const std::string& architecture,
                              std::vector<char>& cubin, const char* diagnostic_name, const NvrtcHeader* header,
                              bool* cached, bool refresh, const kernel_cache::Key* known = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  const bool profile = env_flag("TM_PROFILE");
  if (profile) prof_mark(std::string("nvrtc begin ") + diagnostic_name + " " + std::to_string(source.size()));
  auto report = [&](const char* how) {
    if (profile) prof_mark(std::string("nvrtc end ") + diagnostic_name + " " + std::to_string(source.size()) + " " + how);
    if (profile)
      fprintf(stderr, "nvrtc %-18s %9.3f ms  %s (%zu bytes of source)\n", diagnostic_name,
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), how,
              source.size());
  };
  if (cached) *cached = false;
  const kernel_cache::Key key = known ? *known : nvrtc_cache_key(source, name, architecture, header);
  if (!refresh && kernel_cache::load(key, cubin)) {
    kernel_cache_counter(kc_hits)++;
    if (cached) *cached = true;
    report("cache hit");
    return true;
  }
  const NvrtcApi* api = nvrtc_api();  // (dlopen, #501: none without libnvrtc, and the caller uses its generic kernel)
  if (!api) {
    report("no libnvrtc");
    return false;
  }
  const NvrtcOptions opt(architecture);
  NvrtcProgram program;
  if (api->create(&program.handle, source.c_str(), name, header ? 1 : 0, header ? &header->source : nullptr,
                  header ? &header->name : nullptr) != NVRTC_SUCCESS)
    return false;
  if (api->compile(program, NvrtcOptions::n, opt.v) != NVRTC_SUCCESS) {
    size_t size = 0;
    api->log_size(program, &size);
    std::string log(size, '\0');
    api->log(program, log.data());
    fprintf(stderr, "turbomace: NVRTC %s failed (using the generic kernel):\n%s\n", diagnostic_name, log.c_str());
    return false;
  }
  size_t size = 0;
  api->cubin_size(program, &size);
  cubin.resize(size);
  api->cubin(program, cubin.data());
  kernel_cache_counter(kc_compiles)++;
  if (kernel_cache::store(key, cubin)) kernel_cache_counter(kc_stores)++;
  report(refresh ? "compiled (cached cubin did not load)" : "compiled");
  return true;
}

// ------------------------------------------------------------------------------------------------------------
// Prefetch: a first call needs every NVRTC program of the model (conv layers, symmetric-contraction parts), which
// the ops used to compile one after the other while preparing. `NvrtcPrefetch` compiles them at once on a few
// threads, largest source first, as soon as the first call starts (`CudaEngineImpl::prefetch_jit`: before the
// spline tables are built); an op that later asks `compile_nvrtc` for the same program (same cache key, same
// owner engine, same cache directory) takes the finished cubin. The programs and their keys are the ones the op
// would build itself, so the kernels are bit for bit the same; a program nobody asks for is dropped when the
// owner's preparation ends (`drop`). TM_NVRTC_THREADS sets the threads (default min(8, cores); 0 or 1: no prefetch).
struct Prefetched {
  bool ok = false, cached = false;
  std::vector<char> cubin;
};

class NvrtcPrefetch {
 public:
  static NvrtcPrefetch& get() {
    static NvrtcPrefetch p;
    return p;
  }
  static int threads() {
    static const int n = [] {
      const char* v = std::getenv("TM_NVRTC_THREADS");
      if (v && *v) return std::max(0, std::atoi(v));
      return int(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    }();
    return n;
  }
  static const void*& current_owner() {
    thread_local const void* o = nullptr;
    return o;
  }
  static std::string full_key(const kernel_cache::Key& key, const void* owner) {
    char buf[32];
    snprintf(buf, sizeof buf, "|%p|", owner);
    return key.hex() + buf + kernel_cache::directory();
  }
  // queue one program (not started until flush); a program already queued for this owner is skipped. `known`: its
  // cache key, when the caller has it (see compile_nvrtc_run)
  void submit(const void* owner, const std::string& source, const char* name, const std::string& architecture,
              const NvrtcHeader* header, const char* diagnostic_name, int priority = 0,
              const kernel_cache::Key* known = nullptr) {
    if (threads() <= 1) return;
    const kernel_cache::Key ck = known ? *known : nvrtc_cache_key(source, name, architecture, header);
    // a program on disk is read by whoever asks for it (milliseconds): worker threads reading and checking
    // cubins beside the OpenMP table build only slowed it
    if (kernel_cache::exists(ck)) return;
    const std::string fk = full_key(ck, owner);
    std::lock_guard<std::mutex> lk(m_);
    if (entries_.count(fk)) return;
    const NvrtcHeader hdr = header ? *header : NvrtcHeader{nullptr, nullptr};
    const bool has_header = header != nullptr;
    auto task = std::make_shared<std::packaged_task<Prefetched()>>(
        [source, name = std::string(name), architecture, hdr, has_header, dn = std::string(diagnostic_name), ck] {
          Prefetched r;
          r.ok = compile_nvrtc_run(source, name.c_str(), architecture, r.cubin, dn.c_str(), has_header ? &hdr : nullptr,
                                   &r.cached, false, &ck);
          return r;
        });
    entries_[fk] = {owner, task->get_future().share()};
    queue_.push_back({priority, source.size(), [task] { (*task)(); }});
  }
  // start the queued programs, largest first
  void flush() {
    std::lock_guard<std::mutex> lk(m_);
    if (queue_.empty()) return;
    std::stable_sort(queue_.begin(), queue_.end(), [](const Job& a, const Job& b) {
      return a.priority != b.priority ? a.priority < b.priority : a.weight > b.weight;
    });
    const size_t want = std::min<size_t>(size_t(threads()), queue_.size() + running_);
    while (workers_.size() < want && workers_.size() < size_t(threads())) workers_.emplace_back([this] { work(); });
    cv_.notify_all();
  }
  // the finished cubin of a prefetched program (waits for it), or false when none was queued
  bool take(const void* owner, const kernel_cache::Key& key, Prefetched& out) {
    if (threads() <= 1) return false;
    const std::string fk = full_key(key, owner);
    std::shared_future<Prefetched> f;
    {
      std::lock_guard<std::mutex> lk(m_);
      auto it = entries_.find(fk);
      if (it == entries_.end()) return false;
      f = it->second.fut;
      entries_.erase(it);
    }
    try {
      out = f.get();
    } catch (const std::future_error&) {  // drained before it ran: the caller compiles it itself
      return false;
    }
    return true;
  }
  // Wait for the compiles in flight and drop the ones not started. A compile still running while the process
  // exits crashes or spins in libnvrtc, whose statics are destroyed first, so the host drains before then
  // (Python: an atexit hook; engines: the last one's destructor).
  void drain() {
    std::unique_lock<std::mutex> lk(m_);
    queue_.clear();
    entries_.clear();
    cv_idle_.wait(lk, [&] { return running_ == 0; });
  }
  static std::atomic<int>& live_engines() {
    static std::atomic<int> n{0};
    return n;
  }
  // is the program queued for `owner` and not yet finished?
  bool busy(const void* owner, const kernel_cache::Key& key) {
    std::shared_future<Prefetched> f;
    {
      std::lock_guard<std::mutex> lk(m_);
      auto it = entries_.find(full_key(key, owner));
      if (it == entries_.end()) return false;
      f = it->second.fut;
    }
    return f.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
  }
  // forget what `owner` queued and nobody took
  void drop(const void* owner) {
    std::lock_guard<std::mutex> lk(m_);
    for (auto it = entries_.begin(); it != entries_.end();)
      it = it->second.owner == owner ? entries_.erase(it) : std::next(it);
  }
  ~NvrtcPrefetch() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
      queue_.clear();
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }

 private:
  struct Job {
    int priority;  // lower first (0: needed by the first call, 1: for later calls)
    size_t weight;
    std::function<void()> run;
  };
  struct Entry {
    const void* owner;
    std::shared_future<Prefetched> fut;
  };
  void work() {
    for (;;) {
      Job j;
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
        if (stop_) return;
        j = std::move(queue_.front());
        queue_.pop_front();
        ++running_;
      }
      j.run();
      std::lock_guard<std::mutex> lk(m_);
      --running_;
      cv_idle_.notify_all();
    }
  }
  std::mutex m_;
  std::condition_variable cv_, cv_idle_;
  std::deque<Job> queue_;
  std::map<std::string, Entry> entries_;
  std::vector<std::thread> workers_;
  size_t running_ = 0;
  bool stop_ = false;
};

// compile_nvrtc_run, or the cubin a prefetch of this owner has already built (or is building). The key is hashed once
// (`known`: the caller's).
inline bool compile_nvrtc(const std::string& source, const char* name, const std::string& architecture,
                          std::vector<char>& cubin, const char* diagnostic_name,
                          const NvrtcHeader* header = nullptr, bool* cached = nullptr, bool refresh = false,
                          const void* owner = NvrtcPrefetch::current_owner(), const kernel_cache::Key* known = nullptr) {
  const kernel_cache::Key key = known ? *known : nvrtc_cache_key(source, name, architecture, header);
  if (!refresh && owner) {
    Prefetched p;
    const auto t0 = std::chrono::steady_clock::now();
    if (NvrtcPrefetch::get().take(owner, key, p)) {
      if (env_flag("TM_PROFILE"))
        fprintf(stderr, "nvrtc %-18s %9.3f ms  waited for the prefetch\n", diagnostic_name,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      if (!p.ok) return false;  // the failure's log was printed by the prefetching thread
      cubin = std::move(p.cubin);
      if (cached) *cached = p.cached;
      return true;
    }
  }
  return compile_nvrtc_run(source, name, architecture, cubin, diagnostic_name, header, cached, refresh, &key);
}

// Compile (or fetch) and load: `load(cubin)` loads the module and its functions and returns true when they are
// ready. A cached cubin that does not load is recompiled once and its cache entry overwritten.
template <class Load>
bool compile_and_load(const std::string& source, const char* name, const std::string& architecture,
                      const char* diagnostic_name, const NvrtcHeader* header, Load&& load,
                      const kernel_cache::Key* known = nullptr) {
  std::vector<char> cubin;
  bool cached = false;
  const kernel_cache::Key key = known ? *known : nvrtc_cache_key(source, name, architecture, header);
  if (!compile_nvrtc(source, name, architecture, cubin, diagnostic_name, header, &cached, false,
                     NvrtcPrefetch::current_owner(), &key))
    return false;
  if (load(cubin)) return true;
  if (!cached) return false;
  kernel_cache_counter(kc_reloads)++;
  kernel_cache::debug("cached cubin did not load, recompiling", diagnostic_name);
  return compile_nvrtc(source, name, architecture, cubin, diagnostic_name, header, nullptr, true,
                       NvrtcPrefetch::current_owner(), &key) &&
         load(cubin);
}

}  // namespace turbomace::cuda_detail
