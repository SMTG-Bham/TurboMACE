#pragma once
// NVRTC helper process (#507): the background compiles of a process (the multi-node symmetric-contraction kernels,
// `CSymcon::poll_jit`) run in a separate executable, `turbomace-nvrtc-helper` (nvrtc_helper_main.cpp, installed
// beside the library that holds this code), which stores the cubins in the on-disk cache (cuda_kernel_cache.hpp) and
// exits. The process that asked for them takes them from the cache once the helper has finished, and can exit at
// once: before, it waited at exit for the compile (about 9 s cold for MACE-OMAT-0 medium), because a compile still
// running when the process exits crashes in libnvrtc.
//
// The helper is started with posix_spawn (no fork of a process that holds a CUDA context), in its own session, with
// standard input and output on /dev/null (standard error too unless TM_DEBUG), and gets its work in a job file in the
// cache directory (which it deletes after reading it): the cache directory, the libnvrtc file this process uses (the
// helper loads the same one, so the NVRTC version and the cache keys agree; it never touches the CUDA driver) and per
// program the source, name, architecture, header and cache key. The helper recomputes each key and refuses a program
// whose key differs. It holds the write end of a pipe; the parent sees end-of-file when the helper has exited, then
// checks once that every cubin is on disk. Cache writes are atomic (temporary file and rename), so two processes
// compiling the same key, or a reader during the write, are safe.
//
// TM_NVRTC_HELPER: unset or "1" the installed helper, "0" off (compile on background threads of this process and wait
// for them at exit, as before), a path containing '/' that executable. The helper is not used (the in-process path
// is) when the kernel cache is off, with TM_NVRTC_THREADS <= 1, with several MPI ranks (launcher variables; "1" or a
// path still forces it), or when it cannot be started.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "cuda_compile.hpp"

#if defined(TM_KERNEL_CACHE_POSIX)
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
#endif

namespace turbomace::cuda_detail::nvrtc_helper {

constexpr char kJobMagic[8] = {'T', 'M', 'N', 'V', 'J', 'O', 'B', '1'};
constexpr const char* kExecutable = "turbomace-nvrtc-helper";

// One program of a job (as compile_nvrtc takes it).
struct Program {
  std::string name, source, architecture, header_name, header_source;
  bool has_header = false;
  kernel_cache::Key key{};
};

struct Job {
  std::string directory;  // the cache directory
  std::string nvrtc;      // the libnvrtc file to load
  int threads = 1;
  std::vector<Program> programs;
};

#if defined(TM_KERNEL_CACHE_POSIX)
// ---------------------------------------------------------------- job file (written here, read by the helper)
namespace job_io {
inline void put(std::string& out, const void* p, size_t n) { out.append(static_cast<const char*>(p), n); }
inline void put_u64(std::string& out, uint64_t v) { put(out, &v, sizeof v); }
inline void put_str(std::string& out, const std::string& s) {
  put_u64(out, s.size());
  out += s;
}
struct Reader {
  const std::string& d;
  size_t at = 0;
  bool ok = true;
  bool take(void* p, size_t n) {
    if (!ok || d.size() - at < n) return ok = false;
    std::memcpy(p, d.data() + at, n);
    at += n;
    return true;
  }
  uint64_t u64() {
    uint64_t v = 0;
    take(&v, sizeof v);
    return v;
  }
  std::string str() {
    const uint64_t n = u64();
    if (!ok || d.size() - at < n) {
      ok = false;
      return std::string();
    }
    std::string s = d.substr(at, size_t(n));
    at += size_t(n);
    return s;
  }
};
}  // namespace job_io

inline std::string encode(const Job& job) {
  using namespace job_io;
  std::string out;
  put(out, kJobMagic, sizeof kJobMagic);
  put_str(out, job.directory);
  put_str(out, job.nvrtc);
  put_u64(out, uint64_t(job.threads));
  put_u64(out, job.programs.size());
  for (const auto& p : job.programs) {
    put_str(out, p.name);
    put_str(out, p.source);
    put_str(out, p.architecture);
    put_u64(out, p.has_header ? 1 : 0);
    put_str(out, p.header_name);
    put_str(out, p.header_source);
    put(out, p.key.digest, sizeof p.key.digest);
  }
  return out;
}

inline bool decode(const std::string& data, Job& job) {
  job_io::Reader r{data};
  char magic[8];
  if (!r.take(magic, sizeof magic) || std::memcmp(magic, kJobMagic, sizeof magic) != 0) return false;
  job.directory = r.str();
  job.nvrtc = r.str();
  job.threads = int(r.u64());
  const uint64_t n = r.u64();
  if (!r.ok || n > (uint64_t(1) << 20)) return false;
  job.programs.clear();
  for (uint64_t i = 0; i < n && r.ok; ++i) {
    Program p;
    p.name = r.str();
    p.source = r.str();
    p.architecture = r.str();
    p.has_header = r.u64() != 0;
    p.header_name = r.str();
    p.header_source = r.str();
    r.take(p.key.digest, sizeof p.key.digest);
    job.programs.push_back(std::move(p));
  }
  return r.ok && r.at == data.size();
}

// ---------------------------------------------------------------- the client side
// Several ranks of one launch (each would start a helper for the same programs; some MPI fabrics also dislike child
// processes): any launcher world size above one.
inline bool several_ranks() {
  for (const char* k : {"OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "WORLD_SIZE"})
    if (env_int(k, 1) > 1) return true;
  return false;
}

// The helper executable to start, or "" when the helper is off.
inline std::string executable() {
  const char* v = std::getenv("TM_NVRTC_HELPER");
  const std::string s = v ? v : "";
  if (s == "0") return std::string();
  if (s.find('/') != std::string::npos) return s;
  if (s != "1" && several_ranks()) return std::string();
  Dl_info info;
  if (!dladdr(reinterpret_cast<const void*>(&executable), &info) || !info.dli_fname) return std::string();
  const std::string lib = info.dli_fname;
  const size_t slash = lib.rfind('/');
  return (slash == std::string::npos ? std::string(".") : lib.substr(0, slash)) + "/" + kExecutable;
}

// One running helper process.
class Run {
 public:
  Run(pid_t pid, int fd, std::vector<kernel_cache::Key> keys, std::string dir, std::string job)
      : pid_(pid), fd_(fd), keys_(std::move(keys)), dir_(std::move(dir)), job_(std::move(job)) {}
  ~Run() {
    if (fd_ >= 0) ::close(fd_);
    // (an unfinished helper keeps running, and needs its job file; the OS reaps it later)
    if (pid_ > 0 && ::waitpid(pid_, nullptr, WNOHANG) == pid_) ::unlink(job_.c_str());
  }
  Run(const Run&) = delete;
  Run& operator=(const Run&) = delete;
  // 0 still compiling, 1 finished with every program on disk, -1 finished without (the caller compiles them itself).
  // A non-blocking read of the pipe: no file system access until the helper has exited.
  int poll() {
    std::lock_guard<std::mutex> lk(m_);
    if (state_ != 0) return state_;
    char c;
    const ssize_t r = ::read(fd_, &c, 1);
    if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return 0;
    ::close(fd_);  // end of file (or an error): the helper has exited
    fd_ = -1;
    int status = 0;
    const bool reaped = ::waitpid(pid_, &status, 0) == pid_;
    pid_ = -1;
    ::unlink(job_.c_str());  // (the helper deletes it once read; not when it died before reading it)
    bool all = true;
    for (const auto& k : keys_) all = all && kernel_cache::exists(k);
    state_ = all ? 1 : -1;
    if (env_flag("TM_DEBUG"))
      fprintf(stderr, "turbomace: nvrtc helper finished (%s, exit %d): %s\n", reaped ? "reaped" : "not a child",
              reaped && WIFEXITED(status) ? WEXITSTATUS(status) : -1,
              all ? "every program is on disk" : "programs missing, compiling them here");
    return state_;
  }
  const std::string& directory() const { return dir_; }

 private:
  std::mutex m_;
  pid_t pid_;
  int fd_;
  int state_ = 0;
  std::vector<kernel_cache::Key> keys_;
  std::string dir_, job_;
};

// Start a helper for `programs` (the ones already on disk are left out), or nullptr when the helper is off or cannot
// start: the caller compiles in this process. A helper of this process already compiling the same programs into
// the same directory (MultiGPU: one engine per device) is shared.
inline std::shared_ptr<Run> start(const std::vector<Program>& programs) {
  if (NvrtcPrefetch::threads() <= 1) return nullptr;
  const std::string dir = kernel_cache::directory();
  if (dir.empty()) return nullptr;
  const std::string exe = executable();
  if (exe.empty()) return nullptr;
  auto fail = [&](const char* why) -> std::shared_ptr<Run> {
    kernel_cache::debug(why, exe);
    return nullptr;
  };
  if (::access(exe.c_str(), X_OK) != 0) return fail("nvrtc helper not used (not found):");
  Dl_info ni;  // the libnvrtc this process loaded (cuda_nvrtc.hpp, #501: dlopen, not linked), for the helper to load too
  const NvrtcApi* nv = nvrtc_api();
  if (!nv || !dladdr(reinterpret_cast<const void*>(nv->version), &ni) || !ni.dli_fname || !std::strchr(ni.dli_fname, '/'))
    return fail("nvrtc helper not used (libnvrtc not located):");
  if (!kernel_cache::make_dirs(dir)) return fail("nvrtc helper not used (cannot create the cache directory):");

  Job job;
  job.directory = dir;
  job.nvrtc = ni.dli_fname;
  job.threads = NvrtcPrefetch::threads();
  std::vector<kernel_cache::Key> keys;
  std::string sig = dir;
  for (const auto& p : programs) {
    sig += "|" + p.key.hex();
    if (kernel_cache::exists(p.key)) continue;
    keys.push_back(p.key);
    job.programs.push_back(p);
  }
  static std::mutex m;
  static std::map<std::string, std::shared_ptr<Run>> running;
  std::lock_guard<std::mutex> lk(m);
  if (auto it = running.find(sig); it != running.end()) {
    if (it->second->poll() == 0) return it->second;
    running.erase(it);
  }
  if (job.programs.empty()) return nullptr;  // (on disk after all: the caller reads them)
  // the largest programs first (the helper starts them in this order)
  std::stable_sort(job.programs.begin(), job.programs.end(),
                   [](const Program& a, const Program& b) { return a.source.size() > b.source.size(); });

  static std::atomic<unsigned> counter{0};
  const std::string path =
      dir + "/nvrtc-job." + std::to_string(long(getpid())) + "." + std::to_string(counter++);
  {
    const std::string data = encode(job);
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) return fail("nvrtc helper not used (cannot write the job file):");
    const bool ok = kernel_cache::write_all(fd, data.data(), data.size());
    if (::close(fd) != 0 || !ok) {
      ::unlink(path.c_str());
      return fail("nvrtc helper not used (cannot write the job file):");
    }
  }
  int p[2];
  if (::pipe2(p, O_CLOEXEC | O_NONBLOCK) != 0) {
    ::unlink(path.c_str());
    return fail("nvrtc helper not used (pipe failed):");
  }
  // the helper's end goes to its descriptor 3; keep it off 0-3 here, so dup2 always makes a new descriptor
  const int w = ::fcntl(p[1], F_DUPFD_CLOEXEC, 10);
  ::close(p[1]);
  if (w < 0) {
    ::close(p[0]);
    ::unlink(path.c_str());
    return fail("nvrtc helper not used (pipe failed):");
  }
  posix_spawn_file_actions_t fa;
  posix_spawnattr_t at;
  posix_spawn_file_actions_init(&fa);
  posix_spawnattr_init(&at);
  posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
  if (!env_flag("TM_DEBUG")) posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
  posix_spawn_file_actions_adddup2(&fa, w, 3);
  sigset_t none, def;
  sigemptyset(&none);
  sigemptyset(&def);
  for (int s : {SIGINT, SIGTERM, SIGHUP, SIGPIPE, SIGCHLD}) sigaddset(&def, s);
  posix_spawnattr_setsigmask(&at, &none);
  posix_spawnattr_setsigdefault(&at, &def);
  short flags = POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF;
#if defined(POSIX_SPAWN_SETSID)
  flags |= POSIX_SPAWN_SETSID;  // its own session: a Ctrl-C at the terminal does not stop it
#else
  flags |= POSIX_SPAWN_SETPGROUP;
  posix_spawnattr_setpgroup(&at, 0);
#endif
  posix_spawnattr_setflags(&at, flags);
  char* argv[] = {const_cast<char*>(exe.c_str()), const_cast<char*>(path.c_str()), nullptr};
  pid_t pid = -1;
  const int rc = posix_spawn(&pid, exe.c_str(), &fa, &at, argv, environ);
  posix_spawn_file_actions_destroy(&fa);
  posix_spawnattr_destroy(&at);
  ::close(w);
  if (rc != 0) {
    ::close(p[0]);
    ::unlink(path.c_str());
    return fail("nvrtc helper not used (did not start):");
  }
  kernel_cache_counter(kc_helpers)++;
  if (env_flag("TM_DEBUG"))
    fprintf(stderr, "turbomace: nvrtc helper %d started: %zu programs into %s\n", int(pid), job.programs.size(),
            dir.c_str());
  prof_mark("nvrtc helper started " + std::to_string(job.programs.size()));
  auto run = std::make_shared<Run>(pid, p[0], std::move(keys), dir, path);
  running[sig] = run;
  return run;
}

#else  // no POSIX: no on-disk cache, so no helper
class Run {
 public:
  int poll() { return -1; }
};
inline std::shared_ptr<Run> start(const std::vector<Program>&) { return nullptr; }
#endif

}  // namespace turbomace::cuda_detail::nvrtc_helper
