// turbomace-nvrtc-helper: compiles the NVRTC programs of a job file into the on-disk kernel cache and exits
// (cuda_nvrtc_helper.hpp starts it and describes the protocol).
//
// usage: turbomace-nvrtc-helper <job file>
// The job file is deleted once read. libnvrtc is the file the job names (the one the starting process uses), loaded
// with dlopen: the helper links neither libnvrtc nor the CUDA driver or runtime, so it never creates a CUDA context.
// Each program's cache key is recomputed (with that libnvrtc's version) and must equal the job's; the cubins are
// written by compile_nvrtc_run (atomic temporary file and rename; a program already on disk is not compiled again).
// Exit status: 0 every program is on disk, 1 some failed, 2 bad arguments or job file, 3 libnvrtc not loaded.
// Standard error is /dev/null unless the starting process had TM_DEBUG set.

#include <dirent.h>
#include <dlfcn.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "cuda_nvrtc_helper.hpp"

namespace {

struct Api {
  decltype(&::nvrtcVersion) version = nullptr;
  decltype(&::nvrtcCreateProgram) create = nullptr;
  decltype(&::nvrtcDestroyProgram) destroy = nullptr;
  decltype(&::nvrtcCompileProgram) compile = nullptr;
  decltype(&::nvrtcGetProgramLogSize) log_size = nullptr;
  decltype(&::nvrtcGetProgramLog) log = nullptr;
  decltype(&::nvrtcGetCUBINSize) cubin_size = nullptr;
  decltype(&::nvrtcGetCUBIN) cubin = nullptr;
} api;

template <class F>
bool resolve(void* lib, const char* name, F& f) {
  f = reinterpret_cast<F>(dlsym(lib, name));
  return f != nullptr;
}

// Close every descriptor above 3 (the status pipe): nothing the starting process left open (device files, pipes
// of a parent shell) stays held by the helper.
void close_inherited() {
  std::vector<int> fds;
  if (DIR* d = opendir("/proc/self/fd")) {
    const int own = dirfd(d);
    while (const dirent* e = readdir(d)) {
      const int fd = std::atoi(e->d_name);
      if (fd > 3 && fd != own) fds.push_back(fd);
    }
    closedir(d);
  }
  for (int fd : fds) close(fd);
}

}  // namespace

// The NVRTC entry points the shared compile code (cuda_compile.hpp, cuda_kernel_cache.hpp) calls, forwarded to the
// loaded libnvrtc.
nvrtcResult nvrtcVersion(int* major, int* minor) { return api.version(major, minor); }
nvrtcResult nvrtcCreateProgram(nvrtcProgram* prog, const char* src, const char* name, int n, const char* const* headers,
                               const char* const* names) {
  return api.create(prog, src, name, n, headers, names);
}
nvrtcResult nvrtcDestroyProgram(nvrtcProgram* prog) { return api.destroy(prog); }
nvrtcResult nvrtcCompileProgram(nvrtcProgram prog, int n, const char* const* options) {
  return api.compile(prog, n, options);
}
nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram prog, size_t* size) { return api.log_size(prog, size); }
nvrtcResult nvrtcGetProgramLog(nvrtcProgram prog, char* log) { return api.log(prog, log); }
nvrtcResult nvrtcGetCUBINSize(nvrtcProgram prog, size_t* size) { return api.cubin_size(prog, size); }
nvrtcResult nvrtcGetCUBIN(nvrtcProgram prog, char* cubin) { return api.cubin(prog, cubin); }

// libnvrtc opens libnvrtc-builtins.so.<major>.<minor> by name when it compiles. A pip wheel's libnvrtc has no
// RUNPATH: the starting process has the builtins from PyTorch or its library path, but here that name resolves through
// the helper's own library path, which may hold none (every program then fails) or another version's. Loading the
// copy beside the job's libnvrtc first makes the name resolve to it (a loaded library is found by its soname).
// Without one there, the library path decides, as before.
static void preload_builtins(const std::string& nvrtc) {
  const size_t slash = nvrtc.rfind('/');
  int major = 0, minor = 0;
  if (slash == std::string::npos || api.version(&major, &minor) != NVRTC_SUCCESS) return;
  const std::string path =
      nvrtc.substr(0, slash + 1) + "libnvrtc-builtins.so." + std::to_string(major) + "." + std::to_string(minor);
  if (::access(path.c_str(), R_OK) != 0) return;
  if (!dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL))
    fprintf(stderr, "turbomace-nvrtc-helper: cannot load %s: %s\n", path.c_str(), dlerror());
}

int main(int argc, char** argv) {
  using namespace turbomace::cuda_detail;
  signal(SIGPIPE, SIG_IGN);
  close_inherited();
  if (argc != 2) {
    fprintf(stderr, "usage: %s <job file>\n", argv[0]);
    return 2;
  }
  std::string data;
  {
    FILE* f = fopen(argv[1], "rb");
    if (!f) {
      fprintf(stderr, "turbomace-nvrtc-helper: cannot read %s\n", argv[1]);
      return 2;
    }
    char buf[1 << 16];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) data.append(buf, n);
    fclose(f);
    unlink(argv[1]);
  }
  nvrtc_helper::Job job;
  if (!nvrtc_helper::decode(data, job) || job.directory.empty()) {
    fprintf(stderr, "turbomace-nvrtc-helper: invalid job file %s\n", argv[1]);
    return 2;
  }
  std::string().swap(data);
  void* lib = dlopen(job.nvrtc.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!lib || !resolve(lib, "nvrtcVersion", api.version) || !resolve(lib, "nvrtcCreateProgram", api.create) ||
      !resolve(lib, "nvrtcDestroyProgram", api.destroy) || !resolve(lib, "nvrtcCompileProgram", api.compile) ||
      !resolve(lib, "nvrtcGetProgramLogSize", api.log_size) || !resolve(lib, "nvrtcGetProgramLog", api.log) ||
      !resolve(lib, "nvrtcGetCUBINSize", api.cubin_size) || !resolve(lib, "nvrtcGetCUBIN", api.cubin)) {
    fprintf(stderr, "turbomace-nvrtc-helper: cannot load %s: %s\n", job.nvrtc.c_str(), lib ? "symbols" : dlerror());
    return 3;
  }
  preload_builtins(job.nvrtc);
  // the shared compile code reaches NVRTC through nvrtc_api() (cuda_nvrtc.hpp): this library, the parent's
  static NvrtcApi loaded;
  loaded.version = api.version;
  loaded.create = api.create;
  loaded.destroy = api.destroy;
  loaded.compile = api.compile;
  loaded.log_size = api.log_size;
  loaded.log = api.log;
  loaded.cubin_size = api.cubin_size;
  loaded.cubin = api.cubin;
  loaded.provider = job.nvrtc;
  nvrtc_api_override() = &loaded;
  setenv("TM_KERNEL_CACHE", job.directory.c_str(), 1);  // kernel_cache::directory() of the starting process
  std::atomic<size_t> next{0};
  std::atomic<int> failed{0};
  auto work = [&] {
    for (size_t j; (j = next.fetch_add(1)) < job.programs.size();) {
      const auto& p = job.programs[j];
      const NvrtcHeader header{p.header_name.c_str(), p.header_source.c_str()};
      const NvrtcHeader* h = p.has_header ? &header : nullptr;
      const kernel_cache::Key key = nvrtc_cache_key(p.source, p.name.c_str(), p.architecture, h);
      if (std::memcmp(key.digest, p.key.digest, sizeof key.digest) != 0) {  // another libnvrtc or format
        fprintf(stderr, "turbomace-nvrtc-helper: key mismatch for %s (%s), not compiled\n", p.name.c_str(),
                p.key.hex().c_str());
        failed++;
        continue;
      }
      std::vector<char> cubin;
      bool cached = false;
      if (!compile_nvrtc_run(p.source, p.name.c_str(), p.architecture, cubin, p.name.c_str(), h, &cached, false, &key) ||
          !(cached || kernel_cache::exists(key)))
        failed++;
    }
  };
  const size_t nthr = std::max<size_t>(1, std::min<size_t>(size_t(std::max(1, job.threads)), job.programs.size()));
  std::vector<std::thread> pool;
  for (size_t t = 1; t < nthr; ++t) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
  return failed ? 1 : 0;
}
