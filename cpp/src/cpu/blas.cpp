// BLAS wrappers shared by the float64 and float32 CPU engines (compiled once per ISA module), and the control of
// the BLAS library's own threads during engine calls.
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "turbomace/env.hpp"
#include "turbomace/parallel.hpp"

#ifdef TURBOMACE_ACCELERATE
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#if !defined(__APPLE__) && !defined(_WIN32)
#include <dlfcn.h>
#include <link.h>
#define TM_BLAS_DLSYM 1
#endif

extern "C" void openblas_set_num_threads(int) __attribute__((weak));

namespace turbomace::blas {

// ---------------------------------------------------------------------------------------------------------------
// Thread control. The engine runs its own OpenMP threads and calls the BLAS from inside them, so the BLAS must stay
// single-threaded during a call. The library is identified once, from the file that provides cblas_dgemm (dladdr)
// and the control functions found in it or in this module's dependencies (dlsym), never from names in the build:
//   MKL         MKL_Set_Num_Threads_Local: thread-local, set to 1 on the calling thread for the call and restored;
//               each OpenMP worker that calls a GEMM sets its own to 1 once (workers of a GNU OpenMP team are
//               invisible to MKL's Intel threading layer, which would otherwise start a team per worker).
//   BLIS, AOCL  bli_thread_set_num_threads: per application thread (BLIS docs/Multithreading.md); as MKL.
//   OpenBLAS    openblas_set_num_threads is global to the process. pthreads builds: set to 1 while at least one
//               engine call runs and restored after the last one, so NumPy sharing the library keeps its threads
//               outside engine calls. OpenMP builds run single-threaded inside our parallel regions by themselves
//               and their setter changes the calling thread's OpenMP thread count, so they are left alone.
//   FlexiBLAS   flexiblas_set_num_threads (global; forwarded to the backend): as an OpenBLAS pthreads build, except
//               with an OpenBLAS backend that is an OpenMP or serial build (found with dl_iterate_phdr): nothing.
//   Accelerate  not controlled (macOS; read from the code, not run).
//   other       not controlled; Engine::notify records a notice once (blas::thread_notice).
// The calling thread's OpenMP thread count is saved before the BLAS is touched and put back after it (a backend's
// setter may change it), and replaced by the engine's own count (Engine::set_num_threads) during the call.
// TM_BLAS_SCOPE=0: the earlier rule, openblas_set_num_threads(1) once for the whole process, nothing else.
//
// Concurrent calls (#822). The engine's OpenMP threads call the GEMMs at the same time (radial tables, row chunks,
// edge MLPs), each on its own A and C. The libraries above are safe to call so; Cray libsci (26.03, Grace) is not:
// concurrent dgemm calls crash in its packing routines whatever its thread variables say. For libsci and any
// unrecognised library the GEMMs are serialised (one at a time, the rest of the parallel work still parallel).
// TM_BLAS_SERIAL=1 serialises every library, 0 none (for a library known to be safe that is not recognised).
namespace {

enum class Kind { None, Local, Global };

struct Lib {
  std::string name = "unknown", path, version;
  Kind kind = Kind::None;
  bool known = false;      // recognised (a notice is recorded for an unrecognised library)
  bool concurrent = false;  // safe to call from several threads at once (else blas::gemm serialises the calls)
  int threading = -1;      // OpenBLAS: openblas_get_parallel() (0 serial, 1 pthreads, 2 OpenMP); else -1
  int (*get)() = nullptr;  // current thread count of the calling thread (Local) or the process (Global)
  void (*set)(int) = nullptr;
  int (*set_local)(int) = nullptr;  // MKL: returns the previous thread-local value (0: none)
};

bool legacy() {
  static const bool v = !env_on("TM_BLAS_SCOPE");
  return v;
}

#ifdef TM_BLAS_DLSYM
// adapters with plain int signatures (BLIS counts are dim_t, int64 in the default build)
using I64Get = int64_t (*)();
using I64Set = void (*)(int64_t);
I64Get bli_get = nullptr;
I64Set bli_set = nullptr;
int blis_get() { return int(bli_get()); }
void blis_set(int n) { bli_set(int64_t(n)); }
using IntGet = int (*)();
using IntSet = void (*)(int);
IntSet ob_set = nullptr, fx_set = nullptr;
IntGet ob_get = nullptr, fx_get = nullptr;
int openblas_get() { return ob_get(); }
void openblas_set(int n) { ob_set(n); }
int flexi_get() { return fx_get(); }
void flexi_set(int n) { fx_set(n); }
int (*mkl_local)(int) = nullptr;
int (*mkl_max)() = nullptr;
int mkl_get() { return mkl_max(); }

// openblas_get_parallel() of an OpenBLAS loaded in the process (FlexiBLAS's backend is loaded by FlexiBLAS, not
// linked): the largest value found, -1 if none
int loaded_openblas_threading() {
  int par = -1;
  dl_iterate_phdr(
      [](dl_phdr_info* i, size_t, void* out) -> int {
        if (!i->dlpi_name || !std::strstr(i->dlpi_name, "openblas")) return 0;
        if (void* h = dlopen(i->dlpi_name, RTLD_LAZY | RTLD_NOLOAD)) {
          if (auto f = reinterpret_cast<int (*)()>(dlsym(h, "openblas_get_parallel")))
            *static_cast<int*>(out) = std::max(*static_cast<int*>(out), f());
          dlclose(h);
        }
        return 0;
      },
      &par);
  return par;
}
#endif

Lib detect() {
  Lib L;
#ifdef TURBOMACE_ACCELERATE
  L.name = "accelerate";
  L.known = true;
  L.concurrent = true;
  return L;
#elif defined(TM_BLAS_DLSYM)
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&cblas_dgemm), &info) && info.dli_fname) L.path = info.dli_fname;
  Dl_info self{};
  dladdr(reinterpret_cast<const void*>(&detect), &self);
  // the library that runs the GEMMs (and its dependencies), then, for MKL's split libraries whose service functions
  // live in another file, this module's dependencies. Never this module's for another provider: a cblas_dgemm
  // interposed by some other library must not be taken for the OpenBLAS this module was linked with.
  const std::string file = L.path.substr(L.path.rfind('/') == std::string::npos ? 0 : L.path.rfind('/') + 1);
  void* handles[2] = {nullptr, nullptr};
  if (!L.path.empty()) handles[0] = dlopen(L.path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
  if (self.dli_fname && file.rfind("libmkl", 0) == 0) handles[1] = dlopen(self.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
  auto sym = [&](const char* s) -> void* {
    for (void* h : handles)
      if (h)
        if (void* p = dlsym(h, s)) return p;
    return nullptr;
  };
  // MKL: the C names (the lower-case mkl_set_num_threads_local, taken by value, crashes; presumably
  // the Fortran interface, which takes its argument by reference)
  if (void* p = sym("MKL_Set_Num_Threads_Local")) {
    L.name = "mkl";
    mkl_local = reinterpret_cast<int (*)(int)>(p);
    mkl_max = reinterpret_cast<int (*)()>(sym("MKL_Get_Max_Threads"));
    if (auto ver = reinterpret_cast<void (*)(char*, int)>(sym("MKL_Get_Version_String"))) {
      char buf[256] = {};
      ver(buf, int(sizeof buf) - 1);
      L.version = buf;
    }
    L.kind = Kind::Local;
    L.set_local = mkl_local;
    if (mkl_max) L.get = mkl_get;
  } else if ((fx_set = reinterpret_cast<IntSet>(sym("flexiblas_set_num_threads"))) &&
             (fx_get = reinterpret_cast<IntGet>(sym("flexiblas_get_num_threads")))) {
    L.name = "flexiblas";
    if (auto cur = reinterpret_cast<int (*)(char*, size_t)>(sym("flexiblas_current_backend"))) {
      char buf[256] = {};
      cur(buf, sizeof buf - 1);
      L.version = std::string("backend ") + buf;
    }
    L.get = flexi_get;
    // an OpenBLAS OpenMP backend needs nothing (see OpenBLAS below); setting and restoring it through FlexiBLAS on
    // every call costs about 1% on small single-threaded calls
    std::string backend = L.version;
    std::transform(backend.begin(), backend.end(), backend.begin(), [](unsigned char c) { return char(std::toupper(c)); });
    L.threading = backend.find("OPENBLAS") != std::string::npos ? loaded_openblas_threading() : -1;
    if (L.threading != 2 && L.threading != 0) {
      L.kind = Kind::Global;
      L.set = flexi_set;
    }
  } else if ((bli_set = reinterpret_cast<I64Set>(sym("bli_thread_set_num_threads"))) &&
             (bli_get = reinterpret_cast<I64Get>(sym("bli_thread_get_num_threads")))) {
    if (auto ver = reinterpret_cast<const char* (*)()>(sym("bli_info_get_version_str"))) L.version = ver();
    std::string v = L.version + " " + file;
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    L.name = v.find("aocl") != std::string::npos ? "aocl" : "blis";
    L.kind = Kind::Local;
    L.get = blis_get;
    L.set = blis_set;
  } else if ((ob_set = reinterpret_cast<IntSet>(sym("openblas_set_num_threads")))) {
    L.name = "openblas";
    ob_get = reinterpret_cast<IntGet>(sym("openblas_get_num_threads"));
    if (auto cfg = reinterpret_cast<char* (*)()>(sym("openblas_get_config"))) L.version = cfg();
    if (auto par = reinterpret_cast<int (*)()>(sym("openblas_get_parallel"))) L.threading = par();
    if (ob_get) L.get = openblas_get;
    // pthreads builds (1), or no openblas_get_parallel: set to 1 while engine calls run. OpenMP builds (2; 0.3.27
    // num_cpu_avail): inside an OpenMP parallel region they use blas_omp_threads_local (1 unless
    // openblas_set_num_threads_local raised it), outside one omp_get_max_threads(), i.e. the engine's own idle team,
    // and their openblas_set_num_threads(1) is undone by the next call; nothing to do. Serial builds (0): nothing.
    if ((L.threading == 1 || L.threading < 0) && ob_get) {
      L.kind = Kind::Global;
      L.set = openblas_set;
    }
  } else if (file.rfind("libblas.", 0) == 0 || file.rfind("libcblas.", 0) == 0) {
    L.name = "reference";  // Netlib reference BLAS: single-threaded
  } else if (file.rfind("libsci", 0) == 0) {
    L.name = "libsci";  // Cray: threads not controlled, concurrent calls unsafe (#822)
  } else {
    L.name = "unknown";
  }
  L.known = L.name != "unknown" && L.name != "libsci";
  L.concurrent = L.known;
  for (void* h : handles)
    if (h) dlclose(h);  // RTLD_NOLOAD handles only add a reference
  return L;
#else
  if (openblas_set_num_threads) {
    L.name = "openblas";
    L.known = true;
    L.concurrent = true;
  }
  return L;
#endif
}

const Lib& lib() {
  static const Lib L = detect();
  return L;
}

// the GEMMs one at a time (TM_BLAS_SERIAL: 1 always, 0 never; unset: a library not known to be safe)
bool serial() {
  static const bool v = [] {
    const char* e = std::getenv("TM_BLAS_SERIAL");
    if (e && *e) return std::string(e) != "0";
    return !lib().concurrent;
  }();
  return v;
}
std::mutex s_mutex;

void legacy_once() {
  static const bool once = [] {
    if (openblas_set_num_threads) openblas_set_num_threads(1);
    return true;
  }();
  (void)once;
}

// process-wide state of a Global library: engine calls running, and the count to restore after the last one
std::mutex g_mutex;
int g_active = 0, g_saved = -1;

// OpenMP workers set a thread-local library to one thread the first time they call a GEMM (they stay at one:
// they only run inside parallel regions, where the BLAS should not start threads of its own)
inline void worker_serial() {
#ifdef TURBOMACE_OPENMP
  static thread_local bool done = false;
  if (done || !omp_in_parallel() || tm_thread_id() == 0) return;
  done = true;
  const Lib& L = lib();
  if (L.kind != Kind::Local || legacy()) return;
  if (L.set_local) L.set_local(1);
  else if (L.set) L.set(1);
#endif
}

}  // namespace

ThreadScope::ThreadScope(int engine_threads) {
#ifdef TURBOMACE_OPENMP
  omp_saved_ = omp_get_max_threads();
#endif
  if (legacy()) {
    legacy_once();
  } else {
    const Lib& L = lib();
    if (L.kind == Kind::Local) {
      if (L.set_local) {
        blas_saved_ = L.set_local(1);
        restore_ = true;
      } else if (L.get && L.set) {
        const int cur = L.get();
        if (cur != 1) {
          L.set(1);
          blas_saved_ = cur;
          restore_ = true;
        }
      }
    } else if (L.kind == Kind::Global) {
      std::lock_guard<std::mutex> lock(g_mutex);
      if (g_active++ == 0) {
        const int cur = L.get();
        g_saved = cur;
        if (cur != 1) L.set(1);
      }
      global_ = true;
    }
  }
#ifdef TURBOMACE_OPENMP
  const int want = engine_threads > 0 ? engine_threads : omp_saved_;
  if (omp_get_max_threads() != want) omp_set_num_threads(want);
#else
  (void)engine_threads;
#endif
}

ThreadScope::~ThreadScope() {
  const Lib& L = lib();
  if (restore_) {
    if (L.set_local) L.set_local(blas_saved_);
    else if (L.set) L.set(blas_saved_);
  }
  if (global_) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (--g_active == 0 && g_saved != 1 && g_saved > 0) L.set(g_saved);
  }
#ifdef TURBOMACE_OPENMP
  if (omp_get_max_threads() != omp_saved_) omp_set_num_threads(omp_saved_);
#endif
}

const char* thread_notice() {
  if (legacy()) return nullptr;
  static const std::string msg = [] {
    const Lib& L = lib();
    if (L.known) return std::string();
    if (L.name == "libsci")
      return "the BLAS library " + L.path + " is Cray libsci: its threads are not controlled (set its own thread "
             "count to 1 if it is multithreaded), and its GEMMs are run one at a time because concurrent calls into "
             "it crash (#822; TM_BLAS_SERIAL=0 allows them). OpenBLAS, MKL or BLIS run them in parallel";
    return "the BLAS library " + (L.path.empty() ? std::string("linked into turbomace") : L.path) +
           " is not one TurboMACE recognises (OpenBLAS, MKL, BLIS, AOCL, FlexiBLAS, Accelerate), so its threads are "
           "not controlled: if it is multithreaded, set its own thread count to 1 (for example its "
           "<NAME>_NUM_THREADS variable) or the engine's threads and the BLAS's may oversubscribe the cores. Its "
           "GEMMs are also run one at a time, since concurrent calls are not known to be safe (TM_BLAS_SERIAL=0 "
           "allows them); OpenBLAS, MKL or BLIS run them in parallel";
  }();
  return msg.empty() ? nullptr : msg.c_str();
}

Info info() {
  const Lib& L = lib();
  Info r;
  r.name = L.name;
  r.path = L.path;
  r.version = L.version;
  r.control = legacy() ? "legacy" : L.kind == Kind::Local ? "thread-local" : L.kind == Kind::Global ? "global" : "none";
  r.openblas_threading = L.threading;
  r.threads = L.get ? L.get() : -1;
  r.concurrent = serial() ? "serialised" : "parallel";
  return r;
}

// ---------------------------------------------------------------------------------------------------------------
namespace {
template <class T>
inline void scale_c(int64_t m, int64_t n, T beta, T* C, int64_t ldc) {
  if (beta == T(0))  // BLAS semantics: C is not read (it may be uninitialised)
    for (int64_t i = 0; i < m; ++i)
      for (int64_t j = 0; j < n; ++j) C[i * ldc + j] = T(0);
  else if (beta != T(1))
    for (int64_t i = 0; i < m; ++i)
      for (int64_t j = 0; j < n; ++j) C[i * ldc + j] *= beta;
}
}  // namespace

void gemm(bool tA, bool tB, int64_t m, int64_t n, int64_t k, double alpha, const double* A,
          int64_t lda, const double* B, int64_t ldb, double beta, double* C, int64_t ldc) {
  if (m == 0 || n == 0) return;
  if (k == 0) return scale_c(m, n, beta, C, ldc);
  worker_serial();
  std::unique_lock<std::mutex> lock(s_mutex, std::defer_lock);
  if (serial()) lock.lock();
  cblas_dgemm(CblasRowMajor, tA ? CblasTrans : CblasNoTrans, tB ? CblasTrans : CblasNoTrans,
              int(m), int(n), int(k), alpha, A, int(lda), B, int(ldb), beta, C, int(ldc));
}

void gemm(bool tA, bool tB, int64_t m, int64_t n, int64_t k, double alpha, const float* A,
          int64_t lda, const float* B, int64_t ldb, double beta, float* C, int64_t ldc) {
  if (m == 0 || n == 0) return;
  if (k == 0) return scale_c(m, n, float(beta), C, ldc);
  worker_serial();
  std::unique_lock<std::mutex> lock(s_mutex, std::defer_lock);
  if (serial()) lock.lock();
  cblas_sgemm(CblasRowMajor, tA ? CblasTrans : CblasNoTrans, tB ? CblasTrans : CblasNoTrans,
              int(m), int(n), int(k), float(alpha), A, int(lda), B, int(ldb), float(beta), C,
              int(ldc));
}

namespace {
template <class T>
void rows_impl(bool tB, int64_t m, int64_t n, int64_t k, double alpha, const T* A, int64_t lda,
               const T* B, int64_t ldb, double beta, T* C, int64_t ldc) {
  // our own threads do the splitting; the BLAS is kept single-threaded by the engine call's ThreadScope
  // (TM_BLAS_SCOPE=0: openblas_set_num_threads(1) here, once for the process)
  if (legacy()) legacy_once();
  const int64_t nchunk = std::min<int64_t>(tm_max_threads(), m / 64);
  if (nchunk <= 1) return gemm(false, tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
  TM_PARALLEL_FOR
  for (int64_t c = 0; c < nchunk; ++c) {
    const int64_t r0 = m * c / nchunk, r1 = m * (c + 1) / nchunk;
    gemm(false, tB, r1 - r0, n, k, alpha, A + r0 * lda, lda, B, ldb, beta, C + r0 * ldc, ldc);
  }
}
}  // namespace

void gemm_rows(bool tB, int64_t m, int64_t n, int64_t k, double alpha, const double* A, int64_t lda,
               const double* B, int64_t ldb, double beta, double* C, int64_t ldc) {
  rows_impl(tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void gemm_rows(bool tB, int64_t m, int64_t n, int64_t k, double alpha, const float* A, int64_t lda,
               const float* B, int64_t ldb, double beta, float* C, int64_t ldc) {
  rows_impl(tB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

}  // namespace turbomace::blas
