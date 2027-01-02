#pragma once
// Thin threading/BLAS layer for the CPU backend.
#include <cstdint>
#include <string>

#ifdef TURBOMACE_OPENMP
#include <omp.h>
#define TM_PRAGMA(x) _Pragma(#x)
#define TM_PARALLEL_FOR TM_PRAGMA(omp parallel for schedule(static))
// on the calling thread alone where `ns` nanoseconds of work are not worth waking the others (see tm_worth)
#define TM_PARALLEL_FOR_IF(ns) TM_PRAGMA(omp parallel for schedule(static) if (tm_worth(ns)))
// dynamic over the nodes, or the calling thread's block of them alone (NodeBlock)
#define TM_NODES_DYN_GRAIN(grain) TM_PRAGMA(omp parallel for schedule(dynamic, grain) if (!tm_block.on()))
#define TM_PARALLEL_FOR_DYN TM_PRAGMA(omp parallel for schedule(dynamic, 16))
// dynamic schedule with a run-time grain (see tm_dyn_grain)
#define TM_PARALLEL_FOR_DYN_GRAIN(grain) TM_PRAGMA(omp parallel for schedule(dynamic, grain))
#define TM_PARALLEL_FOR_DYN_GRAIN_IF(grain, ns) TM_PRAGMA(omp parallel for schedule(dynamic, grain) if (tm_worth(ns)))
inline int tm_thread_id() { return omp_get_thread_num(); }
inline int tm_max_threads() { return omp_get_max_threads(); }
#else
#define TM_PARALLEL_FOR
#define TM_PARALLEL_FOR_IF(ns)
#define TM_NODES_DYN_GRAIN(grain)
#define TM_PARALLEL_FOR_DYN
#define TM_PARALLEL_FOR_DYN_GRAIN(grain)
#define TM_PARALLEL_FOR_DYN_GRAIN_IF(grain, ns)
inline int tm_thread_id() { return 0; }
inline int tm_max_threads() { return 1; }
#endif

// Grain of a dynamic schedule over n independent items: about four chunks per thread, at least 1 and at most
// cap items, so small loops (40 atoms on 16 threads) keep every thread busy while large ones keep the cap's
// chunk (the earlier fixed grain when cap is that grain). static: one private copy per ISA module and TU.
static inline int64_t tm_dyn_grain(int64_t n, int64_t cap) {
  const int64_t g = n / (4 * int64_t(tm_max_threads()));
  return g < 1 ? 1 : g > cap ? cap : g;
}

// A block of nodes that one thread takes through several ops (Engine::run_nodes). While it is set, the loops of these ops
// cover the nodes [lo, hi) of it, on the calling thread. range: the element range (Graph::elem_ptr) the nodes are in.
// rows: the thread's memory for values that no other op needs (Engine::node_rows). list: the block is the nodes list[lo..hi)
// instead, of one element, and all values that its ops use are in that memory.
struct NodeBlock {
  int64_t lo = 0, hi = -1, range = 0;
  void* rows = nullptr;
  const int32_t* list = nullptr;
  bool on() const { return hi >= 0; }
  int64_t first() const { return on() ? lo : 0; }
  int64_t last(int64_t n) const { return on() ? hi : n; }
  int64_t node(int64_t k) const { return list ? int64_t(list[k]) : k; }
};
inline thread_local NodeBlock tm_block;

// Whether a loop of about `ns` nanoseconds on one thread gains from all of them. Waking them and waiting for the last one
// takes 3 to 9 us with 8 threads, 10 to 40 us with 56 and 80 us with 112 (Xeon 8360Y and 8480CL, libgomp), more than
// many loops over the atoms or edges of a small cell. The results are the same either way. static: as tm_dyn_grain.
static inline bool tm_worth(double ns) {
  const int threads = tm_max_threads();
  return threads > 1 && !tm_block.on() && ns > 2000. + 400. * threads;
}
// The time of one thread for a loop that mostly reads and writes `n` bytes. The last loop left them in the caches of all
// cores, so one core gets 10 GB/s of them, a small part of what it gets from its own cache.
static inline double tm_bytes_ns(double n) { return 0.1 * n; }

namespace turbomace::blas {
// Check both resolved GEMMs before CPU workers can enter BLAS.
void check_provider();

// Row-major C[m,n] (+)= alpha * op(A)[m,k] * op(B)[k,n]
void gemm(bool transA, bool transB, int64_t m, int64_t n, int64_t k, double alpha,
          const double* A, int64_t lda, const double* B, int64_t ldb, double beta, double* C,
          int64_t ldc);
void gemm(bool transA, bool transB, int64_t m, int64_t n, int64_t k, double alpha,
          const float* A, int64_t lda, const float* B, int64_t ldb, double beta, float* C,
          int64_t ldc);
// Same as gemm for a non-transposed A, but the rows of A and C are split across the OpenMP threads
// (the BLAS itself is kept single-threaded: it is called from inside our own parallelism).
void gemm_rows(bool transB, int64_t m, int64_t n, int64_t k, double alpha, const double* A,
               int64_t lda, const double* B, int64_t ldb, double beta, double* C, int64_t ldc);
void gemm_rows(bool transB, int64_t m, int64_t n, int64_t k, double alpha, const float* A,
               int64_t lda, const float* B, int64_t ldb, double beta, float* C, int64_t ldc);

// Threads of one engine call (blas.cpp): keeps the linked BLAS single-threaded for the call (thread-local where
// the library allows it, else process-wide while any call runs) and runs the call's OpenMP regions with
// engine_threads threads (0: the calling thread's current count, OMP_NUM_THREADS). Both are restored on exit; only the
// calling thread's OpenMP setting is touched.
class ThreadScope {
 public:
  explicit ThreadScope(int engine_threads);
  ~ThreadScope();
  ThreadScope(const ThreadScope&) = delete;
  ThreadScope& operator=(const ThreadScope&) = delete;

 private:
  int omp_saved_ = 1, blas_saved_ = 0;
  bool restore_ = false, global_ = false;
};
// The notice for a BLAS library whose threads are not controlled (nullptr when it is recognised).
const char* thread_notice();
// The linked BLAS as detected at run time: name (openblas, mkl, blis, aocl, flexiblas, accelerate, reference,
// unknown), the file that provides cblas_dgemm, its version or configuration string, the control used (thread-local,
// global, none, legacy), the threading model of OpenBLAS or of FlexiBLAS's OpenBLAS backend (0 serial, 1 pthreads,
// 2 OpenMP, else -1) and the library's
// current thread count on the calling thread (-1 if it has no query).
struct Info {
  std::string name, path, version, control;
  int openblas_threading = -1, threads = -1;
};
Info info();
}  // namespace turbomace::blas
