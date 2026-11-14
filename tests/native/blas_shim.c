/* A BLAS TurboMACE does not recognise (#314, tests/backends/test_fallback_warnings.py): preloaded with LD_PRELOAD, it
   provides cblas_dgemm and cblas_sgemm and forwards them to the library named by TM_SHIM_BLAS, so the engine's GEMMs
   resolve to this file, which has none of the thread-control functions of OpenBLAS, MKL, BLIS or FlexiBLAS. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*dgemm_t)(int, int, int, int, int, int, double, const double*, int, const double*, int, double,
                        double*, int);
typedef void (*sgemm_t)(int, int, int, int, int, int, float, const float*, int, const float*, int, float, float*,
                        int);

static void* real(const char* name) {
  static void* h = NULL;
  if (!h) {
    const char* path = getenv("TM_SHIM_BLAS");
    h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
    if (!h) {
      fprintf(stderr, "blas_shim: cannot open TM_SHIM_BLAS\n");
      abort();
    }
  }
  return dlsym(h, name);
}

void cblas_dgemm(int o, int ta, int tb, int m, int n, int k, double alpha, const double* a, int lda, const double* b,
                 int ldb, double beta, double* c, int ldc) {
  static dgemm_t f = NULL;
  if (!f) f = (dgemm_t)real("cblas_dgemm");
  f(o, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void cblas_sgemm(int o, int ta, int tb, int m, int n, int k, float alpha, const float* a, int lda, const float* b,
                 int ldb, float beta, float* c, int ldc) {
  static sgemm_t f = NULL;
  if (!f) f = (sgemm_t)real("cblas_sgemm");
  f(o, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
