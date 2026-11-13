// LD_PRELOAD shim: counts libgomp parallel regions / barriers (forwarding every call unchanged).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
static volatile long cnt[4];  // parallel, parallel_loop, barrier, loop_end
static void *gsym(const char *n) {
  static void *h; if (!h) { h = dlopen("libgomp.so.1", RTLD_LAZY | RTLD_GLOBAL); }
  void *p = h ? dlsym(h, n) : 0; return p ? p : dlsym(RTLD_NEXT, n);
}
void gompcount_get(long *o) { for (int i = 0; i < 4; i++) o[i] = cnt[i]; }
typedef void (*fn_t)(void *);
void GOMP_parallel(fn_t f, void *d, unsigned n, unsigned fl) {
  static void (*r)(fn_t, void *, unsigned, unsigned);
  if (!r) r = gsym("GOMP_parallel");
  __sync_fetch_and_add(&cnt[0], 1); r(f, d, n, fl);
}
#define LOOP(NAME) \
void NAME(fn_t f, void *d, unsigned n, long s, long e, long i, long c, unsigned fl) { \
  static void (*r)(fn_t, void *, unsigned, long, long, long, long, unsigned); \
  if (!r) r = gsym(#NAME); \
  __sync_fetch_and_add(&cnt[1], 1); r(f, d, n, s, e, i, c, fl); }
LOOP(GOMP_parallel_loop_static)
LOOP(GOMP_parallel_loop_dynamic)
LOOP(GOMP_parallel_loop_guided)
LOOP(GOMP_parallel_loop_nonmonotonic_dynamic)
LOOP(GOMP_parallel_loop_nonmonotonic_guided)
void GOMP_parallel_loop_runtime(fn_t f, void *d, unsigned n, long s, long e, long i, unsigned fl) {
  static void (*r)(fn_t, void *, unsigned, long, long, long, unsigned);
  if (!r) r = gsym("GOMP_parallel_loop_runtime");
  __sync_fetch_and_add(&cnt[1], 1); r(f, d, n, s, e, i, fl);
}
void GOMP_barrier(void) {
  static void (*r)(void); if (!r) r = gsym("GOMP_barrier");
  __sync_fetch_and_add(&cnt[2], 1); r();
}
void GOMP_loop_end(void) {
  static void (*r)(void); if (!r) r = gsym("GOMP_loop_end");
  __sync_fetch_and_add(&cnt[3], 1); r();
}
