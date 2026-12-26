// CPU stand-ins for the device intrinsics. The generated geometric predicate,
// image convention and individual lane traversal are exercised unchanged.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
using namespace std;
struct int4 { int x, y, z, w; };
struct { int x = 0; } threadIdx;
int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
void atomicOr(int* out, int value) { *out |= value; }
void atomicMin(unsigned long long* out, unsigned long long value) { *out = min(*out, value); }
#define __device__
#define __forceinline__ inline
double __dadd_rn(double a, double b) { return a + b; }
double __dmul_rn(double a, double b) { return a * b; }
double __dsub_rn(double a, double b) { return a - b; }

#define __HIPCC__
#include "turbomace/hip_native_neighbors.hpp"
#undef __HIPCC__

namespace turbomace {
#include "generated-neighbor-search.hpp"

extern "C" void host_assign(int64_t n, double* x, int64_t* sys, NlSys* tab, int64_t* bin,
                            int32_t* wrap, double* xw, int* err, uintptr_t, int64_t systems) {
  for (int i = 0; i < n; ++i) {
    assert(sys[i] >= 0 && sys[i] < systems);
    assign_one(i, x, sys, tab, bin, wrap, xw, err);
  }
}

extern "C" void host_pairs(bool fill, int64_t n, double* x, int64_t* sys, NlSys* tab, int64_t* bin,
                           int32_t* wrap, double* xw, int64_t* order, int64_t* start, double cutoff,
                           bool self, int64_t* offsets, int* snd, int* rcv, int* image, int* err,
                           unsigned long long* bad, uintptr_t, int64_t limit, int64_t systems,
                           int64_t bins, int64_t edges, bool receiving) {
  assert(start[bins] == n);
  for (int i = 0; i < n; ++i) {
    assert(sys[i] >= 0 && sys[i] < systems);
    int64_t count = 0;
    for (int lane = 0; lane < 32; ++lane) {
      auto apply = [&](auto fn) {
        return fn(i, lane, n, x, tab[sys[i]], bin[i], wrap, xw, order, start, cutoff * cutoff,
                  self, limit < 0 ? n : limit, fill ? offsets[i] + count : 0, snd, rcv, image, err, bad, nullptr);
      };
      if (fill) count += apply(lane_pairs<true>);
      else if (receiving) count += apply(lane_pairs<false, false, true>);
      else count += apply(lane_pairs<false>);
    }
    if (fill) assert(offsets[i] + count == (i + 1 == n ? edges : offsets[i + 1]));
    else offsets[i] = count;
  }
}
}  // namespace turbomace
