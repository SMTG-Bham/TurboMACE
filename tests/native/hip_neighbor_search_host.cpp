// CPU stand-ins for the device intrinsics. The generated geometric predicate,
// image convention and individual lane traversal are exercised unchanged.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>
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
#include "generated-regeneration.hpp"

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
// Exercise the generated receiver traversal on the same wrapped coordinates, including
// the HIP index narrowing. Replace the logical-32 prefix and segmented radix sort on this host.
extern "C" void host_regenerate(int64_t n, int64_t* sys, NlSys* tab, int64_t* bin, int32_t* wrap, double* xw,
                                int64_t* order, int64_t* start, int64_t length, double cutoff, bool self,
                                int64_t* degrees, int64_t edges, int32_t* snd, int32_t* rcv, int32_t* image) {
  vector<int32_t> by_bin(order, order + n), offsets(start, start + length);
  int64_t pos = 0;
  for (int64_t j = 0; j < n; ++j) {
    const int64_t count = degrees[j];
    if (!count) continue;
    assert(pos + count <= edges);
    vector<unsigned long long> key(count);
    vector<int32_t> value(count), unsorted(count), shifts(count * 3);
    int64_t used = 0;
    for (int lane = 0; lane < 32; ++lane) {
      auto visit = [&](auto fn) {
        return fn(j, lane, tab[sys[j]], bin[j], wrap, xw, by_bin.data(), offsets.data(),
                  cutoff * cutoff, self, used, key.data(), value.data(), unsorted.data(), shifts.data());
      };
      auto hits = visit(regen_lane<false>);
      assert(used + hits <= count);
      auto written = visit(regen_lane<true>);
      assert(written == hits);
      used += hits;
    }
    assert(used == count);
    stable_sort(value.begin(), value.end(), [&](int a, int b) { return key[a] < key[b]; });
    for (auto k : value) {
      snd[pos] = unsorted[k];
      rcv[pos] = int32_t(j);
      for (int d = 0; d < 3; ++d) image[3 * pos + d] = shifts[3 * k + d];
      ++pos;
    }
  }
  assert(pos == edges);
}
}  // namespace turbomace
