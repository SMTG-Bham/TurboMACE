// Run the actual wave sender with a CPU thread per lane and a blocking workgroup barrier.
// This checks addressing, summation order and uniform participation, not AMD execution.
#include <algorithm>
#include <barrier>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <thread>
#include <vector>

using fp = double;
struct ConvDev {
  int C;
  int nci = 4, nT = 73, n_ins = 2;
  int64_t wcol[2] = {0, C}, in_off[2] = {0, C}, out_off[2] = {0, 0};
  int d2[2] = {2, 2}, sk_ptr[3] = {0, 1, 4}, sm1[4] = {0, 0, 1, 2};
  int sg_ptr[5] = {0, 2, 3, 4, 5}, sord_t[5] = {72, 1, 31, 32, 65}, sord_M[5] = {0, 1, 1, 0, 1};
  int64_t ic_off[4] = {0, C, C, C};
  int ic_d[4] = {1, 3, 3, 3}, ic_m[4] = {0, 0, 1, 2};
};
struct DSpline {
  bool locate(int, int, double r, const fp*&, fp& t, fp&) const {
    t = r;
    return r > 0;
  }
  fp val(const fp*, fp t, int64_t j) const { return t - j; }
};
struct WSrc {
  const fp* Wm;
  int wstride;
};
int64_t csr_row(const int64_t* rows, int64_t n, int64_t edge) {
  return std::upper_bound(rows, rows + n, edge) - rows - 1;
}
void conv_stage_T(const ConvDev& c, const fp* y, fp* out, int lane, int width) {
  for (int i = lane; i < c.nT; i += width) out[i] = y[i];
}

#define __global__
#define __shared__
struct Index { int x, y; };
thread_local Index threadIdx, blockIdx;
fp acc[4 * 64 + 2 * 73];
std::barrier<>* barrier;
void __syncthreads() { barrier->arrive_and_wait(); }
#include "hip_conv_sender.cuh"

template <int Width>
void check(int C, bool spline) {
  const int N = 4, NH = 6, n0 = 1, base = 3, E = 43;
  const int32_t nodes[] = {5, 3, 0, 2}, species[NH] = {};
  const int64_t ptr[] = {0, 1, 1, 4, E}, rows[] = {base, base + 4, base + 4, base + 10, base + E};
  int32_t edges[E], receiver[E + base];
  std::iota(edges, edges + E, 0);
  std::reverse(edges + 4, edges + E);
  ConvDev c{C};
  std::vector<fp> y((base + E) * c.nT), w((base + E) * C * 2), go(N * C * 2), r(E + base);
  std::vector<fp> got(NH * C * 4, 7), expected = got;
  for (auto* v : {&y, &w, &go})
    for (size_t i = 0; i < v->size(); ++i) (*v)[i] = (int(i * 17 % 53) - 26) / 8.;
  for (int e = base; e < E + base; ++e) {
    r[e] = (e % 7) / 4.;
    receiver[e] = int(n0 + csr_row(rows, N, e));
  }
  for (int b = 0; b < 4; ++b)
    for (int u = 0; u < C; ++u) {
      const int s = nodes[b];
      fp sum[4] = {};
      for (auto q = ptr[b]; q < ptr[b + 1]; ++q) {
        const int e = base + edges[q], n = receiver[e] - n0;
        if (spline && !r[e]) continue;
        const fp* t = y.data() + e * c.nT;
        const fp x = go[2 * n * C + u], z = go[(2 * n + 1) * C + u];
        const fp a = spline ? r[e] - u : w[2 * e * C + u];
        const fp d = spline ? r[e] - (C + u) : w[(2 * e + 1) * C + u];
        sum[0] += a * (t[72] * x + t[1] * z);
        sum[1] += d * (t[31] * z);
        sum[2] += d * (t[32] * x);
        sum[3] += d * (t[65] * z);
      }
      expected[s * C + u] += sum[0];
      for (int m = 0; m < 3; ++m) expected[(NH + s * 3 + m) * C + u] += sum[m + 1];
    }

  std::barrier sync(Width);
  barrier = &sync;
  std::vector<std::thread> lanes;
  for (int lane = 0; lane < Width; ++lane)
    lanes.emplace_back([&, lane] {
      threadIdx.x = lane;
      for (int b = 0; b < 4; ++b)
        for (int slab = 0; slab * Width < C; ++slab) {
          blockIdx = {b, slab};
          k_conv_bwd_send_wave<Width>(N, NH, n0, nodes, c, {}, {spline ? nullptr : w.data(), 2 * C},
                                      ptr, edges, base, spline ? receiver : nullptr, rows, species, r.data(),
                                      y.data(), c.nT, go.data(), got.data());
          sync.arrive_and_wait();
        }
    });
  for (auto& lane : lanes) lane.join();
  assert(got == expected);
}

int main() {
  check<32>(7, false);
  check<32>(65, true);
  check<64>(64, false);
  check<64>(97, true);
}
