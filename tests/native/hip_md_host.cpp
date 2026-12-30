// Run generated HIP kernels one block at a time with a host thread per lane.
// This checks arithmetic, scratch layout and phase barriers. Device scheduling,
// wave size and memory visibility between concurrent blocks require ROCm.
#include "turbomace/hip_native_md.hpp"
#include "turbomace/md_cell.hpp"
#include "turbomace/md_chain.hpp"
#include <algorithm>
#include <atomic>
#include "hip_block_barrier.hpp"
#include <bit>
#include <cassert>
#include <cmath>
#include <numeric>
#include <thread>
#include <vector>
using namespace std;

#define __device__
#define __host__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __launch_bounds__(...)
double __dadd_rn(double x, double y) { return x + y; }
double __dsub_rn(double x, double y) { return x - y; }
double __dmul_rn(double x, double y) { return x * y; }
double __ddiv_rn(double x, double y) { return x / y; }
double __fma_rn(double x, double y, double z) { return fma(x, y, z); }
double __longlong_as_double(long long x) { return bit_cast<double>(x); }
void __threadfence() { atomic_thread_fence(memory_order_seq_cst); }
unsigned atomicAdd(unsigned* ptr, unsigned n) { return atomic_ref<unsigned>(*ptr).fetch_add(n); }

namespace turbomace {
constexpr int kBlock = 256, kRows = 4;
struct Index { int x; };
thread_local Index threadIdx, blockIdx, gridDim;
constexpr Index blockDim{kBlock};
HipHostBarrier sync_point(kBlock);
void __syncthreads() { sync_point.arrive_and_wait(); }
int __syncthreads_or(int x) {
  static int flags[kBlock];
  flags[threadIdx.x] = x;
  __syncthreads();
  const bool result = any_of(begin(flags), end(flags), [](int f) { return f; });
  __syncthreads();
  return result;
}
namespace hip_detail::subgroup {
double shuffle_xor32(double x, int offset) {
  static double values[kBlock];
  static HipHostBarrier groups[kBlock / 32];
  auto& group = groups[threadIdx.x / 32];
  values[threadIdx.x] = x;
  group.arrive_and_wait();
  const double y = values[threadIdx.x ^ offset];
  group.arrive_and_wait();
  return y;
}
}
#include "generated-md.hpp"

void launch(int blocks, auto kernel) {
  vector<thread> threads;
  for (int t = 0; t < kBlock; ++t)
    threads.emplace_back([&, t] {
      threadIdx.x = t;
      gridDim.x = blocks;
      for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
        kernel();
        __syncthreads();
      }
    });
  for (auto& th : threads) th.join();
}

uintptr_t ptr(auto& v) { return reinterpret_cast<uintptr_t>(v.data()); }

vector<double> step(bool split, bool langevin, bool fix_com, bool invalid) {
  // Partial final chunk, nonuniform masses, pre-drawn noise, virial snapshot.
  constexpr int n = kBlock + 13, n3 = 3 * n, size = 3 * n3 + 10;
  constexpr int chunks = (n + kBlock - 1) / kBlock;
  vector<double> state(size), ring(2 * size, -1.), anchor(n3), noise(n3), scratch(5 * chunks);
  vector<double> mass(n), inv(n), sigma(n), total(1), extra{0.375}, check(4, -1.);
  vector<int64_t> offsets{0, n}, slot{9};
  vector<unsigned> ticket{0};
  double *x = state.data(), *v = x + n3, *f = v + n3, *energy = f + n3, *w = energy + 1;
  for (int i = 0; i < n; ++i) {
    mass[i] = 1 + i % 7;
    inv[i] = 1 / mass[i];
    total[0] += mass[i];
    sigma[i] = 0.2 * sqrt(inv[i]);
  }
  for (int j = 0; j < n3; ++j) {
    anchor[j] = x[j] = sin(0.9 * j);
    v[j] = 0.6 * cos(0.17 * j);
    f[j] = sin(0.21 * j);
    noise[j] = cos(0.34 * j);
  }
  *energy = invalid ? INFINITY : -1.25;
  iota(w, w + 9, 2.);
  const auto before = state;
  const double half = 0.03125, dt = 2 * half, c1 = 0.92;
  HipMdPreArgs a{n, 1, size, 1, langevin, fix_com, 0, half, dt, c1, ptr(offsets),
                 uintptr_t(x), uintptr_t(v), uintptr_t(f), uintptr_t(energy), uintptr_t(w),
                 ptr(ring), ptr(slot), ptr(inv), ptr(mass), ptr(total), ptr(sigma), ptr(noise),
                 ptr(anchor), ptr(extra), ptr(check), ptr(scratch), ptr(ticket)};
  int64_t counter = -1;
  k_md_begin(slot.data(), &counter, 17);
  assert(slot[0] == 0 && counter == 17);
  // Use the second slot to catch offsets expressed in atoms or bytes.
  slot[0] = 1;
  if (split && langevin) {
    launch(chunks, [&] { k_md_noise(a); });
    launch(chunks, [&] { k_md_drift(a); });
  } else if (split) {
    launch(chunks, [&] { k_md_pre<true>(a); });
  } else {
    launch(1, [&] { k_md_pre(a); });
  }
  assert(slot[0] == 2 && ticket[0] == 0);
  assert(equal(before.begin(), before.end(), ring.begin() + size));
  assert(ring[size - 1] == -1 && check[0] == -1 && check[1] == -1);
  assert(invalid ? isnan(check[3]) : check[3] == 0);
  vector<double> expected(n3), moved(n3);
  double momentum[3]{};
  for (int j = 0; j < n3; ++j) {
    const double kick = before[n3 + j] + f[j] * inv[j / 3] * half;
    moved[j] = anchor[j] + kick * (langevin ? half : dt);
    expected[j] = langevin ? c1 * kick + noise[j] * sigma[j / 3] : kick;
    momentum[j % 3] += mass[j / 3] * expected[j];
  }
  double bound = 0.;
  for (int i = 0; i < n; ++i) {
    double d2 = 0.;
    for (int k = 0; k < 3; ++k) {
      const int j = 3 * i + k;
      if (fix_com) expected[j] -= momentum[k] / total[0];
      if (langevin) moved[j] += half * expected[j];
      assert(abs(v[j] - expected[j]) < 2e-15 && abs(x[j] - moved[j]) < 2e-15);
      const double d = moved[j] - anchor[j];
      d2 += d * d;
    }
    bound = max(bound, sqrt(d2));
  }
  assert(abs(check[2] - (2 * bound + extra[0])) < 2e-15);
  launch((n3 + kBlock - 1) / kBlock, [&] { k_md_post(n3, half, v, f, inv.data(), &counter); });
  assert(counter == 18);
  for (int j = 0; j < n3; ++j)
    assert(abs(v[j] - (expected[j] + half * f[j] * inv[j / 3])) < 2e-15);
  bool flags[2]{};
  double status[2]{};
  launch(1, [&] {
    k_md_flags(n, energy, f, v, dt, 0., flags);
    k_md_status(n, v, 1, &check[2], status);
  });
  double vmax = 0.;
  for (int i = 0; i < n; ++i) vmax = max(vmax, hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]));
  assert(flags[0] == invalid && flags[1]);
  assert(status[0] == check[2] && abs(status[1] - vmax) < 2e-15);
  return state;
}
}  // namespace turbomace

int main() {
  using turbomace::step;
  assert(step(false, true, true, false) == step(true, true, true, false));
  assert(step(false, true, false, true) == step(true, true, false, true));
  assert(step(false, false, false, false) == step(true, false, false, false));
}
