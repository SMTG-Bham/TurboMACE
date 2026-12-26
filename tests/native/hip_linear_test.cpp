// Run all lanes of a workgroup with real synchronisation and a serial
// matrix oracle. Exercise off-grid rows and columns in both directions.
#include "hip_linear.hpp"
#include "hip_block_barrier.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

namespace lin = turbomace::hip_detail::linear;
struct Index { int x; };
thread_local Index threadIdx, blockIdx;
HipHostBarrier barrier(lin::threads);
void __syncthreads() { barrier.arrive_and_wait(); }
#define __device__
#define __global__
#define __shared__ static
#include "hip_linear.cuh"

struct Graph {
  int64_t N;
  std::vector<int64_t> elem_ptr_h;
};

struct Block { int mul, l; int64_t off; };
struct Irreps { std::vector<Block> b; };

template <class T>
struct Linear {
  bool per_elem;
  Irreps ir_in, ir_out;
  std::vector<std::pair<int, int>> paths;
  struct Weight { const T* p; size_t n; };
  std::vector<Weight> W;
};

template <bool Back, class T>
void launch(lin::Batch<T> plan) {
  std::vector<std::thread> lanes;
  for (int t = 0; t < lin::threads; ++t)
    lanes.emplace_back([&, t] {
      threadIdx.x = t;
      for (int b = 0; b < plan.blocks; ++b) {
        blockIdx.x = b;
        lin::grouped<Back, T>(plan);
        __syncthreads();
      }
    });
  for (auto& lane : lanes) lane.join();
}

template <class T>
void fill(std::vector<T>& x) {
  for (size_t i = 0; i < x.size(); ++i) x[i] = T(std::sin(i * 1.25) * .2);
}

template <class T, bool Back>
void compare(bool element, bool accumulate) {
  // Two l=1 inputs to one output. Empty middle species and an extra
  // ghost range for species zero. Forward sums terms, backward splits.
  constexpr int nodes = 6, elements = 3, d = 3, a = 17, b = 5, c = 35;
  Graph graph{nodes, {0, 3, 3, 5, 6}};
  std::vector<T> w0(elements * a * c), w1(elements * b * c);
  fill(w0);
  fill(w1);
  Linear<T> op{element, {{{a, 1, 0}, {b, 1, a * d}}}, {{{c, 1, 0}}},
               {{0, 0}, {1, 0}}, {{w0.data(), w0.size()}, {w1.data(), w1.size()}}};
  std::vector<T> x(nodes * d * (Back ? c : a + b));
  std::vector<T> y(nodes * d * (Back ? a + b : c), std::numeric_limits<T>::quiet_NaN());
  fill(x);
  if (accumulate) fill(y);
  std::vector<double> ref(y.size());
  if (accumulate) std::copy(y.begin(), y.end(), ref.begin());
  for (int i = 0; i < nodes * d; ++i) {
    const int z = element && i / d >= 3 && i / d < 5 ? 2 : 0;
    for (int k = 0; k < a + b; ++k) {
      const int src = k < a ? i * a + k : nodes * d * a + i * b + k - a;
      for (int j = 0; j < c; ++j) {
        const double w = k < a ? w0[(z * a + k) * c + j] : w1[(z * b + k - a) * c + j];
        if constexpr (Back) ref[src] += w * x[i * c + j];
        else ref[i * c + j] += w * x[src];
      }
    }
  }
  lin::Batch<T> plan{};
  auto make = [&](int max_rows) {
    return lin::plan<Back>(plan, op, graph, elements, max_rows, x.data(), y.data(), accumulate);
  };
  const int limit = element ? 9 : 18;
  assert(!make(limit - 1));
  assert(make(limit));
  assert(plan.group_count == (Back ? 2 : 1) * (element ? 3 : 1));
  assert(plan.term_count == (element ? 6 : 2));
  launch<Back>(plan);
  for (size_t i = 0; i < ref.size(); ++i)
    assert(std::abs(ref[i] - y[i]) < (sizeof(T) == 8 ? 1e-14 : 1e-6));
}

void limits() {
  assert(lin::row_limit(nullptr) == 0 && lin::row_limit("") == 0);
  assert(lin::row_limit("0") == 0 && lin::row_limit("256") == 256);
  for (const char* bad : {"-1", "257", "9x", " 3", "99999999999999999"}) {
    try {
      (void)lin::row_limit(bad);
      assert(false);
    } catch (const std::invalid_argument&) {}
  }
  assert(lin::supported("gfx90a:sramecc+:xnack-", 64, "gfx1100,gfx90a"));
  assert(lin::supported("gfx1100", 32, "gfx90a,gfx1100"));
  assert(lin::supported("gfx90a:xnack-", 64, "gfx90a:xnack-"));
  assert(!lin::supported("gfx90a:xnack+", 64, "gfx90a:xnack-"));
  assert(!lin::supported("gfx90a", 32, "gfx90a"));
  assert(!lin::supported("gfx1100", 32, "gfx11001"));
  assert(!lin::supported("gfx942", 64, "gfx942"));
  assert(!lin::supported("gfx1100", 32, ""));
  Graph graph{2, {0, 1, 2}};
  double x[1024]{}, y[1024]{}, w[2]{};
  Linear<double> op{true, {{{1, 0, 0}}}, {{{1, 0, 0}}}, {{0, 0}}, {{w, 2}}};
  lin::Batch<double> batch{};
  auto make = [&]() { return lin::plan<false>(batch, op, graph, 2, 256, x, y, false); };
  assert(make());
  graph.elem_ptr_h[1] = 3;
  assert(!make());
  graph.elem_ptr_h.clear();
  assert(!make());
  op.per_elem = false;
  op.ir_out.b.push_back({1, 0, 1});
  assert(!make());  // uncovered block
  op.ir_out.b.pop_back();
  op.ir_out.b[0].mul = 513;
  assert(!make());
  op.ir_out.b[0].mul = 1;
  op.W[0].n = 0;
  assert(!make());
  op.W[0].n = 2;
  graph.N = 0;
  assert(!make());
  graph.N = 1;
  op.paths.resize(lin::max_terms + 1, {0, 0});
  op.W.resize(op.paths.size(), {w, 2});
  assert(!make());
  op.per_elem = true;
  op.W.resize(lin::max_terms);
  op.paths.resize(lin::max_terms);
  graph = {2, {0, 1, 2}};
  assert(!make());  // too many terms after expansion by species
  op.paths.resize(1);
  op.W.resize(1);
  graph.N = lin::max_groups + 1;
  graph.elem_ptr_h.clear();
  for (int i = 0; i <= graph.N; ++i) graph.elem_ptr_h.push_back(i);
  assert(!make());
}

int main() {
  limits();
  compare<double, false>(false, false);
  compare<double, true>(true, true);
  compare<float, false>(true, false);
  compare<float, true>(false, false);
}
