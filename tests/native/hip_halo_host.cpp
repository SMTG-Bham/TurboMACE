// Run the generated packing kernels and the native peer/chunk loop in input
// order on the host. Each peer holds one image of the same owner.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>

using fp = HIP_TEST_FEATURE;
#define __global__
struct { int x = 0; } threadIdx, blockIdx;
struct { int x = 256; } blockDim;
#include "generated-halo-kernels.hpp"

struct Buffer { fp* p; };
struct Value { Buffer data, grad; };
struct Index { int32_t* p; };
struct Halo {
  std::vector<int64_t> send_off, recv_off;
  Index send_idx, recv_idx;
  fp *sendbuf, *recvbuf;
  int64_t cap;
};

int main() {
  constexpr int64_t N = 4, width = 5;
  const struct { int64_t N; } g{N};
  // Two irreps blocks, with internal padding before the second block.
  HaloBlocks B{2, {0, 4}, {2, 3}, {0, 2}};
  auto at = [](int i, int col) { return col < 2 ? 2 * i + col : 4 * N + 3 * i + col - 2; };
  for (int64_t cap : {3, 7, 15}) {
    std::vector<fp> data(7 * N, -11), grad(7 * N, -12), send(cap + 1, -13), recv(cap + 1, -14);
    Value d{{data.data()}, {grad.data()}};
    int32_t own[]{0, 0, 0}, images[]{2, 3, 1};
    Halo halo{{0, 1, 1, 2, 3}, {0, 1, 1, 2, 3}, {own}, {images}, send.data(), recv.data(), cap};
    for (int k = 0; k < width; ++k) {
      data[at(0, k)] = 100 + k;
      // A gradient returned out of peer order can lose the final small term.
      grad[at(0, k)] = 0;
      grad[at(2, k)] = fp(1e24);
      grad[at(3, k)] = -fp(1e24);
      grad[at(1, k)] = 20 + k;
    }
    for (bool reverse : {false, true}) {
      int64_t cols = 0;
      auto exchange_round = [&](int kind, int64_t cw, bool first) {
        assert(kind == int(reverse) && first == (cols == 0));
        assert(cw == std::min(cap / 3, width - cols));
        std::copy_n(send.data(), 3 * cw, recv.data());
        cols += cw;
      };
#include "generated-halo-loop.hpp"
      assert(cols == width && send.back() == -13 && recv.back() == -14);
    }
    for (int col = 0; col < width; ++col) {
      assert(grad[at(0, col)] == 20 + col);
      for (int ghost : images) {
        assert(grad[at(ghost, col)] == 0);
        assert(data[at(ghost, col)] == 100 + col);
      }
    }
    for (int i = 2 * N; i < 4 * N; ++i) assert(data[i] == -11 && grad[i] == -12);
  }
}
