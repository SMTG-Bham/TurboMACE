#pragma once

#include "hip_linear.hpp"
#include <cmath>

namespace turbomace::hip_detail::linear {

// Each lane computes two rows of a single output column. The shape uses
// complete physical waves on both targets without any subgroup operations.
static_assert(rows * cols == 2 * threads && rows * depth == threads && cols * depth == 4 * threads);

template <class Real>
struct Tile {
  Real x[rows][depth];
  Real w[depth][cols + 1];  // pad the transposed store
};

template <bool Backward, class Real>
__device__ inline void stage(const Term<Real>& term, const Group<Real>& group, Tile<Real>& tile,
                             int tid, int row, int col, int base) {
  const int i = tid / depth, j = tid % depth;
  tile.x[i][j] = row + i < group.m && base + j < term.k
                    ? term.x[(row + i) * term.k + base + j] : Real(0);
  for (int offset = tid; offset < cols * depth; offset += threads) {
    // In both directions adjacent lanes load adjacent weight elements.
    const int k = Backward ? offset % depth : offset / cols;
    const int c = Backward ? offset / depth : offset % cols;
    const int index = Backward ? (col + c) * term.k + base + k : (base + k) * group.n + col + c;
    tile.w[k][c] = base + k < term.k && col + c < group.n ? term.w[index] : Real(0);
  }
}

template <class Real>
__device__ inline void multiply(const Tile<Real>& tile, int tid, Real& a, Real& b) {
  const int i = tid / cols, j = tid % cols;
  for (int k = 0; k < depth; ++k) {
    const Real w = tile.w[k][j];
    if constexpr (sizeof(Real) == 4) {
      a = ::fmaf(tile.x[i][k], w, a);
      b = ::fmaf(tile.x[i + rows / 2][k], w, b);
    } else {
      a = ::fma(tile.x[i][k], w, a);
      b = ::fma(tile.x[i + rows / 2][k], w, b);
    }
  }
}

template <bool Backward, class Real>
__global__ void grouped(const Batch<Real> batch) {
  __shared__ Tile<Real> tile;
  const int tid = int(threadIdx.x), block = int(blockIdx.x);
  int g = 0;
  while (block >= batch.groups[g].block_end) ++g;
  const auto& group = batch.groups[g];
  const int local = block - (g ? batch.groups[g - 1].block_end : 0);
  const int tiles = (group.n + cols - 1) / cols;
  const int row = (local / tiles) * rows, col = (local % tiles) * cols;
  const int i = row + tid / cols, j = col + tid % cols;
  const bool first = i < group.m && j < group.n;
  const bool second = i + rows / 2 < group.m && j < group.n;
  // Match the GEMM beta policy. Never read uninitialised overwrite destinations.
  Real a = batch.accumulate && first ? group.y[i * group.n + j] : Real(0);
  Real b = batch.accumulate && second ? group.y[(i + rows / 2) * group.n + j] : Real(0);
  for (int p = group.first; p < group.end; ++p) {
    const auto& term = batch.terms[p];
    Real u = 0, v = 0;
    for (int base = 0; base < term.k; base += depth) {
      stage<Backward>(term, group, tile, tid, row, col, base);
      __syncthreads();
      multiply(tile, tid, u, v);
      __syncthreads();
    }
    a += u;
    b += v;
  }
  if (first) group.y[i * group.n + j] = a;
  if (second) group.y[(i + rows / 2) * group.n + j] = b;
}

}  // namespace turbomace::hip_detail::linear
