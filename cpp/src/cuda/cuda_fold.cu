// Ghosts folded onto their owners on the device (see turbomace/cuda_fold.hpp).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "turbomace/cuda_fold.hpp"
#include "cuda_buffer.hpp"

namespace turbomace {
namespace {

constexpr int kBlock = 256;
enum : int { kRange = 1, kNoOwner = 2, kNotImage = 4 };

struct Lattice {
  double inv[9];  // C^-1, the rows of C being a, b, c: shift = n C, so n = shift C^-1
};

__global__ void k_fold_init(int64_t n, int64_t n_local, int32_t* __restrict__ owner, int32_t* __restrict__ img) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  owner[i] = i < n_local ? int32_t(i) : -1;
  img[3 * i] = img[3 * i + 1] = img[3 * i + 2] = 0;
}

__global__ void k_fold_ghosts(int64_t m, int64_t n, int64_t n_local, Lattice L, const double* __restrict__ x,
                              const int32_t* __restrict__ send_rows, const int32_t* __restrict__ recv_rows,
                              int32_t* __restrict__ owner, int32_t* __restrict__ img, int* flag) {
  const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= m) return;
  const int64_t own = send_rows[k], g = recv_rows[k];
  if (own < 0 || own >= n_local || g < n_local || g >= n) {
    atomicOr(flag, kRange);
    return;
  }
  owner[g] = int32_t(own);
  double d[3];
  for (int a = 0; a < 3; ++a) d[a] = x[3 * own + a] - x[3 * g + a];
  bool ok = true;
  for (int j = 0; j < 3; ++j) {
    const double q = d[0] * L.inv[j] + d[1] * L.inv[3 + j] + d[2] * L.inv[6 + j], r = rint(q);
    ok = ok && fabs(q - r) <= 1e-3 && fabs(r) <= 1e6;  // (false for NaN)
    img[3 * g + j] = ok ? int32_t(r) : 0;
  }
  if (!ok) atomicOr(flag, kNotImage);
}

__global__ void k_fold_edges(int64_t E, int64_t n, int64_t n_local, const int32_t* sender,
                             const int32_t* __restrict__ receiver, const int32_t* __restrict__ owner,
                             const int32_t* __restrict__ img, int32_t* out, int32_t* __restrict__ shifts, int* flag) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= E) return;
  const int64_t s = sender[e], r = receiver[e];
  int64_t own = 0;
  int bad = 0;
  if (s < 0 || s >= n || r < 0 || r >= n_local) {
    bad = kRange;
  } else if ((own = owner[s]) < 0) {
    bad = kNoOwner;
    own = 0;
  }
  out[e] = int32_t(own);
  for (int j = 0; j < 3; ++j) shifts[3 * e + j] = bad ? 0 : img[3 * s + j];
  if (bad) atomicOr(flag, bad);
}

int blocks(int64_t n) { return int(std::max<int64_t>((n + kBlock - 1) / kBlock, 1)); }

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) cuda_detail::throw_cuda_error(e, std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

int cuda_fold_images(int64_t n_rows, int64_t n_local, int64_t n_ghost_rows, int64_t n_edges, const double cell[9],
                     uintptr_t x, uintptr_t send_rows, uintptr_t recv_rows, uintptr_t sender, uintptr_t receiver,
                     uintptr_t owner, uintptr_t ghost_images, uintptr_t flag, uintptr_t sender_out, uintptr_t images,
                     uintptr_t stream) {
  const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  auto i32 = [](uintptr_t p) { return reinterpret_cast<int32_t*>(p); };
  Lattice L;
  const double* c = cell;
  const double det = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                     c[2] * (c[3] * c[7] - c[4] * c[6]);
  if (!(std::fabs(det) > 0.0)) return kNotImage;
  const double inv[9] = {(c[4] * c[8] - c[5] * c[7]) / det, (c[2] * c[7] - c[1] * c[8]) / det,
                         (c[1] * c[5] - c[2] * c[4]) / det, (c[5] * c[6] - c[3] * c[8]) / det,
                         (c[0] * c[8] - c[2] * c[6]) / det, (c[2] * c[3] - c[0] * c[5]) / det,
                         (c[3] * c[7] - c[4] * c[6]) / det, (c[1] * c[6] - c[0] * c[7]) / det,
                         (c[0] * c[4] - c[1] * c[3]) / det};
  std::copy(inv, inv + 9, L.inv);
  int* f = reinterpret_cast<int*>(flag);
  check(cudaMemsetAsync(f, 0, sizeof(int), st), "fold flag");
  k_fold_init<<<blocks(n_rows), kBlock, 0, st>>>(n_rows, n_local, i32(owner), i32(ghost_images));
  if (n_ghost_rows)
    k_fold_ghosts<<<blocks(n_ghost_rows), kBlock, 0, st>>>(n_ghost_rows, n_rows, n_local, L,
                                                           reinterpret_cast<const double*>(x), i32(send_rows),
                                                           i32(recv_rows), i32(owner), i32(ghost_images), f);
  if (n_edges)
    k_fold_edges<<<blocks(n_edges), kBlock, 0, st>>>(n_edges, n_rows, n_local, i32(sender), i32(receiver), i32(owner),
                                                     i32(ghost_images), i32(sender_out), i32(images), f);
  check(cudaGetLastError(), "fold kernels");
  int h = 0;
  check(cudaMemcpyAsync(&h, f, sizeof(int), cudaMemcpyDeviceToHost, st), "fold flag");
  check(cudaStreamSynchronize(st), "fold");
  return h;
}

}  // namespace turbomace
