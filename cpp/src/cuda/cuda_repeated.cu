// CUDA exact environment refinement (#788). One warp owns a complete receiver row.
#include "turbomace/cuda_repeated.hpp"
#include "cuda_buffer.hpp"

#include <stdexcept>

namespace turbomace {
namespace {

constexpr unsigned kMask = 0xffffffffu;
constexpr int kSmall = 128;

__device__ int encode(int i, int j, int e, const double* pos, const double* shift, int* status) {
  int code = 0;
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const double v = (pos[3LL*i + d] - pos[3LL*j + d] + shift[3LL*e + d]) * 64.;
    // Check range before conversion. Equality is exact, including at the two endpoints.
    if (!(v >= -511. && v <= 511.) || double(int(v)) != v) {
      atomicOr(status, 2);
      return 0;
    }
    code = (code << 10) | (int(v) + 512);
  }
  return code;
}

// Sort long rows in place in the output buffers. Merge two ascending runs by
// comparing mirrored pairs first, then halve the stride as in bitonic merge.
// Every comparison puts the smaller key first. Missing lanes in the trailing
// run behave as +infinity, so there is no padding or extra per-edge scratch.
__device__ void sort_long(int* codes, int* nbr, unsigned degree, int* status) {
  for (unsigned width = 1; width < degree; width <<= 1) {
    for (unsigned d = width; d; d >>= 1) {
      const unsigned flip = d == width ? 2*d - 1 : d;
      for (unsigned a = threadIdx.x; a < degree; a += 32) {
        if (a & d) continue;
        const unsigned b = a ^ flip;
        if (b < degree && codes[a] > codes[b]) {
          const int key = codes[a], node = nbr[a];
          codes[a] = codes[b];
          nbr[a] = nbr[b];
          codes[b] = key;
          nbr[b] = node;
        }
      }
      __syncwarp();
    }
  }
  for (unsigned k = threadIdx.x + 1; k < degree; k += 32)
    if (codes[k] == codes[k - 1]) atomicOr(status, 4);
}

__global__ void order_rows(const int* off, const int* sender, const double* pos, const double* shift,
                           int* direction, int* nbr, int* status) {
  const int i = blockIdx.x, lane = threadIdx.x;
  const int lo = off[i], hi = off[i + 1];
  if (lo < 0 || hi < lo || (!i && lo)) {
    if (!lane) atomicOr(status, 1);
    return;
  }
  const int degree = hi - lo;
  if (degree > kSmall) {
    for (unsigned k = lane; k < unsigned(degree); k += 32) {
      const int e = lo + k;
      direction[e] = encode(i, sender[e], e, pos, shift, status);
      nbr[e] = sender[e];
    }
    __syncwarp();
    sort_long(direction + lo, nbr + lo, degree, status);
    return;
  }

  // Short rows rank directly in shared memory. The original index breaks
  // ties so even a rejected row never writes the same output slot twice.
  __shared__ int codes[kSmall];
  for (int k = lane; k < degree; k += 32)
    codes[k] = encode(i, sender[lo+k], lo+k, pos, shift, status);
  __syncwarp();
  for (int k = lane; k < degree; k += 32) {
    const int code = codes[k];
    int rank = 0;
    for (int t = 0; t < degree; ++t) {
      const int a = codes[t];
      rank += a < code || (a == code && t < k);
      if (a == code && t != k) atomicOr(status, 4);
    }
    direction[lo+rank] = code;
    nbr[lo+rank] = sender[lo+k];
  }
}

__device__ unsigned mix(unsigned v) {
  v ^= v >> 16;
  v *= 0x7feb352du;
  v ^= v >> 15;
  v *= 0x846ca68bu;
  return v ^ (v >> 16);
}

__global__ void refine(const int* off, const int* dir, const int* nbr, const int* prev,
                       int* slots, unsigned mask, int* next, int* status, int round) {
  if (status[0] || (round > 1 && 10LL * status[1] >= 9LL * gridDim.x)) return;
  const int i = blockIdx.x, lane = threadIdx.x, a = off[i];
  const unsigned degree = off[i+1] - a;
  unsigned h = lane ? 0 : mix(prev[i]);
  for (unsigned k = lane; k < degree; k += 32)
    h += mix(dir[a+k] ^ mix(prev[nbr[a+k]]));
  for (int step = 16; step; step >>= 1) h += __shfl_down_sync(kMask, h, step);
  unsigned slot = __shfl_sync(kMask, h, 0) & mask;
  // Every representative points into immutable previous-round data. Resolve
  // collisions by comparing the complete signature, including multiplicities.
  for (;;) {
    int j = 0;
    if (!lane) j = atomicCAS(&slots[slot], -1, i);
    j = __shfl_sync(kMask, j, 0);
    if (j < 0) {
      if (!lane) {
        next[i] = i;
        atomicAdd(status + round, 1);
      }
      return;
    }
    const int b = off[j];
    if (prev[i] == prev[j] && degree == unsigned(off[j+1] - b)) {
      bool ok = true;
      for (unsigned k = lane; k < degree; k += 32)
        ok &= dir[a+k] == dir[b+k] && prev[nbr[a+k]] == prev[nbr[b+k]];
      if (__all_sync(kMask, ok)) {
        if (!lane) next[i] = j;
        return;
      }
    }
    slot = (slot + 1) & mask;
  }
}

}  // namespace

void cuda_repeated_classes(int n, int cap, uintptr_t off, uintptr_t sender, uintptr_t pos, uintptr_t shift,
                           uintptr_t species, uintptr_t direction, uintptr_t nbr, uintptr_t slots, uintptr_t temp,
                           uintptr_t label, uintptr_t fourth, uintptr_t status, uintptr_t stream) {
  using cuda_detail::check_buffer_cuda;
  if (n <= 0 || cap <= n || (cap & (cap - 1)))
    throw std::invalid_argument("repeated classes: require positive n and power-of-two capacity greater than n");
  if (!off || !sender || !pos || !shift || !species || !direction || !nbr || !slots || !temp ||
      !label || !fourth || !status)
    throw std::invalid_argument("repeated classes: null device array");
  auto s = reinterpret_cast<cudaStream_t>(stream);
  auto offsets = reinterpret_cast<const int*>(off);
  auto codes = reinterpret_cast<int*>(direction);
  auto nodes = reinterpret_cast<int*>(nbr);
  auto flags = reinterpret_cast<int*>(status);
  auto table = reinterpret_cast<int*>(slots);
  auto result = reinterpret_cast<int*>(label);
  auto scratch = reinterpret_cast<int*>(temp);
  check_buffer_cuda(cudaMemsetAsync(flags, 0, 7*sizeof(int), s), "repeated classes status");
  order_rows<<<n, 32, 0, s>>>(offsets, reinterpret_cast<const int*>(sender), reinterpret_cast<const double*>(pos),
                               reinterpret_cast<const double*>(shift), codes, nodes, flags);
  check_buffer_cuda(cudaGetLastError(), "repeated classes order rows");
  const int* prev = reinterpret_cast<const int*>(species);
  for (int round = 1; round <= 6; ++round) {
    int* next = (round & 1) ? scratch : result;
    check_buffer_cuda(cudaMemsetAsync(table, 255, size_t(cap)*sizeof(int), s), "repeated classes slots");
    refine<<<n, 32, 0, s>>>(offsets, codes, nodes, prev, table, unsigned(cap-1), next, flags, round);
    check_buffer_cuda(cudaGetLastError(), "repeated classes refine");
    if (round == 4)
      check_buffer_cuda(cudaMemcpyAsync(reinterpret_cast<int*>(fourth), result, size_t(n)*sizeof(int),
                                       cudaMemcpyDeviceToDevice, s), "repeated classes fourth");
    prev = next;
  }
}

}  // namespace turbomace
