// The elastic band step of turbomace/band.hpp as two or, for Anderson mixing, three CUDA kernels with a block per image.
// The last block of each does the part for the whole band.
#include <cuda_runtime.h>

#include <string>

#include "turbomace/math/band_step.hpp"
#include "cuda_buffer.hpp"

namespace turbomace {
namespace {

// The threads of a block. Their values are added in a fixed order, so the results have the same bits in every run.
struct Block {
  static constexpr int size = 256, warps = size / 32;
  int id;
  double* red;  // shared, 5 * warps

  __device__ void sum(double* v, int n) const {
    for (int k = 0; k < n; ++k) {
      for (int step = 16; step > 0; step /= 2) v[k] += __shfl_xor_sync(0xffffffffu, v[k], step);
      if (id % 32 == 0) red[warps * k + id / 32] = v[k];
    }
    __syncthreads();
    for (int k = 0; k < n; ++k) {
      v[k] = red[warps * k];
      for (int w = 1; w < warps; ++w) v[k] += red[warps * k + w];
    }
    __syncthreads();
  }
  __device__ double worst(double v) const {
    for (int step = 16; step > 0; step /= 2) v = band::worst(v, __shfl_xor_sync(0xffffffffu, v, step));
    if (id % 32 == 0) red[id / 32] = v;
    __syncthreads();
    for (int w = 0; w < warps; ++w) v = band::worst(v, red[w]);
    __syncthreads();
    return v;
  }
};

enum Part { kProject, kCombine, kMove };

template <Part part>
__global__ void __launch_bounds__(Block::size) k_band(BandStepArgs a) {
  __shared__ double red[5 * Block::warps];
  const Block team{int(threadIdx.x), red};
  if constexpr (part == kProject) band::project(a, blockIdx.x, team);
  if constexpr (part == kCombine) band::combine(a, blockIdx.x, team);
  if constexpr (part == kMove) band::move(a, blockIdx.x, team);
  if (team.id != 0) return;
  auto* ticket = reinterpret_cast<unsigned*>(a.ticket);
  __threadfence();  // this image's values are written before it counts as done
  if (atomicAdd(ticket, 1u) != gridDim.x - 1) return;
  __threadfence();
  *ticket = 0;
  if constexpr (part == kProject) {
    __shared__ double system[kBandMaxPairs][kBandMaxPairs + 1];
    band::mix(a, system);
  }
  if constexpr (part == kCombine) band::limit(a);
  if constexpr (part == kMove) band::finish(a);
}

template <Part part>
void launch_band(const BandStepArgs& a, cudaStream_t stream) {
  k_band<part><<<int(a.images), Block::size, 0, stream>>>(a);
}

}  // namespace

void band_step_cuda(const BandStepArgs& a, uintptr_t stream) {
  const auto st = reinterpret_cast<cudaStream_t>(stream);
  launch_band<kProject>(a, st);
  if (a.pairs) launch_band<kCombine>(a, st);
  launch_band<kMove>(a, st);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) cuda_detail::throw_cuda_error(e, std::string("elastic band kernel: ") + cudaGetErrorString(e));
}

}  // namespace turbomace
