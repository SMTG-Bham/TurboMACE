// The counter-based normals of python/turbomace/_hashrng.py as one kernel.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "turbomace/cuda_md.hpp"
#include "turbomace/hash_noise.hpp"
#include "cuda_buffer.hpp"

namespace turbomace {
using namespace hash_noise;
namespace {

constexpr int kBlock = 256;

__global__ void k_normals(int64_t n, const int64_t* keys, uint64_t mul, uint64_t add, const int64_t* step,
                          uint64_t offset, double* out) {
  if (step) add = fold_step(*step);
  for (int64_t i = int64_t(blockIdx.x) * kBlock + threadIdx.x; i < n; i += int64_t(gridDim.x) * kBlock) {
    const uint64_t c = counter(keys[i], mul, add, offset);
    for (int k = 0; k < 3; ++k)
      out[3 * i + k] = sqrt(-2.0 * log(uniform(c + k * kStreamMul))) * cos(2.0 * M_PI * uniform(c + (k + 3) * kStreamMul));
  }
}

}  // namespace

void cuda_hash_normals(int64_t n, uintptr_t keys, bool steps, int64_t add, uintptr_t step, int64_t offset, uintptr_t out,
                       uintptr_t stream) {
  if (n <= 0) return;
  const unsigned blocks = unsigned(std::min<int64_t>((n + kBlock - 1) / kBlock, 65535));
  k_normals<<<blocks, kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n, reinterpret_cast<const int64_t*>(keys), steps ? kStepMul : 1, uint64_t(add),
      reinterpret_cast<const int64_t*>(step), uint64_t(offset), reinterpret_cast<double*>(out));
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) cuda_detail::throw_cuda_error(e, std::string("noise kernel: ") + cudaGetErrorString(e));
}

}  // namespace turbomace
