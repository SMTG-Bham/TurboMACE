// The counter-based normals of python/turbomace/_hashrng.py as one kernel. The counters, the mixing rounds and the
// constants are that module's and must stay equal to them: checkpoints and restarts replay the numbers.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "turbomace/cuda_md.hpp"
#include "cuda_buffer.hpp"

namespace turbomace {
namespace {

constexpr int kBlock = 256;
constexpr uint64_t kMask = 0x7FFFFFFFFFFFFFFF, kStepMul = 1000003, kKeyMul = 0x2545F491, kStreamMul = 0x632BE5AB;
constexpr uint64_t kRoundMul = 0x5851F42D4C957F2D, kBlockMul = 0x1E3779B97F4A7C15;

__device__ __forceinline__ double uniform(uint64_t counter) {
  int64_t x = int64_t(counter);  // (the first shift keeps the sign)
  for (int r = 0; r < 3; ++r) {
    x ^= x >> 29;
    x = int64_t((uint64_t(x) * kRoundMul) & kMask);
    x ^= x >> 31;
  }
  return (double(x >> 11) + 0.5) / 4503599627370496.0;
}

__device__ __forceinline__ uint64_t fold_step(int64_t step) {
  const uint64_t block = step >= 0 ? uint64_t(step) / kStepMul : 0;
  return uint64_t(step) + ((block * kBlockMul) & (kMask >> 1));
}

__global__ void k_normals(int64_t n, const int64_t* keys, uint64_t mul, uint64_t add, const int64_t* step,
                          uint64_t offset, double* out) {
  if (step) add = fold_step(*step);
  for (int64_t i = int64_t(blockIdx.x) * kBlock + threadIdx.x; i < n; i += int64_t(gridDim.x) * kBlock) {
    const uint64_t c = (uint64_t(keys[i]) * mul + add) * kKeyMul + offset;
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
