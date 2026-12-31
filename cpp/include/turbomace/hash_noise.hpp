#pragma once

#include <cstdint>

// The integer part of the counter-based noise in python/turbomace/_hashrng.py, whose equations and constants these must
// stay equal to: checkpoints and restarts replay the numbers. Shared by the CPU loop and the CUDA kernel.
namespace turbomace::hash_noise {
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
#define TM_NOISE_INLINE __host__ __device__ inline
#else
#define TM_NOISE_INLINE inline
#endif

constexpr uint64_t kMask = 0x7FFFFFFFFFFFFFFF, kStepMul = 1000003, kKeyMul = 0x2545F491, kStreamMul = 0x632BE5AB;
constexpr uint64_t kRoundMul = 0x5851F42D4C957F2D, kBlockMul = 0x1E3779B97F4A7C15;

// The uniform in (0, 1) of a counter
TM_NOISE_INLINE double uniform(uint64_t counter) {
  int64_t x = int64_t(counter);  // (the first shift keeps the sign)
  for (int r = 0; r < 3; ++r) {
    x ^= x >> 29;
    x = int64_t((uint64_t(x) * kRoundMul) & kMask);
    x ^= x >> 31;
  }
  return (double(x >> 11) + 0.5) / 4503599627370496.0;
}

TM_NOISE_INLINE uint64_t fold_step(int64_t step) {
  const uint64_t block = step >= 0 ? uint64_t(step) / kStepMul : 0;
  return uint64_t(step) + ((block * kBlockMul) & (kMask >> 1));
}

// The counter of a key's first uniform; the next ones follow in steps of kStreamMul. offset: the stream's.
TM_NOISE_INLINE uint64_t counter(int64_t key, uint64_t mul, uint64_t add, uint64_t offset) {
  return (uint64_t(key) * mul + add) * kKeyMul + offset;
}

}  // namespace turbomace::hash_noise
