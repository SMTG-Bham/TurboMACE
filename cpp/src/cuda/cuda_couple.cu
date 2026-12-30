// Thermostats and barostats of whole systems as one kernel, and the skin bound's reference in a moving cell
// (turbomace/md_couple.hpp).
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "turbomace/md_couple.hpp"
#include "cuda_buffer.hpp"

namespace turbomace::md_couple {
namespace {

constexpr int kBlock = 256, kWarps = kBlock / 32;

// A block per system. The thread that owns a row depends on the row's place in its system, so the order of the sum does
// not depend on the batch.
template <int64_t K, int D>
__global__ void __launch_bounds__(kBlock) k_couple(Args a) {
  using T = Traits<K, D>;
  __shared__ double part[T::kSums + 1][kWarps];
  __shared__ Move move;
  const int tid = threadIdx.x;
  const int64_t s = blockIdx.x, r0 = ptr<const int64_t>(a.offsets)[s], r1 = ptr<const int64_t>(a.offsets)[s + 1];
  const double dof = K == kBussi ? ptr<const double>(a.dof)[s] : 0.0;
  if constexpr (T::kFirst || K == kPistonKick) {
    if (tid == 0) before<K, D>(a, s, move);
    __syncthreads();
  }
  double sum[T::kSums + 1] = {};
  if constexpr (T::kFirst || T::kSums > 0)
    for (int64_t i = r0 + tid; i < r1; i += kBlock) {
      if constexpr (T::kFirst) move_atom<K, D>(a, i, move);
      if constexpr (T::kSums > 0) add_atom<K, D>(a, i, r0, r1, dof, sum);
    }
  if constexpr (T::kSums > 0) {
    for (int e = 0; e < T::kSums; ++e) {
      for (int o = 16; o > 0; o >>= 1) sum[e] += __shfl_xor_sync(0xffffffffu, sum[e], o);
      if ((tid & 31) == 0) part[e][tid >> 5] = sum[e];
    }
    __syncthreads();
    if (tid == 0) {
      for (int e = 0; e < T::kSums; ++e) {
        sum[e] = part[e][0];
        for (int w = 1; w < kWarps; ++w) sum[e] += part[e][w];
      }
      after<K, D>(a, s, sum, move);
    }
    __syncthreads();
  }
  if constexpr (T::kLast)
    for (int64_t i = r0 + tid; i < r1; i += kBlock) move_atom<K, D>(a, i, move);
}

__device__ __forceinline__ double max_nan(double a, double b) { return a != a || !(b != b || b > a) ? a : b; }

// Every thread takes one atom, and those of the first block take the systems too.
__global__ void __launch_bounds__(kBlock) k_reference(int64_t n, int64_t systems, double radius, const double* frac,
                                                      const int64_t* system, const double* inverse,
                                                      const double* cell0, const double* cell, double* anchor,
                                                      double* strain) {
  __shared__ double part[kWarps];
  const int tid = threadIdx.x;
  const int64_t i = int64_t(blockIdx.x) * kBlock + tid;
  if (i < n) {
    const double* c = cell + 9 * system[i];
    double x[3] = {frac[3 * i], frac[3 * i + 1], frac[3 * i + 2]};
    turn_row(c, x);
    for (int k = 0; k < 3; ++k) anchor[3 * i + k] = x[k];
  }
  if (blockIdx.x) return;
  double m = 0.0;
  for (int64_t s = tid; s < systems; s += kBlock) {
    double d[9], g[9], sum = 0.0;
    for (int e = 0; e < 9; ++e) d[e] = cell[9 * s + e] - cell0[9 * s + e];
    md_cell::mul(inverse + 9 * s, d, g);
    for (int e = 0; e < 9; ++e) sum += g[e] * g[e];
    m = max_nan(m, sqrt(sum));
  }
  for (int o = 16; o > 0; o >>= 1) m = max_nan(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((tid & 31) == 0) part[tid >> 5] = m;
  __syncthreads();
  if (tid) return;
  for (int w = 1; w < kWarps; ++w) m = max_nan(m, part[w]);
  *strain = m * radius;
}

void check_launch(const char* what) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    cuda_detail::throw_cuda_error(e, std::string("MD bath kernel (") + what + "): " + cudaGetErrorString(e));
}

struct Launch {
  const Args& a;
  cudaStream_t stream;
  template <int64_t K, int D>
  void go() const {
    k_couple<K, D><<<unsigned(a.n_systems), kBlock, 0, stream>>>(a);
  }
};

}  // namespace

void cuda_apply(const Args& a, uintptr_t stream) {
  check(a);
  if (a.n_systems <= 0) return;
  dispatch(a, Launch{a, reinterpret_cast<cudaStream_t>(stream)});
  check_launch("couple");
}

void cuda_reference(int64_t n_atoms, int64_t n_systems, double radius, uintptr_t frac, uintptr_t system,
                    uintptr_t inverse, uintptr_t cell0, uintptr_t cell, uintptr_t anchor, uintptr_t strain,
                    uintptr_t stream) {
  const unsigned grid = unsigned(std::max<int64_t>((n_atoms + kBlock - 1) / kBlock, 1));
  k_reference<<<grid, kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      n_atoms, n_systems, radius, ptr<const double>(frac), ptr<const int64_t>(system), ptr<const double>(inverse),
      ptr<const double>(cell0), ptr<const double>(cell), ptr<double>(anchor), ptr<double>(strain));
  check_launch("reference");
}

}  // namespace turbomace::md_couple
