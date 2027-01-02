// Fixed internal coordinates on CUDA, one block per group of connected constraints (turbomace/internals.hpp).
#include <cuda_runtime.h>

#include <string>

#include "turbomace/math/internal_group.hpp"
#include "cuda_buffer.hpp"

namespace turbomace {
namespace {

// The threads of a block, one warp.
struct Warp {
  static constexpr int size = 32;
  int id;
  template <class F>
  __device__ void each(int n, F&& f) const {
    for (int k = id; k < n; k += size) f(k);
    __syncthreads();
  }
  __device__ double worst(double v) const {
    for (int step = size / 2; step > 0; step /= 2) v = bonds::worst(v, __shfl_xor_sync(0xffffffffu, v, step));
    return v;
  }
};

__global__ void k_internals(InternalArgs a, BondField field, const double* x, double* u, double h) {
  // In shared memory: as a local variable it would make CUDA reserve a stack for every thread of the device.
  __shared__ internals::Direct direct;
  const Warp team{int(threadIdx.x)};
  const double e = internals::Group(a, field, blockIdx.x, x, u, h).correct(team, direct);
  if (e != 0.0 && threadIdx.x == 0) *reinterpret_cast<double*>(a.missed) = e;  // any group's
}

}  // namespace

void internals_cuda(const InternalArgs& a, BondField field, uintptr_t x, uintptr_t u, double h, uintptr_t stream) {
  if (a.n_groups <= 0) return;
  k_internals<<<int(a.n_groups), Warp::size, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      a, field, reinterpret_cast<const double*>(x), reinterpret_cast<double*>(u), h);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    cuda_detail::throw_cuda_error(e, std::string("internal coordinate kernel: ") + cudaGetErrorString(e));
}

}  // namespace turbomace
