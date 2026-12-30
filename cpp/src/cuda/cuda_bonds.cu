// Fixed bond lengths on CUDA, one thread per group of connected bonds (turbomace/bonds.hpp).
#include <cuda_runtime.h>

#include <string>

#include "turbomace/math/bond_group.hpp"
#include "cuda_buffer.hpp"

namespace turbomace {
namespace {

constexpr int kBlock = 16;

__global__ void k_bonds(BondArgs a, BondField field, const double* x, double* u, double h) {
  const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= a.n_groups) return;
  // In shared memory: as a local variable it would make CUDA reserve a stack for every thread of the device.
  __shared__ bonds::Group group[kBlock];
  const double e = bonds::correct_group(a, field, g, x, u, h, group[threadIdx.x]);
  if (e != 0.0) *reinterpret_cast<double*>(a.missed) = e;  // any group's
}

}  // namespace

void bonds_cuda(const BondArgs& a, BondField field, uintptr_t x, uintptr_t u, double h, uintptr_t stream) {
  if (a.n_groups <= 0) return;
  const int blocks = int((a.n_groups + kBlock - 1) / kBlock);
  k_bonds<<<blocks, kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      a, field, reinterpret_cast<const double*>(x), reinterpret_cast<double*>(u), h);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) cuda_detail::throw_cuda_error(e, std::string("bond constraint kernel: ") + cudaGetErrorString(e));
}

}  // namespace turbomace
