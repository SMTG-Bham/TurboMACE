// Averages over symmetry operations on CUDA, one thread per atom or cell (turbomace/symmetry_average.hpp).
#include <cuda_runtime.h>

#include <string>

#include "turbomace/symmetry_average.hpp"
#include "cuda_buffer.hpp"

namespace turbomace {
namespace {

constexpr int kBlock = 64;

__global__ void k_mean(SymmetryArgs a, SymmetryField field, const double* x, const double* u, double* mean) {
  const int64_t k = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  if (k < a.n_atoms) symmetry::mean_of_atom(a, field, k, x, u, mean);
}

__global__ void k_store(SymmetryArgs a, SymmetryField field, const double* x, double* u, const double* mean) {
  const int64_t k = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  if (k < a.n_atoms) symmetry::store_atom(a, field, k, x, u, mean);
}

__global__ void k_cells(SymmetryArgs a, double* g) {
  const int64_t k = int64_t(blockIdx.x) * kBlock + threadIdx.x;
  if (k < a.n_systems) symmetry::mean_of_cell(a, k, g);
}

unsigned blocks(int64_t n) { return unsigned((n + kBlock - 1) / kBlock); }

void check_launch() {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) cuda_detail::throw_cuda_error(e, std::string("symmetry kernel: ") + cudaGetErrorString(e));
}

}  // namespace

void symmetry_mean_cuda(const SymmetryArgs& a, SymmetryField field, uintptr_t x, uintptr_t u, uintptr_t mean,
                        uintptr_t stream) {
  if (a.n_atoms <= 0) return;
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  const auto* from = reinterpret_cast<const double*>(x);
  auto *out = reinterpret_cast<double*>(u), *m = reinterpret_cast<double*>(mean);
  k_mean<<<blocks(a.n_atoms), kBlock, 0, s>>>(a, field, from, out, m);
  k_store<<<blocks(a.n_atoms), kBlock, 0, s>>>(a, field, from, out, m);
  check_launch();
}

void symmetry_cells_cuda(const SymmetryArgs& a, uintptr_t g, uintptr_t stream) {
  if (a.n_systems <= 0) return;
  k_cells<<<blocks(a.n_systems), kBlock, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a, reinterpret_cast<double*>(g));
  check_launch();
}

}  // namespace turbomace
