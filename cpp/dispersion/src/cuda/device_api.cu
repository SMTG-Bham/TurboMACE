#include "device_api.cuh"

#include "cuda_check.cuh"
#include "device_util.cuh"
#include "vanderfast/error.hpp"

namespace vanderfast::cuda {
namespace {

// The results of atom i.
__device__ void export_atom(const AccumView& accum, const double* charges, unsigned properties,
                            const DeviceResult& output, int i) {
  if (output.gradient != 0 && (properties & kGradient) != 0) {
    double* dst = reinterpret_cast<double*>(output.gradient);
    for (int k = 0; k < 3; ++k) dst[3 * i + k] = accum.grad[3 * i + k];
  }
  if (output.atom_energies != 0 && (properties & kAtomEnergies) != 0) {
    reinterpret_cast<double*>(output.atom_energies)[i] = accum.e_pair[i] + accum.atm_split[i];
  }
  if (output.charges != 0 && charges != nullptr) {
    reinterpret_cast<double*>(output.charges)[i] = charges[i];
  }
}

__global__ void export_result_kernel(AccumView accum, const double* sums, const double* charges,
                                     unsigned properties, DeviceResult output) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i == 0) {
    *reinterpret_cast<double*>(output.energy) = accum.n == 0 ? 0.0 : sums[0] + sums[1];
  }
  if (i < 9 && output.virial != 0 && (properties & kVirial) != 0) {
    constexpr int component[9] = {2, 7, 6, 7, 3, 5, 6, 5, 4};
    reinterpret_cast<double*>(output.virial)[i] = accum.n == 0 ? 0.0 : sums[component[i]];
  }
  if (i < accum.n) export_atom(accum, charges, properties, output, i);
}

__global__ void export_atoms_kernel(AccumView accum, const double* charges, unsigned properties, DeviceResult output) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < accum.n) export_atom(accum, charges, properties, output, i);
}

// A warp adds up the energies and the virials of the atoms of one molecule.
__global__ void molecule_sums_kernel(AccumView accum, const int* __restrict__ first, int count, unsigned properties,
                                     DeviceResult output) {
  const int m = global_warp();
  if (m >= count) return;
  const int lane = lane_id();
  const bool virial = output.virial != 0 && (properties & kVirial) != 0;
  const long long n = accum.n;
  double energy = 0.0;
  double v[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int i = first[m] + lane; i < first[m + 1]; i += kWarpSize) {
    energy += accum.e_pair[i] + accum.e_atm[i];
    if (!virial) continue;
#pragma unroll
    for (int c = 0; c < 6; ++c) v[c] += accum.vir[c * n + i];
  }
  energy = warp_sum(energy);
  if (lane == 0) reinterpret_cast<double*>(output.energy)[m] = energy;
  if (!virial) return;
  double* out = reinterpret_cast<double*>(output.virial) + 9 * static_cast<long long>(m);
  const int at[6][2] = {{0, 0}, {4, 4}, {8, 8}, {5, 7}, {2, 6}, {1, 3}};
#pragma unroll
  for (int c = 0; c < 6; ++c) {
    const double total = warp_sum(v[c]);
    if (lane == 0) out[at[c][0]] = out[at[c][1]] = total;
  }
}

}  // namespace

StreamBridge::~StreamBridge() {
  if (ready_ != nullptr) cudaEventDestroy(ready_);
  if (done_ != nullptr) cudaEventDestroy(done_);
}

void StreamBridge::initialize() {
  if (ready_ == nullptr) VF_CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
  if (done_ == nullptr) VF_CUDA_CHECK(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
}

void StreamBridge::begin(cudaStream_t caller, cudaStream_t internal) {
  cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
  VF_CUDA_CHECK(cudaStreamIsCapturing(caller, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) {
    fail(ErrorCode::UnsupportedFeature, "dispersion device evaluation cannot run during CUDA stream capture");
  }
  VF_CUDA_CHECK(cudaEventRecord(ready_, caller));
  VF_CUDA_CHECK(cudaStreamWaitEvent(internal, ready_, 0));
}

void StreamBridge::finish(cudaStream_t caller, cudaStream_t internal) {
  VF_CUDA_CHECK(cudaEventRecord(done_, internal));
  VF_CUDA_CHECK(cudaStreamWaitEvent(caller, done_, 0));
}

void export_device_result(const AccumView& accum, const double* sums, const double* charges,
                          unsigned properties, const DeviceResult& output, cudaStream_t stream) {
  const int count = accum.n > 9 ? accum.n : 9;
  constexpr int threads = 128;
  export_result_kernel<<<(static_cast<long long>(count) + threads - 1) / threads, threads, 0, stream>>>(
      accum, sums, charges, properties, output);
  VF_LAUNCH_CHECK(stream);
}

void export_molecules(const AccumView& accum, const int* first, std::size_t count, const double* charges,
                      unsigned properties, const DeviceResult& output, cudaStream_t stream) {
  const int m = static_cast<int>(count);
  molecule_sums_kernel<<<warp_grid(m), kWarpBlock, 0, stream>>>(accum, first, m, properties, output);
  if (accum.n != 0) {
    export_atoms_kernel<<<warp_grid(4 * ((accum.n + 127) / 128)), kWarpBlock, 0, stream>>>(accum, charges, properties, output);
  }
  VF_LAUNCH_CHECK(stream);
}

}  // namespace vanderfast::cuda
