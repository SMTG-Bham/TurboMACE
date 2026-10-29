#include "device_api.cuh"

#include "cuda_check.cuh"
#include "vanderfast/error.hpp"

namespace vanderfast::cuda {
namespace {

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
  if (i < accum.n) {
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

}  // namespace vanderfast::cuda
