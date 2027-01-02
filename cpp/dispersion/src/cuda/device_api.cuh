// Device-resident result export and stream handoff shared by D3 and D4.
#pragma once

#include <cuda_runtime.h>

#include "views.cuh"
#include "vanderfast/context.hpp"

namespace vanderfast::cuda {

// Own reusable events for one context. Calls are serialized by its evaluation
// lock. initialize() and destruction must run with the context's device active.
class StreamBridge {
 public:
  StreamBridge() = default;
  ~StreamBridge();
  StreamBridge(const StreamBridge&) = delete;
  StreamBridge& operator=(const StreamBridge&) = delete;

  void initialize();
  void begin(cudaStream_t caller, cudaStream_t internal);
  void finish(cudaStream_t caller, cudaStream_t internal);

 private:
  cudaEvent_t ready_ = nullptr;
  cudaEvent_t done_ = nullptr;
};

// sums has columns e_pair, e_atm, xx, yy, zz, yz, xz, xy. accum.atm_split
// must refer to e_atm for literal kernels and the split buffer otherwise.
// Empty systems are supported without dereferencing sums or array pointers.
void export_device_result(const AccumView& accum, const double* sums, const double* charges,
                          unsigned properties, const DeviceResult& output, cudaStream_t stream);

// The same for ``count`` isolated molecules, whose first atoms are ``first`` [count + 1]: output.energy [count] and
// output.virial [count, 9] hold one result for each, summed over its atoms.
void export_molecules(const AccumView& accum, const int* first, std::size_t count, const double* charges,
                      unsigned properties, const DeviceResult& output, cudaStream_t stream);

}  // namespace vanderfast::cuda
