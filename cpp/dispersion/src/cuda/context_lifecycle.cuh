#pragma once
// Context locking, stream ordering and failure cleanup shared by the D3/D4 CUDA adapters.
#include <mutex>

#include "resources.cuh"
#include "vanderfast/context.hpp"
#include "vanderfast/error.hpp"

namespace vanderfast::cuda {

template <class Impl>
auto evaluate_host(Impl& impl, const Geometry& geometry, unsigned properties) {
  std::unique_lock<std::mutex> lock(impl.mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    fail(ErrorCode::ContextBusy, "this context is already evaluating on another thread");
  }
  if (impl.poisoned) {
    fail(ErrorCode::ContextPoisoned, "an earlier CUDA error invalidated this context");
  }
  try {
    return impl.run(geometry, properties, nullptr);
  } catch (const Error& error) {
    impl.neighbors.invalidate();
    if (error.code() == ErrorCode::CudaRuntime) impl.poisoned = true;
    throw;
  }
}

// Queue work on the context's stream with ``queue``. If that fails, wait for what is queued already, before the caller can
// release input or output storage while unwinding: no completion event is guaranteed then.
template <class Impl, class Queue>
void queue_or_drain(Impl& impl, Queue&& queue) {
  try {
    queue();
  } catch (const Error& error) {
    const cudaError_t status = cudaStreamSynchronize(impl.stream.get());
    impl.neighbors.invalidate();
    if (error.code() == ErrorCode::CudaRuntime || status != cudaSuccess) impl.poisoned = true;
    throw;
  } catch (...) {
    if (cudaStreamSynchronize(impl.stream.get()) != cudaSuccess) impl.poisoned = true;
    impl.neighbors.invalidate();
    throw;
  }
}

// Queue the first part of a resident evaluation: pack the positions and look how far the atoms moved. False if this
// evaluation has no such part. Else evaluate_resident may continue it, without waiting for the caller's stream again.
template <class Impl>
bool prepare_resident(Impl& impl, const Geometry& geometry, std::uintptr_t positions, std::uintptr_t caller_stream) {
  std::unique_lock<std::mutex> lock(impl.mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is already evaluating on another thread");
  if (impl.poisoned) fail(ErrorCode::ContextPoisoned, "an earlier CUDA error invalidated this context");
  if (!impl.has_first_part() || geometry.n_atoms != impl.numbers.size() || positions == 0) return false;
  DeviceGuard guard(impl.device);
  impl.bridge.begin(reinterpret_cast<cudaStream_t>(caller_stream), impl.stream.get());
  queue_or_drain(impl, [&] { impl.first_part(geometry, reinterpret_cast<const double*>(positions)); });
  return true;
}

// ``prepared``: after prepare_resident with the same geometry and positions.
template <class Impl>
void evaluate_resident(Impl& impl, const Geometry& geometry, std::uintptr_t positions, unsigned properties,
                       const DeviceResult& output, std::uintptr_t caller_stream, bool prepared) {
  std::unique_lock<std::mutex> lock(impl.mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is already evaluating on another thread");
  if (impl.poisoned) fail(ErrorCode::ContextPoisoned, "an earlier CUDA error invalidated this context");
  if (geometry.positions != nullptr) {
    fail(ErrorCode::InvalidArgument, "device geometry must not contain host positions");
  }
  if (output.energy == 0 || (geometry.n_atoms != 0 && positions == 0)) {
    fail(ErrorCode::InvalidArgument, "device evaluation requires energy and positions buffers");
  }
  DeviceGuard guard(impl.device);
  const auto caller = reinterpret_cast<cudaStream_t>(caller_stream);
  if (!prepared) impl.bridge.begin(caller, impl.stream.get());
  queue_or_drain(impl, [&] {
    impl.run(geometry, properties, nullptr, reinterpret_cast<const double*>(positions), &output, prepared);
    impl.bridge.finish(caller, impl.stream.get());
  });
}

}  // namespace vanderfast::cuda
