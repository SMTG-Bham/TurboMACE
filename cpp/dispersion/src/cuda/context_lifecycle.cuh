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

template <class Impl>
void evaluate_resident(Impl& impl, const Geometry& geometry, std::uintptr_t positions,
                       unsigned properties, const DeviceResult& output, std::uintptr_t caller_stream) {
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
  impl.bridge.begin(caller, impl.stream.get());
  try {
    impl.run(geometry, properties, nullptr, reinterpret_cast<const double*>(positions), &output);
    impl.bridge.finish(caller, impl.stream.get());
  } catch (const Error& error) {
    // On failure no completion event is guaranteed. Drain already queued work
    // before the caller can release input/output storage while unwinding.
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

// #479: NeighborCache::probe_device for resident positions [N,3] in bohr (the
// geometry supplies host metadata only), ordered on ``caller`` after earlier work
// there. It reads the neighbour reference, which a rebuild completes before it
// returns, and writes only ``scratch`` and ``out``.
template <class Impl>
void probe_resident(Impl& impl, const Geometry& geometry, std::uintptr_t positions,
                    std::uintptr_t scratch, std::uintptr_t out, std::uintptr_t caller_stream) {
  std::unique_lock<std::mutex> lock(impl.mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is already evaluating on another thread");
  if (impl.poisoned) fail(ErrorCode::ContextPoisoned, "an earlier CUDA error invalidated this context");
  if (geometry.positions != nullptr) fail(ErrorCode::InvalidArgument, "device geometry must not contain host positions");
  if (out == 0 || scratch == 0 || (geometry.n_atoms != 0 && positions == 0)) {
    fail(ErrorCode::InvalidArgument, "the probe requires positions, scratch and output buffers");
  }
  if (geometry.n_atoms != impl.numbers.size()) fail(ErrorCode::InvalidArgument, "probe positions do not match the context");
  DeviceGuard guard(impl.device);
  Geometry lattice_geometry = geometry;
  lattice_geometry.n_atoms = 0;
  const Lattice lattice = make_lattice(lattice_geometry);
  impl.neighbors.probe_device(geometry, lattice, impl.neighbor_radius(), impl.options,
                              reinterpret_cast<const double*>(positions),
                              reinterpret_cast<unsigned long long*>(scratch), reinterpret_cast<double*>(out),
                              reinterpret_cast<cudaStream_t>(caller_stream));
}

template <class Impl>
void trust_neighbors_once(Impl& impl, bool trust) {
  std::unique_lock<std::mutex> lock(impl.mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is already evaluating on another thread");
  if (trust) impl.neighbors.trust_once();
  else impl.neighbors.clear_trust();
}

}  // namespace vanderfast::cuda
