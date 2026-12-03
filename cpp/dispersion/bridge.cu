#include "turbomace/dispersion.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "src/cuda/cuda_check.cuh"
#include "src/cuda/resources.cuh"
#include "vanderfast/context.hpp"
#include "vanderfast/d4_context.hpp"

#include "bridge_common.hpp"

namespace turbomace {
using namespace dispersion_detail;
namespace {

template <bool D4>
__global__ void gather_positions(const double* positions, const std::int32_t* indices,
                                 std::int64_t n, double* local) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::int64_t source = indices[i];
  for (int k = 0; k < 3; ++k) {
    const double value = positions[3 * source + k];
    local[3 * i + k] = D4 ? value / kBohr : value * kInvBohr;
  }
}

__device__ void write_result(double* output, std::int64_t index, double value, bool accumulate) {
  if (accumulate) output[index] += value;
  else output[index] = value;
}

template <bool D4>
__global__ void scatter_results(std::int64_t n, const std::int32_t* indices,
                                const double* energy, const double* gradient,
                                const double* virial, const double* node_energy,
                                const double* charges, double* out_energy,
                                double* out_forces, double* out_virial,
                                double* out_node_energy, double* out_charges, bool accumulate) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i == 0) write_result(out_energy, 0, energy[0] * kHartree, accumulate);
  if (i < 9 && out_virial != nullptr) {
    write_result(out_virial, i, virial[i] * kHartree, accumulate);
  }
  if (i >= n) return;
  const std::int64_t destination = indices[i];
  if (out_forces != nullptr) {
    for (int k = 0; k < 3; ++k) {
      const double value = gradient[3 * i + k];
      const double force = D4 ? -value * kHartree / kBohr : value * kForceScale;
      write_result(out_forces, 3 * destination + k, force, accumulate);
    }
  }
  if (out_node_energy != nullptr) {
    write_result(out_node_energy, destination, node_energy[i] * kHartree, accumulate);
  }
  if (D4 && out_charges != nullptr) out_charges[destination] = charges[i];
}

}  // namespace

struct DispersionContext::Impl {
  Impl(std::vector<std::int32_t> numbers, const std::string& model,
       const std::map<std::string, double>& parameters, int device,
       double skin_angstrom, double charge, const std::string& ewald,
       std::vector<std::int32_t> indices)
      : n(numbers.size()), device_index(device), is_d4(model == "d4") {
    validate_options(n, model, skin_angstrom, charge, ewald);
    largest_index = normalize_indices(n, indices);
    vanderfast::ContextOptions options;
    options.device = device;
    options.skin = skin_angstrom / kBohr;
    vanderfast::D3Parameters d3_parameters;
    vanderfast::D4Parameters d4_parameters;
    assign_parameters(is_d4, parameters, d3_parameters, d4_parameters);
    vanderfast::cuda::DeviceGuard guard(device);
    try {
      const std::int32_t empty_number = 1;
      const auto* number_data = numbers.empty() ? &empty_number : numbers.data();
      if (is_d4) {
        vanderfast::EeqOptions eeq;
        eeq.ewald = ewald == "upstream" ? vanderfast::EwaldMode::Upstream : vanderfast::EwaldMode::Converged;
        d4 = std::make_unique<vanderfast::D4Context>(number_data, n, d4_parameters, options, charge, eeq);
      } else {
        d3 = std::make_unique<vanderfast::D3Context>(number_data, n, d3_parameters, options);
      }
      const std::size_t doubles = 10 + (is_d4 ? 8 : 7) * n;
      bridge_bytes = doubles * sizeof(double) + n * sizeof(std::int32_t);
      VF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&storage), doubles * sizeof(double)));
      ++bridge_allocations;
      local_positions = storage;
      energy = local_positions + 3 * n;
      gradient = energy + 1;
      virial = gradient + 3 * n;
      node_energy = virial + 9;
      charges = is_d4 ? node_energy + n : nullptr;
      if (n != 0) {
        VF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_indices), n * sizeof(std::int32_t)));
        ++bridge_allocations;
        VF_CUDA_CHECK(cudaMemcpy(device_indices, indices.data(), n * sizeof(std::int32_t), cudaMemcpyHostToDevice));
      }
      VF_CUDA_CHECK(cudaEventCreateWithFlags(&completed, cudaEventDisableTiming));
    } catch (...) {
      release();
      throw;
    }
  }

  ~Impl() {
    int previous = device_index;
    const bool restore = cudaGetDevice(&previous) == cudaSuccess;
    cudaSetDevice(device_index);
    release();
    if (restore) cudaSetDevice(previous);
  }

  void release() noexcept {
    if (completed != nullptr && submitted) cudaEventSynchronize(completed);
    if (probe_scratch != nullptr) cudaFree(probe_scratch);
    probe_scratch = nullptr;
    if (storage != nullptr) cudaFree(storage);
    if (device_indices != nullptr) cudaFree(device_indices);
    if (completed != nullptr) cudaEventDestroy(completed);
    storage = nullptr;
    device_indices = nullptr;
    completed = nullptr;
    d3.reset();
    d4.reset();
  }

  vanderfast::Geometry geometry(const double* cell_A, const bool* pbc) const {
    return dispersion_detail::geometry(n, is_d4, cell_A, pbc);
  }

  std::unique_lock<std::mutex> acquire() const {
    std::unique_lock<std::mutex> lock(mutex, std::try_to_lock);
    if (!lock.owns_lock()) throw std::runtime_error("dispersion context is already in use");
    if (poisoned) throw std::runtime_error("an earlier CUDA error invalidated the dispersion bridge");
    return lock;
  }

  const std::size_t n;
  const int device_index;
  const bool is_d4;
  std::int64_t largest_index = -1;
  mutable std::mutex mutex;
  std::unique_ptr<vanderfast::D3Context> d3;
  std::unique_ptr<vanderfast::D4Context> d4;
  double* storage = nullptr;
  double* local_positions = nullptr;
  double* energy = nullptr;
  double* gradient = nullptr;
  double* virial = nullptr;
  double* node_energy = nullptr;
  double* charges = nullptr;
  std::int32_t* device_indices = nullptr;
  unsigned long long* probe_scratch = nullptr;  // #479 probe: two words, allocated on first use
  cudaEvent_t completed = nullptr;
  bool submitted = false;
  bool poisoned = false;
  std::size_t bridge_bytes = 0;
  std::int64_t bridge_allocations = 0;
};

DispersionContext::DispersionContext(std::vector<std::int32_t> numbers, std::string model,
                                     std::map<std::string, double> parameters, int device,
                                     double skin_angstrom, double charge, std::string ewald,
                                     std::vector<std::int32_t> indices)
    : impl_(std::make_unique<Impl>(std::move(numbers), model, parameters, device,
                                   skin_angstrom, charge, ewald, std::move(indices))) {}

DispersionContext::~DispersionContext() = default;

void DispersionContext::compute_ptr(std::uintptr_t positions_A, const double* cell_A, const bool* pbc,
                                    std::uintptr_t energy_eV, std::uintptr_t forces_eVA,
                                    std::uintptr_t virial_eV, std::uintptr_t node_energy_eV,
                                    std::uintptr_t charges, std::uintptr_t stream, bool accumulate) {
  auto lock = impl_->acquire();
  if (energy_eV == 0 || (impl_->n != 0 && positions_A == 0)) {
    throw std::invalid_argument("dispersion requires energy and positions buffers");
  }
  if (!impl_->is_d4 && charges != 0) throw std::invalid_argument("D3 does not provide EEQ charges");
  const auto geometry = impl_->geometry(cell_A, pbc);
  vanderfast::cuda::DeviceGuard guard(impl_->device_index);
  const auto caller = reinterpret_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  VF_CUDA_CHECK(cudaStreamIsCapturing(caller, &capture));
  if (capture != cudaStreamCaptureStatusNone) {
    throw std::runtime_error("dispersion evaluation cannot run during CUDA stream capture");
  }
  try {
    if (impl_->submitted) VF_CUDA_CHECK(cudaStreamWaitEvent(caller, impl_->completed, 0));
    constexpr int threads = 128;
    if (impl_->n != 0) {
      const auto blocks = static_cast<unsigned>((impl_->n + threads - 1) / threads);
      if (impl_->is_d4) {
        gather_positions<true><<<blocks, threads, 0, caller>>>(reinterpret_cast<const double*>(positions_A),
            impl_->device_indices, static_cast<std::int64_t>(impl_->n), impl_->local_positions);
      } else {
        gather_positions<false><<<blocks, threads, 0, caller>>>(reinterpret_cast<const double*>(positions_A),
            impl_->device_indices, static_cast<std::int64_t>(impl_->n), impl_->local_positions);
      }
      VF_LAUNCH_CHECK(caller);
    }
    const auto properties = requested_properties(forces_eVA != 0, virial_eV != 0, node_energy_eV != 0);
    vanderfast::DeviceResult native_output;
    native_output.energy = reinterpret_cast<std::uintptr_t>(impl_->energy);
    native_output.gradient = forces_eVA != 0 ? reinterpret_cast<std::uintptr_t>(impl_->gradient) : 0;
    native_output.virial = virial_eV != 0 ? reinterpret_cast<std::uintptr_t>(impl_->virial) : 0;
    native_output.atom_energies = node_energy_eV != 0 ? reinterpret_cast<std::uintptr_t>(impl_->node_energy) : 0;
    native_output.charges = charges != 0 ? reinterpret_cast<std::uintptr_t>(impl_->charges) : 0;
    if (impl_->is_d4) {
      impl_->d4->evaluate_device(geometry, reinterpret_cast<std::uintptr_t>(impl_->local_positions),
                                 properties, native_output, stream);
    } else {
      impl_->d3->evaluate_device(geometry, reinterpret_cast<std::uintptr_t>(impl_->local_positions),
                                 properties, native_output, stream);
    }
    const auto blocks = static_cast<unsigned>((std::max<std::size_t>(9, impl_->n) + threads - 1) / threads);
    if (impl_->is_d4) {
      scatter_results<true><<<blocks, threads, 0, caller>>>(static_cast<std::int64_t>(impl_->n), impl_->device_indices,
          impl_->energy, impl_->gradient, impl_->virial, impl_->node_energy, impl_->charges,
          reinterpret_cast<double*>(energy_eV), reinterpret_cast<double*>(forces_eVA),
          reinterpret_cast<double*>(virial_eV), reinterpret_cast<double*>(node_energy_eV),
          reinterpret_cast<double*>(charges), accumulate);
    } else {
      scatter_results<false><<<blocks, threads, 0, caller>>>(static_cast<std::int64_t>(impl_->n), impl_->device_indices,
          impl_->energy, impl_->gradient, impl_->virial, impl_->node_energy, impl_->charges,
          reinterpret_cast<double*>(energy_eV), reinterpret_cast<double*>(forces_eVA),
          reinterpret_cast<double*>(virial_eV), reinterpret_cast<double*>(node_energy_eV),
          reinterpret_cast<double*>(charges), accumulate);
    }
    VF_LAUNCH_CHECK(caller);
    VF_CUDA_CHECK(cudaEventRecord(impl_->completed, caller));
    impl_->submitted = true;
  } catch (...) {
    // Native contexts drain or order their work on failure. Draining the caller
    // also protects gathers/final conversion if no completion event was recorded.
    if (cudaStreamSynchronize(caller) != cudaSuccess) impl_->poisoned = true;
    throw;
  }
}

void DispersionContext::probe_ptr(std::uintptr_t positions_A, const double* cell_A, const bool* pbc,
                                  std::uintptr_t out, std::uintptr_t stream) {
  auto lock = impl_->acquire();
  if (out == 0 || (impl_->n != 0 && positions_A == 0)) {
    throw std::invalid_argument("the dispersion probe requires positions and an output buffer");
  }
  const auto geometry = impl_->geometry(cell_A, pbc);
  vanderfast::cuda::DeviceGuard guard(impl_->device_index);
  const auto caller = reinterpret_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  VF_CUDA_CHECK(cudaStreamIsCapturing(caller, &capture));
  if (capture != cudaStreamCaptureStatusNone) {
    throw std::runtime_error("the dispersion probe cannot run during CUDA stream capture");
  }
  try {
    if (impl_->probe_scratch == nullptr) {
      VF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&impl_->probe_scratch), 2 * sizeof(unsigned long long)));
      ++impl_->bridge_allocations;
      impl_->bridge_bytes += 2 * sizeof(unsigned long long);
    }
    // After the last evaluation (its neighbour reference and its read of the
    // gathered positions), the same gather as compute_ptr's into the same buffer.
    if (impl_->submitted) VF_CUDA_CHECK(cudaStreamWaitEvent(caller, impl_->completed, 0));
    constexpr int threads = 128;
    if (impl_->n != 0) {
      const auto blocks = static_cast<unsigned>((impl_->n + threads - 1) / threads);
      if (impl_->is_d4) {
        gather_positions<true><<<blocks, threads, 0, caller>>>(reinterpret_cast<const double*>(positions_A),
            impl_->device_indices, static_cast<std::int64_t>(impl_->n), impl_->local_positions);
      } else {
        gather_positions<false><<<blocks, threads, 0, caller>>>(reinterpret_cast<const double*>(positions_A),
            impl_->device_indices, static_cast<std::int64_t>(impl_->n), impl_->local_positions);
      }
      VF_LAUNCH_CHECK(caller);
    }
    const auto positions = reinterpret_cast<std::uintptr_t>(impl_->local_positions);
    const auto scratch = reinterpret_cast<std::uintptr_t>(impl_->probe_scratch);
    if (impl_->is_d4) impl_->d4->probe_device(geometry, positions, scratch, out, stream);
    else impl_->d3->probe_device(geometry, positions, scratch, out, stream);
  } catch (...) {
    if (cudaStreamSynchronize(caller) != cudaSuccess) impl_->poisoned = true;
    throw;
  }
}

void DispersionContext::trust_next(bool trust) {
  auto lock = impl_->acquire();
  if (impl_->is_d4) impl_->d4->trust_neighbors_once(trust);
  else impl_->d3->trust_neighbors_once(trust);
}

DispersionResult DispersionContext::evaluate(const double* positions_A, const double* cell_A,
                                             const bool* pbc, bool forces, bool virial,
                                             bool node_energy) {
  auto lock = impl_->acquire();
  if (impl_->n != 0 && positions_A == nullptr) throw std::invalid_argument("dispersion positions must not be null");
  auto geometry = impl_->geometry(cell_A, pbc);
  std::vector<double> converted(3 * impl_->n);
  for (std::size_t k = 0; k < converted.size(); ++k) {
    converted[k] = to_bohr(impl_->is_d4, positions_A[k]);
  }
  geometry.positions = converted.data();
  vanderfast::cuda::DeviceGuard guard(impl_->device_index);
  if (impl_->submitted) VF_CUDA_CHECK(cudaEventSynchronize(impl_->completed));
  const auto properties = requested_properties(forces, virial, node_energy);
  vanderfast::HostResult native;
  DispersionResult output;
  if (impl_->is_d4) {
    auto result = impl_->d4->evaluate(geometry, properties);
    output.charges = std::move(result.charges);
    native = std::move(result);
  } else {
    native = impl_->d3->evaluate(geometry, properties);
  }
  convert_result(std::move(native), impl_->is_d4, properties, output);
  return output;
}

std::map<std::string, std::int64_t> DispersionContext::stats() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const auto result = impl_->is_d4 ? impl_->d4->stats() : impl_->d3->stats();
  return {{"evaluations", result.evaluations}, {"rebuilds", result.rebuilds},
          {"allocations", result.allocations + impl_->bridge_allocations},
          {"device_bytes", static_cast<std::int64_t>(result.device_bytes + impl_->bridge_bytes)},
          {"capacity_edges", result.capacity_edges}};
}

void DispersionContext::set_charge(double charge) {
  auto lock = impl_->acquire();
  validate_charge(impl_->is_d4, charge);
  if (!impl_->is_d4) return;
  vanderfast::cuda::DeviceGuard guard(impl_->device_index);
  // Native kernels receive charge by value; the previous queued evaluation
  // remains valid when only the next evaluation's host-side charge changes.
  impl_->d4->set_charge(charge);
}

void DispersionContext::invalidate_neighbors() {
  auto lock = impl_->acquire();
  // Only host cache validity changes; the next compute orders workspace reuse.
  if (impl_->is_d4) impl_->d4->invalidate_neighbors();
  else impl_->d3->invalidate_neighbors();
}

std::size_t DispersionContext::size() const noexcept { return impl_->n; }
int DispersionContext::device() const noexcept { return impl_->device_index; }
std::int64_t DispersionContext::max_index() const noexcept { return impl_->largest_index; }

}  // namespace turbomace
