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

namespace turbomace {
namespace {

// ASE CODATA 2014 constants used at the upstream D3/D4 Python boundary.
constexpr double kBohr = 0.5291772105638411;
constexpr double kHartree = 27.211386024367243;
constexpr double kInvBohr = 1.0 / kBohr;
constexpr double kForceScale = -kHartree / kBohr;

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

template <typename Parameters>
void assign_common_parameter(Parameters& p, const std::string& key, double value, bool& assigned) {
  assigned = true;
  if (key == "s6") p.s6 = value;
  else if (key == "s8") p.s8 = value;
  else if (key == "a1") p.a1 = value;
  else if (key == "a2") p.a2 = value;
  else if (key == "s9") p.s9 = value;
  else if (key == "alp") p.alp = value;
  else if (key == "cutoff_cn") p.cutoffs.cn = value;
  else if (key == "cutoff_disp2") p.cutoffs.disp2 = value;
  else if (key == "cutoff_disp3") p.cutoffs.disp3 = value;
  else assigned = false;
}

unsigned requested_properties(bool forces, bool virial, bool nodes) {
  return vanderfast::kEnergy | (forces ? vanderfast::kGradient : 0u) |
         (virial ? vanderfast::kVirial : 0u) | (nodes ? vanderfast::kAtomEnergies : 0u);
}

}  // namespace

struct DispersionContext::Impl {
  Impl(std::vector<std::int32_t> numbers, const std::string& model,
       const std::map<std::string, double>& parameters, int device,
       double skin_angstrom, double charge, const std::string& ewald,
       std::vector<std::int32_t> indices)
      : n(numbers.size()), device_index(device), is_d4(model == "d4") {
    if (model != "d3" && model != "d4") throw std::invalid_argument("dispersion model must be 'd3' or 'd4'");
    if (n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("dispersion atom count exceeds int32 capacity");
    }
    if (!std::isfinite(skin_angstrom) || skin_angstrom < 0.0) {
      throw std::invalid_argument("dispersion skin must be finite and non-negative");
    }
    if (!std::isfinite(charge)) throw std::invalid_argument("dispersion charge must be finite");
    if (!is_d4 && charge != 0.0) throw std::invalid_argument("D3 does not use a total charge");
    if (ewald != "upstream" && ewald != "converged") {
      throw std::invalid_argument("dispersion ewald must be 'upstream' or 'converged'");
    }
    if (indices.empty()) {
      indices.resize(n);
      std::iota(indices.begin(), indices.end(), std::int32_t{0});
    }
    if (indices.size() != n) throw std::invalid_argument("dispersion indices must match the atom count");
    std::vector<std::int32_t> sorted(indices);
    std::sort(sorted.begin(), sorted.end());
    if (!sorted.empty()) {
      if (sorted.front() < 0 || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        throw std::invalid_argument("dispersion indices must be unique and non-negative");
      }
      largest_index = sorted.back();
    }

    vanderfast::ContextOptions options;
    options.device = device;
    options.skin = skin_angstrom / kBohr;
    vanderfast::D3Parameters d3_parameters;
    vanderfast::D4Parameters d4_parameters;
    for (const auto& item : parameters) {
      bool assigned = false;
      if (is_d4) {
        assign_common_parameter(d4_parameters, item.first, item.second, assigned);
        if (!assigned && item.first == "ga") { d4_parameters.ga = item.second; assigned = true; }
        if (!assigned && item.first == "gc") { d4_parameters.gc = item.second; assigned = true; }
        if (!assigned && item.first == "wf") { d4_parameters.wf = item.second; assigned = true; }
      } else {
        assign_common_parameter(d3_parameters, item.first, item.second, assigned);
      }
      if (!assigned) throw std::invalid_argument("unknown dispersion parameter '" + item.first + "'");
    }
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
    if (cell_A == nullptr || pbc == nullptr) throw std::invalid_argument("dispersion requires cell and PBC metadata");
    vanderfast::Geometry result;
    result.n_atoms = n;
    for (int k = 0; k < 9; ++k) result.cell[k] = is_d4 ? cell_A[k] / kBohr : cell_A[k] * kInvBohr;
    for (int k = 0; k < 3; ++k) result.pbc[k] = pbc[k];
    if (is_d4 && (pbc[0] || pbc[1] || pbc[2]) && !(pbc[0] && pbc[1] && pbc[2])) {
      throw std::invalid_argument("D4 requires either full three-dimensional periodicity or no periodicity");
    }
    return result;
  }

  void require_healthy() const {
    if (poisoned) throw std::runtime_error("an earlier CUDA error invalidated the dispersion bridge");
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
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) throw std::runtime_error("dispersion context is already in use");
  impl_->require_healthy();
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

DispersionResult DispersionContext::evaluate(const double* positions_A, const double* cell_A,
                                             const bool* pbc, bool forces, bool virial,
                                             bool node_energy) {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) throw std::runtime_error("dispersion context is already in use");
  impl_->require_healthy();
  if (impl_->n != 0 && positions_A == nullptr) throw std::invalid_argument("dispersion positions must not be null");
  auto geometry = impl_->geometry(cell_A, pbc);
  std::vector<double> converted(3 * impl_->n);
  for (std::size_t k = 0; k < converted.size(); ++k) {
    converted[k] = impl_->is_d4 ? positions_A[k] / kBohr : positions_A[k] * kInvBohr;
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
  output.energy = native.energy * kHartree;
  if (forces) {
    output.forces = std::move(native.gradient);
    for (double& value : output.forces) value = impl_->is_d4 ? -value * kHartree / kBohr : value * kForceScale;
  }
  if (virial) {
    output.virial.assign(native.virial.begin(), native.virial.end());
    for (double& value : output.virial) value *= kHartree;
  }
  if (node_energy) {
    output.node_energy = std::move(native.atom_energies);
    for (double& value : output.node_energy) value *= kHartree;
  }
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
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) throw std::runtime_error("dispersion context is already in use");
  impl_->require_healthy();
  if (!std::isfinite(charge)) throw std::invalid_argument("dispersion charge must be finite");
  if (!impl_->is_d4) {
    if (charge != 0.0) throw std::invalid_argument("D3 does not use a total charge");
    return;
  }
  vanderfast::cuda::DeviceGuard guard(impl_->device_index);
  // Native kernels receive charge by value; the previous queued evaluation
  // remains valid when only the next evaluation's host-side charge changes.
  impl_->d4->set_charge(charge);
}

void DispersionContext::invalidate_neighbors() {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) throw std::runtime_error("dispersion context is already in use");
  impl_->require_healthy();
  // Only host cache validity changes; the next compute orders workspace reuse.
  if (impl_->is_d4) impl_->d4->invalidate_neighbors();
  else impl_->d3->invalidate_neighbors();
}

std::size_t DispersionContext::size() const noexcept { return impl_->n; }
int DispersionContext::device() const noexcept { return impl_->device_index; }
std::int64_t DispersionContext::max_index() const noexcept { return impl_->largest_index; }

}  // namespace turbomace
