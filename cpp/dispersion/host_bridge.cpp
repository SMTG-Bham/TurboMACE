// TurboMACE adapter of the host dispersion contexts: Angstrom/eV, atom
// gathering by index and accumulation into the engine's output arrays.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "turbomace/dispersion_host.hpp"
#include "vanderfast/host_context.hpp"

#include "bridge_common.hpp"

namespace turbomace {
using namespace dispersion_detail;
namespace {

inline void put(double* out, std::int64_t index, double value, bool accumulate) {
  if (accumulate) out[index] += value;
  else out[index] = value;
}

}  // namespace

struct HostDispersionContext::Impl {
  Impl(std::vector<std::int32_t> numbers, const std::string& model, const std::map<std::string, double>& parameters,
       double skin_angstrom, double charge, const std::string& ewald, std::vector<std::int32_t> idx)
      : n(numbers.size()), is_d4(model == "d4") {
    validate_options(n, model, skin_angstrom, charge, ewald);
    largest_index = normalize_indices(n, idx);
    indices = std::move(idx);
    vanderfast::D3Parameters d3_parameters;
    vanderfast::D4Parameters d4_parameters;
    assign_parameters(is_d4, parameters, d3_parameters, d4_parameters);
    const double skin = skin_angstrom / kBohr;
    const std::int32_t empty_number = 1;
    const auto* number_data = numbers.empty() ? &empty_number : numbers.data();
    if (is_d4) {
      vanderfast::EeqOptions eeq;
      eeq.ewald = ewald == "upstream" ? vanderfast::EwaldMode::Upstream : vanderfast::EwaldMode::Converged;
      // TM_EEQ_MAX_BYTES: cap of the dense host EEQ matrix (default: half of the physical memory).
      if (const char* limit = std::getenv("TM_EEQ_MAX_BYTES"); limit != nullptr && limit[0] != '\0') {
        char* end = nullptr;
        const unsigned long long bytes = std::strtoull(limit, &end, 10);
        if (end == limit || *end != '\0' || limit[0] == '-') {
          throw std::invalid_argument("TM_EEQ_MAX_BYTES must be a nonnegative integer number of bytes");
        }
        eeq.max_matrix_bytes = static_cast<std::size_t>(bytes);
      }
      d4 = std::make_unique<vanderfast::D4HostContext>(number_data, n, d4_parameters, skin, charge, eeq);
    } else {
      d3 = std::make_unique<vanderfast::D3HostContext>(number_data, n, d3_parameters, skin);
    }
  }

  vanderfast::Geometry geometry(const double* cell_A, const bool* pbc) const {
    return dispersion_detail::geometry(n, is_d4, cell_A, pbc);
  }

  std::unique_lock<std::mutex> acquire() const {
    std::unique_lock<std::mutex> lock(mutex, std::try_to_lock);
    if (!lock.owns_lock()) throw std::runtime_error("dispersion context is already in use");
    return lock;
  }

  // Native evaluation of bohr positions; returns the native result.
  vanderfast::HostResult run(const vanderfast::Geometry& geometry, unsigned properties, std::vector<double>* charges) {
    if (is_d4) {
      auto result = d4->evaluate(geometry, properties);
      if (charges != nullptr) *charges = std::move(result.charges);
      return result;
    }
    return d3->evaluate(geometry, properties);
  }

  double to_bohr(double value) const { return dispersion_detail::to_bohr(is_d4, value); }
  double force(double gradient) const { return dispersion_detail::force(is_d4, gradient); }

  const std::size_t n;
  const bool is_d4;
  std::vector<std::int32_t> indices;
  std::int64_t largest_index = -1;
  mutable std::mutex mutex;
  std::unique_ptr<vanderfast::D3HostContext> d3;
  std::unique_ptr<vanderfast::D4HostContext> d4;
  std::vector<double> local;
};

HostDispersionContext::HostDispersionContext(std::vector<std::int32_t> numbers, std::string model,
                                             std::map<std::string, double> parameters, double skin_angstrom,
                                             double charge, std::string ewald, std::vector<std::int32_t> indices)
    : impl_(std::make_unique<Impl>(std::move(numbers), model, parameters, skin_angstrom, charge, ewald,
                                   std::move(indices))) {}

HostDispersionContext::~HostDispersionContext() = default;

void HostDispersionContext::compute(const double* positions_A, const double* cell_A, const bool* pbc,
                                    double* energy_eV, double* forces_eVA, double* virial_eV,
                                    double* node_energy_eV, double* charges, bool accumulate) {
  auto lock = impl_->acquire();
  Impl& s = *impl_;
  if (energy_eV == nullptr || (s.n != 0 && positions_A == nullptr)) {
    throw std::invalid_argument("dispersion requires energy and positions buffers");
  }
  if (!s.is_d4 && charges != nullptr) throw std::invalid_argument("D3 does not provide EEQ charges");
  auto geometry = s.geometry(cell_A, pbc);
  s.local.resize(3 * s.n);
  for (std::size_t i = 0; i < s.n; ++i) {
    const std::int64_t source = s.indices[i];
    for (int k = 0; k < 3; ++k) s.local[3 * i + static_cast<std::size_t>(k)] = s.to_bohr(positions_A[3 * source + k]);
  }
  geometry.positions = s.local.data();
  std::vector<double> q;
  const auto native = s.run(geometry, requested_properties(forces_eVA != nullptr, virial_eV != nullptr,
                                                           node_energy_eV != nullptr),
                            charges != nullptr ? &q : nullptr);
  put(energy_eV, 0, native.energy * kHartree, accumulate);
  if (virial_eV != nullptr) {
    for (int k = 0; k < 9; ++k) put(virial_eV, k, native.virial[static_cast<std::size_t>(k)] * kHartree, accumulate);
  }
  for (std::size_t i = 0; i < s.n; ++i) {
    const std::int64_t dest = s.indices[i];
    if (forces_eVA != nullptr) {
      for (int k = 0; k < 3; ++k) put(forces_eVA, 3 * dest + k, s.force(native.gradient[3 * i + static_cast<std::size_t>(k)]), accumulate);
    }
    if (node_energy_eV != nullptr) put(node_energy_eV, dest, native.atom_energies[i] * kHartree, accumulate);
    if (charges != nullptr) charges[dest] = q[i];
  }
}

DispersionResult HostDispersionContext::evaluate(const double* positions_A, const double* cell_A, const bool* pbc,
                                                 bool forces, bool virial, bool node_energy) {
  auto lock = impl_->acquire();
  Impl& s = *impl_;
  if (s.n != 0 && positions_A == nullptr) throw std::invalid_argument("dispersion positions must not be null");
  auto geometry = s.geometry(cell_A, pbc);
  std::vector<double> converted(3 * s.n);
  for (std::size_t k = 0; k < converted.size(); ++k) converted[k] = s.to_bohr(positions_A[k]);
  geometry.positions = converted.data();
  DispersionResult output;
  auto native = s.run(geometry, requested_properties(forces, virial, node_energy),
                      s.is_d4 ? &output.charges : nullptr);
  convert_result(std::move(native), s.is_d4, requested_properties(forces, virial, node_energy), output);
  if (s.is_d4 && s.n != 0 && output.charges.empty()) output.charges.assign(s.n, 0.0);
  return output;
}

std::map<std::string, std::int64_t> HostDispersionContext::stats() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const auto result = impl_->is_d4 ? impl_->d4->stats() : impl_->d3->stats();
  return {{"evaluations", result.evaluations}, {"rebuilds", result.rebuilds},
          {"allocations", result.allocations}, {"device_bytes", 0},
          {"capacity_edges", result.capacity_edges}};
}

void HostDispersionContext::set_charge(double charge) {
  auto lock = impl_->acquire();
  validate_charge(impl_->is_d4, charge);
  if (!impl_->is_d4) return;
  impl_->d4->set_charge(charge);
}

void HostDispersionContext::invalidate_neighbors() {
  auto lock = impl_->acquire();
  if (impl_->is_d4) impl_->d4->invalidate_neighbors();
  else impl_->d3->invalidate_neighbors();
}

std::size_t HostDispersionContext::size() const noexcept { return impl_->n; }
std::int64_t HostDispersionContext::max_index() const noexcept { return impl_->largest_index; }

D3Tables d3_reference_tables(const std::vector<std::int32_t>& numbers) {
  const auto ref = vanderfast::ReferenceData::embedded();
  const std::size_t S = numbers.size();
  constexpr int R = vanderfast::ReferenceData::kMaxRef;
  D3Tables t;
  t.max_ref = R;
  t.k_cn = vanderfast::D3Parameters::kKcn;
  t.nref.resize(S);
  t.rcov.resize(S);
  t.r4r2.resize(S);
  t.cnref.assign(S * R, 0.0);
  t.c6.assign(S * S * R * R, 0.0);
  for (std::size_t s = 0; s < S; ++s) {
    const int z = numbers[s];
    if (!ref->supports(z)) throw std::invalid_argument("D3: unsupported atomic number " + std::to_string(z));
    t.nref[s] = ref->nref(z);
    t.rcov[s] = ref->rcov(z);
    t.r4r2[s] = ref->r4r2(z);
    for (int a = 0; a < t.nref[s]; ++a) t.cnref[s * R + a] = ref->reference_cn(z, a);
  }
  for (std::size_t s = 0; s < S; ++s)
    for (std::size_t u = 0; u < S; ++u)
      for (int a = 0; a < t.nref[s]; ++a)
        for (int b = 0; b < t.nref[u]; ++b)
          t.c6[((s * S + u) * R + a) * R + b] = ref->c6(numbers[s], numbers[u], a, b);
  return t;
}

}  // namespace turbomace
