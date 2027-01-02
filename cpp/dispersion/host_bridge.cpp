// TurboMACE adapter of the host dispersion contexts: Angstrom/eV, atom
// gathering by index and accumulation into the engine's output arrays.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

#include "turbomace/dispersion_host.hpp"
#include "turbomace/thread_pool.hpp"
#include "vanderfast/host_context.hpp"
#include "vanderfast/reference_data.hpp"

#include "bridge_common.hpp"
#include "src/common/env.hpp"

namespace turbomace {
using namespace dispersion_detail;
namespace {

inline void put(double* out, std::int64_t index, double value, bool accumulate) {
  if (accumulate) out[index] += value;
  else out[index] = value;
}

// The A/B switches of the host paths, read when a context is created.
//   TM_ATM_SIMD=n       the ATM term over a neighbour list instead of sorted columns of atoms: 0 the scalar loop over
//                       triangles, 1 the plain vector kernel, 2 the rescheduled one
//   TM_ATM_FP32=0 / 1   the terms of the triangles over sorted columns in double or single precision (default: as the caller
//                       says)
//   TM_C6_CACHE_MB=n    largest per-atom-pair C6 table of the kernels 1 and 2 in MiB (0: no table)
//   TM_D3_IMAGES=0      D3 and D4: no sums over atom pairs and images
//   TM_D3_LIST=1        D2, D3 and D4: neighbour lists instead of sorted columns of atoms
//   TM_EEQ_MINRES=n     D4: MINRES on the packed charge-model matrix from n atoms (0: always a factorisation)
//   TM_EEQ_CHOLESKY=0   D4: that factorisation is a dense LU instead of a Cholesky one in packed rows
//   TM_EEQ_VECTORS=0    D4: the pair sums of the charge model one pair at a time
vanderfast::HostOptions host_options(bool single_triangles = false) {
  vanderfast::HostOptions options;
  options.single_triangles = single_triangles;
  unsigned long long value = 0;
  if (vanderfast::env::count("TM_ATM_SIMD", value)) {
    options.atm_simd = value != 0;
    options.atm_kernel = value == 1 || value == 2 ? static_cast<int>(value) : 3;
  }
  if (vanderfast::env::count("TM_ATM_FP32", value, "0 or 1")) options.single_triangles = value != 0;
  if (vanderfast::env::count("TM_C6_CACHE_MB", value)) {
    const unsigned long long limit = std::numeric_limits<std::size_t>::max() >> 20;
    options.c6_cache_bytes = static_cast<std::size_t>(std::min(value, limit)) << 20;
  }
  if (vanderfast::env::count("TM_D3_IMAGES", value)) options.image_sums = value != 0;
  if (vanderfast::env::count("TM_D3_LIST", value)) options.columns = value == 0;
  if (vanderfast::env::count("TM_EEQ_VECTORS", value)) options.charge_sums = value != 0;
  if (vanderfast::env::count("TM_EEQ_CHOLESKY", value)) options.cholesky = value != 0;
  if (vanderfast::env::count("TM_EEQ_MINRES", value)) {
    options.minres_min_atoms =
        static_cast<std::size_t>(std::min<unsigned long long>(value, std::numeric_limits<std::size_t>::max()));
  }
  return options;
}

}  // namespace

struct HostDispersionContext::Impl {
  Impl(std::vector<std::int32_t> numbers, const std::string& model, const std::map<std::string, double>& parameters,
       double skin_angstrom, double charge, const std::string& ewald, std::vector<std::int32_t> idx,
       bool single_triangles)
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
      if (unsigned long long bytes = 0;
          vanderfast::env::count("TM_EEQ_MAX_BYTES", bytes, "a nonnegative integer number of bytes")) {
        eeq.max_matrix_bytes = static_cast<std::size_t>(bytes);
      }
      d4 = std::make_unique<vanderfast::D4HostContext>(number_data, n, d4_parameters, skin, charge, eeq,
                                                       vanderfast::D4ReferenceData::embedded(),
                                                       host_options(single_triangles));
    } else {
      d3 = std::make_unique<vanderfast::D3HostContext>(number_data, n, d3_parameters, skin,
                                                       vanderfast::ReferenceData::embedded(), host_options(single_triangles));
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

  // Native evaluation of bohr positions; returns the native result. Two threads that share a core are separated before.
  // With threads on all cores they keep them during calls of more than 5 ms: this takes 0.1 to 0.2 ms with 96 threads,
  // and a shorter call has too few loops to lose much before the next one looks at the threads.
  vanderfast::HostResult run(const vanderfast::Geometry& geometry, unsigned properties, std::vector<double>* charges) {
#ifdef TURBOMACE_OPENMP
    const int threads = omp_get_max_threads();
    pool.start(threads);
    std::optional<turbomace::HoldThreads> hold;
    if (pool.usual() == 0.0 || pool.usual() > 5.0) hold.emplace(threads);
#endif
    const auto start = std::chrono::steady_clock::now();
    auto result = evaluate(geometry, properties, charges);
    pool.note(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    return result;
  }

  vanderfast::HostResult evaluate(const vanderfast::Geometry& geometry, unsigned properties, std::vector<double>* charges) {
    vanderfast::HostPathInfo path;
    if (is_d4) {
      auto result = d4->evaluate(geometry, properties);
      if (charges != nullptr) *charges = std::move(result.charges);
      path = d4->path_info();
      record(result.info, path);
      last["eeq_cholesky"] = result.eeq.solver == "cholesky" ? 1.0 : 0.0;
      last["eeq_minres"] = result.eeq.solver == "minres" ? 1.0 : 0.0;
      last["eeq_iterations"] = result.eeq.forward_iterations;
      last["eeq_adjoint_iterations"] = result.eeq.adjoint_iterations;
      last["eeq_restarts"] = result.eeq.restarts;
      last["eeq_backward_error"] = result.eeq.backward_error;
      last["eeq_matrix_bytes"] = static_cast<double>(result.eeq.matrix_bytes);
      return result;
    }
    auto result = d3->evaluate(geometry, properties);
    record(result.info, d3->path_info());
    return result;
  }

  // Diagnostics of the last evaluation (HostDispersionContext::info).
  void record(const vanderfast::EvalInfo& info, const vanderfast::HostPathInfo& path) {
    last.clear();
    last["atm_simd"] = path.atm_simd ? 1.0 : 0.0;
    last["atm_single"] = static_cast<double>(path.atm_single);
    last["atm_kernel"] = static_cast<double>(path.atm_kernel);
    last["images"] = static_cast<double>(path.images);
    last["columns"] = static_cast<double>(path.columns);
    last["c6_cache_bytes"] = static_cast<double>(path.c6_cache_bytes);
    last["atm_candidates"] = static_cast<double>(info.atm_candidates);
    last["atm_accepted"] = static_cast<double>(info.atm_accepted);
    last["atm_c6_skipped"] = static_cast<double>(info.atm_c6_skipped);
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
  std::map<std::string, double> last;
  turbomace::ThreadPool pool;
};

HostDispersionContext::HostDispersionContext(std::vector<std::int32_t> numbers, std::string model,
                                             std::map<std::string, double> parameters, double skin_angstrom,
                                             double charge, std::string ewald, std::vector<std::int32_t> indices,
                                             bool single_triangles)
    : impl_(std::make_unique<Impl>(std::move(numbers), model, parameters, skin_angstrom, charge, ewald,
                                   std::move(indices), single_triangles)) {}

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

std::map<std::string, double> HostDispersionContext::info() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->last;
}

void host_dispersion_testing_cbrt(const double* x, double* out, std::size_t n) {
  vanderfast::host_testing_cbrt(x, out, n);
}

std::map<std::string, double> host_dispersion_options() {
  const vanderfast::HostOptions options = host_options();
  return {{"atm_simd", options.atm_simd ? 1.0 : 0.0},
          {"atm_kernel", options.atm_simd ? static_cast<double>(options.atm_kernel) : 0.0},
          {"c6_cache_bytes", static_cast<double>(options.c6_cache_bytes)},
          {"minres_atoms", static_cast<double>(options.minres_min_atoms)}};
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

namespace turbomace {

D3ReferenceTables host_d3_reference_tables(const std::vector<std::int32_t>& numbers) {
  const auto reference = vanderfast::ReferenceData::embedded();
  constexpr int kRef = vanderfast::ReferenceData::kMaxRef;
  const std::size_t s = numbers.size();
  for (std::int32_t z : numbers) {
    if (!reference->supports(z)) throw std::invalid_argument("unsupported atomic number " + std::to_string(z));
  }
  D3ReferenceTables out;
  out.nref.assign(s, 0);
  out.ref_cn.assign(s * kRef, 0.0);
  out.rcov.assign(s, 0.0);
  out.r4r2.assign(s, 0.0);
  out.c6.assign(s * s * kRef * kRef, 0.0);
  for (std::size_t a = 0; a < s; ++a) {
    const int za = numbers[a];
    out.nref[a] = reference->nref(za);
    out.rcov[a] = reference->rcov(za);
    out.r4r2[a] = reference->r4r2(za);
    for (int p = 0; p < out.nref[a]; ++p) out.ref_cn[a * kRef + p] = reference->reference_cn(za, p);
    for (std::size_t b = 0; b < s; ++b) {
      for (int p = 0; p < out.nref[a]; ++p) {
        for (int q = 0; q < reference->nref(numbers[b]); ++q) {
          out.c6[((a * s + b) * kRef + p) * kRef + q] = reference->c6(za, numbers[b], p, q);
        }
      }
    }
  }
  return out;
}

}  // namespace turbomace