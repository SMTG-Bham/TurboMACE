#pragma once
// Shared public-unit and configuration policy of the host and CUDA adapters.

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "turbomace/dispersion_result.hpp"
#include "vanderfast/context.hpp"
#include "vanderfast/d4_parameters.hpp"

namespace turbomace::dispersion_detail {

// ASE CODATA 2014. Keep D3's precomputed factors and D4's division order.
inline constexpr double kBohr = 0.5291772105638411;
inline constexpr double kHartree = 27.211386024367243;
inline constexpr double kInvBohr = 1.0 / kBohr;
inline constexpr double kForceScale = -kHartree / kBohr;

inline void validate_charge(bool is_d4, double charge) {
  if (!std::isfinite(charge)) throw std::invalid_argument("dispersion charge must be finite");
  if (!is_d4 && charge != 0.0) throw std::invalid_argument("D3 does not use a total charge");
}

inline void validate_options(std::size_t n, const std::string& model, double skin,
                             double charge, const std::string& ewald) {
  if (model != "d3" && model != "d4") throw std::invalid_argument("dispersion model must be 'd3' or 'd4'");
  if (n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::invalid_argument("dispersion atom count exceeds int32 capacity");
  if (!std::isfinite(skin) || skin < 0.0)
    throw std::invalid_argument("dispersion skin must be finite and non-negative");
  validate_charge(model == "d4", charge);
  if (ewald != "upstream" && ewald != "converged")
    throw std::invalid_argument("dispersion ewald must be 'upstream' or 'converged'");
}

inline std::int64_t normalize_indices(std::size_t n, std::vector<std::int32_t>& indices) {
  if (indices.empty()) {
    indices.resize(n);
    std::iota(indices.begin(), indices.end(), std::int32_t{0});
  }
  if (indices.size() != n) throw std::invalid_argument("dispersion indices must match the atom count");
  auto sorted = indices;
  std::sort(sorted.begin(), sorted.end());
  if (sorted.empty()) return -1;
  if (sorted.front() < 0 || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
    throw std::invalid_argument("dispersion indices must be unique and non-negative");
  return sorted.back();
}

template <typename Parameters>
bool assign_common_parameter(Parameters& p, const std::string& key, double value) {
  if (key == "s6") p.s6 = value;
  else if (key == "s8") p.s8 = value;
  else if (key == "a1") p.a1 = value;
  else if (key == "a2") p.a2 = value;
  else if (key == "s9") p.s9 = value;
  else if (key == "alp") p.alp = value;
  else if (key == "cutoff_cn") p.cutoffs.cn = value;
  else if (key == "cutoff_disp2") p.cutoffs.disp2 = value;
  else if (key == "cutoff_disp3") p.cutoffs.disp3 = value;
  else return false;
  return true;
}

inline void assign_parameters(bool is_d4, const std::map<std::string, double>& parameters,
                              vanderfast::D3Parameters& d3, vanderfast::D4Parameters& d4) {
  for (const auto& [key, value] : parameters) {
    if (is_d4) {
      if (assign_common_parameter(d4, key, value)) continue;
      if (key == "ga") d4.ga = value;
      else if (key == "gc") d4.gc = value;
      else if (key == "wf") d4.wf = value;
      else throw std::invalid_argument("unknown dispersion parameter '" + key + "'");
    } else if (key == "rs6") {
      d3.rs6 = value;
    } else if (key == "rs8") {
      d3.rs8 = value;
    } else if (key == "bet") {
      d3.bet = value;
    } else if (key == "d") {
      d3.d = value;
    } else if (key == "damping") {
      d3.damping = static_cast<int>(value);
    } else if (!assign_common_parameter(d3, key, value)) {
      throw std::invalid_argument("unknown dispersion parameter '" + key + "'");
    }
  }
}

inline unsigned requested_properties(bool forces, bool virial, bool nodes) {
  return vanderfast::kEnergy | (forces ? vanderfast::kGradient : 0u) |
         (virial ? vanderfast::kVirial : 0u) | (nodes ? vanderfast::kAtomEnergies : 0u);
}

inline double to_bohr(bool is_d4, double value) { return is_d4 ? value / kBohr : value * kInvBohr; }
inline double force(bool is_d4, double gradient) {
  return is_d4 ? -gradient * kHartree / kBohr : gradient * kForceScale;
}

inline vanderfast::Geometry geometry(std::size_t n, bool is_d4, const double* cell_A, const bool* pbc) {
  if (cell_A == nullptr || pbc == nullptr) throw std::invalid_argument("dispersion requires cell and PBC metadata");
  vanderfast::Geometry result;
  result.n_atoms = n;
  for (int k = 0; k < 9; ++k) result.cell[k] = to_bohr(is_d4, cell_A[k]);
  for (int k = 0; k < 3; ++k) result.pbc[k] = pbc[k];
  // D4 takes partial periodicity too (#428): its neighbour sums keep these flags, its EEQ Ewald sum is 3D
  return result;
}

inline void convert_result(vanderfast::HostResult&& native, bool is_d4, unsigned properties,
                           DispersionResult& output) {
  output.energy = native.energy * kHartree;
  if (properties & vanderfast::kGradient) {
    output.forces = std::move(native.gradient);
    for (double& value : output.forces) value = force(is_d4, value);
  }
  if (properties & vanderfast::kVirial) {
    output.virial.assign(native.virial.begin(), native.virial.end());
    for (double& value : output.virial) value *= kHartree;
  }
  if (properties & vanderfast::kAtomEnergies) {
    output.node_energy = std::move(native.atom_energies);
    for (double& value : output.node_energy) value *= kHartree;
  }
}

}  // namespace turbomace::dispersion_detail
