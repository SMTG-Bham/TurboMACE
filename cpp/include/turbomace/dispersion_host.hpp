#pragma once
// Host (CPU) D3/D4 dispersion component; built without CUDA. Public units match the MACE engine.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "turbomace/dispersion_result.hpp"

namespace turbomace {

class HostDispersionContext {
 public:
  HostDispersionContext(std::vector<std::int32_t> numbers, std::string model,
                        std::map<std::string, double> parameters, double skin_angstrom, double charge,
                        std::string ewald, std::vector<std::int32_t> indices = {});
  ~HostDispersionContext();
  HostDispersionContext(const HostDispersionContext&) = delete;
  HostDispersionContext& operator=(const HostDispersionContext&) = delete;

  // Host float64 arrays in original/global atom order, as the CUDA context's
  // compute_ptr: indices select atoms and output slots; energy and virial point
  // to this system's scalar and 3x3 tensor; other outputs may be null. Charges
  // are always assigned; accumulate controls energy, forces, virial and nodes.
  void compute(const double* positions_A, const double* cell_A, const bool* pbc, double* energy_eV,
               double* forces_eVA, double* virial_eV, double* node_energy_eV, double* charges,
               bool accumulate);

  // In local/context atom order (ignores indices).
  DispersionResult evaluate(const double* positions_A, const double* cell_A, const bool* pbc,
                            bool forces, bool virial, bool node_energy);

  std::map<std::string, std::int64_t> stats() const;
  void set_charge(double charge);
  void invalidate_neighbors();
  std::size_t size() const noexcept;
  std::int64_t max_index() const noexcept;  // -1 for an empty context

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace turbomace
