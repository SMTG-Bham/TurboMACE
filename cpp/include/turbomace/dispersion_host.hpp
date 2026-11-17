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

// D3 reference tables of the given unique elements (bohr, hartree bohr^6), for device ports
// that evaluate D3 themselves (the Gaudi backend). ``cnref`` is [S, max_ref] and ``c6`` is
// [S, S, max_ref, max_ref] with c6[s][t][a][b] the C6 of reference a of element s with reference
// b of element t; unused references are zero.
struct D3Tables {
  int max_ref = 0;
  double k_cn = 0;  // steepness of the coordination-number counting function
  std::vector<std::int32_t> nref;
  std::vector<double> rcov, r4r2, cnref, c6;
};
D3Tables d3_reference_tables(const std::vector<std::int32_t>& numbers);

}  // namespace turbomace
