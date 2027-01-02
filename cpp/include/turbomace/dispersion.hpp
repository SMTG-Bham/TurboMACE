#pragma once
// Optional CUDA dispersion component. Public units match the MACE engine.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "turbomace/dispersion_result.hpp"

namespace turbomace {


class DispersionContext {
 public:
  // single_pairs: D3 and D2 without a neighbour list take the terms of a pair in fp32 and add them up in fp64.
  DispersionContext(std::vector<std::int32_t> numbers, std::string model,
                    std::map<std::string, double> parameters, int device,
                    double skin_angstrom, double charge, std::string ewald,
                    std::vector<std::int32_t> indices = {}, bool single_pairs = false);
  ~DispersionContext();
  DispersionContext(const DispersionContext&) = delete;
  DispersionContext& operator=(const DispersionContext&) = delete;

  // Resident float64 arrays in original/global atom order. The constructor's
  // indices select atoms and output slots; energy and virial point to this
  // system's scalar and 3x3 tensor. Other output pointers may be null. Charges
  // are always assigned; accumulate controls energy, forces, virial and nodes.
  // Cell [3,3] and pbc [3] are host metadata. Buffers must remain alive until
  // stream completes. Calls on different streams safely reuse this context's
  // workspace. Writes to shared output arrays must be ordered by the caller.
  void compute_ptr(std::uintptr_t positions_A, const double* cell_A, const bool* pbc,
                   std::uintptr_t energy_eV, std::uintptr_t forces_eVA,
                   std::uintptr_t virial_eV, std::uintptr_t node_energy_eV,
                   std::uintptr_t charges, std::uintptr_t stream, bool accumulate);

  // Synchronous host baseline, in local/context atom order (ignores indices).
  DispersionResult evaluate(const double* positions_A, const double* cell_A, const bool* pbc,
                            bool forces, bool virial, bool node_energy);

  std::map<std::string, std::int64_t> stats() const;
  void set_charge(double charge);
  // D3 and D2 only. Share the evaluations with other processes that hold the same positions: this one gives the results of
  // ``atoms`` (their places in ``numbers``) and their part of the energy and the virial. ``sum`` adds an array on the
  // device up over the processes (address, length, whether of floats). Without it the context evaluates all atoms again.
  void share(const std::vector<std::int32_t>& atoms, std::function<void(std::uintptr_t, std::size_t, bool)> sum);
  // Rebuild neighbors on the next evaluation, retaining skin and capacity.
  void invalidate_neighbors();
  std::size_t size() const noexcept;
  int device() const noexcept;
  std::int64_t max_index() const noexcept;  // -1 for an empty context

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace turbomace
