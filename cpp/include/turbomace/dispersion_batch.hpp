#pragma once
// D3 with rational damping for all systems of a batch in one set of CUDA kernels. Public units match the MACE engine.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace turbomace {

// The pair term and the coordination numbers are sums over atom pairs and lattice translations, without neighbour
// lists: see cpp/dispersion/batch.cu. No call waits for the device.
class DispersionBatch {
 public:
  // Largest system: the work per atom grows with the system, unlike that without these sums. The smaller limit holds
  // where the sums of every pair are stored.
  static constexpr std::int64_t kMaxAtoms = 2048, kMaxTileAtoms = 4000;

  // ``system`` gives the system of each atom, in [0, n_systems). ``parameters`` and ``single_pairs`` as for
  // DispersionContext; only pairs in tiles are ever taken in fp32.
  DispersionBatch(const std::vector<std::int32_t>& numbers, const std::vector<std::int32_t>& system,
                  std::int64_t n_systems, const std::map<std::string, double>& parameters, int device,
                  bool single_pairs = false);
  ~DispersionBatch();
  DispersionBatch(const DispersionBatch&) = delete;
  DispersionBatch& operator=(const DispersionBatch&) = delete;

  // The largest system of a batch whose smallest has ``smallest`` atoms.
  static std::int64_t max_atoms(std::int64_t smallest);

  // Whether these parameters have the form the sums take: rational damping without the three-body term.
  static bool supports(const std::map<std::string, double>& parameters);

  // Take the cells [S, 3, 3] and periodic directions [S, 3] of the next calls (host arrays). False if a system is too
  // large or its cell too thin for the sums; the batch is then unchanged on the device and needs DispersionContexts.
  bool set_cells(const double* cells_A, const bool* pbc);

  // Add energy [S], forces [N, 3], virial [S, 3, 3] and atomic energies [N] to resident float64 arrays in the order of
  // the constructor's atoms and systems. All but the energy may be null. An earlier call that met coincident sites
  // or positions that are not finite raises here, or in check().
  void compute_ptr(std::uintptr_t positions_A, std::uintptr_t energy_eV, std::uintptr_t forces_eVA,
                   std::uintptr_t virial_eV, std::uintptr_t node_energy_eV, std::uintptr_t stream);

  // Wait for the last call and raise if it met coincident sites or positions that are not finite.
  void check();

  std::map<std::string, std::int64_t> stats() const;
  std::int64_t size() const noexcept;
  std::int64_t systems() const noexcept;
  int device() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace turbomace
