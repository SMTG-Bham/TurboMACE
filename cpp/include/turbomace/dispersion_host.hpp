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
  // single_triangles: the three-body term takes the terms of a triangle in fp32 and adds them up in fp64, unless
  // TM_ATM_FP32 is set.
  HostDispersionContext(std::vector<std::int32_t> numbers, std::string model,
                        std::map<std::string, double> parameters, double skin_angstrom, double charge,
                        std::string ewald, std::vector<std::int32_t> indices = {}, bool single_triangles = false);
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
  // Diagnostics of the last evaluation: the ATM path (atm_simd, atm_kernel: 0 the scalar loop, 1 the
  // plain vector kernel, 2 the rescheduled one, 3 the one over sorted columns; atm_single: that one in fp32; c6_cache_bytes, atm_candidates, atm_accepted, atm_c6_skipped)
  // and, for D4, the charge solver (eeq_minres, eeq_iterations,
  // eeq_adjoint_iterations, eeq_restarts, eeq_backward_error, eeq_matrix_bytes). Empty before the first one.
  std::map<std::string, double> info() const;
  void set_charge(double charge);
  void invalidate_neighbors();
  std::size_t size() const noexcept;
  std::int64_t max_index() const noexcept;  // -1 for an empty context

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The embedded D3 reference tables of the elements ``numbers``, in atomic units: reference counts, reference
// coordination numbers [S x 7], D3-scaled covalent radii (bohr), r4r2 (Q_Z) and the reference C6 [S x S x 7 x 7]
// (zero beyond the references of an element). Used by the reciprocal-space FourierD3.
struct D3ReferenceTables {
  std::vector<std::int32_t> nref;
  std::vector<double> ref_cn, rcov, r4r2, c6;
};
D3ReferenceTables host_d3_reference_tables(const std::vector<std::int32_t>& numbers);

// Testing hook: the vector cube root of the host ATM kernel on ``n`` values.
void host_dispersion_testing_cbrt(const double* x, double* out, std::size_t n);

// The host paths a context created now would take, from the environment: atm_simd and atm_kernel
// (TM_ATM_SIMD), c6_cache_bytes (TM_C6_CACHE_MB) and minres_atoms (TM_EEQ_MINRES). Throws std::invalid_argument for a
// value that is not a whole nonnegative number.
std::map<std::string, double> host_dispersion_options();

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
