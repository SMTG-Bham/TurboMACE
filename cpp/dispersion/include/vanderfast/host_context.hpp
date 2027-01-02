// Host (CPU) evaluation of D3(BJ), D4/EEQ and ATM in float64 with OpenMP.
//
// The same model, cutoffs and neighbour-reuse rule as the CUDA contexts; the
// device kernels' owner-row formulations are evaluated on the host, with
// each ATM triangle visited once at its canonical anchor. No CUDA is needed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "vanderfast/context.hpp"
#include "vanderfast/d4_context.hpp"
#include "vanderfast/d4_parameters.hpp"
#include "vanderfast/parameters.hpp"

namespace vanderfast {

// Host-only evaluation paths. The defaults are the fast paths; the other values keep the previous
// code for A/B (TM_ATM_SIMD, TM_C6_CACHE_MB and TM_EEQ_MINRES in the TurboMACE adapter).
struct HostOptions {
  // ATM triangles in the vector kernel; false: the scalar triangle loop.
  bool atm_simd = true;
  // The vector kernel: 3 the loop over sorted columns of atoms (src/host/host_triangles.hpp), or over a neighbour list
  // 2 the rescheduled kernel and 1 the plain one (A/B; TM_ATM_SIMD). On one thread the last two give the same energies,
  // virials and atomic energies bit for bit, and forces to about 1e-15 of the largest.
  int atm_kernel = 3;
  // Kernel 3 with the terms of the triangles in single precision and their sums in double (TM_ATM_FP32).
  bool single_triangles = false;
  // Largest per-atom-pair C6 table of the vector ATM kernel in bytes (8 n^2 for energies, 24 n^2 with
  // derivatives); a larger system, or 0, forms each triangle's C6 from the reference weights.
  std::size_t c6_cache_bytes = kDefaultC6CacheBytes;
  // D4: from this atom count the charge equations are solved by MINRES on a packed symmetric matrix
  // (about 4 n^2 bytes) instead of a factorisation; 0: always a factorisation.
  // EeqOptions::solver overrides it (Direct: always a factorisation, Iterative: always MINRES).
  std::size_t minres_min_atoms = default_minres_atoms();
  // D4: the factorisation is a Cholesky one in packed rows (about 4 n^2 bytes, src/host/host_cholesky.hpp), and the dense
  // LU (8 (n + 1)^2 bytes) takes over where the matrix is not positive definite; false: always the LU (A/B;
  // TM_EEQ_CHOLESKY).
  bool cholesky = true;
  // D4: the pair sums of the charge equations for whole vectors of pairs (src/host/host_charge_sums.hpp) instead of for
  // one pair after the other (A/B; TM_EEQ_VECTORS).
  bool charge_sums = true;

  // D3 with rational damping: the pair term and the coordination numbers as sums over atom pairs and periodic images
  // (src/host/host_image_sums.hpp) instead of over neighbour lists, while their tables stay small.
  bool image_sums = true;
  // D2, D3 and D4: the pair term and the coordination numbers over sorted columns of atoms
  // (src/host/host_columns.hpp) instead of over neighbour lists, where the sums over images do not apply.
  bool columns = true;

  static constexpr std::size_t kDefaultC6CacheBytes = std::size_t{256} << 20;
  // The factorisation does more arithmetic per byte of the matrix, so that wider vectors take it further.
  static std::size_t default_minres_atoms();
};

// What the host paths of the last evaluation did (diagnostics; see EeqInfo for the charge solver).
struct HostPathInfo {
  bool atm_simd = false;
  bool atm_single = false;         // with the terms in single precision
  int atm_kernel = 0;              // 0: the scalar loop, else HostOptions::atm_kernel
  std::size_t c6_cache_bytes = 0;  // 0: no table was used
  std::size_t images = 0;          // lattice translations of the sums over images; 0: they were not used
  std::size_t columns = 0;         // columns of the sums without a list; 0: they were not used
};

class D3HostContext {
 public:
  D3HostContext(const std::int32_t* numbers, std::size_t n_atoms, const D3Parameters& parameters,
                double skin = 0.0,
                std::shared_ptr<const ReferenceData> reference = ReferenceData::embedded(),
                const HostOptions& host = {});
  ~D3HostContext();
  D3HostContext(const D3HostContext&) = delete;
  D3HostContext& operator=(const D3HostContext&) = delete;

  // Geometry positions in bohr; outputs in hartree (gradient +dE/dx, virial dE/dstrain).
  HostResult evaluate(const Geometry& geometry, unsigned properties);
  void invalidate_neighbors() noexcept;
  std::size_t n_atoms() const noexcept;
  ContextStats stats() const;
  HostPathInfo path_info() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class D4HostContext {
 public:
  D4HostContext(const std::int32_t* numbers, std::size_t n_atoms, const D4Parameters& parameters,
                double skin = 0.0, double total_charge = 0.0, const EeqOptions& eeq = {},
                std::shared_ptr<const D4ReferenceData> reference = D4ReferenceData::embedded(),
                const HostOptions& host = {});
  ~D4HostContext();
  D4HostContext(const D4HostContext&) = delete;
  D4HostContext& operator=(const D4HostContext&) = delete;

  // Any periodic flag makes the EEQ Ewald sum periodic in all three directions (as dftd4);
  // the coordination, pair and three-body sums keep the flags (TurboMACE).
  D4Result evaluate(const Geometry& geometry, unsigned properties);
  void set_charge(double total_charge);
  void invalidate_neighbors() noexcept;
  std::size_t n_atoms() const noexcept;
  ContextStats stats() const;
  HostPathInfo path_info() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Testing hook: the vector cube root of the ATM kernel, ``n`` values (whole vectors, then a padded one).
void host_testing_cbrt(const double* x, double* out, std::size_t n);

}  // namespace vanderfast
