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

class D3HostContext {
 public:
  D3HostContext(const std::int32_t* numbers, std::size_t n_atoms, const D3Parameters& parameters,
                double skin = 0.0,
                std::shared_ptr<const ReferenceData> reference = ReferenceData::embedded());
  ~D3HostContext();
  D3HostContext(const D3HostContext&) = delete;
  D3HostContext& operator=(const D3HostContext&) = delete;

  // Geometry positions in bohr; outputs in hartree (gradient +dE/dx, virial dE/dstrain).
  HostResult evaluate(const Geometry& geometry, unsigned properties);
  void invalidate_neighbors() noexcept;
  std::size_t n_atoms() const noexcept;
  ContextStats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class D4HostContext {
 public:
  D4HostContext(const std::int32_t* numbers, std::size_t n_atoms, const D4Parameters& parameters,
                double skin = 0.0, double total_charge = 0.0, const EeqOptions& eeq = {},
                std::shared_ptr<const D4ReferenceData> reference = D4ReferenceData::embedded());
  ~D4HostContext();
  D4HostContext(const D4HostContext&) = delete;
  D4HostContext& operator=(const D4HostContext&) = delete;

  // Any periodic flag makes the system fully periodic over the cell, as in dftd4.
  D4Result evaluate(const Geometry& geometry, unsigned properties);
  void set_charge(double total_charge);
  void invalidate_neighbors() noexcept;
  std::size_t n_atoms() const noexcept;
  ContextStats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vanderfast
