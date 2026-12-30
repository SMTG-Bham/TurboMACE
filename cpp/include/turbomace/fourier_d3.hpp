#pragma once
// Native FourierD3: the reciprocal-space D3(BJ) of V. Valeeva et al., arXiv:2607.15103, for fully periodic
// cells. The torch class turbomace.FourierD3 (python/turbomace/fourier_d3.py) is the reference this code matches;
// the formulas are those of its module docstring. Mesh (smooth particle mesh) summation only.
//
// Units at the interface match the dispersion contexts: positions and cells in Angstrom, energies in eV, forces in
// eV/Angstrom, the virial dE/dstrain (symmetrised) in eV. Parameters s6, s8, a1 (dimensionless) and a2 (bohr).

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace turbomace {

struct FourierD3Options {
  double s6 = 0.0, s8 = 0.0, a1 = 0.0, a2 = 0.0;
  double cn_cutoff = 6.0;          // Angstrom
  std::array<int, 3> mesh{0, 0, 0};  // all zero: from mesh_spacing, or the default (fourier_d3_mesh)
  double mesh_spacing = 0.0;       // Angstrom; 0: none
  int order = 6;                   // B-spline order (even, 4..12)
  double rank_tol = 1e-4;
  int max_rank = 0;                // 0: no cap
};

// The low-rank C6 factors of a set of elements and their D3 reference tables (atomic units).
struct FourierD3Setup {
  std::vector<std::int32_t> elements;  // ascending, unique atomic numbers
  int species = 0, rank = 0;
  std::vector<double> lam;     // [rank]
  std::vector<double> v;       // [species][7][rank], zero beyond an element's references
  std::vector<std::int32_t> nref;  // [species]
  std::vector<double> ref_cn;  // [species][7]
  std::vector<double> rcov;    // [species], D3-scaled covalent radii (bohr)
  std::vector<double> r4r2;    // [species]
  double rank_error = 0.0;
};

// Tables and decomposition (symmetric Jacobi eigensolver; eigenvalues ordered by decreasing magnitude; the smallest
// rank whose largest relative error over the nonzero reference C6 is within rank_tol, at most max_rank when > 0).
FourierD3Setup fourier_d3_setup(const std::vector<std::int32_t>& elements, double rank_tol, int max_rank);

// The mesh FourierD3 uses for n_atoms in the cell (rows are lattice vectors, Angstrom). Default: the paper's Table 1 by
// atom count, with more points along a vector where that spaces them by more than 0.8 Angstrom.
// start_cell_A (optional): the cell a run started from. The default mesh is then that cell's, so the energy has no
// steps as the cell changes. A vector that grows until its points are more than 1 Angstrom apart gets a quarter more.
std::array<int, 3> fourier_d3_mesh(const FourierD3Options& options, std::size_t n_atoms, const double* cell_A,
                                   const double* start_cell_A = nullptr);

// The cell a run started from, for fourier_d3_mesh: unset for single evaluations.
class FourierD3StartCell {
 public:
  void set(const double* cell_A);  // null: unset
  const double* get() const noexcept { return set_ ? cell_.data() : nullptr; }

 private:
  std::array<double, 9> cell_{};
  bool set_ = false;
};

// Validates options (throws std::invalid_argument).
void fourier_d3_check_options(const FourierD3Options& options);

// Host (OpenMP, float64) context of one system. ``numbers`` are the system's atomic numbers; ``indices`` (optional)
// select its atoms and force/node-energy slots in global arrays, as for HostDispersionContext.
class HostFourierD3Context {
 public:
  HostFourierD3Context(std::vector<std::int32_t> numbers, FourierD3Options options,
                       std::vector<std::int32_t> indices = {});
  ~HostFourierD3Context();
  HostFourierD3Context(const HostFourierD3Context&) = delete;
  HostFourierD3Context& operator=(const HostFourierD3Context&) = delete;

  // Host float64 arrays; energy and virial point to this system's scalar and 3x3 tensor, other outputs may be null.
  // accumulate adds to the outputs, else they are assigned. Throws std::invalid_argument for a cell that is not fully
  // periodic and nonsingular, or a coordination cutoff at or below the largest scaled pair radius.
  void compute(const double* positions_A, const double* cell_A, const bool* pbc, double* energy_eV,
               double* forces_eVA, double* virial_eV, double* node_energy_eV, bool accumulate);
  // The start cell of the run that the next calls belong to (fourier_d3_mesh), or null.
  void set_start_cell(const double* cell_A);

  // Replace the decomposition (lam [rank], v [species][7][rank]): testing hook for parity with another eigensolver.
  void set_decomposition(const std::vector<double>& lam, const std::vector<double>& v);
  // Diagnostics of the last call: mesh0..2, order, rank, rank_error, cn_edges, table_builds, and stage times (s).
  std::map<std::string, double> info() const;
  std::size_t size() const noexcept;
  std::int64_t max_index() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// CUDA context (built with the CUDA backend): positions and outputs are device pointers in global atom order, the
// cell and pbc host metadata; the work is queued on ``stream`` (no host synchronisation).
class CudaFourierD3Context {
 public:
  CudaFourierD3Context(std::vector<std::int32_t> numbers, FourierD3Options options, int device,
                       std::vector<std::int32_t> indices = {});
  ~CudaFourierD3Context();
  CudaFourierD3Context(const CudaFourierD3Context&) = delete;
  CudaFourierD3Context& operator=(const CudaFourierD3Context&) = delete;

  void compute_ptr(std::uintptr_t positions_A, const double* cell_A, const bool* pbc, std::uintptr_t energy_eV,
                   std::uintptr_t forces_eVA, std::uintptr_t virial_eV, std::uintptr_t node_energy_eV,
                   std::uintptr_t stream, bool accumulate);
  void set_start_cell(const double* cell_A);  // as HostFourierD3Context
  void set_decomposition(const std::vector<double>& lam, const std::vector<double>& v);
  std::map<std::string, double> info() const;  // synchronises the context's last stream for cn_edges
  std::size_t size() const noexcept;
  std::int64_t max_index() const noexcept;
  int device() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Testing hook: the CPU FFT of this component against a reference: forward real-to-complex 3D transform of the real
// array [n0][n1][n2] into [n0][n1][n2/2+1] complex (interleaved), and back (unnormalised).
void fourier_d3_testing_rfft3(const int* dims, const double* in, double* out_complex);
void fourier_d3_testing_irfft3(const int* dims, const double* in_complex, double* out);

}  // namespace turbomace
