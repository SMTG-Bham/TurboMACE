#pragma once
// Setup shared by the host and CUDA FourierD3 contexts (#551).

#include <array>
#include <cstdint>
#include <vector>

#include "fd3_math.hpp"
#include "turbomace/fourier_d3.hpp"

namespace turbomace::fd3 {

struct SystemTables {
  FourierD3Setup setup;
  std::vector<int> species;     // per atom, index into setup.elements
  std::vector<PairConst> pairs;  // [S][S]
  std::vector<double> phi0;      // [S], phi_XX(0)
  double min_cutoff = 0.0;       // Angstrom: twice the largest D3-scaled covalent radius
};

SystemTables make_tables(const std::vector<std::int32_t>& numbers, const FourierD3Options& options);
void set_decomposition(SystemTables& tables, const std::vector<double>& lam, const std::vector<double>& v);
// Throws for a cell that is not fully periodic and nonsingular; inv is the inverse of the cell (rows = vectors).
void check_cell(const double* cell, const bool* pbc, double* inv, double* det);
void check_cutoff(const SystemTables& tables, double cn_cutoff);

struct BinLayout {
  int nb[3];     // bins per axis
  int range[3];  // bins searched on either side
};
BinLayout bin_layout(const double* inv, double cutoff, std::size_t n_atoms);

// 1 / |b(m)|^2 of the Euler exponential spline per axis (smooth PME).
std::array<std::vector<double>, 3> euler_moduli(const std::array<int, 3>& mesh, int order);

}  // namespace turbomace::fd3
