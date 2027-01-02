// The sums over periodic images of the D3 pair term and the coordination numbers, per unordered atom pair, without
// neighbour lists.
//
// The C6 coefficient of a pair i <= j and its CN derivatives do not depend on the image, so with d = x_j + T - x_i
// the geometry enters the energy, forces and virial only through
//   S = sum_T cf(r)              F = sum_T f(r)
//   V = sum_T cf'(r) / r d       G = sum_T f'(r) / r d
//   P = sum_T cf'(r) / r d d^T   Q = sum_T f'(r) / r d d^T
// with cf the counting function (r up to the CN cutoff) and f the rational damping s6 / (r^6 + r0^6) + s8 kappa /
// (r^8 + r0^8) (r up to the pair cutoff). One pass over the pairs gives the coordination numbers from S; with the C6
// coefficients that follow from them, a second pass adds the pair term and forms dE/dCN = g. Only the chain rule
// through the coordination numbers needs a sum per pair again: its force is a sum over j of (g_i + g_j) V, so V is
// kept, while its virial takes the sums of P over j. Compared with loops over directed neighbour rows, each pair of
// sites is visited once instead of twice, in two passes instead of three, the translations are read in order from one
// table (ImageTable), and nothing is rebuilt.
#pragma once

#include <cstddef>
#include <vector>

#include "../core/image_table.hpp"
#include "../core/pair_constants.hpp"

namespace vanderfast {

struct ImageSumParameters {
  const PairConstants* pair;  // [S * S]
  int n_species;
  double s6, s8;
  double cn_cutoff2, disp2_cutoff2;
};

// C6 = U_i^(s_j) . w_j, and its derivatives with the CN of i from dU and with its charge (D4) from dUq: see contract()
// in host_context.cpp.
struct ContractedWeights {
  const double *w, *u, *du;  // [N * pad], [N * S * pad]
  const int* nref;           // [S]
  std::size_t pad;
  const double* duq = nullptr;  // as du
};

class HostImageSums {
 public:
  static constexpr std::size_t kMaxBytes = std::size_t{256} << 20;  // of the vectors V; larger systems use the lists
  // From this number of atoms the sums over columns (HostColumnSums) are faster.
  static std::size_t few_atoms() noexcept;

  // Whether the sums can stand in for the lists of ``n`` atoms in this cell; brings the table of images up to date.
  bool prepare(const Lattice& lattice, std::size_t n, double cn_cutoff, double disp2_cutoff);

  // Coordination numbers at the positions ``x`` (bohr). True if two distinct sites coincide.
  bool count(const double* x, const std::vector<int>& species, const ImageSumParameters& p, bool derivatives,
             bool virial, double* cn);
  // Take the positions of add_pair_term() without counting.
  void place(const double* x, std::size_t n);
  // Add the pair term at the same positions to the energy [N], dE/dCN [N], dE/dq [N] (if the weights have derivatives
  // with the charges), the gradient [3 N] and the virial (xx yy zz yz xz xy).
  void add_pair_term(const std::vector<int>& species, const ImageSumParameters& p, const ContractedWeights& c,
                     bool derivatives, bool virial, double* energy, double* dedcn, double* dedq, double* gradient,
                     double* tensor);
  // Add the gradient and virial that dE/dCN gives through the coordination numbers.
  void add_counting_term(std::size_t n, const double* dedcn, bool virial, double* gradient, double* tensor);

  std::size_t images() const noexcept { return table_.size(); }

 private:
  static std::size_t first(std::size_t j) noexcept { return j * (j + 1) / 2; }

  ImageTable table_;
  std::vector<double> positions_;
  std::vector<double> vectors_;  // V of the pairs i <= j, tile by tile
  std::vector<double> counts_;   // S [N] and P [6 N] of the atoms
  std::vector<double> totals_, tiles_;
};

}  // namespace vanderfast
