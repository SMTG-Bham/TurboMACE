// The Coulomb sums of D4's charge model (EEQ) over all pairs of atoms, for the matrix of the charge equations and for
// the gradient of the energy through the charges.
//
// Two atoms interact by the sum of (erf(gam r) - erf(alpha r)) / r over the distances r between their images, where gam
// follows from the widths of their charges and alpha is the Ewald parameter, and by a sum over reciprocal vectors.
// erf(x) / x is a smooth function of x^2, so both terms come from one table of polynomials in the squared distance,
// without an error function or an exponential, and whole vectors of pairs take the lattice translations one after the
// other. The reciprocal sum of a pair is a product of factors of its atoms. The gradient needs only the sums of these
// factors over all atoms.
//
// The terms are those of the loop over one pair at a time (FastEwald in host_context.cpp), so results agree to
// rounding. Tiles of two blocks of atoms have sums of their own, which are added in a fixed order: the results do not
// depend on the number of threads.
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <vector>

#include "../core/ewald.hpp"

namespace vanderfast {

class HostChargeSums {
 public:
  // ``setup``: null for a molecule. ``rad``: the widths of the charges of each species.
  void build(const EwaldSetup* setup, const std::array<double, 9>& cell, const std::vector<double>& rad);

  // Positions of the atoms [3 n] in bohr, folded into the cell if it is periodic, and their species.
  void prepare(const double* x, const std::vector<int>& species);

  // Calls row(i, j, values, count) for runs j .. j + count - 1 < i that hold each pair once, from several threads.
  using Row = std::function<void(std::size_t, std::size_t, const double*, std::size_t)>;
  void matrix(const Row& row) const;

  // Adds the gradient [3 n] and the virial (xx yy zz yz xz xy) of -sum_{a > b} (nu_a q_b + nu_b q_a) A_ab.
  void reverse(const double* q, const double* nu, double* gradient, double virial[6]);

 private:
  struct Tile;
  template <bool Deriv>
  void real(std::size_t row_block, std::size_t column_block, const double* q, const double* nu, Tile& tile) const;
  template <bool Deriv, bool Periodic>
  void flush(Tile& tile) const;
  void reciprocal(std::size_t row_block, std::size_t column_block, double* out) const;
  void reciprocal_reverse(const double* q, const double* nu, double* gradient, double virial[6]) const;
  std::size_t blocks() const { return (n_ + block_ - 1) / block_; }

  bool periodic_ = false;
  double alpha_ = 0.0, limit_ = 0.0;
  std::size_t n_species_ = 0, n_ = 0, block_ = 0;
  std::vector<double> gamma_;      // [S * S]
  std::vector<double> trans_;      // [T * 4] x, y, z and length, sorted by length
  std::vector<double> nearest_;    // [27 * 4] the translations that fold a pair: x, y, z and |t|^2
  double tie_ = 0.0;               // pairs are averaged over images whose squared distances differ by less; or -1
  std::array<double, 9> cell_{}, back_{};  // rows; rows of 2 pi times the transposed inverse
  std::vector<double> recip_;      // [G * 10] x, y, z, twice the weight, twice the strain terms (xx yy zz yz xz xy)
  std::vector<std::array<int, 3>> steps_;  // the reciprocal vectors in units of ``back_``
  int largest_step_ = 0;

  std::vector<int> species_;
  std::vector<double> sites_;    // [6][n] x, y, z and twice their products with the cell vectors
  std::vector<double> factors_;  // [blocks][2 G][block] cosines and sines of each reciprocal vector
  std::vector<double> tiles_;    // the sums of reverse()
};

}  // namespace vanderfast
