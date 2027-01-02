// The D3 and D2 pair terms and the coordination numbers from sorted columns of atoms, without a neighbour list.
//
// The cross-section of the box along its longest direction w is divided into columns. In each, the atoms of one species
// are stored in the order of w, with enough periodic copies that the sites within a cutoff of any atom are one run of
// each column. An atom finds these runs from the geometry alone: the distance to a column's cross-section leaves a
// chord of the sphere along w. The loops then go over neighbouring memory, a whole vector of sites at a time, and every
// constant of a pair of species is the same for a whole run.
//
// Every atom sums over all of its sites, so a pair is evaluated once from each end and no thread writes another atom's
// results: they are the same bits for any number of threads. The columns are made anew in every evaluation, in far less
// time than the sums take. A neighbour list out to 32 angstrom holds some 14,000 sites of 16 bytes for each atom of
// water, and reading it takes longer than the terms.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../core/lattice.hpp"
#include "../core/pair_constants.hpp"
#include "host_image_sums.hpp"

namespace vanderfast {

struct ColumnSumParameters {
  const PairConstants* pair;  // [S * S]
  int n_species;
  double s6, s8;
  double cn_cutoff2, disp2_cutoff2;
  int damping;  // as Model::damping: 0 rational, 1 zero, 2 DFT-D2, 3 modified zero
  double alpha6, alpha8, steep;
};

// The coordination numbers of D4, sums of erfc(7.5 (r / rc - 1)) / 2 out to two cutoffs: one weighted with
// PairConstants::aux, and the plain one of the charge model.
struct ErfCountParameters {
  const PairConstants* pair;  // [S * S]
  int n_species;
  double cn_cutoff2, raw_cutoff2;
};

// The atoms sorted into columns, a grid of them for each species.
class AtomColumns {
 public:
  // Sites of a column for an atom at (x, y, z), moved by a lattice vector so that they are one run.
  struct Run {
    std::int64_t first, last;
    double x, y, z;
    std::int64_t column, row;  // of the grid, and of the search: the columns of a row lie next to each other
  };
  struct Atom {
    double x[3];   // in the box, rounded so that differences of sites are exact
    double u, v;   // its fractions along the two other directions
    double along;  // its position along w, in [0, length)
  };
  // The columns of one species.
  struct Grid {
    int nu = 1, nv = 1;
    std::int64_t atoms = 0;
    std::vector<std::int32_t> atom;    // in the order of the columns
    std::vector<std::int64_t> column;  // [nu nv + 1] the first of its atoms
    std::vector<std::int64_t> start;   // [copies atoms + nu nv] the first site of each bin of a column, see sort()
    std::vector<double> x, y, z;       // [copies atoms] and room for a vector at the end
    std::vector<std::int64_t> bin;     // of the atoms, for the sort
  };

  // Sort the atoms at the positions ``x`` (bohr) for sums out to ``cutoff``. False if the cell is too thin for it.
  bool prepare(const Lattice& lattice, const double* x, const std::vector<int>& species, int n_species, double cutoff);

  // The sites of ``g`` within ``reach`` of an atom, and a few beyond.
  void find_runs(const Atom& a, const Grid& g, double reach, std::vector<Run>& runs) const;
  // out[site] = values[stride * atom of the site], for all sites of ``g``.
  void spread(const Grid& g, const double* values, std::size_t stride, double* out) const;

  const std::vector<Grid>& grids() const noexcept { return grid_; }  // by species
  const std::vector<std::int32_t>& order() const noexcept { return order_; }  // the atoms of all grids
  const Atom& atom(std::size_t i) const { return atom_[i]; }
  int species(std::size_t i) const { return species_[i]; }
  std::int64_t place(std::size_t i) const { return place_[i]; }  // of atom i in Grid::atom of its species
  std::size_t atoms() const noexcept { return species_.size(); }
  std::int64_t copies() const noexcept { return copies_; }
  std::size_t sites(const Grid& g) const noexcept { return static_cast<std::size_t>(g.atoms * copies_); }
  std::size_t columns() const noexcept { return columns_; }
  double volume() const noexcept { return edge_u_[0] * edge_v_[1] * length_; }

 private:
  void sort(Grid& g, const std::vector<std::int32_t>& members, double width);
  double rounded(double x) const noexcept { return (x + rounding_) - rounding_; }

  std::vector<Grid> grid_;
  std::vector<Atom> atom_;
  std::vector<std::int32_t> order_, species_, place_;
  std::array<double, 9> box_{};  // rows u, v and w
  std::array<bool, 3> periodic_{};
  double length_ = 1.0;                    // of w
  double edge_u_[2]{}, edge_v_[2]{};       // u and v seen along w, in a frame where u is (edge_u_[0], 0)
  double along_u_ = 0.0, along_v_ = 0.0;   // what u and v extend along w
  double rounding_ = 0.0;
  std::int64_t copies_ = 1, before_ = 0;   // periodic copies of every column, and those below the box
  std::size_t columns_ = 0;
};

// The sums over the pairs of ``columns``, which have been prepared for both cutoffs.
class HostColumnSums {
 public:
  // Coordination numbers. True if two distinct sites coincide.
  bool count(const AtomColumns& columns, const ColumnSumParameters& p, double* cn);
  // Add the pair term to the energy [N], dE/dCN [N], dE/dq [N] (if the weights have derivatives with the charges), the
  // gradient [3 N] and the virial [6 N] (xx yy zz yz xz xy, each over all atoms). True if two distinct sites coincide.
  bool add_pair_term(const AtomColumns& columns, const ColumnSumParameters& p, const ContractedWeights& c,
                     bool derivatives, bool virial, double* energy, double* dedcn, double* dedq, double* gradient,
                     double* tensors);
  // Add the gradient and virial that dE/dCN gives through the coordination numbers.
  void add_counting_term(const AtomColumns& columns, const ColumnSumParameters& p, const double* dedcn, bool virial,
                         double* gradient, double* tensors);

  // The same for the coordination numbers of D4. The columns need to be prepared for erf_reach() only, where the
  // counting function vanishes.
  static double erf_reach(const ErfCountParameters& p);
  bool count_erf(const AtomColumns& columns, const ErfCountParameters& p, double* cn, double* raw);
  void add_erf_counting_term(const AtomColumns& columns, const ErfCountParameters& p, const double* dedcn,
                             const double* dedraw, bool virial, double* gradient, double* tensors);

 private:
  std::vector<std::vector<double>> value_;  // of the sites of each species, one array after the other
};

}  // namespace vanderfast
