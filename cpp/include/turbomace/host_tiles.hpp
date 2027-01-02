#pragma once
// Host tiles of one large structure (python/turbomace/_host_tiling.py): the cell is cut into boxes of whole grid cells,
// and the model evaluates one box at a time as an open graph of its atoms and their halo. Everything here runs on the
// host and reads or writes the caller's arrays; only the rows of one host tile ever go to the device.
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace turbomace {

class HostTiles {
 public:
  // The atoms of `positions` [n, 3] sorted into a grid of cells at least `width` wide between parallel faces. `lattice`
  // holds three independent row vectors; an axis that is not periodic spans the atoms instead of the vector. Atoms may
  // lie outside the cell. `layers` message-passing layers of cutoff `cutoff` give the halo: shell k (1 to layers)
  // holds the atoms up to k cutoffs away from the box, counted in whole cells. Positions are not kept: pass the same
  // array to gather.
  HostTiles(int64_t n, const double* positions, const double* lattice, const std::array<bool, 3>& periodic, double width,
            double cutoff, int layers);

  // Cut the grid into boxes so that no box with its halo holds more than `max_rows` atoms. Returns false when a box of
  // one cell still holds more; the boxes are then as small as they get.
  bool cut(int64_t max_rows);

  int64_t size() const { return int64_t(boxes_.size()); }
  // atoms of host tile b by shell, cumulative: [0] its own atoms, [k] with shells 1 to k
  const std::vector<int64_t>& rows(int64_t b) const { return boxes_.at(size_t(b)).rows; }
  int64_t max_rows() const;    // over the host tiles
  int64_t total_rows() const;  // sum over the host tiles (the work with the halos)
  const std::array<int64_t, 3>& cells() const { return dim_; }

  // Rows of host tile b, its own atoms first and then shell by shell: positions with their periodic image applied
  // [rows, 3], species, and the atom each row copies. `positions` and `species` are the arrays of all atoms.
  void gather(int64_t b, const double* positions, const int32_t* species, double* out_positions, int32_t* out_species,
              int64_t* out_atoms) const;
  // forces[atoms[i]] += rows[i]. An atom that appears in a host tile more than once (a cell shorter than the tile with
  // its halo) is added in row order, so the sums do not depend on the number of threads.
  void scatter(int64_t b, const int64_t* atoms, const double* rows, double* forces) const;

  int64_t bytes() const;  // held by this object

 private:
  struct Box {
    std::array<int64_t, 3> lo, hi;  // cells [lo, hi)
    std::vector<int64_t> rows;      // cumulative by shell
    bool repeats = false;           // an atom can appear in more than one row
  };
  struct Piece {
    int64_t cell;  // grid cell
    int64_t row;   // its first row in the host tile
    std::array<int32_t, 3> image;
  };
  void measure(Box& box) const;
  void pieces(const Box& box, std::vector<Piece>& out) const;
  template <class Key> void sort(const double* positions, int64_t nc, int threads);
  template <class F> void visit(const Box& box, F&& f) const;
  int64_t cell_of(const double* r, std::array<int32_t, 3>& image) const;

  int64_t n_ = 0;
  int layers_ = 0;
  std::array<double, 9> lattice_{}, inverse_{};
  std::array<bool, 3> periodic_{};
  std::array<double, 3> lo_{}, span_{};           // fractional start and length of the grid along each axis
  std::array<int64_t, 3> dim_{};                  // cells
  std::vector<std::array<int64_t, 3>> reach_;     // cells of shells 1 to k along each axis
  std::vector<int64_t> start_;                    // first entry of each cell in order_
  std::unique_ptr<uint32_t[]> order_;             // atoms by cell (low 32 bits)
  std::vector<uint8_t> order_hi_;                 // and the bits above, from 2^32 atoms
  std::vector<Box> boxes_;
  int64_t atom(int64_t i) const {
    return int64_t(order_[size_t(i)]) | (order_hi_.empty() ? 0 : int64_t(order_hi_[size_t(i)]) << 32);
  }
};

}  // namespace turbomace
