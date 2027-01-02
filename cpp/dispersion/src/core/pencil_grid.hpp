// The grid of the D3 sums that keep no neighbour list (src/common/pencils.hpp).
#pragma once

#include <cstddef>

#include "lattice.hpp"

namespace vanderfast {

struct PencilGrid;  // src/common/pencils.hpp, of which HIP builds have a copy for their kernels

// ``lo`` and ``hi``: the least and the greatest fraction of an atom along each vector of ``lattice.basis``. ``cutoff``
// is the longest. False if the cell is too thin for the cutoff, so that the sites would be in too many boxes.
bool make_pencil_grid(const Lattice& lattice, const double* lo, const double* hi, std::size_t n_atoms, double cutoff,
                      PencilGrid& grid);

}  // namespace vanderfast
