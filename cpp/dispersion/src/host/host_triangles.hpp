// The Axilrod-Teller-Muto term of D3 and D4 from sorted columns of atoms, without a neighbour list.
//
// Every triangle is taken once, at the first of its atoms in the order of the columns, the centre. The sites that may
// form triangles with a centre are copied into arrays of their own, species by species and in the order of the columns,
// so that eight neighbouring sites (four without AVX-512) are close to each other. For each of these sites u, the loop
// over the third sites v takes whole vectors of them and goes on with those that have a site within the cutoff from u.
//
// A term of a triangle is a product of factors of its three sides, which are formed once for the two sides from the
// centre. The gradient along a side is a number times its vector. The sums of a site over its triangles are those of
// these numbers, and of the numbers of the third side times the vector of the other site: they stay in the arrays of
// the centre until all of its triangles are done. The virial and the gradient of the centre follow from them.
//
// What a centre adds to the atoms is rounded to whole numbers of a small unit, so the results are the same bits for any
// number of threads.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../core/pair_constants.hpp"
#include "host_columns.hpp"

namespace vanderfast {

struct TriangleParameters {
  const PairConstants* pair;  // [S * S]
  const int* nref;            // [S]
  int n_species;
  double s9, exponent;  // of r0 / r in the damping function, 16 by default
  double cutoff2, c6_floor;
};

// The reference weights of the atoms and their derivatives with the coordination number [N * pad], and both contracted
// with the C6 coefficients [N * S * pad]: see contract() in host_context.cpp.
struct TriangleWeights {
  const double *w, *dw, *u, *du;
  std::size_t pad;
};

struct TriangleCounts {
  std::uint64_t candidates = 0, accepted = 0, c6_skipped = 0;
};

// What the term is added to; ``dedcn``, ``gradient`` and ``tensors`` only with derivatives.
struct TriangleResults {
  double* energy;    // [N] of the triangles of a centre
  double* split;     // [N] a third of the energy of every triangle of an atom, or null
  double* dedcn;     // [N]
  double* gradient;  // [3 N]
  double* tensors;   // [6 N] xx yy zz yz xz xy
};

class HostTriangles {
 public:
  // ``columns``: prepared for the cutoff. ``single``: the terms of the triangles in single precision, and the sums over
  // more than a block of them in double. False, with nothing added, if a result is too large for the whole numbers.
  bool add(const AtomColumns& columns, const TriangleParameters& p, const TriangleWeights& weights, bool derivatives,
           bool single, const TriangleResults& out, TriangleCounts& counts);

 private:
  struct Part {
    std::int32_t atom, part, parts;
  };
  std::vector<Part> parts_;
  std::vector<std::vector<std::int64_t>> sums_;  // of each thread
};

}  // namespace vanderfast
