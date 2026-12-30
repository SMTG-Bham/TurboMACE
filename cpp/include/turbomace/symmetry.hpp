#pragma once

#include <cstdint>
#include <vector>

// Atom maps of space-group operations (python/turbomace/constraints/symmetry.py). Coordinates are fractional, rows of
// three; an operation takes x to W x + w.
namespace turbomace::symmetry {

// The atoms of a periodic structure sorted into bins, to find the one within a small radius of a point.
class Sites {
 public:
  Sites(int64_t n, const double* frac, const int64_t* species, const double* cell, double radius);

  // The atom of its own species nearest to each image y[i] of atom i (the first of several at the same distance) and
  // the fractional vector from that atom to y[i]. False if an image has none within the radius or two images share one.
  bool map(const double* y, int64_t* perm, double* residual);

  double length(const double* d) const;  // of a fractional vector, in the units of the cell

 private:
  int64_t n_;
  const double* frac_;
  const int64_t* species_;
  const double* cell_;
  double radius_, extent_[3];
  int bins_[3];
  std::vector<int64_t> first_, atoms_, taken_;
  int64_t call_ = 0;
  int64_t nearest(int64_t i, const double* y, double* d) const;
};

struct Found {
  std::vector<int64_t> rotation;    // which of the trial rotations
  std::vector<double> translation;  // [m, 3]
  std::vector<int64_t> perm;        // [m, n]
  std::vector<double> error;        // the largest distance of an atom from its image, or the rotation's own error
};

// Every operation x -> W x + w that maps the structure onto itself within limit (Angstrom), for the trial rotations W
// (their misfit in rotation_error). Each atom of anchor's species is tried as the image of anchor, and the translation
// is then the mean over all atoms.
Found search(int64_t n, const double* frac, const int64_t* species, const double* cell, int64_t anchor, double limit,
             int64_t n_rotations, const int64_t* rotations, const double* rotation_error);

}  // namespace turbomace::symmetry
