// Atom maps of space-group operations (turbomace/symmetry.hpp).
#include "turbomace/symmetry.hpp"

#include <algorithm>
#include <cmath>

namespace turbomace::symmetry {
namespace {

void image(const int64_t* w, const double* x, double* y) {
  for (int k = 0; k < 3; ++k)
    y[k] = double(w[3 * k]) * x[0] + double(w[3 * k + 1]) * x[1] + double(w[3 * k + 2]) * x[2];
}

int wrap(int64_t b, int m) {
  const int64_t r = b % m;
  return int(r < 0 ? r + m : r);
}

}  // namespace

Sites::Sites(int64_t n, const double* frac, const int64_t* species, const double* cell, double radius)
    : n_(n), frac_(frac), species_(species), cell_(cell), radius_(radius), taken_(size_t(n), 0) {
  // Along axis k a sphere of radius r reaches r |column k of the inverse cell|, the inverse of the planes' spacing.
  double cross[3][3], volume = 0.0;
  for (int k = 0; k < 3; ++k) {
    const double *u = cell + 3 * ((k + 1) % 3), *v = cell + 3 * ((k + 2) % 3);
    for (int c = 0; c < 3; ++c) cross[k][c] = u[(c + 1) % 3] * v[(c + 2) % 3] - u[(c + 2) % 3] * v[(c + 1) % 3];
  }
  for (int c = 0; c < 3; ++c) volume += cell[c] * cross[0][c];
  const double most = std::max(1.0, std::cbrt(double(n)));  // (about one atom per bin)
  for (int k = 0; k < 3; ++k) {
    extent_[k] = radius * std::sqrt(cross[k][0] * cross[k][0] + cross[k][1] * cross[k][1] + cross[k][2] * cross[k][2]) /
                 std::abs(volume) * (1 + 1e-12) + 1e-12;
    bins_[k] = int(std::max(1.0, std::min(std::ceil(most), std::floor(1.0 / extent_[k]))));
  }
  std::vector<int64_t> bin(size_t(n), 0);
  first_.assign(size_t(bins_[0]) * bins_[1] * bins_[2] + 1, 0);
  for (int64_t i = 0; i < n; ++i) {
    int64_t b = 0;
    for (int k = 0; k < 3; ++k) b = b * bins_[k] + wrap(int64_t(std::floor(frac[3 * i + k] * bins_[k])), bins_[k]);
    bin[i] = b;
    ++first_[b + 1];
  }
  for (size_t b = 1; b < first_.size(); ++b) first_[b] += first_[b - 1];
  atoms_.resize(size_t(n));
  std::vector<int64_t> next(first_.begin(), first_.end() - 1);
  for (int64_t i = 0; i < n; ++i) atoms_[next[bin[i]]++] = i;
}

double Sites::length(const double* d) const {
  double s = 0.0;
  for (int c = 0; c < 3; ++c) {
    const double x = d[0] * cell_[c] + d[1] * cell_[3 + c] + d[2] * cell_[6 + c];
    s += x * x;
  }
  return std::sqrt(s);
}

int64_t Sites::nearest(int64_t i, const double* y, double* d) const {
  int64_t lo[3];
  int count[3];
  for (int k = 0; k < 3; ++k) {
    lo[k] = int64_t(std::floor((y[k] - extent_[k]) * bins_[k]));
    const int64_t hi = int64_t(std::floor((y[k] + extent_[k]) * bins_[k]));
    count[k] = int(std::min<int64_t>(hi - lo[k] + 1, bins_[k]));
  }
  int64_t best = -1;
  double least = radius_;
  for (int a = 0; a < count[0]; ++a)
    for (int b = 0; b < count[1]; ++b)
      for (int c = 0; c < count[2]; ++c) {
        const int64_t bin = (int64_t(wrap(lo[0] + a, bins_[0])) * bins_[1] + wrap(lo[1] + b, bins_[1])) * bins_[2] +
                            wrap(lo[2] + c, bins_[2]);
        for (int64_t s = first_[bin]; s < first_[bin + 1]; ++s) {
          const int64_t j = atoms_[s];
          if (species_[j] != species_[i]) continue;
          double v[3];
          for (int k = 0; k < 3; ++k) {
            v[k] = y[k] - frac_[3 * j + k];
            v[k] -= std::nearbyint(v[k]);
          }
          const double far = length(v);
          if (far < least || (far == least && (best < 0 || j < best))) {
            best = j, least = far;
            std::copy(v, v + 3, d);
          }
        }
      }
  return best;
}

bool Sites::map(const double* y, int64_t* perm, double* residual) {
  ++call_;
  for (int64_t i = 0; i < n_; ++i) {
    const int64_t j = nearest(i, y + 3 * i, residual + 3 * i);
    if (j < 0 || taken_[j] == call_) return false;
    taken_[j] = call_;
    perm[i] = j;
  }
  return true;
}

Found search(int64_t n, const double* frac, const int64_t* species, const double* cell, int64_t anchor, double limit,
             int64_t n_rotations, const int64_t* rotations, const double* rotation_error) {
  Found out;
  // The image of an atom and that of the anchor can both be off by the limit before the translation is refined.
  Sites sites(n, frac, species, cell, 2 * limit * (1 + 1e-9));
  std::vector<double> y(size_t(3 * n)), moved(size_t(3 * n)), residual(size_t(3 * n));
  std::vector<int64_t> perm(static_cast<size_t>(n));
  for (int64_t r = 0; r < n_rotations; ++r) {
    for (int64_t i = 0; i < n; ++i) image(rotations + 9 * r, frac + 3 * i, y.data() + 3 * i);
    for (int64_t t = 0; t < n; ++t) {
      if (species[t] != species[anchor]) continue;
      double shift[3], mean[3] = {}, error = 0.0;
      for (int k = 0; k < 3; ++k) shift[k] = frac[3 * t + k] - y[3 * anchor + k];
      for (int64_t e = 0; e < 3 * n; ++e) moved[e] = y[e] + shift[e % 3];
      if (!sites.map(moved.data(), perm.data(), residual.data())) continue;
      for (int64_t e = 0; e < 3 * n; ++e) mean[e % 3] += residual[e];
      for (double& m : mean) m /= double(n);
      for (int64_t i = 0; i < n; ++i) {
        const double d[3] = {residual[3 * i] - mean[0], residual[3 * i + 1] - mean[1], residual[3 * i + 2] - mean[2]};
        error = std::max(error, sites.length(d));
      }
      if (!(error <= limit)) continue;
      out.rotation.push_back(r);
      for (int k = 0; k < 3; ++k) out.translation.push_back(shift[k] - mean[k]);
      out.perm.insert(out.perm.end(), perm.begin(), perm.end());
      out.error.push_back(std::max(error, rotation_error[r]));
    }
  }
  return out;
}

}  // namespace turbomace::symmetry
