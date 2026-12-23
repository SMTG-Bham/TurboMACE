#pragma once
// The bin table (NlSys rows) of the CUDA cell-list search in one host call, for the Python module (nl_table) and the
// LAMMPS library's own search.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "turbomace/cuda_neighbors.hpp"

namespace turbomace {

// One rounded double operation: a volatile store keeps the compiler from contracting a*b + c into an FMA, so every
// step below rounds as the numpy operation it mirrors does.
inline double nl_rounded(double x) {
  volatile double v = x;
  return v;
}

// The GPU search's bin table, operation for operation the numpy code in neighbors._cuda_nl_search it replaces (the
// tables, hence the edges, are bit-identical; tests/backends/cuda/test_cuda_neighbors.py compares both). ``frame``
// and ``cinv`` (S, 3, 3), ``pbc`` (S, 3) and ``used`` (S) as 0/1 bytes, ``fmin``/``fmax`` (S, 3) the fractional
// extent of the atoms (read only on non-periodic axes of used systems). ``tab`` must be zeroed (the pad field).
// When the bins exceed 8 N + 64 S, returns 3 with the uncapped bin count in ``total_bins`` unless ``shrink`` (> 0)
// gives np.cbrt(max_bins / that count).
inline int nl_table_host(int64_t S, int64_t N, const double* frame, const double* cinv, const uint8_t* pbc,
                         const double* fmin, const double* fmax, const uint8_t* used, double cutoff, double shrink,
                         NlSys* tab, int64_t* total_bins) {
  std::vector<double> ext(3 * S), len(3 * S);
  std::vector<int64_t> n(3 * S);
  for (int64_t s = 0; s < S; ++s)
    for (int k = 0; k < 3; ++k) {
      const double* c = cinv + 9 * s;
      // np.linalg.norm(cinv, axis=1): sqrt of the squares added row by row, then h = 1 / norm
      const double xy = nl_rounded(nl_rounded(c[k] * c[k]) + nl_rounded(c[3 + k] * c[3 + k]));
      const double nrm = std::sqrt(nl_rounded(xy + nl_rounded(c[6 + k] * c[6 + k])));
      const double h = 1.0 / nrm;
      double e = 0.0;
      if (used[s]) {
        if (pbc[3 * s + k]) {
          e = 1.0;
        } else {
          const double d = fmax[3 * s + k] - fmin[3 * s + k];
          e = (d >= 0.0 || d != d) ? d : 0.0;  // np.maximum(d, 0.0), NaN propagating
        }
      }
      const double l = e * h;
      if (!(std::isfinite(h) && h > 0.0 && std::isfinite(l))) return 1;
      ext[3 * s + k] = e;
      len[3 * s + k] = l;
    }
  const double half = cutoff / 2.0;
  int64_t tot = 0;
  for (int64_t s = 0; s < S; ++s) {
    int64_t p = 1;
    for (int k = 0; k < 3; ++k) {
      const double f = std::floor(len[3 * s + k] / half);
      n[3 * s + k] = int64_t(std::min(std::max(f, 1.0), 1024.0));  // np.clip(., 1, 1024).astype(int64)
      p *= n[3 * s + k];
    }
    tot += p;
  }
  const double total = double(tot), max_bins = 8.0 * double(N) + 64.0 * double(S);
  if (total > max_bins) {
    // np.cbrt(max_bins / total) from the caller (numpy's cbrt may round differently from libm's): code 3 asks for it
    if (!(shrink > 0.0)) {
      *total_bins = tot;
      return 3;
    }
    for (auto& v : n) v = std::max<int64_t>(1, int64_t(double(v) * shrink));
  }
  std::vector<double> reach(3 * S);
  for (int64_t i = 0; i < 3 * S; ++i) {
    const double w = len[i] / double(n[i]);
    double r = w > 0.0 ? std::ceil(cutoff / w) : 1.0;
    r = pbc[i] ? std::max(r, 1.0) : std::min(std::max(r, 1.0), double(n[i]));
    if (r > double(1 << 20)) return 2;
    reach[i] = r;
  }
  // the bin offsets each atom scans, (2 reach + 1) per direction multiplied, must fit int (the Metal kernel's
  // n_off; the CUDA kernel counts them in int64 but more than 2^31 per atom is no usable search): as the numpy code
  for (int64_t s = 0; s < S; ++s) {
    double w = 1.0;
    for (int k = 0; k < 3; ++k) w *= 2.0 * reach[3 * s + k] + 1.0;
    if (w > 2147483647.0) return 2;
  }
  int64_t off = 0;
  for (int64_t s = 0; s < S; ++s) {
    NlSys& T = tab[s];
    for (int j = 0; j < 9; ++j) {
      T.cell[j] = frame[9 * s + j];
      T.cinv[j] = cinv[9 * s + j];
    }
    int64_t nb_ = 1;
    for (int k = 0; k < 3; ++k) {
      const int64_t i = 3 * s + k;
      const bool scaled = !pbc[i] && ext[i] > 0.0 && n[i] > 1;
      T.fmin[k] = (used[s] && !pbc[i]) ? fmin[i] : 0.0;
      T.fscale[k] = scaled ? double(n[i]) / ext[i] : 0.0;
      T.n[k] = int32_t(n[i]);
      T.reach[k] = int32_t(int64_t(reach[i]));
      T.periodic[k] = pbc[i] ? 1 : 0;
      nb_ *= n[i];
    }
    T.bin_off = off;
    off += nb_;
  }
  *total_bins = off;
  return 0;
}

}  // namespace turbomace
