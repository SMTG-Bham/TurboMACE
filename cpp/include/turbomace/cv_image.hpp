#pragma once

#include <cmath>

// Closest image in a lattice of rank 0--3. The active cell vectors come first.
// A nearest-plane point supplies an initial radius. Enumerate the last two
// integer coefficients inside that sphere; the nearest first coefficient is
// then known by rounding. Only the projection onto the periodic span counts.
namespace turbomace {
#ifdef __CUDACC__
#define TM_CV_INLINE __host__ __device__ inline
#else
#define TM_CV_INLINE inline
#endif

TM_CV_INLINE void cv_image(const double* d, const double* cell, int rank, double* out) {
  double q[3][3] = {}, r[3][3] = {}, z[3] = {};
  double best[3] = {}, origin[3] = {};
  for (int i = 0; i < rank; ++i) {
    for (int k = 0; k < 3; ++k) q[i][k] = cell[3*i+k];
    for (int j = 0; j < i; ++j) {
      for (int k = 0; k < 3; ++k) r[j][i] += q[j][k]*q[i][k];
      for (int k = 0; k < 3; ++k) q[i][k] -= r[j][i]*q[j][k];
    }
    r[i][i] = sqrt(q[i][0]*q[i][0]+q[i][1]*q[i][1]+q[i][2]*q[i][2]);
    if (!(r[i][i] > 0.0)) {
      for (int k = 0; k < 3; ++k) out[k] = NAN;
      return;
    }
    for (int k = 0; k < 3; ++k) {
      q[i][k] /= r[i][i];
      z[i] += q[i][k]*d[k];
    }
  }
  for (int i = rank-1; i >= 0; --i) {
    origin[i] = nearbyint(z[i]/r[i][i]);
    for (int j = 0; j <= i; ++j) z[j] -= r[j][i]*origin[i];
  }
  double radius2 = z[0]*z[0]+z[1]*z[1]+z[2]*z[2];
  // NaN propagates through the MD runaway check. Test before converting any
  // bounds to integers, including for a nonfinite trial geometry.
  if (!std::isfinite(radius2)) {
    for (int k = 0; k < 3; ++k) out[k] = NAN;
    return;
  }
  if (rank > 1) {
    const double radius = sqrt(radius2);
    const double hi = rank == 3 ? floor((z[2]+radius)/r[2][2]) : 0;
    for (double k = rank == 3 ? ceil((z[2]-radius)/r[2][2]) : 0; k <= hi; ++k) {
      const double dz = z[2]-r[2][2]*k;
      if (dz*dz > radius2) continue;
      const double y = z[1]-r[1][2]*k, reach = sqrt(radius2-dz*dz);
      const double top = floor((y+reach)/r[1][1]);
      for (double j = ceil((y-reach)/r[1][1]); j <= top; ++j) {
        const double dy = y-r[1][1]*j, x = z[0]-r[0][2]*k-r[0][1]*j;
        const double i = nearbyint(x/r[0][0]), dx = x-r[0][0]*i;
        const double s = dx*dx+dy*dy+dz*dz;
        if (s < radius2) {
          radius2 = s;
          best[0] = i; best[1] = j; best[2] = k;
        }
      }
    }
  }
  for (int k = 0; k < 3; ++k) {
    double shift = 0;
    for (int j = 0; j < rank; ++j) shift += (origin[j]+best[j])*cell[3*j+k];
    out[k] = d[k]-shift;
  }
}
#undef TM_CV_INLINE
}  // namespace turbomace
