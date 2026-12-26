#pragma once

#include <cmath>

// Closest image in a lattice of rank 0--3. The active cell vectors come first.
// A nearest-plane point supplies an initial radius. Enumerate the last two
// integer coefficients inside that sphere; the nearest first coefficient is
// then known by rounding. Only the projection onto the periodic span counts.
namespace turbomace {
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
#define TM_CV_INLINE __host__ __device__ inline
#else
#define TM_CV_INLINE inline
#endif

TM_CV_INLINE void cv_image(const double* d, const double* cell, int rank, double* out) {
  double q[3][3] = {}, r[3][3] = {}, z[3] = {};
  double best[3] = {}, origin[3] = {};
  for (int i = 0; i < rank; ++i) {
    for (int k = 0; k < 3; ++k) q[i][k] = cell[3 * i + k];
    for (int j = 0; j < i; ++j) {
      for (int k = 0; k < 3; ++k) r[j][i] += q[j][k] * q[i][k];
      for (int k = 0; k < 3; ++k) q[i][k] -= r[j][i] * q[j][k];
    }
    r[i][i] = sqrt(q[i][0] * q[i][0] + q[i][1] * q[i][1] + q[i][2] * q[i][2]);
    if (!(r[i][i] > 0.0)) {
      for (int k = 0; k < 3; ++k) out[k] = NAN;
      return;
    }
    for (int k = 0; k < 3; ++k) {
      q[i][k] /= r[i][i];
      z[i] += q[i][k] * d[k];
    }
  }
  for (int i = rank - 1; i >= 0; --i) {
    origin[i] = nearbyint(z[i] / r[i][i]);
    for (int j = 0; j <= i; ++j) z[j] -= r[j][i] * origin[i];
  }
  double radius2 = z[0] * z[0] + z[1] * z[1] + z[2] * z[2];
  // NaN propagates through the MD runaway check. Test before converting any
  // bounds to integers, including for a nonfinite trial geometry.
  if (!std::isfinite(radius2)) {
    for (int k = 0; k < 3; ++k) out[k] = NAN;
    return;
  }
  if (rank > 1) {
    const double radius = sqrt(radius2);
    const double hi = rank == 3 ? floor((z[2] + radius) / r[2][2]) : 0;
    const double lo = rank == 3 ? ceil((z[2] - radius) / r[2][2]) : 0;
    // A unit increment cannot enumerate every integer outside this range.
    constexpr double exact_integer_limit = 0x1p53;
    if (lo <= -exact_integer_limit || hi >= exact_integer_limit) {
      for (int axis = 0; axis < 3; ++axis) out[axis] = NAN;
      return;
    }
    for (double k = lo; k <= hi; ++k) {
      const double dz = z[2] - r[2][2] * k;
      if (dz * dz > radius2) continue;
      const double y = z[1] - r[1][2] * k, reach = sqrt(radius2 - dz * dz);
      const double top = floor((y + reach) / r[1][1]);
      const double bottom = ceil((y - reach) / r[1][1]);
      if (bottom <= -exact_integer_limit || top >= exact_integer_limit) {
        for (int axis = 0; axis < 3; ++axis) out[axis] = NAN;
        return;
      }
      for (double j = bottom; j <= top; ++j) {
        const double dy = y - r[1][1] * j, x = z[0] - r[0][2] * k - r[0][1] * j;
        const double i = nearbyint(x / r[0][0]), dx = x - r[0][0] * i;
        const double s = dx * dx + dy * dy + dz * dz;
        if (s < radius2) {
          radius2 = s;
          best[0] = i;
          best[1] = j;
          best[2] = k;
        }
      }
    }
  }
  for (int k = 0; k < 3; ++k) {
    double shift = 0;
    for (int j = 0; j < rank; ++j) shift += (origin[j] + best[j]) * cell[3 * j + k];
    out[k] = d[k] - shift;
  }
}
// Rotate reference row vectors into the current frame. The leading eigenvector
// of Horn's symmetric 4x4 matrix is a unit quaternion. A serial Jacobi solve
// per structure avoids a synchronising library call for a four-row problem.
TM_CV_INLINE void cv_rotation(const double* s, double* out) {
  const double trace = s[0] + s[4] + s[8];
  double a[4][4] = {}, v[4][4] = {};
  a[0][0] = trace;
  a[0][1] = a[1][0] = s[5] - s[7];
  a[0][2] = a[2][0] = s[6] - s[2];
  a[0][3] = a[3][0] = s[1] - s[3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) a[i + 1][j + 1] = s[3 * i + j] + s[3 * j + i] - (i == j ? trace : 0);
  for (int i = 0; i < 4; ++i) v[i][i] = 1;
  for (int sweep = 0; sweep < 8; ++sweep) {
    for (int i = 0; i < 3; ++i) {
      for (int j = i + 1; j < 4; ++j) {
        const double off = a[i][j];
        if (off == 0) continue;
        const double delta = (a[j][j] - a[i][i]) * 0.5;
        const double t = (delta < 0 ? -off : off) / (fabs(delta) + hypot(delta, off));
        const double c = 1 / sqrt(1 + t * t), sn = t * c;
        a[i][i] -= t * off;
        a[j][j] += t * off;
        a[i][j] = a[j][i] = 0;
        for (int k = 0; k < 4; ++k) {
          if (k != i && k != j) {
            const double x = a[k][i], y = a[k][j];
            a[k][i] = a[i][k] = c * x - sn * y;
            a[k][j] = a[j][k] = sn * x + c * y;
          }
          const double x = v[k][i], y = v[k][j];
          v[k][i] = c * x - sn * y;
          v[k][j] = sn * x + c * y;
        }
      }
    }
  }
  int best = 0;
  for (int i = 1; i < 4; ++i)
    if (a[i][i] > a[best][best]) best = i;
  const double w = v[0][best], x = v[1][best], y = v[2][best], z = v[3][best];
  out[0] = 1 - 2 * (y * y + z * z);
  out[1] = 2 * (x * y + w * z);
  out[2] = 2 * (x * z - w * y);
  out[3] = 2 * (x * y - w * z);
  out[4] = 1 - 2 * (x * x + z * z);
  out[5] = 2 * (y * z + w * x);
  out[6] = 2 * (x * z + w * y);
  out[7] = 2 * (y * z - w * x);
  out[8] = 1 - 2 * (x * x + y * y);
}
#undef TM_CV_INLINE
}  // namespace turbomace
