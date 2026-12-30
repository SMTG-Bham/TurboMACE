#pragma once

#include <cmath>
#include <cstdint>

// Functions of 3x3 matrices (row major) that the barostats apply to every system (python/turbomace/md/_mat3.py). The
// CPU loop and the CUDA kernel share them. None takes a branch the host has to know about, so CUDA graphs can hold them.
namespace turbomace::md_cell {
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
#define TM_CELL_INLINE __host__ __device__ inline
#else
#define TM_CELL_INLINE inline
#endif

enum Op : int { kSymExpm = 0, kInverse = 1, kUnrotate = 2, kDet = 3, kExpm = 4, kOps = 5 };

TM_CELL_INLINE void mul(const double* a, const double* b, double* out) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) out[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
}

// The cofactors of a: row i is the cross product of rows i + 1 and i + 2, so a cof^T = det(a) I
TM_CELL_INLINE void cofactors(const double* a, double* cof) {
  for (int i = 0; i < 3; ++i) {
    const double *u = a + 3 * ((i + 1) % 3), *v = a + 3 * ((i + 2) % 3);
    for (int k = 0; k < 3; ++k) cof[3 * i + k] = u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3];
  }
}

TM_CELL_INLINE double det(const double* a) {
  double c[9];
  cofactors(a, c);
  return a[0] * c[0] + a[1] * c[1] + a[2] * c[2];
}

TM_CELL_INLINE void inverse(const double* a, double* out) {
  double c[9];
  cofactors(a, c);
  const double d = a[0] * c[0] + a[1] * c[1] + a[2] * c[2];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) out[3 * i + j] = c[3 * j + i] / d;
}

// y = exp(a) - I: the Taylor series of a / 2^k, whose norm is at most 1/4, squared k times. The first term left out is
// below 1e-17. Overwrites a. A triangular a gives a triangular y.
TM_CELL_INLINE void expm_minus_one(double* a, double* y) {
  double norm = 0.0;
  for (int i = 0; i < 3; ++i) {
    double row = 0.0;
    for (int j = 0; j < 3; ++j) row += fabs(a[3 * i + j]);
    norm = norm > row ? norm : row;
  }
  int k = 0;
  for (; norm > 0.25 && k < 64; ++k) norm *= 0.5;
  for (int e = 0; e < 9; ++e) a[e] = ldexp(a[e], -k);
  // By Horner's rule: small terms are summed first and squaring keeps them
  double t[9];
  for (int e = 0; e < 9; ++e) y[e] = a[e] / 13;
  for (int n = 12; n > 0; --n) {
    mul(a, y, t);
    for (int e = 0; e < 9; ++e) y[e] = (a[e] + t[e]) / n;
  }
  for (; k > 0; --k) {
    mul(y, y, t);
    for (int e = 0; e < 9; ++e) y[e] = 2 * y[e] + t[e];
  }
}

// exp of the symmetric part of m
TM_CELL_INLINE void sym_expm(const double* m, double* out) {
  double a[9], y[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) a[3 * i + j] = 0.5 * (m[3 * i + j] + m[3 * j + i]);
  expm_minus_one(a, y);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) out[3 * i + j] = (i == j) + 0.5 * (y[3 * i + j] + y[3 * j + i]);
}

// exp of any m
TM_CELL_INLINE void expm(const double* m, double* out) {
  double a[9], y[9];
  for (int e = 0; e < 9; ++e) a[e] = m[e];
  expm_minus_one(a, y);
  for (int e = 0; e < 9; ++e) out[e] = (e % 4 == 0) + y[e];
}

// The rotation Q with ref^-1 (cell Q) symmetric: the transpose of the orthogonal polar factor of g = ref^-1 cell, by
// Newton's iteration x <- (x + x^-T) / 2 with Frobenius scaling (N. J. Higham, SIAM J. Sci. Stat. Comput. 7, 1160
// (1986)). It converges quadratically, in a few turns for a cell that has not changed much.
TM_CELL_INLINE void unrotate(const double* cell, const double* ref, double* out) {
  double r[9], x[9], c[9];
  inverse(ref, r);
  mul(r, cell, x);
  for (int it = 0; it < 32; ++it) {
    cofactors(x, c);
    const double d = x[0] * c[0] + x[1] * c[1] + x[2] * c[2];  // x^-T = c / d
    double nx = 0.0, ny = 0.0, change = 0.0;
    for (int e = 0; e < 9; ++e) {
      nx += x[e] * x[e];
      ny += c[e] * c[e];
    }
    const double g = sqrt(sqrt(ny / nx) / fabs(d));
    for (int e = 0; e < 9; ++e) {
      const double y = 0.5 * (g * x[e] + c[e] / (g * d));
      change += (y - x[e]) * (y - x[e]);
      x[e] = y;
    }
    if (!(change > 1e-20)) break;  // the next change would be its square (a NaN also stops here)
  }
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) out[3 * i + j] = x[3 * j + i];
}

// One system: a (and b, for kUnrotate the reference cell) are 3x3; out is 3x3, or one double for kDet.
TM_CELL_INLINE void apply(int op, const double* a, const double* b, double* out) {
  if (op == kSymExpm) sym_expm(a, out);
  else if (op == kInverse) inverse(a, out);
  else if (op == kUnrotate) unrotate(a, b, out);
  else if (op == kExpm) expm(a, out);
  else *out = det(a);
}

// apply for systems [0, n_systems)
void apply_all(int64_t n_systems, int op, const double* a, const double* b, double* out);

}  // namespace turbomace::md_cell
