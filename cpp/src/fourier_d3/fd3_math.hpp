#pragma once
// Pointwise formulas of the native FourierD3 (#551), shared by the host and CUDA code. Each mirrors the torch
// reference in python/turbomace/fourier_d3.py operation for operation where that is cheap.

#include <cmath>

#ifdef __CUDACC__
#define FD3_HD __host__ __device__ inline
#else
#define FD3_HD inline
#endif

namespace turbomace::fd3 {

constexpr double kBohr = 0.5291772105638411;
constexpr double kHartree = 27.211386024367243;
constexpr double kPi = 3.14159265358979323846;
constexpr double kFourPi2 = 4.0 * (kPi * kPi);  // 4 * math.pi ** 2
constexpr int kMaxOrder = 12;
constexpr int kMaxSpecies = 32;  // elements in one system (local arrays of the k-space kernels)

// Cardinal B-spline values w[k] = M_order(t + k) and derivatives dw[k] = d/dt, k = 0..order-1, t in [0, 1).
FD3_HD void spline_weights(double t, int order, double* w, double* dw) {
  double a[kMaxOrder];
  double b[kMaxOrder];
  a[0] = 1.0;
  for (int n = 2; n <= order; ++n) {
    if (n == order && dw) {  // M_n'(x) = M_{n-1}(x) - M_{n-1}(x - 1)
      for (int k = 0; k < n; ++k) dw[k] = (k < n - 1 ? a[k] : 0.0) - (k >= 1 ? a[k - 1] : 0.0);
    }
    for (int k = 0; k < n; ++k) {
      double value = 0.0;
      if (k < n - 1) value = (t + k) * a[k];
      if (k >= 1) value = (k < n - 1) ? value + ((static_cast<double>(n) - t) - k) * a[k - 1]
                                      : ((static_cast<double>(n) - t) - k) * a[k - 1];
      b[k] = value / (n - 1);
    }
    for (int k = 0; k < n; ++k) a[k] = b[k];
  }
  for (int k = 0; k < order; ++k) w[k] = a[k];
}

// Fourier transform of 1 / (r^n + R^n) at k (inverse bohr) and its derivative in k (fourier_potential).
// rpow = R^(2 - n).
FD3_HD void fourier_potential(double k, double radius, int n, double rpow, double* value, double* derivative) {
  if (k < 1e-12) {
    *value = kFourPi2 * pow(radius, 3.0 - n) / (n * sin(3.0 * kPi / n));
    if (derivative) *derivative = 0.0;
    return;
  }
  double total = 0.0, slope = 0.0;
  for (int m = 0; m < n / 2; ++m) {
    const double angle = kPi * (2 * m + 1) / n;
    const double sa = sin(angle), ca = cos(angle);
    const double phase = k * radius * ca + (2 - n) * angle;
    const double e = exp(-k * radius * sa);
    const double c = cos(phase);
    total = total + rpow * e * c / n;
    if (derivative) slope = slope + rpow * e * (-radius * sa * c - radius * ca * sin(phase)) / n;
  }
  *value = kFourPi2 * total / k;
  if (derivative) *derivative = kFourPi2 * (slope / k - total / (k * k));
}

// Pair constants of the BJ potential phi_XY = s6 / (r^6 + R^6) + s8 kappa / (r^8 + R^8).
struct PairConst {
  double radius, r6pow, r8pow, s6, s8k;
};

FD3_HD void pair_kernel(const PairConst& p, double k, double* value, double* derivative) {
  double v6, v8, d6 = 0.0, d8 = 0.0;
  fourier_potential(k, p.radius, 6, p.r6pow, &v6, derivative ? &d6 : nullptr);
  fourier_potential(k, p.radius, 8, p.r8pow, &v8, derivative ? &d8 : nullptr);
  *value = p.s6 * v6 + p.s8k * v8;
  if (derivative) *derivative = p.s6 * d6 + p.s8k * d8;
}

// The modified counting function (the paper's Eq. 18) of a pair at r (bohr) and its derivative in r.
// rc_pair: the D3-scaled pair radius, rcut the cutoff (bohr). Zero at and beyond rcut.
FD3_HD void counting(double r, double rc_pair, double rcut, double* value, double* derivative) {
  if (!(r < rcut)) {
    *value = 0.0;
    *derivative = 0.0;
    return;
  }
  const double rmid = 0.5 * (0.75 * rc_pair + rcut);
  double steep = 16.0, dsteep = 0.0;
  if (r > rmid) {
    const double q = (r - rmid) / (rcut - r);
    steep = 16.0 + q * q;
    dsteep = 2.0 * q * (rcut - rmid) / ((rcut - r) * (rcut - r));
  }
  const double x = rc_pair / r - 1.0;
  const double a = steep * x;
  const double s = 1.0 / (1.0 + exp(-a));
  *value = s;
  if (s == 0.0) {  // far in the tail the steepness diverges while the logistic slope vanishes
    *derivative = 0.0;
    return;
  }
  const double da = dsteep * x - steep * rc_pair / (r * r);
  *derivative = s * (1.0 - s) * da;
}

FD3_HD long long positive_mod(long long a, long long n) {
  long long r = a % n;
  return r < 0 ? r + n : r;
}

// fftfreq: the signed frequency of FFT index m of n points
FD3_HD int fftfreq(int m, int n) { return m < (n + 1) / 2 ? m : m - n; }

}  // namespace turbomace::fd3
