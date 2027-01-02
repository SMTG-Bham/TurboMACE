// The error function for whole vectors of arguments, from tables of polynomials.
#pragma once

#include <cmath>

#include "host_lanes.hpp"

namespace vanderfast {

// F(x) = erf(sqrt(x)) / sqrt(x) and its derivative, from tables of polynomials. Below kSplit, F itself at the multiples
// of 1/2. Above it, what is missing to 1 / sqrt(x), E(x) = erfc(sqrt(x)) / sqrt(x), in four steps per power of two of
// u = x - kShift. Beyond kEnd, erfc is less than 4e-18. The errors are below 5e-16.
struct ErrorFunctionTables {
  static constexpr double kSplit = 7.75, kShift = 5.75, kEnd = 37.7;
  static constexpr int kNear = 10, kFar = 9, kSteps = 16;
  static constexpr long double kSqrtPi = 1.772453850905516027298167483341145L;

  alignas(64) double near[2][kNear][kSteps];  // of F and of F'
  alignas(64) double far[2][kFar][kSteps];    // of E and of E'

  static long double value(long double x, bool slope, bool far) {
    if (far) {
      const long double e = std::erfc(std::sqrt(x)) / std::sqrt(x);
      return slope ? -std::exp(-x) / (kSqrtPi * x) - e / (2 * x) : e;
    }
    if (x < 1.5L) {  // the series of 2 / sqrt(pi) sum_k (-x)^k / (k! (2 k + 1))
      long double sum = 0.0L, power = 1.0L;
      for (int k = 0; k < 40; ++k) {
        sum += slope ? -power / (2 * k + 3) : power / (2 * k + 1);
        power *= -x / (k + 1);
      }
      return 2 / kSqrtPi * sum;
    }
    const long double f = std::erf(std::sqrt(x)) / std::sqrt(x);
    return slope ? (2 / kSqrtPi * std::exp(-x) - f) / (2 * x) : f;
  }

  // The polynomial of ``terms`` coefficients through the values at the Chebyshev points of [from, to], in x - origin.
  static void fit(long double from, long double to, long double origin, int terms, bool slope, bool far, double* out) {
    long double node[16], divided[16], poly[16] = {};
    const long double pi = 3.141592653589793238462643383279503L;
    for (int k = 0; k < terms; ++k) {
      const long double x = (from + to) / 2 + (to - from) / 2 * std::cos(pi * (2 * k + 1) / (2 * terms));
      node[k] = x - origin;
      divided[k] = value(x < 0 ? 0 : x, slope, far);
    }
    for (int order = 1; order < terms; ++order) {
      for (int k = terms - 1; k >= order; --k) divided[k] = (divided[k] - divided[k - 1]) / (node[k] - node[k - order]);
    }
    for (int k = terms - 1; k >= 0; --k) {  // Newton's form to powers
      for (int c = terms - 1; c > 0; --c) poly[c] = poly[c - 1] - node[k] * poly[c];
      poly[0] = divided[k] - node[k] * poly[0];
    }
    for (int c = 0; c < terms; ++c) out[c * kSteps] = static_cast<double>(poly[c]);
  }

  ErrorFunctionTables() {
    for (int slope = 0; slope < 2; ++slope) {
      for (int k = 0; k < kSteps; ++k) {
        const long double x = 0.5L * k;
        fit(k == 0 ? 0.0L : x - 0.25L, x + 0.25L, x, kNear, slope != 0, false, near[slope][0] + k);
        const long double size = 1 << (k / 4 + 1), u = size + size / 4 * (k % 4);
        fit(kShift + u, kShift + u + size / 4, kShift + u, kFar, slope != 0, true, far[slope][0] + k);
      }
    }
  }

  static const ErrorFunctionTables& get() {
    static const ErrorFunctionTables tables;
    return tables;
  }
};

}  // namespace vanderfast
