#pragma once
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "turbomace/engine.hpp"
#include "turbomace/parallel.hpp"

namespace turbomace {

// activation codes shared with python/turbomace/engine_lowering.py
enum ActFn { ACT_IDENTITY = 0, ACT_SILU = 1, ACT_TANH = 2, ACT_ABS = 3, ACT_SIGMOID = 4 };

inline real act_f(int fn, real x) {
  switch (fn) {
    case ACT_SILU: return x / (real(1) + std::exp(-x));
    case ACT_TANH: return std::tanh(x);
    case ACT_ABS: return std::abs(x);
    case ACT_SIGMOID: return real(1) / (real(1) + std::exp(-x));
    default: return x;
  }
}
inline real act_df(int fn, real x) {
  switch (fn) {
    case ACT_SILU: {
      const real s = real(1) / (real(1) + std::exp(-x));
      return s * (real(1) + x * (real(1) - s));
    }
    case ACT_TANH: {
      const real t = std::tanh(x);
      return real(1) - t * t;
    }
    case ACT_ABS: return x > 0 ? real(1) : (x < 0 ? real(-1) : real(0));
    case ACT_SIGMOID: {
      const real s = real(1) / (real(1) + std::exp(-x));
      return s * (real(1) - s);
    }
    default: return real(1);
  }
}

// Deterministic, vectorisable dot product: 8 fixed lanes summed in fixed order
// (a plain reduction loop is not vectorised without -ffast-math reassociation).
inline real dot8(const real* __restrict a, const real* __restrict b, int64_t n) {
  real acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int64_t i = 0;
  for (; i + 8 <= n; i += 8)
    for (int k = 0; k < 8; ++k) acc[k] += a[i + k] * b[i + k];
  real s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

// MACE polynomial envelope and its derivative; exactly 0 for r >= r_max.
inline void poly_cutoff(real r, real r_max, int p, real& f, real& df) {
  if (r >= r_max) {
    f = df = 0;
    return;
  }
  const real u = r / r_max;
  const real up = std::pow(u, p);
  const real c1 = (p + 1.0) * (p + 2.0) / 2.0, c2 = p * (p + 2.0), c3 = p * (p + 1.0) / 2.0;
  f = 1.0 - c1 * up + c2 * up * u - c3 * up * u * u;
  df = (-c1 * p * up / u + c2 * (p + 1) * up - c3 * (p + 2) * up * u) / r_max;
  if (u == 0) df = 0;
}

// Radial functions are not materialised per edge: consumers evaluate the
// columns they need on the fly (fused), avoiding E x K storage.
struct RadialFn {
  virtual ~RadialFn() = default;
  // out[ncol] (and d/dr in dout if non-null) for edge e, columns [col0, col0+ncol)
  virtual void eval(const Graph& g, int64_t e, int64_t col0, int64_t ncol, real* out,
                    real* dout) const = 0;
  virtual void debug(const std::vector<double>& rs, int s, int t, bool spline,
                     std::vector<double>& out, std::vector<double>& dout) const = 0;
};
RadialFn* get_radial(Engine& eng, int value_id);

std::unique_ptr<Op> make_basic_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_radial_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_conv_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_symcon_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_edge_mlp_op(const std::string& kind, const Params& p);

}  // namespace turbomace
