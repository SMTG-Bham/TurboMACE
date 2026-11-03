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

// Float64 weights/tables converted to the feature type of the engine being built.
template <class T>
inline std::vector<T> cvt(const std::vector<double>& v) {
  return std::vector<T>(v.begin(), v.end());
}

// Templated on the value type: host-side table construction calls these with doubles in every build.
template <class T>
inline T act_f(int fn, T x) {
  switch (fn) {
    case ACT_SILU: return x / (T(1) + std::exp(-x));
    case ACT_TANH: return std::tanh(x);
    case ACT_ABS: return std::abs(x);
    case ACT_SIGMOID: return T(1) / (T(1) + std::exp(-x));
    default: return x;
  }
}
template <class T>
inline T act_df(int fn, T x) {
  switch (fn) {
    case ACT_SILU: {
      const T s = T(1) / (T(1) + std::exp(-x));
      return s * (T(1) + x * (T(1) - s));
    }
    case ACT_TANH: {
      const T t = std::tanh(x);
      return T(1) - t * t;
    }
    case ACT_ABS: return x > 0 ? T(1) : (x < 0 ? T(-1) : T(0));
    case ACT_SIGMOID: {
      const T s = T(1) / (T(1) + std::exp(-x));
      return s * (T(1) - s);
    }
    default: return T(1);
  }
}

TM_PREC_BEGIN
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

TM_PREC_END

// MACE polynomial envelope and its derivative (float64 in every build); exactly 0 for r >= r_max.
// The contiguous [offset, length) segments of a value's data that hold its first `rows` nodes (block-major node
// features: one per irreps block; node scalars: one; edge values: all of it).
template <class V, class F>  // V: Value of either precision
inline void row_segments(const V& v, int64_t N, int64_t rows, F&& f) {
  if (v.kind == Kind::NodeFeat) {
    for (size_t b = 0; b < v.ir.b.size(); ++b) f(N * v.ir.b[b].off, rows * v.ir.block_dim(int(b)));
  } else if (v.kind == Kind::NodeScalar) {
    f(int64_t(0), rows * v.cols);
  } else {
    f(int64_t(0), int64_t(v.data.size()));
  }
}

inline void poly_cutoff(double r, double r_max, int p, double& f, double& df) {
  if (r >= r_max) {
    f = df = 0;
    return;
  }
  const double u = r / r_max;
  const double up = std::pow(u, p);
  const double c1 = (p + 1.0) * (p + 2.0) / 2.0, c2 = p * (p + 2.0), c3 = p * (p + 1.0) / 2.0;
  f = 1.0 - c1 * up + c2 * up * u - c3 * up * u * u;
  df = (-c1 * p * up / u + c2 * (p + 1) * up - c3 * (p + 2) * up * u) / r_max;
  if (u == 0) df = 0;
}

TM_PREC_BEGIN
// Radial functions are not materialised per edge: consumers evaluate the
// columns they need on the fly (fused), avoiding E x K storage.
struct RadialFn {
  virtual ~RadialFn() = default;
  // out[ncol] (and d/dr in dout if non-null) for edge e, columns [col0, col0+ncol)
  virtual void eval(const Graph& g, int64_t e, int64_t col0, int64_t ncol, real* out,
                    real* dout) const = 0;
  virtual void debug(const std::vector<double>& rs, int s, int t, bool spline,
                     std::vector<double>& out, std::vector<double>& dout) const = 0;
  // Hint: edge e's columns [col0, col0+ncol) will be evaluated soon (spline: prefetch its table row).
  virtual void prefetch(const Graph&, int64_t, int64_t, int64_t) const {}
};
#if defined(__GNUC__) || defined(__clang__)
#define TM_PREFETCH(p) __builtin_prefetch((const void*)(p), 0, 3)
#else
#define TM_PREFETCH(p) ((void)0)
#endif
// prefetch [p, p + bytes) into cache, one hint per 64-byte line
inline void tm_prefetch_range(const void* p, int64_t bytes) {
  const char* c = static_cast<const char*>(p);
  for (int64_t o = 0; o < bytes; o += 64) TM_PREFETCH(c + o);
}
RadialFn* get_radial(Engine& eng, int value_id);

std::unique_ptr<Op> make_basic_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_radial_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_conv_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_symcon_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_edge_mlp_op(const std::string& kind, const Params& p);
TM_PREC_END

}  // namespace turbomace
