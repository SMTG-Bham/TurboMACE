#pragma once
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "turbomace/engine.hpp"
#include "turbomace/env.hpp"
#include "turbomace/parallel.hpp"
#include "simd.hpp"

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

// Activation loops of the CPU ops: f[i] = c f(x[i]) and df[i] = c f'(x[i]) for n contiguous elements
// (f or df may be null; f may be x), with the switch on fn outside the loop. The default evaluates whole
// vectors with simd.hpp's exp / sigmoid / SiLU / tanh, value and derivative from one exponential; results differ
// from act_f / act_df at rounding level (a few ulp; the derivatives of SiLU, sigmoid and tanh far from 0 are more
// accurate than act_df's 1 - s and 1 - t^2). TM_ACT_SIMD=0 calls act_f / act_df per element, the previous code
// bit for bit. The host-side table construction keeps calling act_f / act_df directly.
inline bool act_simd_enabled() {
  static const bool on = env_on("TM_ACT_SIMD");
  return on;
}
constexpr int64_t ACT_BLOCK = 256;  // elements per block of the callers' blocked loops (stack scratch)

template <class T>
inline void act_eval_scalar(int fn, T c, const T* x, T* f, T* df, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    const T xi = x[i];
    if (f) f[i] = c * act_f(fn, xi);
    if (df) df[i] = c * act_df(fn, xi);
  }
}
template <class T, bool WF, bool WD, class VD>
inline void act_loop(T c, const T* x, T* f, T* df, int64_t n, VD vd) {
  typedef simd::Vec<T> V;
  typedef typename V::v v;
  constexpr int W = V::W;
  const v cv = simd::splat<T>(c);
  int64_t i = 0;
  for (; i + W <= n; i += W) {
    v a, b;
    vd(simd::load(x + i), a, b);
    if (WF) simd::store(f + i, cv * a);
    if (WD) simd::store(df + i, cv * b);
  }
  if (i < n) {  // tail: one padded vector
    T xt[W], ft[W], dt[W];
    for (int k = 0; k < W; ++k) xt[k] = i + k < n ? x[i + k] : T(0);
    v a, b;
    vd(simd::load(xt), a, b);
    simd::store(ft, cv * a);
    simd::store(dt, cv * b);
    for (int64_t k = 0; i + k < n; ++k) {
      if (WF) f[i + k] = ft[k];
      if (WD) df[i + k] = dt[k];
    }
  }
}
template <class T, class VD>
inline void act_loop_any(T c, const T* x, T* f, T* df, int64_t n, VD vd) {
  if (f && df) act_loop<T, true, true>(c, x, f, df, n, vd);
  else if (f) act_loop<T, true, false>(c, x, f, df, n, vd);
  else if (df) act_loop<T, false, true>(c, x, f, df, n, vd);
}
template <class T>
inline void act_eval_simd(int fn, T c, const T* x, T* f, T* df, int64_t n) {
  typedef typename simd::Vec<T>::v v;
  switch (fn) {
    case ACT_SILU:
      return act_loop_any(c, x, f, df, n, [](v a, v& y, v& d) { simd::silu_vd<T>(a, y, d); });
    case ACT_TANH:
      return act_loop_any(c, x, f, df, n, [](v a, v& y, v& d) { simd::tanh_vd<T>(a, y, d); });
    case ACT_SIGMOID:
      return act_loop_any(c, x, f, df, n, [](v a, v& y, v& d) { simd::sigmoid_vd<T>(a, y, d); });
    case ACT_ABS:
      return act_loop_any(c, x, f, df, n, [](v a, v& y, v& d) {
        const v one = simd::splat<T>(T(1)), zero = simd::splat<T>(T(0));
        y = simd::vabs<T>(a);
        d = simd::vselect<T>(a > zero, one, zero) - simd::vselect<T>(a < zero, one, zero);
      });
    default:
      return act_loop_any(c, x, f, df, n, [](v a, v& y, v& d) {
        y = a;
        d = simd::splat<T>(T(1));
      });
  }
}
template <class T>
inline void act_eval(int fn, T c, const T* x, T* f, T* df, int64_t n) {
  if (act_simd_enabled()) act_eval_simd(fn, c, x, f, df, n);
  else act_eval_scalar(fn, c, x, f, df, n);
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
inline void row_segments(const V& v, int64_t rows, F&& f) {
  const int64_t lo = tm_block.first(), n = tm_block.last(rows) - lo;
  if (v.kind == Kind::NodeFeat) {
    for (size_t b = 0; b < v.ir.b.size(); ++b) f(v.ir.b[b].off, v.ir.block_dim(int(b)), lo, n * v.ir.block_dim(int(b)));
  } else if (v.kind == Kind::NodeScalar) {
    f(int64_t(0), v.cols, lo, n * v.cols);
  } else {
    f(int64_t(0), int64_t(1), int64_t(0), int64_t(v.data.size()));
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
  // A consumer that calls eval edge by edge says here that its edges come grouped by sender (g.send_edges, the conv's
  // sender pass) until it resets the flag; otherwise they come by receiver, in edge order. A provider that evaluates
  // a block of edges at once (the exact radial MLP) chooses the block from it. Set outside parallel regions.
  virtual void sender_order(bool) const {}
  // The weights of edge e, columns [col0, col0 + ncol), in place in the calling thread's block of a provider that
  // evaluates blocks of edges, and their d/dr in *drow when want_d; valid until the thread asks the provider
  // for another edge. Null when there is no such block (no blocks, an edge past the cutoff, columns of more than
  // one block): the consumer then calls eval.
  virtual const real* block_row(const Graph&, int64_t /*e*/, int64_t /*col0*/, int64_t /*ncol*/, bool /*want_d*/,
                                const real** /*drow*/) const {
    return nullptr;
  }
  virtual bool has_blocks(const Graph&) const { return false; }  // block_row can give rows in this call
  // true when R(s->t, r) == R(t->s, r) for every species pair by construction (no element-pair inputs).
  // The conv fused sender pass (TM_CONV_FUSE) relies on it; decided from the model, never from sampled edges.
  virtual bool direction_symmetric() const { return false; }
  // edges with r >= cutoff() have zero weights and zero dE/dr (Verlet-skin edges): consumers may skip them
  virtual double cutoff() const { return std::numeric_limits<double>::infinity(); }
  // Weights of every edge of graph g stored by this call, or null: edge e's row is rows + e * stride (all
  // columns, what eval would copy out), its d/dr row drows + e * stride (*drows null when d/dr was not stored).
  // Consumers read them in place instead of calling eval.
  virtual const real* materialised_rows(const Graph& g, int64_t& stride, const real** drows) const {
    (void)g, (void)stride, (void)drows;
    return nullptr;
  }
  // Spline-table rows for a consumer that evaluates the cubic itself (the conv's edge-tiled forward kernel).
  // spline_layout: 0 when eval does not read a spline table (exact MLP); 1 packed fp64 rows (double A, B, then float
  // C, D: 24 bytes per column, RadialOp::build_packed); 2 rows of four real arrays A, B, C, D; 3 interleaved fp32 rows
  // (chunks of 16 columns, each [A, B, C, D][16], RadialOp::build_ilv). *n_out: columns per row. 4: quintic B-spline
  // rows (RadialOp::bspl), *n_out reals apart: an interval reads its row and the five after it.
  virtual int spline_layout(int64_t* n_out) const {
    (void)n_out;
    return 0;
  }
  // The position of weight column col in a spline row (layout 3 may place groups apart; else col)
  virtual int64_t spline_slot(int64_t col) const { return col; }
  // Edge e's table row and the t of its interval, such that eval gives A + t (B + t (C + t D)) column by column with
  // t in real precision. Layout 4: t receives the interval's six row weights instead (fp64: of c in rows 0 to 5; fp32:
  // of D in rows 0 to 4, added to c in row 2). Null for an edge past the cutoff (zero weights) or without a table.
  virtual const void* spline_row(const Graph& g, int64_t e, real* t) const {
    (void)g, (void)e, (void)t;
    return nullptr;
  }
  // The same with the scale of the derivative: eval gives dR/dr = (B + t (2 C + 3 t D)) *inv_h. Layout 4: t receives
  // the row weights of the value and then the six of dR/dr (fp64: of c, fp32: of D), and
  // *inv_h is 1. inv_h null: without the derivative, as spline_row.
  virtual const void* spline_row_d(const Graph& g, int64_t e, real* t, real* inv_h) const {
    (void)g, (void)e, (void)t, (void)inv_h;
    return nullptr;
  }
  // spline_row_d (or, with inv_h null, spline_row) of n edges at once: rows[i] and, at t + i * stride and
  // inv_h + i * stride, the numbers of edge e[i].
  // eval of column col for the edges [e, e + n)
  virtual void eval_column(const Graph& g, int64_t e, int64_t n, int64_t col, real* out, real* dout) const {
    for (int64_t i = 0; i < n; ++i) eval(g, e + i, col, 1, out + i, dout ? dout + i : nullptr);
  }
  virtual void spline_rows(const Graph& g, const int64_t* e, int n, const void** rows, real* t, int64_t stride,
                           real* inv_h) const {
    for (int i = 0; i < n; ++i)
      rows[i] = spline_row_d(g, e[i], t + i * stride, inv_h ? inv_h + i * stride : nullptr);
  }
};
RadialFn* get_radial(Engine& eng, int value_id);

std::unique_ptr<Op> make_basic_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_radial_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_conv_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_symcon_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_edge_mlp_op(const std::string& kind, const Params& p);
std::unique_ptr<Op> make_polar_op(const std::string& kind, const Params& p);
TM_PREC_END

}  // namespace turbomace
