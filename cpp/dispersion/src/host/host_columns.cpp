#include "host_columns.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <type_traits>

#include "../common/d3_math.hpp"
#include "host_error_function.hpp"
#include "host_lanes.hpp"

namespace vanderfast {

namespace {

using V = Lanes::V;
constexpr std::int64_t W = static_cast<std::int64_t>(Lanes::W);

// Atoms of a species in a cube as wide as a column. Narrower columns leave out more of the sites beyond the cutoff,
// and wider ones give longer runs.
constexpr double kAtomsPerWidth = 8.0;
// More than this many columns for one atom, or copies of all atoms, need a neighbour list (and its limits).
constexpr double kMostColumns = 1 << 20, kMostSites = 1 << 28;
constexpr double kSlack = 1.0e-6;  // bohr, added to the reach for the rounding of the search

double dot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

inline std::int64_t floor_div(std::int64_t a, std::int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

// x^n for a whole n > 0.
inline V power(V x, int n) {
  V result = Lanes::splat(1.0);
  for (;;) {
    if (n & 1) result *= x;
    n >>= 1;
    if (n == 0) return result;
    x *= x;
  }
}

inline V power(V x, double exponent, int whole) {
  if (whole > 0) return power(x, whole);
  double lane[W];
  Lanes::store(lane, x);
  for (double& value : lane) value = std::pow(value, exponent);
  return Lanes::load(lane);
}

// ``exponent`` if it is a small whole number, else 0.
int whole(double exponent) {
  return exponent >= 1.0 && exponent <= 64.0 && exponent == std::floor(exponent) ? static_cast<int>(exponent) : 0;
}

// The damped terms of a pair: f = s6 f6 / r^6 + s8 kappa f8 / r^8 and g = (1 / r) df/dr.
struct Rational {
  V r0_6, r0_8, s6, s8, c6, c8;
  Rational(const ColumnSumParameters& p, const PairConstants& pc)
      : r0_6(Lanes::splat(pc.r0_6)), r0_8(Lanes::splat(pc.r0_8)), s6(Lanes::splat(p.s6)),
        s8(Lanes::splat(p.s8 * pc.kappa)), c6(Lanes::splat(-6.0 * p.s6)), c8(Lanes::splat(-8.0 * p.s8 * pc.kappa)) {}
  void operator()(V r2, V& f, V& g) const {
    const V r4 = r2 * r2;
    const V d6 = Lanes::fma(r4, r2, r0_6), d8 = Lanes::fma(r4, r4, r0_8);
    const V q = Lanes::inverse(d6 * d8);
    const V t6 = d8 * q, t8 = d6 * q;
    f = Lanes::fma(s6, t6, s8 * t8);
    g = r4 * Lanes::fma(c6, t6 * t6, (c8 * r2) * (t8 * t8));
  }
};

// Zero damping and its modified form (``shift`` 0: none), see math::zero_modified_damped_term.
struct Zero {
  V back6, back8, shift, s6, s8, v6, v8;
  double alpha6, alpha8;
  int whole6, whole8;
  bool eighth;
  Zero(const ColumnSumParameters& p, const PairConstants& pc)
      : back6(Lanes::splat(1.0 / pc.r0_6)), back8(Lanes::splat(1.0 / pc.r0_8)),
        shift(Lanes::splat(p.damping == 3 ? pc.aux : 0.0)), s6(Lanes::splat(p.s6)), s8(Lanes::splat(p.s8 * pc.kappa)),
        v6(Lanes::splat(p.alpha6)), v8(Lanes::splat(p.alpha8)), alpha6(p.alpha6), alpha8(p.alpha8),
        whole6(whole(p.alpha6)), whole8(whole(p.alpha8)), eighth(p.s8 != 0.0) {}
  void operator()(V r2, V& f, V& g) const {
    const V back = Lanes::inverse_sqrt(r2), r = r2 * back, back2 = back * back;
    const V r6 = back2 * back2 * back2;
    term(r, back2, r6, back6, v6, alpha6, whole6, Lanes::splat(-6.0), f, g);
    f *= s6;
    g *= s6;
    if (eighth) {
      V f8, g8;
      term(r, back2, r6 * back2, back8, v8, alpha8, whole8, Lanes::splat(-8.0), f8, g8);
      f = Lanes::fma(s8, f8, f);
      g = Lanes::fma(s8, g8, g);
    }
  }
  void term(V r, V back2, V rn, V per_r0, V alpha, double exponent, int whole_exponent, V order, V& f, V& g) const {
    const V one = Lanes::splat(1.0);
    const V part = r * per_r0, u = Lanes::inverse(part + shift);
    const V q = Lanes::splat(6.0) * power(u, exponent, whole_exponent);
    const V damped = Lanes::inverse(one + q);
    f = damped * rn;
    g = f * back2 * Lanes::fma(alpha * q * damped, part * u, order);
  }
};

// DFT-D2, see math::d2_damped_term.
struct Exponential {
  V s6, steep, slope;
  Exponential(const ColumnSumParameters& p, const PairConstants& pc)
      : s6(Lanes::splat(p.s6)), steep(Lanes::splat(p.steep)), slope(Lanes::splat(p.steep / pc.r0_6)) {}
  void operator()(V r2, V& f, V& g) const {
    const V one = Lanes::splat(1.0);
    const V back = Lanes::inverse_sqrt(r2), r = r2 * back, back2 = back * back;
    const V e = Lanes::exp(Lanes::min(steep - slope * r, Lanes::splat(700.0)));
    const V damped = Lanes::inverse(one + e);
    f = s6 * damped * (back2 * back2 * back2);
    g = f * Lanes::fma(Lanes::splat(-6.0), back2, (e * damped) * (slope * back));
  }
};

// What the runs of one atom give.
struct Sums {
  double energy = 0.0, dedcn = 0.0, dedq = 0.0;
  double f[3] = {0.0, 0.0, 0.0};
  double tensor[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};  // xx yy zz yz xz xy
  int close = 0;                                     // sites less than 1e-6 bohr away, the atom itself included
};

// Sums of a factor g times the vector to the sites, and times its products.
template <bool Virial>
struct Forces {
  V x, y, z, xx, yy, zz, yz, xz, xy;
  Forces() { x = y = z = xx = yy = zz = yz = xz = xy = Lanes::splat(0.0); }
  void add(V g, V dx, V dy, V dz) {
    const V gx = g * dx, gy = g * dy, gz = g * dz;
    x += gx;
    y += gy;
    z += gz;
    if constexpr (Virial) {
      xx = Lanes::fma(gx, dx, xx);
      yy = Lanes::fma(gy, dy, yy);
      zz = Lanes::fma(gz, dz, zz);
      yz = Lanes::fma(gy, dz, yz);
      xz = Lanes::fma(gx, dz, xz);
      xy = Lanes::fma(gx, dy, xy);
    }
  }
  void add_to(Sums& out, double scale, double half) const {
    const V forces[3] = {x, y, z};
    for (int c = 0; c < 3; ++c) out.f[c] += scale * lane_sum(forces[c]);
    if constexpr (Virial) {
      const V tensor[6] = {xx, yy, zz, yz, xz, xy};
      for (int c = 0; c < 6; ++c) out.tensor[c] += half * lane_sum(tensor[c]);
    }
  }
};

template <class F>
void select(bool derivatives, bool virial, F&& f) {
  if (virial) f(std::true_type{}, std::true_type{});
  else if (derivatives) f(std::true_type{}, std::false_type{});
  else f(std::false_type{}, std::false_type{});
}

// The square of the distance from the origin to the parallelogram with the corner (x, y) and the edges (a, 0) and
// (b, c).
double distance2(double x, double y, double a, double b, double c) {
  if (b == 0.0) {
    const double dx = std::max({0.0, x, -(x + a)}), dy = std::max({0.0, y, -(y + c)});
    return dx * dx + dy * dy;
  }
  double least = DBL_MAX;
  const double v = -y / c, u = -(x + v * b) / a;  // the origin, in units of the edges
  if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) return 0.0;
  if (u < 0.0 || u > 1.0) {  // the edge along (b, c) on that side
    const double px = x + (u > 1.0 ? a : 0.0);
    const double t = std::clamp(-(px * b + y * c) / (b * b + c * c), 0.0, 1.0);
    const double dx = px + t * b, dy = y + t * c;
    least = dx * dx + dy * dy;
  }
  if (v < 0.0 || v > 1.0) {  // the edge along (a, 0)
    const double px = x + (v > 1.0 ? b : 0.0), py = y + (v > 1.0 ? c : 0.0);
    const double t = std::clamp(-px / a, 0.0, 1.0);
    const double dx = px + t * a;
    least = std::min(least, dx * dx + py * py);
  }
  return least;
}

// g(t, mask) for the vectors of sites from ``first`` to ``last``; the mask has the lanes that hold one.
template <class G>
__attribute__((always_inline)) inline void over_sites(std::int64_t first, std::int64_t last, const G& g) {
  for (std::int64_t t = first; t < last; t += W) g(t, Lanes::first(static_cast<std::size_t>(std::min(last - t, W))));
}

// The pair term of an atom with the runs of one species. ``w``: the weights of the sites, M arrays of ``stride``.
template <int M, bool Derivatives, bool Virial, class Damping, class Run>
void pair_runs(const std::vector<Run>& runs, const double* x, const double* y, const double* z, const double* w,
               std::size_t stride, const double* u, const double* du, const double* duq, const Damping& damping,
               double limit2, Sums& out) {
  const V cutoff2 = Lanes::splat(limit2), least2 = Lanes::splat(math::kCnExclusionR2);
  V c[M], sum[M];
  int close = 0;
  for (int b = 0; b < M; ++b) {
    c[b] = Lanes::splat(u[b]);
    sum[b] = Lanes::splat(0.0);
  }
  Forces<Virial> forces;
  for (const auto& run : runs) {
    const V xi = Lanes::splat(run.x), yi = Lanes::splat(run.y), zi = Lanes::splat(run.z);
    over_sites(run.first, run.last, [&](std::int64_t t, auto sites) __attribute__((always_inline)) {
      const V dx = Lanes::load(x + t) - xi, dy = Lanes::load(y + t) - yi, dz = Lanes::load(z + t) - zi;
      const V r2 = Lanes::fma(dx, dx, Lanes::fma(dy, dy, dz * dz));
      auto within = Lanes::both(sites, Lanes::at_most(r2, cutoff2));
      const auto same = Lanes::both(within, Lanes::less(r2, least2));
      if (__builtin_expect(Lanes::any(same), 0)) {
        close += Lanes::count(same);
        within = Lanes::except(within, same);
      }
      V f, g;
      damping(r2, f, g);
      f = Lanes::where(within, f);
      const V w0 = Lanes::load(w + t);
      V c6 = c[0] * w0;
      sum[0] = Lanes::fma(w0, f, sum[0]);
      for (int b = 1; b < M; ++b) {
        const V wb = Lanes::load(w + static_cast<std::size_t>(b) * stride + t);
        c6 = Lanes::fma(c[b], wb, c6);
        sum[b] = Lanes::fma(wb, f, sum[b]);
      }
      if constexpr (Derivatives) forces.add(Lanes::where(within, c6 * g), dx, dy, dz);
    });
  }
  for (int b = 0; b < M; ++b) {
    const double s = lane_sum(sum[b]);
    out.energy -= 0.5 * u[b] * s;
    if constexpr (Derivatives) {
      out.dedcn -= du[b] * s;
      if (duq != nullptr) out.dedq -= duq[b] * s;
    }
  }
  if constexpr (Derivatives) forces.add_to(out, 1.0, -0.5);
  out.close += close;
}

}  // namespace

// ------------------------------------------------------------------ the columns

bool AtomColumns::prepare(const Lattice& lattice, const double* x, const std::vector<int>& species, int n_species,
                          double cutoff) {
  const std::size_t n = species.size();
  if (n == 0 || n >= (std::size_t{1} << 31)) return false;
  // The box: a periodic direction has its lattice vector, and an open one a vector at right angles to the other two
  // that is as long as the atoms need.
  double lo[3] = {0.0, 0.0, 0.0}, extent[3] = {1.0, 1.0, 1.0}, spacing[3];
  for (std::size_t k = 0; k < 3; ++k) {
    if (!lattice.pbc[k]) {
      double hi = -DBL_MAX;
      lo[k] = DBL_MAX;
      for (std::size_t i = 0; i < n; ++i) {
        double f = 0.0;
        for (std::size_t c = 0; c < 3; ++c) f += x[3 * i + c] * lattice.inverse[3 * c + k];
        lo[k] = std::min(lo[k], f);
        hi = std::max(hi, f);
      }
      extent[k] = std::max(hi - lo[k], 1.0) * (1.0 + 1.0e-9);
    }
    spacing[k] = lattice.spacing[k] * extent[k];
  }
  std::size_t from[3] = {0, 1, 2};
  std::swap(from[std::max_element(spacing, spacing + 3) - spacing], from[2]);
  double inverse[9], origin[3], norm[3];
  for (std::size_t k = 0; k < 3; ++k) {
    periodic_[k] = lattice.pbc[from[k]];
    origin[k] = lo[from[k]] / extent[from[k]];
    for (std::size_t c = 0; c < 3; ++c) {
      box_[3 * k + c] = lattice.basis[3 * from[k] + c] * extent[from[k]];
      inverse[3 * c + k] = lattice.inverse[3 * c + from[k]] / extent[from[k]];
    }
    norm[k] = std::sqrt(dot(&box_[3 * k], &box_[3 * k]));
  }
  const double *bu = &box_[0], *bv = &box_[3], *bw = &box_[6];
  length_ = norm[2];
  along_u_ = dot(bu, bw) / length_;
  along_v_ = dot(bv, bw) / length_;
  const double uu = dot(bu, bu) - along_u_ * along_u_, uv = dot(bu, bv) - along_u_ * along_v_;
  const double vv = dot(bv, bv) - along_v_ * along_v_;
  edge_u_[0] = std::sqrt(uu);
  edge_v_[0] = uv / edge_u_[0];
  edge_v_[1] = std::sqrt(vv - edge_v_[0] * edge_v_[0]);
  if (std::fabs(edge_v_[0]) < 1.0e-9 * edge_v_[1]) edge_v_[0] = 0.0;  // a rectangle but for the rounding
  if (!(edge_u_[0] > 0.0) || !(edge_v_[1] > 0.0)) return false;

  const double reach = cutoff + kSlack;
  before_ = periodic_[2] ? static_cast<std::int64_t>(std::ceil(reach / length_)) : 0;
  copies_ = 2 * before_ + 1;
  if (static_cast<double>(copies_) * static_cast<double>(n) > kMostSites) return false;
  // Rounding to multiples of this box's unit makes the differences of all sites exact, so that both ends of a pair see
  // the same distance and agree on whether it is within a cutoff.
  double largest = 2.0 * (reach + norm[0] + norm[1] + norm[2]);
  for (std::size_t k = 0; k < 3; ++k) largest += norm[k];
  rounding_ = 1.5 * std::exp2(std::ceil(std::log2(largest)) + 1.0);
  for (double& component : box_) component = rounded(component);

  atom_.resize(n);
#pragma omp parallel for schedule(static)
  for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
    const double* xi = x + 3 * ii;
    Atom& a = atom_[static_cast<std::size_t>(ii)];
    double away[3];
    for (std::size_t k = 0; k < 2; ++k) {
      const double f = xi[0] * inverse[k] + xi[1] * inverse[3 + k] + xi[2] * inverse[6 + k];
      away[k] = periodic_[k] ? std::floor(f) : origin[k];
      (k == 0 ? a.u : a.v) = f - away[k];
    }
    double y[3];
    for (std::size_t c = 0; c < 3; ++c) y[c] = std::fma(-away[0], bu[c], std::fma(-away[1], bv[c], xi[c]));
    const double along = dot(y, bw) / length_;
    away[2] = periodic_[2] ? std::floor(along / length_) : origin[2];
    for (std::size_t c = 0; c < 3; ++c) a.x[c] = rounded(std::fma(-away[2], bw[c], y[c]));
    a.along = dot(a.x, bw) / length_;
  }

  species_.assign(species.begin(), species.end());
  place_.resize(n);
  std::vector<std::vector<std::int32_t>> members(static_cast<std::size_t>(n_species));
  for (std::size_t i = 0; i < n; ++i) {
    members[static_cast<std::size_t>(species[i])].push_back(static_cast<std::int32_t>(i));
  }
  grid_.resize(static_cast<std::size_t>(n_species));
  order_.clear();
  columns_ = 0;
  const double volume = edge_u_[0] * edge_v_[1] * length_;
  double looked_at = 0.0;
  for (std::size_t t = 0; t < grid_.size(); ++t) {
    Grid& g = grid_[t];
    g.atoms = static_cast<std::int64_t>(members[t].size());
    if (g.atoms == 0) continue;
    sort(g, members[t], std::cbrt(kAtomsPerWidth * volume / static_cast<double>(g.atoms)));
    for (std::size_t m = 0; m < g.atom.size(); ++m) {
      place_[static_cast<std::size_t>(g.atom[m])] = static_cast<std::int32_t>(m);
    }
    order_.insert(order_.end(), g.atom.begin(), g.atom.end());
    columns_ += static_cast<std::size_t>(g.nu) * static_cast<std::size_t>(g.nv);
    const double across_u = volume / length_ / std::hypot(edge_v_[0], edge_v_[1]);
    double of_u = 2.0 * reach / across_u * g.nu + 2.0, of_v = 2.0 * reach / edge_v_[1] * g.nv + 2.0;
    if (!periodic_[0]) of_u = std::min<double>(of_u, g.nu);
    if (!periodic_[1]) of_v = std::min<double>(of_v, g.nv);
    looked_at += of_u * of_v;
  }
  return looked_at <= kMostColumns;
}

void AtomColumns::sort(Grid& g, const std::vector<std::int32_t>& members, double width) {
  const std::size_t n = members.size();
  const double across_u = edge_u_[0] * edge_v_[1] / std::hypot(edge_v_[0], edge_v_[1]);
  const double most = std::min(4.0 * static_cast<double>(n), 32768.0);
  const auto divide = [&](double across) {
    return static_cast<int>(std::clamp(std::round(across / width), 1.0, most));
  };
  g.nu = divide(across_u);
  g.nv = divide(edge_v_[1]);
  while (static_cast<double>(g.nu) * g.nv > 4.0 * static_cast<double>(n) + 16.0) (g.nu > g.nv ? g.nu : g.nv) /= 2;
  const std::size_t columns = static_cast<std::size_t>(g.nu) * static_cast<std::size_t>(g.nv);
  const auto place = [](double f, int bins) {
    const double at = f * bins;
    return at >= bins ? bins - 1 : at > 0.0 ? static_cast<int>(at) : 0;
  };
  // atoms by column, then by bin: a column has as many bins along w as atoms
  g.column.assign(columns + 1, 0);
  g.bin.resize(n);
  for (std::size_t m = 0; m < n; ++m) {
    const Atom& a = atom_[static_cast<std::size_t>(members[m])];
    const std::size_t c = static_cast<std::size_t>(place(a.u, g.nu)) * static_cast<std::size_t>(g.nv) +
                          static_cast<std::size_t>(place(a.v, g.nv));
    g.bin[m] = static_cast<std::int64_t>(c);
    g.column[c + 1] += 1;
  }
  for (std::size_t c = 0; c < columns; ++c) g.column[c + 1] += g.column[c];
  g.atom.resize(n);
  {
    std::vector<std::int64_t> next(g.column.begin(), g.column.end() - 1);
    for (std::size_t m = 0; m < n; ++m) {
      g.atom[static_cast<std::size_t>(next[static_cast<std::size_t>(g.bin[m])]++)] = members[m];
    }
  }
  const std::size_t sites = n * static_cast<std::size_t>(copies_);
  g.start.resize(sites + columns);
  for (auto* v : {&g.x, &g.y, &g.z}) v->resize(sites + Lanes::W);
#pragma omp parallel for schedule(static) if (n > 2048)
  for (std::int64_t cc = 0; cc < static_cast<std::int64_t>(columns); ++cc) {
    const auto c = static_cast<std::size_t>(cc);
    const std::int64_t begin = g.column[c], count = g.column[c + 1] - begin;
    std::int32_t* atoms = g.atom.data() + begin;
    const auto along = [&](std::int32_t i) { return atom_[static_cast<std::size_t>(i)].along; };
    std::sort(atoms, atoms + count, [&](std::int32_t i, std::int32_t j) {
      return along(i) < along(j) || (along(i) == along(j) && i < j);
    });
    // start[b]: the first site in bin b or above, over all copies; a column without atoms has one entry
    std::int64_t* start = g.start.data() + begin * copies_ + cc;
    const std::int64_t base = begin * copies_;
    std::int64_t k = 0;
    for (std::int64_t b = 0; b < count; ++b) {
      while (k < count && place(along(atoms[k]) / length_, static_cast<int>(count)) < b) ++k;
      for (std::int64_t copy = 0; copy < copies_; ++copy) start[copy * count + b] = base + copy * count + k;
    }
    start[copies_ * count] = base + copies_ * count;
    for (std::int64_t copy = 0; copy < copies_; ++copy) {
      const double boxes = static_cast<double>(copy - before_);
      double shift[3];
      for (std::size_t d = 0; d < 3; ++d) shift[d] = boxes * box_[6 + d];
      for (std::int64_t m = 0; m < count; ++m) {
        const Atom& a = atom_[static_cast<std::size_t>(atoms[m])];
        const auto site = static_cast<std::size_t>(base + copy * count + m);
        g.x[site] = a.x[0] + shift[0];
        g.y[site] = a.x[1] + shift[1];
        g.z[site] = a.x[2] + shift[2];
      }
    }
  }
}

void AtomColumns::spread(const Grid& g, const double* values, std::size_t stride, double* out) const {
  const std::int64_t columns = static_cast<std::int64_t>(g.nu) * g.nv;
#pragma omp parallel for schedule(static) if (g.atoms > 2048)
  for (std::int64_t c = 0; c < columns; ++c) {
    const std::int64_t begin = g.column[static_cast<std::size_t>(c)];
    const std::int64_t count = g.column[static_cast<std::size_t>(c) + 1] - begin;
    double* to = out + begin * copies_;
    for (std::int64_t m = 0; m < count; ++m) {
      to[m] = values[stride * static_cast<std::size_t>(g.atom[static_cast<std::size_t>(begin + m)])];
    }
    for (std::int64_t copy = 1; copy < copies_; ++copy) std::copy(to, to + count, to + copy * count);
  }
}

void AtomColumns::find_runs(const Atom& a, const Grid& g, double reach, std::vector<Run>& runs) const {
  runs.clear();
  const double reach2 = reach * reach;
  const double eu = edge_u_[0] / g.nu, evx = edge_v_[0] / g.nv, evy = edge_v_[1] / g.nv;
  const double at_u = a.u * g.nu, at_v = a.v * g.nv;
  auto v0 = static_cast<std::int64_t>(std::floor(at_v - reach / evy));
  auto v1 = static_cast<std::int64_t>(std::floor(at_v + reach / evy));
  if (!periodic_[1]) {
    v0 = std::max<std::int64_t>(v0, 0);
    v1 = std::min<std::int64_t>(v1, g.nv - 1);
  }
  for (std::int64_t v = v0; v <= v1; ++v) {
    const double row = static_cast<double>(v) - at_v;  // the strip of the columns (., v), from the atom
    const double y = row * evy, past = std::max({0.0, y, -(y + evy)});
    if (past > reach) continue;
    const double wide = std::sqrt(reach2 - past * past);
    const double x0 = row * evx, x1 = (row + 1.0) * evx;
    auto u0 = static_cast<std::int64_t>(std::ceil((-wide - std::max(x0, x1)) / eu + at_u - 1.0));
    auto u1 = static_cast<std::int64_t>(std::floor((wide - std::min(x0, x1)) / eu + at_u));
    if (!periodic_[0]) {
      u0 = std::max<std::int64_t>(u0, 0);
      u1 = std::min<std::int64_t>(u1, g.nu - 1);
    }
    const std::int64_t of_b = periodic_[1] ? floor_div(v, g.nv) : 0;
    while (u0 <= u1) {  // the columns of one copy of the box
      const std::int64_t of_a = periodic_[0] ? floor_div(u0, g.nu) : 0;
      const std::int64_t end = std::min(u1 + 1, (of_a + 1) * g.nu);
      // move the atom by a lattice vector: these columns are in the box then, and so is its place along w
      double along = a.along - static_cast<double>(of_a) * along_u_ - static_cast<double>(of_b) * along_v_;
      const double of_c = periodic_[2] ? std::floor(along / length_) : 0.0;
      along -= of_c * length_;
      Run run{0, 0, a.x[0], a.x[1], a.x[2], 0, v};
      double* to[3] = {&run.x, &run.y, &run.z};
      for (std::size_t d = 0; d < 3; ++d) {
        *to[d] -= static_cast<double>(of_a) * box_[d] + static_cast<double>(of_b) * box_[3 + d] + of_c * box_[6 + d];
      }
      for (std::int64_t u = u0, c = (u0 - of_a * g.nu) * g.nv + (v - of_b * g.nv); u < end; ++u, c += g.nv) {
        const std::int64_t begin = g.column[static_cast<std::size_t>(c)];
        const std::int64_t count = g.column[static_cast<std::size_t>(c) + 1] - begin;
        if (count == 0) continue;
        const double away2 = distance2((static_cast<double>(u) - at_u) * eu + x0, y, eu, evx, evy);
        if (away2 > reach2) continue;
        const double half = std::sqrt(reach2 - away2), per_bin = static_cast<double>(count) / length_;
        const double below = static_cast<double>(before_ * count), bins = static_cast<double>(copies_ * count);
        const double b0 = std::max((along - half) * per_bin + below, 0.0);
        const double b1 = std::min((along + half) * per_bin + below + 1.0, bins);
        if (b0 > bins || b1 < 0.0) continue;
        const std::int64_t* start = g.start.data() + begin * copies_ + c;
        run.first = start[static_cast<std::int64_t>(b0)];
        run.last = start[static_cast<std::int64_t>(b1)];
        run.column = c;
        if (run.first < run.last) runs.push_back(run);
      }
      u0 = end;
    }
  }
}

// ------------------------------------------------------------------ the sums

bool HostColumnSums::count(const AtomColumns& columns, const ColumnSumParameters& p, double* cn) {
  const double reach = std::sqrt(p.cn_cutoff2) + kSlack;
  const std::vector<std::int32_t>& order = columns.order();
  bool coincident = false;
#pragma omp parallel reduction(|| : coincident)
  {
    std::vector<AtomColumns::Run> runs;
#pragma omp for schedule(dynamic, 8)
    for (std::int64_t k = 0; k < static_cast<std::int64_t>(order.size()); ++k) {
      const auto i = static_cast<std::size_t>(order[static_cast<std::size_t>(k)]);
      const V cutoff2 = Lanes::splat(p.cn_cutoff2), least2 = Lanes::splat(math::kCnExclusionR2);
      const V one = Lanes::splat(1.0), steep = Lanes::splat(math::kKcn);
      double total = 0.0;
      int close = 0;
      for (std::size_t t = 0; t < columns.grids().size(); ++t) {
        const AtomColumns::Grid& g = columns.grids()[t];
        if (g.atoms == 0) continue;
        columns.find_runs(columns.atom(i), g, reach, runs);
        const double rc = p.pair[static_cast<std::size_t>(columns.species(i) * p.n_species) + t].rc_cn;
        const V krc = Lanes::splat(math::kKcn * rc);
        V sum = Lanes::splat(0.0);
        for (const auto& run : runs) {
          const V xi = Lanes::splat(run.x), yi = Lanes::splat(run.y), zi = Lanes::splat(run.z);
          over_sites(run.first, run.last, [&](std::int64_t at, auto sites) __attribute__((always_inline)) {
            const V dx = Lanes::load(g.x.data() + at) - xi, dy = Lanes::load(g.y.data() + at) - yi;
            const V dz = Lanes::load(g.z.data() + at) - zi;
            const V r2 = Lanes::fma(dx, dx, Lanes::fma(dy, dy, dz * dz));
            auto within = Lanes::both(sites, Lanes::at_most(r2, cutoff2));
            const auto same = Lanes::both(within, Lanes::less(r2, least2));
            if (__builtin_expect(Lanes::any(same), 0)) {
              close += Lanes::count(same);
              within = Lanes::except(within, same);
            }
            const V e = Lanes::exp(Lanes::fma(krc, -Lanes::inverse_sqrt(r2), steep));
            sum += Lanes::where(within, Lanes::inverse(one + e));
          });
        }
        total += lane_sum(sum);
      }
      cn[i] = total;
      if (close != 1) coincident = true;  // itself
    }
  }
  return coincident;
}

bool HostColumnSums::add_pair_term(const AtomColumns& columns, const ColumnSumParameters& p,
                                   const ContractedWeights& c, bool derivatives, bool virial, double* energy,
                                   double* dedcn, double* dedq, double* gradient, double* tensors) {
  const std::size_t n = columns.atoms(), S = columns.grids().size();
  value_.resize(S);
  for (std::size_t t = 0; t < S; ++t) {
    const AtomColumns::Grid& g = columns.grids()[t];
    if (g.atoms == 0) continue;
    const auto references = static_cast<std::size_t>(c.nref[t]);
    const std::size_t stride = columns.sites(g) + Lanes::W;
    value_[t].resize(references * stride);
    for (std::size_t b = 0; b < references; ++b) columns.spread(g, c.w + b, c.pad, value_[t].data() + b * stride);
  }
  const double reach = std::sqrt(p.disp2_cutoff2) + kSlack;
  const std::vector<std::int32_t>& order = columns.order();
  bool coincident = false;
  const auto sums = [&](auto with_derivatives, auto with_virial, auto damping_of) {
    constexpr bool D = decltype(with_derivatives)::value, Virial = decltype(with_virial)::value;
#pragma omp parallel reduction(|| : coincident)
    {
      std::vector<AtomColumns::Run> runs;
#pragma omp for schedule(dynamic, 8)
      for (std::int64_t k = 0; k < static_cast<std::int64_t>(order.size()); ++k) {
        const auto i = static_cast<std::size_t>(order[static_cast<std::size_t>(k)]);
        Sums out;
        for (std::size_t t = 0; t < columns.grids().size(); ++t) {
          const AtomColumns::Grid& g = columns.grids()[t];
          if (g.atoms == 0) continue;
          columns.find_runs(columns.atom(i), g, reach, runs);
          const auto damping = damping_of(p.pair[static_cast<std::size_t>(columns.species(i) * p.n_species) + t]);
          const std::size_t row = (i * S + t) * c.pad;
          with_references(c.nref[t], [&](auto m) {
            pair_runs<decltype(m)::value, D, Virial>(runs, g.x.data(), g.y.data(), g.z.data(), value_[t].data(),
                                                     columns.sites(g) + Lanes::W, c.u + row, D ? c.du + row : nullptr,
                                                     D && c.duq != nullptr ? c.duq + row : nullptr, damping,
                                                     p.disp2_cutoff2, out);
          });
        }
        energy[i] += out.energy;
        if (D) {
          dedcn[i] += out.dedcn;
          if (c.duq != nullptr) dedq[i] += out.dedq;
          for (std::size_t d = 0; d < 3; ++d) gradient[3 * i + d] += out.f[d];
        }
        if (Virial) {
          for (std::size_t d = 0; d < 6; ++d) tensors[d * n + i] += out.tensor[d];
        }
        if (out.close != 1) coincident = true;  // itself
      }
    }
  };
  select(derivatives, virial, [&](auto d, auto v) {
    if (p.damping == 0) sums(d, v, [&](const PairConstants& pc) { return Rational(p, pc); });
    else if (p.damping == 2) sums(d, v, [&](const PairConstants& pc) { return Exponential(p, pc); });
    else sums(d, v, [&](const PairConstants& pc) { return Zero(p, pc); });
  });
  return coincident;
}

void HostColumnSums::add_counting_term(const AtomColumns& columns, const ColumnSumParameters& p, const double* dedcn,
                                       bool virial, double* gradient, double* tensors) {
  const std::size_t n = columns.atoms(), S = columns.grids().size();
  value_.resize(S);
  for (std::size_t t = 0; t < S; ++t) {
    const AtomColumns::Grid& g = columns.grids()[t];
    if (g.atoms == 0) continue;
    value_[t].resize(std::max(value_[t].size(), columns.sites(g) + Lanes::W));
    columns.spread(g, dedcn, 1, value_[t].data());
  }
  const double reach = std::sqrt(p.cn_cutoff2) + kSlack;
  const std::vector<std::int32_t>& order = columns.order();
  select(true, virial, [&](auto, auto with_virial) {
    constexpr bool Virial = decltype(with_virial)::value;
#pragma omp parallel
    {
      std::vector<AtomColumns::Run> runs;
#pragma omp for schedule(dynamic, 8)
      for (std::int64_t k = 0; k < static_cast<std::int64_t>(order.size()); ++k) {
        const auto i = static_cast<std::size_t>(order[static_cast<std::size_t>(k)]);
        const V cutoff2 = Lanes::splat(p.cn_cutoff2), least2 = Lanes::splat(math::kCnExclusionR2);
        const V one = Lanes::splat(1.0), steep = Lanes::splat(math::kKcn), own = Lanes::splat(dedcn[i]);
        Sums out;
        for (std::size_t t = 0; t < columns.grids().size(); ++t) {
          const AtomColumns::Grid& g = columns.grids()[t];
          if (g.atoms == 0) continue;
          columns.find_runs(columns.atom(i), g, reach, runs);
          const double rc = p.pair[static_cast<std::size_t>(columns.species(i) * p.n_species) + t].rc_cn;
          const V krc = Lanes::splat(math::kKcn * rc);
          const double* of_site = value_[t].data();
          Forces<Virial> forces;
          for (const auto& run : runs) {
            const V xi = Lanes::splat(run.x), yi = Lanes::splat(run.y), zi = Lanes::splat(run.z);
            over_sites(run.first, run.last, [&](std::int64_t at, auto sites) __attribute__((always_inline)) {
              const V dx = Lanes::load(g.x.data() + at) - xi, dy = Lanes::load(g.y.data() + at) - yi;
              const V dz = Lanes::load(g.z.data() + at) - zi;
              const V r2 = Lanes::fma(dx, dx, Lanes::fma(dy, dy, dz * dz));
              const auto within =
                  Lanes::both(Lanes::both(sites, Lanes::at_most(r2, cutoff2)), Lanes::at_most(least2, r2));
              const V back = Lanes::inverse_sqrt(r2), part = krc * back;
              const V e = Lanes::exp(steep - part);
              const V cf = Lanes::inverse(one + e);
              const V slope = (cf * cf) * e * (part * (back * back));  // -(dcf/dr) / r
              forces.add(Lanes::where(within, (own + Lanes::load(of_site + at)) * slope), dx, dy, dz);
            });
          }
          forces.add_to(out, 1.0, -0.5);
        }
        for (std::size_t d = 0; d < 3; ++d) gradient[3 * i + d] += out.f[d];
        if (Virial) {
          for (std::size_t d = 0; d < 6; ++d) tensors[d * n + i] += out.tensor[d];
        }
      }
    }
  });
}

// ------------------------------------------------------------------ the coordination numbers of D4

namespace {

constexpr double kSqrtPi = 1.7724538509055159;
constexpr double kSteep = 7.5;         // of erfc(kSteep (r / rc - 1)) / 2
constexpr double kLastRadius = 1.853;  // in units of rc, beyond which this is less than 1e-19

// The cutoff of the pairs of two species, and the largest of them all.
double counted_reach(const ErfCountParameters& p, double rc) {
  return std::min(kLastRadius * rc, std::sqrt(std::max(p.cn_cutoff2, p.raw_cutoff2)));
}

}  // namespace

double HostColumnSums::erf_reach(const ErfCountParameters& p) {
  double reach = 0.0;
  for (int k = 0; k < p.n_species * p.n_species; ++k) reach = std::max(reach, counted_reach(p, p.pair[k].rc_cn));
  return reach;
}

bool HostColumnSums::count_erf(const AtomColumns& columns, const ErfCountParameters& p, double* cn, double* raw) {
  const ErrorFunctionTables& tables = ErrorFunctionTables::get();
  const double *near = tables.near[0][0], *far = tables.far[0][0];
  const std::vector<std::int32_t>& order = columns.order();
  bool coincident = false;
#pragma omp parallel reduction(|| : coincident)
  {
    std::vector<AtomColumns::Run> runs;
#pragma omp for schedule(dynamic, 8)
    for (std::int64_t k = 0; k < static_cast<std::int64_t>(order.size()); ++k) {
      const auto i = static_cast<std::size_t>(order[static_cast<std::size_t>(k)]);
      const V cn2 = Lanes::splat(p.cn_cutoff2), raw2 = Lanes::splat(p.raw_cutoff2);
      const V least2 = Lanes::splat(math::kCnExclusionR2), half = Lanes::splat(0.5), one = Lanes::splat(1.0);
      const V split = Lanes::splat(ErrorFunctionTables::kSplit), shift = Lanes::splat(ErrorFunctionTables::kShift);
      const V last = Lanes::splat(ErrorFunctionTables::kEnd), steep = Lanes::splat(kSteep);
      double weighted = 0.0, plain = 0.0;
      int close = 0;
      for (std::size_t t = 0; t < columns.grids().size(); ++t) {
        const AtomColumns::Grid& g = columns.grids()[t];
        if (g.atoms == 0) continue;
        const PairConstants& pc = p.pair[static_cast<std::size_t>(columns.species(i) * p.n_species) + t];
        const double reach = counted_reach(p, pc.rc_cn);
        columns.find_runs(columns.atom(i), g, reach + kSlack, runs);
        const V per_rc = Lanes::splat(kSteep / pc.rc_cn), reach2 = Lanes::splat(reach * reach);
        V sum = Lanes::splat(0.0), sum_raw = Lanes::splat(0.0);
        for (const auto& run : runs) {
          const V xi = Lanes::splat(run.x), yi = Lanes::splat(run.y), zi = Lanes::splat(run.z);
          over_sites(run.first, run.last, [&](std::int64_t at, auto sites) __attribute__((always_inline)) {
            const V dx = Lanes::load(g.x.data() + at) - xi, dy = Lanes::load(g.y.data() + at) - yi;
            const V dz = Lanes::load(g.z.data() + at) - zi;
            const V r2 = Lanes::fma(dx, dx, Lanes::fma(dy, dy, dz * dz));
            auto within = Lanes::both(sites, Lanes::at_most(r2, reach2));
            const auto same = Lanes::both(within, Lanes::less(r2, least2));
            if (__builtin_expect(Lanes::any(same), 0)) {
              close += Lanes::count(same);
              within = Lanes::except(within, same);
            }
            if (!Lanes::any(within)) return;
            // erfc(y) / 2: 1 / 2 - y F(y^2) / 2 near zero, else |y| E(y^2) / 2, or what that leaves of one
            const V y = Lanes::fma(per_rc, Lanes::sqrt(r2), -steep), u = y * y;
            const V tail = half * Lanes::max(y, -y) *
                           Lanes::far_polynomial<ErrorFunctionTables::kFar>(Lanes::min(u, last) - shift, far);
            const V middle = half - half * y * Lanes::near_polynomial<ErrorFunctionTables::kNear>(u, near);
            const V outside = Lanes::pick(Lanes::less(y, Lanes::splat(0.0)), one - tail, tail);
            const V count = Lanes::where(within, Lanes::pick(Lanes::less(u, split), middle, outside));
            sum += Lanes::where(Lanes::at_most(r2, cn2), count);
            sum_raw += Lanes::where(Lanes::at_most(r2, raw2), count);
          });
        }
        weighted += pc.aux * lane_sum(sum);
        plain += lane_sum(sum_raw);
      }
      cn[i] = weighted;
      raw[i] = plain;
      if (close != 1) coincident = true;  // itself
    }
  }
  return coincident;
}

void HostColumnSums::add_erf_counting_term(const AtomColumns& columns, const ErfCountParameters& p,
                                           const double* dedcn, const double* dedraw, bool virial, double* gradient,
                                           double* tensors) {
  const std::size_t n = columns.atoms(), S = columns.grids().size();
  value_.resize(S);
  for (std::size_t t = 0; t < S; ++t) {
    const AtomColumns::Grid& g = columns.grids()[t];
    if (g.atoms == 0) continue;
    const std::size_t stride = columns.sites(g) + Lanes::W;
    value_[t].resize(std::max(value_[t].size(), 2 * stride));
    columns.spread(g, dedcn, 1, value_[t].data());
    columns.spread(g, dedraw, 1, value_[t].data() + stride);
  }
  const std::vector<std::int32_t>& order = columns.order();
  select(true, virial, [&](auto, auto with_virial) {
    constexpr bool Virial = decltype(with_virial)::value;
#pragma omp parallel
    {
      std::vector<AtomColumns::Run> runs;
#pragma omp for schedule(dynamic, 8)
      for (std::int64_t k = 0; k < static_cast<std::int64_t>(order.size()); ++k) {
        const auto i = static_cast<std::size_t>(order[static_cast<std::size_t>(k)]);
        const V cn2 = Lanes::splat(p.cn_cutoff2), raw2 = Lanes::splat(p.raw_cutoff2);
        const V least2 = Lanes::splat(math::kCnExclusionR2), steep = Lanes::splat(kSteep);
        const V own = Lanes::splat(dedcn[i]), own_raw = Lanes::splat(dedraw[i]);
        Sums out;
        for (std::size_t t = 0; t < S; ++t) {
          const AtomColumns::Grid& g = columns.grids()[t];
          if (g.atoms == 0) continue;
          const PairConstants& pc = p.pair[static_cast<std::size_t>(columns.species(i) * p.n_species) + t];
          const double reach = counted_reach(p, pc.rc_cn);
          columns.find_runs(columns.atom(i), g, reach + kSlack, runs);
          const V per_rc = Lanes::splat(kSteep / pc.rc_cn), reach2 = Lanes::splat(reach * reach);
          const V weight = Lanes::splat(pc.aux), height = Lanes::splat(kSteep / (kSqrtPi * pc.rc_cn));
          const double *of_site = value_[t].data(), *of_site_raw = of_site + columns.sites(g) + Lanes::W;
          Forces<Virial> forces;
          for (const auto& run : runs) {
            const V xi = Lanes::splat(run.x), yi = Lanes::splat(run.y), zi = Lanes::splat(run.z);
            over_sites(run.first, run.last, [&](std::int64_t at, auto sites) __attribute__((always_inline)) {
              const V dx = Lanes::load(g.x.data() + at) - xi, dy = Lanes::load(g.y.data() + at) - yi;
              const V dz = Lanes::load(g.z.data() + at) - zi;
              const V r2 = Lanes::fma(dx, dx, Lanes::fma(dy, dy, dz * dz));
              const auto within =
                  Lanes::both(Lanes::both(sites, Lanes::at_most(r2, reach2)), Lanes::at_most(least2, r2));
              if (!Lanes::any(within)) return;
              const V back = Lanes::inverse_sqrt(r2), y = Lanes::fma(per_rc, r2 * back, -steep);
              const V slope = height * Lanes::exp(-(y * y)) * back;  // -(dcf/dr) / r
              const V ends = Lanes::where(Lanes::at_most(r2, cn2), weight * (own + Lanes::load(of_site + at))) +
                             Lanes::where(Lanes::at_most(r2, raw2), own_raw + Lanes::load(of_site_raw + at));
              forces.add(Lanes::where(within, ends * slope), dx, dy, dz);
            });
          }
          forces.add_to(out, 1.0, -0.5);
        }
        for (std::size_t d = 0; d < 3; ++d) gradient[3 * i + d] += out.f[d];
        if (Virial) {
          for (std::size_t d = 0; d < 6; ++d) tensors[d * n + i] += out.tensor[d];
        }
      }
    }
  });
}

}  // namespace vanderfast
