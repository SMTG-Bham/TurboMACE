#include "host_triangles.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <memory>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "host_lanes.hpp"

namespace vanderfast {

namespace {

using V = Lanes::V;
using M = Lanes::M;
constexpr std::size_t W = Lanes::W;
constexpr double kUsualExponent = 16.0;
constexpr int kMostReferences = 8;
constexpr double kFarAway = 1.0e30;  // where the lanes without a site are, bohr

// The unit of the sums: hartree (and per bohr) for energies, dE/dCN and gradients below 8. That of the virial grows
// with the number of atoms, such that each has more than 1/8 hartree.
constexpr double kUnit = 0x1p-60, kLargest = 4.0;
double virial_unit(std::size_t atoms) {
  return std::ldexp(kUnit, std::max(std::ilogb(static_cast<double>(atoms)) - 5, 0));
}

// The powers of 1 / r that the term takes of a side.
template <class L>
struct Side {
  typename L::V r2, r3;  // 1 / r^2 and 1 / r^3
  typename L::V damp;    // 1 / r^(exponent / 3)
};

template <class L, bool Usual>
__attribute__((always_inline)) inline Side<L> side(typename L::V r2, typename L::V t, double exponent) {  // r^(-1/3)
  const auto t2 = t * t, t4 = t2 * t2, t8 = t4 * t4;
  Side<L> out{t4 * t2, t8 * t, t8 * t8};
  if constexpr (!Usual) {
    typename L::T lane[L::W];
    L::store(lane, r2);
    for (auto& value : lane) value = static_cast<typename L::T>(std::pow(value, -exponent / 6.0));
    out.damp = L::load(lane);
  }
  return out;
}

// Arrays of numbers of one length, aligned to vectors.
template <class T>
class Table {
 public:
  void reserve(std::size_t arrays, std::size_t length) {
    constexpr std::size_t line = 64 / sizeof(T);
    length = (length + line - 1) / line * line;
    if (arrays <= arrays_ && length <= stride_) return;
    arrays_ = std::max(arrays, arrays_);
    stride_ = std::max(length + length / 4 / line * line, stride_);
    stride_ += stride_ % (64 * line) == 0 ? 2 * line : 0;  // no multiple of a page, whose arrays would share cache sets
    memory_.reset(new T[arrays_ * stride_ + line]);
    const auto at = reinterpret_cast<std::uintptr_t>(memory_.get());
    base_ = memory_.get() + (64 - at % 64) % 64 / sizeof(T);
  }
  T* operator[](std::size_t k) const noexcept { return base_ + k * stride_; }

 private:
  std::unique_ptr<T[]> memory_;
  T* base_ = nullptr;
  std::size_t arrays_ = 0, stride_ = 0;
};

// Weights of references far from the coordination number are tiny. Single precision takes those below this as zero: a
// product of two others is a normal number, where arithmetic with subnormal ones takes a hundred times as long.
constexpr double kLeast = 1.0e-18;

// The terms that a sum in single precision takes before it is added to one in double. The error of a sum of floats
// grows faster than their number.
constexpr std::size_t kLongestSum = 64;

template <class T>
double normal(double x) {
  return sizeof(T) == 4 && std::fabs(x) < kLeast ? 0.0 : x;
}

// The sites of one species around a centre; ``end`` - ``first`` is a whole number of vectors.
struct Section {
  int species;
  std::size_t first, last, end;
};

enum Field : std::size_t { kX, kY, kZ, kR2, kInverse2, kStrength, kDamp, kByCentre, kBySite, kWeights };
constexpr std::size_t kSlopes = kWeights + kMostReferences, kFields = kSlopes + kMostReferences;
enum Sum : std::size_t { kA, kBx, kBy, kBz, kShare, kG, kSums };

// The sites around a centre, with the sides from it and the sums over their triangles.
struct Centre {
  Table<double> fields, sums;
  Table<float> single, part;  // copies of the fields, and the sums over a block, for SingleLanes
  std::vector<std::int32_t> atom;  // of each site, -1 without one
  std::vector<Section> sections;
  std::vector<AtomColumns::Run> runs;
  std::size_t sites = 0;     // with the lanes that fill up vectors
  std::size_t capacity = 0;  // of the arrays

  // ``lanes``: of the vectors that the loop over the triangles takes
  void collect(const AtomColumns& columns, std::size_t i, const TriangleParameters& p, double reach, std::size_t lanes);
  void copy(int references, bool derivatives);
  template <bool Usual>
  void prepare(std::size_t i, const TriangleParameters& p, const TriangleWeights& weights, const double* damp,
               bool derivatives);
};

// Calls f(column begin, atoms of the column, run, back) for the runs whose atoms come after the atom ``place`` in the
// order of its species, or are in its column. The direction of every other run and row is reversed, so that consecutive
// sites stay close to each other.
template <class F>
void for_later_runs(const AtomColumns::Grid& g, const std::vector<AtomColumns::Run>& runs, std::int64_t place, F&& f) {
  bool back = false, row_back = false;
  for (std::size_t a = 0, b; a < runs.size(); a = b, row_back = !row_back) {
    for (b = a; b < runs.size() && runs[b].row == runs[a].row;) ++b;
    for (std::size_t k = a; k < b; ++k) {
      const AtomColumns::Run& run = runs[row_back ? b - 1 - (k - a) : k];
      const std::int64_t begin = g.column[static_cast<std::size_t>(run.column)];
      const std::int64_t count = g.column[static_cast<std::size_t>(run.column) + 1] - begin;
      if (begin + count <= place) continue;
      f(begin, count, run, back);
      back = !back;
    }
  }
}

void Centre::collect(const AtomColumns& columns, std::size_t i, const TriangleParameters& p, double reach,
                     std::size_t lanes) {
  const int si = columns.species(i);
  sections.clear();
  sites = 0;
  for (int t = si; t < p.n_species; ++t) {
    const AtomColumns::Grid& g = columns.grids()[static_cast<std::size_t>(t)];
    if (g.atoms == 0) continue;
    columns.find_runs(columns.atom(i), g, reach, runs);
    const std::int64_t place = t == si ? columns.place(i) : -1;
    std::size_t most = 0;
    for (const auto& run : runs) most += static_cast<std::size_t>(run.last - run.first);
    // room for these sites behind the ones there are
    if (atom.size() < sites + most + lanes) atom.resize((sites + most + lanes) * 3 / 2);
    if (sites + most + lanes > capacity) {
      Table<double> larger;
      capacity = (sites + most + lanes) * 3 / 2;
      larger.reserve(kFields, capacity);
      for (std::size_t f : {kX, kY, kZ, kR2}) std::copy(fields[f], fields[f] + sites, larger[f]);
      fields = std::move(larger);
      sums.reserve(kSums, capacity);
    }
    double *x = fields[kX], *y = fields[kY], *z = fields[kZ], *r2 = fields[kR2];
    std::size_t k = sites;
    for_later_runs(g, runs, place, [&](std::int64_t begin, std::int64_t count, const AtomColumns::Run& run, bool back) {
      const std::int64_t base = begin * columns.copies(), step = back ? -1 : 1;
      std::int64_t s = back ? run.last - 1 : run.first, m = (s - base) % count;
      for (std::int64_t left = run.last - run.first; left > 0; --left, s += step) {
        const double dx = g.x[static_cast<std::size_t>(s)] - run.x, dy = g.y[static_cast<std::size_t>(s)] - run.y;
        const double dz = g.z[static_cast<std::size_t>(s)] - run.z, square = dx * dx + dy * dy + dz * dz;
        const std::int64_t at = begin + m;
        m += step;
        if (m == count) m = 0;
        if (m < 0) m = count - 1;
        // of two images of the same atom, the first one has the lower coordinates
        const bool above = dx > 0.0 || (dx == 0.0 && (dy > 0.0 || (dy == 0.0 && dz > 0.0)));
        const bool later = at > place || (at == place && above);
        x[k] = dx, y[k] = dy, z[k] = dz, r2[k] = square;
        atom[k] = g.atom[static_cast<std::size_t>(at)];
        k += later && square <= p.cutoff2 && square >= DBL_EPSILON;
      }
    });
    if (k == sites) continue;
    const std::size_t end = (k + lanes - 1) / lanes * lanes;
    for (std::size_t s = k; s < end; ++s) {
      x[s] = kFarAway, y[s] = z[s] = 0.0, r2[s] = 1.0;
      atom[s] = -1;
    }
    sections.push_back({t, sites, k, end});
    sites = end;
  }
}

template <bool Usual>
void Centre::prepare(std::size_t i, const TriangleParameters& p, const TriangleWeights& weights, const double* damp,
                     bool derivatives) {
  const auto S = static_cast<std::size_t>(p.n_species);
  for (const Section& section : sections) {
    const auto t = static_cast<std::size_t>(section.species);
    const auto references = static_cast<std::size_t>(p.nref[t]);
    for (std::size_t s = section.first; s < section.end; ++s) {
      const bool there = atom[s] >= 0;
      const std::size_t from = there ? static_cast<std::size_t>(atom[s]) * weights.pad : 0;
      for (std::size_t b = 0; b < references; ++b) fields[kWeights + b][s] = there ? weights.w[from + b] : 0.0;
      if (!derivatives) continue;
      for (std::size_t b = 0; b < references; ++b) fields[kSlopes + b][s] = there ? weights.dw[from + b] : 0.0;
    }
    const double* u = weights.u + (i * S + t) * weights.pad;
    const double* du = derivatives ? weights.du + (i * S + t) * weights.pad : nullptr;
    const V radius = Lanes::splat(damp[t]), floor = Lanes::splat(p.c6_floor), zero = Lanes::splat(0.0);
    for (std::size_t s = section.first; s < section.end; s += W) {
      V c6 = zero, by_centre = zero, by_site = zero;
      for (std::size_t b = 0; b < references; ++b) {
        const V w = Lanes::load(fields[kWeights + b] + s);
        c6 = Lanes::fma(Lanes::splat(u[b]), w, c6);
        if (!derivatives) continue;
        by_centre = Lanes::fma(Lanes::splat(du[b]), w, by_centre);
        by_site = Lanes::fma(Lanes::splat(u[b]), Lanes::load(fields[kSlopes + b] + s), by_site);
      }
      const V square = Lanes::load(fields[kR2] + s);
      const Side<Lanes> from = side<Lanes, Usual>(square, inverse_sixth_root<Lanes>(square), p.exponent);
      const M counts = Lanes::at_most(floor, c6);
      const V per_c6 = Lanes::inverse(Lanes::max(c6, floor));
      Lanes::store(fields[kInverse2] + s, from.r2);
      Lanes::store(fields[kStrength] + s, Lanes::where(counts, Lanes::sqrt(Lanes::max(c6, floor)) * from.r3));
      Lanes::store(fields[kDamp] + s, radius * from.damp);
      Lanes::store(fields[kByCentre] + s, by_centre * per_c6);
      Lanes::store(fields[kBySite] + s, by_site * per_c6);
    }
  }
}

// The fields in single precision, and its sums of zero.
void Centre::copy(int references, bool derivatives) {
  single.reserve(kFields, sites);
  part.reserve(kSums, sites);
  const auto convert = [&](std::size_t field) {
    const double* from = fields[field];
    float* to = single[field];
    for (std::size_t s = 0; s < sites; ++s) to[s] = static_cast<float>(normal<float>(from[s]));
  };
  for (std::size_t f = 0; f < kWeights; ++f) convert(f);
  for (std::size_t b = 0; b < static_cast<std::size_t>(references); ++b) {
    convert(kWeights + b);
    if (derivatives) convert(kSlopes + b);
  }
  for (std::size_t f = 0; f < kSums; ++f) std::fill_n(part[f], sites, 0.0f);
}

// One site u of a centre, for the loop over the third sites v of one species.
struct Partner {
  double x, y, z, r2, inverse2, strength, damp;  // damp with the radius of u and v
  const double *u, *du;                          // its weights contracted with the C6 coefficients of the species of v
};

// The sums of u over the third sites: dE/du = a d_u - b, the energy, and dE/dCN from the side between u and v.
struct Sums {
  double a = 0.0, b[3] = {0.0, 0.0, 0.0}, energy = 0.0, g = 0.0;
  std::uint64_t accepted = 0, skipped = 0;
};

enum class Level { kEnergy, kSplit, kDerivatives };

// Sites v are taken in blocks whose arrays stay in the first caches, and the vectors of a block in batches that go
// through the steps of a triangle together. A triangle is a chain of operations that each wait for the one before, much
// longer than what the processor sees ahead; short steps over several vectors keep it busy.
constexpr std::size_t kBlockBytes = 40 * 1024;
constexpr std::size_t kLargestBlock = 128, kBatch = 16;  // vectors
template <class L>
struct Batch {
  using V = typename L::V;
  using M = typename L::M;
  std::size_t at[kLargestBlock + 1];  // the vectors of the block within the cutoff of u
  M within[kLargestBlock + 1];
  V square[kLargestBlock + 1];
  M counts[kBatch];
  V c6[kBatch], root[kBatch], strength[kBatch], damped[kBatch], inverse2[kBatch], per_c6[kBatch];
  V e[kBatch], s_uv[kBatch];
};

// The triangles of a centre and its site u with the vectors ``first`` to ``last`` of sites v, of which the first one
// counts only in the lanes of ``mask``. R: the references of the species of v.
template <class L, int R, Level What, bool Usual>
void triangles(const Table<typename L::T>& fields, const Table<typename L::T>& sums, std::size_t first,
               std::size_t last, typename L::M mask, const Partner& partner, const TriangleParameters& p, Batch<L>& q,
               Sums& out) {
  using T = typename L::T;
  using V = typename L::V;
  using M = typename L::M;
  constexpr std::size_t W = L::W;
  constexpr bool D = What == Level::kDerivatives;
  const auto c = [](double x) __attribute__((always_inline)) { return L::splat(x); };
  const T *x = fields[kX], *y = fields[kY], *z = fields[kZ], *r2 = fields[kR2];
  const T *inverse2 = fields[kInverse2], *strengths = fields[kStrength];
  const T *damps = fields[kDamp], *weights = fields[kWeights], *slopes = fields[kSlopes];
  const std::size_t stride = static_cast<std::size_t>(fields[1] - fields[0]);
  T *of_a = sums[kA], *of_x = sums[kBx], *of_y = sums[kBy], *of_z = sums[kBz];
  T *of_energy = sums[kShare], *of_g = sums[kG];
  const V xu = c(partner.x), yu = c(partner.y), zu = c(partner.z), r2u = c(partner.r2);
  const V one = c(1.0), floor = c(std::max(p.c6_floor, sizeof(T) == 4 ? 1.0e-30 : 0.0));
  V energy = c(0.0), a = energy, bx = energy, by = energy, bz = energy, g = energy;
  V u[R], du[R];
  for (int b = 0; b < R; ++b) {
    u[b] = c(normal<T>(partner.u[b]));
    du[b] = D ? c(normal<T>(partner.du[b])) : one;
  }
  std::uint64_t accepted = 0, skipped = 0;
  std::size_t found = 0;
  {
    const V cutoff2 = c(p.cutoff2), least2 = c(DBL_EPSILON);
    for (std::size_t v = first * W; v < last * W; v += W) {
      const V dx = L::load(x + v) - xu, dy = L::load(y + v) - yu, dz = L::load(z + v) - zu;
      const V square = L::fma(dx, dx, L::fma(dy, dy, dz * dz));
      const M within = L::both(L::both(mask, L::at_most(square, cutoff2)), L::at_most(least2, square));
      mask = L::first(W);
      q.at[found] = v;
      q.within[found] = within;
      q.square[found] = L::pick(within, square, one);
      const int count = L::count(within);
      skipped += static_cast<std::uint64_t>(count);
      found += count != 0;
    }
  }
  if (found == 0) return;
  for (std::size_t done = 0, size; done < found; done += size) {
    size = std::min(found - done, kBatch);
    const std::size_t* at = q.at + done;
    const V* square = q.square + done;
    for (std::size_t k = 0; k < size; ++k) {
      const std::size_t v = at[k];
      V c6 = u[0] * L::load(weights + v);
      for (int b = 1; b < R; ++b) {
        c6 = L::fma(u[b], L::load(weights + static_cast<std::size_t>(b) * stride + v), c6);
      }
      q.counts[k] = L::both(q.within[done + k], L::at_most(floor, c6));
      q.c6[k] = L::pick(q.counts[k], c6, one);
      accepted += static_cast<std::uint64_t>(L::count(q.counts[k]));
    }
    for (std::size_t k = 0; k < size; ++k) q.root[k] = inverse_sixth_root<L>(square[k]);
    {
      const V strength_u = c(partner.strength), damp_u = c(partner.damp);
      for (std::size_t k = 0; k < size; ++k) {
        const std::size_t v = at[k];
        const Side<L> from = side<L, Usual>(square[k], q.root[k], p.exponent);
        const V back = L::inverse_sqrt(q.c6[k]);
        const V damped = L::inverse(L::fma(damp_u * L::load(damps + v), from.damp, one));
        const V strength = ((strength_u * L::load(strengths + v)) * (q.c6[k] * back)) * (from.r3 * damped);
        q.strength[k] = L::where(q.counts[k], strength);
        q.damped[k] = damped;
        q.inverse2[k] = from.r2;
        q.per_c6[k] = back * back;
      }
    }
    {
      const V ratio_u = c(0.375 * partner.inverse2), inverse_u = c(partner.inverse2), sixth = c(p.exponent / 6.0);
      for (std::size_t k = 0; k < size; ++k) {
        const std::size_t v = at[k];
        const V strength = q.strength[k], inverse_uv = q.inverse2[k], r2uv = square[k];
        const V inverse_v = L::load(inverse2 + v), r2v = L::load(r2 + v);
        const V ratio = ratio_u * (inverse_v * inverse_uv);
        // with the squares i, j and k of the sides iu, iv and uv
        const V less = r2u - r2v;
        const V pa = r2uv + less, pb = (r2u + r2v) - r2uv, pc = r2uv - less;  // i - j + k, i + j - k and -i + j + k
        const V bc = pb * pc, ac = pa * pc, ab = pa * pb;
        const V angle = ratio * (bc * pa);
        const V e = L::fma(strength, angle, strength);
        energy += e;
        if constexpr (What != Level::kEnergy) L::store(of_energy + v, L::load(of_energy + v) + e);
        if constexpr (D) {
          // dE/d(r^2) of a side is scale d(pa pb pc)/d(r^2) + rest / r^2; the gradient is twice that times its vector
          const V twice = strength + strength, scale = twice * ratio;
          const V rest = twice * L::fma(one + angle, sixth - sixth * q.damped[k],
                                            L::fma(c(-2.5), angle, c(-1.5)));
          const V total = bc + ac + ab, minus = c(-2.0);
          const V s_iu = L::fma(scale, L::fma(minus, ab, total), rest * inverse_u);
          const V s_iv = L::fma(scale, L::fma(minus, bc, total), rest * inverse_v);
          const V s_uv = L::fma(scale, L::fma(minus, ac, total), rest * inverse_uv);
          a += s_iu + s_uv;
          L::store(of_a + v, L::load(of_a + v) + (s_iv + s_uv));
          q.s_uv[k] = s_uv;
          q.e[k] = e * q.per_c6[k];
        }
      }
    }
    if constexpr (D) {
      for (std::size_t k = 0; k < size; ++k) {
        const std::size_t v = at[k];
        const V s_uv = q.s_uv[k], by_c6 = q.e[k];
        bx = L::fma(s_uv, L::load(x + v), bx);
        by = L::fma(s_uv, L::load(y + v), by);
        bz = L::fma(s_uv, L::load(z + v), bz);
        L::store(of_x + v, L::fma(s_uv, xu, L::load(of_x + v)));
        L::store(of_y + v, L::fma(s_uv, yu, L::load(of_y + v)));
        L::store(of_z + v, L::fma(s_uv, zu, L::load(of_z + v)));
        V of_u = du[0] * L::load(weights + v), of_v = u[0] * L::load(slopes + v);
        for (int b = 1; b < R; ++b) {
          const std::size_t w = static_cast<std::size_t>(b) * stride + v;
          of_u = L::fma(du[b], L::load(weights + w), of_u);
          of_v = L::fma(u[b], L::load(slopes + w), of_v);
        }
        g = L::fma(by_c6, of_u, g);
        L::store(of_g + v, L::fma(by_c6, of_v, L::load(of_g + v)));
      }
    }
  }
  out.energy += L::sum(energy);
  if constexpr (D) {
    out.a += L::sum(a);
    out.b[0] += L::sum(bx);
    out.b[1] += L::sum(by);
    out.b[2] += L::sum(bz);
    out.g += L::sum(g);
  }
  out.accepted += accepted;
  out.skipped += skipped - accepted;
}

// All triangles of a centre whose site u is in the vectors of sites from ``begin`` to ``end``: blocks of sites v, each
// with every such u before it.
template <class L, Level What, bool Usual>
void run_centre(Centre& centre, std::size_t begin, std::size_t end, const TriangleParameters& p,
                const TriangleWeights& weights, const double* damp, double& energy, TriangleCounts& counts) {
  using T = typename L::T;
  using M = typename L::M;
  constexpr std::size_t W = L::W;
  constexpr bool single = sizeof(T) == 4;
  const auto S = static_cast<std::size_t>(p.n_species);
  const M all = L::first(W);
  Batch<L> batch;
  const auto& fields = [&]() -> const Table<T>& {
    if constexpr (single) return centre.single;
    else return centre.fields;
  }();
  const auto& of_block = [&]() -> const Table<T>& {
    if constexpr (single) return centre.part;
    else return centre.sums;
  }();
  for (std::size_t other = 0; other < centre.sections.size(); ++other) {
    const Section& of_v = centre.sections[other];
    const auto t = static_cast<std::size_t>(of_v.species);
    const std::size_t arrays = kWeights + 2 * static_cast<std::size_t>(p.nref[t]) + kSums;
    const std::size_t block = std::min(kBlockBytes / (arrays * W * sizeof(T)) + 1, kLargestBlock);
    const std::size_t last = of_v.end / W;
    for (std::size_t from = std::max(of_v.first / W, begin), to; from < last; from = to) {
      to = from + block + 2 > last ? last : from + block;
      std::size_t terms = 0;  // in each sum of the block
      const auto empty = [&] {  // into the sums in double precision
        for (std::size_t f = 0; f < kSums; ++f) {
          double* whole = centre.sums[f];
          T* part = of_block[f];
          for (std::size_t s = from * W; s < to * W; ++s) {
            whole[s] += static_cast<double>(part[s]);
            part[s] = T(0);
          }
        }
        terms = 0;
      };
      for (std::size_t own = 0; own <= other; ++own) {
        const Section& of_u = centre.sections[own];
        const auto s_u = static_cast<std::size_t>(of_u.species);
        const std::size_t stop = std::min(of_u.last, std::min(end, to) * W);
        for (std::size_t s = std::max(of_u.first, begin * W); s < stop; ++s) {
          // behind u: in its own vector only the lanes after it
          const std::size_t vector = s / W, first = std::max(from, vector);
          const M mask = first == vector ? L::except(all, L::first(s - vector * W + 1)) : all;
          const auto j = static_cast<std::size_t>(centre.atom[s]);
          const Partner u{centre.fields[kX][s],
                          centre.fields[kY][s],
                          centre.fields[kZ][s],
                          centre.fields[kR2][s],
                          centre.fields[kInverse2][s],
                          p.s9 * centre.fields[kStrength][s],
                          6.0 * centre.fields[kDamp][s] * damp[s_u * S + t],
                          weights.u + (j * S + t) * weights.pad,
                          What == Level::kDerivatives ? weights.du + (j * S + t) * weights.pad : nullptr};
          Sums sums;
          with_references(p.nref[t], [&](auto references) {
            triangles<L, decltype(references)::value, What, Usual>(fields, of_block, first, to, mask, u, p, batch, sums);
          });
          energy += sums.energy;
          centre.sums[kShare][s] += sums.energy;
          centre.sums[kA][s] += sums.a;
          for (std::size_t c = 0; c < 3; ++c) centre.sums[kBx + c][s] += sums.b[c];
          centre.sums[kG][s] += sums.g;
          counts.candidates += (to - first) * W;
          counts.accepted += sums.accepted;
          counts.c6_skipped += sums.skipped;
          if (single && ++terms == kLongestSum) empty();
        }
      }
      if (terms > 0) empty();
    }
  }
}

// Sums of whole numbers of a unit.
struct Whole {
  bool fits = true;
  void add(std::int64_t& sum, double value, double unit) {
    if (!(std::fabs(value) < kLargest * (unit / kUnit))) {
      fits = false;
      return;
    }
    sum += static_cast<std::int64_t>(std::llrint(value / unit));
    fits = fits && std::abs(sum) < std::int64_t{1} << 62;  // one more value fits in any case
  }
};

int thread_id() {
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

// Which thread takes which part of which centre. A thread copies the sites of a centre before its first part of it, and
// that takes about as long as a part. So it stays with a centre until no part is left and then begins another one. With
// none left, it helps where the most parts are left for each thread. The results do not depend on these choices.
template <class Job>
class Turns {
 public:
  static constexpr std::size_t kNone = SIZE_MAX;

  Turns(const std::vector<Job>& jobs, std::size_t threads)
      : jobs_(jobs), threads_(threads), taken_(jobs.size()), helpers_(jobs.size()) {
    for (const Job& job : jobs) parts_ += job.parts;
  }

  // The next part for a thread at the centre ``job`` (kNone before its first one); false without any.
  bool next(std::size_t thread, std::size_t& job, std::int32_t& part) {
    if (job == kNone) go(job, jobs_.size() > threads_ ? another() : first(thread));
    while (job != kNone) {
      part = taken_[job].fetch_add(1, std::memory_order_relaxed);
      if (part < jobs_[job].parts) return true;
      helpers_[job].fetch_sub(1, std::memory_order_relaxed);
      go(job, another());
    }
    return false;
  }

 private:
  const std::vector<Job>& jobs_;
  std::size_t threads_;
  double parts_ = 0.0;
  std::atomic<std::size_t> begun_{0};
  std::vector<std::atomic<std::int32_t>> taken_, helpers_;  // parts of each centre, and threads at it

  void go(std::size_t& job, std::size_t to) {
    job = to;
    if (to != kNone) helpers_[to].fetch_add(1, std::memory_order_relaxed);
  }

  // With at least as many threads as centres, each centre begins with its share of the threads.
  std::size_t first(std::size_t thread) const {
    const double place = (static_cast<double>(thread) + 0.5) / static_cast<double>(threads_) * parts_;
    double before = 0.0;
    for (std::size_t j = 0; j < jobs_.size(); ++j) {
      before += jobs_[j].parts;
      if (before > place) return j;
    }
    return kNone;
  }

  std::size_t another() {
    for (std::size_t j; (j = begun_.fetch_add(1, std::memory_order_relaxed)) < jobs_.size();) {
      if (taken_[j].load(std::memory_order_relaxed) == 0) return j;
    }
    std::size_t best = kNone;
    double most = 1.0;  // fewer parts are done before the sites are copied
    for (std::size_t j = jobs_.size() - std::min(jobs_.size(), 2 * threads_); j < jobs_.size(); ++j) {
      const std::int32_t left = jobs_[j].parts - taken_[j].load(std::memory_order_relaxed);
      const double each = static_cast<double>(left) / (1 + helpers_[j].load(std::memory_order_relaxed));
      if (each > most) most = each, best = j;
    }
    return best;
  }
};

}  // namespace

bool HostTriangles::add(const AtomColumns& columns, const TriangleParameters& p, const TriangleWeights& weights,
                        bool derivatives, bool single, const TriangleResults& out, TriangleCounts& counts) {
  const std::size_t lanes = single ? SingleLanes::W : Lanes::W;
  const std::size_t n = columns.atoms(), S = static_cast<std::size_t>(p.n_species);
  const double reach = std::sqrt(p.cutoff2) + 1.0e-6;
  const bool usual = p.exponent == kUsualExponent;
  const double unit = virial_unit(n);
  std::vector<double> damp(S * S);  // the radius of two species to the power of a side's
  for (std::size_t st = 0; st < S * S; ++st) damp[st] = std::pow(p.pair[st].r0_atm, p.exponent / 3.0);

  // The work of a centre goes with the square of the number of its sites. A centre with much of it is taken in parts,
  // whose number depends on the system alone.
  std::vector<double> work(n);
#pragma omp parallel
  {
    std::vector<AtomColumns::Run> runs;
#pragma omp for schedule(dynamic, 8)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
      const auto i = static_cast<std::size_t>(ii);
      double sites = 0.0;
      for (std::size_t t = static_cast<std::size_t>(columns.species(i)); t < S; ++t) {
        const AtomColumns::Grid& g = columns.grids()[t];
        if (g.atoms == 0) continue;
        columns.find_runs(columns.atom(i), g, reach, runs);
        const std::int64_t place = t == static_cast<std::size_t>(columns.species(i)) ? columns.place(i) : -1;
        for (const auto& run : runs) {
          if (g.column[static_cast<std::size_t>(run.column) + 1] <= place) continue;
          sites += static_cast<double>(run.last - run.first);
        }
      }
      work[i] = sites * sites;
    }
  }
  double total = 0.0;
  for (double value : work) total += value;
  const double most = std::max(total / 4096.0, 4.0e5);
  jobs_.clear();
  for (std::int32_t i : columns.order()) {
    const auto parts = static_cast<std::int32_t>(std::ceil(work[static_cast<std::size_t>(i)] / most));
    if (parts > 0) jobs_.push_back({i, parts});
  }

  // For each atom its gradient, dE/dCN and share of the energy, and the energy of the centres; then the virial.
  constexpr std::size_t kPerAtom = 6;
  const std::size_t size = kPerAtom * n + 6;
#ifdef _OPENMP
  const auto threads = static_cast<std::size_t>(omp_get_max_threads());
#else
  const std::size_t threads = 1;
#endif
  if (sums_.size() < threads) sums_.resize(threads);
  for (auto& sum : sums_) sum.clear();
  Turns<Job> turns(jobs_, threads);
  const bool split = out.split != nullptr;
  bool fits = true;
  std::uint64_t candidates = 0, accepted = 0, skipped = 0;
#pragma omp parallel reduction(&& : fits) reduction(+ : candidates, accepted, skipped)
  {
    std::vector<std::int64_t>& sum = sums_[static_cast<std::size_t>(thread_id())];
    sum.assign(size, 0);
    Centre centre;
    Whole whole;
    TriangleCounts found;
    std::size_t at = Turns<Job>::kNone, ready = at;  // the centre of this thread, and the one whose sites it has
    for (std::int32_t part; turns.next(static_cast<std::size_t>(thread_id()), at, part);) {
      const auto i = static_cast<std::size_t>(jobs_[at].atom);
      if (ready != at) {
        ready = at;
        centre.collect(columns, i, p, reach, lanes);
        const double* radii = damp.data() + static_cast<std::size_t>(columns.species(i)) * S;
        if (usual) centre.prepare<true>(i, p, weights, radii, derivatives);
        else centre.prepare<false>(i, p, weights, radii, derivatives);
        if (single) centre.copy(*std::max_element(p.nref, p.nref + S), derivatives);
      }
      if (centre.sites == 0) continue;
      // parts of about the same number of pairs of sites
      const std::size_t vectors = centre.sites / lanes;
      const auto from = [&, parts = jobs_[at].parts](std::int32_t q) {
        return q == parts ? vectors
                          : static_cast<std::size_t>(static_cast<double>(vectors) *
                                                     (1.0 - std::sqrt(1.0 - static_cast<double>(q) / parts)));
      };
      const std::size_t begin = from(part), end = from(part + 1);
      // both sites of a pair are at ``begin`` or behind it
      const std::size_t first = begin * lanes;
      for (std::size_t s = 0; s < kSums; ++s) std::fill_n(centre.sums[s] + first, centre.sites - first, 0.0);
      double energy = 0.0;
      const auto run = [&](auto level) {
        constexpr Level What = decltype(level)::value;
        const auto with = [&](auto of) {
          using L = decltype(of);
          if (usual) run_centre<L, What, true>(centre, begin, end, p, weights, damp.data(), energy, found);
          else run_centre<L, What, false>(centre, begin, end, p, weights, damp.data(), energy, found);
        };
        if (single) with(SingleLanes{});
        else with(Lanes{});
      };
      if (derivatives) run(std::integral_constant<Level, Level::kDerivatives>{});
      else if (split) run(std::integral_constant<Level, Level::kSplit>{});
      else run(std::integral_constant<Level, Level::kEnergy>{});

      double back[3] = {0.0, 0.0, 0.0}, g_i = 0.0, tensor[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      whole.add(sum[kPerAtom * i + 5], energy, kUnit);
      if (split) whole.add(sum[kPerAtom * i + 4], energy / 3.0, kUnit);
      if (!derivatives && !split) continue;
      for (std::size_t s = first; s < centre.sites; ++s) {
        const double e = centre.sums[kShare][s];
        if (centre.atom[s] < 0 || e == 0.0) continue;
        std::int64_t* to = sum.data() + kPerAtom * static_cast<std::size_t>(centre.atom[s]);
        if (split) whole.add(to[4], e / 3.0, kUnit);
        if (!derivatives) continue;
        const double d[3] = {centre.fields[kX][s], centre.fields[kY][s], centre.fields[kZ][s]};
        const double a = centre.sums[kA][s];
        double f[3];
        for (std::size_t c = 0; c < 3; ++c) {
          f[c] = a * d[c] - centre.sums[kBx + c][s];
          back[c] -= f[c];
          whole.add(to[c], f[c], kUnit);
        }
        whole.add(to[3], 0.5 * (e * centre.fields[kBySite][s] + centre.sums[kG][s]), kUnit);
        g_i += 0.5 * e * centre.fields[kByCentre][s];
        tensor[0] += d[0] * f[0];
        tensor[1] += d[1] * f[1];
        tensor[2] += d[2] * f[2];
        tensor[3] += d[1] * f[2];
        tensor[4] += d[0] * f[2];
        tensor[5] += d[0] * f[1];
      }
      if (!derivatives) continue;
      for (std::size_t c = 0; c < 3; ++c) whole.add(sum[kPerAtom * i + c], back[c], kUnit);
      whole.add(sum[kPerAtom * i + 3], g_i, kUnit);
      for (std::size_t c = 0; c < 6; ++c) whole.add(sum[kPerAtom * n + c], tensor[c], unit);
    }
    fits = fits && whole.fits;
    candidates += found.candidates;
    accepted += found.accepted;
    skipped += found.c6_skipped;
  }
  double tensor[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (std::size_t c = 0; c < 6; ++c) {
    std::int64_t sum = 0;
    double about = 0.0;
    for (const auto& of_thread : sums_) {
      if (of_thread.empty()) continue;
      const std::int64_t value = of_thread[kPerAtom * n + c];
      about += static_cast<double>(value);
      if (std::fabs(about) < 0x1p62) sum += value;
      else fits = false;
    }
    tensor[c] = static_cast<double>(sum) * unit;
  }
  if (!fits) return false;
  counts.candidates += candidates;
  counts.accepted += accepted;
  counts.c6_skipped += skipped;

#pragma omp parallel for schedule(static)
  for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
    const auto i = static_cast<std::size_t>(ii);
    std::int64_t sum[kPerAtom] = {};
    for (const auto& of_thread : sums_) {
      if (of_thread.empty()) continue;
      for (std::size_t c = 0; c < kPerAtom; ++c) sum[c] += of_thread[kPerAtom * i + c];
    }
    out.energy[i] += static_cast<double>(sum[5]) * kUnit;
    if (split) out.split[i] += static_cast<double>(sum[4]) * kUnit;
    if (!derivatives) continue;
    for (std::size_t c = 0; c < 3; ++c) out.gradient[3 * i + c] += static_cast<double>(sum[c]) * kUnit;
    out.dedcn[i] += static_cast<double>(sum[3]) * kUnit;
  }
  for (std::size_t c = 0; derivatives && c < 6; ++c) out.tensors[c * n] += tensor[c];
  return true;
}

}  // namespace vanderfast
