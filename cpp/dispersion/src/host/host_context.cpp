// Host (CPU) D3(BJ), D4/EEQ and ATM: float64, OpenMP over centres.
//
// The terms follow the CUDA pipeline (src/cuda) stage by stage and use the
// same host setup (reference tables, species tables, lattice and Ewald setup,
// neighbour-reuse rule). Rows of the directed neighbour graph are owned by
// their centre: the pair term, coordination numbers and their reverse passes
// give the centre the full-weight partials and rely on the exact reverse edge
// for the other endpoint, so these loops need no scatter. ATM visits every
// triangle once at its canonical anchor and scatters the other two vertices
// into per-thread buffers that are reduced in thread order. EEQ assembles the
// dense bordered matrix and solves it with a blocked LU with partial pivoting.
#include "vanderfast/host_context.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/checked_math.hpp"
#include "../common/d3_math.hpp"
#include "../core/d4_model.hpp"
#include "../core/ewald.hpp"
#include "../core/lattice.hpp"
#include "vanderfast/error.hpp"

namespace vanderfast {

namespace {

constexpr int kPad = 8;
constexpr int kBlock = kPad * kPad;

inline int n_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

inline int thread_id() {
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

using math::Vec3;

// Physical memory of the host in bytes (0 if unknown); half of it caps the dense EEQ matrix.
std::size_t host_memory_bytes() {
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long page = sysconf(_SC_PAGESIZE);
  if (pages > 0 && page > 0) return static_cast<std::size_t>(pages) * static_cast<std::size_t>(page);
#endif
  return 0;
}

// TM_PROFILE=1 (as for the engines): per-stage wall times of each evaluation on stderr.
bool profiling() {
  static const bool on = [] {
    const char* v = std::getenv("TM_PROFILE");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

class StageTimer {
 public:
  explicit StageTimer(const char* name, std::size_t n) : name_(name), n_(n), on_(profiling()) { last_ = now(); }
  void mark(const char* stage) {
    if (!on_) return;
    const double t = now();
    std::fprintf(stderr, "%s%s %.3f", first_ ? "" : " ", stage, (t - last_) * 1e3);
    first_ = false;
    last_ = t;
  }
  ~StageTimer() {
    if (on_ && !first_) std::fprintf(stderr, "  [host %s, %zu atoms, ms]\n", name_, n_);
  }

 private:
  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  const char* name_;
  std::size_t n_;
  bool on_;
  bool first_ = true;
  double last_ = 0.0;
};

struct PairConst {
  double rc_cn, kappa, r0_6, r0_8, r0_atm, aux;
};

// Species tables of either model (the host counterpart of cuda::ModelView).
struct Model {
  int S = 0;
  std::vector<int> nref;          // [S]
  std::vector<double> cnref;      // [S * kPad]
  std::vector<unsigned> maxmask;  // [S]
  std::vector<double> c6ref;      // [S * S * kBlock]
  std::vector<PairConst> pair;    // [S * S]
  double s6 = 0, s8 = 0, s9 = 0, alp_eff = 0, alp3 = 0;
  double cn_cutoff2 = 0, disp2_cutoff2 = 0, disp3_cutoff2 = 0, c6_floor = 0;
};

// ------------------------------------------------------------------ neighbours

struct Edge {
  std::int32_t j;
  std::int16_t a, b, c, pad;
};

constexpr int kViews = 3;  // CN, pair, ATM

// Directed lattice-site edges (i -> j, n) in CSR rows. Each row is ordered by
// radius band at build time so the CN, pair and ATM views are row prefixes.
struct Graph {
  std::vector<std::int64_t> row_ptr;
  std::vector<Edge> edges;
  std::array<std::vector<std::int32_t>, kViews> len;
  std::int64_t view_edges(int v) const {
    std::int64_t total = 0;
    for (std::int32_t l : len[static_cast<std::size_t>(v)]) total += l;
    return total;
  }
};

struct Bands {
  int n = 0;
  double radius2[kViews] = {0, 0, 0};
  int view_band[kViews] = {-1, -1, -1};
};

Bands make_bands(const std::array<double, kViews>& radius) {
  std::vector<double> distinct;
  for (double r : radius) {
    if (r > 0.0) distinct.push_back(r * r);
  }
  std::sort(distinct.begin(), distinct.end());
  distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  Bands bands;
  bands.n = static_cast<int>(distinct.size());
  for (int b = 0; b < bands.n; ++b) bands.radius2[b] = distinct[static_cast<std::size_t>(b)];
  for (int v = 0; v < kViews; ++v) {
    const double r = radius[static_cast<std::size_t>(v)];
    bands.view_band[v] = r > 0.0 ? static_cast<int>(std::lower_bound(distinct.begin(), distinct.end(), r * r) -
                                                    distinct.begin())
                                 : -1;
  }
  return bands;
}

inline int band_of(double r2, const Bands& bands) {
  for (int b = 0; b < bands.n; ++b) {
    if (r2 <= bands.radius2[b]) return b;
  }
  return -1;
}

inline Vec3 load(const double* x, std::int64_t i) { return {x[3 * i], x[3 * i + 1], x[3 * i + 2]}; }

inline Vec3 edge_displacement(const double* x, Vec3 xi, const Edge& e, const double* cell) {
  return math::site_displacement(xi, load(x, e.j), e.a, e.b, e.c, cell);
}

constexpr long long kBruteForceLimit = 1LL << 22;

// Build the band-ordered graph. Returns the smallest r^2 among the edges.
double build_graph(const Lattice& lattice, const double* x, std::size_t n,
                   const std::array<double, kViews>& radius, Graph& graph, const char** builder) {
  const Bands bands = make_bands(radius);
  const double rmax = std::max({radius[0], radius[1], radius[2]});
  graph.row_ptr.assign(n + 1, 0);
  graph.edges.clear();
  for (auto& l : graph.len) l.assign(n, 0);
  if (n == 0 || bands.n == 0) {
    *builder = "none";
    return DBL_MAX;
  }
  const std::array<int, 3> range = image_ranges(lattice, x, n, rmax);
  for (int k = 0; k < 3; ++k) {
    if (range[static_cast<std::size_t>(k)] > 32000) {
      fail(ErrorCode::InvalidGeometry, "the cell is too thin for the dispersion cutoff");
    }
  }
  long long images = 1;
  for (int k = 0; k < 3; ++k) images *= 2LL * range[static_cast<std::size_t>(k)] + 1;
  const double* cell = lattice.cell.data();
  // Per-row band lists, filled by the thread owning the row.
  std::vector<std::vector<Edge>> rows(n);
  std::vector<std::array<std::int32_t, 3>> counts(n);
  const int threads = n_threads();
  std::vector<double> min_r2(static_cast<std::size_t>(threads), DBL_MAX);
  auto visit = [&](std::size_t i, Vec3 xi, std::int32_t j, int a, int b, int c,
                   std::array<std::vector<Edge>, kViews>& band_rows, double& local_min) {
    const Vec3 d = math::site_displacement(xi, load(x, j), a, b, c, cell);
    const double r2 = math::norm2(d);
    const int band = band_of(r2, bands);
    if (band < 0) return;
    local_min = std::min(local_min, r2);
    band_rows[static_cast<std::size_t>(band)].push_back(
        {j, static_cast<std::int16_t>(a), static_cast<std::int16_t>(b), static_cast<std::int16_t>(c), 0});
    (void)i;
  };
  auto finish_row = [&](std::size_t i, std::array<std::vector<Edge>, kViews>& band_rows) {
    std::vector<Edge>& row = rows[i];
    row.clear();
    for (int band = 0; band < bands.n; ++band) {
      counts[i][static_cast<std::size_t>(band)] = static_cast<std::int32_t>(band_rows[static_cast<std::size_t>(band)].size());
      row.insert(row.end(), band_rows[static_cast<std::size_t>(band)].begin(), band_rows[static_cast<std::size_t>(band)].end());
      band_rows[static_cast<std::size_t>(band)].clear();
    }
  };
  const long long candidates = images * static_cast<long long>(n) * static_cast<long long>(n);
  if (candidates <= kBruteForceLimit) {
    *builder = "brute_force";
#pragma omp parallel
    {
      std::array<std::vector<Edge>, kViews> band_rows;
      double local_min = DBL_MAX;
#pragma omp for schedule(dynamic, 4)
      for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        const Vec3 xi = load(x, ii);
        for (int a = -range[0]; a <= range[0]; ++a) {
          for (int b = -range[1]; b <= range[1]; ++b) {
            for (int c = -range[2]; c <= range[2]; ++c) {
              for (std::size_t j = 0; j < n; ++j) {
                if (j == i && a == 0 && b == 0 && c == 0) continue;
                visit(i, xi, static_cast<std::int32_t>(j), a, b, c, band_rows, local_min);
              }
            }
          }
        }
        finish_row(i, band_rows);
      }
      double& slot = min_r2[static_cast<std::size_t>(thread_id())];
      slot = std::min(slot, local_min);
    }
  } else {
    *builder = "cell_bins";
    // Ghost sites x_j + n H inside the primary atoms' bounding box grown by
    // rmax, binned on a Cartesian grid with bins at least rmax wide; every
    // site within rmax of a primary atom lies in one of its 27 adjacent bins.
    double lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
      lo[k] = DBL_MAX;
      hi[k] = -DBL_MAX;
    }
    for (std::size_t i = 0; i < n; ++i) {
      for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], x[3 * i + static_cast<std::size_t>(k)]);
        hi[k] = std::max(hi[k], x[3 * i + static_cast<std::size_t>(k)]);
      }
    }
    const double margin = rmax * (1.0 + 1e-9) + 1e-9;
    double origin[3], extent[3];
    int nb[3];
    const double width_min = rmax * (1.0 + 1e-9) + 1e-9;
    for (int k = 0; k < 3; ++k) {
      origin[k] = lo[k] - margin;
      extent[k] = (hi[k] + margin) - origin[k];
      nb[k] = std::max(1, static_cast<int>(std::floor(extent[k] / width_min)));
    }
    struct Site {
      std::int32_t j;
      std::int16_t a, b, c;
    };
    // Generate ghosts per image in parallel, keeping the image order.
    std::vector<std::vector<Site>> per_image(static_cast<std::size_t>(images));
#pragma omp parallel for schedule(dynamic, 1)
    for (long long m = 0; m < images; ++m) {
      const long long s1 = 2LL * range[1] + 1, s2 = 2LL * range[2] + 1;
      const int a = static_cast<int>(m / (s1 * s2)) - range[0];
      const int b = static_cast<int>((m / s2) % s1) - range[1];
      const int c = static_cast<int>(m % s2) - range[2];
      const double tx = a * cell[0] + b * cell[3] + c * cell[6];
      const double ty = a * cell[1] + b * cell[4] + c * cell[7];
      const double tz = a * cell[2] + b * cell[5] + c * cell[8];
      std::vector<Site>& out = per_image[static_cast<std::size_t>(m)];
      for (std::size_t j = 0; j < n; ++j) {
        const double p[3] = {x[3 * j] + tx, x[3 * j + 1] + ty, x[3 * j + 2] + tz};
        bool inside = true;
        for (int k = 0; k < 3; ++k) inside = inside && p[k] >= origin[k] && p[k] <= origin[k] + extent[k];
        if (inside) {
          out.push_back({static_cast<std::int32_t>(j), static_cast<std::int16_t>(a), static_cast<std::int16_t>(b),
                         static_cast<std::int16_t>(c)});
        }
      }
    }
    auto bin_of = [&](const double* p, int k) {
      const int v = static_cast<int>(std::floor((p[k] - origin[k]) / extent[k] * nb[k]));
      return std::min(std::max(v, 0), nb[k] - 1);
    };
    const std::size_t total_bins = static_cast<std::size_t>(nb[0]) * nb[1] * nb[2];
    std::vector<std::int64_t> bin_ptr(total_bins + 1, 0);
    std::vector<Site> sites;
    std::vector<std::uint32_t> site_bin;
    for (const auto& list : per_image) {
      for (const Site& s : list) {
        const double p[3] = {x[3 * s.j] + s.a * cell[0] + s.b * cell[3] + s.c * cell[6],
                             x[3 * s.j + 1] + s.a * cell[1] + s.b * cell[4] + s.c * cell[7],
                             x[3 * s.j + 2] + s.a * cell[2] + s.b * cell[5] + s.c * cell[8]};
        const std::size_t bin =
            (static_cast<std::size_t>(bin_of(p, 0)) * nb[1] + bin_of(p, 1)) * nb[2] + bin_of(p, 2);
        sites.push_back(s);
        site_bin.push_back(static_cast<std::uint32_t>(bin));
        bin_ptr[bin + 1] += 1;
      }
    }
    per_image.clear();
    per_image.shrink_to_fit();
    for (std::size_t b = 0; b < total_bins; ++b) bin_ptr[b + 1] += bin_ptr[b];
    std::vector<Site> sorted(sites.size());
    {
      std::vector<std::int64_t> cursor(bin_ptr.begin(), bin_ptr.end() - 1);
      for (std::size_t s = 0; s < sites.size(); ++s) sorted[static_cast<std::size_t>(cursor[site_bin[s]]++)] = sites[s];
    }
    sites.clear();
    sites.shrink_to_fit();
#pragma omp parallel
    {
      std::array<std::vector<Edge>, kViews> band_rows;
      double local_min = DBL_MAX;
#pragma omp for schedule(dynamic, 4)
      for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        const Vec3 xi = load(x, ii);
        const double p[3] = {xi.x, xi.y, xi.z};
        const int bx = bin_of(p, 0), by = bin_of(p, 1), bz = bin_of(p, 2);
        for (int dx = std::max(0, bx - 1); dx <= std::min(nb[0] - 1, bx + 1); ++dx) {
          for (int dy = std::max(0, by - 1); dy <= std::min(nb[1] - 1, by + 1); ++dy) {
            for (int dz = std::max(0, bz - 1); dz <= std::min(nb[2] - 1, bz + 1); ++dz) {
              const std::size_t bin = (static_cast<std::size_t>(dx) * nb[1] + dy) * nb[2] + dz;
              for (std::int64_t s = bin_ptr[bin]; s < bin_ptr[bin + 1]; ++s) {
                const Site& site = sorted[static_cast<std::size_t>(s)];
                if (site.j == static_cast<std::int32_t>(i) && site.a == 0 && site.b == 0 && site.c == 0) continue;
                visit(i, xi, site.j, site.a, site.b, site.c, band_rows, local_min);
              }
            }
          }
        }
        finish_row(i, band_rows);
      }
      double& slot = min_r2[static_cast<std::size_t>(thread_id())];
      slot = std::min(slot, local_min);
    }
  }
  for (std::size_t i = 0; i < n; ++i) graph.row_ptr[i + 1] = graph.row_ptr[i] + static_cast<std::int64_t>(rows[i].size());
  graph.edges.resize(static_cast<std::size_t>(graph.row_ptr[n]));
#pragma omp parallel for schedule(static)
  for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
    const std::size_t i = static_cast<std::size_t>(ii);
    std::copy(rows[i].begin(), rows[i].end(), graph.edges.begin() + graph.row_ptr[i]);
    std::int32_t prefix[kViews + 1] = {0, 0, 0, 0};
    for (int band = 0; band < bands.n; ++band) prefix[band + 1] = prefix[band] + counts[i][static_cast<std::size_t>(band)];
    for (int v = 0; v < kViews; ++v) {
      graph.len[static_cast<std::size_t>(v)][i] = bands.view_band[v] < 0 ? 0 : prefix[bands.view_band[v] + 1];
    }
  }
  return *std::min_element(min_r2.begin(), min_r2.end());
}

// The CUDA NeighborCache reuse rule: rebuild unless 2u + eps R < skin, with u
// measured from the affinely deformed reference positions.
class NeighborCache {
 public:
  void ensure(const Geometry& geometry, const Lattice& lattice, const std::array<double, kViews>& radius,
              double skin, EvalInfo& info, ContextStats& stats) {
    if (!needs_rebuild(geometry, lattice, radius, skin)) {
      info.builder = builder_;
      return;
    }
    valid = false;
    const double min_r2 = build_graph(lattice, geometry.positions, geometry.n_atoms, radius, graph, &builder_);
    stats.rebuilds += 1;
    if (min_r2 < math::kCnExclusionR2) {
      fail(ErrorCode::CoincidentSites,
           "two distinct lattice sites are closer than 1e-6 bohr; the input geometry is unphysical");
    }
    positions_.assign(geometry.positions, geometry.positions + 3 * geometry.n_atoms);
    pbc_ = geometry.pbc;
    radius_ = radius;
    inverse_ = lattice.inverse;
    valid = true;
    info.rebuilt = true;
    info.builder = builder_;
  }
  void invalidate() noexcept { valid = false; }
  std::size_t capacity() const noexcept { return graph.edges.capacity(); }

  Graph graph;
  bool valid = false;

 private:
  bool needs_rebuild(const Geometry& geometry, const Lattice& lattice, const std::array<double, kViews>& radius,
                     double skin) const {
    if (!valid || positions_.size() != 3 * geometry.n_atoms || pbc_ != geometry.pbc || radius_ != radius ||
        !(skin > 0.0)) {
      return true;
    }
    for (int k = 0; k < 3; ++k) {
      if (geometry.pbc[static_cast<std::size_t>(k)] && skin >= 2.0 * lattice.spacing[static_cast<std::size_t>(k)]) {
        return true;
      }
    }
    double t[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k) t[3 * i + j] += inverse_[static_cast<std::size_t>(3 * i + k)] *
                                                     lattice.basis[static_cast<std::size_t>(3 * k + j)];
    double norm2 = 0;
    for (int i = 0; i < 9; ++i) {
      const double d = t[i] - (i % 4 == 0 ? 1.0 : 0.0);
      norm2 += d * d;
    }
    const double eps = std::sqrt(norm2);
    double max_d2 = 0.0;
    for (std::size_t i = 0; i < 3 * geometry.n_atoms; i += 3) {
      double d2 = 0;
      for (int c = 0; c < 3; ++c) {
        const double reference = positions_[i] * t[c] + positions_[i + 1] * t[3 + c] + positions_[i + 2] * t[6 + c];
        const double d = geometry.positions[i + static_cast<std::size_t>(c)] - reference;
        d2 += d * d;
      }
      if (!std::isfinite(d2)) return true;
      max_d2 = std::max(max_d2, d2);
    }
    const double rmax = std::max({radius[0], radius[1], radius[2]});
    return !(2 * std::sqrt(max_d2) + eps * rmax < skin);
  }

  std::vector<double> positions_;
  std::array<bool, 3> pbc_{};
  std::array<double, kViews> radius_{};
  std::array<double, 9> inverse_{};
  const char* builder_ = "none";
};

// ------------------------------------------------------------------ accumulators

struct Accum {
  std::size_t n = 0;
  std::vector<double> e_pair, e_atm, atm_split, g, gq, grad, vir;  // vir: [6 n] SoA xx yy zz yz xz xy
  void reset(std::size_t atoms, bool charges) {
    n = atoms;
    e_pair.assign(n, 0.0);
    e_atm.assign(n, 0.0);
    atm_split.assign(n, 0.0);
    g.assign(n, 0.0);
    gq.assign(charges ? n : 0, 0.0);
    grad.assign(3 * n, 0.0);
    vir.assign(6 * n, 0.0);
  }
};

struct Sym6 {
  double v[6] = {0, 0, 0, 0, 0, 0};
  void add_outer(Vec3 a, Vec3 b) {
    v[0] += a.x * b.x;
    v[1] += a.y * b.y;
    v[2] += a.z * b.z;
    v[3] += a.y * b.z;
    v[4] += a.x * b.z;
    v[5] += a.x * b.y;
  }
  void add_to(std::vector<double>& vir, std::size_t i, std::size_t n) const {
    for (int c = 0; c < 6; ++c) vir[static_cast<std::size_t>(c) * n + i] += v[c];
  }
};

inline double dot(const double* x, const double* y, int n) {
  double sum = 0.0;
  for (int b = 0; b < n; ++b) sum += x[b] * y[b];
  return sum;
}

// U_i^(t)[b] = sum_a w_ia K^(s_i t)[a][b] for every species t (cuda launch_contract).
void contract(const Model& m, const std::vector<int>& species, const std::vector<double>& w,
              std::vector<double>& u) {
  const std::size_t n = species.size();
  const int S = m.S;
  u.assign(n * static_cast<std::size_t>(S) * kPad, 0.0);
#pragma omp parallel for schedule(static)
  for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
    const std::size_t i = static_cast<std::size_t>(ii);
    const int si = species[i];
    const int nref_i = m.nref[static_cast<std::size_t>(si)];
    for (int t = 0; t < S; ++t) {
      const double* block = m.c6ref.data() + static_cast<std::size_t>(si * S + t) * kBlock;
      double* out = u.data() + (i * S + static_cast<std::size_t>(t)) * kPad;
      for (int b = 0; b < kPad; ++b) {
        double value = 0.0;
        for (int a = 0; a < nref_i; ++a) value += w[i * kPad + static_cast<std::size_t>(a)] * block[a * kPad + b];
        out[b] = value;
      }
    }
  }
}

// Pair term, owner rows (cuda pair_items_kernel). ``du``/``dq`` may be empty.
void pair_term(const Model& m, const Graph& graph, const double* x, const double* cell,
               const std::vector<int>& species, const std::vector<double>& w, const std::vector<double>& u,
               const std::vector<double>& du, const std::vector<double>& dq, bool derivatives, Accum& acc) {
  const std::size_t n = species.size();
  const int S = m.S;
  const bool charges = derivatives && !dq.empty();
#pragma omp parallel for schedule(dynamic, 8)
  for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
    const std::size_t i = static_cast<std::size_t>(ii);
    const Vec3 xi = load(x, ii);
    const std::size_t ubase = i * static_cast<std::size_t>(S) * kPad;
    double energy = 0.0, g_i = 0.0, gq_i = 0.0;
    Vec3 grad_i{0, 0, 0};
    Sym6 vir;
    const std::int64_t begin = graph.row_ptr[i];
    const std::int64_t end = begin + graph.len[1][i];
    for (std::int64_t e = begin; e < end; ++e) {
      const Edge& edge = graph.edges[static_cast<std::size_t>(e)];
      const Vec3 d = edge_displacement(x, xi, edge, cell);
      const double r2 = math::norm2(d);
      if (r2 > m.disp2_cutoff2 || r2 < DBL_EPSILON) continue;
      const int j = edge.j;
      const int sj = species[static_cast<std::size_t>(j)];
      const PairConst& pc = m.pair[static_cast<std::size_t>(species[i] * S + sj)];
      const int nref_j = m.nref[static_cast<std::size_t>(sj)];
      const double* wj = w.data() + static_cast<std::size_t>(j) * kPad;
      const std::size_t off = ubase + static_cast<std::size_t>(sj) * kPad;
      const double c6 = dot(u.data() + off, wj, nref_j);
      const double r4 = r2 * r2;
      const double t6 = 1.0 / (r4 * r2 + pc.r0_6);
      const double t8 = 1.0 / (r4 * r4 + pc.r0_8);
      const double edisp = m.s6 * t6 + m.s8 * pc.kappa * t8;
      energy += -0.5 * c6 * edisp;
      if (derivatives) {
        const double d6 = -6.0 * r4 * t6 * t6;
        const double d8 = -8.0 * r4 * r2 * t8 * t8;
        const double gdisp = m.s6 * d6 + m.s8 * pc.kappa * d8;
        const double scale = -0.5 * c6 * gdisp;
        const Vec3 de{scale * d.x, scale * d.y, scale * d.z};
        vir.add_outer(d, de);
        if (static_cast<std::size_t>(j) != i) {
          grad_i.x -= 2.0 * de.x;
          grad_i.y -= 2.0 * de.y;
          grad_i.z -= 2.0 * de.z;
        }
        g_i += -dot(du.data() + off, wj, nref_j) * edisp;
        if (charges) gq_i += -dot(dq.data() + off, wj, nref_j) * edisp;
      }
    }
    acc.e_pair[i] += energy;
    if (derivatives) {
      acc.g[i] += g_i;
      if (charges) acc.gq[i] += gq_i;
      acc.grad[3 * i] += grad_i.x;
      acc.grad[3 * i + 1] += grad_i.y;
      acc.grad[3 * i + 2] += grad_i.z;
      vir.add_to(acc.vir, i, n);
    }
  }
}

inline bool upper_site(int i, const Edge& e) {
  return e.j > i || (e.j == i && (e.a > 0 || (e.a == 0 && (e.b > 0 || (e.b == 0 && e.c > 0)))));
}

inline bool screened(double r2, double cutoff2) { return r2 <= cutoff2 && r2 >= DBL_EPSILON; }

inline double atm_power(double y, const Model& m) {
  if (m.alp_eff == 16.0) {
    const double y2 = y * y;
    return y2 * std::cbrt(y2);
  }
  return std::pow(y, 0.5 * m.alp3);
}

struct AtmCounts {
  std::uint64_t candidates = 0, accepted = 0, c6_skipped = 0;
};

// ATM triangles, each once at its canonical anchor (cuda atm_canonical_kernel).
// ``w``/``dw`` are the weights of its C6 and ``u``/``du`` their contractions.
AtmCounts atm_term(const Model& m, const Graph& graph, const double* x, const double* cell,
                   const std::vector<int>& species, const std::vector<double>& w, const std::vector<double>& dw,
                   const std::vector<double>& u, const std::vector<double>& du, bool derivatives, bool split,
                   Accum& acc) {
  const std::size_t n = species.size();
  const int S = m.S;
  const int threads = n_threads();
  // Per-thread scatter targets for the two non-anchor vertices.
  std::vector<std::vector<double>> t_grad(static_cast<std::size_t>(threads));
  std::vector<std::vector<double>> t_g(static_cast<std::size_t>(threads));
  std::vector<std::vector<double>> t_e(static_cast<std::size_t>(threads));
  std::vector<std::array<double, 6>> t_vir(static_cast<std::size_t>(threads));
  std::vector<AtmCounts> t_counts(static_cast<std::size_t>(threads));
#pragma omp parallel
  {
    const int tid = thread_id();
    std::vector<double>& sgrad = t_grad[static_cast<std::size_t>(tid)];
    std::vector<double>& sg = t_g[static_cast<std::size_t>(tid)];
    std::vector<double>& se = t_e[static_cast<std::size_t>(tid)];
    if (derivatives) {
      sgrad.assign(3 * n, 0.0);
      sg.assign(n, 0.0);
    }
    if (split) se.assign(n, 0.0);
    Sym6 vir;
    AtmCounts counts;
    struct Site {
      double dx, dy, dz, r2, c6, dc6_i, dc6_u, r0;
      int j, s;
    };
    std::vector<Site> sites;
    // Static round-robin: each thread's scatter buffer always receives the same anchors, so the
    // thread-ordered reduction below is deterministic for a given thread count.
#pragma omp for schedule(static, 1)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
      const std::size_t i = static_cast<std::size_t>(ii);
      const Vec3 xi = load(x, ii);
      const int si = species[i];
      const double* ui = u.data() + i * static_cast<std::size_t>(S) * kPad;
      const double* dui = derivatives ? du.data() + i * static_cast<std::size_t>(S) * kPad : nullptr;
      sites.clear();
      const std::int64_t begin = graph.row_ptr[i];
      const std::int64_t end = begin + graph.len[2][i];
      for (std::int64_t e = begin; e < end; ++e) {
        const Edge& edge = graph.edges[static_cast<std::size_t>(e)];
        if (!upper_site(static_cast<int>(i), edge)) continue;
        const Vec3 d = edge_displacement(x, xi, edge, cell);
        const double r2 = math::norm2(d);
        if (!screened(r2, m.disp3_cutoff2)) continue;
        const int j = edge.j;
        const int sj = species[static_cast<std::size_t>(j)];
        const int nref_j = m.nref[static_cast<std::size_t>(sj)];
        const double* wj = w.data() + static_cast<std::size_t>(j) * kPad;
        Site site{d.x, d.y, d.z, r2, dot(ui + sj * kPad, wj, nref_j), 0.0, 0.0,
                  m.pair[static_cast<std::size_t>(si * S + sj)].r0_atm, j, sj};
        if (derivatives) {
          site.dc6_i = dot(dui + sj * kPad, wj, nref_j);
          site.dc6_u = dot(ui + sj * kPad, dw.data() + static_cast<std::size_t>(j) * kPad, nref_j);
        }
        sites.push_back(site);
      }
      double energy = 0.0, g_i = 0.0;
      Vec3 grad_i{0, 0, 0};
      const std::size_t k = sites.size();
      for (std::size_t p = 0; p < k; ++p) {
        const Site& su = sites[p];
        const Vec3 diu{su.dx, su.dy, su.dz};
        const double r2iu = su.r2;
        const double c6iu = su.c6;
        const double inv_c6iu = 1.0 / c6iu;
        const double* uu = u.data() + static_cast<std::size_t>(su.j) * S * kPad;
        const double* duu = derivatives ? du.data() + static_cast<std::size_t>(su.j) * S * kPad : nullptr;
        double g_u = 0.0, e_u = 0.0;
        Vec3 grad_u{0, 0, 0};
        for (std::size_t q = p + 1; q < k; ++q) {
          const Site& sv = sites[q];
          counts.candidates += 1;
          const Vec3 div{sv.dx, sv.dy, sv.dz};
          const Vec3 duv{div.x - diu.x, div.y - diu.y, div.z - diu.z};
          const double r2uv = math::norm2(duv);
          if (!screened(r2uv, m.disp3_cutoff2)) continue;
          const int nref_v = m.nref[static_cast<std::size_t>(sv.s)];
          const double* wv = w.data() + static_cast<std::size_t>(sv.j) * kPad;
          const double c6iv = sv.c6;
          const double c6uv = dot(uu + sv.s * kPad, wv, nref_v);
          if (std::fabs(c6iu) < m.c6_floor || std::fabs(c6iv) < m.c6_floor || std::fabs(c6uv) < m.c6_floor) {
            counts.c6_skipped += 1;
            continue;
          }
          counts.accepted += 1;
          const double r2iv = sv.r2;
          const double r0 = su.r0 * sv.r0 * m.pair[static_cast<std::size_t>(su.s * S + sv.s)].r0_atm;
          const double r2 = r2iu * r2iv * r2uv;
          const double ir1 = 1.0 / std::sqrt(r2);
          const double ir2 = ir1 * ir1;
          const double ir3 = ir2 * ir1;
          const double ir5 = ir3 * ir2;
          const double qd = 6.0 * atm_power(r0 * r0 * ir2, m);
          const double fdmp = 1.0 / (1.0 + qd);
          const double pa = r2iu + r2uv - r2iv;
          const double pb = r2iu - r2uv + r2iv;
          const double pc = -r2iu + r2uv + r2iv;
          const double abc = pa * pb * pc;
          const double ang = 0.375 * abc * ir5 + ir3;
          const double pre = m.s9 * std::sqrt(std::fabs(c6iu * c6iv * c6uv));
          const double e = pre * ang * fdmp;
          energy += e;
          if (split) {
            const double third = e / 3.0;
            e_u += third;
            se[static_cast<std::size_t>(sv.j)] += third;
          }
          if (derivatives) {
            const double* dwv = dw.data() + static_cast<std::size_t>(sv.j) * kPad;
            const double dc6uv_u = dot(duu + sv.s * kPad, wv, nref_v);
            const double dc6uv_v = dot(uu + sv.s * kPad, dwv, nref_v);
            const double dfac = fdmp * fdmp * (0.5 * m.alp3) * qd;
            const double base_ang = 0.375 * ir5;
            const double tail = -2.5 * abc * base_ang - 1.5 * ir3;
            auto partial = [&](double inv_x, double dp) {
              return 2.0 * pre * ((base_ang * dp + tail * inv_x) * fdmp + ang * dfac * inv_x);
            };
            const double s_iu = partial(r2iv * r2uv * ir2, pb * pc + pa * pc - pa * pb);
            const double s_iv = partial(r2iu * r2uv * ir2, -pb * pc + pa * pc + pa * pb);
            const double s_uv = partial(r2iu * r2iv * ir2, pb * pc - pa * pc + pa * pb);
            const Vec3 g_iu{s_iu * diu.x, s_iu * diu.y, s_iu * diu.z};
            const Vec3 g_iv{s_iv * div.x, s_iv * div.y, s_iv * div.z};
            const Vec3 g_uv{s_uv * duv.x, s_uv * duv.y, s_uv * duv.z};
            grad_i.x -= g_iu.x + g_iv.x;
            grad_i.y -= g_iu.y + g_iv.y;
            grad_i.z -= g_iu.z + g_iv.z;
            grad_u.x += g_iu.x - g_uv.x;
            grad_u.y += g_iu.y - g_uv.y;
            grad_u.z += g_iu.z - g_uv.z;
            vir.add_outer(diu, g_iu);
            vir.add_outer(div, g_iv);
            vir.add_outer(duv, g_uv);
            const double inv_pair = 1.0 / (c6iv * c6uv);
            const double half = 0.5 * e;
            g_i += half * (su.dc6_i * inv_c6iu + sv.dc6_i * c6uv * inv_pair);
            g_u += half * (su.dc6_u * inv_c6iu + dc6uv_u * c6iv * inv_pair);
            double* gv = sgrad.data() + 3 * static_cast<std::size_t>(sv.j);
            gv[0] += g_iv.x + g_uv.x;
            gv[1] += g_iv.y + g_uv.y;
            gv[2] += g_iv.z + g_uv.z;
            sg[static_cast<std::size_t>(sv.j)] += half * (sv.dc6_u * c6uv + dc6uv_v * c6iv) * inv_pair;
          }
        }
        if (derivatives) {
          double* gu = sgrad.data() + 3 * static_cast<std::size_t>(su.j);
          gu[0] += grad_u.x;
          gu[1] += grad_u.y;
          gu[2] += grad_u.z;
          sg[static_cast<std::size_t>(su.j)] += g_u;
        }
        if (split) se[static_cast<std::size_t>(su.j)] += e_u;
      }
      acc.e_atm[i] += energy;
      if (split) se[i] += energy / 3.0;
      if (derivatives) {
        double* gi = sgrad.data() + 3 * i;
        gi[0] += grad_i.x;
        gi[1] += grad_i.y;
        gi[2] += grad_i.z;
        sg[i] += g_i;
      }
    }
    for (int c = 0; c < 6; ++c) t_vir[static_cast<std::size_t>(tid)][static_cast<std::size_t>(c)] = vir.v[c];
    t_counts[static_cast<std::size_t>(tid)] = counts;
  }
  // Reduce the per-thread buffers in thread order (deterministic for a fixed thread count).
#pragma omp parallel for schedule(static)
  for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
    const std::size_t i = static_cast<std::size_t>(ii);
    for (int t = 0; t < threads; ++t) {
      if (derivatives) {
        const std::vector<double>& sgrad = t_grad[static_cast<std::size_t>(t)];
        if (sgrad.empty()) continue;
        acc.grad[3 * i] += sgrad[3 * i];
        acc.grad[3 * i + 1] += sgrad[3 * i + 1];
        acc.grad[3 * i + 2] += sgrad[3 * i + 2];
        acc.g[i] += t_g[static_cast<std::size_t>(t)][i];
      }
      if (split && !t_e[static_cast<std::size_t>(t)].empty()) acc.atm_split[i] += t_e[static_cast<std::size_t>(t)][i];
    }
  }
  AtmCounts total;
  for (int t = 0; t < threads; ++t) {
    // Book the virial on atom 0's column (only the total is used).
    if (derivatives && n > 0) {
      for (int c = 0; c < 6; ++c) acc.vir[static_cast<std::size_t>(c) * n] += t_vir[static_cast<std::size_t>(t)][static_cast<std::size_t>(c)];
    }
    total.candidates += t_counts[static_cast<std::size_t>(t)].candidates;
    total.accepted += t_counts[static_cast<std::size_t>(t)].accepted;
    total.c6_skipped += t_counts[static_cast<std::size_t>(t)].c6_skipped;
  }
  return total;
}

// Totals: energy (pair, atm), virial, gradient and atomic energies.
template <class Result>
void finish(const Accum& acc, unsigned properties, Result& result) {
  const std::size_t n = acc.n;
  double e_pair = 0.0, e_atm = 0.0;
  double v[6] = {0, 0, 0, 0, 0, 0};
  for (std::size_t i = 0; i < n; ++i) {
    e_pair += acc.e_pair[i];
    e_atm += acc.e_atm[i];
  }
  for (int c = 0; c < 6; ++c) {
    for (std::size_t i = 0; i < n; ++i) v[c] += acc.vir[static_cast<std::size_t>(c) * n + i];
  }
  result.energy_pair = e_pair;
  result.energy_atm = e_atm;
  result.energy = e_pair + e_atm;
  if (properties & kVirial) result.virial = {v[0], v[5], v[4], v[5], v[1], v[3], v[4], v[3], v[2]};
  if (properties & kGradient) result.gradient = acc.grad;
  if (properties & kAtomEnergies) {
    result.atom_energies.resize(n);
    for (std::size_t i = 0; i < n; ++i) result.atom_energies[i] = acc.e_pair[i] + acc.atm_split[i];
  }
}

std::vector<int> species_indices(const std::vector<std::int32_t>& numbers, std::vector<int>& unique) {
  unique.assign(numbers.begin(), numbers.end());
  std::sort(unique.begin(), unique.end());
  unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
  std::vector<int> species(numbers.size());
  for (std::size_t i = 0; i < numbers.size(); ++i) {
    species[i] = static_cast<int>(std::lower_bound(unique.begin(), unique.end(), numbers[i]) - unique.begin());
  }
  return species;
}

void check_skin(double skin) {
  if (!(skin >= 0.0) || !std::isfinite(skin)) fail(ErrorCode::InvalidArgument, "skin must be finite and non-negative");
}

// ------------------------------------------------------------------ dense LU

// In-place LU with partial pivoting (largest |value|, lowest row on ties) of
// a row-major np x np matrix, swapping whole rows; returns false on a zero pivot.
bool lu_factor(double* a, std::int64_t np, std::vector<std::int64_t>& piv) {
  constexpr std::int64_t kNb = 64;
  piv.assign(static_cast<std::size_t>(np), 0);
  bool ok = true;
  for (std::int64_t k0 = 0; k0 < np; k0 += kNb) {
    const std::int64_t kend = std::min(np, k0 + kNb);
    // Panel: columns [k0, kend), all rows below.
    for (std::int64_t k = k0; k < kend; ++k) {
      std::int64_t p = k;
      double best = std::fabs(a[k * np + k]);
      for (std::int64_t r = k + 1; r < np; ++r) {
        const double v = std::fabs(a[r * np + k]);
        if (v > best) {
          best = v;
          p = r;
        }
      }
      piv[static_cast<std::size_t>(k)] = p;
      if (!(best > 0.0)) ok = false;
      if (p != k) std::swap_ranges(a + k * np, a + (k + 1) * np, a + p * np);
      const double diag = a[k * np + k];
      const std::int64_t rows = np - k - 1;
#pragma omp parallel for schedule(static) if (rows * (kend - k) > 32768)
      for (std::int64_t r = k + 1; r < np; ++r) {
        double* row = a + r * np;
        if (diag != 0.0) row[k] /= diag;
        const double l = row[k];
        const double* top = a + k * np;
        for (std::int64_t c = k + 1; c < kend; ++c) row[c] -= l * top[c];
      }
    }
    if (kend == np) break;
    // U12 = L11^-1 A12 (unit lower triangular), columns split over threads.
    const std::int64_t width = np - kend;
#pragma omp parallel for schedule(static) if (width * (kend - k0) > 32768)
    for (std::int64_t c0 = kend; c0 < np; c0 += 256) {
      const std::int64_t c1 = std::min(np, c0 + 256);
      for (std::int64_t k = k0; k < kend; ++k) {
        const double* top = a + k * np;
        for (std::int64_t r = k + 1; r < kend; ++r) {
          const double l = a[r * np + k];
          double* row = a + r * np;
          for (std::int64_t c = c0; c < c1; ++c) row[c] -= l * top[c];
        }
      }
    }
    // A22 -= L21 U12.
#pragma omp parallel for schedule(static) if ((np - kend) * width > 4096)
    for (std::int64_t r = kend; r < np; ++r) {
      double* row = a + r * np;
      for (std::int64_t k = k0; k < kend; ++k) {
        const double l = row[k];
        if (l == 0.0) continue;
        const double* top = a + k * np;
        for (std::int64_t c = kend; c < np; ++c) row[c] -= l * top[c];
      }
    }
  }
  return ok;
}

void lu_solve(const double* lu, std::int64_t np, const std::vector<std::int64_t>& piv, double* b) {
  for (std::int64_t r = 0; r < np; ++r) {
    const std::int64_t p = piv[static_cast<std::size_t>(r)];
    if (p != r) std::swap(b[r], b[p]);
  }
  for (std::int64_t r = 1; r < np; ++r) {
    double sum = 0.0;
    const double* row = lu + r * np;
    for (std::int64_t c = 0; c < r; ++c) sum += row[c] * b[c];
    b[r] -= sum;
  }
  for (std::int64_t r = np - 1; r >= 0; --r) {
    double sum = 0.0;
    const double* row = lu + r * np;
    for (std::int64_t c = r + 1; c < np; ++c) sum += row[c] * b[c];
    b[r] = (b[r] - sum) / row[r];
  }
}

// Host evaluation has no device poisoning or stream state: failures from run()
// invalidate the neighbor cache, and the context remains reusable.
template <class Impl>
auto evaluate_host_context(Impl& impl, const Geometry& geometry, unsigned properties) {
  std::unique_lock<std::mutex> lock(impl.mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is already evaluating on another thread");
  try {
    return impl.run(geometry, properties);
  } catch (...) {
    impl.neighbors.invalidate();
    throw;
  }
}

}  // namespace

// ================================================================== D3

struct D3HostContext::Impl {
  Impl(const std::int32_t* numbers_in, std::size_t n, const D3Parameters& params, double skin_in,
       std::shared_ptr<const ReferenceData> ref)
      : parameters(params), skin(skin_in), reference(std::move(ref)) {
    if (!reference) fail(ErrorCode::InvalidArgument, "reference data must not be null");
    parameters.validate();
    check_skin(skin);
    checked_int32(static_cast<std::int64_t>(n), "atom count");
    numbers.assign(numbers_in, numbers_in + n);
    for (std::int32_t z : numbers) {
      if (!reference->supports(z)) {
        fail(ErrorCode::UnsupportedElement, "atomic number " + std::to_string(z) + " is not supported (1.." +
                                                std::to_string(reference->max_z()) + ")");
      }
    }
    species = species_indices(numbers, unique);
    build_model();
  }

  void build_model() {
    const std::size_t S = unique.size();
    m.S = static_cast<int>(S);
    m.nref.resize(S);
    m.cnref.assign(S * kPad, 0.0);
    m.maxmask.assign(S, 0u);
    m.c6ref.assign(S * S * kBlock, 0.0);
    for (std::size_t s = 0; s < S; ++s) {
      const int z = unique[s];
      const int nref = reference->nref(z);
      m.nref[s] = nref;
      double maximum = reference->reference_cn(z, 0);
      for (int a = 0; a < nref; ++a) {
        m.cnref[s * kPad + static_cast<std::size_t>(a)] = reference->reference_cn(z, a);
        maximum = std::max(maximum, reference->reference_cn(z, a));
      }
      for (int a = 0; a < nref; ++a) {
        if (reference->reference_cn(z, a) == maximum) m.maxmask[s] |= 1u << a;
      }
    }
    for (std::size_t s = 0; s < S; ++s) {
      for (std::size_t t = 0; t < S; ++t) {
        double* block = m.c6ref.data() + (s * S + t) * kBlock;
        for (int a = 0; a < m.nref[s]; ++a) {
          for (int b = 0; b < m.nref[t]; ++b) block[a * kPad + b] = reference->c6(unique[s], unique[t], a, b);
        }
      }
    }
    m.pair.resize(S * S);
    for (std::size_t s = 0; s < S; ++s) {
      for (std::size_t t = 0; t <= s; ++t) {
        PairConst value{};
        value.rc_cn = reference->rcov(unique[s]) + reference->rcov(unique[t]);
        value.kappa = 3 * reference->r4r2(unique[s]) * reference->r4r2(unique[t]);
        const double r0 = parameters.a1 * std::sqrt(value.kappa) + parameters.a2;
        const double r0_2 = r0 * r0;
        value.r0_6 = r0_2 * r0_2 * r0_2;
        value.r0_8 = value.r0_6 * r0_2;
        value.r0_atm = D3Parameters::kRs9 * reference->rvdw(unique[s], unique[t]);
        m.pair[s * S + t] = value;
        m.pair[t * S + s] = value;
      }
    }
    m.s6 = parameters.s6;
    m.s8 = parameters.s8;
    m.s9 = parameters.s9;
    m.alp_eff = parameters.atm_exponent();
    m.alp3 = parameters.atm_exponent() / 3.0;
    m.cn_cutoff2 = parameters.cutoffs.cn * parameters.cutoffs.cn;
    m.disp2_cutoff2 = parameters.cutoffs.disp2 * parameters.cutoffs.disp2;
    m.disp3_cutoff2 = parameters.cutoffs.disp3 * parameters.cutoffs.disp3;
    m.c6_floor = DBL_EPSILON;
  }

  HostResult run(const Geometry& geometry, unsigned properties) {
    const std::size_t n = numbers.size();
    if (geometry.n_atoms != n) {
      fail(ErrorCode::InvalidArgument, "expected " + std::to_string(n) + " positions, got " +
                                           std::to_string(geometry.n_atoms));
    }
    const Lattice lattice = make_lattice(geometry);
    const bool derivatives = (properties & (kGradient | kVirial)) != 0;
    HostResult result;
    result.has_gradient = (properties & kGradient) != 0;
    result.has_virial = (properties & kVirial) != 0;
    result.has_atom_energies = (properties & kAtomEnergies) != 0;
    stats.evaluations += 1;
    if (n == 0) {
      if (result.has_gradient) result.gradient.clear();
      return result;
    }
    const std::array<double, kViews> radius{
        parameters.cutoffs.cn + skin, parameters.pair_active() ? parameters.cutoffs.disp2 + skin : 0.0,
        parameters.atm_active() ? parameters.cutoffs.disp3 + skin : 0.0};
    StageTimer timer("d3", n);
    neighbors.ensure(geometry, lattice, radius, skin, result.info, stats);
    timer.mark("neighbors");
    const Graph& graph = neighbors.graph;
    result.info.cn_edges = graph.view_edges(0);
    result.info.pair_edges = graph.view_edges(1);
    result.info.atm_edges = graph.view_edges(2);
    const double* x = geometry.positions;
    const double* cell = lattice.cell.data();
    acc.reset(n, false);

    // Coordination numbers and reference weights.
    std::vector<double> cn(n);
#pragma omp parallel for schedule(dynamic, 16)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
      const std::size_t i = static_cast<std::size_t>(ii);
      const Vec3 xi = load(x, ii);
      double sum = 0.0;
      for (std::int64_t e = graph.row_ptr[i]; e < graph.row_ptr[i] + graph.len[0][i]; ++e) {
        const Edge& edge = graph.edges[static_cast<std::size_t>(e)];
        const double r2 = math::norm2(edge_displacement(x, xi, edge, cell));
        if (r2 > m.cn_cutoff2 || r2 < math::kCnExclusionR2) continue;
        const double rc = m.pair[static_cast<std::size_t>(species[i] * m.S + species[static_cast<std::size_t>(edge.j)])].rc_cn;
        sum += math::cn_count(rc, std::sqrt(r2));
      }
      cn[i] = sum;
    }
    w.assign(n * kPad, 0.0);
    dw.assign(derivatives ? n * kPad : 0, 0.0);
#pragma omp parallel for schedule(static)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
      const std::size_t i = static_cast<std::size_t>(ii);
      const std::size_t s = static_cast<std::size_t>(species[i]);
      const int nref = m.nref[s];
      const double* cnref = m.cnref.data() + s * kPad;
      const double c = cn[i];
      const double wf2 = 2.0 * math::kWf;
      double gauss[kPad];
      double norm = 0.0, dnorm = 0.0;
      for (int a = 0; a < kPad; ++a) {
        gauss[a] = 0.0;
        if (a >= nref) continue;
        const double delta = c - cnref[a];
        gauss[a] = std::exp(-math::kWf * (delta * delta));
        norm += gauss[a];
        if (derivatives) dnorm += wf2 * (cnref[a] - c) * gauss[a];
      }
      norm = 1.0 / norm;
      for (int a = 0; a < nref; ++a) {
        double value = gauss[a] * norm;
        if (math::is_exceptional(value)) value = ((m.maxmask[s] >> a) & 1u) ? 1.0 : 0.0;
        w[i * kPad + static_cast<std::size_t>(a)] = value;
        if (derivatives) {
          const double expd = wf2 * (cnref[a] - c) * gauss[a];
          double derivative = expd * norm - gauss[a] * dnorm * (norm * norm);
          if (math::is_exceptional(derivative)) derivative = 0.0;
          dw[i * kPad + static_cast<std::size_t>(a)] = derivative;
        }
      }
    }
    contract(m, species, w, u);
    if (derivatives) contract(m, species, dw, du);
    else du.clear();
    timer.mark("cn_weights");

    if (parameters.pair_active()) pair_term(m, graph, x, cell, species, w, u, du, {}, derivatives, acc);
    timer.mark("pair");
    if (parameters.atm_active()) {
      const AtmCounts counts = atm_term(m, graph, x, cell, species, w, dw, u, du, derivatives,
                                        result.has_atom_energies, acc);
      result.info.atm_candidates = counts.candidates;
      result.info.atm_accepted = counts.accepted;
      result.info.atm_c6_skipped = counts.c6_skipped;
    }
    timer.mark("atm");
    // CN-mediated derivatives (owner rows).
    if (derivatives) {
#pragma omp parallel for schedule(dynamic, 16)
      for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        const Vec3 xi = load(x, ii);
        const double gi = acc.g[i];
        Vec3 grad_i{0, 0, 0};
        Sym6 vir;
        for (std::int64_t e = graph.row_ptr[i]; e < graph.row_ptr[i] + graph.len[0][i]; ++e) {
          const Edge& edge = graph.edges[static_cast<std::size_t>(e)];
          const Vec3 d = edge_displacement(x, xi, edge, cell);
          const double r2 = math::norm2(d);
          if (r2 > m.cn_cutoff2 || r2 < math::kCnExclusionR2) continue;
          const double rc = m.pair[static_cast<std::size_t>(species[i] * m.S + species[static_cast<std::size_t>(edge.j)])].rc_cn;
          const double rr = std::sqrt(r2);
          const double cf = math::cn_count(rc, rr);
          const double scale = (gi + acc.g[static_cast<std::size_t>(edge.j)]) * math::cn_count_derivative(cf, rc, r2) / rr;
          const Vec3 de{scale * d.x, scale * d.y, scale * d.z};
          grad_i.x -= de.x;
          grad_i.y -= de.y;
          grad_i.z -= de.z;
          vir.add_outer(d, {0.5 * de.x, 0.5 * de.y, 0.5 * de.z});
        }
        acc.grad[3 * i] += grad_i.x;
        acc.grad[3 * i + 1] += grad_i.y;
        acc.grad[3 * i + 2] += grad_i.z;
        vir.add_to(acc.vir, i, n);
      }
    }
    timer.mark("cn_reverse");
    finish(acc, properties, result);
    return result;
  }

  D3Parameters parameters;
  double skin;
  std::shared_ptr<const ReferenceData> reference;
  std::vector<std::int32_t> numbers;
  std::vector<int> unique, species;
  Model m;
  NeighborCache neighbors;
  Accum acc;
  std::vector<double> w, dw, u, du;
  ContextStats stats;
  std::mutex mutex;
};

D3HostContext::D3HostContext(const std::int32_t* numbers, std::size_t n_atoms, const D3Parameters& parameters,
                             double skin, std::shared_ptr<const ReferenceData> reference)
    : impl_(std::make_unique<Impl>(numbers, n_atoms, parameters, skin, std::move(reference))) {}

D3HostContext::~D3HostContext() = default;

HostResult D3HostContext::evaluate(const Geometry& geometry, unsigned properties) {
  return evaluate_host_context(*impl_, geometry, properties);
}

void D3HostContext::invalidate_neighbors() noexcept { impl_->neighbors.invalidate(); }
std::size_t D3HostContext::n_atoms() const noexcept { return impl_->numbers.size(); }

ContextStats D3HostContext::stats() const {
  ContextStats stats = impl_->stats;
  stats.capacity_edges = static_cast<std::int64_t>(impl_->neighbors.capacity());
  return stats;
}

// ================================================================== D4

namespace {

constexpr double kKcnD4 = 7.5;
constexpr double kCnMax = 8.0;
constexpr double kEeqReg = 1.0e-14;
constexpr double kSqrtPi = 1.7724538509055159;
constexpr double kSqrt2Pi = 0.79788456080286541;  // sqrt(2/pi)
constexpr double kEpsNorm = 1.4916681462400413e-154;
constexpr double kEwaldEps = 1.4901161193847656e-08;
constexpr double kWsTol = 0.01;
constexpr double kK4 = 4.10451;
constexpr double kK5 = 19.08857;

inline double erf_count(double rc, double r) { return 0.5 * (1.0 + std::erf(-kKcnD4 * (r - rc) / rc)); }

inline double erf_dcount(double rc, double r) {
  const double exponent = kKcnD4 * (r - rc) / rc;
  return -(kKcnD4 * std::exp(-(exponent * exponent))) / (kSqrtPi * rc);
}

inline double zeta(double a, double c, double qref, double qmod) {
  if (qmod < 0.0) return std::exp(a);
  return std::exp(a * (1.0 - std::exp(c * (1.0 - qref / qmod))));
}

inline double dzeta(double a, double c, double qref, double qmod) {
  if (qmod <= 0.0) return 0.0;
  return -a * c * std::exp(c * (1.0 - qref / qmod)) * zeta(a, c, qref, qmod) * qref / (qmod * qmod);
}

// Wigner-Seitz images of the pair (a, b) in upstream mode; 27-bit mask.
unsigned ws_images(const EwaldSetup& e, const double* xa, const double* xb, int& count) {
  const double rx = xa[0] - xb[0], ry = xa[1] - xb[1], rz = xa[2] - xb[2];
  double dist[27];
  double best = 0.0;
  for (int c = 0; c < 27; ++c) {
    const double* t = e.ws_candidates.data() + 3 * c;
    const double vx = rx - t[0], vy = ry - t[1], vz = rz - t[2];
    dist[c] = vx * vx + vy * vy + vz * vz;
    best = c == 0 ? dist[c] : std::fmin(best, dist[c]);
  }
  unsigned mask = 0u;
  count = 0;
  for (int c = 0; c < 27; ++c) {
    if (std::fabs(dist[c] - best) <= kWsTol) {
      mask |= 1u << c;
      count += 1;
    }
  }
  return mask;
}

constexpr double kErfOne = 5.9;           // erf(x) rounds to exactly 1 beyond (erfc(5.9) = 3.7e-17 < 2^-54)
constexpr double kConvergedScreen = 6.5;  // erfc(x) < 4e-20 beyond
constexpr double kExpZero = 6.8;          // exp(-x^2) < 1e-20 beyond

// Periodic EEQ lattice sums, as the optimised CUDA tiles: real-space terms over the translations
// sorted by length, stopped once both error functions are exactly one (upstream) or erfc is
// below 4e-20 (converged); the reciprocal sum is separable, sum_G e_G cos(G.(x_b - x_a)) =
// sum_G e_G (c_a c_b + s_a s_b), and equal for every Wigner-Seitz image (G.T is a multiple of 2 pi).
struct FastEwald {
  const EwaldSetup* setup = nullptr;
  std::vector<double> trans;     // [T * 4] x, y, z, |T| sorted by length
  std::vector<double> recip;     // [G * 4] Gx, Gy, Gz, e_G = 4 pi / V exp(-G^2 / 4 alpha^2) / G^2
  std::vector<double> recip_s;   // [G * 6] e_G (gfac G_a G_b - delta_ab), Voigt order
  std::vector<double> c, s;      // [n * G] cos and sin of G . x_a

  void build(const EwaldSetup& e) {
    setup = &e;
    const std::size_t T = e.n_trans();
    std::vector<std::size_t> order(T);
    std::vector<double> len(T);
    for (std::size_t k = 0; k < T; ++k) {
      const double* t = e.dtrans.data() + 3 * k;
      len[k] = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
      order[k] = k;
    }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return len[a] < len[b]; });
    trans.resize(4 * T);
    for (std::size_t k = 0; k < T; ++k) {
      std::copy_n(e.dtrans.data() + 3 * order[k], 3, trans.data() + 4 * k);
      trans[4 * k + 3] = len[order[k]];
    }
    const std::size_t G = e.n_recip();
    recip.resize(4 * G);
    recip_s.resize(6 * G);
    const double fac = 4 * 3.141592653589793 / e.volume;
    const double alp2 = e.alpha * e.alpha;
    for (std::size_t k = 0; k < G; ++k) {
      const double* g = e.rtrans.data() + 3 * k;
      const double g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
      const double etmp = fac * std::exp(-0.25 * g2 / alp2) / g2;
      const double gfac = 2.0 / g2 + 0.5 / alp2;
      std::copy_n(g, 3, recip.data() + 4 * k);
      recip[4 * k + 3] = etmp;
      const double t6[6] = {gfac * g[0] * g[0] - 1.0, gfac * g[1] * g[1] - 1.0, gfac * g[2] * g[2] - 1.0,
                            gfac * g[1] * g[2], gfac * g[0] * g[2], gfac * g[0] * g[1]};
      for (int v = 0; v < 6; ++v) recip_s[6 * k + static_cast<std::size_t>(v)] = etmp * t6[v];
    }
  }

  void structure_factors(const double* x, std::size_t n) {
    const std::size_t G = setup->n_recip();
    c.resize(n * G);
    s.resize(n * G);
#pragma omp parallel for schedule(static)
    for (std::int64_t aa = 0; aa < static_cast<std::int64_t>(n); ++aa) {
      const std::size_t a = static_cast<std::size_t>(aa);
      for (std::size_t k = 0; k < G; ++k) {
        const double* g = recip.data() + 4 * k;
        const double phase = x[3 * a] * g[0] + x[3 * a + 1] * g[1] + x[3 * a + 2] * g[2];
        c[a * G + k] = std::cos(phase);
        s[a * G + k] = std::sin(phase);
      }
    }
  }

  // Real-space sums for one displacement: value and, weighted by ``scale``, dg and ds.
  template <bool Value, bool Deriv>
  void real_sums(const double vec[3], double gam, double scale, double& value, double dg[3], double ds[6]) const {
    const EwaldSetup& e = *setup;
    const bool converged = e.mode == EwaldMode::Converged;
    const double cut = converged ? kConvergedScreen : kErfOne;
    const double screened = cut / std::fmin(e.alpha, gam);
    const double limit = converged ? std::fmin(screened, e.real_cutoff) : screened;
    const double limit2 = limit * limit;
    const double vlen = std::sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]);
    const double gam2 = gam * gam, alp2 = e.alpha * e.alpha;
    const std::size_t T = trans.size() / 4;
    for (std::size_t t = 0; t < T; ++t) {
      const double* tr = trans.data() + 4 * t;
      if (tr[3] - vlen > limit) break;  // |vec + T| >= |T| - |vec|
      const double vx = vec[0] + tr[0], vy = vec[1] + tr[1], vz = vec[2] + tr[2];
      const double r2 = vx * vx + vy * vy + vz * vz;
      if (r2 > limit2 || r2 < kEwaldEps * kEwaldEps) continue;
      const double r1 = std::sqrt(r2);
      const double inv = 1.0 / r1;
      const double xg = gam * r1, xa = e.alpha * r1;
      double fg, fa;
      if (!converged) {
        fg = xg > cut ? 1.0 : std::erf(xg);
        fa = xa > cut ? 1.0 : std::erf(xa);
        if (Value) value += (fg - fa) * inv;
      } else {
        fa = xa > cut ? 0.0 : std::erfc(xa);
        fg = xg > cut ? 0.0 : std::erfc(xg);
        if (Value) value += (fa - fg) * inv;
      }
      if (Deriv) {
        const double inv2 = inv * inv;
        const double eg = xg > kExpZero ? 0.0 : 2 * gam * std::exp(-r2 * gam2);
        const double ea = xa > kExpZero ? 0.0 : 2 * e.alpha * std::exp(-r2 * alp2);
        double dtmp = !converged ? (eg - ea) * inv2 / kSqrtPi + (fa - fg) * inv2 * inv
                                 : ((eg - ea) / kSqrtPi - (fa - fg) * inv) * inv2;
        dtmp *= scale;
        dg[0] += dtmp * vx;
        dg[1] += dtmp * vy;
        dg[2] += dtmp * vz;
        ds[0] += dtmp * vx * vx;
        ds[1] += dtmp * vy * vy;
        ds[2] += dtmp * vz * vz;
        ds[3] += dtmp * vy * vz;
        ds[4] += dtmp * vx * vz;
        ds[5] += dtmp * vx * vy;
      }
    }
  }

  // Real-space part of a pair (Wigner-Seitz averaged in upstream mode).
  template <bool Value, bool Deriv>
  void pair_real(const double* xa, const double* xb, double gam, double& value, double dg[3], double ds[6]) const {
    const double vec0[3] = {xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]};
    if (setup->mode == EwaldMode::Converged) {
      real_sums<Value, Deriv>(vec0, gam, 1.0, value, dg, ds);
      return;
    }
    int count = 0;
    const unsigned mask = ws_images(*setup, xa, xb, count);
    const double wsw = 1.0 / static_cast<double>(count);
    for (int cand = 0; cand < 27; ++cand) {
      if (!((mask >> cand) & 1u)) continue;
      const double* t = setup->ws_candidates.data() + 3 * cand;
      const double v[3] = {vec0[0] + t[0], vec0[1] + t[1], vec0[2] + t[2]};
      double part = 0.0;
      real_sums<Value, Deriv>(v, gam, wsw, part, dg, ds);
      value += part * wsw;
    }
  }

  double value(std::size_t a, std::size_t b, const double* xa, const double* xb, double gam) const {
    double v = 0.0;
    pair_real<true, false>(xa, xb, gam, v, nullptr, nullptr);
    const std::size_t G = recip.size() / 4;
    const double* ca = c.data() + a * G;
    const double* sa = s.data() + a * G;
    const double* cb = c.data() + b * G;
    const double* sb = s.data() + b * G;
    double rec = 0.0;
    for (std::size_t k = 0; k < G; ++k) rec += recip[4 * k + 3] * (ca[k] * cb[k] + sa[k] * sb[k]);
    return v + rec;
  }

  // d(element)/d(x_b - x_a) and its Voigt strain derivative.
  void derivative(std::size_t a, std::size_t b, const double* xa, const double* xb, double gam, double dg[3],
                  double ds[6]) const {
    for (int k = 0; k < 3; ++k) dg[k] = 0.0;
    for (int k = 0; k < 6; ++k) ds[k] = 0.0;
    double unused = 0.0;
    pair_real<false, true>(xa, xb, gam, unused, dg, ds);
    const std::size_t G = recip.size() / 4;
    const double* ca = c.data() + a * G;
    const double* sa = s.data() + a * G;
    const double* cb = c.data() + b * G;
    const double* sb = s.data() + b * G;
    for (std::size_t k = 0; k < G; ++k) {
      const double* g = recip.data() + 4 * k;
      const double cosk = ca[k] * cb[k] + sa[k] * sb[k];
      const double sink = sb[k] * ca[k] - cb[k] * sa[k];  // sin(G.(x_b - x_a))
      const double sine = -sink * g[3];
      dg[0] += sine * g[0];
      dg[1] += sine * g[1];
      dg[2] += sine * g[2];
      const double* t6 = recip_s.data() + 6 * k;
      for (int v = 0; v < 6; ++v) ds[v] += cosk * t6[v];
    }
  }
};

}  // namespace

struct D4HostContext::Impl {
  Impl(const std::int32_t* numbers_in, std::size_t n, const D4Parameters& params, double skin_in,
       double total_charge, const EeqOptions& eeq_options, std::shared_ptr<const D4ReferenceData> ref)
      : parameters(params), skin(skin_in), charge(total_charge), eeq(eeq_options), reference(std::move(ref)) {
    if (!reference) fail(ErrorCode::InvalidArgument, "reference data must not be null");
    parameters.validate();
    eeq.validate();
    check_skin(skin);
    if (!std::isfinite(charge)) fail(ErrorCode::InvalidArgument, "the total charge must be finite");
    checked_int32(static_cast<std::int64_t>(n), "atom count");
    numbers.assign(numbers_in, numbers_in + n);
    for (std::int32_t z : numbers) {
      if (!reference->supports(z)) {
        fail(ErrorCode::UnsupportedElement, "atomic number " + std::to_string(z) +
                                                " is not supported by D4 (1.." + std::to_string(reference->max_z()) +
                                                ")");
      }
    }
    species = species_indices(numbers, unique);
    t = make_d4_species(*reference, unique, parameters.ga, parameters.gc);
    const std::size_t S = unique.size();
    m.S = static_cast<int>(S);
    m.nref = t.nref;
    m.cnref = t.cnref;
    m.maxmask = t.maxmask;
    m.c6ref = t.c6ref;
    m.pair.resize(S * S);
    const double k6 = 2 * std::pow(11.28174, 2.0);
    for (std::size_t s = 0; s < S; ++s) {
      for (std::size_t v = 0; v <= s; ++v) {
        PairConst value{};
        value.rc_cn = t.rcov[s] + t.rcov[v];
        value.kappa = 3 * t.r4r2[s] * t.r4r2[v];
        const double r0 = parameters.a1 * std::sqrt(value.kappa) + parameters.a2;
        const double r0_2 = r0 * r0;
        value.r0_6 = r0_2 * r0_2 * r0_2;
        value.r0_8 = value.r0_6 * r0_2;
        value.r0_atm = r0;
        const double xx = std::fabs(t.en[s] - t.en[v]) + kK5;
        value.aux = kK4 * std::exp(-(xx * xx) / k6);
        m.pair[s * S + v] = value;
        m.pair[v * S + s] = value;
      }
    }
    m.s6 = parameters.s6;
    m.s8 = parameters.s8;
    m.s9 = parameters.s9;
    m.alp_eff = parameters.atm_exponent();
    m.alp3 = parameters.atm_exponent() / 3.0;
    m.cn_cutoff2 = parameters.cutoffs.cn * parameters.cutoffs.cn;
    m.disp2_cutoff2 = parameters.cutoffs.disp2 * parameters.cutoffs.disp2;
    m.disp3_cutoff2 = parameters.cutoffs.disp3 * parameters.cutoffs.disp3;
    m.c6_floor = DBL_MIN;
  }

  void build_ewald(const Geometry& geometry) {
    if (eeq.ewald == EwaldMode::Upstream) {
      setup = upstream_ewald(geometry.cell);
    } else {
      double span = 0.0;
      for (int a = -1; a <= 1; a += 2) {
        for (int b = -1; b <= 1; b += 2) {
          double d[3];
          for (int c = 0; c < 3; ++c) {
            d[c] = geometry.cell[static_cast<std::size_t>(c)] + a * geometry.cell[static_cast<std::size_t>(3 + c)] +
                   b * geometry.cell[static_cast<std::size_t>(6 + c)];
          }
          span = std::max(span, std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
        }
      }
      const double rad_max = *std::max_element(t.rad.begin(), t.rad.end());
      setup = converged_ewald(geometry.cell, 0.0, 1.0 / std::sqrt(2.0 * rad_max * rad_max), span);
    }
    const std::size_t S = t.z.size();
    self_diag.assign(S, 0.0);
    self_vir.assign(6 * S, 0.0);
    const double sqrt2pi = std::sqrt(2.0 / 3.141592653589793);
    const double sqrtpi = std::sqrt(3.141592653589793);
    for (std::size_t s = 0; s < S; ++s) {
      const double gam = 1.0 / std::sqrt(2.0 * t.rad[s] * t.rad[s]);
      self_diag[s] = ewald_self_value(setup, gam) + (t.eta[s] + sqrt2pi / t.rad[s] - 2 * setup.alpha / sqrtpi);
      double ds[9];
      ewald_self_derivative(setup, gam, ds);
      const double voigt[6] = {ds[0], ds[4], ds[8], ds[5], ds[2], ds[1]};
      std::copy(voigt, voigt + 6, self_vir.begin() + static_cast<std::ptrdiff_t>(6 * s));
    }
    fast.build(setup);
    ewald_valid = true;
    ewald_cell = geometry.cell;
    ewald_mode = eeq.ewald;
  }

  D4Result run(const Geometry& input, unsigned properties) {
    const std::size_t n = numbers.size();
    if (input.n_atoms != n) {
      fail(ErrorCode::InvalidArgument, "expected " + std::to_string(n) + " positions, got " +
                                           std::to_string(input.n_atoms));
    }
    Geometry geometry = input;
    const bool periodic = input.pbc[0] || input.pbc[1] || input.pbc[2];
    geometry.pbc = {periodic, periodic, periodic};
    const Lattice lattice = make_lattice(geometry);
    const bool derivatives = (properties & (kGradient | kVirial)) != 0;
    const bool atm = parameters.atm_active();
    D4Result result;
    result.has_gradient = (properties & kGradient) != 0;
    result.has_virial = (properties & kVirial) != 0;
    result.has_atom_energies = (properties & kAtomEnergies) != 0;
    result.eeq.solver = "direct";
    result.eeq.ewald = periodic ? (eeq.ewald == EwaldMode::Upstream ? "upstream" : "converged") : "none";
    stats.evaluations += 1;
    if (n == 0) return result;
    const std::size_t np = n + 1;
    const std::size_t matrix_bytes = checked_mul(checked_mul(np, np, "EEQ matrix size"), sizeof(double),
                                                 "EEQ matrix size");
    const std::size_t matrix_limit = eeq.max_matrix_bytes > 0 ? eeq.max_matrix_bytes : host_memory_bytes() / 2;
    if (matrix_limit > 0 && matrix_bytes > matrix_limit) {
      fail(ErrorCode::OutOfDeviceMemory,
           "the host D4 charge model (EEQ) solves a dense " + std::to_string(np) + " x " + std::to_string(np) +
               " system (O(N^2) memory, O(N^3) time): " + std::to_string(n) + " atoms need " +
               std::to_string(matrix_bytes) + " bytes, above the limit of " + std::to_string(matrix_limit) +
               " bytes (" + (eeq.max_matrix_bytes > 0 ? "the configured limit" : "half of the physical memory") +
               "); use a CUDA model (iterative EEQ solver) or D3 for systems of this size");
    }
    result.eeq.matrix_bytes = matrix_bytes;
    const double* x = geometry.positions;
    const double* cell = lattice.cell.data();
    std::vector<double> wrapped;
    const double* xe = x;
    if (periodic) {
      wrapped.assign(x, x + 3 * n);
      wrap_to_central_cell(wrapped, geometry.cell);
      xe = wrapped.data();
      if (!ewald_valid || ewald_cell != geometry.cell || ewald_mode != eeq.ewald) build_ewald(geometry);
      fast.structure_factors(xe, n);
      result.eeq.alpha = setup.alpha;
      result.eeq.n_trans = static_cast<std::int64_t>(setup.n_trans());
      result.eeq.n_recip = static_cast<std::int64_t>(setup.n_recip());
    }
    const std::array<double, kViews> radius{parameters.cn_radius() + skin,
                                            parameters.pair_active() ? parameters.cutoffs.disp2 + skin : 0.0,
                                            atm ? parameters.cutoffs.disp3 + skin : 0.0};
    StageTimer timer("d4", n);
    neighbors.ensure(geometry, lattice, radius, skin, result.info, stats);
    timer.mark("neighbors");
    const Graph& graph = neighbors.graph;
    result.info.cn_edges = graph.view_edges(0);
    result.info.pair_edges = graph.view_edges(1);
    result.info.atm_edges = graph.view_edges(2);
    acc.reset(n, true);
    const double cn_cut2 = parameters.cutoffs.cn * parameters.cutoffs.cn;
    const double eeq_cut2 = D4Parameters::kEeqCnCutoff * D4Parameters::kEeqCnCutoff;
    const int S = m.S;

    // D4 and EEQ coordination numbers, the EEQ right-hand side and dX/dcn.
    std::vector<double> cn(n), dxfac(n), rhs(np);
#pragma omp parallel for schedule(dynamic, 16)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
      const std::size_t i = static_cast<std::size_t>(ii);
      const Vec3 xi = load(x, ii);
      const int si = species[i];
      double sum = 0.0, raw = 0.0;
      for (std::int64_t e = graph.row_ptr[i]; e < graph.row_ptr[i] + graph.len[0][i]; ++e) {
        const Edge& edge = graph.edges[static_cast<std::size_t>(e)];
        const double r2 = math::norm2(edge_displacement(x, xi, edge, cell));
        if (r2 < math::kCnExclusionR2) continue;
        const bool in_cn = r2 <= cn_cut2;
        const bool in_eeq = r2 <= eeq_cut2;
        if (!in_cn && !in_eeq) continue;
        const PairConst& pc = m.pair[static_cast<std::size_t>(si * S + species[static_cast<std::size_t>(edge.j)])];
        const double count = erf_count(pc.rc_cn, std::sqrt(r2));
        if (in_cn) sum += pc.aux * count;
        if (in_eeq) raw += count;
      }
      cn[i] = sum;
      const double capped = std::log(1.0 + std::exp(kCnMax)) - std::log(1.0 + std::exp(kCnMax - raw));
      const double dcap = std::exp(kCnMax) / (std::exp(kCnMax) + std::exp(raw));
      const double tmp = t.kcnchi[static_cast<std::size_t>(si)] / std::sqrt(capped + kEeqReg);
      rhs[i] = -t.chi[static_cast<std::size_t>(si)] + tmp * capped;
      dxfac[i] = 0.5 * tmp * dcap;
    }
    rhs[n] = charge;
    timer.mark("cn");

    // EEQ: the bordered Coulomb matrix (pairs with the larger index as centre).
    kmat.assign(np * np, 0.0);
    double* k = kmat.data();
#pragma omp parallel for schedule(dynamic, 4)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
      const std::size_t i = static_cast<std::size_t>(ii);
      const std::size_t si = static_cast<std::size_t>(species[i]);
      k[i * np + i] = periodic ? self_diag[si] : t.eta[si] + kSqrt2Pi / t.rad[si];
      k[i * np + n] = 1.0;
      for (std::size_t j = 0; j < i; ++j) {
        const std::size_t sj = static_cast<std::size_t>(species[j]);
        double value;
        if (!periodic) {
          const double vx = xe[3 * j] - xe[3 * i], vy = xe[3 * j + 1] - xe[3 * i + 1], vz = xe[3 * j + 2] - xe[3 * i + 2];
          const double r2 = vx * vx + vy * vy + vz * vz;
          const double gam = 1.0 / (t.rad[si] * t.rad[si] + t.rad[sj] * t.rad[sj]);
          value = std::erf(std::sqrt(r2 * gam)) / std::sqrt(r2);
        } else {
          const double gam = 1.0 / std::sqrt(t.rad[si] * t.rad[si] + t.rad[sj] * t.rad[sj]);
          value = fast.value(i, j, xe + 3 * i, xe + 3 * j, gam);
        }
        k[i * np + j] = value;
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < i; ++j) k[j * np + i] = k[i * np + j];
      k[n * np + i] = 1.0;
    }
    k[n * np + n] = 0.0;
    timer.mark("eeq_assemble");
    if (!lu_factor(k, static_cast<std::int64_t>(np), pivots)) {
      fail(ErrorCode::ChargeSystemSingular, "the EEQ charge equations are singular");
    }
    std::vector<double> q(rhs);
    lu_solve(k, static_cast<std::int64_t>(np), pivots, q.data());
    timer.mark("eeq_solve");

    // Charge-scaled weights w (dw/dCN, dw/dq) and neutral weights w0 for ATM.
    const std::size_t wsize = n * kPad;
    w.assign(wsize, 0.0);
    dw.assign(derivatives ? wsize : 0, 0.0);
    dwq.assign(derivatives ? wsize : 0, 0.0);
    w0.assign(atm ? wsize : 0, 0.0);
    dw0.assign(atm && derivatives ? wsize : 0, 0.0);
#pragma omp parallel for schedule(static)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
      const std::size_t i = static_cast<std::size_t>(ii);
      const std::size_t s = static_cast<std::size_t>(species[i]);
      const int* ngw = t.ngw.data() + s * kPad;
      const double* cnref = t.cnref.data() + s * kPad;
      const double c = cn[i];
      double expw[kPad], expd[kPad];
      double norm = 0.0, dnorm = 0.0;
      for (int a = 0; a < kPad; ++a) {
        expw[a] = 0.0;
        expd[a] = 0.0;
        for (int kk = 1; kk <= ngw[a]; ++kk) {
          const double wf = kk * parameters.wf;
          const double delta = c - cnref[a];
          const double gw = std::exp(-wf * (delta * delta));
          norm += gw;
          expw[a] += gw;
          if (derivatives) {
            const double dgw = 2 * wf * (cnref[a] - c) * gw;
            dnorm += dgw;
            expd[a] += dgw;
          }
        }
      }
      norm = std::fabs(norm) > kEpsNorm ? 1.0 / norm : 0.0;
      const unsigned maxmask = t.maxmask[s];
      const double zi = t.zeff[s];
      const double gi = t.gi[s];
      const double qi = q[i] + zi;
      for (int a = 0; a < kPad; ++a) {
        double gwk = expw[a] * norm;
        if (math::is_exceptional(gwk) || norm == 0.0) gwk = ((maxmask >> a) & 1u) ? 1.0 : 0.0;
        double dgwk = 0.0;
        if (derivatives) {
          dgwk = norm * (expd[a] - expw[a] * dnorm * norm);
          if (math::is_exceptional(dgwk) || norm == 0.0) dgwk = 0.0;
        }
        if (ngw[a] == 0) {
          gwk = 0.0;
          dgwk = 0.0;
        }
        const double qref = t.qref[s * kPad + static_cast<std::size_t>(a)];
        const double scale = zeta(parameters.ga, gi, qref, qi);
        const std::size_t slot = i * kPad + static_cast<std::size_t>(a);
        w[slot] = gwk * scale;
        if (derivatives) {
          dw[slot] = dgwk * scale;
          dwq[slot] = gwk * dzeta(parameters.ga, gi, qref, qi);
        }
        if (atm) {
          const double scale0 = zeta(parameters.ga, gi, qref, zi);
          w0[slot] = gwk * scale0;
          if (derivatives) dw0[slot] = dgwk * scale0;
        }
      }
    }
    contract(m, species, w, u);
    if (derivatives) {
      contract(m, species, dw, du);
      contract(m, species, dwq, duq);
    } else {
      du.clear();
      duq.clear();
    }
    timer.mark("weights");
    if (parameters.pair_active()) pair_term(m, graph, x, cell, species, w, u, du, duq, derivatives, acc);
    timer.mark("pair");

    // Adjoint of the charge equations, K [nu; lambda] = [dE/dq; 0] (K symmetric).
    std::vector<double> nu;
    if (derivatives) {
      nu.assign(np, 0.0);
      std::copy(acc.gq.begin(), acc.gq.end(), nu.begin());
      lu_solve(k, static_cast<std::int64_t>(np), pivots, nu.data());
    }

    // ATM with neutral C6 (its charge derivative does not enter dftd4's gradient).
    if (atm) {
      contract(m, species, w0, u0);
      if (derivatives) contract(m, species, dw0, du0);
      else du0.clear();
      const AtmCounts counts = atm_term(m, graph, x, cell, species, w0, dw0, u0, du0, derivatives,
                                        result.has_atom_energies, acc);
      result.info.atm_candidates = counts.candidates;
      result.info.atm_accepted = counts.accepted;
      result.info.atm_c6_skipped = counts.c6_skipped;
    }
    timer.mark("adjoint_atm");

    if (derivatives) {
      eeq_reverse(xe, q, nu, periodic);
      timer.mark("eeq_reverse");
      // CN reverse: D4 CN through dE/dCN and the EEQ right-hand side through nu.
#pragma omp parallel for schedule(dynamic, 16)
      for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        const Vec3 xi = load(x, ii);
        const int si = species[i];
        const double gi = acc.g[i];
        const double hi = nu[i] * dxfac[i];
        Vec3 grad_i{0, 0, 0};
        Sym6 vir;
        for (std::int64_t e = graph.row_ptr[i]; e < graph.row_ptr[i] + graph.len[0][i]; ++e) {
          const Edge& edge = graph.edges[static_cast<std::size_t>(e)];
          const Vec3 dv = edge_displacement(x, xi, edge, cell);
          const double r2 = math::norm2(dv);
          if (r2 < math::kCnExclusionR2) continue;
          const bool in_cn = r2 <= cn_cut2;
          const bool in_eeq = r2 <= eeq_cut2;
          if (!in_cn && !in_eeq) continue;
          const std::size_t j = static_cast<std::size_t>(edge.j);
          const PairConst& pc = m.pair[static_cast<std::size_t>(si * S + species[j])];
          const double rr = std::sqrt(r2);
          const double dcount = erf_dcount(pc.rc_cn, rr);
          double weight = 0.0;
          if (in_cn) weight += pc.aux * (gi + acc.g[j]);
          if (in_eeq) weight += hi + nu[j] * dxfac[j];
          const double scale = weight * dcount / rr;
          const Vec3 de{scale * dv.x, scale * dv.y, scale * dv.z};
          grad_i.x -= de.x;
          grad_i.y -= de.y;
          grad_i.z -= de.z;
          vir.add_outer(dv, {0.5 * de.x, 0.5 * de.y, 0.5 * de.z});
        }
        acc.grad[3 * i] += grad_i.x;
        acc.grad[3 * i + 1] += grad_i.y;
        acc.grad[3 * i + 2] += grad_i.z;
        vir.add_to(acc.vir, i, n);
      }
    }
    timer.mark("cn_reverse");
    result.charges.assign(q.begin(), q.begin() + static_cast<std::ptrdiff_t>(n));
    finish(acc, properties, result);
    return result;
  }

  // Gradient and virial of -nu^T A q: each pair once (larger index a), the
  // smaller index's share scattered into per-thread buffers.
  void eeq_reverse(const double* xe, const std::vector<double>& q, const std::vector<double>& nu, bool periodic) {
    const std::size_t n = numbers.size();
    const int threads = n_threads();
    std::vector<std::vector<double>> t_grad(static_cast<std::size_t>(threads));
    std::vector<std::array<double, 6>> t_vir(static_cast<std::size_t>(threads));
#pragma omp parallel
    {
      const int tid = thread_id();
      std::vector<double>& sgrad = t_grad[static_cast<std::size_t>(tid)];
      sgrad.assign(3 * n, 0.0);
      double vir[6] = {0, 0, 0, 0, 0, 0};
#pragma omp for schedule(static, 1)  // deterministic thread-ordered reduction (see atm_term)
      for (std::int64_t aa = 0; aa < static_cast<std::int64_t>(n); ++aa) {
        const std::size_t a = static_cast<std::size_t>(aa);
        const std::size_t sa = static_cast<std::size_t>(species[a]);
        const double* xa = xe + 3 * a;
        for (std::size_t b = 0; b < a; ++b) {
          const std::size_t sb = static_cast<std::size_t>(species[b]);
          const double* xb = xe + 3 * b;
          const double gam = 1.0 / std::sqrt(t.rad[sa] * t.rad[sa] + t.rad[sb] * t.rad[sb]);
          double dg[3], ds[6];
          if (!periodic) {
            const double v[3] = {xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]};
            const double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            const double arg = gam * gam * r2;
            const double dtmp =
                2.0 * gam * std::exp(-arg) / (kSqrtPi * r2) - std::erf(std::sqrt(arg)) / (r2 * std::sqrt(r2));
            for (int c = 0; c < 3; ++c) dg[c] = dtmp * v[c];
            ds[0] = dtmp * v[0] * v[0];
            ds[1] = dtmp * v[1] * v[1];
            ds[2] = dtmp * v[2] * v[2];
            ds[3] = dtmp * v[1] * v[2];
            ds[4] = dtmp * v[0] * v[2];
            ds[5] = dtmp * v[0] * v[1];
          } else {
            fast.derivative(a, b, xa, xb, gam, dg, ds);
          }
          const double wgt = nu[a] * q[b] + nu[b] * q[a];
          for (int c = 0; c < 3; ++c) {
            sgrad[3 * a + static_cast<std::size_t>(c)] += wgt * dg[c];
            sgrad[3 * b + static_cast<std::size_t>(c)] -= wgt * dg[c];
          }
          for (int c = 0; c < 6; ++c) vir[c] -= wgt * ds[c];
        }
        if (periodic) {
          const double scale = nu[a] * q[a];
          for (int c = 0; c < 6; ++c) vir[c] -= scale * self_vir[6 * sa + static_cast<std::size_t>(c)];
        }
      }
      for (int c = 0; c < 6; ++c) t_vir[static_cast<std::size_t>(tid)][static_cast<std::size_t>(c)] = vir[c];
    }
#pragma omp parallel for schedule(static)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(3 * n); ++ii) {
      for (int th = 0; th < threads; ++th) {
        // A team smaller than omp_get_max_threads() (OMP_THREAD_LIMIT, OMP_DYNAMIC, nested
        // regions) leaves the buffers of the absent threads empty.
        const std::vector<double>& sgrad = t_grad[static_cast<std::size_t>(th)];
        if (sgrad.empty()) continue;
        acc.grad[static_cast<std::size_t>(ii)] += sgrad[static_cast<std::size_t>(ii)];
      }
    }
    for (int th = 0; th < threads; ++th) {
      for (int c = 0; c < 6; ++c) acc.vir[static_cast<std::size_t>(c) * n] += t_vir[static_cast<std::size_t>(th)][static_cast<std::size_t>(c)];
    }
  }

  D4Parameters parameters;
  double skin;
  double charge;
  EeqOptions eeq;
  std::shared_ptr<const D4ReferenceData> reference;
  std::vector<std::int32_t> numbers;
  std::vector<int> unique, species;
  D4SpeciesTables t;
  Model m;
  NeighborCache neighbors;
  Accum acc;
  EwaldSetup setup;
  std::vector<double> self_diag, self_vir;
  FastEwald fast;
  bool ewald_valid = false;
  std::array<double, 9> ewald_cell{};
  EwaldMode ewald_mode = EwaldMode::Upstream;
  std::vector<double> kmat;
  std::vector<std::int64_t> pivots;
  std::vector<double> w, dw, dwq, w0, dw0, u, du, duq, u0, du0;
  ContextStats stats;
  std::mutex mutex;
};

D4HostContext::D4HostContext(const std::int32_t* numbers, std::size_t n_atoms, const D4Parameters& parameters,
                             double skin, double total_charge, const EeqOptions& eeq,
                             std::shared_ptr<const D4ReferenceData> reference)
    : impl_(std::make_unique<Impl>(numbers, n_atoms, parameters, skin, total_charge, eeq, std::move(reference))) {}

D4HostContext::~D4HostContext() = default;

D4Result D4HostContext::evaluate(const Geometry& geometry, unsigned properties) {
  return evaluate_host_context(*impl_, geometry, properties);
}

void D4HostContext::set_charge(double total_charge) {
  std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) fail(ErrorCode::ContextBusy, "this context is busy");
  if (!std::isfinite(total_charge)) fail(ErrorCode::InvalidArgument, "the total charge must be finite");
  impl_->charge = total_charge;
}

void D4HostContext::invalidate_neighbors() noexcept { impl_->neighbors.invalidate(); }
std::size_t D4HostContext::n_atoms() const noexcept { return impl_->numbers.size(); }

ContextStats D4HostContext::stats() const {
  ContextStats stats = impl_->stats;
  stats.capacity_edges = static_cast<std::int64_t>(impl_->neighbors.capacity());
  return stats;
}

}  // namespace vanderfast
