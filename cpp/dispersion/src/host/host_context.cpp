// Host (CPU) D3(BJ), D4/EEQ and ATM: float64, OpenMP over centres.
//
// The terms follow the CUDA pipeline (src/cuda) stage by stage. The setup
// (reference data, species tables, pair constants, lattice and Ewald setup,
// neighbour-reuse rule and radius bands) comes from src/core; the neighbour
// builders, the term loops and the charge solvers are separate host code, so
// the host-vs-CUDA parity tests compare independent implementations of those
// (for partial PBC, that parity is the only cross-check). Rows of the
// directed neighbour graph are owned by
// their centre: the pair term, coordination numbers and their reverse passes
// give the centre the full-weight partials and rely on the exact reverse edge
// for the other endpoint, so these loops need no scatter. ATM visits every
// triangle once at its canonical anchor and scatters the other two vertices
// into per-thread buffers that are reduced in thread order. EEQ assembles the
// lower triangle of the matrix and solves the equations with a Cholesky factorisation
// (PackedCholesky), or with a blocked LU of the dense bordered matrix with partial
// pivoting where that one fails.
//
// Host-only paths (HostOptions): the ATM triangles of one (anchor, site)
// pair are evaluated four at a time on the CPU engine's vectors (atm_term_simd),
// that kernel reads each pair's C6 from a per-atom-pair table when it is small
// enough (C6Table), and large D4 systems solve the charge equations by
// preconditioned MINRES on a packed symmetric matrix (PackedEeq, minres_solve), smaller ones by a Cholesky
// factorisation (host_cholesky.hpp).
// The scalar triangle loop and the dense LU are unchanged and remain selectable.
// The default vector ATM kernel is rescheduled (shorter dependency chains, record scatter, C6-table prefetch,
// anchors by cost; see atm_term_simd); HostOptions::atm_kernel = 1 runs the plain vector kernel.
#include "vanderfast/host_context.hpp"
#include "../core/d2_data.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../common/checked_math.hpp"
#include "../common/d3_math.hpp"
#include "../common/env.hpp"
#include "../core/d4_model.hpp"
#include "../core/ewald.hpp"
#include "../core/lattice.hpp"
#include "../core/neighbor_reuse.hpp"
#include "../core/pair_constants.hpp"
#include "host_charge_sums.hpp"
#include "host_cholesky.hpp"
#include "host_columns.hpp"
#include "host_image_sums.hpp"
#include "host_simd.hpp"
#include "host_triangles.hpp"
#include "vanderfast/error.hpp"

namespace vanderfast {

namespace {

constexpr int kPad = 8;
constexpr int kBlock = kPad * kPad;
static_assert(D3SpeciesTables::kPad == kPad && D4SpeciesTables::kPad == kPad, "species tables share the padding");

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

inline int team_size() {
#ifdef _OPENMP
  return omp_get_num_threads();
#else
  return 1;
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
  static const bool on = env::flag("TM_PROFILE");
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
  // A line printed after the stage times (a stage's own breakdown).
  void note(std::string line) { note_ = std::move(line); }
  bool on() const { return on_; }
  ~StageTimer() {
    if (on_ && !first_) std::fprintf(stderr, "  [host %s, %zu atoms, ms]\n", name_, n_);
    if (on_ && !note_.empty()) std::fprintf(stderr, "%s\n", note_.c_str());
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
  std::string note_;
};

using PairConst = PairConstants;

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
  // pair damping: 0 rational (BJ), 1 zero, 2 DFT-D2; zero damping exponents and the D2 steepness
  int damping = 0;
  double alpha6 = 0, alpha8 = 0, steep = 0;
};

// ------------------------------------------------------------------ neighbours

struct Edge {
  std::int32_t j;
  std::int16_t a, b, c, pad;
};

constexpr int kViews = kNeighborViews;  // CN, pair, ATM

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

using Bands = RadiusBands;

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

// The image-site admission limit, the rule of the neighbour search's (turbomace::nl_point_limit): 2^31 - 1,
// or 2^28 when the cell is thin for the cutoff (a direction needs more than one image on each side), or
// TM_NL_MAX_POINTS when that is a larger whole number (smaller or malformed values are ignored).
long long image_site_limit(bool thin) {
  const long long base = thin ? (1LL << 28) : (1LL << 31) - 1;
  const char* v = std::getenv("TM_NL_MAX_POINTS");
  if (v != nullptr && v[0] != '\0') {
    char* end = nullptr;
    const long long x = std::strtoll(v, &end, 10);
    if (end != v && *end == '\0' && x > base) return x;
  }
  return base;
}

// Build the band-ordered graph. Returns the smallest r^2 among the edges.
double build_graph(const Lattice& lattice, const double* x, std::size_t n,
                   const std::array<double, kViews>& radius, Graph& graph, const char** builder) {
  const Bands bands = make_radius_bands(radius);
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
  long long images = 1;  // at most 64001^3 after the check above: no overflow
  for (int k = 0; k < 3; ++k) images *= 2LL * range[static_cast<std::size_t>(k)] + 1;
  // the image sites (images x atoms) the builders visit are admitted before anything is allocated, with the
  // neighbour search's limit; the brute-force candidate count (sites x atoms) saturates instead of overflowing.
  long long sites = 0;
  const long long sites_limit = image_site_limit(range[0] > 1 || range[1] > 1 || range[2] > 1);
  if (__builtin_mul_overflow(images, static_cast<long long>(n), &sites) || sites > sites_limit) {
    char text[384];
    std::snprintf(text, sizeof text,
                  "the cell is too thin for the dispersion cutoff: %lld periodic images (%d x %d x %d) of %zu atoms "
                  "make %.3g image sites, more than %lld (TM_NL_MAX_POINTS raises the limit)",
                  images, 2 * range[0] + 1, 2 * range[1] + 1, 2 * range[2] + 1, n,
                  static_cast<double>(images) * static_cast<double>(n), sites_limit);
    fail(ErrorCode::InvalidGeometry, text);
  }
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
  long long candidates = 0;
  if (__builtin_mul_overflow(sites, static_cast<long long>(n), &candidates)) candidates = std::numeric_limits<long long>::max();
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

[[noreturn]] void reject_coincident() {
  fail(ErrorCode::CoincidentSites,
       "two distinct lattice sites are closer than 1e-6 bohr; the input geometry is unphysical");
}

// The CUDA NeighborCache reuse rule (core/neighbor_reuse.hpp): rebuild unless 2u + eps R < skin, with u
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
    if (min_r2 < math::kCnExclusionR2) reject_coincident();
    positions_.assign(geometry.positions, geometry.positions + 3 * geometry.n_atoms);
    pbc_ = geometry.pbc;
    radius_ = radius;
    inverse_ = lattice.inverse;
    valid = true;
    info.rebuilt = true;
    info.builder = builder_;
  }
  void invalidate() noexcept { valid = false; }
  void release() {  // an evaluation without lists
    if (graph.edges.capacity() == 0) return;
    graph = {};
    valid = false;
  }
  std::size_t capacity() const noexcept { return graph.edges.capacity(); }

  Graph graph;
  bool valid = false;

 private:
  bool needs_rebuild(const Geometry& geometry, const Lattice& lattice, const std::array<double, kViews>& radius,
                     double skin) const {
    return neighbor_rebuild_needed(valid, positions_, pbc_, radius_, inverse_, geometry, lattice, radius, skin);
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

// The pair dispersion factor of the zero and D2 dampings: the sum over the damped terms in place of
// s6 / (r^6 + r0^6) + s8 kappa / (r^8 + r0^8), with ``g`` = (1 / r) d(edisp)/dr.
inline double damped_pair(const Model& m, const PairConst& pc, double r2, double& g) {
  const double r = std::sqrt(r2);
  double t6, g6, t8 = 0.0, g8 = 0.0;
  if (m.damping == 1) {
    math::zero_damped_term(r, r2, pc.r0_6, m.alpha6, false, t6, g6);
    if (m.s8 != 0.0) math::zero_damped_term(r, r2, pc.r0_8, m.alpha8, true, t8, g8);
    g = m.s6 * g6 + m.s8 * pc.kappa * g8;
    return m.s6 * t6 + m.s8 * pc.kappa * t8;
  }
  if (m.damping == 3) {  // D3M(0): the shift beta R0_ab is ``pc.aux``
    math::zero_modified_damped_term(r, r2, pc.r0_6, pc.aux, m.alpha6, false, t6, g6);
    if (m.s8 != 0.0) math::zero_modified_damped_term(r, r2, pc.r0_8, pc.aux, m.alpha8, true, t8, g8);
    g = m.s6 * g6 + m.s8 * pc.kappa * g8;
    return m.s6 * t6 + m.s8 * pc.kappa * t8;
  }
  math::d2_damped_term(r, r2, pc.r0_6, m.steep, t6, g6);
  g = m.s6 * g6;
  return m.s6 * t6;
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
      double edisp, galt = 0.0;
      if (m.damping == 0) {
        const double r4 = r2 * r2;
        const double t6 = 1.0 / (r4 * r2 + pc.r0_6);
        const double t8 = 1.0 / (r4 * r4 + pc.r0_8);
        edisp = m.s6 * t6 + m.s8 * pc.kappa * t8;
      } else {
        edisp = damped_pair(m, pc, r2, galt);
      }
      energy += -0.5 * c6 * edisp;
      if (derivatives) {
        double gdisp = galt;
        if (m.damping == 0) {
          const double r4 = r2 * r2;
          const double t6 = 1.0 / (r4 * r2 + pc.r0_6);
          const double t8 = 1.0 / (r4 * r4 + pc.r0_8);
          const double d6 = -6.0 * r4 * t6 * t6;
          const double d8 = -8.0 * r4 * r2 * t8 * t8;
          gdisp = m.s6 * d6 + m.s8 * pc.kappa * d8;
        }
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

// The C6 products of one ordered atom pair (a, b) for the ATM term: out[0] = U_a^(s_b) . w_b and, with
// derivatives, out[1] = dU_a^(s_b) . w_b and out[2] = U_a^(s_b) . dw_b (``u``/``du``: the rows of a for the
// species of b). Out of line on purpose: the table below and the vector kernel without a table call this one
// compiled copy, so they hold the same bits whatever the compiler does with the sums elsewhere (two inlined
// copies of one expression need not be contracted to the same fused multiply-adds).
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void c6_products(const double* u, const double* du, const double* w, const double* dw, int nref, bool derivatives,
                 double* out) {
  out[0] = dot(u, w, nref);
  if (derivatives) {
    out[1] = dot(du, w, nref);
    out[2] = dot(u, dw, nref);
  }
}

// The C6 products of every ordered atom pair, [n][n][stride] with stride 1 (energies) or 3
// (derivatives). A triangle (i; u, v) needs them for the pairs (i, u), (i, v) and (u, v); the pair (u, v)
// is the same for every anchor and periodic image, so one table per evaluation replaces three dot products
// per triangle of the vector kernel. The entries are those of c6_products, so reading them changes no
// result (tests/dispersion/test_dispersion_cpu_paths.py checks the bits). The table is used while it fits
// HostOptions::c6_cache_bytes: a triangle's entry is a random read in the row of u, which is only cheaper
// than the three products while the table stays in the caches.
struct C6Table {
  std::unique_ptr<double[]> data;
  std::size_t capacity = 0, n = 0, stride = 0;
  bool active = false;
  const double* row(std::size_t i) const { return data.get() + i * n * stride; }
  std::size_t bytes() const { return active ? n * n * stride * sizeof(double) : 0; }
};

void build_c6_table(const Model& m, const std::vector<int>& species, const std::vector<double>& w,
                    const std::vector<double>& dw, const std::vector<double>& u, const std::vector<double>& du,
                    bool derivatives, std::size_t max_bytes, C6Table& table) {
  const std::size_t n = species.size();
  const std::size_t stride = derivatives ? 3 : 1;
  table.active = false;
  if (n == 0 || max_bytes / n / n < stride * sizeof(double)) return;
  const std::size_t size = n * n * stride;
  if (table.capacity < size) {
    table.data.reset();
    // Not zero-filled: every entry is written below. The kernel reads whole vectors at an entry, so the
    // last entry is followed by a vector of padding.
    table.data.reset(new double[size + hsimd::W]);
    std::fill_n(table.data.get() + size, hsimd::W, 0.0);
    table.capacity = size;
  }
  table.n = n;
  table.stride = stride;
  const int S = m.S;
  double* out = table.data.get();
#pragma omp parallel for schedule(static)
  for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
    const std::size_t i = static_cast<std::size_t>(ii);
    const double* ui = u.data() + i * static_cast<std::size_t>(S) * kPad;
    const double* dui = derivatives ? du.data() + i * static_cast<std::size_t>(S) * kPad : nullptr;
    double* row = out + i * n * stride;
    for (std::size_t j = 0; j < n; ++j) {
      const int sj = species[j];
      c6_products(ui + sj * kPad, derivatives ? dui + sj * kPad : nullptr, w.data() + j * kPad,
                  derivatives ? dw.data() + j * kPad : nullptr, m.nref[static_cast<std::size_t>(sj)], derivatives,
                  row + stride * j);
    }
  }
  table.active = true;
}

// The anchors of each thread for the vector ATM kernel's cost-ordered schedule (kAtmBalance), kept by
// the context. The kernel writes this call's costs to ``next``; build() assigns the anchors from them (and
// keeps them in ``cost``) when they or the thread count changed. Every buffer only grows: after the first
// calls no evaluation allocates for the plan.
struct AtmPlan {
  int team = 0;                        // the thread count the plan was built for (0: none yet)
  std::vector<double> cost, next;      // the anchors' costs the plan was built from; those of this call
  std::vector<std::int32_t> order;     // anchors by decreasing cost (lowest number first on ties)
  std::vector<std::int32_t> owner;     // the thread of each anchor
  std::vector<std::int32_t> anchors;   // the anchors of thread 0, then of thread 1, ..., each increasing
  std::vector<std::size_t> start;      // [team + 1] offsets of the threads' anchors
  std::vector<std::size_t> cursor;
  std::vector<double> busy;

  // Longest first to the least loaded thread (lowest number on ties), then each thread's anchors in
  // increasing order: the assignment of a stable sort by decreasing cost, without its temporary buffer.
  void build(int threads) {
    cost.swap(next);
    team = threads;
    const std::size_t n = cost.size(), T = static_cast<std::size_t>(threads);
    order.resize(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = static_cast<std::int32_t>(i);
    std::sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
      const double ca = cost[static_cast<std::size_t>(a)], cb = cost[static_cast<std::size_t>(b)];
      return ca > cb || (ca == cb && a < b);
    });
    busy.assign(T, 0.0);
    owner.resize(n);
    for (std::int32_t a : order) {
      const std::size_t t = static_cast<std::size_t>(std::min_element(busy.begin(), busy.end()) - busy.begin());
      owner[static_cast<std::size_t>(a)] = static_cast<std::int32_t>(t);
      busy[t] += cost[static_cast<std::size_t>(a)];
    }
    start.assign(T + 1, 0);
    for (std::size_t i = 0; i < n; ++i) start[static_cast<std::size_t>(owner[i]) + 1] += 1;
    for (std::size_t t = 0; t < T; ++t) start[t + 1] += start[t];
    cursor.assign(start.begin(), start.end() - 1);
    anchors.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      anchors[cursor[static_cast<std::size_t>(owner[i])]++] = static_cast<std::int32_t>(i);
    }
  }
};

// Per-thread scatter targets of the ATM loops for the two non-anchor vertices, and their reduction.
// ``records`` (the vector kernel): one record of four doubles per atom, the gradient and dE/dCN
// together (t_grad holds 4 n + 4 doubles and t_records points at its first 32-byte boundary), so that the
// kernel updates an atom with one vector; otherwise t_grad holds 3 n and t_g n doubles. Either layout
// receives the same additions in the same order and reduces to the same bits.
// The context keeps one (like AtmPlan) and calls begin() on every evaluation: the per-thread buffers only
// grow, so after the first calls an evaluation allocates nothing for them. begin() empties them (the capacity
// stays) and zeroes the virials and counts, so that a thread that takes no part in a call (more threads than
// anchors, a call without gradients or atomic energies) contributes nothing, as with a fresh object.
struct AtmScatter {
  void begin(int threads, bool records_in = false) {
    const std::size_t T = static_cast<std::size_t>(threads);
    t_grad.resize(T);
    t_g.resize(T);
    t_e.resize(T);
    for (std::size_t t = 0; t < T; ++t) {
      t_grad[t].clear();
      t_g[t].clear();
      t_e[t].clear();
    }
    t_vir.assign(T, std::array<double, 6>{});
    t_counts.assign(T, AtmCounts{});
    t_records.assign(T, nullptr);
    records = records_in;
  }

  // The zeroed records of thread ``tid``.
  double* thread_records(int tid, std::size_t n) {
    std::vector<double>& buffer = t_grad[static_cast<std::size_t>(tid)];
    buffer.assign(4 * n + 4, 0.0);
    const std::size_t misalign = reinterpret_cast<std::uintptr_t>(buffer.data()) % 32;
    double* p = buffer.data() + (misalign == 0 ? 0 : (32 - misalign) / sizeof(double));
    t_records[static_cast<std::size_t>(tid)] = p;
    return p;
  }

  // Reduce the per-thread buffers in thread order (deterministic for a fixed thread count).
  AtmCounts reduce(std::size_t n, bool derivatives, bool split, Accum& acc) const {
    const int threads = static_cast<int>(t_grad.size());
#pragma omp parallel for schedule(static)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
      const std::size_t i = static_cast<std::size_t>(ii);
      for (int t = 0; t < threads; ++t) {
        if (derivatives && records) {
          const double* r = t_records[static_cast<std::size_t>(t)];
          if (r == nullptr) continue;
          acc.grad[3 * i] += r[4 * i];
          acc.grad[3 * i + 1] += r[4 * i + 1];
          acc.grad[3 * i + 2] += r[4 * i + 2];
          acc.g[i] += r[4 * i + 3];
        } else if (derivatives) {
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

  std::vector<std::vector<double>> t_grad, t_g, t_e;
  std::vector<std::array<double, 6>> t_vir;
  std::vector<AtmCounts> t_counts;
  std::vector<double*> t_records;
  bool records = false;
};

// TM_PROFILE=1: where the vector ATM kernel spends its time, summed over the threads (clock reads per
// (anchor, u) pair and per block; not taken otherwise).
struct AtmPassTimes {
  enum Pass { kSites, kScreen, kGather, kRoot, kDamping, kPrefactor, kMain, kSums, kCount };
  double seconds[kCount] = {0, 0, 0, 0, 0, 0, 0, 0};
  double last = 0.0;
  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void start() { last = now(); }
  void add(Pass pass) {
    const double t = now();
    seconds[pass] += t - last;
    last = t;
  }
};

// ATM triangles, each once at its canonical anchor (cuda atm_canonical_kernel).
// ``w``/``dw`` are the weights of its C6 and ``u``/``du`` their contractions.
// The scalar triangle loop, kept unchanged for A/B (HostOptions::atm_simd = false).
AtmCounts atm_term(const Model& m, const Graph& graph, const double* x, const double* cell,
                   const std::vector<int>& species, const std::vector<double>& w, const std::vector<double>& dw,
                   const std::vector<double>& u, const std::vector<double>& du, AtmScatter& scatter,
                   bool derivatives, bool split, Accum& acc) {
  const std::size_t n = species.size();
  const int S = m.S;
  const int threads = n_threads();
  scatter.begin(threads);
  std::vector<std::vector<double>>& t_grad = scatter.t_grad;
  std::vector<std::vector<double>>& t_g = scatter.t_g;
  std::vector<std::vector<double>>& t_e = scatter.t_e;
  std::vector<std::array<double, 6>>& t_vir = scatter.t_vir;
  std::vector<AtmCounts>& t_counts = scatter.t_counts;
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
  return scatter.reduce(n, derivatives, split, acc);
}

// Work arrays of the vector ATM kernel for one block of triangles of a pair (anchor, u): small enough to
// stay in the first-level cache while the kernel's passes go over them.
constexpr std::size_t kAtmBlock = 128;  // a multiple of the lane count
struct AtmWork {
  alignas(64) double x[kAtmBlock], y[kAtmBlock], z[kAtmBlock], r2v[kAtmBlock], c6v[kAtmBlock], r0v[kAtmBlock];
  alignas(64) double rp[kAtmBlock], cuv[kAtmBlock], cuu[kAtmBlock], cvv[kAtmBlock], dci[kAtmBlock], dcu[kAtmBlock];
  alignas(64) double ir1[kAtmBlock], qd[kAtmBlock], fd[kAtmBlock], pre[kAtmBlock], ip[kAtmBlock];
  alignas(64) double cz[kAtmBlock], cy[kAtmBlock], cs[kAtmBlock];  // the cube root between its two passes
  std::int32_t j[kAtmBlock];
  std::uint8_t special[kAtmBlock];  // per vector: a lane the two cube-root passes do not take
};

// The ATM term with a vector inner loop (HostOptions::atm_simd): the sums of atm_term, four
// triangles at a time on the CPU engine's 32-byte vectors.
//
// For an anchor i with its sites 0..k-1 (built exactly as in atm_term) and a site p (vertex u):
//   1. Screening: |r_uv|^2 of every candidate q > p (vertex v) from structure-of-arrays copies of the site
//      displacements, with the fused norm of math::norm2, so the cutoff decisions are those of the scalar
//      loop and of the CUDA kernel bit for bit. The accepted q are kept in order (branch-free compaction);
//      about half of the candidates are accepted.
//   2. Triangles: the accepted q in blocks of kAtmBlock. The block's site data and C6 products (from the
//      C6 table when there is one, else c6_products) are copied into one array per quantity, and the scalar
//      loop's formulas run over those arrays in four short vector passes: 1 / r and (r0 / r)^4; the damping
//      with hsimd::vcbrt for (r0 / r)^(16/3) (std::pow per lane for any other exponent); the C9 prefactor;
//      then energies, gradients and the scatter. The passes are separate because one loop body with all of
//      it is slower: a triangle's chain square root -> division -> cube root -> division is long and the
//      single body holds more instructions than the processor's reorder window, so consecutive vectors
//      cannot overlap and the chain's latency sets the pace. Lanes beyond the end of the list repeat its last
//      triangle and are masked, as are triangles below the C6 floor.
//   3. Sums over q stay in vector accumulators and are added to the anchor and to u once per p; the
//      gradient of g_iu is formed from the sum of its scalar factors (r_iu is common to the group). The
//      scatter to v runs lane by lane in q order into the same per-thread buffers as atm_term.
// Results agree with atm_term to rounding: the terms are the same, the order of the sums over q differs
// (lane sums instead of one running sum) and the cube root can differ from the C library's in the last
// bit. The schedule, the per-thread buffers and their reduction are those of atm_term, so a fixed thread
// count gives the same bits on every run.
//
// The rescheduled kernel (atm_term_simd<kAtm512>, the default; HostOptions::atm_kernel = 1 runs
// atm_term_simd<0>, the plain vector kernel) keeps the triangles, their formulas and the order of every sum over
// triangles, and changes the schedule around them. The plain kernel is bound by the latency of long chains of
// dependent operations more than by arithmetic:
//   - kAtmSplitRoot: pass B as two passes, the two stages of the cube root (hsimd::vcbrt_start: exponent,
//     seed and Newton steps; hsimd::vcbrt_finish: the correction from exact products), with pass C in the
//     second. Shorter chains per pass let more vectors overlap; the same operations, so the same bits.
//   - kAtmSplitMain: with derivatives, pass D as two passes: D1 the energy and the three gradient factors
//     s_iu, s_iv, s_uv of each triangle, D2 the gradients, the virial and the scatter. What crosses from D1
//     to D2 are selections, not products, so no product is fused into an addition differently.
//     Both splits keep every bit.
//   - kAtmRecords: the per-thread scatter buffers as one record of four doubles per atom (gradient and
//     dE/dCN, AtmScatter::records); a vector's four lanes are transposed and each lane updates its atom with
//     one vector add, in lane order, so every entry receives the same additions in the same order.
//   - kAtmUnfused: the products in the force sums (g_iu with g_iv and g_uv, g_iv + g_uv per lane) are
//     added unfused (hsimd::opaque). Under -ffp-contract=fast the compiler fused one of them into a
//     fused multiply-add in the plain kernel and not in others, depending on the code around it; pinning
//     the sums makes the forces independent of that choice. Forces in builds with hardware FMA therefore
//     differ from the plain kernel's by up to about 2e-15 of the largest force (energies, virials and atomic
//     energies keep their bits; builds without FMA keep every bit).
//   - kAtmLaneBits: the C6-floor counts from the lanes' sign bits (one instruction instead of a loop).
//   - kAtmPrefetch: a C6 table of at least kAtmPrefetchBytes comes from memory: the gather prefetches the
//     entries of the triangles kAtmAhead ahead. A table in the caches is slower with it, so run_atm takes the
//     instance without it for those.
//   - kAtmBalance: anchors to threads by cost (longest first) instead of round-robin; a thread count still
//     gives the same bits on every run, and one thread takes every anchor in order. Several threads group the
//     scatter buffers differently from the plain kernel, so their results change at rounding level (energies
//     keep their bits: they are summed per anchor).
// The gather and passes A-C in one loop are slower (the latency of the long chains again).
enum AtmVariant : unsigned {
  kAtmSplitRoot = 1u,
  kAtmSplitMain = 2u,
  kAtmRecords = 4u,
  kAtmUnfused = 8u,
  kAtmLaneBits = 16u,
  kAtmPrefetch = 32u,
  kAtmBalance = 64u,
  kAtm512 = kAtmSplitRoot | kAtmSplitMain | kAtmRecords | kAtmUnfused | kAtmLaneBits | kAtmPrefetch | kAtmBalance,
};
constexpr std::size_t kAtmAhead = 16;                         // triangles
constexpr std::size_t kAtmPrefetchBytes = std::size_t{32} << 20;  // C6 tables of at least 32 MiB
#if defined(__GNUC__)
#define VF_ATM_INLINE __attribute__((always_inline))
#else
#define VF_ATM_INLINE
#endif
// One cache line per ATM site, as two records of four doubles that the gather turns into arrays. At namespace
// scope because Apple clang cannot outline the member functions of a class local to an OpenMP parallel region.
struct alignas(64) AtmSite {
  double geometry[4];  // r_i-site (x, y, z) and its square
  double pair[4];      // C6 with the anchor, its two derivatives, r0 of the pair (anchor, site)
  double dx() const { return geometry[0]; }
  double dy() const { return geometry[1]; }
  double dz() const { return geometry[2]; }
  double r2() const { return geometry[3]; }
  double c6() const { return pair[0]; }
  double dc6_i() const { return pair[1]; }
  double dc6_u() const { return pair[2]; }
  double r0() const { return pair[3]; }
};
template <unsigned F>
AtmCounts atm_term_simd(const Model& m, const Graph& graph, const double* x, const double* cell,
                        const std::vector<int>& species, const std::vector<double>& w,
                        const std::vector<double>& dw, const std::vector<double>& u,
                        const std::vector<double>& du, const C6Table* table, AtmPlan& plan, AtmScatter& scatter,
                        bool derivatives, bool split, Accum& acc, StageTimer& timer) {
  using hsimd::vd;
  constexpr int W = hsimd::W;
  constexpr bool split_root = (F & kAtmSplitRoot) != 0;
  constexpr bool split_main = (F & kAtmSplitMain) != 0;
  constexpr bool use_records = (F & kAtmRecords) != 0;
  constexpr bool unfused = (F & kAtmUnfused) != 0;
  constexpr bool lane_bits = (F & kAtmLaneBits) != 0;
  constexpr bool balance = (F & kAtmBalance) != 0;
  const std::size_t n = species.size();
  const int S = m.S;
  const int threads = n_threads();
  const std::size_t cstride = table != nullptr ? table->stride : 0;
  constexpr bool prefetch = (F & kAtmPrefetch) != 0;
  const bool cube = m.alp_eff == 16.0;
  const double half_alp3 = 0.5 * m.alp3;
  constexpr double kFar = 1.0e150;  // padding displacement: far outside any cutoff, its square is finite
  const bool profile = timer.on();
  AtmPassTimes total_times;
  scatter.begin(threads, use_records);
  bool plan_reused = false;
#pragma omp parallel
  {
    const int tid = thread_id();
    std::vector<double>& sgrad = scatter.t_grad[static_cast<std::size_t>(tid)];
    std::vector<double>& sg = scatter.t_g[static_cast<std::size_t>(tid)];
    std::vector<double>& se = scatter.t_e[static_cast<std::size_t>(tid)];
    double* records = nullptr;
    if (derivatives) {
      if (use_records) {
        records = scatter.thread_records(tid, n);
      } else {
        sgrad.assign(3 * n, 0.0);
        sg.assign(n, 0.0);
      }
    }
    if (split) se.assign(n, 0.0);
    Sym6 vir;
    AtmCounts counts;
    struct SiteIndex {
      std::int32_t j, s;  // atom and species
    };
    std::vector<AtmSite> sites;
    std::vector<SiteIndex> site_js;
    std::vector<double> sx, sy, sz;   // the displacements again, padded by W entries, for the screening
    AtmWork wk;
    AtmPassTimes times;
    if (profile) times.start();
    std::vector<std::int32_t> list;   // accepted q of one p
    std::vector<double> list_r2;      // and their |r_uv|^2
    const vd zero = hsimd::splat(0.0), one = hsimd::splat(1.0);
    const vd vcut = hsimd::splat(m.disp3_cutoff2), veps = hsimd::splat(DBL_EPSILON);
    const vd vfloor = hsimd::splat(m.c6_floor);
    double lane_index[W];
    for (int l = 0; l < W; ++l) lane_index[l] = static_cast<double>(l);
    const vd lanes_v = hsimd::load(lane_index);
    // The force sums: unfused with kAtmUnfused, else as written (the compiler may fuse a product into them).
    const auto force_sum = [](auto a, auto b) VF_ATM_INLINE {
      if constexpr (unfused) {
        return hsimd::opaque(a) + hsimd::opaque(b);
      } else {
        return a + b;
      }
    };
    const auto anchor = [&](std::int64_t ii) VF_ATM_INLINE {
      const std::size_t i = static_cast<std::size_t>(ii);
      const Vec3 xi = load(x, ii);
      const int si = species[i];
      const double* ui = u.data() + i * static_cast<std::size_t>(S) * kPad;
      const double* dui = derivatives ? du.data() + i * static_cast<std::size_t>(S) * kPad : nullptr;
      const double* ci = table != nullptr ? table->row(i) : nullptr;
      sites.clear();
      site_js.clear();
      sx.clear();
      sy.clear();
      sz.clear();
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
        double c6[3] = {0.0, 0.0, 0.0};
        if (ci != nullptr) {
          std::copy_n(ci + cstride * static_cast<std::size_t>(j), cstride, c6);
        } else {
          c6_products(ui + sj * kPad, derivatives ? dui + sj * kPad : nullptr,
                      w.data() + static_cast<std::size_t>(j) * kPad,
                      derivatives ? dw.data() + static_cast<std::size_t>(j) * kPad : nullptr, nref_j, derivatives, c6);
        }
        sites.push_back(AtmSite{{d.x, d.y, d.z, r2},
                             {c6[0], c6[1], c6[2], m.pair[static_cast<std::size_t>(si * S + sj)].r0_atm}});
        site_js.push_back(SiteIndex{j, sj});
        sx.push_back(d.x);
        sy.push_back(d.y);
        sz.push_back(d.z);
      }
      const std::size_t k = sites.size();
      sx.resize(k + W, kFar);
      sy.resize(k + W, kFar);
      sz.resize(k + W, kFar);
      if (list.size() < k + W) {
        list.resize(k + W);
        list_r2.resize(k + W);
      }
      double energy = 0.0, g_i = 0.0;
      Vec3 grad_i{0, 0, 0};
      if (profile) times.add(AtmPassTimes::kSites);
      for (std::size_t p = 0; p < k; ++p) {
        const AtmSite& su = sites[p];
        // 1. screening
        const vd ux = hsimd::splat(su.dx()), uy = hsimd::splat(su.dy()), uz = hsimd::splat(su.dz());
        std::size_t count = 0;
        for (std::size_t q = p + 1; q < k; q += W) {
          const vd ex = hsimd::load(sx.data() + q) - ux;
          const vd ey = hsimd::load(sy.data() + q) - uy;
          const vd ez = hsimd::load(sz.data() + q) - uz;
          const vd r2 = hsimd::vfma(ex, ex, hsimd::vfma(ey, ey, ez * ez));
          count = hsimd::append_selected((r2 <= vcut) & (r2 >= veps), static_cast<std::int32_t>(q), r2,
                                         list.data(), list_r2.data(), count);
        }
        counts.candidates += k - p - 1;
        if (profile) times.add(AtmPassTimes::kScreen);
        if (count == 0) continue;
        const double c6iu = su.c6();
        if (std::fabs(c6iu) < m.c6_floor) {
          counts.c6_skipped += count;
          continue;
        }
        // The lanes beyond the end of the list repeat its last triangle (masked below).
        for (int l = 0; l + 1 < W; ++l) {
          list[count + static_cast<std::size_t>(l)] = list[count - 1];
          list_r2[count + static_cast<std::size_t>(l)] = list_r2[count - 1];
        }
        // 2. triangles, a block at a time
        const int ju = site_js[p].j;
        const int su_s = site_js[p].s;
        const double inv_c6iu = 1.0 / c6iu;
        const double* uu = u.data() + static_cast<std::size_t>(ju) * S * kPad;
        const double* duu = derivatives ? du.data() + static_cast<std::size_t>(ju) * S * kPad : nullptr;
        const double* cu = table != nullptr ? table->row(static_cast<std::size_t>(ju)) : nullptr;
        const PairConst* pair_u = m.pair.data() + static_cast<std::size_t>(su_s * S);
        const vd r2iu = hsimd::splat(su.r2()), vc6iu = hsimd::splat(c6iu), r0u = hsimd::splat(su.r0());
        const vd gi_u = hsimd::splat(su.dc6_i() * inv_c6iu), gu_u = hsimd::splat(su.dc6_u() * inv_c6iu);
        vd a_e = zero, a_eu = zero, a_gi = zero, a_gu = zero, a_siu = zero;
        vd a_ivx = zero, a_ivy = zero, a_ivz = zero, a_uvx = zero, a_uvy = zero, a_uvz = zero;
        vd a_v0 = zero, a_v1 = zero, a_v2 = zero, a_v3 = zero, a_v4 = zero, a_v5 = zero;
        for (std::size_t t0 = 0; t0 < count; t0 += kAtmBlock) {
          const std::size_t nb = std::min(kAtmBlock, count - t0);  // triangles of this block
          const std::size_t nv = (nb + W - 1) / W * W;             // and whole vectors
          const double* ruv = list_r2.data() + t0;
          // Gather: the block's site data and C6 products, one array per quantity. W sites at a time: their
          // records (and their entries of the C6 table) are loaded as vectors and transposed, which takes a
          // third of the loads and stores of copying the fields one by one (5.3 -> 2.9 ns per triangle on Ice
          // Lake; builds without 256-bit registers copy the fields, see hsimd::fields_of_rows).
          const auto gather = [&](std::size_t b) VF_ATM_INLINE {
            const double* geometry[W];
            const double* pair[W];
            const double* products[W];
            if constexpr (prefetch) {
              if (cu != nullptr && t0 + b + kAtmAhead + W <= count) {
                for (int l = 0; l < W; ++l) {
                  const std::size_t q = static_cast<std::size_t>(list[t0 + b + kAtmAhead + static_cast<std::size_t>(l)]);
                  const double* entry = cu + cstride * static_cast<std::size_t>(site_js[q].j);
                  __builtin_prefetch(entry);
                  __builtin_prefetch(entry + 3);  // the vector read below ends here (another line for some entries)
                }
              }
            }
            for (int l = 0; l < W; ++l) {
              const std::size_t at = b + static_cast<std::size_t>(l);
              const std::size_t q = static_cast<std::size_t>(list[t0 + at]);
              const SiteIndex js = site_js[q];
              geometry[l] = sites[q].geometry;
              pair[l] = sites[q].pair;
              wk.j[at] = js.j;
              wk.rp[at] = pair_u[js.s].r0_atm;
              if (cu != nullptr) {
                products[l] = cu + cstride * static_cast<std::size_t>(js.j);
              } else {
                double c[3] = {0.0, 0.0, 0.0};
                c6_products(uu + js.s * kPad, derivatives ? duu + js.s * kPad : nullptr,
                            w.data() + static_cast<std::size_t>(js.j) * kPad,
                            derivatives ? dw.data() + static_cast<std::size_t>(js.j) * kPad : nullptr,
                            m.nref[static_cast<std::size_t>(js.s)], derivatives, c);
                wk.cuv[at] = c[0];
                wk.cuu[at] = c[1];
                wk.cvv[at] = c[2];
              }
            }
            hsimd::fields_of_rows(geometry, wk.x + b, wk.y + b, wk.z + b, wk.r2v + b);
            hsimd::fields_of_rows(pair, wk.c6v + b, wk.dci + b, wk.dcu + b, wk.r0v + b);
            // The table's entries are 1 or 3 doubles: the fourth lane read here belongs to the next entry (the
            // table is padded for its last one), and without derivatives so do the second and third.
            if (cu != nullptr) hsimd::fields_of_rows(products, wk.cuv + b, wk.cuu + b, wk.cvv + b, nullptr);
          };
          // Pass A: 1 / (r_iu r_iv r_uv) and (r0 / r)^4.
          const auto pass_a = [&](std::size_t b) VF_ATM_INLINE {
            const vd r0 = r0u * hsimd::load(wk.r0v + b) * hsimd::load(wk.rp + b);
            const vd r2 = r2iu * hsimd::load(wk.r2v + b) * hsimd::load(ruv + b);
            const vd ir1 = one / hsimd::vsqrt(r2);
            const vd y = r0 * r0 * (ir1 * ir1);
            hsimd::store(wk.ir1 + b, ir1);
            hsimd::store(wk.qd + b, cube ? y * y : y);
          };
          // Pass B: the damping, qd = 6 (r0 / r)^(alp / 3) and 1 / (1 + qd).
          const auto pass_b = [&](std::size_t b) VF_ATM_INLINE {
            const vd y = hsimd::load(wk.qd + b);
            vd power;
            if (cube) {
              power = y * hsimd::vcbrt(y);
            } else {
              for (int l = 0; l < W; ++l) power[l] = std::pow(y[l], half_alp3);
            }
            const vd qd = hsimd::splat(6.0) * power;
            hsimd::store(wk.qd + b, qd);
            hsimd::store(wk.fd + b, one / (one + qd));
          };
          // Pass C: the C9 prefactor and, for the C6 derivatives, 1 / (C6_iv C6_uv).
          const auto pass_c = [&](std::size_t b) VF_ATM_INLINE {
            const vd c6iv = hsimd::load(wk.c6v + b), c6uv = hsimd::load(wk.cuv + b);
            hsimd::store(wk.pre + b, hsimd::splat(m.s9) * hsimd::vsqrt(hsimd::vabs(vc6iu * c6iv * c6uv)));
            if (derivatives) hsimd::store(wk.ip + b, one / (c6iv * c6uv));
          };
          for (std::size_t b = 0; b < nv; b += W) gather(b);
          if (profile) times.add(AtmPassTimes::kGather);
          for (std::size_t b = 0; b < nv; b += W) pass_a(b);
          if (profile) times.add(AtmPassTimes::kRoot);
          if (split_root && cube) {
            // kAtmSplitRoot: pass B as two passes, the stages of hsimd::vcbrt (the same operations, so the
            // same bits as pass_b), and pass C in the second.
            for (std::size_t b = 0; b < nv; b += W) {
              const vd y = hsimd::load(wk.qd + b);
              if (hsimd::all_normal(y)) {
                vd z, r, s;
                hsimd::vcbrt_start(hsimd::vabs(y), z, r, s);
                hsimd::store(wk.cz + b, z);
                hsimd::store(wk.cy + b, r);
                hsimd::store(wk.cs + b, s);
                wk.special[b / W] = 0;
              } else {
                hsimd::store(wk.cz + b, y * hsimd::vcbrt(y));  // the power itself
                wk.special[b / W] = 1;
              }
            }
            for (std::size_t b = 0; b < nv; b += W) {
              const vd y = hsimd::load(wk.qd + b);
              vd power;
              if (wk.special[b / W] == 0) {
                const vd root =
                    hsimd::vcbrt_finish(hsimd::load(wk.cz + b), hsimd::load(wk.cy + b), hsimd::load(wk.cs + b));
                power = y * hsimd::with_sign_of(root, y);
              } else {
                power = hsimd::load(wk.cz + b);
              }
              const vd qd = hsimd::splat(6.0) * power;
              hsimd::store(wk.qd + b, qd);
              hsimd::store(wk.fd + b, one / (one + qd));
              pass_c(b);
            }
            if (profile) times.add(AtmPassTimes::kDamping);
          } else {
            for (std::size_t b = 0; b < nv; b += W) pass_b(b);
            if (profile) times.add(AtmPassTimes::kDamping);
            for (std::size_t b = 0; b < nv; b += W) pass_c(b);
          }
          if (profile) times.add(AtmPassTimes::kPrefactor);
          if (split_main && derivatives) {
            // kAtmSplitMain: pass D1, the energies and the gradient factors. e, s_iv, s_uv and the masked
            // 1 / (C6_iv C6_uv) go to D2 through ir1, qd, fd and ip (each read before it is written).
            for (std::size_t b = 0; b < nv; b += W) {
              const int lanes = static_cast<int>(std::min<std::size_t>(W, nb - b));
              const vd r2iv = hsimd::load(wk.r2v + b), r2uv = hsimd::load(ruv + b);
              const vd c6iv = hsimd::load(wk.c6v + b), c6uv = hsimd::load(wk.cuv + b);
              const vd ir1 = hsimd::load(wk.ir1 + b);
              const vd ir2 = ir1 * ir1;
              const vd ir3 = ir2 * ir1;
              const vd ir5 = ir3 * ir2;
              const vd qd = hsimd::load(wk.qd + b), fdmp = hsimd::load(wk.fd + b), pre = hsimd::load(wk.pre + b);
              const vd pa = r2iu + r2uv - r2iv;
              const vd pb = r2iu - r2uv + r2iv;
              const vd pc = -r2iu + r2uv + r2iv;
              const vd abc = pa * pb * pc;
              const vd ang = hsimd::splat(0.375) * abc * ir5 + ir3;
              // lanes that hold a triangle above the C6 floor
              const auto below = (hsimd::vabs(c6iv) < vfloor) | (hsimd::vabs(c6uv) < vfloor);
              const auto keep = (lanes_v < hsimd::splat(static_cast<double>(lanes))) & ~below;
              const std::uint64_t skipped = static_cast<std::uint64_t>(
                  __builtin_popcount(hsimd::lane_bits(below) & ((1u << static_cast<unsigned>(lanes)) - 1u)));
              counts.c6_skipped += skipped;
              counts.accepted += static_cast<std::uint64_t>(lanes) - skipped;
              const vd e = hsimd::select(keep, pre * ang * fdmp, zero);
              a_e += e;
              if (split) {
                const vd third = e / hsimd::splat(3.0);
                a_eu += third;
                double o_e[W];
                hsimd::store(o_e, third);
                for (int l = 0; l < lanes; ++l) se[static_cast<std::size_t>(wk.j[b + static_cast<std::size_t>(l)])] += o_e[l];
              }
              const vd dfac = fdmp * fdmp * hsimd::splat(half_alp3) * qd;
              const vd base_ang = hsimd::splat(0.375) * ir5;
              const vd tail = hsimd::splat(-2.5) * abc * base_ang - hsimd::splat(1.5) * ir3;
              const vd pre2 = hsimd::splat(2.0) * pre;
              const auto partial = [&](vd inv_x, vd dp) {
                return hsimd::select(keep, pre2 * ((base_ang * dp + tail * inv_x) * fdmp + ang * dfac * inv_x), zero);
              };
              const vd bc = pb * pc, ac = pa * pc, ab = pa * pb;
              a_siu += partial(r2iv * r2uv * ir2, bc + ac - ab);
              hsimd::store(wk.ir1 + b, e);
              hsimd::store(wk.qd + b, partial(r2iu * r2uv * ir2, -bc + ac + ab));  // s_iv
              hsimd::store(wk.fd + b, partial(r2iu * r2iv * ir2, bc - ac + ab));   // s_uv
              hsimd::store(wk.ip + b, hsimd::select(keep, hsimd::load(wk.ip + b), zero));
            }
            // Pass D2: gradients, virial and the scatter to v.
            for (std::size_t b = 0; b < nv; b += W) {
              const int lanes = static_cast<int>(std::min<std::size_t>(W, nb - b));
              const vd vx = hsimd::load(wk.x + b), vy = hsimd::load(wk.y + b), vz = hsimd::load(wk.z + b);
              const vd wx = vx - ux, wy = vy - uy, wz = vz - uz;  // r_uv
              const vd c6iv = hsimd::load(wk.c6v + b), c6uv = hsimd::load(wk.cuv + b);
              const vd e = hsimd::load(wk.ir1 + b), s_iv = hsimd::load(wk.qd + b), s_uv = hsimd::load(wk.fd + b);
              const vd gix = s_iv * vx, giy = s_iv * vy, giz = s_iv * vz;  // g_iv
              const vd gux = s_uv * wx, guy = s_uv * wy, guz = s_uv * wz;  // g_uv
              a_ivx += gix;
              a_ivy += giy;
              a_ivz += giz;
              a_uvx += gux;
              a_uvy += guy;
              a_uvz += guz;
              a_v0 += vx * gix + wx * gux;
              a_v1 += vy * giy + wy * guy;
              a_v2 += vz * giz + wz * guz;
              a_v3 += vy * giz + wy * guz;
              a_v4 += vx * giz + wx * guz;
              a_v5 += vx * giy + wx * guy;
              const vd inv_pair = hsimd::load(wk.ip + b);
              const vd half = hsimd::splat(0.5) * e;
              a_gi += half * (gi_u + hsimd::load(wk.dci + b) * c6uv * inv_pair);
              a_gu += half * (gu_u + hsimd::load(wk.cuu + b) * c6iv * inv_pair);
              const vd g_v = half * (hsimd::load(wk.dcu + b) * c6uv + hsimd::load(wk.cvv + b) * c6iv) * inv_pair;
              if constexpr (use_records) {
                hsimd::add_lanes_to_records(force_sum(gix, gux), force_sum(giy, guy), force_sum(giz, guz), g_v, wk.j + b,
                                            lanes, records);
              } else {
                double o_x[W], o_y[W], o_z[W], o_g[W];
                hsimd::store(o_x, gix + gux);
                hsimd::store(o_y, giy + guy);
                hsimd::store(o_z, giz + guz);
                hsimd::store(o_g, g_v);
                for (int l = 0; l < lanes; ++l) {
                  const std::size_t jv = static_cast<std::size_t>(wk.j[b + static_cast<std::size_t>(l)]);
                  double* gv = sgrad.data() + 3 * jv;
                  gv[0] += o_x[l];
                  gv[1] += o_y[l];
                  gv[2] += o_z[l];
                  sg[jv] += o_g[l];
                }
              }
            }
            if (profile) times.add(AtmPassTimes::kMain);
            continue;
          }
          // Pass D: energies, gradients and the scatter to v.
          for (std::size_t b = 0; b < nv; b += W) {
            const int lanes = static_cast<int>(std::min<std::size_t>(W, nb - b));
            const vd vx = hsimd::load(wk.x + b), vy = hsimd::load(wk.y + b), vz = hsimd::load(wk.z + b);
            const vd wx = vx - ux, wy = vy - uy, wz = vz - uz;  // r_uv
            const vd r2iv = hsimd::load(wk.r2v + b), r2uv = hsimd::load(ruv + b);
            const vd c6iv = hsimd::load(wk.c6v + b), c6uv = hsimd::load(wk.cuv + b);
            const vd ir1 = hsimd::load(wk.ir1 + b);
            const vd ir2 = ir1 * ir1;
            const vd ir3 = ir2 * ir1;
            const vd ir5 = ir3 * ir2;
            const vd qd = hsimd::load(wk.qd + b), fdmp = hsimd::load(wk.fd + b), pre = hsimd::load(wk.pre + b);
            const vd pa = r2iu + r2uv - r2iv;
            const vd pb = r2iu - r2uv + r2iv;
            const vd pc = -r2iu + r2uv + r2iv;
            const vd abc = pa * pb * pc;
            const vd ang = hsimd::splat(0.375) * abc * ir5 + ir3;
            // lanes that hold a triangle above the C6 floor
            const auto below = (hsimd::vabs(c6iv) < vfloor) | (hsimd::vabs(c6uv) < vfloor);
            const auto keep = (lanes_v < hsimd::splat(static_cast<double>(lanes))) & ~below;
            std::uint64_t skipped = 0;
            if constexpr (lane_bits) {
              skipped = static_cast<std::uint64_t>(
                  __builtin_popcount(hsimd::lane_bits(below) & ((1u << static_cast<unsigned>(lanes)) - 1u)));
            } else {
              for (int l = 0; l < lanes; ++l) skipped += static_cast<std::uint64_t>(below[l] & 1);
            }
            counts.c6_skipped += skipped;
            counts.accepted += static_cast<std::uint64_t>(lanes) - skipped;
            const vd e = hsimd::select(keep, pre * ang * fdmp, zero);
            a_e += e;
            if (split) {
              const vd third = e / hsimd::splat(3.0);
              a_eu += third;
              double o_e[W];
              hsimd::store(o_e, third);
              for (int l = 0; l < lanes; ++l) se[static_cast<std::size_t>(wk.j[b + static_cast<std::size_t>(l)])] += o_e[l];
            }
            if (derivatives) {
              const vd dfac = fdmp * fdmp * hsimd::splat(half_alp3) * qd;
              const vd base_ang = hsimd::splat(0.375) * ir5;
              const vd tail = hsimd::splat(-2.5) * abc * base_ang - hsimd::splat(1.5) * ir3;
              const vd pre2 = hsimd::splat(2.0) * pre;
              const auto partial = [&](vd inv_x, vd dp) {
                return hsimd::select(keep, pre2 * ((base_ang * dp + tail * inv_x) * fdmp + ang * dfac * inv_x), zero);
              };
              const vd bc = pb * pc, ac = pa * pc, ab = pa * pb;
              const vd s_iu = partial(r2iv * r2uv * ir2, bc + ac - ab);
              const vd s_iv = partial(r2iu * r2uv * ir2, -bc + ac + ab);
              const vd s_uv = partial(r2iu * r2iv * ir2, bc - ac + ab);
              const vd gix = s_iv * vx, giy = s_iv * vy, giz = s_iv * vz;  // g_iv
              const vd gux = s_uv * wx, guy = s_uv * wy, guz = s_uv * wz;  // g_uv
              a_siu += s_iu;
              a_ivx += gix;
              a_ivy += giy;
              a_ivz += giz;
              a_uvx += gux;
              a_uvy += guy;
              a_uvz += guz;
              a_v0 += vx * gix + wx * gux;
              a_v1 += vy * giy + wy * guy;
              a_v2 += vz * giz + wz * guz;
              a_v3 += vy * giz + wy * guz;
              a_v4 += vx * giz + wx * guz;
              a_v5 += vx * giy + wx * guy;
              const vd inv_pair = hsimd::select(keep, hsimd::load(wk.ip + b), zero);
              const vd half = hsimd::splat(0.5) * e;
              a_gi += half * (gi_u + hsimd::load(wk.dci + b) * c6uv * inv_pair);
              a_gu += half * (gu_u + hsimd::load(wk.cuu + b) * c6iv * inv_pair);
              const vd g_v = half * (hsimd::load(wk.dcu + b) * c6uv + hsimd::load(wk.cvv + b) * c6iv) * inv_pair;
              if constexpr (use_records) {
                hsimd::add_lanes_to_records(force_sum(gix, gux), force_sum(giy, guy), force_sum(giz, guz), g_v, wk.j + b,
                                            lanes, records);
              } else {
                double o_x[W], o_y[W], o_z[W], o_g[W];
                hsimd::store(o_x, gix + gux);
                hsimd::store(o_y, giy + guy);
                hsimd::store(o_z, giz + guz);
                hsimd::store(o_g, g_v);
                for (int l = 0; l < lanes; ++l) {
                  const std::size_t jv = static_cast<std::size_t>(wk.j[b + static_cast<std::size_t>(l)]);
                  double* gv = sgrad.data() + 3 * jv;
                  gv[0] += o_x[l];
                  gv[1] += o_y[l];
                  gv[2] += o_z[l];
                  sg[jv] += o_g[l];
                }
              }
            }
          }
          if (profile) times.add(AtmPassTimes::kMain);
        }
        // 3. the sums over q of this p
        energy += hsimd::hsum(a_e);
        if (split) se[static_cast<std::size_t>(ju)] += hsimd::hsum(a_eu);
        if (derivatives) {
          const double siu = hsimd::hsum(a_siu);
          const Vec3 diu{su.dx(), su.dy(), su.dz()};
          const Vec3 g_iu{siu * diu.x, siu * diu.y, siu * diu.z};
          const Vec3 g_iv{hsimd::hsum(a_ivx), hsimd::hsum(a_ivy), hsimd::hsum(a_ivz)};
          const Vec3 g_uv{hsimd::hsum(a_uvx), hsimd::hsum(a_uvy), hsimd::hsum(a_uvz)};
          if constexpr (unfused) {
            grad_i.x -= force_sum(g_iu.x, g_iv.x);
            grad_i.y -= force_sum(g_iu.y, g_iv.y);
            grad_i.z -= force_sum(g_iu.z, g_iv.z);
          } else {
            grad_i.x -= g_iu.x + g_iv.x;
            grad_i.y -= g_iu.y + g_iv.y;
            grad_i.z -= g_iu.z + g_iv.z;
          }
          vir.add_outer(diu, g_iu);
          vir.v[0] += hsimd::hsum(a_v0);
          vir.v[1] += hsimd::hsum(a_v1);
          vir.v[2] += hsimd::hsum(a_v2);
          vir.v[3] += hsimd::hsum(a_v3);
          vir.v[4] += hsimd::hsum(a_v4);
          vir.v[5] += hsimd::hsum(a_v5);
          g_i += hsimd::hsum(a_gi);
          double* gu = use_records ? records + 4 * static_cast<std::size_t>(ju)
                                   : sgrad.data() + 3 * static_cast<std::size_t>(ju);
          if constexpr (unfused) {
            gu[0] += hsimd::opaque(g_iu.x) - hsimd::opaque(g_uv.x);
            gu[1] += hsimd::opaque(g_iu.y) - hsimd::opaque(g_uv.y);
            gu[2] += hsimd::opaque(g_iu.z) - hsimd::opaque(g_uv.z);
          } else {
            gu[0] += g_iu.x - g_uv.x;
            gu[1] += g_iu.y - g_uv.y;
            gu[2] += g_iu.z - g_uv.z;
          }
          (use_records ? gu[3] : sg[static_cast<std::size_t>(ju)]) += hsimd::hsum(a_gu);
        }
        if (profile) times.add(AtmPassTimes::kSums);
      }
      acc.e_atm[i] += energy;
      if (split) se[i] += energy / 3.0;
      if (derivatives) {
        double* gi = use_records ? records + 4 * i : sgrad.data() + 3 * i;
        gi[0] += grad_i.x;
        gi[1] += grad_i.y;
        gi[2] += grad_i.z;
        (use_records ? gi[3] : sg[i]) += g_i;
      }
    };
    if constexpr (balance) {
      // kAtmBalance. The triangles of anchor i grow as k_i^2 with its k_i upper sites, and k_i falls from
      // about all sites at i = 0 to half of the images of i at i = n - 1, so round-robin leaves the threads
      // with the first anchors far behind on small cells. Longest first to the least loaded thread (lowest
      // number on ties); each thread then takes its anchors in increasing order. The plan depends on the
      // anchors' costs and the thread count only, and is kept in ``plan`` (AtmPlan) across calls: the costs
      // are counted on every call (one pass over the ATM edges, no allocation once the buffers have grown)
      // and the assignment is rebuilt only when they or the thread count differ from those it was built
      // from. One thread takes every anchor in order.
      const int team = team_size();
      if (team > 1) {
#pragma omp single
        plan.next.resize(n);
#pragma omp for schedule(static)
        for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
          const std::size_t i = static_cast<std::size_t>(ii);
          const Vec3 xi = load(x, ii);
          std::size_t k = 0;
          for (std::int64_t e = graph.row_ptr[i]; e < graph.row_ptr[i] + graph.len[2][i]; ++e) {
            const Edge& edge = graph.edges[static_cast<std::size_t>(e)];
            if (!upper_site(static_cast<int>(i), edge)) continue;
            k += screened(math::norm2(edge_displacement(x, xi, edge, cell)), m.disp3_cutoff2) ? 1 : 0;
          }
          plan.next[i] = static_cast<double>(k) * static_cast<double>(k) + 1.0;
        }
#pragma omp single
        {
          plan_reused = plan.team == team && plan.cost == plan.next;
          if (!plan_reused) plan.build(team);
        }
        const std::size_t t = static_cast<std::size_t>(tid);
        for (std::size_t a = plan.start[t]; a < plan.start[t + 1]; ++a) anchor(plan.anchors[a]);
      } else {
        for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) anchor(ii);
      }
    } else {
#pragma omp for schedule(static, 1) nowait  // as atm_term: a fixed set of anchors per thread
      for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) anchor(ii);
    }
    for (int c = 0; c < 6; ++c) scatter.t_vir[static_cast<std::size_t>(tid)][static_cast<std::size_t>(c)] = vir.v[c];
    scatter.t_counts[static_cast<std::size_t>(tid)] = counts;
    if (profile) {
      times.add(AtmPassTimes::kSums);
#pragma omp critical(vanderfast_atm_profile)
      for (int c = 0; c < AtmPassTimes::kCount; ++c) total_times.seconds[c] += times.seconds[c];
    }
  }
  const AtmCounts total = scatter.reduce(n, derivatives, split, acc);
  if (profile) {
    const double* s = total_times.seconds;
    char line[512];
    std::snprintf(line, sizeof line,
                  "  atm kernel: sites %.1f screen %.1f gather %.1f root %.1f damping%s %.1f prefactor %.1f main %.1f "
                  "sums %.1f  [ms summed over threads; %llu triangles of %llu candidates, C6 table %zu bytes%s]",
                  s[0] * 1e3, s[1] * 1e3, s[2] * 1e3, s[3] * 1e3, split_root ? "+prefactor" : "", s[4] * 1e3,
                  s[5] * 1e3, s[6] * 1e3, s[7] * 1e3,
                  static_cast<unsigned long long>(total.accepted), static_cast<unsigned long long>(total.candidates),
                  table != nullptr ? table->bytes() : std::size_t{0},
                  !balance || threads == 1 ? "" : plan_reused ? "; anchor plan reused" : "; anchor plan built");
    timer.note(line);
  }
  return total;
}
#undef VF_ATM_INLINE

// The ATM term on the configured path: the vector kernel (the rescheduled one, or the plain one with
// HostOptions::atm_kernel = 1), with the C6 table while it fits, or the scalar loop.
AtmCounts run_atm(const HostOptions& host, const Model& m, const Graph& graph, const double* x, const double* cell,
                  const std::vector<int>& species, const std::vector<double>& w, const std::vector<double>& dw,
                  const std::vector<double>& u, const std::vector<double>& du, C6Table& table, AtmPlan& plan,
                  AtmScatter& scatter, HostPathInfo& path, bool derivatives, bool split, Accum& acc,
                  StageTimer& timer) {
  path = {};
  if (!host.atm_simd) return atm_term(m, graph, x, cell, species, w, dw, u, du, scatter, derivatives, split, acc);
  build_c6_table(m, species, w, dw, u, du, derivatives, host.c6_cache_bytes, table);
  path.atm_simd = true;
  path.atm_kernel = host.atm_kernel == 1 ? 1 : 2;
  path.c6_cache_bytes = table.bytes();
  const C6Table* t = table.active ? &table : nullptr;
  if (host.atm_kernel == 1) {
    return atm_term_simd<0>(m, graph, x, cell, species, w, dw, u, du, t, plan, scatter, derivatives, split, acc,
                            timer);
  }
  // A C6 table of at least kAtmPrefetchBytes comes from memory: the kernel with the prefetch (a separate
  // instance, so that the others carry no test for it).
  if (t != nullptr && t->bytes() >= kAtmPrefetchBytes) {
    return atm_term_simd<kAtm512>(m, graph, x, cell, species, w, dw, u, du, t, plan, scatter, derivatives, split,
                                  acc, timer);
  }
  return atm_term_simd<kAtm512 & ~kAtmPrefetch>(m, graph, x, cell, species, w, dw, u, du, t, plan, scatter,
                                                derivatives, split, acc, timer);
}

// Whether the ATM term takes its triangles from sorted columns of atoms.
bool sorted_triangles(const HostOptions& host) { return host.atm_simd && host.atm_kernel == 3; }

// The ATM term on that path. False, with nothing added, if it cannot hold a result.
bool run_triangles(const AtomColumns& columns, const Model& m, const std::vector<double>& w,
                   const std::vector<double>& dw, const std::vector<double>& u, const std::vector<double>& du,
                   HostTriangles& triangles, HostPathInfo& path, bool derivatives, bool split, bool single,
                   Accum& acc, AtmCounts& counts) {
  TriangleCounts found;
  const TriangleParameters p{m.pair.data(), m.nref.data(), m.S, m.s9, m.alp_eff, m.disp3_cutoff2, m.c6_floor};
  const TriangleResults out{acc.e_atm.data(), split ? acc.atm_split.data() : nullptr, acc.g.data(), acc.grad.data(),
                            acc.vir.data()};
  if (!triangles.add(columns, p, {w.data(), dw.data(), u.data(), du.data(), kPad}, derivatives, single, out,
                     found)) {
    return false;
  }
  path = {};
  path.atm_simd = true;
  path.atm_kernel = 3;
  path.atm_single = single;
  counts.candidates = found.candidates;
  counts.accepted = found.accepted;
  counts.c6_skipped = found.c6_skipped;
  return true;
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

// ------------------------------------------------------------------ packed matrix and MINRES

// The symmetric EEQ matrix A (n x n) for the iterative solver: the lower triangle in row blocks of kB rows,
// each row stored from column 0 to the end of its diagonal block ("padded packed rows"; the entries right
// of the diagonal inside the diagonal block repeat their mirror images). 4 n^2 + 4 n kB bytes, half of the
// dense matrix of the LU. The border of K = [[A, 1], [1^T, 0]] is implicit.
//
// apply() forms y = K x reading every stored entry once: a row block I gives the rows' own sums
// sum_{j < L_I} A_ij x_j and, from the same pass over its rows, the column sums of its part left of the
// diagonal block, c_I[j] = sum_{i in I} A_ij x_i, into a buffer of its own; a second step adds the
// buffers to y_j in increasing I. Each row sum has a fixed order (two lane accumulators and a scalar tail)
// and each y_j receives its column parts in a fixed order, so the product does not depend on the number of
// threads or on the schedule.
struct PackedEeq {
  static constexpr std::size_t kB = 64;

  static std::size_t blocks(std::size_t n) { return (n + kB - 1) / kB; }
  static std::size_t row_len(std::size_t i, std::size_t n) { return std::min((i / kB + 1) * kB, n); }
  // Entries of the matrix and of the column-part buffers.
  static bool sizes(std::size_t n, std::size_t& entries, std::size_t& parts) {
    entries = 0;
    parts = 0;
    for (std::size_t b = 0; b < blocks(n); ++b) {
      const std::size_t rows = std::min(kB, n - b * kB);
      const std::size_t len = std::min((b + 1) * kB, n);
      if (len != 0 && rows > (SIZE_MAX / sizeof(double) - entries) / len) return false;
      entries += rows * len;
      parts += b * kB;
    }
    return parts <= SIZE_MAX / sizeof(double) - entries;
  }
  static std::size_t bytes(std::size_t n) {
    std::size_t entries = 0, parts = 0;
    if (!sizes(n, entries, parts)) return SIZE_MAX;
    return (entries + parts) * sizeof(double);
  }

  void resize(std::size_t atoms) {
    if (atoms == n && a) return;
    n = atoms;
    std::size_t entries = 0, parts = 0;
    sizes(n, entries, parts);
    a.reset();
    part.reset();
    a.reset(new double[std::max<std::size_t>(entries, 1)]);
    part.reset(new double[std::max<std::size_t>(parts, 1)]);
    row_off.resize(n + 1);
    row_off[0] = 0;
    for (std::size_t i = 0; i < n; ++i) row_off[i + 1] = row_off[i] + row_len(i, n);
    part_off.resize(blocks(n) + 1);
    part_off[0] = 0;
    for (std::size_t b = 0; b < blocks(n); ++b) part_off[b + 1] = part_off[b] + b * kB;
  }

  double* row(std::size_t i) { return a.get() + row_off[i]; }
  const double* row(std::size_t i) const { return a.get() + row_off[i]; }
  // Store A_ij = A_ji for j <= i (both copies when j lies in i's diagonal block).
  void set(std::size_t i, std::size_t j, double value) {
    row(i)[j] = value;
    if (j / kB == i / kB) row(j)[i] = value;
  }
  double diagonal(std::size_t i) const { return row(i)[i]; }

  // y = K x for the bordered matrix ([n + 1] vectors); with ``absolute``, y = |K| x.
  void apply(const double* x, double* y, bool absolute) const {
    using hsimd::vd;
    constexpr std::size_t W = static_cast<std::size_t>(hsimd::W);
    const std::size_t nb = blocks(n);
    const double border = x[n];
#pragma omp parallel for schedule(dynamic, 1)
    for (std::int64_t bb = 0; bb < static_cast<std::int64_t>(nb); ++bb) {
      const std::size_t b = static_cast<std::size_t>(bb);
      const std::size_t left = b * kB;  // columns left of the diagonal block: a multiple of 2 W
      const std::size_t len = std::min(left + kB, n);
      double* col = part.get() + part_off[b];
      std::fill(col, col + left, 0.0);
      for (std::size_t i = left; i < std::min(left + kB, n); ++i) {
        const double* r = row(i);
        const vd xi = hsimd::splat(x[i]);
        vd s0 = hsimd::splat(0.0), s1 = hsimd::splat(0.0);
        std::size_t j = 0;
        for (; j < left; j += 2 * W) {
          vd a0 = hsimd::load(r + j), a1 = hsimd::load(r + j + W);
          if (absolute) {
            a0 = hsimd::vabs(a0);
            a1 = hsimd::vabs(a1);
          }
          s0 += a0 * hsimd::load(x + j);
          s1 += a1 * hsimd::load(x + j + W);
          hsimd::store(col + j, hsimd::load(col + j) + a0 * xi);
          hsimd::store(col + j + W, hsimd::load(col + j + W) + a1 * xi);
        }
        for (; j + 2 * W <= len; j += 2 * W) {
          vd a0 = hsimd::load(r + j), a1 = hsimd::load(r + j + W);
          if (absolute) {
            a0 = hsimd::vabs(a0);
            a1 = hsimd::vabs(a1);
          }
          s0 += a0 * hsimd::load(x + j);
          s1 += a1 * hsimd::load(x + j + W);
        }
        double sum = hsimd::hsum(s0 + s1);
        for (; j < len; ++j) sum += (absolute ? std::fabs(r[j]) : r[j]) * x[j];
        y[i] = sum + border;
      }
    }
    // Column parts: y_j += sum_{I > block(j)} c_I[j], in increasing I.
    const std::int64_t column_blocks = nb > 0 ? static_cast<std::int64_t>(nb) - 1 : 0;
#pragma omp parallel for schedule(dynamic, 1)
    for (std::int64_t bb = 0; bb < column_blocks; ++bb) {
      const std::size_t j0 = static_cast<std::size_t>(bb) * kB;
      for (std::size_t b = static_cast<std::size_t>(bb) + 1; b < nb; ++b) {
        const double* col = part.get() + part_off[b] + j0;
        for (std::size_t j = 0; j < kB; ++j) y[j0 + j] += col[j];
      }
    }
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) total += absolute ? std::fabs(x[i]) : x[i];
    y[n] = total;
  }

  std::size_t n = 0;
  std::unique_ptr<double[]> a, part;
  std::vector<std::size_t> row_off, part_off;
};

constexpr double kRefineTarget = 3.552713678800501e-15;  // 2^-48
constexpr double kInnerTolerance = 1e-15;                // phibar / |b|_M^-1 before a residual check
constexpr int kMaxRestarts = 3;
constexpr double kSingularCondition = 1e14;
constexpr double kPreconditionerFloor = 1e-12;  // relative to the largest |A_ii|

struct MinresReport {
  int iterations = 0, restarts = 0;
  int status = 0;    // 0 converged, 1 singular or ill-conditioned, 2 not converged
  double eta = 0.0;  // normwise backward error |b - K x|_inf / (|K|_inf |x|_inf + |b|_inf)
};

// Norms and the preconditioner of one matrix, shared by the forward and the adjoint solve.
struct MinresSetup {
  std::vector<double> m;  // [n + 1] Jacobi diagonal; the border gets the Schur estimate sum_i 1 / m_i
  double knorm = 0.0;     // |K|_inf
  std::vector<double> r, r1, r2, y, z, v, w, w2;

  void prepare(const PackedEeq& k) {
    const std::size_t n = k.n, np = n + 1;
    for (std::vector<double>* vec : {&m, &r, &r1, &r2, &y, &z, &v, &w, &w2}) vec->assign(np, 0.0);
    // |K| 1 gives the absolute row sums; r and y are free here.
    std::fill(r.begin(), r.end(), 1.0);
    k.apply(r.data(), y.data(), true);
    knorm = 0.0;
    double dmax = 0.0;
    for (std::size_t i = 0; i < np; ++i) knorm = std::fmax(knorm, y[i]);
    for (std::size_t i = 0; i < n; ++i) dmax = std::fmax(dmax, std::fabs(k.diagonal(i)));
    const double floor = dmax > 0.0 ? kPreconditionerFloor * dmax : 1.0;
    double border = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      m[i] = std::fmax(std::fabs(k.diagonal(i)), floor);
      border += 1.0 / m[i];
    }
    m[n] = n > 0 ? border : 1.0;
  }
};

// Preconditioned MINRES for K x = b with the symmetric indefinite bordered matrix K, the host form of the
// CUDA solver (src/cuda/k_eeq_solver.cu): Paige and Saunders' recurrences with a diagonal positive
// preconditioner. When the recurrence's residual estimate has dropped below kInnerTolerance (relative to
// |b| in the preconditioner's norm) the true residual r = b - K x is formed; the solve ends once the
// normwise backward error eta is at most kRefineTarget (2^-48), otherwise the Lanczos process restarts from
// r (iterative refinement, at most kMaxRestarts times) and the result is accepted if eta <= ``tolerance``.
// x starts from zero. Only the matrix products run in parallel; the vector recurrences and their sums are
// serial, so the iterates do not depend on the number of threads.
MinresReport minres_solve(const PackedEeq& k, MinresSetup& s, const double* b, double* x, double tolerance,
                          int max_iterations) {
  const std::size_t n = k.n, np = n + 1;
  MinresReport report;
  double bnorm = 0.0, scale = 0.0;
  for (std::size_t i = 0; i < np; ++i) {
    bnorm = std::fmax(bnorm, std::fabs(b[i]));
    scale += b[i] * b[i] / s.m[i];
    s.r[i] = b[i];
    x[i] = 0.0;
  }
  const double bscale = std::sqrt(scale);
  if (!std::isfinite(s.knorm) || !std::isfinite(bnorm) || !std::isfinite(bscale)) {
    report.status = 1;
    return report;
  }
  if (bnorm == 0.0) return report;  // x = 0 is exact
  double beta = 0.0, oldb = 0.0, dbar = 0.0, epsln = 0.0, phibar = 0.0, cs = -1.0, sn = 0.0;
  double gmax = 0.0, gmin = DBL_MAX;
  int inner = 0;
  // (Re)start the Lanczos process from the residual in s.r; false when the residual is zero or not finite.
  const auto begin = [&]() {
    double part = 0.0;
    for (std::size_t i = 0; i < np; ++i) {
      const double ri = s.r[i];
      const double zi = ri / s.m[i];
      s.r1[i] = ri;
      s.r2[i] = ri;
      s.z[i] = zi;
      s.w[i] = 0.0;
      s.w2[i] = 0.0;
      part += ri * zi;
    }
    beta = std::sqrt(part);
    oldb = 0.0;
    dbar = 0.0;
    epsln = 0.0;
    phibar = beta;
    cs = -1.0;
    sn = 0.0;
    gmax = 0.0;
    gmin = DBL_MAX;
    inner = 0;
    if (!std::isfinite(part)) {
      report.status = 1;
      return false;
    }
    if (part == 0.0) {
      report.eta = 0.0;  // x solves the system exactly
      report.status = 0;
      return false;
    }
    return true;
  };
  if (!begin()) return report;
  for (;;) {
    // y = K v - (beta / oldb) r1 with v = z / beta; alpha = v . y.
    const double inv_beta = 1.0 / beta;
    const bool continuing = inner > 0;
    const double back = continuing ? beta / oldb : 0.0;
    k.apply(s.z.data(), s.y.data(), false);
    double alfa = 0.0;
    for (std::size_t i = 0; i < np; ++i) {
      double yi = inv_beta * s.y[i];
      if (continuing) yi -= back * s.r1[i];
      const double vi = inv_beta * s.z[i];
      s.v[i] = vi;
      s.y[i] = yi;
      alfa += vi * yi;
    }
    // y -= (alpha / beta) r2; r1 <- r2 <- y; z = M^-1 y; beta' = sqrt(y . z).
    const double c = alfa / beta;
    double beta_sq = 0.0;
    for (std::size_t i = 0; i < np; ++i) {
      const double yi = s.y[i] - c * s.r2[i];
      s.r1[i] = s.r2[i];
      s.r2[i] = yi;
      const double zi = yi / s.m[i];
      s.z[i] = zi;
      beta_sq += yi * zi;
    }
    if (!std::isfinite(beta_sq) || !std::isfinite(alfa)) {
      report.status = 1;
      return report;
    }
    // Plane rotation of the tridiagonal QR and the solution update.
    const double beta_new = std::sqrt(beta_sq);
    const double oldeps = epsln;
    const double delta = cs * dbar + sn * alfa;
    const double gbar = sn * dbar - cs * alfa;
    const double gamma = std::fmax(std::hypot(gbar, beta_new), DBL_EPSILON);
    const double cs_new = gbar / gamma;
    const double sn_new = beta_new / gamma;
    const double phi = cs_new * phibar;
    const double denom = 1.0 / gamma;
    for (std::size_t i = 0; i < np; ++i) {
      const double w1 = s.w2[i];
      const double w2 = s.w[i];
      const double wi = (s.v[i] - oldeps * w1 - delta * w2) * denom;
      s.w2[i] = w2;
      s.w[i] = wi;
      x[i] += phi * wi;
    }
    epsln = sn * beta_new;
    dbar = -cs * beta_new;
    oldb = beta;
    beta = beta_new;
    cs = cs_new;
    sn = sn_new;
    phibar = sn_new * phibar;
    gmax = std::fmax(gmax, gamma);
    gmin = std::fmin(gmin, gamma);
    report.iterations += 1;
    inner += 1;
    if (gmax > kSingularCondition * gmin) {
      report.status = 1;
      return report;
    }
    const bool exhausted = report.iterations >= max_iterations;
    if (!(phibar <= kInnerTolerance * bscale) && beta > 0.0 && !exhausted) continue;
    // True residual r = b - K x and the normwise backward error.
    k.apply(x, s.y.data(), false);
    double rmax = 0.0, xmax = 0.0;
    for (std::size_t i = 0; i < np; ++i) {
      const double ri = b[i] - s.y[i];
      s.r[i] = ri;
      rmax = std::fmax(rmax, std::fabs(ri));
      xmax = std::fmax(xmax, std::fabs(x[i]));
    }
    const double eta = rmax > 0.0 ? rmax / (s.knorm * xmax + bnorm) : 0.0;
    report.eta = eta;
    if (!std::isfinite(eta)) {
      report.status = 1;
      return report;
    }
    if (eta <= kRefineTarget) {
      report.status = 0;
      return report;
    }
    if (report.restarts < kMaxRestarts && !exhausted) {
      report.restarts += 1;
      if (!begin()) return report;
      continue;
    }
    report.status = eta <= tolerance ? 0 : 2;
    return report;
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
       std::shared_ptr<const ReferenceData> ref, const HostOptions& host_options)
      : parameters(params), skin(skin_in), reference(std::move(ref)), host(host_options) {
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
    if (parameters.damping == D3Parameters::kD2) {
      for (std::int32_t z : numbers) {
        if (z > d2::kMaxZ) {
          fail(ErrorCode::UnsupportedElement, "DFT-D2 supports the elements H to Xe: atomic number " +
                                                  std::to_string(z) + " has no parameters");
        }
      }
    }
    species = species_indices(numbers, unique);
    build_model();
  }

  void build_model() {
    D3SpeciesTables tables = parameters.damping == D3Parameters::kD2 ? make_d2_species(unique)
                                                                     : make_d3_species(*reference, unique);
    m.S = static_cast<int>(unique.size());
    m.nref = std::move(tables.nref);
    m.cnref = std::move(tables.cnref);
    m.maxmask = std::move(tables.maxmask);
    m.c6ref = std::move(tables.c6ref);
    m.pair = make_d3_pair_constants(*reference, unique, parameters);
    m.s6 = parameters.s6;
    m.s8 = parameters.s8;
    m.s9 = parameters.s9;
    m.alp_eff = parameters.atm_exponent();
    m.alp3 = parameters.atm_exponent() / 3.0;
    m.cn_cutoff2 = parameters.cutoffs.cn * parameters.cutoffs.cn;
    m.disp2_cutoff2 = parameters.cutoffs.disp2 * parameters.cutoffs.disp2;
    m.disp3_cutoff2 = parameters.cutoffs.disp3 * parameters.cutoffs.disp3;
    m.c6_floor = DBL_EPSILON;
    m.damping = parameters.damping;
    m.alpha6 = parameters.alp;
    m.alpha8 = parameters.alp + 2.0;
    m.steep = parameters.d;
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
    StageTimer timer("d3", n);
    // The pair term and the coordination numbers over atom pairs and images (HostImageSums), over sorted columns of
    // atoms (HostColumnSums), or over the lists.
    const bool counted = m.damping != D3Parameters::kD2;  // DFT-D2 has no coordination numbers
    const double cn_cutoff = parameters.cutoffs.cn, disp2_cutoff = parameters.cutoffs.disp2;
    const bool images_apply = host.image_sums && m.damping == 0 && parameters.pair_active();
    const bool by_image = images_apply && (!host.columns || n < HostImageSums::few_atoms()) &&
                          images.prepare(lattice, n, cn_cutoff, disp2_cutoff);
    bool by_column = !by_image && host.columns && parameters.pair_active();
    bool by_triangle = parameters.atm_active() && sorted_triangles(host);
    if (by_column || by_triangle) {
      double reach = by_triangle ? parameters.cutoffs.disp3 : 0.0;
      if (by_column) reach = std::max({reach, disp2_cutoff, counted ? cn_cutoff : 0.0});
      const bool sorted = columns.prepare(lattice, geometry.positions, species, m.S, reach);
      by_column = by_column && sorted;
      by_triangle = by_triangle && sorted;
    }
    const bool listed = !by_image && !by_column;
    std::array<double, kViews> radius{
        listed && counted ? parameters.cutoffs.cn + skin : 0.0,
        listed && parameters.pair_active() ? parameters.cutoffs.disp2 + skin : 0.0,
        parameters.atm_active() && !by_triangle ? parameters.cutoffs.disp3 + skin : 0.0};
    if (listed || (parameters.atm_active() && !by_triangle)) {
      neighbors.ensure(geometry, lattice, radius, skin, result.info, stats);
    } else {
      neighbors.release();
    }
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
    const ImageSumParameters pairs{m.pair.data(), m.S, m.s6, m.s8, m.cn_cutoff2, m.disp2_cutoff2};
    std::array<double, 6> tensor{};  // the virial of the sums over images
    if (by_image && images.count(x, species, pairs, derivatives, result.has_virial, cn.data())) reject_coincident();
    const ColumnSumParameters sums{m.pair.data(),   m.S,       m.s6,     m.s8,     m.cn_cutoff2,
                                   m.disp2_cutoff2, m.damping, m.alpha6, m.alpha8, m.steep};
    if (by_column && counted && column_sums.count(columns, sums, cn.data())) reject_coincident();
#pragma omp parallel for schedule(dynamic, 16)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(listed ? n : 0); ++ii) {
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

    if (by_image) {
      images.add_pair_term(species, pairs, {w.data(), u.data(), du.data(), m.nref.data(), kPad}, derivatives,
                           result.has_virial, acc.e_pair.data(), acc.g.data(), nullptr, acc.grad.data(), tensor.data());
    } else if (by_column) {
      if (column_sums.add_pair_term(columns, sums, {w.data(), u.data(), du.data(), m.nref.data(), kPad}, derivatives,
                                    result.has_virial, acc.e_pair.data(), acc.g.data(), nullptr, acc.grad.data(),
                                    acc.vir.data())) {
        reject_coincident();
      }
    } else if (parameters.pair_active()) {
      pair_term(m, graph, x, cell, species, w, u, du, {}, derivatives, acc);
    }
    timer.mark("pair");
    path = {};
    if (parameters.atm_active()) {
      AtmCounts counts;
      if (!by_triangle || !run_triangles(columns, m, w, dw, u, du, triangles, path, derivatives,
                                         result.has_atom_energies, host.single_triangles, acc, counts)) {
        if (by_triangle) {
          radius[2] = parameters.cutoffs.disp3 + skin;
          neighbors.ensure(geometry, lattice, radius, skin, result.info, stats);
        }
        counts = run_atm(host, m, graph, x, cell, species, w, dw, u, du, c6, atm_plan, atm_scatter, path,
                         derivatives, result.has_atom_energies, acc, timer);
      }
      result.info.atm_candidates = counts.candidates;
      result.info.atm_accepted = counts.accepted;
      result.info.atm_c6_skipped = counts.c6_skipped;
    }
    path.images = by_image ? images.images() : 0;
    path.columns = by_column ? columns.columns() : 0;
    timer.mark("atm");
    // CN-mediated derivatives (owner rows).
    if (derivatives && by_image) {
      images.add_counting_term(n, acc.g.data(), result.has_virial, acc.grad.data(), tensor.data());
      if (result.has_virial) {
        for (std::size_t c = 0; c < 6; ++c) acc.vir[c * n] += tensor[c];
      }
    } else if (derivatives && by_column) {
      if (counted) column_sums.add_counting_term(columns, sums, acc.g.data(), result.has_virial, acc.grad.data(), acc.vir.data());
    } else if (derivatives) {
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
  HostImageSums images;
  AtomColumns columns;
  HostColumnSums column_sums;
  HostTriangles triangles;
  Accum acc;
  std::vector<double> w, dw, u, du;
  HostOptions host;
  C6Table c6;
  AtmPlan atm_plan;  // the vector ATM kernel's anchors per thread, reused across calls
  AtmScatter atm_scatter;  // the ATM term's per-thread scatter buffers, reused across calls
  HostPathInfo path;
  ContextStats stats;
  std::mutex mutex;
};

D3HostContext::D3HostContext(const std::int32_t* numbers, std::size_t n_atoms, const D3Parameters& parameters,
                             double skin, std::shared_ptr<const ReferenceData> reference,
                             const HostOptions& host)
    : impl_(std::make_unique<Impl>(numbers, n_atoms, parameters, skin, std::move(reference), host)) {}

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

HostPathInfo D3HostContext::path_info() const { return impl_->path; }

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

inline double erf_count(double rc, double r) { return 0.5 * (1.0 + std::erf(-kKcnD4 * (r - rc) / rc)); }

inline double erf_dcount(double rc, double r) {
  const double exponent = kKcnD4 * (r - rc) / rc;
  return -(kKcnD4 * std::exp(-(exponent * exponent))) / (kSqrtPi * rc);
}

inline double dzeta(double a, double c, double qref, double qmod) {
  if (qmod <= 0.0) return 0.0;
  return -a * c * std::exp(c * (1.0 - qref / qmod)) * d4_zeta(a, c, qref, qmod) * qref / (qmod * qmod);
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
       double total_charge, const EeqOptions& eeq_options, std::shared_ptr<const D4ReferenceData> ref,
       const HostOptions& host_options)
      : parameters(params), skin(skin_in), charge(total_charge), eeq(eeq_options), reference(std::move(ref)),
        host(host_options) {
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
    m.pair = make_d4_pair_constants(t, parameters);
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
    if (host.charge_sums) charge_sums.build(&setup, geometry.cell, t.rad);
    else fast.build(setup);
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
    // The charge model's Ewald sum treats any periodic cell as periodic in all three directions, as dftd4
    // (multicharge) does. The neighbour lattice of the coordination numbers, the pair and the three-body sums
    // keeps the input's periodicity, so a slab or wire has no images across its vacuum (TurboMACE).
    Geometry geometry = input;
    const bool periodic = input.pbc[0] || input.pbc[1] || input.pbc[2];
    geometry.pbc = {periodic, periodic, periodic};
    const Lattice lattice = make_lattice(input);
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
    // The charge solver: MINRES on the packed matrix from HostOptions::minres_min_atoms, else a Cholesky
    // factorisation, or the dense LU where that fails; EeqOptions::solver forces MINRES or a factorisation.
    const bool iterative = eeq.solver == ChargeSolver::Iterative ||
                           (eeq.solver == ChargeSolver::Auto && host.minres_min_atoms > 0 &&
                            n >= host.minres_min_atoms);
    const std::size_t matrix_limit = eeq.max_matrix_bytes > 0 ? eeq.max_matrix_bytes : host_memory_bytes() / 2;
    const char* limit_name = eeq.max_matrix_bytes > 0 ? "the configured limit" : "half of the physical memory";
    std::size_t matrix_bytes = PackedCholesky::bytes(n);
    bool cholesky = !iterative && host.cholesky && (matrix_limit == 0 || matrix_bytes <= matrix_limit);
    const auto dense_bytes = [&] {  // of the LU
      const std::size_t bytes = checked_mul(checked_mul(np, np, "EEQ matrix size"), sizeof(double), "EEQ matrix size");
      if (matrix_limit > 0 && bytes > matrix_limit) {
        fail(ErrorCode::OutOfDeviceMemory,
             "the host D4 charge model (EEQ) solves a dense " + std::to_string(np) + " x " + std::to_string(np) +
                 " system (O(N^2) memory, O(N^3) time): " + std::to_string(n) + " atoms need " +
                 std::to_string(bytes) + " bytes, above the limit of " + std::to_string(matrix_limit) +
                 " bytes (" + limit_name + "); use a CUDA model (iterative EEQ solver) or D3 for systems of this size");
      }
      return bytes;
    };
    if (iterative) {
      matrix_bytes = PackedEeq::bytes(n);
      if (matrix_bytes == SIZE_MAX) fail(ErrorCode::SizeOverflow, "EEQ matrix size overflows");
      if (matrix_limit > 0 && matrix_bytes > matrix_limit) {
        fail(ErrorCode::OutOfDeviceMemory,
             "the host D4 charge model (EEQ) keeps the packed " + std::to_string(n) + " x " + std::to_string(n) +
                 " matrix of its iterative solver (O(N^2) memory): " + std::to_string(n) + " atoms need " +
                 std::to_string(matrix_bytes) + " bytes, above the limit of " + std::to_string(matrix_limit) +
                 " bytes (" + limit_name + "); use a CUDA model or D3 for systems of this size");
      }
    } else if (!cholesky) {
      matrix_bytes = dense_bytes();
    }
    path = {};
    const double* x = geometry.positions;
    const double* cell = lattice.cell.data();
    std::vector<double> wrapped;
    const double* xe = x;
    if (periodic) {
      wrapped.assign(x, x + 3 * n);
      wrap_to_central_cell(wrapped, geometry.cell);
      xe = wrapped.data();
      if (!ewald_valid || ewald_cell != geometry.cell || ewald_mode != eeq.ewald) build_ewald(geometry);
      if (!host.charge_sums) fast.structure_factors(xe, n);
      result.eeq.alpha = setup.alpha;
      result.eeq.n_trans = static_cast<std::int64_t>(setup.n_trans());
      result.eeq.n_recip = static_cast<std::int64_t>(setup.n_recip());
    }
    if (host.charge_sums) {
      if (!periodic && (ewald_valid || !molecule_ready)) {
        charge_sums.build(nullptr, geometry.cell, t.rad);
        ewald_valid = false;
      }
      molecule_ready = !periodic;
      charge_sums.prepare(xe, species);
    }
    // The coordination numbers over sorted columns of atoms (HostColumnSums), the pair term over them or over the images
    // of atom pairs (HostImageSums), and the three-body term over the columns; or each of them over the lists.
    const ErfCountParameters counting{m.pair.data(), m.S, parameters.cutoffs.cn * parameters.cutoffs.cn,
                                      D4Parameters::kEeqCnCutoff * D4Parameters::kEeqCnCutoff};
    bool by_image = host.columns && host.image_sums && parameters.pair_active() && n < HostImageSums::few_atoms() &&
                    images.prepare(lattice, n, parameters.cutoffs.cn, parameters.cutoffs.disp2);
    bool by_column = host.columns, by_triangle = atm && sorted_triangles(host);
    if (by_column || by_triangle) {
      double reach = by_triangle ? parameters.cutoffs.disp3 : 0.0;
      if (by_column) reach = std::max(reach, HostColumnSums::erf_reach(counting));
      if (by_column && !by_image && parameters.pair_active()) reach = std::max(reach, parameters.cutoffs.disp2);
      const bool sorted = columns.prepare(lattice, geometry.positions, species, m.S, reach);
      by_column = by_column && sorted;
      by_triangle = by_triangle && sorted;
      by_image = by_image && by_column;
    }
    std::array<double, kViews> radius{by_column ? 0.0 : parameters.cn_radius() + skin,
                                      parameters.pair_active() && !by_column ? parameters.cutoffs.disp2 + skin : 0.0,
                                      atm && !by_triangle ? parameters.cutoffs.disp3 + skin : 0.0};
    StageTimer timer("d4", n);
    if (by_column && (by_triangle || !atm)) neighbors.release();
    else neighbors.ensure(input, lattice, radius, skin, result.info, stats);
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
    std::vector<double> cn(n), raw_cn(n), dxfac(n), rhs(np);
    if (by_column && column_sums.count_erf(columns, counting, cn.data(), raw_cn.data())) reject_coincident();
#pragma omp parallel for schedule(dynamic, 16)
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(by_column ? 0 : n); ++ii) {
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
      raw_cn[i] = raw;
    }
    for (std::size_t i = 0; i < n; ++i) {
      const auto si = static_cast<std::size_t>(species[i]);
      const double raw = raw_cn[i];
      const double capped = std::log(1.0 + std::exp(kCnMax)) - std::log(1.0 + std::exp(kCnMax - raw));
      const double dcap = std::exp(kCnMax) / (std::exp(kCnMax) + std::exp(raw));
      const double tmp = t.kcnchi[si] / std::sqrt(capped + kEeqReg);
      rhs[i] = -t.chi[si] + tmp * capped;
      dxfac[i] = 0.5 * tmp * dcap;
    }
    rhs[n] = charge;
    timer.mark("cn");

    // EEQ: the bordered Coulomb matrix (pairs with the larger index as centre).
    const auto diagonal = [&](std::size_t i) {
      const std::size_t si = static_cast<std::size_t>(species[i]);
      return periodic ? self_diag[si] : t.eta[si] + kSqrt2Pi / t.rad[si];
    };
    const auto element = [&](std::size_t i, std::size_t j) {
      const std::size_t si = static_cast<std::size_t>(species[i]);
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
      return value;
    };
    std::vector<double> q(rhs);
    // A_ij for j <= i, by set(i, j, values, count) for j and the next ones.
    const auto assemble = [&](auto&& set) {
      if (host.charge_sums) {
        for (std::size_t i = 0; i < n; ++i) {
          const double value = diagonal(i);
          set(i, i, &value, 1);
        }
        charge_sums.matrix(set);
      } else {
#pragma omp parallel for schedule(dynamic, 4)
        for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
          const std::size_t i = static_cast<std::size_t>(ii);
          for (std::size_t j = 0; j <= i; ++j) {
            const double value = j == i ? diagonal(i) : element(i, j);
            set(i, j, &value, 1);
          }
        }
      }
    };
    double* k = nullptr;
    if (cholesky) {
      std::vector<double>().swap(kmat);  // of an earlier call that took the LU
      charge_matrix.resize(n);
      // Raises the eigenvalue of a uniform charge (host_cholesky.hpp) by kShift times the mean diagonal element of
      // atoms far apart, which is enough down to some 3 A^3 per atom.
      constexpr double kShift = 10.0;
      double shift = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        const std::size_t si = static_cast<std::size_t>(species[i]);
        shift += t.eta[si] + kSqrt2Pi / t.rad[si];
      }
      shift *= kShift / (static_cast<double>(n) * static_cast<double>(n));
      assemble([&](std::size_t i, std::size_t j, const double* values, std::size_t count) {
        double* row = charge_matrix.row(i) + j;
        for (std::size_t c = 0; c < count; ++c) row[c] = values[c] + shift;
      });
      timer.mark("eeq_assemble");
      cholesky = charge_matrix.factor(shift) && charge_matrix.solve(q.data());
      if (!cholesky) {
        charge_matrix.release();
        matrix_bytes = dense_bytes();
        q = rhs;
      }
    }
    if (iterative) {
      packed.resize(n);
      assemble([&](std::size_t i, std::size_t j, const double* values, std::size_t count) {
        for (std::size_t c = 0; c < count; ++c) packed.set(i, j + c, values[c]);
      });
      timer.mark("eeq_assemble");
      minres.prepare(packed);
      const MinresReport forward =
          minres_solve(packed, minres, rhs.data(), q.data(), eeq.tolerance, eeq.max_iterations);
      check_minres(forward, "charge");
      result.eeq.forward_iterations = forward.iterations;
      result.eeq.restarts = forward.restarts;
      result.eeq.backward_error = forward.eta;
    } else if (!cholesky) {
      kmat.assign(np * np, 0.0);
      k = kmat.data();
      assemble([&](std::size_t i, std::size_t j, const double* values, std::size_t count) {
        std::copy(values, values + count, k + i * np + j);
      });
      for (std::size_t i = 0; i < n; ++i) k[i * np + n] = 1.0;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j) k[j * np + i] = k[i * np + j];
        k[n * np + i] = 1.0;
      }
      k[n * np + n] = 0.0;
      timer.mark("eeq_assemble");
      if (!lu_factor(k, static_cast<std::int64_t>(np), pivots)) {
        fail(ErrorCode::ChargeSystemSingular, "the EEQ charge equations are singular");
      }
      lu_solve(k, static_cast<std::int64_t>(np), pivots, q.data());
    }
    timer.mark("eeq_solve");
    result.eeq.solver = iterative ? "minres" : cholesky ? "cholesky" : "direct";
    result.eeq.matrix_bytes = matrix_bytes;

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
        const double scale = d4_zeta(parameters.ga, gi, qref, qi);
        const std::size_t slot = i * kPad + static_cast<std::size_t>(a);
        w[slot] = gwk * scale;
        if (derivatives) {
          dw[slot] = dgwk * scale;
          dwq[slot] = gwk * dzeta(parameters.ga, gi, qref, qi);
        }
        if (atm) {
          const double scale0 = d4_zeta(parameters.ga, gi, qref, zi);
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
    std::array<double, 6> tensor{};  // the virial of the sums over images
    if (by_column && parameters.pair_active()) {
      const ContractedWeights weights{w.data(), u.data(), du.data(), m.nref.data(), kPad,
                                      derivatives ? duq.data() : nullptr};
      if (by_image) {
        images.place(x, n);
        images.add_pair_term(species, {m.pair.data(), m.S, m.s6, m.s8, m.cn_cutoff2, m.disp2_cutoff2}, weights,
                             derivatives, result.has_virial, acc.e_pair.data(), acc.g.data(), acc.gq.data(),
                             acc.grad.data(), tensor.data());
        for (std::size_t c = 0; c < 6; ++c) acc.vir[c * n] += tensor[c];
      } else {
        const ColumnSumParameters sums{m.pair.data(), m.S, m.s6, m.s8, m.cn_cutoff2, m.disp2_cutoff2, 0, 0.0, 0.0, 0.0};
        if (column_sums.add_pair_term(columns, sums, weights, derivatives, result.has_virial, acc.e_pair.data(),
                                      acc.g.data(), acc.gq.data(), acc.grad.data(), acc.vir.data())) {
          reject_coincident();
        }
      }
    } else if (parameters.pair_active()) {
      pair_term(m, graph, x, cell, species, w, u, du, duq, derivatives, acc);
    }
    timer.mark("pair");

    // Adjoint of the charge equations, K [nu; lambda] = [dE/dq; 0] (K symmetric).
    std::vector<double> nu;
    if (derivatives) {
      nu.assign(np, 0.0);
      if (iterative) {
        std::vector<double> adjoint_rhs(np, 0.0);
        std::copy(acc.gq.begin(), acc.gq.end(), adjoint_rhs.begin());
        const MinresReport adjoint =
            minres_solve(packed, minres, adjoint_rhs.data(), nu.data(), eeq.tolerance, eeq.max_iterations);
        check_minres(adjoint, "adjoint charge");
        result.eeq.adjoint_iterations = adjoint.iterations;
        result.eeq.restarts += adjoint.restarts;
      } else {
        std::copy(acc.gq.begin(), acc.gq.end(), nu.begin());
        if (cholesky) charge_matrix.solve(nu.data());
        else lu_solve(k, static_cast<std::int64_t>(np), pivots, nu.data());
      }
    }

    // ATM with neutral C6 (its charge derivative does not enter dftd4's gradient).
    if (atm) {
      contract(m, species, w0, u0);
      if (derivatives) contract(m, species, dw0, du0);
      else du0.clear();
      AtmCounts counts;
      if (!by_triangle || !run_triangles(columns, m, w0, dw0, u0, du0, triangles, path, derivatives,
                                         result.has_atom_energies, host.single_triangles, acc, counts)) {
        if (by_triangle) {
          radius[2] = parameters.cutoffs.disp3 + skin;
          neighbors.ensure(input, lattice, radius, skin, result.info, stats);
        }
        counts = run_atm(host, m, graph, x, cell, species, w0, dw0, u0, du0, c6, atm_plan, atm_scatter, path,
                         derivatives, result.has_atom_energies, acc, timer);
      }
      result.info.atm_candidates = counts.candidates;
      result.info.atm_accepted = counts.accepted;
      result.info.atm_c6_skipped = counts.c6_skipped;
    }
    timer.mark("adjoint_atm");

    if (derivatives) {
      if (host.charge_sums) {
        double virial[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        charge_sums.reverse(q.data(), nu.data(), acc.grad.data(), virial);
        for (std::size_t i = 0; i < n && periodic; ++i) {
          for (std::size_t c = 0; c < 6; ++c) {
            virial[c] -= nu[i] * q[i] * self_vir[6 * static_cast<std::size_t>(species[i]) + c];
          }
        }
        for (std::size_t c = 0; c < 6; ++c) acc.vir[c * n] += virial[c];
      } else {
        eeq_reverse(xe, q, nu, periodic);
      }
      timer.mark("eeq_reverse");
      // CN reverse: D4 CN through dE/dCN and the EEQ right-hand side through nu.
      if (by_column) {
        std::vector<double> dedraw(n);
        for (std::size_t i = 0; i < n; ++i) dedraw[i] = nu[i] * dxfac[i];
        column_sums.add_erf_counting_term(columns, counting, acc.g.data(), dedraw.data(), result.has_virial,
                                          acc.grad.data(), acc.vir.data());
      }
#pragma omp parallel for schedule(dynamic, 16)
      for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(by_column ? 0 : n); ++ii) {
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
    path.images = by_image ? images.images() : 0;
    path.columns = by_column ? columns.columns() : 0;
    result.charges.assign(q.begin(), q.begin() + static_cast<std::ptrdiff_t>(n));
    finish(acc, properties, result);
    return result;
  }

  // Raise on a singular or unconverged MINRES solve (as the CUDA context).
  static void check_minres(const MinresReport& report, const char* which) {
    if (report.status == 1) {
      fail(ErrorCode::ChargeSystemSingular,
           std::string("the EEQ ") + which + " equations are singular or ill-conditioned");
    }
    if (report.status == 2) {
      fail(ErrorCode::ChargeSolverNotConverged,
           std::string("MINRES did not converge for the EEQ ") + which + " equations after " +
               std::to_string(report.iterations) + " iterations (backward error " + std::to_string(report.eta) + ")");
    }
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
  FastEwald fast;  // the loop over one pair at a time (A/B)
  HostChargeSums charge_sums;
  bool molecule_ready = false;  // charge_sums is built for a molecule
  bool ewald_valid = false;
  std::array<double, 9> ewald_cell{};
  EwaldMode ewald_mode = EwaldMode::Upstream;
  PackedCholesky charge_matrix;
  std::vector<double> kmat;
  std::vector<std::int64_t> pivots;
  std::vector<double> w, dw, dwq, w0, dw0, u, du, duq, u0, du0;
  HostOptions host;
  C6Table c6;
  HostImageSums images;
  HostColumnSums column_sums;
  AtomColumns columns;
  HostTriangles triangles;
  AtmPlan atm_plan;  // the vector ATM kernel's anchors per thread, reused across calls
  AtmScatter atm_scatter;  // the ATM term's per-thread scatter buffers, reused across calls
  HostPathInfo path;
  PackedEeq packed;
  MinresSetup minres;
  ContextStats stats;
  std::mutex mutex;
};

D4HostContext::D4HostContext(const std::int32_t* numbers, std::size_t n_atoms, const D4Parameters& parameters,
                             double skin, double total_charge, const EeqOptions& eeq,
                             std::shared_ptr<const D4ReferenceData> reference, const HostOptions& host)
    : impl_(std::make_unique<Impl>(numbers, n_atoms, parameters, skin, total_charge, eeq, std::move(reference),
                                   host)) {}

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

HostPathInfo D4HostContext::path_info() const { return impl_->path; }

std::size_t HostOptions::default_minres_atoms() { return hsimd::W == 8 ? 12288 : 6144; }

void host_testing_cbrt(const double* x, double* out, std::size_t n) {
  constexpr std::size_t W = static_cast<std::size_t>(hsimd::W);
  std::size_t i = 0;
  for (; i + W <= n; i += W) hsimd::store(out + i, hsimd::vcbrt(hsimd::load(x + i)));
  if (i < n) {
    double in[W], result[W];
    for (std::size_t l = 0; l < W; ++l) in[l] = x[i + l < n ? i + l : n - 1];
    hsimd::store(result, hsimd::vcbrt(hsimd::load(in)));
    for (std::size_t l = 0; i + l < n; ++l) out[i + l] = result[l];
  }
}

}  // namespace vanderfast
